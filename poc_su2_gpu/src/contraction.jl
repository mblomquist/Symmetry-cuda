# Grouped / Wave-Colored Block-Contraction Planner & WeightedBlockGemm IR.
#
# Resolves [BLOCKER-2] & [BLOCKER-3]:
# - Complete `WeightedBlockGemm` descriptor with `transA`, `transB`, `M`, `N`, `K`,
#   `lda`, `ldb`, `ldc`, byte offsets (NEVER raw CuPtrs), `alpha`, and `beta`.
# - Greedy conflict-free output-block edge coloring into waves where NO two ops in
#   the same wave write to the same `c_block_id`.
# - Enforces `beta == 0` on the first write to `c_block_id`, `beta == 1` on all
#   subsequent waves, and explicit zero-fill for output blocks with in-degree 0.
# - Runtime non-aliasing guard (`C !== A`, `C !== B`, non-overlapping arena spans).

struct WeightedBlockGemm{S<:Number}
    a_block_id::Int
    b_block_id::Int
    c_block_id::Int
    a_byte_offset::Int   # byte offset into A's arena (never a cached CuPtr)
    b_byte_offset::Int   # byte offset into B's arena
    c_byte_offset::Int   # byte offset into C's arena
    transA::Char         # 'N', 'T', or 'C'
    transB::Char         # 'N', 'T', or 'C'
    M::Int
    N::Int
    K::Int
    lda::Int
    ldb::Int
    ldc::Int
    alpha::S
    beta::S
end

"""
    ContractionPlan{S}

Pointer-free, backend-agnostic execution schedule lowered from a binary SU(2) contraction.
"""
struct ContractionPlan{S<:Number}
    waves::Vector{Vector{WeightedBlockGemm{S}}}
    zero_fill_blocks::Vector{Int}           # output block IDs with in-degree 0
    raw_edge_count::Int                     # total edges before wave coloring (for conservation check)
    max_fan_in::Int                         # max incoming edges targeting any single output block
end

"""
    color_waves(edges, n_out_blocks) -> ContractionPlan

Partition weighted block-GEMM edges into conflict-free waves by `c_block_id`.
Sets `beta = zero(S)` on the FIRST wave writing a given `c_block_id` and `beta = one(S)`
on every subsequent wave targeting that same `c_block_id`.
Identifies all output block IDs in `1:n_out_blocks` with in-degree 0 for explicit zero-fill.
"""
function color_waves(edges::Vector{WeightedBlockGemm{S}}, n_out_blocks::Int) where {S<:Number}
    # Group edges by target c_block_id preserving deterministic order
    by_target = Dict{Int, Vector{WeightedBlockGemm{S}}}()
    for e in edges
        push!(get!(by_target, e.c_block_id, WeightedBlockGemm{S}[]), e)
    end

    max_fan = isempty(by_target) ? 0 : maximum(length, values(by_target))
    waves = [WeightedBlockGemm{S}[] for _ in 1:max_fan]

    for c_id in sort!(collect(keys(by_target)))
        elist = by_target[c_id]
        for (w_idx, e) in enumerate(elist)
            beta_val = w_idx == 1 ? zero(S) : one(S)
            push!(waves[w_idx], WeightedBlockGemm{S}(
                e.a_block_id, e.b_block_id, e.c_block_id,
                e.a_byte_offset, e.b_byte_offset, e.c_byte_offset,
                e.transA, e.transB, e.M, e.N, e.K, e.lda, e.ldb, e.ldc,
                e.alpha, beta_val
            ))
        end
    end

    zero_fill = [cid for cid in 1:n_out_blocks if !haskey(by_target, cid)]
    return ContractionPlan{S}(waves, zero_fill, length(edges), max_fan)
end

"""Verify non-aliasing between output tensor `C` and inputs `A`, `B`."""
function assert_non_aliasing(C::SU2Tensor, A::SU2Tensor, B::SU2Tensor)
    (C === A || arenas_overlap(C.arena, A.arena)) &&
        throw(ArgumentError("Output tensor C aliases input tensor A"))
    (C === B || arenas_overlap(C.arena, B.arena)) &&
        throw(ArgumentError("Output tensor C aliases input tensor B"))
    return true
end

"""
    plan_canonical_contraction(A::SU2Tensor{T}, B::SU2Tensor{T}, C::SU2Tensor{T};
                               transA::Char='N', transB::Char='N') -> ContractionPlan{T}

Build a conflict-free `ContractionPlan` for canonical matrix multiplication `C = A * B`
where `A.domain == B.codomain`, `C.codomain == A.codomain`, and `C.domain == B.domain`.
Each shared intermediate fusion tree `f_mid` connecting `(f_cod, f_mid)` in `A` and
`(f_mid, f_dom)` in `B` generates a `WeightedBlockGemm` edge targeting `(f_cod, f_dom)` in `C`.
When multiple internal fusion trees `f_mid` contribute to the same `(f_cod, f_dom)` block,
wave coloring naturally produces `>= 2` waves with `beta = 0` on Wave 1 and `beta = 1` on Wave 2+.
"""
function plan_canonical_contraction(
    A::SU2Tensor{T}, B::SU2Tensor{T}, C::SU2Tensor{T};
    weight_map::Union{Nothing, Dict{Tuple{Int, Int, Int}, Float64}}=nothing
) where {T<:Number}
    A.domain == B.codomain || throw(DimensionMismatch("Canonical contraction requires A.domain == B.codomain"))
    C.codomain == A.codomain || throw(DimensionMismatch("C.codomain must match A.codomain"))
    C.domain == B.domain || throw(DimensionMismatch("C.domain must match B.domain"))

    edges = WeightedBlockGemm{T}[]
    # Index B blocks by their codomain fusion tree f_mid
    b_by_fcod = Dict{FusionTree, Vector{Int}}()
    for (ib, bmB) in enumerate(B.blocks)
        push!(get!(b_by_fcod, bmB.f_cod, Int[]), ib)
    end

    for (ia, bmA) in enumerate(A.blocks)
        b_indices = get(b_by_fcod, bmA.f_dom, Int[])
        for ib in b_indices
            bmB = B.blocks[ib]
            bmA.coupled == bmB.coupled || continue
            ic = get(C.block_index, (bmA.f_cod, bmB.f_dom), 0)
            ic == 0 && continue
            bmC = C.blocks[ic]

            M, K, N = bmA.nrows, bmA.ncols, bmB.ncols
            bmB.nrows == K || throw(DimensionMismatch("Inner dim mismatch: $K vs $(bmB.nrows)"))
            (bmC.nrows == M && bmC.ncols == N) || throw(DimensionMismatch("Output dim mismatch"))

            w = weight_map === nothing ? 1.0 : get(weight_map, (ia, ib, ic), 1.0)
            abs(w) <= 1e-15 && continue

            push!(edges, WeightedBlockGemm{T}(
                ia, ib, ic,
                bmA.byte_offset, bmB.byte_offset, bmC.byte_offset,
                'N', 'N',
                M, N, K,
                max(1, M), max(1, K), max(1, M),
                T(w), zero(T) # beta assigned by color_waves
            ))
        end
    end

    return color_waves(edges, nblocks(C))
end

"""
    plan_weighted_recoupled_contraction(A::SU2Tensor{T}, B::SU2Tensor{T}, C::SU2Tensor{T},
                                        w_edges::Vector{Tuple{Int, Int, Int, Char, Char, Float64}}) -> ContractionPlan{T}

Build a direct weighted DAG contraction plan `C_γ += ∑ w_{αβγ} op(A_α) op(B_β)` with explicit
per-edge weights `w` and `transA`/`transB` flags (e.g., to execute multi-wave recoupled contractions
directly without intermediate re-packing).
"""
function plan_weighted_recoupled_contraction(
    A::SU2Tensor{T}, B::SU2Tensor{T}, C::SU2Tensor{T},
    w_edges::Vector{Tuple{Int, Int, Int, Char, Char, Float64}}
) where {T<:Number}
    edges = WeightedBlockGemm{T}[]
    for (ia, ib, ic, tA, tB, w) in w_edges
        bmA = A.blocks[ia]
        bmB = B.blocks[ib]
        bmC = C.blocks[ic]
        M = tA == 'N' ? bmA.nrows : bmA.ncols
        KA = tA == 'N' ? bmA.ncols : bmA.nrows
        KB = tB == 'N' ? bmB.nrows : bmB.ncols
        N = tB == 'N' ? bmB.ncols : bmB.nrows
        KA == KB || throw(DimensionMismatch("K mismatch: $KA vs $KB"))
        (bmC.nrows == M && bmC.ncols == N) || throw(DimensionMismatch("C shape mismatch"))
        lda = max(1, bmA.nrows)
        ldb = max(1, bmB.nrows)
        ldc = max(1, bmC.nrows)
        push!(edges, WeightedBlockGemm{T}(
            ia, ib, ic,
            bmA.byte_offset, bmB.byte_offset, bmC.byte_offset,
            tA, tB, M, N, KA, lda, ldb, ldc,
            T(w), zero(T)
        ))
    end
    return color_waves(edges, nblocks(C))
end

"""
    contract_general(A::SU2Tensor{T}, B::SU2Tensor{T},
                     legsA::Vector{Int}, legsB::Vector{Int};
                     backend=CPUBackend()) -> SU2Tensor{T}

General multi-leg SU(2) contraction for arbitrary ranks (0..5+), arbitrary number of
simultaneously contracted legs (0, 1, 2, 3, ...), arbitrary non-adjacent / reversed order,
and dual/non-dual legs.
Stage A permutes/bends `A` -> `(openA ← legsA)` and `B` -> `(legsB ← openB)` via exact F/R/B trees.
Stage B executes the wave-colored `ContractionPlan` on `backend`.
"""
function contract_general(
    A::SU2Tensor{T}, B::SU2Tensor{T},
    legsA::Vector{Int}, legsB::Vector{Int};
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    length(legsA) == length(legsB) || throw(ArgumentError("legsA and legsB must have equal length"))
    NA, NB = rank(A), rank(B)
    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]

    A_ord = permute_and_bend(A, openA, legsA)
    B_ord = permute_and_bend(B, legsB, openB)

    A_ord.domain == B_ord.codomain ||
        throw(DimensionMismatch("Contracted leg spaces/duals do not match after bipartitioning: $(A_ord.domain) vs $(B_ord.codomain)"))

    C = SU2Tensor{T}(copy(A_ord.codomain), copy(B_ord.domain); req_align=A.req_align, zero_init=true)
    plan = plan_canonical_contraction(A_ord, B_ord, C)
    execute_plan!(backend, C, A_ord, B_ord, plan)
    return C
end

"""Canonical contraction `A * B` when `A.domain == B.codomain`."""
function contract_canonical(
    A::SU2Tensor{T}, B::SU2Tensor{T};
    backend::AbstractSU2Backend=CPUBackend(),
    poison_output::Bool=false
) where {T<:Number}
    C = SU2Tensor{T}(copy(A.codomain), copy(B.domain); req_align=A.req_align, zero_init=!poison_output)
    poison_output && poison_nan!(C.arena)
    plan = plan_canonical_contraction(A, B, C)
    execute_plan!(backend, C, A, B, plan)
    return C, plan
end
