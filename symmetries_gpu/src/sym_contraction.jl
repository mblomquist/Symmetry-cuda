# Generic wave-colored block-contraction planner and backend execution engine
# for `SymTensor{S, T}` over ANY `S <: AbstractSector`.
#
# Reuses `PoCSU2GPU`'s pointer-free `WeightedBlockGemm`, `ContractionPlan`,
# `color_waves`, physical 128B alignment assertions, non-aliasing checks, and
# `CPUBackend` / `MockGPUBackend` / `CUDABackend` dispatch hierarchy.

@inline function _sym_apply_op(M::AbstractMatrix, trans::Char)
    trans == 'N' && return M
    trans == 'T' && return transpose(M)
    trans == 'C' && return adjoint(M)
    throw(ArgumentError("Unsupported trans flag '$trans' (expected 'N', 'T', or 'C')"))
end

"""Verify non-aliasing between output tensor `C` and inputs `A`, `B`."""
function sym_assert_non_aliasing(C::SymTensor, A::SymTensor, B::SymTensor)
    (C === A || PoCSU2GPU.arenas_overlap(C.arena, A.arena)) &&
        throw(ArgumentError("Output SymTensor C aliases input SymTensor A"))
    (C === B || PoCSU2GPU.arenas_overlap(C.arena, B.arena)) &&
        throw(ArgumentError("Output SymTensor C aliases input SymTensor B"))
    return true
end

"""
    sym_plan_canonical_contraction(A::SymTensor{S, T}, B::SymTensor{S, T}, C::SymTensor{S, T};
                                   weight_map=nothing) -> PoCSU2GPU.ContractionPlan{T}

Lower a canonical symmetric contraction `C = A * B` (`A.domain == B.codomain`) for ANY
`S <: AbstractSector` directly into a pointer-free, conflict-free wave-colored
`PoCSU2GPU.ContractionPlan{T}`.
"""
function sym_plan_canonical_contraction(
    A::SymTensor{S, T}, B::SymTensor{S, T}, C::SymTensor{S, T};
    weight_map::Union{Nothing, AbstractDict}=nothing
) where {S<:AbstractSector, T<:Number}
    A.domain == B.codomain ||
        throw(DimensionMismatch("Canonical contraction requires A.domain == B.codomain"))
    C.codomain == A.codomain ||
        throw(DimensionMismatch("C.codomain must match A.codomain"))
    C.domain == B.domain ||
        throw(DimensionMismatch("C.domain must match B.domain"))

    edges = PoCSU2GPU.WeightedBlockGemm{T}[]
    b_by_fcod = Dict{GenericFusionTree{S}, Vector{Int}}()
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

            w = weight_map === nothing ? one(T) : T(get(weight_map, (ia, ib, ic), one(T)))
            abs(w) <= 1e-15 && continue

            push!(edges, PoCSU2GPU.WeightedBlockGemm{T}(
                ia, ib, ic,
                bmA.byte_offset, bmB.byte_offset, bmC.byte_offset,
                'N', 'N',
                M, N, K,
                max(1, M), max(1, K), max(1, M),
                w, zero(T) # beta assigned by color_waves
            ))
        end
    end

    return PoCSU2GPU.color_waves(edges, sym_nblocks(C))
end

"""
    sym_plan_weighted_recoupled_contraction(A, B, C, w_edges) -> PoCSU2GPU.ContractionPlan{T}

Build a direct weighted DAG contraction plan `C_γ += ∑ w_{αβγ} op(A_α) op(B_β)` with explicit
per-edge weights `w` (real or complex) and `transA`/`transB` flags.
"""
function sym_plan_weighted_recoupled_contraction(
    A::SymTensor{S, T}, B::SymTensor{S, T}, C::SymTensor{S, T},
    w_edges::AbstractVector{<:Tuple{Int, Int, Int, Char, Char, Number}}
) where {S<:AbstractSector, T<:Number}
    edges = PoCSU2GPU.WeightedBlockGemm{T}[]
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
        push!(edges, PoCSU2GPU.WeightedBlockGemm{T}(
            ia, ib, ic,
            bmA.byte_offset, bmB.byte_offset, bmC.byte_offset,
            tA, tB, M, N, KA, lda, ldb, ldc,
            T(w), zero(T)
        ))
    end
    return PoCSU2GPU.color_waves(edges, sym_nblocks(C))
end

"""Verify all GPU/memory plan invariants (wave conflict freedom, beta contract, alignment, bounds, edge conservation)."""
function sym_verify_plan_contracts(
    C::SymTensor{S, T}, A::SymTensor{S, T}, B::SymTensor{S, T},
    plan::PoCSU2GPU.ContractionPlan{T}
) where {S<:AbstractSector, T<:Number}
    sym_assert_non_aliasing(C, A, B)
    seen_targets = Set{Int}()
    total_edges = 0
    for (w_idx, wave) in enumerate(plan.waves)
        wave_targets = Set{Int}()
        for op in wave
            total_edges += 1
            op.c_block_id in wave_targets &&
                throw(ErrorException("Wave $w_idx write conflict on c_block_id=$(op.c_block_id)"))
            push!(wave_targets, op.c_block_id)

            if op.c_block_id in seen_targets
                op.beta == one(T) ||
                    throw(ErrorException("Expected beta=1 on subsequent write to c_block_id=$(op.c_block_id)"))
            else
                op.beta == zero(T) ||
                    throw(ErrorException("Expected beta=0 on first write to c_block_id=$(op.c_block_id)"))
            end

            bmA = A.blocks[op.a_block_id]
            bmB = B.blocks[op.b_block_id]
            bmC = C.blocks[op.c_block_id]
            PoCSU2GPU.assert_physical_alignment(A.arena, op.a_byte_offset, bmA.nbytes)
            PoCSU2GPU.assert_physical_alignment(B.arena, op.b_byte_offset, bmB.nbytes)
            PoCSU2GPU.assert_physical_alignment(C.arena, op.c_byte_offset, bmC.nbytes)
        end
        union!(seen_targets, wave_targets)
    end
    total_edges == plan.raw_edge_count ||
        throw(ErrorException("Edge conservation failed: scheduled $total_edges vs planned $(plan.raw_edge_count)"))
    return true
end

"""Execute `ContractionPlan` on `CPUBackend` over physically 128B-aligned arena views."""
function sym_execute_plan!(
    ::PoCSU2GPU.CPUBackend,
    C::SymTensor{S, T}, A::SymTensor{S, T}, B::SymTensor{S, T},
    plan::PoCSU2GPU.ContractionPlan{T}
) where {S<:AbstractSector, T<:Number}
    sym_verify_plan_contracts(C, A, B, plan)

    for cid in plan.zero_fill_blocks
        bmC = C.blocks[cid]
        PoCSU2GPU.zero_block!(C.arena, bmC.byte_offset, bmC.nrows * bmC.ncols)
    end

    for wave in plan.waves
        for op in wave
            bmA = A.blocks[op.a_block_id]
            bmB = B.blocks[op.b_block_id]
            bmC = C.blocks[op.c_block_id]
            MA = _sym_apply_op(PoCSU2GPU.block_array(A.arena, op.a_byte_offset, (bmA.nrows, bmA.ncols)), op.transA)
            MB = _sym_apply_op(PoCSU2GPU.block_array(B.arena, op.b_byte_offset, (bmB.nrows, bmB.ncols)), op.transB)
            MC = PoCSU2GPU.block_array(C.arena, op.c_byte_offset, (bmC.nrows, bmC.ncols))
            if op.beta == zero(T)
                mul!(MC, MA, MB, op.alpha, zero(T))
            else
                mul!(MC, MA, MB, op.alpha, op.beta)
            end
        end
    end
    return C
end

"""
    sym_execute_plan!(backend::PoCSU2GPU.MockGPUBackend, C, A, B, plan)

Execute `ContractionPlan` through the exact GPU lowering path emulated on CPU:
- Verifies physical 128B alignment, strict arena bounds, non-aliasing, wave conflict freedom,
  and beta=0/beta=1 contracts.
- Materializes fresh raw pointer tables per wave under `GC.@preserve`.
- Real path: grouped GEMM emulation (`gemm_grouped_batched!`).
- Complex path: `:split_real_grouped` (4-real-GEMM split for real `alpha`) or
  `:bucketed_uniform_alpha` (uniform-scalar `gemm_batched!` supporting arbitrary complex `alpha`).
"""
function sym_execute_plan!(
    backend::PoCSU2GPU.MockGPUBackend,
    C::SymTensor{S, T}, A::SymTensor{S, T}, B::SymTensor{S, T},
    plan::PoCSU2GPU.ContractionPlan{T}
) where {S<:AbstractSector, T<:Number}
    sym_verify_plan_contracts(C, A, B, plan)

    for cid in plan.zero_fill_blocks
        bmC = C.blocks[cid]
        PoCSU2GPU.zero_block!(C.arena, bmC.byte_offset, bmC.nrows * bmC.ncols)
    end

    GC.@preserve A B C begin
        baseA = UInt(pointer(A.arena))
        baseB = UInt(pointer(B.arena))
        baseC = UInt(pointer(C.arena))

        for wave in plan.waves
            isempty(wave) && continue
            ptrsA = [Ptr{T}(baseA + UInt(op.a_byte_offset)) for op in wave]
            ptrsB = [Ptr{T}(baseB + UInt(op.b_byte_offset)) for op in wave]
            ptrsC = [Ptr{T}(baseC + UInt(op.c_byte_offset)) for op in wave]

            if T <: Real
                for (i, op) in enumerate(wave)
                    bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                    MA = _sym_apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), op.transA)
                    MB = _sym_apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), op.transB)
                    MC = unsafe_wrap(Array, ptrsC[i], (bmC.nrows, bmC.ncols); own=false)
                    mul!(MC, MA, MB, op.alpha, op.beta)
                end
            elseif backend.complex_mode == :split_real_grouped
                R = real(T)
                for (i, op) in enumerate(wave)
                    iszero(imag(op.alpha)) ||
                        throw(ArgumentError(":split_real_grouped requires real recoupling scalar alpha, got $(op.alpha)"))
                    w = real(op.alpha)
                    b_re = real(op.beta)
                    bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                    MA = _sym_apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), op.transA)
                    MB = _sym_apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), op.transB)
                    MC = unsafe_wrap(Array, ptrsC[i], (bmC.nrows, bmC.ncols); own=false)

                    Ar, Ai = Matrix{R}(real.(MA)), Matrix{R}(imag.(MA))
                    Br, Bi = Matrix{R}(real.(MB)), Matrix{R}(imag.(MB))
                    Cr = iszero(b_re) ? zeros(R, size(MC)) : Matrix{R}(real.(MC))
                    Ci = iszero(b_re) ? zeros(R, size(MC)) : Matrix{R}(imag.(MC))

                    mul!(Cr, Ar, Br, w, b_re)
                    mul!(Cr, Ai, Bi, -w, one(R))
                    mul!(Ci, Ar, Bi, w, b_re)
                    mul!(Ci, Ai, Br, w, one(R))
                    MC .= Complex.(Cr, Ci)
                end
            else
                buckets = Dict{Tuple{Char, Char, Int, Int, Int, T, T}, Vector{Int}}()
                for (i, op) in enumerate(wave)
                    key = (op.transA, op.transB, op.M, op.N, op.K, op.alpha, op.beta)
                    push!(get!(buckets, key, Int[]), i)
                end
                for ((tA, tB, _, _, _, α, β), idxs) in buckets
                    for i in idxs
                        op = wave[i]
                        bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                        MA = _sym_apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), tA)
                        MB = _sym_apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), tB)
                        MC = unsafe_wrap(Array, ptrsC[i], (bmC.nrows, bmC.ncols); own=false)
                        mul!(MC, MA, MB, α, β)
                    end
                end
            end
        end
    end
    return C
end

"""
    sym_execute_plan!(backend::PoCSU2GPU.CUDABackend, C, A, B, plan)

Dispatches to `SymmetriesGPUCUDAExt` if loaded and GPU is functional.
Otherwise throws a hard `ErrorException` unless `backend.allow_cpu_fallback == true`.
"""
function sym_execute_plan!(
    backend::PoCSU2GPU.CUDABackend,
    C::SymTensor{S, T}, A::SymTensor{S, T}, B::SymTensor{S, T},
    plan::PoCSU2GPU.ContractionPlan{T}
) where {S<:AbstractSector, T<:Number}
    cuda_ext = Base.get_extension(@__MODULE__, :SymmetriesGPUCUDAExt)
    if cuda_ext !== nothing && cuda_ext._is_cuda_functional()
        return cuda_ext._execute_cuda_sym_plan!(backend, C, A, B, plan)
    end
    if backend.allow_cpu_fallback
        return sym_execute_plan!(PoCSU2GPU.CPUBackend(), C, A, B, plan)
    end
    throw(ErrorException(
        "CUDABackend requested for SymTensor, but NVIDIA GPU / CUDA.jl + cuTENSOR.jl extension is unavailable " *
        "(pass CUDABackend(allow_cpu_fallback=true) to explicitly opt into CPU fallback)."
    ))
end

"""Canonical contraction `A * B` when `A.domain == B.codomain`."""
function sym_contract_canonical(
    A::SymTensor{S, TA}, B::SymTensor{S, TB};
    backend::PoCSU2GPU.AbstractSU2Backend=PoCSU2GPU.CPUBackend(),
    poison_output::Bool=false
) where {S<:AbstractSector, TA<:Number, TB<:Number}
    T = promote_type(TA, TB)
    Ac = _sym_convert_eltype(T, A)
    Bc = _sym_convert_eltype(T, B)
    C = SymTensor{S, T}(copy(Ac.codomain), copy(Bc.domain); req_align=Ac.req_align, zero_init=!poison_output)
    poison_output && PoCSU2GPU.poison_nan!(C.arena)
    plan = sym_plan_canonical_contraction(Ac, Bc, C)
    sym_execute_plan!(backend, C, Ac, Bc, plan)
    return C, plan
end

Base.:*(A::SymTensor{S}, B::SymTensor{S}) where {S<:AbstractSector} =
    first(sym_contract_canonical(A, B))

"""
    sym_contract_general(A::SymTensor{S, TA}, B::SymTensor{S, TB},
                         legsA::Vector{Int}, legsB::Vector{Int};
                         backend=PoCSU2GPU.CPUBackend(), poison_output=false) -> SymTensor{S, T}

General multi-leg symmetric contraction for arbitrary ranks (0..5+), arbitrary number of
simultaneously contracted legs (0, 1, 2, 3, ...), arbitrary non-adjacent / reversed order,
dual/non-dual legs, and ANY symmetry `S <: AbstractSector`.
Stage A permutes/bends `A -> (openA ← legsA)` and `B -> (legsB ← openB)` via pure-algebraic
F/R/B fusion-tree moves. Stage B executes the wave-colored `ContractionPlan` on `backend`.
"""
function sym_contract_general(
    A::SymTensor{S, TA}, B::SymTensor{S, TB},
    legsA::Vector{Int}, legsB::Vector{Int};
    backend::PoCSU2GPU.AbstractSU2Backend=PoCSU2GPU.CPUBackend(),
    poison_output::Bool=false
) where {S<:AbstractSector, TA<:Number, TB<:Number}
    length(legsA) == length(legsB) ||
        throw(ArgumentError("legsA and legsB must have equal length"))
    NA, NB = sym_rank(A), sym_rank(B)
    all(1 <= l <= NA for l in legsA) && length(unique(legsA)) == length(legsA) ||
        throw(ArgumentError("Invalid legsA=$legsA for rank-$NA tensor"))
    all(1 <= l <= NB for l in legsB) && length(unique(legsB)) == length(legsB) ||
        throw(ArgumentError("Invalid legsB=$legsB for rank-$NB tensor"))

    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]

    A_ord = sym_permute_and_bend(A, openA, legsA)
    B_ord = sym_permute_and_bend(B, legsB, openB)

    A_ord.domain == B_ord.codomain ||
        throw(DimensionMismatch(
            "Contracted leg spaces/duals do not match after bipartitioning: $(A_ord.domain) vs $(B_ord.codomain)"
        ))

    T = promote_type(eltype(A_ord), eltype(B_ord))
    Ac = _sym_convert_eltype(T, A_ord)
    Bc = _sym_convert_eltype(T, B_ord)
    C = SymTensor{S, T}(copy(Ac.codomain), copy(Bc.domain); req_align=Ac.req_align, zero_init=!poison_output)
    poison_output && PoCSU2GPU.poison_nan!(C.arena)
    plan = sym_plan_canonical_contraction(Ac, Bc, C)
    sym_execute_plan!(backend, C, Ac, Bc, plan)
    return C
end
