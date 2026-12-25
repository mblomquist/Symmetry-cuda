# GPU-oriented SU(2) DMRG execution engine:
# - Sector workload telemetry & 3-tier symmetry-sector classifier
# - DMRGExecutionContext with bounded pointer-free LRU contraction-plan cache
# - Stage A cached permutation/recoupling + Stage B backend dispatch (CPU, MockGPU, CUDA)
# - Backend-aware (2c+1)-weighted SVD dispatch (dmrg_svd)
# - Generic device-resident SU(2) tensor API extended by `ext/DMRGSU2GPUCUDAExt.jl`
#
# Strict RFC §4.5 compliance:
# - ZERO raw pointers (`Ptr` or `CuPtr`) are ever stored inside `ContractionPlan`
#   or `plan_cache` entries (only symbolic fusion-tree plans and byte offsets).
# - `CUDABackend()` throws a hard error when GPU/CUDA is unavailable unless
#   `allow_cpu_fallback=true` is explicitly opted in.
# - ZERO `cuTile.jl` code anywhere.

# ==============================================================================
# 1. Sector Workload Telemetry & 3-Tier Symmetry-Sector Classifier
# ==============================================================================

"""
    SectorDispatchStats

Mutable workload telemetry counters for SU(2) DMRG contractions and SVDs:
- `plan_cache_hits` / `plan_cache_misses`: Stage A + Stage B plan reuse across Krylov iterations.
- `total_contractions`: total `dmrg_contract` invocations.
- `tier1_large_ops` / `tier2_medium_ops` / `tier3_small_ops`: block-GEMM op counts per tier.
- `tier1_flops` / `tier2_flops` / `tier3_flops`: per-tier FLOP accounting (`2 * M * N * K`).
- `total_flops`: total block-GEMM FLOPs executed.
- `total_waves`: cumulative conflict-free execution waves dispatched.
- `svd_calls`: total `dmrg_svd` invocations.
"""
mutable struct SectorDispatchStats
    plan_cache_hits::Int
    plan_cache_misses::Int
    total_contractions::Int
    tier1_large_ops::Int
    tier2_medium_ops::Int
    tier3_small_ops::Int
    tier1_flops::Int64
    tier2_flops::Int64
    tier3_flops::Int64
    total_flops::Int64
    total_waves::Int
    svd_calls::Int
end

function SectorDispatchStats()
    return SectorDispatchStats(0, 0, 0, 0, 0, 0, Int64(0), Int64(0), Int64(0), Int64(0), 0, 0)
end

"""
    classify_gemm_tier(op::WeightedBlockGemm; large_thresh::Int=64, small_thresh::Int=16) -> Symbol

Classify a `WeightedBlockGemm` into one of 3 symmetry-sector compute tiers based on its
effective cubic dimension `d = cbrt(M * N * K)` (evaluated exactly in integer arithmetic
via `M * N * K` vs `thresh^3` to avoid floating-point boundary drift):
- `:tier1_large`  (`d >= large_thresh`, default `d >= 64`): large dense sectors (`cuBLAS`/`cuTENSOR`).
- `:tier2_medium` (`small_thresh <= d < large_thresh`, default `16 <= d < 64`): medium batched sectors.
- `:tier3_small`  (`d < small_thresh`, default `d < 16`): small/tail sectors (grouped/batched GEMM).
"""
function classify_gemm_tier(
    op::WeightedBlockGemm;
    large_thresh::Int=64,
    small_thresh::Int=16
)::Symbol
    small_thresh >= 0 || throw(ArgumentError("small_thresh must be >= 0, got $small_thresh"))
    large_thresh >= small_thresh ||
        throw(ArgumentError("large_thresh ($large_thresh) must be >= small_thresh ($small_thresh)"))

    vol = Int128(op.M) * Int128(op.N) * Int128(op.K)
    large_vol = Int128(large_thresh)^3
    small_vol = Int128(small_thresh)^3

    if vol >= large_vol
        return :tier1_large
    elseif vol >= small_vol
        return :tier2_medium
    else
        return :tier3_small
    end
end

# ==============================================================================
# 2. Pointer-Free Stage-A Permutation Metadata & Plan Cache Types
# ==============================================================================

"""
Pointer-free Stage-A permutation/recoupling action for a single source block:
maps `src_block_id` into one or more `(dst_block_id, weight)` targets in the
re-bipartitioned tensor. Contains ZERO memory pointers.
"""
struct PermuteBlockAction
    src_block_id::Int
    dst_entries::Vector{Tuple{Int, Float64}}
end

"""
Pointer-free Stage-A permutation & leg-bending schedule cached across repeated
Krylov contractions with identical space/leg signatures.
"""
struct PermutePlan
    is_identity::Bool
    perm::Vector{Int}
    new_cod::Vector{SU2Space}
    new_dom::Vector{SU2Space}
    actions::Vector{PermuteBlockAction}
end

"""
Pointer-free cached contraction bundle stored in `DMRGExecutionContext.plan_cache`.
Strictly stores symbolic Stage-A permutation metadata and Stage-B byte-offset
`ContractionPlan`s — NEVER raw `Ptr` or `CuPtr` addresses (RFC §4.5 Rule 2).
"""
struct CachedContractionEntry
    permA::PermutePlan
    permB::PermutePlan
    out_codomain::Vector{SU2Space}
    out_domain::Vector{SU2Space}
    plan::ContractionPlan
    req_align::Int
    nblocks_A::Int
    nblocks_B::Int
end

const PlanCacheKey = Tuple{
    Vector{SU2Space},
    Vector{SU2Space},
    Vector{SU2Space},
    Vector{SU2Space},
    Vector{Int},
    Vector{Int},
    DataType
}

"""Build a pointer-free `PermutePlan` and simultaneously materialize the permuted tensor."""
function _build_and_apply_permute(
    t::SU2Tensor{T},
    p_cod::Vector{Int},
    p_dom::Vector{Int}
) where {T<:Number}
    N1, N2 = ncod(t), ndom(t)
    N = N1 + N2
    perm = vcat(p_cod, p_dom)
    sort(perm) == collect(1:N) ||
        throw(ArgumentError("p_cod ∪ p_dom must be a permutation of 1:$N"))

    is_id = (length(p_cod) == N1) &&
            (length(p_dom) == N2) &&
            all(i -> p_cod[i] == i, 1:N1) &&
            all(i -> p_dom[i] == N1 + i, 1:N2)

    if is_id
        pp = PermutePlan(true, perm, copy(t.codomain), copy(t.domain), PermuteBlockAction[])
        return pp, t
    end

    all_spaces = vcat(t.codomain, t.domain)
    new_cod = SU2Space[]
    for id in p_cod
        V = all_spaces[id]
        push!(new_cod, id > N1 ? dual(V) : V)
    end
    new_dom = SU2Space[]
    for id in p_dom
        V = all_spaces[id]
        push!(new_dom, id <= N1 ? dual(V) : V)
    end

    out = SU2Tensor{T}(new_cod, new_dom; req_align=t.req_align, zero_init=true)
    actions = PermuteBlockAction[]
    if isempty(t.blocks)
        pp = PermutePlan(false, perm, copy(new_cod), copy(new_dom), actions)
        return pp, out
    end

    cod_duals = [V.isdual for V in t.codomain]
    dom_duals = [V.isdual for V in t.domain]
    trivial_perm = (N == 0) || all(i -> perm[i] == i, 1:N)

    for (src_idx, bm) in enumerate(t.blocks)
        terms, _, _ = recouple_tree_pair(bm.f_cod, bm.f_dom, cod_duals, dom_duals, p_cod, p_dom)
        dst_entries = Tuple{Int, Float64}[]
        M_src = block_tensor(t, bm)
        M_perm = trivial_perm ? M_src : permutedims(M_src, perm)
        for ((f1_new, f2_new), w) in terms
            idx_out = get(out.block_index, (f1_new, f2_new), 0)
            idx_out == 0 && continue
            push!(dst_entries, (idx_out, w))
            M_dst = block_tensor(out, out.blocks[idx_out])
            M_dst .+= T(w) .* M_perm
        end
        if !isempty(dst_entries)
            push!(actions, PermuteBlockAction(src_idx, dst_entries))
        end
    end

    pp = PermutePlan(false, perm, copy(new_cod), copy(new_dom), actions)
    return pp, out
end

"""Apply a cached pointer-free `PermutePlan` to `t`, avoiding symbolic tree recoupling."""
function _apply_permute_plan(t::SU2Tensor{T}, pp::PermutePlan) where {T<:Number}
    pp.is_identity && return t
    out = SU2Tensor{T}(copy(pp.new_cod), copy(pp.new_dom); req_align=t.req_align, zero_init=true)
    isempty(t.blocks) && return out

    N = PoCSU2GPU.rank(t)
    trivial_perm = (N == 0) || all(i -> pp.perm[i] == i, 1:N)
    for act in pp.actions
        bm = t.blocks[act.src_block_id]
        M_src = block_tensor(t, bm)
        M_perm = trivial_perm ? M_src : permutedims(M_src, pp.perm)
        for (dst_idx, w) in act.dst_entries
            M_dst = block_tensor(out, out.blocks[dst_idx])
            M_dst .+= T(w) .* M_perm
        end
    end
    return out
end

# ==============================================================================
# 3. DMRGExecutionContext & Bounded LRU Plan Cache
# ==============================================================================

"""
    DMRGExecutionContext{B<:AbstractSU2Backend}

Execution context managing backend dispatch, bounded LRU contraction-plan caching,
3-tier workload telemetry, and optional GPU device-pool state (populated lazily by
`DMRGSU2GPUCUDAExt` when `B <: CUDABackend`).

`plan_cache` is keyed strictly by
`(codomain_A, domain_A, codomain_B, domain_B, legsA, legsB, eltype)` and stores
exclusively pointer-free `ContractionPlan`s and Stage-A `PermutePlan`s.
"""
mutable struct DMRGExecutionContext{B<:AbstractSU2Backend}
    backend::B
    plan_cache::Dict{PlanCacheKey, CachedContractionEntry}
    cache_last_used::Dict{PlanCacheKey, Int}
    cache_clock::Int
    max_cache_entries::Int
    large_thresh::Int
    small_thresh::Int
    stats::SectorDispatchStats
    device_state::Any
end

function DMRGExecutionContext(
    backend::B;
    max_cache_entries::Int=512,
    large_thresh::Int=64,
    small_thresh::Int=16,
    device_state::Any=nothing
) where {B<:AbstractSU2Backend}
    max_cache_entries >= 0 || throw(ArgumentError("max_cache_entries must be >= 0"))
    small_thresh >= 0 || throw(ArgumentError("small_thresh must be >= 0"))
    large_thresh >= small_thresh || throw(ArgumentError("large_thresh must be >= small_thresh"))
    return DMRGExecutionContext{B}(
        backend,
        Dict{PlanCacheKey, CachedContractionEntry}(),
        Dict{PlanCacheKey, Int}(),
        0,
        max_cache_entries,
        large_thresh,
        small_thresh,
        SectorDispatchStats(),
        device_state
    )
end

function DMRGExecutionContext(;
    backend::AbstractSU2Backend=CPUBackend(),
    max_cache_entries::Int=512,
    large_thresh::Int=64,
    small_thresh::Int=16,
    device_state::Any=nothing
)
    return DMRGExecutionContext(
        backend;
        max_cache_entries=max_cache_entries,
        large_thresh=large_thresh,
        small_thresh=small_thresh,
        device_state=device_state
    )
end

function _evict_lru_if_needed!(ctx::DMRGExecutionContext, incoming_key::PlanCacheKey)
    ctx.max_cache_entries <= 0 && return nothing
    haskey(ctx.plan_cache, incoming_key) && return nothing
    while length(ctx.plan_cache) >= ctx.max_cache_entries && !isempty(ctx.plan_cache)
        oldest_key = nothing
        oldest_tick = typemax(Int)
        for (k, tick) in ctx.cache_last_used
            if tick < oldest_tick
                oldest_tick = tick
                oldest_key = k
            end
        end
        if oldest_key !== nothing
            delete!(ctx.plan_cache, oldest_key)
            delete!(ctx.cache_last_used, oldest_key)
        else
            break
        end
    end
    return nothing
end

function _record_plan_stats!(ctx::DMRGExecutionContext, plan::ContractionPlan)
    s = ctx.stats
    s.total_contractions += 1
    s.total_waves += length(plan.waves)
    for wave in plan.waves
        for op in wave
            flops = Int64(2) * Int64(op.M) * Int64(op.N) * Int64(op.K)
            s.total_flops += flops
            tier = classify_gemm_tier(op; large_thresh=ctx.large_thresh, small_thresh=ctx.small_thresh)
            if tier === :tier1_large
                s.tier1_large_ops += 1
                s.tier1_flops += flops
            elseif tier === :tier2_medium
                s.tier2_medium_ops += 1
                s.tier2_flops += flops
            else
                s.tier3_small_ops += 1
                s.tier3_flops += flops
            end
        end
    end
    return nothing
end

function _dispatch_stage_b!(
    ctx::DMRGExecutionContext,
    C::SU2Tensor{T},
    A::SU2Tensor{T},
    B::SU2Tensor{T},
    plan::ContractionPlan{T}
) where {T<:Number}
    if ctx.backend isa CUDABackend
        cuda_ext = Base.get_extension(@__MODULE__, :DMRGSU2GPUCUDAExt)
        if cuda_ext !== nothing && cuda_ext._is_cuda_functional()
            return cuda_ext._execute_gpu_dmrg_plan!(ctx, C, A, B, plan)
        elseif ctx.backend.allow_cpu_fallback
            return execute_plan!(CPUBackend(), C, A, B, plan)
        else
            throw(ErrorException(
                "CUDABackend requested in dmrg_contract, but NVIDIA GPU / DMRGSU2GPUCUDAExt is unavailable " *
                "(pass CUDABackend(allow_cpu_fallback=true) to explicitly opt into CPU fallback)."
            ))
        end
    end
    return execute_plan!(ctx.backend, C, A, B, plan)
end

# ==============================================================================
# 4. Core DMRG Contraction & SVD Execution Entry Points
# ==============================================================================

"""
    dmrg_contract(ctx::DMRGExecutionContext, A::SU2Tensor{T}, B::SU2Tensor{T},
                  legsA::Vector{Int}, legsB::Vector{Int}) -> SU2Tensor{T}

Execute a general multi-leg SU(2) tensor contraction using `ctx`:
- Stage A performs leg permutation/bending using cached symbolic `PermutePlan`s.
- Stage B dispatches the cached pointer-free wave-colored `ContractionPlan` to `ctx.backend`
  (`CPUBackend`, `MockGPUBackend`, or `CUDABackend` via `DMRGSU2GPUCUDAExt`).
- Repeated Krylov/Lanczos matvecs (`H_eff * Θ`) at a fixed bond hit `ctx.plan_cache`
  on iterations 2..K, skipping symbolic tree recoupling and wave coloring.
- Updates `ctx.stats` with cache hit/miss counts, 3-tier op/FLOP breakdown, and wave counts.
"""
function dmrg_contract(
    ctx::DMRGExecutionContext,
    A::SU2Tensor{T},
    B::SU2Tensor{T},
    legsA::Vector{Int},
    legsB::Vector{Int}
)::SU2Tensor{T} where {T<:Number}
    length(legsA) == length(legsB) ||
        throw(ArgumentError("legsA and legsB must have equal length"))

    lookup_key::PlanCacheKey = (A.codomain, A.domain, B.codomain, B.domain, legsA, legsB, T)
    cached = get(ctx.plan_cache, lookup_key, nothing)

    if cached !== nothing &&
       cached.req_align == A.req_align &&
       cached.req_align == B.req_align &&
       cached.nblocks_A == nblocks(A) &&
       cached.nblocks_B == nblocks(B)
        # Cache hit: reuse pointer-free Stage A permutation plan and Stage B ContractionPlan
        ctx.stats.plan_cache_hits += 1
        ctx.cache_clock += 1
        ctx.cache_last_used[lookup_key] = ctx.cache_clock

        A_ord = _apply_permute_plan(A, cached.permA)
        B_ord = _apply_permute_plan(B, cached.permB)
        C = SU2Tensor{T}(copy(cached.out_codomain), copy(cached.out_domain);
                         req_align=A.req_align, zero_init=true)
        plan = cached.plan::ContractionPlan{T}
    else
        # Cache miss: compute symbolic Stage A + Stage B wave-colored plan
        ctx.stats.plan_cache_misses += 1
        NA, NB = PoCSU2GPU.rank(A), PoCSU2GPU.rank(B)
        openA = [k for k in 1:NA if !(k in legsA)]
        openB = [k for k in 1:NB if !(k in legsB)]

        permA, A_ord = _build_and_apply_permute(A, openA, legsA)
        permB, B_ord = _build_and_apply_permute(B, legsB, openB)

        A_ord.domain == B_ord.codomain ||
            throw(DimensionMismatch(
                "Contracted leg spaces/duals do not match after bipartitioning: " *
                "$(A_ord.domain) vs $(B_ord.codomain)"
            ))

        C = SU2Tensor{T}(copy(A_ord.codomain), copy(B_ord.domain);
                         req_align=A.req_align, zero_init=true)
        plan = plan_canonical_contraction(A_ord, B_ord, C)

        if ctx.max_cache_entries > 0 && A.req_align == B.req_align
            stored_key::PlanCacheKey = (
                copy(A.codomain), copy(A.domain),
                copy(B.codomain), copy(B.domain),
                copy(legsA), copy(legsB), T
            )
            _evict_lru_if_needed!(ctx, stored_key)
            ctx.plan_cache[stored_key] = CachedContractionEntry(
                permA, permB,
                copy(C.codomain), copy(C.domain),
                plan, A.req_align, nblocks(A), nblocks(B)
            )
            ctx.cache_clock += 1
            ctx.cache_last_used[stored_key] = ctx.cache_clock
        end
    end

    _record_plan_stats!(ctx, plan)
    _dispatch_stage_b!(ctx, C, A_ord, B_ord, plan)
    return C
end

"""
    dmrg_svd(ctx::DMRGExecutionContext, t::SU2Tensor{T};
             maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=false) -> SU2SVDResult

Execute a `(2c+1)`-weighted SU(2) SVD dispatched through `ctx.backend`:
- Increments `ctx.stats.svd_calls`.
- If `ctx.backend isa CUDABackend` and `DMRGSU2GPUCUDAExt` is loaded & functional,
  dispatches to GPU per-sector `CUDA.CUSOLVER` SVD (`_gpu_su2_svd`).
- If `ctx.backend isa CUDABackend` without a functional GPU, throws a hard error
  unless `ctx.backend.allow_cpu_fallback == true`.
- On `CPUBackend` / `MockGPUBackend`, runs exact `PoCSU2GPU.su2_svd`.
"""
function dmrg_svd(
    ctx::DMRGExecutionContext,
    t::SU2Tensor{T};
    maxdim::Union{Int, Nothing}=nothing,
    cutoff::Float64=0.0,
    keep_at_least_one_multiplet::Bool=false
) where {T<:Number}
    ctx.stats.svd_calls += 1
    if ctx.backend isa CUDABackend
        cuda_ext = Base.get_extension(@__MODULE__, :DMRGSU2GPUCUDAExt)
        if cuda_ext !== nothing && cuda_ext._is_cuda_functional()
            return cuda_ext._gpu_su2_svd(
                ctx, t;
                maxdim=maxdim, cutoff=cutoff,
                keep_at_least_one_multiplet=keep_at_least_one_multiplet
            )
        elseif ctx.backend.allow_cpu_fallback
            return su2_svd(
                t;
                maxdim=maxdim, cutoff=cutoff,
                keep_at_least_one_multiplet=keep_at_least_one_multiplet
            )
        else
            throw(ErrorException(
                "CUDABackend requested in dmrg_svd, but NVIDIA GPU / DMRGSU2GPUCUDAExt is unavailable " *
                "(pass CUDABackend(allow_cpu_fallback=true) to explicitly opt into CPU fallback)."
            ))
        end
    end
    return su2_svd(
        t;
        maxdim=maxdim, cutoff=cutoff,
        keep_at_least_one_multiplet=keep_at_least_one_multiplet
    )
end

# ==============================================================================
# 5. Stats Management & Human-Readable Formatting
# ==============================================================================

"""Reset all counters in `ctx.stats` to zero (preserving cached contraction plans)."""
function reset_stats!(ctx::DMRGExecutionContext)
    s = ctx.stats
    s.plan_cache_hits = 0
    s.plan_cache_misses = 0
    s.total_contractions = 0
    s.tier1_large_ops = 0
    s.tier2_medium_ops = 0
    s.tier3_small_ops = 0
    s.tier1_flops = Int64(0)
    s.tier2_flops = Int64(0)
    s.tier3_flops = Int64(0)
    s.total_flops = Int64(0)
    s.total_waves = 0
    s.svd_calls = 0
    return s
end

"""Clear all cached contraction plans from `ctx`."""
function clear_plan_cache!(ctx::DMRGExecutionContext)
    empty!(ctx.plan_cache)
    empty!(ctx.cache_last_used)
    ctx.cache_clock = 0
    return ctx
end

function _fmt_flops(flops::Int64)::String
    f = Float64(flops)
    if f >= 1e12
        return @sprintf("%.2f TFLOP", f / 1e12)
    elseif f >= 1e9
        return @sprintf("%.2f GFLOP", f / 1e9)
    elseif f >= 1e6
        return @sprintf("%.2f MFLOP", f / 1e6)
    elseif f >= 1e3
        return @sprintf("%.2f KFLOP", f / 1e3)
    else
        return "$(flops) FLOP"
    end
end

"""
    format_stats(ctx::DMRGExecutionContext) -> String

Format a clean, human-readable summary of plan-cache hit rate, 3-tier op and FLOP
distribution, wave counts, and SVD calls.
"""
function format_stats(ctx::DMRGExecutionContext)::String
    s = ctx.stats
    lookups = s.plan_cache_hits + s.plan_cache_misses
    hit_pct = lookups > 0 ? 100.0 * s.plan_cache_hits / lookups : 0.0
    avg_waves = s.total_contractions > 0 ? s.total_waves / s.total_contractions : 0.0
    total_ops = s.tier1_large_ops + s.tier2_medium_ops + s.tier3_small_ops

    t1_pct = s.total_flops > 0 ? 100.0 * s.tier1_flops / s.total_flops : 0.0
    t2_pct = s.total_flops > 0 ? 100.0 * s.tier2_flops / s.total_flops : 0.0
    t3_pct = s.total_flops > 0 ? 100.0 * s.tier3_flops / s.total_flops : 0.0

    lines = String[
        "DMRGExecutionContext Stats [backend=$(typeof(ctx.backend))]",
        @sprintf("  Plan Cache : %d hits / %d misses (%.1f%% hit rate, %d/%d entries)",
                 s.plan_cache_hits, s.plan_cache_misses, hit_pct,
                 length(ctx.plan_cache), ctx.max_cache_entries),
        @sprintf("  Workload   : %d contractions, %d waves (avg %.2f waves/op), %d SVDs",
                 s.total_contractions, s.total_waves, avg_waves, s.svd_calls),
        @sprintf("  Total Work : %s (%d total block-GEMM ops)",
                 _fmt_flops(s.total_flops), total_ops),
        @sprintf("  Tier 1 (d>=%d): %6d ops | %12s (%5.1f%% FLOPs)",
                 ctx.large_thresh, s.tier1_large_ops, _fmt_flops(s.tier1_flops), t1_pct),
        @sprintf("  Tier 2 (%d<=d<%d): %6d ops | %12s (%5.1f%% FLOPs)",
                 ctx.small_thresh, ctx.large_thresh, s.tier2_medium_ops, _fmt_flops(s.tier2_flops), t2_pct),
        @sprintf("  Tier 3 (d<%d):  %6d ops | %12s (%5.1f%% FLOPs)",
                 ctx.small_thresh, s.tier3_small_ops, _fmt_flops(s.tier3_flops), t3_pct)
    ]
    return join(lines, "\n")
end

# ==============================================================================
# 6. Device-Resident SU(2) Tensor Interface Hooks (Extended by DMRGSU2GPUCUDAExt)
# ==============================================================================

"""Abstract supertype for device-resident SU(2) tensors (e.g. `CuSU2Tensor` in `DMRGSU2GPUCUDAExt`)."""
abstract type AbstractDeviceSU2Tensor{T<:Number} end

function _require_cuda_ext(fname::AbstractString)
    throw(ErrorException(
        "`$fname` requires an active NVIDIA GPU with `CUDA.jl` and `cuTENSOR.jl` loaded " *
        "(extension `DMRGSU2GPUCUDAExt`)."
    ))
end

"""Upload an `SU2Tensor{T}` to GPU HBM as a `CuSU2Tensor{T}` (implemented in `DMRGSU2GPUCUDAExt`)."""
to_gpu(t::SU2Tensor) = _require_cuda_ext("to_gpu")

"""Download a GPU-resident `CuSU2Tensor{T}` back to CPU `SU2Tensor{T}` (implemented in `DMRGSU2GPUCUDAExt`)."""
to_cpu(dt::AbstractDeviceSU2Tensor) = _require_cuda_ext("to_cpu")

"""GPU-resident `(2c+1)`-weighted Frobenius norm (implemented in `DMRGSU2GPUCUDAExt`)."""
cu_su2_norm(dt::AbstractDeviceSU2Tensor) = _require_cuda_ext("cu_su2_norm")

"""GPU-resident `(2c+1)`-weighted sesquilinear inner product (implemented in `DMRGSU2GPUCUDAExt`)."""
cu_su2_dot(dA::AbstractDeviceSU2Tensor, dB::AbstractDeviceSU2Tensor) = _require_cuda_ext("cu_su2_dot")

"""GPU-resident in-place `dY += α * dX` (implemented in `DMRGSU2GPUCUDAExt`)."""
cu_su2_axpy!(α::Number, dX::AbstractDeviceSU2Tensor, dY::AbstractDeviceSU2Tensor) = _require_cuda_ext("cu_su2_axpy!")

"""GPU-resident in-place `dX *= α` (implemented in `DMRGSU2GPUCUDAExt`)."""
cu_su2_scale!(α::Number, dX::AbstractDeviceSU2Tensor) = _require_cuda_ext("cu_su2_scale!")
