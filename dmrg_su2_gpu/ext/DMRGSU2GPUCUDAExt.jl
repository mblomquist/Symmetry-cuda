# Package extension for NVIDIA CUDA GPUs via CUDA.jl (v6.6) and cuTENSOR.jl (v2.9).
#
# STATUS: IMPLEMENTED FOR NVIDIA CUDA GPUs — UNVERIFIED ON REAL GPU HARDWARE
# (requires SM >= 8.0, CUDA >= 12.5, compute-sanitizer --tool memcheck exit gate).
#
# Strict RFC §4.5 compliance:
# - ZERO `cuTile.jl` code or dependencies (quarantined to post-M1 CUDA 13 experiment).
# - Single-stream M0/M1 execution on the task's active `CUDA.stream()`.
# - Physically 128B-aligned byte-backed GPU arenas (`CuVector{UInt8}`) with runtime
#   `(UInt(pointer(d_arena)) + byte_offset) % align_bytes == 0` and bounds assertions.
# - `GC.@preserve` rooting of all device arenas and wrapped `CuArray` pointer tables
#   across every `cuBLAS`, `cuTENSOR`, and `cuSOLVER` FFI call.
# - ZERO cached raw `CuPtr`s inside plans or caches.
# - `cuTENSOR` v2.9 helper defaults to `CUTENSOR_JIT_MODE_NONE` with explicit
#   `CUTENSOR_STATUS_NOT_SUPPORTED` fallback to `CUDA.CUBLAS.gemm!`, externally
#   pooled scratch workspace, and never mutates the shared handle's plan cache.
# - Explicit `CUDA.synchronize()` before every D2H readback.

module DMRGSU2GPUCUDAExt

using DMRGSU2GPU
using PoCSU2GPU
using CUDA
using CUDA.CUBLAS
using CUDA.CUSOLVER
using cuTENSOR
using LinearAlgebra

import DMRGSU2GPU: AbstractDeviceSU2Tensor, DMRGExecutionContext, classify_gemm_tier
import DMRGSU2GPU: to_gpu, to_cpu, cu_su2_norm, cu_su2_dot, cu_su2_axpy!, cu_su2_scale!

export CuSU2Tensor, to_gpu, to_cpu, similar_gpu, copy_gpu
export cu_su2_norm, cu_su2_dot, cu_su2_axpy!, cu_su2_scale!

# ==============================================================================
# 1. Runtime Detection & Pooled Single-Stream Device State
# ==============================================================================

_is_cuda_functional() = CUDA.functional()

function _detect_cuda_runtime()
    if !CUDA.functional()
        return (
            cuda_extension_loaded = true,
            cuda_functional = false,
            driver_version = nothing,
            runtime_version = nothing,
            capability = nothing,
            grouped_gemm_supported = false,
            note = "CUDA.jl + cuTENSOR.jl loaded but CUDA.functional() == false"
        )
    end
    dev = CUDA.device()
    return (
        cuda_extension_loaded = true,
        cuda_functional = true,
        driver_version = CUDA.driver_version(),
        runtime_version = CUDA.runtime_version(),
        capability = CUDA.capability(dev),
        device_name = CUDA.name(dev),
        grouped_gemm_supported = CUDA.runtime_version() >= v"12.5",
        note = "CUDA functional (DMRGSU2GPUCUDAExt)"
    )
end

"""
Externally pooled per-context GPU scratch state (RFC §4.5 Rule 3).
Contains ZERO cached `CuPtr`s — only a reusable byte workspace on the active stream.
"""
mutable struct CUDADeviceState
    workspace::CuVector{UInt8}
    align_req::Int
end

function _get_device_state!(ctx::DMRGExecutionContext)::CUDADeviceState
    if ctx.device_state isa CUDADeviceState
        return ctx.device_state
    end
    state = CUDADeviceState(CuVector{UInt8}(undef, 0), DEFAULT_GPU_ALIGNMENT)
    ctx.device_state = state
    return state
end

function _ensure_workspace!(state::CUDADeviceState, nbytes::Integer)::CuVector{UInt8}
    nb = Int(nbytes)
    if nb > length(state.workspace)
        # Grow geometrically to avoid repeated allocations on the single stream
        alloc_bytes = max(nb, max(4096, 2 * length(state.workspace)))
        state.workspace = CuVector{UInt8}(undef, alloc_bytes)
    end
    return nb == 0 ? view(state.workspace, 1:0) : view(state.workspace, 1:nb)
end

# ==============================================================================
# 2. Physical Alignment, Bounds & Non-Aliasing Guards (RFC §4.5 Rules 1 & 2)
# ==============================================================================

@inline function _cu_block_ptr(
    d_arena::CuVector{UInt8},
    byte_offset::Int,
    block_bytes::Int,
    align::Int,
    ::Type{T}
)::CuPtr{T} where {T}
    byte_offset >= 0 || throw(BoundsError("Negative GPU byte_offset $byte_offset"))
    block_bytes >= 0 || throw(ArgumentError("Negative GPU block_bytes $block_bytes"))
    byte_offset + block_bytes <= length(d_arena) ||
        throw(BoundsError(
            "GPU block [$byte_offset, $(byte_offset + block_bytes)) exceeds device arena length $(length(d_arena))"
        ))
    if block_bytes == 0
        return CuPtr{T}(UInt(0))
    end
    phys = UInt(pointer(d_arena)) + UInt(byte_offset)
    phys % UInt(align) == 0 ||
        throw(ArgumentError(
            "GPU physical alignment violation: addr=0x$(string(phys, base=16)) not divisible by $align bytes"
        ))
    return CuPtr{T}(phys)
end

function _cu_arenas_overlap(a::CuVector{UInt8}, b::CuVector{UInt8})::Bool
    (isempty(a) || isempty(b)) && return false
    a_lo = UInt(pointer(a))
    a_hi = a_lo + UInt(length(a))
    b_lo = UInt(pointer(b))
    b_hi = b_lo + UInt(length(b))
    return (a_lo < b_hi) && (b_lo < a_hi)
end

function _assert_cu_non_aliasing(dC, dA, dB)
    (dC === dA || _cu_arenas_overlap(dC.d_arena, dA.d_arena)) &&
        throw(ArgumentError("GPU output tensor dC aliases input tensor dA"))
    (dC === dB || _cu_arenas_overlap(dC.d_arena, dB.d_arena)) &&
        throw(ArgumentError("GPU output tensor dC aliases input tensor dB"))
    return true
end

# ==============================================================================
# 3. Device-Resident CuSU2Tensor{T} & GPU-Resident SU(2) Lanczos Vector Ops
# ==============================================================================

"""
    CuSU2Tensor{T<:Number}

Device-resident SU(2) symmetric tensor backed by a single physically 128B-aligned
`CuVector{UInt8}` arena in GPU HBM. Eliminates per-Lanczos-iteration H2D/D2H PCIe
transfers for Krylov vectors and environments.
"""
struct CuSU2Tensor{T<:Number} <: AbstractDeviceSU2Tensor{T}
    codomain::Vector{SU2Space}
    domain::Vector{SU2Space}
    blocks::Vector{BlockMeta}
    block_index::Dict{Tuple{FusionTree, FusionTree}, Int}
    d_arena::CuVector{UInt8}
    align_bytes::Int
end

Base.eltype(::CuSU2Tensor{T}) where {T} = T
PoCSU2GPU.ncod(dt::CuSU2Tensor) = length(dt.codomain)
PoCSU2GPU.ndom(dt::CuSU2Tensor) = length(dt.domain)
PoCSU2GPU.rank(dt::CuSU2Tensor) = length(dt.codomain) + length(dt.domain)
PoCSU2GPU.nblocks(dt::CuSU2Tensor) = length(dt.blocks)

"""Upload host `SU2Tensor{T}` to a physically aligned GPU-resident `CuSU2Tensor{T}`."""
function to_gpu(t::SU2Tensor{T})::CuSU2Tensor{T} where {T<:Number}
    CUDA.functional() ||
        throw(ErrorException("to_gpu requires a functional NVIDIA CUDA GPU"))
    align_b = t.arena.align_bytes
    d_arena = isempty(t.arena.bytes) ? CuVector{UInt8}(undef, 0) : CuVector{UInt8}(t.arena.bytes)
    if !isempty(d_arena)
        base_phys = UInt(pointer(d_arena))
        base_phys % UInt(align_b) == 0 ||
            throw(ArgumentError(
                "GPU base allocation addr=0x$(string(base_phys, base=16)) not divisible by $align_b bytes"
            ))
    end
    return CuSU2Tensor{T}(
        copy(t.codomain),
        copy(t.domain),
        copy(t.blocks),
        copy(t.block_index),
        d_arena,
        align_b
    )
end

"""Download GPU-resident `CuSU2Tensor{T}` back to host `SU2Tensor{T}` with explicit `CUDA.synchronize()`."""
function to_cpu(dt::CuSU2Tensor{T})::SU2Tensor{T} where {T<:Number}
    CUDA.functional() ||
        throw(ErrorException("to_cpu requires a functional NVIDIA CUDA GPU"))
    CUDA.synchronize()
    out = SU2Tensor{T}(copy(dt.codomain), copy(dt.domain); req_align=dt.align_bytes, zero_init=false)
    length(out.arena.bytes) == length(dt.d_arena) ||
        throw(DimensionMismatch(
            "Device arena byte length ($(length(dt.d_arena))) does not match host tensor arena ($(length(out.arena.bytes)))"
        ))
    if !isempty(dt.d_arena)
        copyto!(out.arena.bytes, Array(dt.d_arena))
    end
    return out
end

"""Allocate an uninitialized or zero-filled `CuSU2Tensor{T}` with identical block layout on GPU."""
function similar_gpu(dt::CuSU2Tensor{T}; zero_init::Bool=true)::CuSU2Tensor{T} where {T<:Number}
    d_arena = CuVector{UInt8}(undef, length(dt.d_arena))
    if zero_init && !isempty(d_arena)
        fill!(d_arena, 0x00)
    end
    return CuSU2Tensor{T}(
        copy(dt.codomain), copy(dt.domain),
        copy(dt.blocks), copy(dt.block_index),
        d_arena, dt.align_bytes
    )
end

"""Device-to-device deep copy of `CuSU2Tensor{T}` staying strictly in GPU HBM."""
function copy_gpu(dt::CuSU2Tensor{T})::CuSU2Tensor{T} where {T<:Number}
    return CuSU2Tensor{T}(
        copy(dt.codomain), copy(dt.domain),
        copy(dt.blocks), copy(dt.block_index),
        copy(dt.d_arena), dt.align_bytes
    )
end

"""
    cu_su2_norm(dt::CuSU2Tensor{T}) -> Float64

GPU-resident `(2c+1)`-weighted Frobenius norm `sqrt(sum_c (2c+1) * ||d_block||_F^2)`
computed via `CUDA.CUBLAS.nrm2` per block without transferring tensor data to host.
"""
function cu_su2_norm(dt::CuSU2Tensor{T})::Float64 where {T<:Number}
    acc = 0.0
    GC.@preserve dt begin
        for bm in dt.blocks
            nelems = bm.nrows * bm.ncols
            nelems == 0 && continue
            ptr = _cu_block_ptr(dt.d_arena, bm.byte_offset, bm.nbytes, dt.align_bytes, T)
            v = unsafe_wrap(CuArray, ptr, (nelems,))
            nrm = GC.@preserve v CUDA.CUBLAS.nrm2(nelems, v)
            acc += Float64(dim(bm.coupled)) * (Float64(nrm)^2)
        end
    end
    return sqrt(acc)
end

"""
    cu_su2_dot(dA::CuSU2Tensor{T}, dB::CuSU2Tensor{T}) -> T

GPU-resident `(2c+1)`-weighted sesquilinear inner product `⟨dA, dB⟩` (conjugate-linear
in `dA`, matching `LinearAlgebra.dot`) using `CUDA.CUBLAS.dotc` (complex) / `dot` (real).
"""
function cu_su2_dot(dA::CuSU2Tensor{T}, dB::CuSU2Tensor{T})::T where {T<:Number}
    (dA.codomain == dB.codomain && dA.domain == dB.domain) ||
        throw(DimensionMismatch("cu_su2_dot requires identical codomain and domain spaces"))
    acc = zero(T)
    GC.@preserve dA dB begin
        for bmA in dA.blocks
            nelems = bmA.nrows * bmA.ncols
            nelems == 0 && continue
            idxB = get(dB.block_index, (bmA.f_cod, bmA.f_dom), 0)
            idxB == 0 && continue
            bmB = dB.blocks[idxB]
            ptrA = _cu_block_ptr(dA.d_arena, bmA.byte_offset, bmA.nbytes, dA.align_bytes, T)
            ptrB = _cu_block_ptr(dB.d_arena, bmB.byte_offset, bmB.nbytes, dB.align_bytes, T)
            vA = unsafe_wrap(CuArray, ptrA, (nelems,))
            vB = unsafe_wrap(CuArray, ptrB, (nelems,))
            val = GC.@preserve vA vB begin
                if T <: Complex
                    CUDA.CUBLAS.dotc(nelems, vA, vB)
                else
                    CUDA.CUBLAS.dot(nelems, vA, vB)
                end
            end
            acc += T(dim(bmA.coupled)) * val
        end
    end
    return acc
end

"""
    cu_su2_axpy!(α::Number, dX::CuSU2Tensor{T}, dY::CuSU2Tensor{T}) -> CuSU2Tensor{T}

GPU-resident in-place update `dY += α * dX` directly in GPU HBM via `CUDA.CUBLAS.axpy!`.
"""
function cu_su2_axpy!(α::Number, dX::CuSU2Tensor{T}, dY::CuSU2Tensor{T})::CuSU2Tensor{T} where {T<:Number}
    (dX.codomain == dY.codomain && dX.domain == dY.domain) ||
        throw(DimensionMismatch("cu_su2_axpy! requires identical codomain and domain spaces"))
    αT = convert(T, α)
    iszero(αT) && return dY
    GC.@preserve dX dY begin
        for bmX in dX.blocks
            nelems = bmX.nrows * bmX.ncols
            nelems == 0 && continue
            idxY = get(dY.block_index, (bmX.f_cod, bmX.f_dom), 0)
            idxY == 0 && continue
            bmY = dY.blocks[idxY]
            ptrX = _cu_block_ptr(dX.d_arena, bmX.byte_offset, bmX.nbytes, dX.align_bytes, T)
            ptrY = _cu_block_ptr(dY.d_arena, bmY.byte_offset, bmY.nbytes, dY.align_bytes, T)
            vX = unsafe_wrap(CuArray, ptrX, (nelems,))
            vY = unsafe_wrap(CuArray, ptrY, (nelems,))
            GC.@preserve vX vY begin
                CUDA.CUBLAS.axpy!(nelems, αT, vX, vY)
            end
        end
    end
    return dY
end

"""
    cu_su2_scale!(α::Number, dX::CuSU2Tensor{T}) -> CuSU2Tensor{T}

GPU-resident in-place scaling `dX *= α` directly in GPU HBM via `CUDA.CUBLAS.scal!`.
"""
function cu_su2_scale!(α::Number, dX::CuSU2Tensor{T})::CuSU2Tensor{T} where {T<:Number}
    αT = convert(T, α)
    GC.@preserve dX begin
        for bm in dX.blocks
            nelems = bm.nrows * bm.ncols
            nelems == 0 && continue
            ptrX = _cu_block_ptr(dX.d_arena, bm.byte_offset, bm.nbytes, dX.align_bytes, T)
            vX = unsafe_wrap(CuArray, ptrX, (nelems,))
            GC.@preserve vX begin
                CUDA.CUBLAS.scal!(nelems, αT, vX)
            end
        end
    end
    return dX
end

# ==============================================================================
# 4. cuTENSOR v2.9 Large-Block Contraction Helper (RFC §4.5 Rule 3)
# ==============================================================================

"""
    _cutensor_v2_contract_block!(ctx, transA, transB, alpha, dA_mat, dB_mat, beta, dC_mat)

Execute a single large multiplicity block contraction `dC = alpha * op(dA) * op(dB) + beta * dC`
through the `cuTENSOR` v2.9 `CuTensor` / `plan_contraction` API:
- Defaults strictly to `cuTENSOR.CUTENSOR_JIT_MODE_NONE` (no 1–8 s runtime JIT stalls).
- Reuses externally pooled per-stream scratch workspace from `ctx.device_state`.
- Never calls `cutensorHandleResizePlanCache` on the shared `cuTENSOR.handle()`.
- Falls back cleanly to `CUDA.CUBLAS.gemm!` if `cuTENSOR` returns `CUTENSOR_STATUS_NOT_SUPPORTED`.
"""
function _cutensor_v2_contract_block!(
    ctx::DMRGExecutionContext,
    transA::Char,
    transB::Char,
    alpha::T,
    dA_mat::CuMatrix{T},
    dB_mat::CuMatrix{T},
    beta::T,
    dC_mat::CuMatrix{T}
) where {T<:Number}
    indsA = transA == 'N' ? Int32[1, 3] : Int32[3, 1]
    indsB = transB == 'N' ? Int32[3, 2] : Int32[2, 3]
    indsC = Int32[1, 2]

    opA = transA == 'C' ? cuTENSOR.CUTENSOR_OP_CONJ : cuTENSOR.CUTENSOR_OP_IDENTITY
    opB = transB == 'C' ? cuTENSOR.CUTENSOR_OP_CONJ : cuTENSOR.CUTENSOR_OP_IDENTITY
    opC = cuTENSOR.CUTENSOR_OP_IDENTITY
    opOut = cuTENSOR.CUTENSOR_OP_IDENTITY

    state = _get_device_state!(ctx)

    try
        ctA = cuTENSOR.CuTensor(dA_mat, indsA)
        ctB = cuTENSOR.CuTensor(dB_mat, indsB)
        ctC = cuTENSOR.CuTensor(dC_mat, indsC)

        plan = cuTENSOR.plan_contraction(
            ctA, ctB, ctC;
            opA=opA, opB=opB, opC=opC, opOut=opOut,
            jit=cuTENSOR.CUTENSOR_JIT_MODE_NONE
        )
        ws_bytes = hasproperty(plan, :workspace_size) ? Int(plan.workspace_size) : 0
        ws = _ensure_workspace!(state, ws_bytes)

        GC.@preserve dA_mat dB_mat dC_mat ctA ctB ctC ws begin
            cuTENSOR.contract!(plan, alpha, dA_mat, dB_mat, beta, dC_mat; workspace=ws)
        end
        return dC_mat
    catch err
        if err isa cuTENSOR.CUTENSORError && err.code == cuTENSOR.CUTENSOR_STATUS_NOT_SUPPORTED
            # RFC §4.5 Rule 3: graceful fallback to cuBLAS GEMM on CUTENSOR_STATUS_NOT_SUPPORTED
            GC.@preserve dA_mat dB_mat dC_mat begin
                CUDA.CUBLAS.gemm!(transA, transB, alpha, dA_mat, dB_mat, beta, dC_mat)
            end
            return dC_mat
        end
        rethrow()
    end
end

# ==============================================================================
# 5. 3-Tier GPU Contraction Dispatcher (_execute_gpu_dmrg_plan!)
# ==============================================================================

"""
    _execute_gpu_dmrg_plan!(ctx, dC::CuSU2Tensor{T}, dA::CuSU2Tensor{T},
                            dB::CuSU2Tensor{T}, plan::ContractionPlan{T})

Device-resident single-stream execution of a pointer-free `ContractionPlan`:
- Enforces non-aliasing, physical 128B alignment, arena bounds, and `GC.@preserve` rooting.
- Zero-fills all `plan.zero_fill_blocks` directly on device.
- Per wave:
  - Real (`Float32`/`Float64`) on CUDA >= 12.5: single-launch `CUDA.CUBLAS.gemm_grouped_batched!`
    with per-group `alpha`/`beta`.
  - Complex (`ComplexF32`/`ComplexF64`) or CUDA < 12.5:
    - Tier 1 large blocks (`d >= ctx.large_thresh`): direct `CUDA.CUBLAS.gemm!`
    - Tier 2 / Tier 3 blocks: exact `(transA, transB, M, N, K, alpha, beta)` buckets
      dispatched via `CUDA.CUBLAS.gemm_batched!` (or `gemm!` for singleton buckets).
"""
function _execute_gpu_dmrg_plan!(
    ctx::DMRGExecutionContext,
    dC::CuSU2Tensor{T},
    dA::CuSU2Tensor{T},
    dB::CuSU2Tensor{T},
    plan::ContractionPlan{T}
)::CuSU2Tensor{T} where {T<:Number}
    _assert_cu_non_aliasing(dC, dA, dB)

    alignA = dA.align_bytes
    alignB = dB.align_bytes
    alignC = dC.align_bytes

    # Explicitly zero-fill output blocks with in-degree 0 directly on device
    for cid in plan.zero_fill_blocks
        bmC = dC.blocks[cid]
        _cu_block_ptr(dC.d_arena, bmC.byte_offset, bmC.nbytes, alignC, T)
        bmC.nbytes == 0 && continue
        fill!(view(dC.d_arena, (bmC.byte_offset + 1):(bmC.byte_offset + bmC.nbytes)), 0x00)
    end

    use_grouped_real = (T <: Union{Float32, Float64}) && (CUDA.runtime_version() >= v"12.5")

    GC.@preserve dA dB dC begin
        for wave in plan.waves
            isempty(wave) && continue

            if use_grouped_real
                # Single kernel launch per conflict-free wave with per-group alpha/beta
                transA_v = Vector{Char}(undef, length(wave))
                transB_v = Vector{Char}(undef, length(wave))
                alpha_v  = Vector{T}(undef, length(wave))
                beta_v   = Vector{T}(undef, length(wave))
                As = Vector{CuMatrix{T}}(undef, length(wave))
                Bs = Vector{CuMatrix{T}}(undef, length(wave))
                Cs = Vector{CuMatrix{T}}(undef, length(wave))

                for (idx, op) in enumerate(wave)
                    bmA = dA.blocks[op.a_block_id]
                    bmB = dB.blocks[op.b_block_id]
                    bmC = dC.blocks[op.c_block_id]
                    transA_v[idx] = op.transA
                    transB_v[idx] = op.transB
                    alpha_v[idx]  = op.alpha
                    beta_v[idx]   = op.beta
                    As[idx] = unsafe_wrap(
                        CuArray,
                        _cu_block_ptr(dA.d_arena, op.a_byte_offset, bmA.nbytes, alignA, T),
                        (bmA.nrows, bmA.ncols)
                    )
                    Bs[idx] = unsafe_wrap(
                        CuArray,
                        _cu_block_ptr(dB.d_arena, op.b_byte_offset, bmB.nbytes, alignB, T),
                        (bmB.nrows, bmB.ncols)
                    )
                    Cs[idx] = unsafe_wrap(
                        CuArray,
                        _cu_block_ptr(dC.d_arena, op.c_byte_offset, bmC.nbytes, alignC, T),
                        (bmC.nrows, bmC.ncols)
                    )
                end

                GC.@preserve As Bs Cs begin
                    CUDA.CUBLAS.gemm_grouped_batched!(
                        transA_v, transB_v, alpha_v, As, Bs, beta_v, Cs
                    )
                end
            else
                # Complex (or CUDA < 12.5): Tier 1 direct gemm!, Tier 2/3 exact uniform-scalar buckets
                buckets = Dict{Tuple{Char, Char, Int, Int, Int, T, T}, Vector{Int}}()

                for (i, op) in enumerate(wave)
                    tier = classify_gemm_tier(op; large_thresh=ctx.large_thresh, small_thresh=ctx.small_thresh)
                    if tier === :tier1_large
                        bmA = dA.blocks[op.a_block_id]
                        bmB = dB.blocks[op.b_block_id]
                        bmC = dC.blocks[op.c_block_id]
                        MA = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dA.d_arena, op.a_byte_offset, bmA.nbytes, alignA, T),
                            (bmA.nrows, bmA.ncols)
                        )
                        MB = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dB.d_arena, op.b_byte_offset, bmB.nbytes, alignB, T),
                            (bmB.nrows, bmB.ncols)
                        )
                        MC = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dC.d_arena, op.c_byte_offset, bmC.nbytes, alignC, T),
                            (bmC.nrows, bmC.ncols)
                        )
                        GC.@preserve MA MB MC begin
                            CUDA.CUBLAS.gemm!(op.transA, op.transB, op.alpha, MA, MB, op.beta, MC)
                        end
                    else
                        key = (op.transA, op.transB, op.M, op.N, op.K, op.alpha, op.beta)
                        push!(get!(buckets, key, Int[]), i)
                    end
                end

                for ((tA, tB, _, _, _, α, β), idxs) in buckets
                    if length(idxs) == 1
                        op = wave[idxs[1]]
                        bmA = dA.blocks[op.a_block_id]
                        bmB = dB.blocks[op.b_block_id]
                        bmC = dC.blocks[op.c_block_id]
                        MA = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dA.d_arena, op.a_byte_offset, bmA.nbytes, alignA, T),
                            (bmA.nrows, bmA.ncols)
                        )
                        MB = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dB.d_arena, op.b_byte_offset, bmB.nbytes, alignB, T),
                            (bmB.nrows, bmB.ncols)
                        )
                        MC = unsafe_wrap(
                            CuArray,
                            _cu_block_ptr(dC.d_arena, op.c_byte_offset, bmC.nbytes, alignC, T),
                            (bmC.nrows, bmC.ncols)
                        )
                        GC.@preserve MA MB MC begin
                            CUDA.CUBLAS.gemm!(tA, tB, α, MA, MB, β, MC)
                        end
                    else
                        As = Vector{CuMatrix{T}}(undef, length(idxs))
                        Bs = Vector{CuMatrix{T}}(undef, length(idxs))
                        Cs = Vector{CuMatrix{T}}(undef, length(idxs))
                        for (bi, wi) in enumerate(idxs)
                            op = wave[wi]
                            bmA = dA.blocks[op.a_block_id]
                            bmB = dB.blocks[op.b_block_id]
                            bmC = dC.blocks[op.c_block_id]
                            As[bi] = unsafe_wrap(
                                CuArray,
                                _cu_block_ptr(dA.d_arena, op.a_byte_offset, bmA.nbytes, alignA, T),
                                (bmA.nrows, bmA.ncols)
                            )
                            Bs[bi] = unsafe_wrap(
                                CuArray,
                                _cu_block_ptr(dB.d_arena, op.b_byte_offset, bmB.nbytes, alignB, T),
                                (bmB.nrows, bmB.ncols)
                            )
                            Cs[bi] = unsafe_wrap(
                                CuArray,
                                _cu_block_ptr(dC.d_arena, op.c_byte_offset, bmC.nbytes, alignC, T),
                                (bmC.nrows, bmC.ncols)
                            )
                        end
                        GC.@preserve As Bs Cs begin
                            CUDA.CUBLAS.gemm_batched!(tA, tB, α, As, Bs, β, Cs)
                        end
                    end
                end
            end
        end
    end

    return dC
end

"""Host-tensor entry point invoked by `dmrg_contract` when `ctx.backend isa CUDABackend`."""
function _execute_gpu_dmrg_plan!(
    ctx::DMRGExecutionContext,
    C::SU2Tensor{T},
    A::SU2Tensor{T},
    B::SU2Tensor{T},
    plan::ContractionPlan{T}
)::SU2Tensor{T} where {T<:Number}
    if !CUDA.functional()
        if ctx.backend isa CUDABackend && ctx.backend.allow_cpu_fallback
            return execute_plan!(CPUBackend(), C, A, B, plan)
        end
        throw(ErrorException(
            "CUDABackend requested in _execute_gpu_dmrg_plan!, but CUDA.functional() == false " *
            "(pass CUDABackend(allow_cpu_fallback=true) to opt into CPU fallback)."
        ))
    end

    verify_plan_contracts(C, A, B, plan)

    dA = to_gpu(A)
    dB = to_gpu(B)
    dC = to_gpu(C)

    _execute_gpu_dmrg_plan!(ctx, dC, dA, dB, plan)

    CUDA.synchronize()
    if !isempty(dC.d_arena)
        copyto!(C.arena.bytes, Array(dC.d_arena))
    end
    return C
end

# ==============================================================================
# 6. GPU Per-Sector SVD with Single Batched Singular-Value Sync (_gpu_su2_svd)
# ==============================================================================

"""
Compute thin SVD `dM ≈ dU * diag(dS) * dVt` on GPU using `CUDA.CUSOLVER.gesvd!('S', 'S', ...)`.
Automatically handles `m < n` via GPU adjoint (since cuSOLVER `gesvd` requires `m >= n`),
with `JacobiAlgorithm` / `QRAlgorithm` fallback if `gesvd!` encounters convergence errors.
"""
function _cusolver_svd_sector(dM::CuMatrix{T}) where {T<:Number}
    m, n = size(dM)
    try
        if m >= n
            dU, dS, dVt = CUDA.CUSOLVER.gesvd!('S', 'S', copy(dM))
            return dU, dS, dVt
        else
            # cuSOLVER gesvd requires rows >= cols: factorize dM' = V * S * U'
            dV_tmp, dS, dUt_tmp = CUDA.CUSOLVER.gesvd!('S', 'S', CuMatrix{T}(adjoint(dM)))
            dU  = CuMatrix{T}(adjoint(dUt_tmp))
            dVt = CuMatrix{T}(adjoint(dV_tmp))
            return dU, dS, dVt
        end
    catch err
        # Fallback 1: JacobiAlgorithm (checks internal d_info convergence)
        try
            F = CUDA.CUSOLVER.svd!(copy(dM); full=false, alg=CUDA.CUSOLVER.JacobiAlgorithm())
            return F.U, F.S, F.Vt
        catch
            # Fallback 2: QRAlgorithm
            F = CUDA.CUSOLVER.svd!(copy(dM); full=false, alg=CUDA.CUSOLVER.QRAlgorithm())
            return F.U, F.S, F.Vt
        end
    end
end

"""Fallback sector SVD re-run when batched D2H validation detects non-finite singular values."""
function _cusolver_svd_fallback_sector(dM::CuMatrix{T}) where {T<:Number}
    R = real(T)
    for alg in (CUDA.CUSOLVER.JacobiAlgorithm(), CUDA.CUSOLVER.QRAlgorithm())
        try
            F = CUDA.CUSOLVER.svd!(copy(dM); full=false, alg=alg)
            CUDA.synchronize()
            hS = Vector{R}(Array(F.S))
            if all(isfinite, hS) && all(x -> x >= zero(R), hS)
                return F.U, hS, F.Vt
            end
        catch
            continue
        end
    end
    throw(ErrorException(
        "CUDA.CUSOLVER SVD failed to converge (non-finite singular values / non-zero d_info) for sector matrix of size $(size(dM))"
    ))
end

"""
    _gpu_su2_svd(ctx::DMRGExecutionContext, t::SU2Tensor{T};
                 maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=false) -> SU2SVDResult

GPU per-sector `(2c+1)`-weighted SU(2) SVD:
1. Uploads `t` once to GPU HBM and packs each coupled sector `c` directly D2D into
   contiguous `CuMatrix{T}` sector matrices `dM_c`.
2. Factorizes all sectors on GPU via `CUDA.CUSOLVER.gesvd!('S', 'S', ...)` (with
   `m < n` adjoint handling and `JacobiAlgorithm`/`QRAlgorithm` convergence fallback).
3. Performs a SINGLE batched tiny D2H sync of all sector singular values per bond
   (verifying finite convergence across all sectors).
4. Computes exact global `(2c+1)`-weighted deterministic truncation (no multiplet splitting,
   matching `PoCSU2GPU.su2_svd` bit-for-bit).
5. Packs kept `U` and `Vt` blocks into physically aligned device byte arenas, transfers
   only the truncated factors back to host after `CUDA.synchronize()`, and returns `SU2SVDResult`.
"""
function _gpu_su2_svd(
    ctx::DMRGExecutionContext,
    t::SU2Tensor{T};
    maxdim::Union{Int, Nothing}=nothing,
    cutoff::Float64=0.0,
    keep_at_least_one_multiplet::Bool=false
) where {T<:Number}
    if !CUDA.functional()
        if ctx.backend isa CUDABackend && ctx.backend.allow_cpu_fallback
            return su2_svd(
                t;
                maxdim=maxdim, cutoff=cutoff,
                keep_at_least_one_multiplet=keep_at_least_one_multiplet
            )
        end
        throw(ErrorException(
            "CUDABackend requested in _gpu_su2_svd, but CUDA.functional() == false " *
            "(pass CUDABackend(allow_cpu_fallback=true) to explicitly opt into CPU fallback)."
        ))
    end

    R = real(T)
    sectors = sort!(unique([bm.coupled for bm in t.blocks]))

    # Fast path for empty tensor
    if isempty(sectors)
        V_empty = SU2Space(Pair{SU2Irrep, Int}[]; isdual=false)
        U_empty = SU2Tensor{T}(copy(t.codomain), [V_empty]; req_align=t.req_align, zero_init=true)
        S_empty = SU2Tensor{T}([V_empty], [V_empty]; req_align=t.req_align, zero_init=true)
        Vt_empty = SU2Tensor{T}([V_empty], copy(t.domain); req_align=t.req_align, zero_init=true)
        return SU2SVDResult{T, R}(U_empty, Pair{SU2Irrep, Vector{R}}[], S_empty, Vt_empty, 0.0, 0.0, 0)
    end

    dt = to_gpu(t)

    # Step 1 & 2: Pack sector matrices D2D on GPU and launch cuSOLVER SVDs
    sector_records = NamedTuple[]
    dS_parts = CuVector{R}[]
    s_offsets = Int[]
    total_s_len = 0

    GC.@preserve dt begin
        for c in sectors
            fcods = all_fusion_trees(t.codomain, c)
            fdoms = all_fusion_trees(t.domain, c)
            row_sizes = [isempty(t.codomain) ? 1 : prod(multiplicity(t.codomain[i], f.uncoupled[i]) for i in 1:ncod(t)) for f in fcods]
            col_sizes = [isempty(t.domain) ? 1 : prod(multiplicity(t.domain[i], f.uncoupled[i]) for i in 1:ndom(t)) for f in fdoms]
            D_cod, D_dom = sum(row_sizes), sum(col_sizes)
            (D_cod == 0 || D_dom == 0) && continue

            dM_c = CUDA.zeros(T, D_cod, D_dom)
            r_off = 0
            for (ri, f1) in enumerate(fcods)
                rs = row_sizes[ri]
                c_off = 0
                for (ci, f2) in enumerate(fdoms)
                    cs = col_sizes[ci]
                    idx = get(dt.block_index, (f1, f2), 0)
                    if idx != 0
                        bm = dt.blocks[idx]
                        ptr = _cu_block_ptr(dt.d_arena, bm.byte_offset, bm.nbytes, dt.align_bytes, T)
                        d_blk = unsafe_wrap(CuArray, ptr, (bm.nrows, bm.ncols))
                        GC.@preserve d_blk begin
                            view(dM_c, (r_off + 1):(r_off + rs), (c_off + 1):(c_off + cs)) .= d_blk
                        end
                    end
                    c_off += cs
                end
                r_off += rs
            end

            dU_c, dS_c, dVt_c = _cusolver_svd_sector(dM_c)
            dS_vec = dS_c isa CuVector{R} ? dS_c : CuVector{R}(dS_c)
            push!(dS_parts, dS_vec)
            push!(s_offsets, total_s_len)
            s_len = length(dS_vec)
            total_s_len += s_len

            push!(sector_records, (
                c = c,
                dM = dM_c,
                dU = dU_c,
                dVt = dVt_c,
                s_len = s_len,
                fcods = fcods,
                fdoms = fdoms,
                row_sizes = row_sizes,
                col_sizes = col_sizes
            ))
        end
    end

    # Step 3: SINGLE tiny batched D2H sync of all singular values per bond
    dS_all = CuVector{R}(undef, total_s_len)
    for (idx, dS_vec) in enumerate(dS_parts)
        off = s_offsets[idx]
        len = length(dS_vec)
        len > 0 && copyto!(view(dS_all, (off + 1):(off + len)), dS_vec)
    end
    CUDA.synchronize()
    hS_all = total_s_len > 0 ? Vector{R}(Array(dS_all)) : R[]

    # Verify convergence (finite non-negative singular values); fallback per-sector if needed
    sector_gpu_factors = Dict{SU2Irrep, Tuple{CuMatrix{T}, Vector{R}, CuMatrix{T}, Vector{FusionTree}, Vector{FusionTree}, Vector{Int}, Vector{Int}}}()
    candidates = Tuple{Float64, Int, Int, Int}[] # (σ, d_c, two_j, k)

    for (idx, rec) in enumerate(sector_records)
        off = s_offsets[idx]
        S_c = hS_all[(off + 1):(off + rec.s_len)]
        dU_c, dVt_c = rec.dU, rec.dVt

        if !all(isfinite, S_c) || any(x -> x < zero(R), S_c)
            dU_c, S_c, dVt_c = _cusolver_svd_fallback_sector(rec.dM)
        end

        sector_gpu_factors[rec.c] = (dU_c, S_c, dVt_c, rec.fcods, rec.fdoms, rec.row_sizes, rec.col_sizes)
        dc = dim(rec.c)
        for (k, σ) in enumerate(S_c)
            push!(candidates, (Float64(σ), dc, rec.c.two_j, k))
        end
    end

    # Step 4: Exact global (2c+1)-weighted deterministic truncation (matching PoCSU2GPU.su2_svd)
    sort!(candidates; by=x -> (-x[1], x[3], x[4]))
    total_norm_sq = sum((Float64(dc) * σ^2 for (σ, dc, _, _) in candidates); init=0.0)

    cutoff_drop = Set{Tuple{Int, Int}}()
    if cutoff > 0.0 && total_norm_sq > 0.0
        tail_acc = 0.0
        for (σ, dc, tj, k) in reverse(candidates)
            w_sq = Float64(dc) * σ^2
            if (tail_acc + w_sq) / total_norm_sq <= cutoff
                tail_acc += w_sq
                push!(cutoff_drop, (tj, k))
            else
                break
            end
        end
    end

    kept_set = Set{Tuple{Int, Int}}()
    kept_dense = 0
    discarded_sq = 0.0

    for (σ, dc, tj, k) in candidates
        if (tj, k) in cutoff_drop
            discarded_sq += Float64(dc) * σ^2
            continue
        end
        if maxdim === nothing || kept_dense + dc <= maxdim
            push!(kept_set, (tj, k))
            kept_dense += dc
        elseif keep_at_least_one_multiplet && isempty(kept_set)
            push!(kept_set, (tj, k))
            kept_dense += dc
        else
            discarded_sq += Float64(dc) * σ^2
        end
    end

    bond_pairs = Pair{SU2Irrep, Int}[]
    kept_s_sectors = Pair{SU2Irrep, Vector{R}}[]
    kept_indices = Dict{SU2Irrep, Vector{Int}}()

    for c in sectors
        haskey(sector_gpu_factors, c) || continue
        (_, S_c, _, _, _, _, _) = sector_gpu_factors[c]
        ks = [k for k in 1:length(S_c) if (c.two_j, k) in kept_set]
        if !isempty(ks)
            push!(bond_pairs, c => length(ks))
            push!(kept_s_sectors, c => S_c[ks])
            kept_indices[c] = ks
        end
    end

    # Step 5: Pack truncated U, Vt blocks on GPU into aligned arenas, then single D2H copy
    V_bond = SU2Space(bond_pairs; isdual=false)
    U_t  = SU2Tensor{T}(copy(t.codomain), [V_bond]; req_align=t.req_align, zero_init=true)
    S_t  = SU2Tensor{T}([V_bond], [V_bond]; req_align=t.req_align, zero_init=true)
    Vt_t = SU2Tensor{T}([V_bond], copy(t.domain); req_align=t.req_align, zero_init=true)

    dU_arena  = CUDA.zeros(UInt8, length(U_t.arena.bytes))
    dVt_arena = CUDA.zeros(UInt8, length(Vt_t.arena.bytes))
    alignU  = U_t.arena.align_bytes
    alignVt = Vt_t.arena.align_bytes

    GC.@preserve dU_arena dVt_arena begin
        for (c, ks) in kept_indices
            (dUc, Sc, dVtc, fcods, fdoms, row_sizes, col_sizes) = sector_gpu_factors[c]
            f_bond = FusionTree([c], c, SU2Irrep[])

            # Slice kept columns/rows directly on GPU (no CPU scalar indexing)
            is_prefix = (length(ks) == ks[end]) && (ks[1] == 1)
            dUc_kept  = is_prefix ? view(dUc, :, 1:length(ks)) : dUc[:, CuVector{Int}(ks)]
            dVtc_kept = is_prefix ? view(dVtc, 1:length(ks), :) : dVtc[CuVector{Int}(ks), :]

            # Pack U blocks D2D via GPU broadcast (safe for strided SubArrays)
            r_off = 0
            for (ri, f1) in enumerate(fcods)
                rs = row_sizes[ri]
                idx_u = U_t.block_index[(f1, f_bond)]
                bm_u = U_t.blocks[idx_u]
                ptr_u = _cu_block_ptr(dU_arena, bm_u.byte_offset, bm_u.nbytes, alignU, T)
                d_dst = unsafe_wrap(CuArray, ptr_u, (bm_u.nrows, bm_u.ncols))
                GC.@preserve d_dst dUc_kept begin
                    d_dst .= view(dUc_kept, (r_off + 1):(r_off + rs), :)
                end
                r_off += rs
            end

            # Fill diagonal S_t on host from already-synced Sc
            idx_s = S_t.block_index[(f_bond, f_bond)]
            Ms = block_matrix(S_t, idx_s)
            for (i, k) in enumerate(ks)
                Ms[i, i] = T(Sc[k])
            end

            # Pack Vt blocks D2D via GPU broadcast (safe for strided SubArrays)
            c_off = 0
            for (ci, f2) in enumerate(fdoms)
                cs = col_sizes[ci]
                idx_vt = Vt_t.block_index[(f_bond, f2)]
                bm_vt = Vt_t.blocks[idx_vt]
                ptr_vt = _cu_block_ptr(dVt_arena, bm_vt.byte_offset, bm_vt.nbytes, alignVt, T)
                d_dst = unsafe_wrap(CuArray, ptr_vt, (bm_vt.nrows, bm_vt.ncols))
                GC.@preserve d_dst dVtc_kept begin
                    d_dst .= view(dVtc_kept, :, (c_off + 1):(c_off + cs))
                end
                c_off += cs
            end
        end
    end

    CUDA.synchronize()
    !isempty(dU_arena)  && copyto!(U_t.arena.bytes, Array(dU_arena))
    !isempty(dVt_arena) && copyto!(Vt_t.arena.bytes, Array(dVt_arena))

    # Entanglement entropy S_EE = -∑ d_c * p_{c,k} * ln(p_{c,k}) over normalized kept states
    kept_norm_sq = sum((Float64(dim(c)) * sum(abs2, svec) for (c, svec) in kept_s_sectors); init=0.0)
    S_ee = 0.0
    if kept_norm_sq > 0.0
        for (c, svec) in kept_s_sectors
            dc = Float64(dim(c))
            for σ in svec
                p = Float64(σ)^2 / kept_norm_sq
                if p > 0.0
                    S_ee -= dc * p * log(p)
                end
            end
        end
    end

    return SU2SVDResult{T, R}(U_t, kept_s_sectors, S_t, Vt_t, discarded_sq, S_ee, kept_dense)
end

end # module DMRGSU2GPUCUDAExt
