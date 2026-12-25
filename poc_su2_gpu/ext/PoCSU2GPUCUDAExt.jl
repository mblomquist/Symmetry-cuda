# Package extension for NVIDIA GPUs via CUDA.jl (v6.6) and cuTENSOR.jl (v2.9).
#
# STATUS: IMPLEMENTED AS HARDWARE ADAPTER SCAFFOLD — UNVERIFIED ON REAL GPU HARDWARE.
# Local devbox is CPU-only (no NVIDIA GPU / CUDA driver). Before claiming GPU readiness,
# run `scripts/verify_poc.jl --backend=cuda` on SM >= 8.0 + CUDA >= 12.5 hardware under
# `compute-sanitizer --tool memcheck`.

module PoCSU2GPUCUDAExt

using PoCSU2GPU
using CUDA
using CUDA.CUBLAS
using cuTENSOR

_is_cuda_functional() = CUDA.functional()

function _detect_cuda_runtime()
    if !CUDA.functional()
        return (
            cuda_extension_loaded = true,
            cuda_functional = false,
            driver_version = nothing,
            runtime_version = nothing,
            capability = nothing,
            note = "CUDA.jl loaded but CUDA.functional() == false"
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
        note = "CUDA functional"
    )
end

@inline function _cu_block_ptr(arena::CuVector{UInt8}, byte_offset::Int, block_bytes::Int, align::Int, ::Type{T}) where {T}
    byte_offset >= 0 && byte_offset + block_bytes <= length(arena) ||
        throw(BoundsError("GPU block [$byte_offset, $(byte_offset + block_bytes)) out of arena bounds $(length(arena))"))
    phys = UInt(pointer(arena)) + UInt(byte_offset)
    if block_bytes > 0 && phys % UInt(align) != 0
        throw(ArgumentError("GPU physical alignment violation: addr=0x$(string(phys, base=16)) % $align != 0"))
    end
    return CuPtr{T}(phys)
end

"""
Single-stream GPU execution of a pointer-free `ContractionPlan` using:
- Byte-backed `CuVector{UInt8}` arenas (physically aligned to `lcm(128, sizeof(T))`).
- `GC.@preserve` rooting all device arenas and pointer tables across FFI calls.
- Real types (`Float32`, `Float64`) on CUDA >= 12.5: `CUDA.CUBLAS.gemm_grouped_batched!`.
- Complex types (`ComplexF32`, `ComplexF64`): exact `(transA, transB, M, N, K, alpha, beta)`
  bucketing via `CUDA.CUBLAS.gemm_batched!` (avoiding CUDA.jl v6.6's real-only grouped GEMM gap
  and avoiding per-block uniform-scalar corruption).
- Explicit `CUDA.synchronize()` before D2H copyback.
"""
function _execute_cuda_plan!(
    backend::PoCSU2GPU.CUDABackend,
    C::PoCSU2GPU.SU2Tensor{T},
    A::PoCSU2GPU.SU2Tensor{T},
    B::PoCSU2GPU.SU2Tensor{T},
    plan::PoCSU2GPU.ContractionPlan{T}
) where {T<:Number}
    PoCSU2GPU.verify_plan_contracts(C, A, B, plan)

    # Upload byte-backed arenas to device (single active task stream in M0)
    dA = CuVector{UInt8}(A.arena.bytes)
    dB = CuVector{UInt8}(B.arena.bytes)
    dC = CuVector{UInt8}(C.arena.bytes)

    eff_align = C.arena.align_bytes
    for cid in plan.zero_fill_blocks
        bmC = C.blocks[cid]
        bmC.nbytes == 0 && continue
        fill!(view(dC, (bmC.byte_offset + 1):(bmC.byte_offset + bmC.nbytes)), 0x00)
    end

    GC.@preserve dA dB dC begin
        for wave in plan.waves
            isempty(wave) && continue
            if T <: Union{Float32, Float64} && CUDA.runtime_version() >= v"12.5"
                # Heterogeneous grouped GEMM with per-group alpha/beta (1 kernel launch per wave)
                transA_v = [op.transA for op in wave]
                transB_v = [op.transB for op in wave]
                alpha_v = [op.alpha for op in wave]
                beta_v = [op.beta for op in wave]
                As = [unsafe_wrap(CuArray, _cu_block_ptr(dA, op.a_byte_offset, A.blocks[op.a_block_id].nbytes, eff_align, T),
                                  (A.blocks[op.a_block_id].nrows, A.blocks[op.a_block_id].ncols)) for op in wave]
                Bs = [unsafe_wrap(CuArray, _cu_block_ptr(dB, op.b_byte_offset, B.blocks[op.b_block_id].nbytes, eff_align, T),
                                  (B.blocks[op.b_block_id].nrows, B.blocks[op.b_block_id].ncols)) for op in wave]
                Cs = [unsafe_wrap(CuArray, _cu_block_ptr(dC, op.c_byte_offset, C.blocks[op.c_block_id].nbytes, eff_align, T),
                                  (C.blocks[op.c_block_id].nrows, C.blocks[op.c_block_id].ncols)) for op in wave]
                GC.@preserve As Bs Cs begin
                    CUDA.CUBLAS.gemm_grouped_batched!(transA_v, transB_v, alpha_v, As, Bs, beta_v, Cs)
                end
            else
                # Complex (or CUDA < 12.5): exact (transA, transB, M, N, K, alpha, beta) bucketing
                # via uniform-scalar CUDA.CUBLAS.gemm_batched!
                buckets = Dict{Tuple{Char, Char, Int, Int, Int, T, T}, Vector{Int}}()
                for (i, op) in enumerate(wave)
                    key = (op.transA, op.transB, op.M, op.N, op.K, op.alpha, op.beta)
                    push!(get!(buckets, key, Int[]), i)
                end
                for ((tA, tB, _, _, _, α, β), idxs) in buckets
                    As = [unsafe_wrap(CuArray, _cu_block_ptr(dA, wave[i].a_byte_offset, A.blocks[wave[i].a_block_id].nbytes, eff_align, T),
                                      (A.blocks[wave[i].a_block_id].nrows, A.blocks[wave[i].a_block_id].ncols)) for i in idxs]
                    Bs = [unsafe_wrap(CuArray, _cu_block_ptr(dB, wave[i].b_byte_offset, B.blocks[wave[i].b_block_id].nbytes, eff_align, T),
                                      (B.blocks[wave[i].b_block_id].nrows, B.blocks[wave[i].b_block_id].ncols)) for i in idxs]
                    Cs = [unsafe_wrap(CuArray, _cu_block_ptr(dC, wave[i].c_byte_offset, C.blocks[wave[i].c_block_id].nbytes, eff_align, T),
                                      (C.blocks[wave[i].c_block_id].nrows, C.blocks[wave[i].c_block_id].ncols)) for i in idxs]
                    GC.@preserve As Bs Cs begin
                        CUDA.CUBLAS.gemm_batched!(tA, tB, α, As, Bs, β, Cs)
                    end
                end
            end
        end
    end

    CUDA.synchronize()
    copyto!(C.arena.bytes, Array(dC))
    return C
end

end # module PoCSU2GPUCUDAExt
