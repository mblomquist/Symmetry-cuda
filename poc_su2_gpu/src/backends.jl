# Backend adapters for executing `ContractionPlan` over physically aligned arenas.
#
# Resolves [BLOCKER-3] & [BLOCKER-4]:
# - Zero `cuTile.jl` code in Milestone 0 (quarantined to post-M1 CUDA 13 experiment).
# - `CPUBackend`: direct BLAS/Julia execution over physically aligned arena views.
# - `MockGPUBackend`: CPU contract verifier enforcing EVERY GPU invariant (physical
#   pointer alignment, arena bounds, non-aliasing, zero cached raw pointers, wave
#   conflict freedom, real grouped-GEMM batching, and complex 4-real-split / uniform-alpha
#   batched lowering).
# - `CUDABackend`: hardware adapter implemented in `ext/PoCSU2GPUCUDAExt.jl` via
#   `CUDA.CUBLAS` / `cuTENSOR` v2.9. Requesting `CUDABackend()` without a functional GPU
#   throws a HARD error; CPU fallback is strictly opt-in (`allow_cpu_fallback=true`).

# AbstractSU2Backend is declared in PoCSU2GPU.jl before contraction.jl

struct CPUBackend <: AbstractSU2Backend end

"""
    MockGPUBackend(; complex_mode=:split_real_grouped)

CPU-runnable GPU contract verifier that validates every FFI/memory/batching invariant:
- Physical pointer alignment `(UInt(pointer(arena)) + offset) % eff_align == 0`
- Strict arena bounds & non-aliasing
- Fresh pointer-table materialization per call (zero cached pointers)
- Conflict-free wave verification (zero duplicate `c_block_id` per wave)
- Real path: heterogeneous grouped GEMM emulation (`CUDA.CUBLAS.gemm_grouped_batched!`)
- Complex path: `:split_real_grouped` (4 real grouped GEMMs for real recoupling weights `w`)
  or `:bucketed_uniform_alpha` (bucketing by `(transA, transB, M, N, K, alpha, beta)` for
  `CUDA.CUBLAS.gemm_batched!`).
"""
struct MockGPUBackend <: AbstractSU2Backend
    complex_mode::Symbol
    function MockGPUBackend(; complex_mode::Symbol=:split_real_grouped)
        complex_mode in (:split_real_grouped, :bucketed_uniform_alpha) ||
            throw(ArgumentError("complex_mode must be :split_real_grouped or :bucketed_uniform_alpha"))
        return new(complex_mode)
    end
end

"""
    CUDABackend(; allow_cpu_fallback::Bool=false, use_cutensor_large_threshold::Int=64)

NVIDIA GPU backend (`CUDA.CUBLAS` + `cuTENSOR` v2.9), implemented in `ext/PoCSU2GPUCUDAExt.jl`.
Throws a hard error if invoked when CUDA/GPU is unavailable unless `allow_cpu_fallback=true`.
"""
struct CUDABackend <: AbstractSU2Backend
    allow_cpu_fallback::Bool
    use_cutensor_large_threshold::Int
    function CUDABackend(; allow_cpu_fallback::Bool=false, use_cutensor_large_threshold::Int=64)
        return new(allow_cpu_fallback, use_cutensor_large_threshold)
    end
end

"""Inspect local GPU/CUDA software availability without crashing on CPU-only hosts."""
function detect_gpu_stack()
    cuda_ext = Base.get_extension(@__MODULE__, :PoCSU2GPUCUDAExt)
    nvidia_smi = Sys.which("nvidia-smi")
    if cuda_ext === nothing
        return (
            cuda_extension_loaded = false,
            cuda_functional = false,
            nvidia_smi_path = nvidia_smi,
            note = "CUDA.jl/cuTENSOR.jl extension not loaded (CPU-only environment)"
        )
    end
    return cuda_ext._detect_cuda_runtime()
end

function _apply_op(M::AbstractMatrix, trans::Char)
    trans == 'N' && return M
    trans == 'T' && return transpose(M)
    trans == 'C' && return adjoint(M)
    throw(ArgumentError("Unsupported trans flag '$trans' (expected 'N', 'T', or 'C')"))
end

"""Verify all plan invariants (wave conflict freedom, edge conservation, physical alignment, bounds)."""
function verify_plan_contracts(C::SU2Tensor{T}, A::SU2Tensor{T}, B::SU2Tensor{T}, plan::ContractionPlan{T}) where {T}
    assert_non_aliasing(C, A, B)
    seen_targets = Set{Int}()
    total_edges = 0
    for (w_idx, wave) in enumerate(plan.waves)
        wave_targets = Set{Int}()
        for op in wave
            total_edges += 1
            op.c_block_id in wave_targets &&
                throw(ErrorException("Wave $w_idx write conflict on c_block_id=$(op.c_block_id)"))
            push!(wave_targets, op.c_block_id)

            # Enforce beta == 0 on first write to c_block_id, beta == 1 thereafter
            if op.c_block_id in seen_targets
                op.beta == one(T) || throw(ErrorException("Expected beta=1 on subsequent write to c_block_id=$(op.c_block_id)"))
            else
                op.beta == zero(T) || throw(ErrorException("Expected beta=0 on first write to c_block_id=$(op.c_block_id)"))
            end

            # Physical pointer alignment and bounds checks
            bmA = A.blocks[op.a_block_id]
            bmB = B.blocks[op.b_block_id]
            bmC = C.blocks[op.c_block_id]
            assert_physical_alignment(A.arena, op.a_byte_offset, bmA.nbytes)
            assert_physical_alignment(B.arena, op.b_byte_offset, bmB.nbytes)
            assert_physical_alignment(C.arena, op.c_byte_offset, bmC.nbytes)
        end
        union!(seen_targets, wave_targets)
    end
    total_edges == plan.raw_edge_count ||
        throw(ErrorException("Edge conservation failed: scheduled $total_edges vs planned $(plan.raw_edge_count)"))
    return true
end

"""Execute `ContractionPlan` on `CPUBackend` over physically aligned arena views."""
function execute_plan!(::CPUBackend, C::SU2Tensor{T}, A::SU2Tensor{T}, B::SU2Tensor{T}, plan::ContractionPlan{T}) where {T<:Number}
    verify_plan_contracts(C, A, B, plan)

    # Zero-fill output blocks with in-degree 0
    for cid in plan.zero_fill_blocks
        bmC = C.blocks[cid]
        zero_block!(C.arena, bmC.byte_offset, bmC.nrows * bmC.ncols)
    end

    for wave in plan.waves
        for op in wave
            bmA = A.blocks[op.a_block_id]
            bmB = B.blocks[op.b_block_id]
            bmC = C.blocks[op.c_block_id]
            MA = _apply_op(block_array(A.arena, op.a_byte_offset, (bmA.nrows, bmA.ncols)), op.transA)
            MB = _apply_op(block_array(B.arena, op.b_byte_offset, (bmB.nrows, bmB.ncols)), op.transB)
            MC = block_array(C.arena, op.c_byte_offset, (bmC.nrows, bmC.ncols))
            # IMPORTANT: if beta == 0, overwrite MC cleanly (do NOT compute 0 * NaN = NaN!)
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
    execute_plan!(backend::MockGPUBackend, C, A, B, plan)

Execute `ContractionPlan` through the exact GPU lowering path emulated on CPU:
1. Validates all physical alignment, arena bounds, non-aliasing, and wave-beta contracts.
2. Materializes fresh pointer tables per wave under `GC.@preserve` (verifying zero cached pointers).
3. For real types (`Float32`, `Float64`): emulates `CUDA.CUBLAS.gemm_grouped_batched!` with per-group `alpha`.
4. For complex types (`ComplexF32`, `ComplexF64`):
   - `:split_real_grouped`: verifies real recoupling weights (`imag(op.alpha) == 0`) and executes
     the exact 4-real-GEMM planar decomposition `(Ar*Br - Ai*Bi) + i(Ar*Bi + Ai*Br)` with per-group real `alpha`.
   - `:bucketed_uniform_alpha`: buckets each wave by `(transA, transB, M, N, K, alpha, beta)` and
     emulates uniform-scalar `CUDA.CUBLAS.gemm_batched!`.
"""
function execute_plan!(backend::MockGPUBackend, C::SU2Tensor{T}, A::SU2Tensor{T}, B::SU2Tensor{T}, plan::ContractionPlan{T}) where {T<:Number}
    verify_plan_contracts(C, A, B, plan)

    for cid in plan.zero_fill_blocks
        bmC = C.blocks[cid]
        zero_block!(C.arena, bmC.byte_offset, bmC.nrows * bmC.ncols)
    end

    GC.@preserve A B C begin
        baseA = UInt(pointer(A.arena))
        baseB = UInt(pointer(B.arena))
        baseC = UInt(pointer(C.arena))

        for wave in plan.waves
            isempty(wave) && continue
            # Materialize fresh raw pointer table for this wave (never cached in plan)
            ptrsA = [Ptr{T}(baseA + UInt(op.a_byte_offset)) for op in wave]
            ptrsB = [Ptr{T}(baseB + UInt(op.b_byte_offset)) for op in wave]
            ptrsC = [Ptr{T}(baseC + UInt(op.c_byte_offset)) for op in wave]

            if T <: Real
                # Emulate CUDA.CUBLAS.gemm_grouped_batched! (per-group alpha & beta)
                for (i, op) in enumerate(wave)
                    bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                    MA = _apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), op.transA)
                    MB = _apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), op.transB)
                    MC = unsafe_wrap(Array, ptrsC[i], (bmC.nrows, bmC.ncols); own=false)
                    mul!(MC, MA, MB, op.alpha, op.beta)
                end
            elseif backend.complex_mode == :split_real_grouped
                # 4-real-GEMM split emulation (exact when recoupling weights w are real, as in SU(2))
                R = real(T)
                for (i, op) in enumerate(wave)
                    iszero(imag(op.alpha)) || throw(ArgumentError(":split_real_grouped requires real recoupling scalar alpha, got $(op.alpha)"))
                    w = real(op.alpha)
                    b_re = real(op.beta)
                    bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                    MA = _apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), op.transA)
                    MB = _apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), op.transB)
                    MC = unsafe_wrap(Array, ptrsC[i], (bmC.nrows, bmC.ncols); own=false)

                    Ar, Ai = Matrix{R}(real.(MA)), Matrix{R}(imag.(MA))
                    Br, Bi = Matrix{R}(real.(MB)), Matrix{R}(imag.(MB))
                    Cr = iszero(b_re) ? zeros(R, size(MC)) : Matrix{R}(real.(MC))
                    Ci = iszero(b_re) ? zeros(R, size(MC)) : Matrix{R}(imag.(MC))

                    # 4 real grouped GEMMs: Cr = w*(Ar*Br - Ai*Bi) + b*Cr; Ci = w*(Ar*Bi + Ai*Br) + b*Ci
                    mul!(Cr, Ar, Br, w, b_re)
                    mul!(Cr, Ai, Bi, -w, one(R))
                    mul!(Ci, Ar, Bi, w, b_re)
                    mul!(Ci, Ai, Br, w, one(R))
                    MC .= Complex.(Cr, Ci)
                end
            else
                # :bucketed_uniform_alpha — exact bucketing for uniform-scalar gemm_batched!
                buckets = Dict{Tuple{Char, Char, Int, Int, Int, T, T}, Vector{Int}}()
                for (i, op) in enumerate(wave)
                    key = (op.transA, op.transB, op.M, op.N, op.K, op.alpha, op.beta)
                    push!(get!(buckets, key, Int[]), i)
                end
                for ((tA, tB, _, _, _, α, β), idxs) in buckets
                    for i in idxs
                        op = wave[i]
                        bmA, bmB, bmC = A.blocks[op.a_block_id], B.blocks[op.b_block_id], C.blocks[op.c_block_id]
                        MA = _apply_op(unsafe_wrap(Array, ptrsA[i], (bmA.nrows, bmA.ncols); own=false), tA)
                        MB = _apply_op(unsafe_wrap(Array, ptrsB[i], (bmB.nrows, bmB.ncols); own=false), tB)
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
    execute_plan!(backend::CUDABackend, C, A, B, plan)

Dispatches to `PoCSU2GPUCUDAExt` if loaded and GPU is functional.
Otherwise throws a hard `ErrorException` unless `backend.allow_cpu_fallback == true`.
"""
function execute_plan!(backend::CUDABackend, C::SU2Tensor{T}, A::SU2Tensor{T}, B::SU2Tensor{T}, plan::ContractionPlan{T}) where {T<:Number}
    cuda_ext = Base.get_extension(@__MODULE__, :PoCSU2GPUCUDAExt)
    if cuda_ext !== nothing && cuda_ext._is_cuda_functional()
        return cuda_ext._execute_cuda_plan!(backend, C, A, B, plan)
    end
    if backend.allow_cpu_fallback
        return execute_plan!(CPUBackend(), C, A, B, plan)
    end
    throw(ErrorException(
        "CUDABackend requested, but NVIDIA GPU / CUDA.jl + cuTENSOR.jl extension is unavailable " *
        "(pass CUDABackend(allow_cpu_fallback=true) or --allow-cpu-fallback to explicitly opt into CPU fallback)."
    ))
end
