# Execution backends and pointer-free wave-colored block-GEMM contraction IR.
#
# - `CPUBackend`: direct BLAS/Julia execution over physically aligned arena views.
# - `MockGPUBackend`: CPU contract verifier enforcing EVERY GPU invariant (physical
#   pointer alignment, arena bounds, non-aliasing, zero cached raw pointers, wave
#   conflict freedom, real grouped-GEMM batching, and complex 4-real-split / uniform-alpha
#   batched lowering).
# - `CUDABackend`: NVIDIA GPU adapter implemented in `ext/SymmetryCUDACUDAExt.jl` via
#   `CUDA.CUBLAS`. Requesting `CUDABackend()` without a functional GPU throws a HARD
#   error; CPU fallback is strictly opt-in (`allow_cpu_fallback=true`).

abstract type AbstractBackend end

struct CPUBackend <: AbstractBackend end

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
struct MockGPUBackend <: AbstractBackend
    complex_mode::Symbol
    function MockGPUBackend(; complex_mode::Symbol=:split_real_grouped)
        complex_mode in (:split_real_grouped, :bucketed_uniform_alpha) ||
            throw(ArgumentError("complex_mode must be :split_real_grouped or :bucketed_uniform_alpha"))
        return new(complex_mode)
    end
end

"""
    CUDABackend(; allow_cpu_fallback::Bool=false)

NVIDIA GPU backend (`CUDA.CUBLAS`), implemented in `ext/SymmetryCUDACUDAExt.jl`.
Throws a hard error if invoked when CUDA/GPU is unavailable unless `allow_cpu_fallback=true`.
"""
struct CUDABackend <: AbstractBackend
    allow_cpu_fallback::Bool
    CUDABackend(; allow_cpu_fallback::Bool=false) = new(allow_cpu_fallback)
end

"""Inspect local GPU/CUDA software availability without crashing on CPU-only hosts."""
function detect_gpu_stack()
    cuda_ext = Base.get_extension(@__MODULE__, :SymmetryCUDACUDAExt)
    nvidia_smi = Sys.which("nvidia-smi")
    if cuda_ext === nothing
        return (
            cuda_extension_loaded = false,
            cuda_functional = false,
            nvidia_smi_path = nvidia_smi,
            note = "CUDA.jl extension not loaded (CPU-only environment)"
        )
    end
    return cuda_ext._detect_cuda_runtime()
end

# ------------------------------------------------------------------------------
# Pointer-Free Weighted Block-GEMM Descriptor & Wave-Colored Contraction Plan
# ------------------------------------------------------------------------------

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

Pointer-free, backend-agnostic execution schedule lowered from a binary symmetric contraction.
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
