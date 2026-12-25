# NVIDIA GPU Software Stack Evaluation for Non-Abelian (SU(2)) Tensor Networks in ITensor/NDTensors

**Author:** `gpu_stack_scout`  
**Date:** 2026-12-25  
**Workspace:** `/home/antigravity/mblomquist/Symmetry-cuda`

---

## 1. Local Machine Environment vs. Target GPU Hardware

### 1.1 Verified Local Environment (This VM)

Direct inspection of the local host confirms a **CPU-only Linux VM** with no NVIDIA GPU, no CUDA driver/toolkit, and no Julia installation present today:

| Component | Verified Local State | Verification Source |
|---|---|---|
| **OS / Kernel** | Ubuntu 24.04.5 LTS (Noble Numbat), Linux `6.18.65` (`x86_64`) | `uname -a`, `/etc/os-release` |
| **CPU** | 4 vCPUs — `Intel(R) Xeon(R) CPU @ 2.30GHz` (1 socket, 4 cores, 1 thread/core, NUMA node 0) | `lscpu` |
| **Memory / Disk** | 15 GiB RAM (~14 GiB available), 8.0 GiB swap; 98 GiB root overlay (85 GiB free) | `free -h`, `df -h` |
| **NVIDIA GPU / Driver** | **Absent** — `nvidia-smi` not found, no `/dev/nvidia*` device nodes, no PCI GPU via `lspci` | `which nvidia-smi`, `ls /dev/nvidia*`, `lspci` |
| **CUDA Toolkit & Libs** | **Absent** — no `nvcc`, no `cuda-gdb`, no `/usr/local/cuda*` or `/opt/nvidia*`; `ldconfig -p` contains no `libcuda`, `libcublas`, `libcutensor`, or `libcuquantum` | `which nvcc`, `ls`, `ldconfig -p` |
| **Julia** | **Not installed** — `julia` not on `PATH`, no `~/.julia` or `~/.juliaup` | `which julia`, `ls ~/.julia*` |
| **Python** | Python `3.12.16` (`/opt/pyenv/shims/python3`), **no GPU packages** (`cupy`, `cuquantum`, `cutensor`, `torch`, `cutile` absent) | `python3 --version`, `pip list` |
| **System Build / VCS Tools** | `gcc`/`g++` 13.3.0, `cmake` 3.28.3, `docker` 29.10.0, `git`, `gh` (`/opt/antigravity/bin/gh`, authenticated) | `which`, `--version`, `gh auth status` |
| **Workspace State** | Clean git repo at commit `689e8a8` (`README.md` only) | `git log`, `ls -la` |

### 1.2 Local Capability vs. Target NVIDIA GPU Hardware Boundary

- **What can be developed and verified locally (once Julia ≥ 1.11 is installed):**
  - Pure-CPU symbolic SU(2) fusion-tree algebra, Wigner 6j/9j/F-symbol generation and caching, contraction-plan lowering, block bucketing/packing IR, and CPU reference tests against `ITensors.jl` / `NDTensors.jl` / `FusionTensors.jl` / `TensorKitSectors.jl`.
  - CPU-only unit testing of GPU-agnostic array abstractions (e.g., `JLArrays.jl` via `NDTensorsJLArraysExt` for scalar-indexing checks).
  - Offline `cuTile.jl` Tile IR inspection (`ct.code_tiled` with explicit argument types) if a compiler artifact is selected via the `CUDA_Compiler_jll` preference (requires CUDA 13.4+ `tileirdisasm`), without executing kernels.
- **What strictly requires target NVIDIA GPU hardware:**
  - All functional execution, numerical validation, profiling, and benchmarking of `CUDA.jl`, `cuBLAS`, `cuSOLVER`, `cuTENSOR`, `cuTensorNet`, and `cuTile.jl` (`cuTile.jl`'s test suite exits immediately when `CUDA.functional()` is `false`).
  - Hardware/driver prerequisites on target nodes:
    - **cuTENSOR v2.9.0 & cuTensorNet v2.16.0 (cuQuantum 26.11):** NVIDIA GPU with compute capability **≥ 7.5** (Turing through Blackwell/Rubin; note Turing `sm_75` is deprecated in cuTENSOR v2.8.0+; Volta `sm_70` and CUDA 11 were removed in cuTENSOR v2.3.0). Linux driver **≥ 525.60.13** (CUDA 12.x) or **≥ 580.65.06** (CUDA 13.x). cuTENSOR JIT compilation requires **≥ 8.0** (Ampere+).
    - **cuTile.jl v1.2.0:** Julia **≥ 1.11**, NVIDIA driver **≥ 580** (CUDA 13 required), and GPU compute capability **≥ 8.0** (Ampere/Ada ≥ 8.0 with Tile IR bytecode ≥ v13.2; Hopper `sm_90` requires bytecode ≥ v13.3; Blackwell ≥ `sm_100` requires bytecode ≥ v13.1). Volta/Turing are unsupported.

---

## 2. Upstream Status, APIs, and Limitations of the NVIDIA + JuliaGPU + ITensor Stack

All versions, API signatures, and constraints below were verified directly against upstream GitHub repositories (`JuliaGPU/CUDA.jl`, `JuliaGPU/cuTile.jl`, `ITensor/ITensors.jl`, `ITensor/BlockSparseArrays.jl`, `ITensor/FusionTensors.jl`) and official NVIDIA documentation (`docs.nvidia.com/cuda/cutensor/latest`, `docs.nvidia.com/cuda/cuquantum/latest`).

### 2.1 `CUDA.jl`, `cuTENSOR.jl`, and `ITensors.jl` / `NDTensors.jl` GPU Extensions

#### Package Topology
- **`JuliaGPU/CUDA.jl` (latest release `v6.6.0`, Dec 2026):** Hosts the NVIDIA math and quantum library bindings as subpackages under `lib/`:
  - `lib/cublas`, `lib/cusolver`, `lib/cusparse`, `lib/cufft`, `lib/curand`, `lib/cudnn`, `lib/cutensor` (`cuTENSOR.jl` `v6.6.0`, compat `CUTENSOR_jll = "2.9"`), `lib/cutensornet` (`cuTensorNet.jl` `v6.6.0`, compat `cuQuantum_jll = "26.11"`), `lib/custatevec` (`cuStateVec.jl`), `lib/cupti`, `lib/nvml`.
  - There is **no** separate `JuliaGPU/cuQuantum.jl` repository; NVIDIA's cuQuantum SDK is exposed in Julia through `cuTensorNet.jl` and `cuStateVec.jl` inside `CUDA.jl`.
  - `CUDA.jl` downloads CUDA runtime and library JLL artifacts automatically unless `local_toolkit=true` is configured.

#### How `ITensors.jl` (`v0.9.34`) / `NDTensors.jl` (`v0.4.35`) Use GPU Extensions
`NDTensors/Project.toml` defines weak-dependency package extensions replacing the legacy `ITensorGPU.jl` package:
- `NDTensorsGPUArraysCoreExt` (`GPUArraysCore`) — shared GPU array fallbacks (`blocksparsetensor.jl`, `contract.jl`).
- `NDTensorsCUDAExt` (`CUDA`, `GPUArraysCore`) — `CuArray` adapters, `mul!` / `permutedims!` workarounds for `Transpose`/`Adjoint`/`ReshapedArray` wrappers, and `cuSOLVER` SVD (`JacobiAlgorithm`, `QRAlgorithm`) with CPU fallback for `ql`/`ql_positive`.
- `NDTensorscuTENSORExt` (`cuTENSOR`) — overrides `NDTensors.contract!` for `Exposed{<:CuArray, <:DenseTensor}`.
- `NDTensorsMetalExt` (`Metal`, `GPUArraysCore`) — dense contraction/addition on Apple GPU; `qr`, `ql`, `eigen`, and `svd` copy to CPU and back; **no `Float64` hardware support** on Metal.
- `NDTensorsAMDGPUExt` (`AMDGPU`, `GPUArraysCore`) — dense contraction/addition on AMD GPU; `svd` and `ql` copy to CPU and back.
- `NDTensorsJLArraysExt` (`JLArrays`, `GPUArraysCore`) — CPU-emulated GPU array testing.

#### Exact Behavior & Bottlenecks of `NDTensorscuTENSORExt` and Block-Sparse on GPU
1. **Dense `NDTensorscuTENSORExt/contract.jl`:**
   - Unwraps `DenseTensor` backing `CuArray`s, promotes to a common element type, constructs `CuTensor(array, collect(labels))`, and calls `cuTENSOR.mul!(cuR, cuT1, cuT2, α, β)`, catching `CUTENSORError` to fall back to `NDTensors.contract!` (cuBLAS).
   - **Hidden copy overhead (`to_zero_offset_cuarray`):** Any `CuArray` with `!iszero(a.offset)` or any `ReshapedArray` is **explicitly copied** before calling `cuTENSOR.mul!`, and if the output `R` has a non-zero offset, the result is copied back (`array(R) .= cuR.data`).
   - **128-byte alignment enforcement:** `cuTENSOR.CuTensor` checks `UInt(pointer(data)) % 128 == 0` (`CUTENSOR_ALIGNMENT = UInt32(128)`); misaligned views emit a `@warn` and trigger an explicit `copy(data)`.
2. **Why `NDTensors` Block-Sparse GPU Support Is Experimental and Slow:**
   - `ITensors.jl/docs/src/RunningOnGPUs.md` explicitly warns that block-sparse operations are *"experimental"* and *"either may not work or may be slower than their CPU counterparts."*
   - In `NDTensors/src/blocksparse/contract.jl` and `contract_generic.jl`, block-sparse contraction computes a host-side list of `(block1, block2, blockR)` triples, groups them by output block `blockR`, and executes a sequential (or CPU-threaded `Folds.foreach`) loop calling dense `contract!` on **one block pair at a time**.
   - Because `NDTensors.BlockSparseTensor` stores all nonzero blocks contiguously inside a single flat storage vector (`CuVector`), individual block views almost always have **non-zero offsets** (and frequently fail 128-byte alignment). Consequently, every single block contraction inside the loop incurs: (a) host-side view/copy allocation via `to_zero_offset_cuarray`, (b) a separate cuTENSOR plan lookup / cuBLAS dispatch and CUDA kernel launch, and (c) zero cross-block parallelism on the GPU.
   - `NDTensorsGPUArraysCoreExt/blocksparsetensor.jl` still contains unfinished fallbacks: `diag(::BlockSparseTensor)` densifies the entire GPU tensor first, and `map_diag!` runs an `@allowscalar` host loop over diagonal elements.
3. **ITensor Next-Generation Non-Abelian Ecosystem (Dec 2026 Snapshot):**
   - Active ITensor org repos (`BlockSparseArrays.jl` `v0.10.40`, `GradedArrays.jl`, `FusionTensors.jl` `v0.5.36` depending on `TensorKitSectors` + `WignerSymbols`, `TensorAlgebra.jl`, `ITensorBase.jl`) are replacing `NDTensors.BlockSparseTensor`.
   - `BlockSparseArrays.jl` depends on `GPUArraysCore` and `MatrixAlgebraKit`, with `BlockSparseArraysTensorAlgebraExt` as its sole extension — it does **not** yet have a dedicated `cuTENSOR` block-sparse or grouped-GEMM GPU backend.

---

### 2.2 `cuTENSOR` v2.x (Current Release: `v2.9.0`)

#### Core Workflow & Verified C API
All cuTENSOR 2.x operations follow a multi-stage, heap-allocated opaque descriptor/plan pipeline (generalized column-major default layout, 64-bit extents/strides, arbitrary rank):
1. `cutensorCreateTensorDescriptor` (captures `numModes`, `extent`, `stride`, `dataType`, `alignmentRequirement` — typically 128–256 bytes).
2. `cutensorCreateContraction` (or `cutensorCreateContractionTrinary` added in v2.2.0; `opC` must be `CUTENSOR_OP_IDENTITY`, strictly enforced as of v2.8.0).
3. `cutensorCreatePlanPreference(handle, &pref, algo, jitMode)` — controls `CUTENSOR_ALGO_DEFAULT` vs. `CUTENSOR_ALGO_DEFAULT_PATIENT`, `CUTENSOR_JIT_MODE_NONE` vs. `CUTENSOR_JIT_MODE_DEFAULT`, and cache/autotune attributes (`CUTENSOR_PLAN_PREFERENCE_AUTOTUNE_MODE`, `CUTENSOR_PLAN_PREFERENCE_CACHE_MODE`, `CUTENSOR_PLAN_PREFERENCE_INCREMENTAL_COUNT`).
4. `cutensorEstimateWorkspaceSize` → `cutensorCreatePlan` → `cutensorPlanGetAttribute(..., CUTENSOR_PLAN_REQUIRED_WORKSPACE, ...)` to allocate exact workspace rather than the conservative upper-bound estimate.
5. `cutensorContract(handle, plan, alpha, A, B, beta, C, D, workspace, workspaceSize, stream)`.

#### Plan Caching, JIT Compilation, and Workspace Traps
- **Plan Cache:** Activated by default per `cutensorHandle_t` (thread-safe across threads sharing a handle; default capacity **64** LRU entries, resizable via `cutensorHandleResizePlanCache`, disk-serializable via `cutensorHandleWritePlanCacheToFile` / `cutensorHandleReadPlanCacheFromFile`, disableable via `CUTENSOR_DISABLE_PLAN_CACHE=1`).
  - *SU(2) caveat:* A single SU(2) tensor contraction can easily touch hundreds of distinct `(shapeA, shapeB, shapeC, modes)` block signatures, thrashing the default 64-entry plan cache unless resized or bucketed.
  - Incremental autotuning (`CUTENSOR_AUTOTUNE_MODE_INCREMENTAL`) tests kernels across repeated calls, breaks bitwise reproducibility while tuning, and must not be active during CUDA Graph capture.
- **JIT Compilation (`CUTENSOR_JIT_MODE_DEFAULT`):** Supported on **SM ≥ 8.0** for contractions only. Compiles specialized kernels during blocking `cutensorCreatePlan` calls (**1–8 seconds per kernel**). Cached library-wide and serializable via `cutensorWriteKernelCacheToFile` / `cutensorReadKernelCacheFromFile` (requires exact match of `CUTENSOR_VERSION`, `CUDA_VERSION`, and `GPU_MODEL`).
  - *SU(2) caveat:* Enabling JIT blindly on diverse/small SU(2) blocks causes multi-second stalls during DMRG/TEBD sweeps. Note that `CUDA.jl`'s `mul!(::CuTensorBS, ...)` currently passes `jit=CUTENSOR_JIT_MODE_DEFAULT` by default!
- **Workspace Allocation:** In `CUDA.jl/lib/cutensor/src/types.jl`, constructing a `CuTensorPlan` allocates a fresh `CuArray{UInt8}` workspace per plan. Creating temporary plans per block in a loop causes severe GPU memory allocator and host planning overhead; a high-performance SU(2) engine must reuse both plans and a persistent scratch workspace pool.
- **Strided & Batched Dense Contractions:** Dense `cutensorContract` supports batched modes (modes appearing in A, B, and C/D) and arbitrary positive strides; NVIDIA's performance guidelines specify placing batched modes as the **slowest-varying** (largest-stride) modes and maximizing the stride-1 mode extent.

#### Native cuTENSOR Block-Sparse Contractions (Beta in v2.3.0 → **Production in v2.8.0**)
A major recent milestone (2025–2026): cuTENSOR added native block-sparse contraction APIs in v2.3.0, improved them in v2.4/v2.6/v2.7, and promoted them from **beta to production in v2.8.0** (current v2.9.0).
- **Verified C API Signatures (confirmed in `CUDA.jl/lib/cutensor/src/libcutensor.jl`):**
  - `cutensorCreateBlockSparseTensorDescriptor(handle, desc, numModes, numNonZeroBlocks, numSectionsPerMode, extent, nonZeroCoordinates, stride, dataType)`
  - `cutensorCreateBlockSparseContraction(handle, desc, descA, modeA, opA, descB, modeB, opB, descC, modeC, opC, descD, modeD, descCompute)`
  - `cutensorBlockSparseContract(handle, plan, alpha, A::Ptr{CuPtr{Cvoid}}, B::Ptr{CuPtr{Cvoid}}, beta, C::Ptr{CuPtr{Cvoid}}, D::Ptr{CuPtr{Cvoid}}, workspace, workspaceSize, stream)`
  - Reproducibility flag: `CUTENSOR_OPERATION_DESCRIPTOR_BLOCKSPARSE_REPRODUCIBLE` (opt-in at performance cost).
- **Julia Wrapper (`CUDA.jl` `v6.6.0`, `lib/cutensor/src/blocksparse/`):**
  - Exposes `cuTENSOR.CuTensorBS`, `CuTensorBSDescriptor`, `plan_contraction`, `contract!`, `mul!`.
  - Marked **experimental** in `CUDA.jl` docstring; currently forces `stride = C_NULL` (canonical column-major dense blocks only) and constructs host pointer arrays `CuPtr{Cvoid}[pointer(block) for block in A.nonzero_data]` on each `contract!` call.
- **Exact Capabilities & Hard Limitations for SU(2) Non-Abelian Contractions:**
  1. **Uniform shared-mode segmentation:** Every mode is segmented into sections with fixed extents; shared modes must have identical section counts and extents across tensors.
  2. **Identity operators only:** `opA`, `opB`, `opC` must all be `CUTENSOR_OP_IDENTITY` (no `CUTENSOR_OP_CONJ` — complex conjugation must be materialized beforehand).
  3. **`descD == descC` and pre-specified output sparsity:** Only the nonzero blocks listed in `descC` are computed.
  4. **Global scalars `alpha`, `beta` only — NO per-block 6j/F-symbol weights:** In SU(2) contractions, recoupling a fusion tree weights each `(block_A, block_B) → block_C` term by a distinct structural factor (Wigner 6j/9j/F-symbol or small intertwiner matrix). `cutensorBlockSparseContract` cannot apply distinct scalars per block pair inside a single contraction call.
     - *Architectural implication:* `cutensorBlockSparseContract` is a **strong fit** for pure multiplicity/degeneracy block-sparse contractions **when** the fusion-tree recoupling is performed separately (before/after contraction) OR when contracting canonical already-recoupled block-sparse tensors with uniform scalar factor `α = 1` (e.g., Abelian sectors or post-recoupled SU(2) channels). It is **not** a drop-in single-call solution for fused F-symbol + contraction.
  5. **Small-block regime & `cuBLAS` Grouped GEMM comparison:**
     - When SU(2) multiplicity blocks are large (e.g., $d \gtrsim 64$), individual dense `cutensorContract` or `cutensorBlockSparseContract` saturates GPU compute/Tensor Cores (including FP64 or INT8-emulated FP64 `CUTENSOR_COMPUTE_DESC_64F_FIXEDPOINT_EMULATED` on Blackwell/Rubin).
     - When multiplicity blocks are small ($d \lesssim 32$, common for high-spin sectors or moderate bond dimensions), per-block `cutensorContract` is launch-bound (~5–20 µs host/plan overhead vs. sub-µs math). `cutensorBlockSparseContract` avoids per-block kernel launches by executing the whole block-sparse pattern under one plan, **provided** the plan is cached and reused across iterations (avoiding repeated descriptor/plan creation).
     - **Important `cuBLAS` Grouped GEMM caveat (verified in `CUDA.jl/lib/cublas/src/wrappers.jl`):** `cuBLAS.gemm_grouped_batched!` wraps `cublasSgemmGroupedBatched_64`, `cublasDgemmGroupedBatched_64`, and `cublasGemmGroupedBatchedEx_64`, which in cuBLAS/CUDA.jl **only support real types (`Float16`, `BFloat16`, `Float32`, `Float64`) — NOT `ComplexF32` or `ComplexF64`**. Complex tiny-block contractions must either use split-real grouped GEMM, `cuBLAS.gemm_batched!` (uniform shape buckets, supports `ComplexF32`/`ComplexF64`), `cutensorBlockSparseContract` (supports `ComplexF32`/`ComplexF64`), or a custom batched kernel.

---

### 2.3 `cuQuantum` / `cuTensorNet` (v2.16.0 in cuQuantum 26.11; `CUDA.jl/lib/cutensornet` v6.6.0)

#### API Evolution (Critical Migration Note)
Since cuTensorNet v2.9.0 (and reflected in `CUDA.jl` `v6.6.0`), NVIDIA **deprecated** the legacy plan-based contraction API (`cutensornetCreateNetworkDescriptor`, `cutensornetCreateContractionPlan`, `cutensornetContractionAutotune`, `cutensornetContractSlices`) in favor of the **network-centric API**:
- **Preferred C API:** `cutensornetCreateNetwork` → `cutensornetNetworkAppendTensor` → `cutensornetNetworkSetOutputTensor` → `cutensornetContractionOptimize` (producing `cutensornetContractionOptimizerInfo_t`) → `cutensornetNetworkSetOptimizerInfo` → `cutensornetWorkspaceComputeContractionSizes` / `cutensornetWorkspaceSetMemory` (`SCRATCH` + `CACHE`) → `cutensornetNetworkPrepareContraction` → `cutensornetNetworkAutotuneContraction` → `cutensornetNetworkContract` (accepting an optional `cutensornetSliceGroup_t` for distributed/chunked slicing).
- **Julia API (`CUDA.jl/lib/cutensornet`):** `CuNetwork{T}()`, `append_tensor!`, `set_output!`, `rehearse_contraction`, `set_optimizer_info!`, `prepare_contraction!`, `autotune!`, `contract!(net; accumulate, slices)`, `compute_gradients!`, `purge_cache!`, plus tensor decompositions `tensor_qr!`, `tensor_svd!`, `gate_split!`. (Note: `tensor_qr!`/`tensor_svd!` require host scratch workspace in addition to device workspace since CUDA 13.4 Update 1 cuSOLVER `gesvd`, handled by `with_host_workspace` in `CUDA.jl`.)

#### Where `cuTensorNet` Fits vs. Where It Does NOT Fit for SU(2) Tensor Networks

| Use Case | Fit? | Technical Rationale |
|---|---|---|
| **Outer multi-tensor contraction path optimization & slicing** (e.g., PEPS/MERA/2D networks, hypergraph partitioning with Mt-KaHyPar) | **Strong fit (for topology / dense sub-networks)** | `cutensornetContractionOptimize` + `cutensornetContractionOptimizerInfo_t` finds low-FLOP contraction trees and low-overhead mode slices under strict GPU VRAM budgets (`CUTENSORNET_MEMORY_MODEL_CUTENSOR`). Can also be used purely as an offline path optimizer if symmetry-sector effective dimensions are supplied as proxy extents. |
| **Multi-GPU distributed sliced contraction** (MPI + slice groups) | **Strong fit (dense networks)** | `cutensornetNetworkContract` with `CuTensorNetworkSliceGroup` distributes independent slices across GPUs with intermediate caching (`constant=true` + `CACHE` workspace). |
| **Large dense tensor QR / truncated SVD / GateSplit** (incl. distributed MPI+NCCL SVD) | **Good fit (large dense blocks)** | `tensor_svd!` and `tensor_qr!` wrap cuTENSOR + cuSOLVER with truncation config (`SVDConfig`) and multi-GPU distributed truncated SVD. |
| **Inner SU(2) fusion-tree algebra & dynamic F-symbol recoupling** | **Does NOT fit** | `cuTensorNet` has **zero** concept of symmetry sectors, irreps, fusion trees, or Wigner 6j/9j recoupling. Every tensor in `CuNetwork` is a dense `cutensornetTensorDescriptor_t`. |
| **Block-sparse / non-Abelian contractions with many small blocks** | **Does NOT fit** | `cuTensorNet` does not wrap `cutensorBlockSparseContract` or accept block-sparse descriptors. Running `CuNetwork` per block pair adds massive graph/optimizer/workspace overhead for a single binary contraction that `cuTENSOR` or `cuBLAS` handles directly. |

---

### 2.4 `cuTile.jl` (`JuliaGPU/cuTile.jl` v1.2.0, Dec 2026)

#### Maturity & Ecosystem Status
- **Repository & Release:** `JuliaGPU/cuTile.jl`, latest stable release **`v1.2.0`** (Dec 3, 2026; `v1.3` in active development on `main`). Targets NVIDIA's portable **CUDA Tile IR** bytecode (`v13.1`–`v13.5`), lowered to CUBIN via `tileiras` from `CUDA_Compiler_jll`.
- **Integration with `CUDA.jl`:** First-class integration since `v0.3` / `CUDA.jl v6.6`: kernels take `CuArray`s, launch via `@cuda backend=cuTile blocks=grid ...`, run on `CUDA.jl`'s task-local stream (ordering properly with `cuBLAS`/`cuTENSOR`/SIMT kernels), and achieve near-parity with NVIDIA's `cuTile Python` on RTX 5080 benchmarks (e.g., 4096³ FP32 GEMM: 42.7 vs. 43.0 TFLOPS; 8192² FP32 transpose: 803 vs. 815 GB/s; 2²⁷ FP32 vadd: 841 vs. 837 GB/s).
- **Experimental / fast-moving caveats:**
  - Only `public` and `export`ed symbols are stable; internal APIs change without deprecation.
  - `ct.foreign_call` / `ct.Tilelib` (calling MathDx SIMT libraries like `cuBLASDx`, `cuSolverDx`, `cuFFTDx`) relies on a CUDA 13.5 **preview** feature ("SIMT interoperability") that NVIDIA warns may change or be removed as early as CUDA 13.7.
  - `v1.3` introduces breaking checked integer conversions (`InexactError` device assertions; unchecked requires `% T` or `unsafe_trunc` to avoid 6–8× compute-loop slowdowns).

#### Verified Hardware, Toolchain, and Language Constraints

| Constraint Area | Verified Requirement / Limitation | Impact on SU(2) Tensor-Network Kernels |
|---|---|---|
| **Toolchain & GPU Arch** | Julia ≥ 1.11, NVIDIA Driver ≥ **580** (CUDA 13), GPU **≥ SM 8.0** (Ampere/Ada ≥ v13.2, Hopper `sm_90` ≥ v13.3, Blackwell ≥ `sm_100` ≥ v13.1). Volta/Turing unsupported. | Excludes older CUDA 12 clusters (driver < 580) and Turing GPUs. Requires CUDA 13 driver deployment on target nodes. |
| **Element Types** | Supports `Int8..64`, `UInt8..64`, `Bool`, `Float16`, `BFloat16`, `Float32`, `Float64`, `TFloat32`, FP8/FP4. **NO native `ComplexF32` / `ComplexF64` tiles.** | Complex quantum amplitudes (common in time evolution / TEBD / TDVP / topological models) must be split into `(Re, Im)` real arrays or reinterpreted as `(2, ...)` real tiles with manual complex arithmetic. |
| **Static Power-of-Two Tile Shapes** | Every `ct.Tile` dimension must be a **compile-time power of two** and type-inferrable (passed via `ct.Constant`). | Irregular SU(2) multiplicity dimensions (e.g., $d = 3, 5, 7, 13, 27$) require partial-tile padding/clipping (handled automatically by checked `ct.load`/`ct.store`, at some efficiency loss on tiny blocks). |
| **Column-Major vs. Tile IR Row-Major** | `cuTile.jl` uses 1-based Julia column-major indexing and left-aligned broadcasting. However, **Tile IR reverses dimension order (row-major)**. | Pure `cuTile.jl` hides this except for performance (dimension 1 is stride-1 contiguous) and **`ct.foreign_call` / MathDx interop**, where Julia `(M, N)` is seen transposed by `cuSolverDx`/`cuBLASDx` and constant shape parameters must be passed in reversed Tile IR order! |
| **Compilation Latency & Specialization Explosion** | First launch compiles in **~1 s** (`tileiras` CUBINs cached in 512 MiB LRU `JULIA_OBJCACHE`). A **distinct kernel is compiled** for every combination of: element type, rank, `Int32`/`Int64` index width, `ct.Constant` value, **`ct.ArraySpec`** (128B alignment, contiguity, per-dim shape/stride divisibility up to power-of-2 16), AND **memory overlap/aliasing** between array arguments! | **Major trap for SU(2) block-sparse tensors:** Launching a cuTile kernel directly per irregular block view inside a shared flat `CuVector` triggers recompilation storms across divisibility/alignment/overlap classes and forces conservative memory-ordering specializations whenever input/output views share a parent buffer. Kernels must instead operate on **packed/batched descriptor tables + uniform tile sizes** over disjoint base buffers. |
| **Control Flow & Register Spilling** | No `try`/`catch`; per-element branches evaluate both arms (must be side-effect-free); no data-dependent per-element loop trip counts; oversized tiles silently spill to slow local memory (must inspect `CUDA.memory(k).local`). | Rules out irregular tree walks, dynamic hash lookups, or variable-depth fusion-tree traversals inside cuTile kernels. |
| **Host Launch Overhead** | ~1.9–2.4 µs per launch (`v1.3-dev` on RTX 5080; previously ~4.6–9.2 µs). | Launching one kernel per tiny block is host-bound; must launch a single grid over a batch/bucket of blocks. |

#### Where `cuTile.jl` Is Viable vs. Where It Is a Trap
- **Viable (high-value niches on CUDA 13 + Ampere/Hopper/Blackwell):**
  1. **Batched block packing, unpacking, and fused permutation + scaling micro-kernels:** Moving non-contiguous/permuted SU(2) multiplicity blocks into contiguous, 128-byte-aligned buffers (or writing them back), fused with real scalar multiplication (`α * permute(block)`), using `ct.load`/`ct.store`, `ct.gather`/`ct.scatter`, or `v13.3` sparse views (`@view a[rows, ...]`).
  2. **Fused F-symbol recoupling (gather-scale-accumulate) kernels:** Applying dense or sparse small F-symbol linear combinations $\tilde{T}_{c} = \sum_{a} F_{ca}\, \mathrm{perm}(T_a)$ across batches of same-bucket degeneracy blocks in a single grid launch without materializing intermediate permuted tensors.
  3. **Custom fused epilogue / tiny-bucket batched GEMM (real or split-complex):** When many tiny blocks fall in a power-of-two bucket (e.g., $8\times 8$, $16\times 16$, $32\times 32$) and you want to fuse F-symbol weighting + GEMM + accumulation into one launch (where `cuBLAS` grouped GEMM lacks complex support and epilogue fusion, and `cuTENSOR` lacks per-block scalars).
  4. **Future/experimental batched small-block linear algebra:** Via `ct.foreign_call` to `cuSolverDx` / `cuBLASDx` once CUDA 13.5+ SIMT interop exits preview.
- **Traps (avoid using `cuTile.jl` here):**
  1. **Symbolic fusion-tree algebra, sector matching, and contraction planning** (irregular graph/tree manipulation with data-dependent control flow).
  2. **Replacing `cuBLAS` / `cuTENSOR` on medium-to-large dense blocks** (cuBLAS/cuTENSOR already deliver peak FP64, ComplexF64, and Tensor Core performance without complex-splitting, power-of-2 padding, or specialization overhead).
  3. **Per-block kernel launches on unbucketed irregular blocks** (triggers `ArraySpec` / overlap recompilation storms and µs-level host launch bottlenecks).
  4. **Distributed / multi-GPU orchestration** (cuTile is strictly single-kernel, single-GPU).

---

## 3. Workload Phase Boundary Matrix (SU(2) Tensor-Network Contractions)

The table below maps each phase of a non-Abelian SU(2) tensor-network workflow (e.g., DMRG, TEBD, TDVP, PEPS) to the optimal execution tier, concrete APIs, and explicit anti-patterns to avoid.

| Workload Phase | Primary Engine | Secondary / Optional Engine | Explicit Anti-Patterns (Do NOT Use) | Key Technical Justification |
|---|---|---|---|---|
| **1. Symbolic Fusion-Tree Planning & Sector Matching** (determine allowed $(j_1, j_2 \to j_3)$ channels, output block structure, contraction schedule, bucket assignments) | **CPU (Julia)** (`FusionTensors.jl` / `TensorKitSectors.jl`, cached per tensor signature) | **CPU + `cuTensorNet`** (`cutensornetContractionOptimize` *only* for outer multi-tensor network ordering using effective sector weights) | `CUDA.jl` kernels, `cuTile.jl`, `cuTENSOR` | Graph/tree traversal, hash-map sector lookups, and dynamic output-pattern discovery are irregular, control-flow-heavy, and take microseconds on CPU when cached across DMRG/TEBD sweeps. |
| **2. Wigner 6j / 9j / CG / F-Symbol Table Lookup & Caching** | **CPU (Julia)** (`WignerSymbols.jl` + `LRUCache.jl`), staging compact flat float/complex lookup tables to GPU once | **GPU constant/global table** (device `CuVector` uploaded once per sector-set change for GPU recoupling kernels) | Computing 6j/CG symbols on GPU per contraction; `cuTensorNet` | Exact rational/half-integer Racah/Wigner algebra belongs on CPU; tables are tiny (KB–MB) and reused across thousands of sweeps. Upload flattened numeric F-matrices to GPU memory for consumption by recoupling kernels. |
| **3. Block Packing, Unpacking & Permutation** (transpose, reshape, conjugate, align to 128B, bucket into batched/packed buffers) | **Large/medium dense blocks:** `cuTENSOR` (`cutensorPermute`, zero-copy if contraction absorbs permutation)<br>**Many small blocks (batched):** **`CUDA.jl` SIMT kernel** (handles arbitrary shapes & `ComplexF64` cleanly) | **`cuTile.jl`** (on CUDA 13 + SM ≥ 8.0 for regular/bucketed real or split-complex tiled permute + pack/unpack + scale in a single grid launch) | Per-block `NDTensorscuTENSORExt` copies (`to_zero_offset_cuarray`); launching 1 `cuTile` kernel per irregular view | `cuTENSOR` absorbs permutations inside contractions for free on large blocks. For hundreds of small blocks, a single batched `CUDA.jl` SIMT kernel (or bucketed `cuTile.jl` kernel) eliminates per-block launch overhead and avoids `cuTile`'s `ArraySpec`/overlap recompilation trap. |
| **4. Dense Degeneracy-Tensor Contraction — Large Multiplicity Blocks** ($d \gtrsim 64$) | **`cuTENSOR` v2.9** (`cutensorContract` with cached `CuTensorPlan` & shared workspace; or `cuBLAS`/`cuBLASLt` when already matrix-shaped) | **`cuTENSOR` Block-Sparse** (`cutensorBlockSparseContract`, production in v2.8+) when contracting many medium/large blocks with uniform scalar `α` and identity ops | `cuTile.jl` custom GEMM; uncached per-call `CuTensorPlan` creation with `JIT_MODE_DEFAULT` | `cuTENSOR` & `cuBLAS` natively support `Float64`/`ComplexF64`/TF32/FP64-emulation with peak Tensor Core utilization and fused mode permutations. Must resize plan cache (`> 64`) and pool workspace. |
| **5. Dense Degeneracy-Tensor Contraction — Many Small/Heterogeneous Multiplicity Blocks** ($d \lesssim 32$) | **Batched / Grouped dispatch:**<br>• **Real (`Float32`/`Float64`):** `cuBLAS.gemm_grouped_batched!` (after pack/permute) or **`cuTENSOR` `cutensorBlockSparseContract`** (with cached plan)<br>• **Complex (`ComplexF32`/`ComplexF64`):** **`cuTENSOR` `cutensorBlockSparseContract`** (cached plan) or shape-bucketed `cuBLAS.gemm_batched!` | **`cuTile.jl`** (CUDA 13 + SM ≥ 8.0) for fused tiny-bucket batched GEMM + F-symbol epilogue (real or split-complex), or **`CUDA.jl` SIMT** batched micro-GEMM for $d \le 8$ | Sequential CPU loop calling dense `cutensorContract` per block (current `NDTensors` behavior); `cuTensorNet` per block | Eliminates per-block launch latency. Note verified cuBLAS gap: `gemm_grouped_batched!` in CUDA.jl/cuBLAS lacks `ComplexF32`/`ComplexF64`, making `cutensorBlockSparseContract` or bucketed `gemm_batched!` essential for complex tensors. |
| **6. F-Symbol / Fusion-Tree Recoupling** (linear combinations $\sum_k F_{jk}\, \mathrm{perm}(T_k)$ across fusion channels before/after contraction) | **`CUDA.jl` SIMT batched kernel** (arbitrary block shapes, native `ComplexF32`/`ComplexF64`, indirect descriptor table of `(src_ptr, dst_ptr, F_coeff, perm)`) | **`cuTile.jl`** (on CUDA 13 + SM ≥ 8.0 for tiled batched gather-scale-accumulate on bucketed real/split-complex blocks); or `cuBLAS` small GEMM across flattened degeneracy × fusion-tree matrix when all channels share identical degeneracy shape | `cuTensorNet`; `cutensorBlockSparseContract` (only accepts global `alpha`/`beta`, not per-channel F-symbols) | When a fusion-tree recoupling acts purely on the structural/tree index at fixed degeneracy dimensions, it reduces to a small batched matrix multiply (`F_matrix * degeneracy_slices`). When fused with permutation across heterogeneous channels, a single batched `CUDA.jl` SIMT (or bucketed `cuTile.jl`) kernel avoids intermediate writes. |
| **7. SVD / QR Truncation** (per total-spin $j$ sector block) | **Large blocks ($m, n \gtrsim 256$):** **`CUDA.jl` `cuSOLVER`** (`gesvd!` / `gesvdj!` / `geqrf!`) or **`cuTensorNet`** (`tensor_svd!` / `tensor_qr!`, incl. multi-GPU MPI+NCCL SVD)<br>**Tiny blocks ($m, n \le 32$):** **`cuSOLVER` `gesvdjBatched!`** (supports `Float32/64`, `ComplexF32/64`, requires $m, n \le 32$) or **CPU multi-threaded LAPACK** when block sizes are tiny and PCIe round-trip is amortized or blocks are already host-staged | **Medium blocks ($32 < m, n < 256$):** Concurrent CUDA streams of `cuSOLVER` `gesvdj!`/`gesvd!` (or `gesvdaStridedBatched!` for uniform buckets); future `cuTile.jl` + `cuSolverDx` via `foreign_call` (experimental CUDA 13.5) | Unbatched single-stream `cuSOLVER` `gesvd!` on hundreds of $4\times 4$ blocks; `NDTensorsMetalExt` / `NDTensorsAMDGPUExt` (CPU round-trips) | `cuSOLVER` `gesvd!` has high per-call launch and host-workspace latency on tiny matrices (CPU LAPACK often wins for $d \lesssim 32$ unless batched via `gesvdjBatched!`). Also note: `NDTensorsCUDAExt` currently routes `ql` to CPU, and `gesvdj!` has a 32-bit workspace overflow limit on very large matrices (falling back to `QRAlgorithm()`). |
| **8. Outer Multi-Tensor Network Contraction & Slicing** (2D PEPS, MERA, circuit amplitudes, multi-GPU VRAM overflow) | **`cuTensorNet` (`CuNetwork`)** for dense multi-tensor contractions, slicing, caching, gradients, and MPI multi-GPU execution | **CPU contraction-tree planner + custom SU(2) pairwise backend** (using `cuTensorNet` optimizer info only as a path oracle, then executing each pairwise SU(2) contraction via Phases 1–6) | Feeding SU(2) symmetry tensors directly into `CuNetwork` | `cuTensorNet` excels at dense multi-tensor pathfinding/slicing/MPI distribution, but cannot execute non-Abelian block-sparse tensors directly. |

---

## 4. Recommended Architectural Takeaways for `Symmetry-cuda`

1. **Decouple Symbolic SU(2) Algebra (CPU) from Packed Numeric Execution (GPU):**
   Keep fusion-tree planning, Wigner 6j/9j evaluation, and contraction-plan construction strictly on CPU with aggressive plan caching across sweeps. Lower each contraction into a flat, device-resident execution plan (block pointer/offset tables + F-symbol weight arrays) so the GPU never traverses symbolic trees.
2. **Avoid Per-Block `NDTensors` / `NDTensorscuTENSORExt` Dispatch:**
   Do not inherit `NDTensors`'s loop-over-blocks `CuArray`-view contraction path; its non-zero offsets trigger `to_zero_offset_cuarray` copies, 128-byte misalignment copies, and per-block kernel launch serialization. Instead, store multiplicity blocks with **128-byte (or 256-byte) aligned offsets** inside pooled device arenas and dispatch across blocks in bulk.
3. **Use a Two-Regime Contraction Strategy:**
   - **Canonical post-recoupled block-sparse contractions:** Evaluate **`cuTENSOR` v2.8+/v2.9 production block-sparse API** (`cutensorBlockSparseContract`) with cached plans and pooled workspace — it natively supports `Float32`/`Float64`/`ComplexF32`/`ComplexF64` and arbitrary per-block mode permutations in one call (note: pre-materialize conjugation since only `CUTENSOR_OP_IDENTITY` is supported, and set `jit=CUTENSOR_JIT_MODE_NONE` by default unless explicitly caching JIT kernels to disk).
   - **Fused F-symbol recoupling + small-block packing/contraction:** Use **`CUDA.jl` SIMT batched kernels** as the portable, complex-safe baseline (works on CUDA 12 & 13, SM ≥ 7.5, arbitrary block shapes, native `ComplexF64`), and treat **`cuTile.jl` (v1.2+)** as an **optional CUDA 13 / SM ≥ 8.0 acceleration tier** specifically for regular, power-of-two-bucketed real/split-complex packing, fused recoupling, and tiny-bucket GEMM micro-kernels — never for irregular per-block launches.
4. **Plan for Target GPU Bring-Up:**
   Because this devbox has no GPU and no Julia installed, stage the implementation with a clean backend abstraction (`CPU` reference + `CUDA.jl` / `cuTENSOR` / optional `cuTile.jl` extensions) so all symbolic SU(2) correctness, packing plans, and numerical unit tests run immediately on CPU once Julia ≥ 1.11 is installed, and GPU kernels + `cuTENSOR` block-sparse benchmarks can be executed directly on an Ampere/Hopper/Blackwell node with driver ≥ 580.
