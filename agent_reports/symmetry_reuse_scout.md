# Symmetry & Reuse Scoping Report: Non-Abelian Symmetries for ITensor/NDTensors on NVIDIA GPUs

**Role:** `symmetry_reuse_scout`  
**Audit Date:** 2026-12-25  
**Scope:** Upstream ITensor ecosystem (`ITensors.jl`/`NDTensors` and next-generation ITensorNext packages), open-source non-Abelian symmetry / tensor-network libraries, representation conventions, reuse vs. rewrite vs. adapter boundaries, and subsystem effort estimates for NVIDIA CUDA GPUs.

---

## Executive Summary

The single most important finding of this audit is that **upstream ITensor has already bifurcated into two distinct architectures**, and the next-generation stack (`ITensorNext`) **already delegates non-Abelian symmetries and GPU tree transformations directly to `QuantumKitHub/TensorKit.jl` and `QuantumKitHub/TensorKitSectors.jl`**:

1. **Legacy `ITensor/ITensors.jl` + `NDTensors` (`main` @ `6e8a243a5703`)** is strictly Abelian (`QN` holds up to 4 additive/modular `QNVal`s; `NDTensors.BlockSparse` maps an $N$-tuple of leg block indices `Block{N}` to a single contiguous slice in `data::VecT`). Retrofitting SU(2) directly into `NDTensors.BlockSparse` fights core invariants of `BlockOffsets{N}`, `CombinerTensor`, `contract_blockoffsets`, `svd`, and `NDTensorscuTENSORExt`.
2. **Next-Gen ITensor stack (`ITensorBase.jl` @ `d139f132dbe5`, `GradedArrays.jl` @ `f504a553931a`, `TensorAlgebra.jl` @ `300d5e7c5ee0`, `BlockSparseArrays.jl` @ `5cb50a939f5b`)** has **already converged on `TensorKit.jl` + `TensorKitSectors.jl` + `MatrixAlgebraKit.jl`**. `GradedArrays.jl` stores `FusedGradedMatrix` buffers in `TensorKit.TensorMap`'s exact `.data` layout for zero-copy `to_tensormap` interop, wraps `TensorKitSectors.Sector` (including `SU2Irrep` and `SUNRepresentations.SUNIrrep`), and uses `TensorKitGPUArraysExt`'s `KernelAbstractions.jl` kernels for non-Abelian fusion-tree permutations, recoupling, and planar traces on GPUs.
3. **Where genuine NVIDIA GPU engineering gaps remain (even in `TensorKit.jl` v0.17 + `GradedArrays.jl`):**
   - **Per-block host launch overhead in GEMM (`mul!`) and SVD (`svd_compact!`)**: Both `TensorKit.jl` (`src/tensors/linalg.jl`) and `GradedArrays.jl` (`src/matrixalgebrakit.jl`) iterate over coupled sectors on the host, launching one `cuBLAS` GEMM or `cuSOLVER` SVD per sector block (with host-side sync/downloads for truncation in `GradedArraysGPUArraysExt`). For SU(2) MPS/PEPS where many medium/small degeneracy blocks exist, grouped/batched cuBLAS GEMM and batched/hybrid SVD are the primary missing GPU performance layers.
   - **Legacy `NDTensorscuTENSORExt` zero-offset copy hazard**: `NDTensorscuTENSORExt` copies every nonzero-offset `CuArray` view into a fresh buffer before calling `cuTENSOR.mul!`, making block-by-block `cuTENSOR` calls over a flat `BlockSparse.data` vector prohibitively allocation-heavy.
   - **High-level physics/algorithm ergonomics**: SU(2)-adapted `SiteTypes` / `OpSum` / MPO constructors and legacy `ITensorMPS.jl` compatibility (via `ITensorsITensorBaseCompat.jl` or a custom storage adapter) remain major integration surfaces.

**Strategic Recommendation:** Do **not** reimplement Wigner symbols, sector fusion categories, or fusion-tree recoupling from scratch, and do **not** hack non-Abelian channels into `NDTensors.BlockSparse`'s `Block{N}`-keyed layout. Reuse `TensorKitSectors.jl` + `WignerSymbols.jl` + `SUNRepresentations.jl` + `TensorKit.jl` (or `ITensor/GradedArrays.jl` + `ITensorBase.jl`) for the symmetry/fusion-tree engine, and concentrate custom CUDA engineering on **batched/streamed GPU block-diagonal linear algebra (grouped GEMM, batched/hybrid SVD, zero-sync truncation)** and the **adapter layer** to whichever ITensor API (`ITensorBase.jl` vs. legacy `ITensors.jl`/`NDTensors`) is targeted.

---

## 1. Upstream ITensor Ecosystem Audit

All repositories, branches, commit SHAs, licenses, file paths, and symbols below were verified directly via `gh api` on 2026-12-24/25.

### 1.1 Verified Repository Inventory

| Repository | Default Branch | Verified HEAD SHA | Last Commit Date | License (SPDX) | Role in Ecosystem |
|---|---|---|---|---|---|
| `ITensor/ITensors.jl` | `main` | `6e8a243a5703` | 2026-12-17 | `Apache-2.0` | Legacy ITensor + bundled `NDTensors` subpackage (Abelian `QN` + `BlockSparse`). |
| `ITensor/ITensorBase.jl` | `main` | `d139f132dbe5` | 2026-12-24 | `Apache-2.0` | Next-gen rewrite of `ITensors.jl` (v0.16.18); named tensors over arbitrary array/TensorKit backends. |
| `ITensor/ITensorsITensorBaseCompat.jl` | `main` | *(v0.2.0)* | 2026-12-24 | `Apache-2.0` | Compatibility layer exposing legacy `ITensors.jl` API on top of `ITensorBase.jl`. |
| `ITensor/GradedArrays.jl` | `main` | `f504a553931a` | 2026-12-23 | `Apache-2.0` | Next-gen Abelian & non-Abelian graded arrays (v0.17+); wraps `TensorKit.jl` + `TensorKitSectors.jl` + `MatrixAlgebraKit.jl`. |
| `ITensor/BlockSparseArrays.jl` | `main` | `5cb50a939f5b` | 2026-12-15 | `Apache-2.0` | Standalone non-QN block-sparse array package (v0.10.40) built on `BlockArrays.jl` + `SparseArraysBase.jl` + `MatrixAlgebraKit.jl`. |
| `ITensor/TensorAlgebra.jl` | `main` | `300d5e7c5ee0` | 2026-12-23 | `Apache-2.0` | Backend-agnostic contraction, matricization, and factorization layer (v0.23.35) with `TensorKit` & `GPUArraysCore` extensions. |
| `ITensor/FusionTensors.jl` | `main` | `dc87d8da7c6c` | 2026-06-01 | `Apache-2.0` | Earlier non-Abelian prototype (`FusionTensor` + `SectorFusionTree`) built on `BlockSparseArrays` + `GradedArrays` + `TensorKitSectors` + `WignerSymbols`. |
| `ITensor/SymmetrySectors.jl` | `main` | `5b8acabb383e` | 2025-04-01 | `Apache-2.0` | Earlier ITensor-native sector definitions (`SU`, `U1`, `ZN`, `O2`, `Fib`, `Ising`); effectively superseded by `TensorKitSectors.jl` in `GradedArrays.jl`. |
| `ITensor/GradedArraysNext.jl` | `main` | `d372be902b8f` | 2025-09-23 | `Apache-2.0` | Transitional prototype repo (inactive since Sept 2025; active work is in `ITensor/GradedArrays.jl`). |

### 1.2 Legacy `ITensor/ITensors.jl` & `NDTensors` Architecture

#### Quantum Numbers (`src/lib/QuantumNumbers/` and `src/qn/`)
- **Core types (`src/lib/QuantumNumbers/src/qn.jl`, `qnval.jl`)**:
  - `const maxQNs = 4`, `const QNStorage = SVector{maxQNs, QNVal}`, `struct QN; data::QNStorage; end`.
  - Each `QNVal` represents a single named Abelian integer charge with optional modulus `m` (i.e., $\mathbb{Z}$ or $\mathbb{Z}_m$). Addition/subtraction is strictly element-wise Abelian.
- **QN Indices & ITensors (`src/qn/qnindex.jl`, `src/qn/qnitensor.jl`, `src/qn/flux.jl`, `src/symmetrystyle.jl`)**:
  - `const QNBlock = Pair{QN, Int64}`, `const QNBlocks = Vector{QNBlock}`. A `QNIndex` stores a `QNBlocks` space plus an `Arrow` (`In`, `Out`, or `Neither`).
  - `flux(T::Tensor, block::Block)` computes the single additive sum of signed QNs over the legs of `block`; `checkflux(T)` enforces that all nonzero blocks share one identical `QN` flux.
  - Dispatch uses `SymmetryStyle` (`HasQNs` vs `NonQN` in `src/symmetrystyle.jl`).

#### `NDTensors` Block-Sparse Storage & Operations (`NDTensors/src/blocksparse/`)
- **Storage (`blocksparse.jl`, `blockoffsets.jl`, `blockdims.jl`, `blocksparsetensor.jl`)**:
  - `struct BlockSparse{ElT, VecT, N} <: TensorStorage{ElT}` holds `data::VecT` (a flat 1D vector, e.g., `Vector{ElT}` or `CuVector{ElT}`) and `blockoffsets::BlockOffsets{N}` where `const BlockOffsets{N} = Dictionary{Block{N}, Int}` (CPU-resident `Dictionaries.Dictionary`).
  - `const BlockDim = Vector{Int}`, `const BlockDims{N} = NTuple{N, BlockDim}`.
  - `const BlockSparseTensor{ElT, N, StoreT, IndsT} = Tensor{ElT, N, StoreT, IndsT} where {StoreT <: BlockSparse}`.
  - **Key structural assumption**: Every nonzero block is uniquely addressed by an $N$-tuple of per-leg block indices `Block{N}`. There is no concept of intermediate fusion channels, fusion-tree indices, outer multiplicities, or recoupling coefficients.
- **Contraction (`contract.jl`, `contract_sequential.jl`, `contract_generic.jl`, `contract_threaded.jl`)**:
  - `contraction_output` builds `blockoffsetsR::BlockOffsets{NR}` and `contraction_plan::Vector{Tuple{Block{N1}, Block{N2}, Block{NR}}}` by nested loops checking `are_blocks_contracted(block1, block2, labels1_to_labels2)`.
  - `contract!` groups `contraction_plan` by output block `blockR` and invokes per-block dense `contract!` on `blockview(T, b)` slices.
  - **Combiner (`combiner.jl`)**: `CombinerTensor` merges multiple Abelian legs into one leg via `permutedims_combine`, assuming a bijective permutation/reshaping of blocks with scalar sign factors (`fermions.jl`: `block_parity`, `block_sign`, `permfactor`). Non-Abelian leg fusion is a **unitary basis transformation** (Clebsch-Gordan / F-symbol recoupling) across blocks, not a block permutation.
- **Linear Algebra (`linearalgebra.jl`)**:
  - `svd(T::Tensor{ElT, 2, <:BlockSparse}; ...)` explicitly documents: *"This function assumes that there is one block per row/column, otherwise it fails."*
  - It loops sequentially over `eachnzblock(T)`, calls dense `svd(blockT; alg)` per block, copies singular values to CPU (`S = cpu(S)` in `_truncated_blockdim`), squares them into a flat CPU vector `d` **without quantum-dimension multiplicity weights** ($d_j = 2j+1$), sorts, and drops blocks.

#### GPU Extensions in `ITensors.jl` / `NDTensors`
There is **no `ITensorsCUDAExt`** in `ITensor/ITensors.jl` (`ext/` only contains `ITensorsChainRulesCoreExt`, `ITensorsHDF5Ext`, `ITensorsTensorOperationsExt`, `ITensorsVectorInterfaceExt`, `ITensorsZygoteRulesExt`). GPU support lives entirely in `NDTensors/ext/`:
- **`NDTensors/ext/NDTensorsCUDAExt/`** (`CUDA`, `GPUArraysCore`):
  - `adapt.jl`: `CUDAExtensions.cu` uses `Functors.fmap` + `Adapt.adapt(CuArrayAdaptor{storagemode}(), x)` to move `BlockSparse.data` to `CuVector`, keeping `BlockOffsets` on CPU.
  - `linearalgebra.jl`: `svd_catch_error(A::CuMatrix; alg="jacobi_algorithm")` wraps `CUDA.CUSOLVER.JacobiAlgorithm()` and `QRAlgorithm()` (transposing wide matrices `s[1] < s[2]` for QR). `Expose.ql` / `ql_positive` fall back to CPU (`cpu(A)` -> `adapt` back to GPU!).
  - `mul.jl`, `permutedims.jl`, `copyto.jl`, `indexing.jl`, `append.jl`: workarounds for `Exposed{<:CuArray}` with `Adjoint`/`Transpose`/`ReshapedArray` wrappers.
- **`NDTensors/ext/NDTensorscuTENSORExt/contract.jl`** (`cuTENSOR`):
  - Dispatches `NDTensors.contract!(exposedR::Exposed{<:CuArray, <:DenseTensor}, ...)` to `cuTENSOR.mul!`, catching `CUTENSORError` to fall back to `cuBLAS`.
  - **Critical GPU bottleneck**: `to_zero_offset_cuarray(a::CuArray)` returns `iszero(a.offset) ? a : copy(a)` (and always copies `ReshapedArray`). Because every `BlockSparse` block view except the first has a nonzero offset into `storage.data`, **nearly every block contraction via `cuTENSOR` allocates and copies `arrayT1`, `arrayT2`, and `arrayR`, then copies `cuR.data` back into `array(R)`**.
- **`NDTensors/ext/NDTensorsGPUArraysCoreExt/`**:
  - `blocksparsetensor.jl`: `diag` converts the entire `BlockSparseTensor` to dense; `map_diag!` uses `@allowscalar` host loops.
  - `contract.jl`: `DiagTensor` * `DenseTensor` converts `DiagTensor` to dense on GPU (or CPU-then-GPU for scalar `DiagTensor`).

### 1.3 Next-Generation ITensor Stack ("ITensorNext")

The active rewrite in `ITensor/` has already solved the architectural layering problem for non-Abelian symmetries:
- **`ITensor/ITensorBase.jl` (`ext/ITensorBaseGradedArraysExt.jl`, `ext/ITensorBaseTensorKitExt.jl`)**:
  - Named indices (`NamedUnitRange`) can directly wrap either `GradedArrays.GradedOneTo` or a native `TensorKit.ElementarySpace` (`Index(V)`), delegating contraction and factorizations through `TensorAlgebra.jl` and `MatrixAlgebraKit.jl`.
- **`ITensor/GradedArrays.jl` (`src/gradedarray.jl`, `src/fusedgradedmatrix.jl`, `src/tensorkit.jl`, `src/fusion.jl`, `src/matrixalgebrakit.jl`, `ext/GradedArraysGPUArraysExt/`)**:
  - `struct GradedArray{T, S, N, NC, ND, M <: AbstractFusedGradedMatrix{T, S}, I <: TKS.Sector} <: AbstractArray{T, N}` holds a matricized `FusedGradedMatrix` plus `axes_codomain` and `axes_domain` (storing domain axes un-dualized, dualizing them in `axes`, matching `TensorKit.HomSpace`).
  - `FusedGradedMatrix` stores a flat `buffer::V` (`DenseVector{T}`, including `CuVector{T}`) in **exact `TensorKit.TensorMap.data` layout**, enabling **zero-copy** `to_tensormap(a::GradedArray)`!
  - `TensorAlgebra.contractpermconjadd!` uses `matricized_contract_layout` to choose the minimum-copy matricization split and delegates non-Abelian permutations/twists through `TensorKit` (which invokes `TensorKitGPUArraysExt` on GPUs).
  - `ext/GradedArraysGPUArraysExt/GradedArraysGPUArraysExt.jl`: Provides a custom `KernelAbstractions.jl` `concatenate_kernel!` (one launch across all fusion-tree subblocks via device-side binary search `searchlast`), delegates `_twist!` to `TensorKit.twist!`, and currently adapts `FusedGradedVector` to CPU `Array` for `MAK.findtruncated` (truncation).
  - `ext/GradedArraysSUNRepresentationsExt/`: Directly bridges `SU{N}` to `SUNRepresentations.SUNIrrep{N, N-1}`.
  - `ext/GradedArraysMooncakeExt/`: Reverse-mode AD via `Mooncake.jl`.
- **`ITensor/FusionTensors.jl`**:
  - Implements `SectorFusionTree{S, N, M}` and `FusionTensor` backed by `BlockSparseArrays.jl` and explicit `clebsch_gordan_tensor` contractions (`src/fusion_trees/clebsch_gordan_tensors.jl`, `src/permutedims/permutedims.jl`).
  - Uses `@strided` CPU loops (`_fusiontensor_permutedims!`) and dense CG tensor contractions; has **no GPU extension** and has been largely superseded by `GradedArrays.jl`'s direct `TensorKit.TensorMap` storage & F-symbol tree-transformer path.

---

## 2. Audit of Open-Source Non-Abelian & Tensor-Network Libraries

### 2.1 Julia Ecosystem (`QuantumKitHub` & Others)

| Repository | Branch / HEAD SHA | License | Symmetry Coverage | GPU / CUDA Status | AD Support |
|---|---|---|---|---|---|
| `QuantumKitHub/TensorKit.jl` | `main` @ `494d13ed8912` (2026-12-24) | `MIT` | Arbitrary unitary fusion categories: `Trivial`, `ZNIrrep`, `U1Irrep`, `SU2Irrep`, `CU1Irrep`, `FermionParity`, `FermionNumber`, `FermionSpin`, `ProductSector`, `SUNIrrep`, Fibonacci/Ising anyons. | **Mature `TensorKitGPUArraysExt` (852 LOC)** + `TensorKitCUDAExt` (`CuTensorMap`, `curand`/`curandn`, `cuBLAS.nrm2`) + `TensorKitAMDGPUExt`. Fused `KernelAbstractions.jl` kernels for non-Abelian permute/braid/trace + cached device recoupling plans. | `ChainRulesCore`, `Enzyme`, `Mooncake`, `FiniteDifferences` extensions. |
| `QuantumKitHub/TensorKitSectors.jl` | `main` @ `542d1eedb185` (2026-11-19) | `MIT` | Pure sector/fusion-category interface: `SU2Irrep`, `U1Irrep`, `ZNIrrep`, `CU1Irrep`, `D_N`, `A_4`, `ProductSector`, fermions, anyons. | Host-side metadata (`isbits` immutable structs like `SU2Irrep(j::HalfInt)`). | Pure metadata / discrete. |
| `QuantumKitHub/WignerSymbols.jl` | `master` @ `ba1299ca4788` (2026-10-29) | `MIT` | Exact SU(2) `clebschgordan`, `wigner3j`, `wigner6j`, `racahW` via `RationalRoots` + `HalfIntegers` + `Primes` + `LRUCache`. | Host-side computation & caching (uploaded to device via recoupling tables). | N/A (exact constants). |
| `QuantumKitHub/SUNRepresentations.jl` | `main` @ `cae5c368f914` (2026-10-29) | `MIT` | General `SU(N)` irreps (`SUNIrrep{N, N-1}`), `GenericFusion()`, Littlewood-Richardson `Nsymbol`, Gelfand-Tsetlin CGCs, `SQLite`/`MemoizationKit` disk+RAM cache. | Host-side computation & caching; integrates with `TensorKit` and `GradedArrays`. | N/A (exact constants). |
| `QuantumKitHub/MatrixAlgebraKit.jl` | `main` @ `afe38c88ec24` (2026-12-24) | `MIT` | Unified decompositions (`svd_compact!`, `qr_compact!`, `eigh_full!`, `left_polar!`, truncation strategies) shared by both `TensorKit.jl` and `ITensorBase.jl`/`GradedArrays.jl`. | Supports `CuMatrix` via `CUDA`/`cuSOLVER` backends. | `Enzyme`, `Mooncake`, `ChainRulesCore` rules. |
| `QuantumKitHub/TensorOperations.jl` | `main` @ `c3fabc154240` (2026-12-22) | `MIT` | Dense & abstract contraction interface (`tensorcontract!`, `tensoradd!`, `tensortrace!`, `DefaultAllocator` / checkpointing). | `cuTENSOR` & `cuBLAS` extensions. | `ChainRulesCore`, `Enzyme`, `Mooncake`. |
| `Telum.jl` / `LurCGT.jl` *(2026 conference abstract; no public GitHub repo verified)* | N/A | Unverified | Exact integer-arithmetic CGT engine for `SU(N)`, `Sp(2N)`, `SO(N)`, `G2`; ITensor-style interface. | CPU only; GPU support listed as planned future work. | Unverified. |

#### Deep Dive into `TensorKit.jl`'s GPU Implementation (`ext/TensorKitGPUArraysExt.jl`)
Directly inspecting `ext/TensorKitGPUArraysExt.jl` reveals high-value GPU patterns worth reusing or adapting directly:
- **Fused Non-Abelian Recoupling + Permutation Kernel (`generic_batched_permute_kernel!`)**: Launches one GPU thread per destination element (`w = @index(Global, Linear) - 1`), locates its block via an inline GPU-compilable binary search (`_searchblock`), computes coordinates via precomputed dense strides, and accumulates `acc += coeff * op(data_src[_linear_index(coords, pst_src, offs_src)])` across contributing source fusion trees—**completely eliminating the CPU's extract -> BLAS recouple -> insert temporary buffers**.
- **Specialized Abelian/Single-Tree Fast Path (`unique_batched_permute_kernel!`)**: In `DeviceGenericTreeTransformer`, subblocks with only one fusion tree are split off into `device.unique_blocks` and executed via `unique_batched_permute_kernel!` in parallel with `generic_batched_permute_kernel!`.
- **Two-Pass GPU Planar Trace (`partial_trace_kernel!` + `trace_recouple_kernel!`)**: Splits traced entries into $\sim \sqrt{n_{\text{traced}}}$ chunks so threads stay load-balanced even on full traces, avoiding cuTENSOR's alignment restriction on subblock views.
- **Cached Device Transformers (`@cached device_treebraider` / `device_treetransposer` / `device_treetwister`)**: Packs recoupling matrices `coeffs` and `structs_src`/`structs_dst` into flat GPU arrays once per `(storagetype, Vdst, Vsrc, p, ...)` signature and caches them, eliminating repeated host-to-device metadata uploads across DMRG/CTMRG iterations.
- **GPU Quantum-Dimension-Weighted Truncation**: `MatrixAlgebraKit.findtruncated(values::GPUSectorVector, ...)` weights singular values by `dim(c)` ($2j+1$ for SU(2)) directly on GPU before `sortperm` and `cumsum`, then adapts only the resulting boolean mask to `Vector` in `findtruncated_svd`.
- **Remaining GPU Limitation in `TensorKit.jl`**: In `src/tensors/linalg.jl` (`mul!`) and `src/tensors/tensoroperations.jl` (`blas_contract!`), after permuting inputs into block-diagonal form, `mul!` still executes a **sequential host loop over coupled sectors `(c, b)`** calling `mul!(C, A, B, α, β)` per block (note the explicit upstream comment `# TODO: consider spawning threads for different blocks, support backends`). Similarly, `svd` runs per-sector `cuSOLVER` calls sequentially on the host.

### 2.2 Non-Julia Reference Libraries

| Library & Repo | License | Symmetry Representation | Non-Abelian Support | GPU / CUDA Status | Reuse / Reference Assessment |
|---|---|---|---|---|---|
| **QSpace v4.0** (`bitbucket.org/qspace4u`, SciPost Phys. Codebases 40, 2024) | `Apache-2.0` | Explicit generalized Clebsch-Gordan Tensors (`CGT`s in `RC_STORE`, exact high-precision) + Reduced Multiplet Tensors (`RMT`s). | Arbitrary combinations of $Z_n$, $U(1)$, $SU(n)$, $SO(2n+1)$, $Sp(2n)$, $SO(2n)$. | C++ / MATLAB MEX, CPU-focused. | **Reference only** (different language/ecosystem, CGT approach has higher rank-scaling overhead than fusion-tree F-symbols for SU(2), though instructive for general Lie algebras $B_n, C_n, D_n$). |
| **block2** (`block-hczhai/block2-preview`, pushed 2026-12-23) | **`GPL-3.0`** | Wigner-Eckart reduced matrix elements + Wigner 6j/9j recoupling specialized for spin-adapted MPO-DMRG. | $U(1)$, $SU(2)$, $SO(4)$, point groups ($D_{2h}$), $Z_n$. | C++ / Python, CPU + OpenMP/MPI (no native CUDA SU(2) tensor core). | **License-incompatible (`GPL-3.0`) for copying into MIT/Apache-2.0 code**; reference published algorithms (arXiv:2310.03920) only for spin-adapted MPO construction. |
| **LASyTen** (`tenpy/lasyten`, pushed 2026-12-17) | `Apache-2.0` | Fusion-tree backend (`fusion_tree_backend.h`, `fusion_tree_instructions.h`, `fusion_tree_permute.h`) for TeNPy v2. | Abelian + non-Abelian (`SU(2)`, `SU(N)`, anyons). | C++/Python alpha; delegates dense blocks to NumPy or PyTorch (including CUDA GPUs). | **Architecture reference**; confirms community convergence on fusion-tree + instruction-list representation for GPU backends. |
| **TeNPy** (`tenpy/tenpy`, pushed 2026-12-23) | `Apache-2.0` | Charge-conserving block-sparse `Array` (v1). | Abelian only in v1 (non-Abelian delegated to `LASyTen`). | CPU NumPy/SciPy in v1. | Not applicable for non-Abelian CUDA. |
| **YASTN** (`yastn/yastn`, pushed 2026-12-24) | **`GPL-3.0`** | Abelian block-sparse tensors with differentiable PyTorch backend. | Abelian only ($Z_n$, $U(1)$). | PyTorch CUDA backend. | **License-incompatible (`GPL-3.0`)** & Abelian-only; useful only as a cautionary benchmark (Dec 2026 arXiv:2607.28369v2 found poor GPU speedups on V100 for small-block symmetric DMRG due to per-block kernel/SVD launch latency). |
| **Cytnx** (`Cytnx-dev/Cytnx`, pushed 2026-12-22) | `Apache-2.0` | `UniTensor` with `Symmetry` objects. | $U(1)$, $Z_n$ only ($SU(2)$ remains planned). | C++/Python with CUDA/cuTENSOR for dense/Abelian. | Not applicable for non-Abelian math. |
| **SymTensor** (`yangcal/symtensor`, SciPost Phys. Codebases 10, 2023) | None/Academic | Cyclic-group irrep alignment via dense padded tensors + batched GEMM / CTF. | Abelian cyclic groups only. | Dense/batched GEMM friendly (MKL/CTF). | **Idea reference only** (padding/batching for GPU GEMM throughput). |

---

## 3. Mathematical Conventions & Mapping to NDTensors

### 3.1 Clebsch-Gordan (CGT) vs. Fusion-Tree (F-symbol) vs. Outer Multiplicity

| Aspect | Explicit CGT (`QSpace`, `FusionTensors.jl`) | Fusion-Tree + F/R/B-Symbols (`TensorKit.jl`, `GradedArrays.jl`, `LASyTen`) |
|---|---|---|
| **Tensor Decomposition (Wigner-Eckart)** | $T = \bigoplus_{\mathbf{q}} R_{\mathbf{q}} \otimes C_{\mathbf{q}}$ where $R_{\mathbf{q}}$ is the degeneracy/reduced multiplet tensor and $C_{\mathbf{q}}$ is an explicit numerical CGT tensor of shape $(d_{q_1}, \dots, d_{q_r}, \text{OM})$. | $T = \bigoplus_{c} \bigoplus_{(f_1, f_2)} M^{(c)}_{(f_1, f_2)} \otimes \big( |f_1\rangle \langle f_2| \big)$, where $f_1$ (codomain splitting tree) and $f_2$ (domain fusion tree) fuse external irreps to coupled sector $c$. |
| **Permutations & Contractions** | Contract explicit CGTs over magnetic indices $m$ (cost scales with irrep dimensions $d_j$ unless cached in `RC_STORE`), then SVD/project onto canonical CGT basis. | Algebraic tree moves using $F$-symbols (associativity: `Fsymbol(a,b,c,d,e,f)`), $R$-symbols (braiding: `Rsymbol(a,b,c)`), and $A$/$B$-symbols (bending lines). **Independent of magnetic dimension $d_j$**! |
| **SU(2) Specialization (`SimpleFusion`)** | $d_j = 2j+1$; outer multiplicity $N^{j_3}_{j_1 j_2} \in \{0,1\}$. | `Fsymbol` = $\sqrt{(2j_5+1)(2j_6+1)} W(j_1, j_2, j_4, j_3; j_5, j_6)$ (Racah $W$ / Wigner $6j$); `Rsymbol` = $(-1)^{j_1 + j_2 - j_3}$; scalar recoupling coefficients. |
| **General Compact Groups (`GenericFusion`, e.g., SU(3)+)** | Requires explicit outer-multiplicity (OM) trailing axis on CGTs and RMTs (`RC_STORE` canonicalization). | `FusionTree{I, N, M, L}` carries `vertices::NTuple{L, Int}` indexing outer multiplicity $1 \dots N^c_{ab}$; `Fsymbol` returns a rank-4 array of shape $(N^e_{ab}, N^d_{ec}, N^f_{bc}, N^d_{af})$. |
| **GPU Suitability** | High memory footprint & host CGT-contraction bottleneck when high-rank tensors or large irreps appear. | **Ideal for GPU**: All blocks sharing coupled sector $c$ are packed into a single contiguous matrix $M^{(c)}$ of size $D_{\text{cod}}(c) \times D_{\text{dom}}(c)$, so contractions reduce to **pure block-diagonal GEMM** after fused GPU tree-rearrangement (`generic_batched_permute_kernel!`). |

### 3.2 Frobenius-Schur Indicators, Duals, and Arrow Conventions

Getting sign conventions wrong is the #1 source of silent physics bugs in non-Abelian tensor networks:
- **Frobenius-Schur Phase & Indicator (`TensorKitSectors.jl/src/sectors.jl`)**:
  - $\kappa_a = \text{sign}(F^{a \bar{a} a}_a)$ (`frobenius_schur_phase(a)`), and $\nu_a = \kappa_a$ if $a = \bar{a}$ else $0$ (`frobenius_schur_indicator(a) ∈ {+1, 0, -1}` distinguishing real, complex, and pseudoreal/quaternionic irreps).
  - For **SU(2)**, every irrep is self-dual ($\bar{j} = j$), and $\nu_j = (-1)^{2j}$: $+1$ for integer spins ($j = 0, 1, 2, \dots$), **$-1$ for half-integer spins ($j = 1/2, 3/2, \dots$)**!
  - Bending a leg from codomain to domain (or reversing an arrow / taking `dag`) applies the $A$-symbol / $B$-symbol (`Asymbol`, `Bsymbol` in `TensorKitSectors.jl`), which introduces factors of $\sqrt{d_a / d_c}$ and $\kappa_a = (-1)^{2j}$. Ignoring $\nu_j = -1$ produces wrong signs in singlet contractions, MPS canonicalization, and 2-site Heisenberg/Hubbard operators!
- **Arrow / Dual Conventions Across Ecosystems**:
  - **Legacy `ITensors.jl`**: Each `QNIndex` has an `Arrow` (`In` or `Out`). Tensors have no codomain/domain bipartition; `dag(T)` flips all arrows and conjugates data.
  - **`TensorKit.jl`**: Every `TensorMap` has a strict bipartition `codomain ← domain` (`N₁` outgoing, `N₂` incoming legs), and each leg space can itself be dualized (`isdual::Bool`, implementing the $Z$-isomorphism). Domain spaces are stored un-dualized in `domain(t)` and dualized in `space(t, i)` for $i > N_1$.
  - **`ITensor/GradedArrays.jl`**: Mirrors `TensorKit.jl` (`axes_codomain`, `axes_domain` un-dualized; `axes(fa, d)` applies `conj` for $d > N_C$) so `to_tensormap` is zero-copy.
  - **Implication for ITensor-style unbipartitioned API**: An ITensor-style tensor *must* either maintain an internal canonical `(codomain, domain)` bipartition under the hood (as `ITensorBase.jl` + `GradedArrays.jl` do via `TensorAlgebra.hasbipartition`), or attach an explicit canonical fusion tree order to every tensor and convert `dag`/`permute`/contraction arrows through $A$/$B$-symbols.

### 3.3 Mapping onto NDTensors `BlockSparse` Layout (and Why It Breaks)

Comparing legacy `NDTensors.BlockSparse` to `FusedGradedMatrix` / `TensorKit.TensorMap`:

| Feature | Legacy `NDTensors.BlockSparse` | `TensorMap` / `FusedGradedMatrix` (Recommended) |
|---|---|---|
| **Block Addressing** | `BlockOffsets{N} = Dictionary{Block{N}, Int}` keyed solely by external leg block indices $(b_1, \dots, b_N)$. | Keyed by **coupled sector $c$** (block-diagonal matrix $M^{(c)}$); subblocks within $M^{(c)}$ addressed by fusion-tree pairs $(f_1, f_2)$ with deterministic offsets & strides. |
| **Non-Abelian Multi-Channel Support** | **Impossible without changing key type**: E.g., for 4 spin-1/2 legs $(1/2, 1/2, 1/2, 1/2)$, there are **two** independent invariant channels ($j_{\text{int}} = 0$ and $j_{\text{int}} = 1$) for the *same* external block tuple `(1,1,1,1)`. | Native: Both trees $f_1 = ((1/2, 1/2) \to 0)$ and $((1/2, 1/2) \to 1)$ occupy distinct rows/columns in coupled sector $c = 0$ and $c = 1$. |
| **Degeneracy vs. Magnetic Indices** | Stores full dense $(d_1 \times \dots \times d_N)$ subblocks (every $m_z$ state explicitly stored for $U(1)$). | Stores only **degeneracy/multiplicity** dimensions $(D_{b_1} \times \dots \times D_{b_N})$ per fusion tree pair—achieving the actual $O((2j+1)^k)$ memory & FLOP reduction of SU(2)! |
| **Norm, Trace, & SVD Truncation** | $\|T\|_2^2 = \sum_b \|T_b\|_2^2$; SVD truncates raw singular values equally. | $\|T\|_2^2 = \sum_c d_c \|M^{(c)}\|_F^2$; $\text{tr}(T) = \sum_c d_c \text{tr}(M^{(c)})$; SVD truncation counts each singular value in sector $c$ with **multiplicity weight $d_c$** (`2j+1` for SU(2)) for both bond dimension (`maxdim`) and truncation error (`cutoff`)! |
| **Contraction Execution** | Nested block loops -> per-block dense `contract!` (causes `cuTENSOR` offset copies on GPU). | Fused GPU tree-permute/recouple (`KernelAbstractions`) -> **block-diagonal matrix multiplication** across coupled sectors $c$ (directly compatible with `cuBLAS` & grouped/batched GEMM!). |

---

## 4. Reuse vs. Rewrite vs. Adapter Boundaries

### 4.1 License Compatibility Matrix

Both `ITensor/*` (`Apache-2.0`) and `QuantumKitHub/*` (`MIT`) use permissive licenses that are **mutually compatible** (MIT code may be depended upon or adapted into Apache-2.0 projects with attribution). **`block2` (`GPL-3.0`) and `YASTN` (`GPL-3.0`) are copyleft and must NOT be copied or linked** into an MIT/Apache-2.0 codebase.

### 4.2 Component-Level Decision Boundaries

| Subsystem | Decision | Upstream Package(s) | Technical Rationale (GPU, AD, Type Stability, Allocations) |
|---|---|---|---|
| **Sector Algebra & Category Axioms (`SU(2)`, `U(1)`, `Z_N`, product sectors, fermions)** | **REUSE directly** | `QuantumKitHub/TensorKitSectors.jl` (`MIT`) | Battle-tested `isbits` sector types (`SU2Irrep`, `ProductSector`, `FermionParity`), `FusionStyle`/`BraidingStyle` trait hierarchy, `Fsymbol`/`Rsymbol`/`Asymbol`/`Bsymbol`/`frobenius_schur_phase`. Already adopted by `ITensor/GradedArrays.jl` and `ITensor/TensorAlgebra.jl`. |
| **SU(2) Clebsch-Gordan / 6j / Racah W Symbols** | **REUSE directly** | `QuantumKitHub/WignerSymbols.jl` (`MIT`) | Exact `RationalRoots` + `HalfIntegers` arithmetic with `LRUCache`; runs on host during tree-transformer construction so zero GPU overhead. |
| **General Compact Groups (`SU(N)`, $N \ge 3$)** | **REUSE directly** | `QuantumKitHub/SUNRepresentations.jl` (`MIT`) | Ready-made `GenericFusion()` `SUNIrrep{N, N-1}` with `MemoizationKit`/`SQLite` caching and existing `GradedArraysSUNRepresentationsExt`. (For $SO(N)/Sp(2N)$ later, extend `TensorKitSectors.Sector` following QSpace's Lie-algebra algorithm.) |
| **Fusion-Tree Representation & GPU Recoupling/Permute/Trace Kernels** | **REUSE (or selectively fork/extend)** | `QuantumKitHub/TensorKit.jl` (`MIT`) + `ext/TensorKitGPUArraysExt.jl` | Already implements `FusionTree{I,N,M,L}`, `@cached` device-side `DeviceGenericTreeTransformer`, and fused `KernelAbstractions.jl` `generic_batched_permute_kernel!` / `unique_batched_permute_kernel!` / `trace_recouple_kernel!`. Zero intermediate extract/insert buffers; `isbits` kernel args; type-stable `Val{N}` dispatch. |
| **ITensor-Facing Symmetric Array & Named-Index Layer** | **ADAPT / BUILD ON** | `ITensor/GradedArrays.jl` + `ITensor/TensorAlgebra.jl` + `ITensor/ITensorBase.jl` (`Apache-2.0`) | Already provides ITensor-native `GradedArray`, `FusedGradedMatrix` (zero-copy `to_tensormap`), `NamedUnitRange`, and `Mooncake` AD. **Critical fork-in-the-road**: if legacy `ITensors.jl` / `ITensorMPS.jl` compatibility is required, build a thin storage/wrapper adapter via `ITensorsITensorBaseCompat.jl` or a new `NDTensors.FusionStorage` subtype backed by `FusedGradedMatrix`/`TensorMap` rather than mutating `NDTensors.BlockSparse`. |
| **GPU Block-Diagonal GEMM Engine (Batched / Grouped `cuBLAS` / Multi-Stream)** | **WRITE NEW (CUDA-specific)** | Custom `CUDA.CUBLAS` extension (plugging into `TensorKit.mul!` / `FusedGradedMatrix` `mul!`) | **Biggest missing GPU speedup**: Both `TensorKit.jl` and `GradedArrays.jl` currently launch `mul!` sequentially per coupled sector on the host. Implementing `cublasGemmGroupedBatchedEx` (cuBLAS 12.x+) / multi-stream CUDA Graph execution for heterogeneous block sizes directly accelerates SU(2) contractions on NVIDIA GPUs without changing the math layer. |
| **GPU Block-Diagonal Factorizations (SVD/QR/Eigh) & Zero-Sync Truncation** | **EXTEND / WRITE NEW** | Extend `MatrixAlgebraKit.jl` + `GradedArraysGPUArraysExt` + `CUDA.CUSOLVER` | Currently `GradedArraysGPUArraysExt` copies singular values to CPU (`adapt(Array, v)`) for truncation, and `MatrixAlgebraKit` loops over blocks calling `cuSOLVER` one-by-one. Small blocks ($< 64\times 64$) suffer severe `cuSOLVER` launch latency; a size-thresholded **hybrid CPU/GPU or batched/streamed SVD dispatcher** plus pure-GPU truncation (adapting `TensorKitGPUArraysExt`'s `findtruncated`) is needed. |
| **Automatic Differentiation (GPU + Non-Abelian)** | **REUSE + EXTEND** | `TensorKitEnzymeExt`, `TensorKitMooncakeExt`, `TensorKitChainRulesCoreExt`, `GradedArraysMooncakeExt`, `MatrixAlgebraKit` | `TensorKit.jl` and `MatrixAlgebraKit.jl` already maintain Enzyme + Mooncake + ChainRulesCore rules (including recent Dec 2026 Enzyme+SVD fixes). Custom grouped-GEMM / batched-SVD kernels will need matching `ChainRulesCore`/`Mooncake`/`Enzyme` custom rules to preserve end-to-end AD. |
| **Physics / MPS / MPO Layer (SU(2) `SiteTypes`, `OpSum`, Reduced Operators)** | **WRITE NEW / ADAPT** | New package / extension over `ITensorBase.jl` or `ITensorMPS.jl` | Legacy `ITensors.jl` `OpSum` assumes Abelian scalar-valued local operators (`S+`, `S-`, `Sz`). SU(2) requires spherical tensor operators (spin-$k$ irreducible tensor operators like $\mathbf{S}$ with $k=1$ or $c^\dagger$ with $k=1/2$) fused with auxiliary MPO bond irreps (cf. `MPSKitModels.jl` or `block2` theory). |

### 4.3 Critical GPU Performance & Type-Stability Pitfalls to Guard Against

1. **Host-side metadata / cache allocation overhead**: In `TensorKitGPUArraysExt`, tree transformers are `@cached` on the host (keyed by spaces & permutation) and pre-pack `coeffs`, `structs_dst`, `structs_src`, `work_offsets` into contiguous GPU arrays. Any custom NDTensors adapter **must** preserve this caching layer; rebuilding fusion trees or uploading `Dictionary` metadata per contraction will destroy GPU speedup.
2. **Small-block launch latency & `cuSOLVER` overhead**: As demonstrated in recent DMRG GPU benchmarks (arXiv:2607.28369v2, Dec 2026), SU(2) compresses bond dimensions by ~3–4x compared to $U(1)$, shrinking individual block sizes. Sequential per-block `cuBLAS`/`cuSOLVER` calls become launch-bound on H100/A100 unless grouped (`cublasGemmGroupedBatchedEx`), CUDA-graph-captured, or routed to CPU for tiny blocks.
3. **Never route non-zero-offset block views through `NDTensorscuTENSORExt`**: `to_zero_offset_cuarray` silently allocates and copies every nonzero-offset slice. With a fusion-tree matricized representation (`FusedGradedMatrix` / `TensorMap`), contractions use pure block-diagonal GEMM (`cuBLAS`) + fused `KernelAbstractions` tree-permutation kernels—bypassing `cuTENSOR` subblock alignment restrictions completely.
4. **Type stability of rank/sector parameters**: `FusionTree{I, N, M, L}` and `GradedArray{T, S, N, NC, ND, M, I}` encode ranks `(N, NC, ND)` in type parameters (unlike legacy `ITensor` which type-erases `TensorStorage` inside a mutable/untyped wrapper!). Preserving function barriers at the `ITensor` -> `TensorMap`/`GradedArray` boundary is essential to avoid dynamic dispatch on GPU hot paths.

---

## 5. Subsystem Effort Estimates

Estimates assume targeting **SU(2) first, extensible to general compact groups (`SU(N)` via `TensorKitSectors` + `SUNRepresentations`)**, on **NVIDIA CUDA GPUs**.

| Subsystem | Effort | Rationale | Key Risk Drivers |
|---|---|---|---|
| **1. Sector Algebra & Wigner / Clebsch-Gordan Backend** (`SU(2)` + `SU(N)` extensibility) | **Low** | Direct reuse of `TensorKitSectors.jl`, `WignerSymbols.jl`, and `SUNRepresentations.jl` (all MIT, already integrated into `ITensor/GradedArrays.jl`). | Adding non-$SU(N)$ compact Lie groups ($SO(N)$, $Sp(2N)$) later would raise this to **High** due to Lie-algebra CGT generation and outer-multiplicity canonicalization. |
| **2. Fusion-Tree Storage & GPU Permute/Braid/Trace Kernels** | **Medium** | Reuse `TensorKit.jl` + `TensorKitGPUArraysExt.jl` (`KernelAbstractions.jl` fused recoupling kernels) directly via `GradedArrays.jl`'s zero-copy `FusedGradedMatrix` layout. Work focuses on profiling, cache eviction tuning (GPU VRAM bounds on `@cached` device transformers), and optimizing `GenericFusion` (`SU(3)`+) memory access patterns. | High-rank tensors (e.g., 2D PEPS rank-5/6) cause combinatorial growth in fusion-tree pairs; `generic_batched_permute_kernel!` currently notes a `TODO` for non-optimal column-by-column reads in `SU(3)`. |
| **3. Batched / Grouped CUDA Block-Diagonal GEMM (`cuBLAS` / CUTLASS / Graphs)** | **High** | Neither `TensorKit.jl` nor `GradedArrays.jl` batches heterogeneous block `mul!` on GPU. Requires writing a CUDA-specific grouped GEMM dispatcher (`cublasGemmGroupedBatchedEx` or CUDA streams/graphs), pointer-array staging without host sync, and handling mixed-size sector distributions. | Pointer-array H2D upload latency vs. kernel time; `cuBLAS` version/API compatibility in `CUDA.jl`; handling $\alpha, \beta$ scaling and `Adjoint`/`Transpose` block views without copying. |
| **4. GPU Block-Diagonal Factorizations (SVD, QR, Eigh) & Zero-Sync Truncation** | **High** | `cuSOLVER` SVD is slow/launch-bound on small SU(2) blocks and fails to converge on some ill-conditioned inputs (requiring `JacobiAlgorithm`/`QRAlgorithm` fallback). Needs size-thresholded hybrid CPU/GPU or multi-stream dispatch, plus porting `TensorKitGPUArraysExt`'s GPU `dim(c)`-weighted `findtruncated` into `GradedArraysGPUArraysExt` (eliminating current CPU `adapt(Array, v)` sync). | `cuSOLVER` numerical robustness (fallback path without host stalls), VRAM workspace reuse across blocks, and exact parity of quantum-dimension-weighted truncation (`maxdim`, `cutoff`) with ITensor conventions. |
| **5. ITensor / NDTensors API Adapter Layer** | **Medium** *(on `ITensorBase.jl`)* / **Very High** *(inside legacy `NDTensors`)* | On `ITensorBase.jl` + `GradedArrays.jl`, the adapter is largely built (`ITensorBaseGradedArraysExt`, `ITensorBaseTensorKitExt`); remaining work is packaging, ergonomics, and `ITensorsITensorBaseCompat.jl` gaps. Conversely, retrofitting non-Abelian tensors natively inside legacy `ITensor/ITensors.jl` + `NDTensors.BlockSparse` + `ITensorMPS.jl` touches `QNIndex`, `Combiner`, `dag`, `svd`, `contract`, and HDF5 serialization across the legacy codebase. | Architectural drift between legacy `ITensors.jl` (`ITensorMPS.jl`) and `ITensorBase.jl`; type-erased `ITensor` wrappers causing dispatch overhead; breaking assumptions in downstream `ITensorMPS.jl` (`flux`, `QN`, `combiner`). |
| **6. Automatic Differentiation on GPU (Non-Abelian)** | **Medium** | `TensorKit.jl` (`Enzyme`, `Mooncake`, `ChainRulesCore`), `MatrixAlgebraKit.jl`, and `GradedArrays.jl` (`Mooncake`) already provide AD extensions. Effort is writing/verifying custom AD rules for any new grouped-GEMM / batched-SVD CUDA primitives and testing GPU reverse-mode stability (degenerate singular values in SU(2) multiplets). | Enzyme/Mooncake maturity on custom `CUDA.jl` / `KernelAbstractions.jl` kernels; gradient gauge-fixing for degenerate singular values across symmetry sectors. |
| **7. SU(2) Physics Layer (`SiteTypes`, Spherical Tensor `OpSum`, MPO/MPS Algorithms)** | **Very High** | No drop-in equivalent exists in `ITensors.jl` / `ITensorMPS.jl` for automatic SU(2) MPO construction from arbitrary Hamiltonians. Requires defining irreducible tensor operators (spin-$k$ operators + Clebsch-Gordan couplings), SU(2) `AutoMPO`/`OpSum` compiler, fermionic grading ($U(1) \times SU(2)$ + `FermionParity` twists), and GPU-friendly DMRG/TDVP/CTMRG Krylov matvecs. | Fermionic signs combined with non-Abelian Frobenius-Schur phases $(-1)^{2j}$; efficient sparse/compressed MPO construction for long-range or quantum-chemistry Hamiltonians; validating energies against `MPSKit.jl` / `block2`. |
| **8. Verification, Benchmarking & Numerical Parity Suite** | **Medium** | Cross-validation against dense `ITensors.jl` (expanding SU(2) tensors to full dense arrays via `fusiontensor`), `U(1)` ITensors, and `TensorKit.jl`/`MPSKit.jl` reference energies (e.g., spin-1/2 & spin-1 Heisenberg, $U(1)\times SU(2)$ Fermi-Hubbard) on CPU and NVIDIA GPUs. | Catching subtle Frobenius-Schur / arrow-convention sign errors and measuring true end-to-end GPU vs. CPU crossover bond dimensions (avoiding small-block GPU slowdowns). |
