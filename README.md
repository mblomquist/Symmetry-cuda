# SymmetryCUDA.jl

A lean, pedagogical Julia package implementing a **unified trait-based symmetry algebra**, **GPU-aligned wave-colored grouped GEMM contractions**, and **serial + Stoudenmire–White real-space parallel (MPI) 2-site DMRG** across Abelian, Fermionic, Non-Abelian, Outer-Multiplicity, and Topological Anyon symmetries.

Built on pure Julia standard libraries (`LinearAlgebra`, `Printf`, `Random`) with optional weak-dependency extensions for `CUDA.jl` and `MPI.jl`, and mathematical conventions pinned verbatim to [`TensorKitSectors.jl`](https://github.com/QuantumKitHub/TensorKitSectors.jl).

## What This Repository Teaches & Implements

1. **Unified Categorical Symmetry Engine (`AbstractSector`)**: One generic fusion-tree tensor engine handles Abelian groups, parity-graded super-vector spaces (zero Jordan–Wigner strings), multiplicity-free non-Abelian groups, higher-rank Lie groups with outer multiplicity ($N^c_{ab} > 1$, e.g. $SU(3)$ $N^{\mathbf{8}}_{\mathbf{88}} = 2$), non-invertible topological anyons, and arbitrary Deligne products (`⊠`).
2. **GPU-Ready Block-Sparse Execution Contract**: Physically 128-byte-aligned byte arenas (`AlignedArena`), pointer-free `WeightedBlockGemm` contraction plans, greedy conflict-free wave coloring (`beta = 0` on first write, `beta = 1` thereafter), and real/complex lowering verified on CPU via `MockGPUBackend` before touching GPU hardware.
3. **Serial & Real-Space Parallel DMRG**: Canonical 8-wire zero-dual-mismatch MPS/MPO contractions, reorthogonalized Lanczos eigensolver, compact arena-only wire serialization, and Stoudenmire–White (PRB 87, 155137) real-space parallel DMRG over `SerialComm`, `LocalMultiRankComm`, and live `MPI.jl`.

See [`docs/MATH_AND_ARCHITECTURE.md`](docs/MATH_AND_ARCHITECTURE.md) for the complete mathematical conventions, categorical derivations, GPU memory/batching design, and parallel DMRG algorithm.

## Supported Symmetry Classes

| Family | Traits (`FusionStyle`, `BraidingStyle`) | Concrete Sector Types | Benchmark Models |
|---|---|---|---|
| **Abelian** | `UniqueFusion`, `Bosonic` | `TrivialSector`, `ZNSector{N}` (`Z2`, `Z3`, `Z4`), `U1Sector` | TFIM (`Trivial`, `Z2`), Spin-1/2 XXZ (`U1`) |
| **Fermionic** | `UniqueFusion` / `SimpleFusion`, `Fermionic` | `FermionParity`, `FermionNumber`, `FermionSpin`, `HubbardAbelian`, `HubbardSU2`, `HubbardSO4` | Spinless $t$–$V$ chain (`FermionNumber`), 1D Fermi–Hubbard (`HubbardSU2`, zero JW strings) |
| **Non-Abelian (Multiplicity-Free)** | `SimpleFusion`, `Bosonic` | `SU2Sector`, `O2Sector` (`CU1Sector`), `DihedralSector{N}` (`D3`/`S3`, `D4`), `SO4Sector` | Spin-1/2 & Spin-1 Haldane Heisenberg (`SU2`), XXZ (`O2`), 3-State Potts (`D3`/`S3`) |
| **Non-Abelian (Outer Multiplicity)** | `GenericFusion`, `Bosonic` | `SU3Sector` (Gelfand–Tsetlin CGs, $N^{\mathbf{8}}_{\mathbf{88}}=2$) | $SU(3)$ Lai–Sutherland chain (`SU3Sector`) |
| **Topological / Non-Invertible** | `SimpleFusion`, `Anyonic` (`has_dense_cg=false`) | `FibonacciAnyon` ($d_\tau = \varphi$), `IsingAnyon` ($d_\sigma = \sqrt{2}$) | Fibonacci Golden Chain, Ising Anyon Chain |
| **Deligne Products** | Semilattice promotion via `⊠` | Arbitrary `ProductSector{Tuple{S1, S2, ...}}` (e.g., `HubbardSU2`, `FermionParity ⊠ SU3Sector`, `Z2Sector ⊠ FibonacciAnyon`, `Z2SU2`) | Multi-symmetry condensed matter & algebraic cross-products |

## Repository Map

```text
Symmetry-cuda/
├── Project.toml                   # Root SymmetryCUDA package + weakdeps (CUDA, MPI)
├── src/
│   ├── SymmetryCUDA.jl            # Module entrypoint and public API exports
│   ├── arena.jl                   # 128B physical AlignedArena & alignment assertions
│   ├── backends.jl                # CPUBackend, MockGPUBackend, CUDABackend, WeightedBlockGemm, color_waves
│   ├── sector_interface.jl        # AbstractSector traits (FusionStyle, BraidingStyle) & SymSpace
│   ├── sectors/
│   │   ├── abelian_fermion.jl     # Trivial, Z_N, U(1), FermionParity
│   │   ├── su2_so4.jl             # SU(2) (exact BigInt 6j/CG) & SO(4)
│   │   ├── nonabelian_anyons.jl   # O(2)/CU(1), Dihedral D_N/S_3, SU(3) (GT), Fibonacci & Ising anyons
│   │   └── product.jl             # ProductSector / ⊠ + condensed-matter aliases
│   ├── tensor.jl                  # GenericFusionTree, SymTensor, permute/bend, partial trace, weighted SVD
│   ├── contraction.jl             # Wave-colored contraction planner & CPU/MockGPU/CUDA dispatch
│   ├── comm.jl                    # DMRGConfig, wire serialization, SerialComm, LocalMultiRankComm, MPICommBackend
│   ├── dmrg.jl                    # Canonical 8-wire MPS/MPO, planar/general envs, Lanczos, serial 2-site DMRG
│   ├── dmrg_parallel.jl           # partition_chain, Vidal V_b=S_b^-1, Stoudenmire–White RSP-DMRG & gather
│   └── models.jl                  # 11 symmetric MPO builders (TFIM through SU(3), Fibonacci & Ising anyons)
├── ext/
│   ├── SymmetryCUDACUDAExt.jl     # Generalized CUDA.jl grouped/batched GEMM extension (all symmetry classes)
│   └── SymmetryCUDAMPIExt.jl      # Byte-level MPI.jl transport & scalar collectives extension
├── scripts/run_mpi_dmrg.jl        # Live multi-process MPI Stoudenmire–White DMRG CLI runner
├── mpi_env/Project.toml           # Preconfigured MPI.jl environment for mpiexecjl
├── docs/MATH_AND_ARCHITECTURE.md  # Categorical conventions, GPU lowering, and RSP-DMRG architecture
└── test/                          # stdlib Test suite (sectors, tensors, DMRG + ED reference oracles)
```

## Quickstart

### 1. Run the Test Suite (`Pkg.test()`)

```bash
# Run all sector, tensor, contraction, and serial + RSP-DMRG verification tests
julia --project=. -e 'using Pkg; Pkg.test()'

# Or run a single test suite (sectors | tensors | dmrg)
SYMMETRY_TEST_FILTER=sectors julia --project=. -e 'using Pkg; Pkg.test()'
SYMMETRY_TEST_FILTER=tensors julia --project=. -e 'using Pkg; Pkg.test()'
SYMMETRY_TEST_FILTER=dmrg    julia --project=. -e 'using Pkg; Pkg.test()'
```

### 2. Run Live Multi-Rank MPI Stoudenmire–White DMRG

```bash
# 4-rank MPI Fibonacci Golden Chain (Anyonic) verified against exact fusion-tree ED
mpiexecjl --project=mpi_env -n 4 julia scripts/run_mpi_dmrg.jl \
    --model=fibonacci --L=8 --chi=24 --sweeps=6 --backend=mockgpu --compare-ed

# 2-rank MPI 1D Fermi–Hubbard (fZ2 ⊠ U(1) ⊠ SU(2)) verified against exact ED
mpiexecjl --project=mpi_env -n 2 julia scripts/run_mpi_dmrg.jl \
    --model=hubbard_su2 --L=6 --chi=64 --sweeps=6 --backend=mockgpu --compare-ed

# 2-rank MPI SU(3) Lai–Sutherland chain (GenericFusion) verified against exact ED
mpiexecjl --project=mpi_env -n 2 julia scripts/run_mpi_dmrg.jl \
    --model=su3 --L=6 --chi=36 --sweeps=6 --backend=mockgpu --compare-ed

# 2-rank MPI Spin-1 Haldane Heisenberg chain (SU(2), two_s=2)
mpiexecjl --project=mpi_env -n 2 julia scripts/run_mpi_dmrg.jl \
    --model=heisenberg_su2 --two-s=2 --L=6 --chi=32 --sweeps=6 --backend=cpu --compare-ed
```

### 3. Target NVIDIA Multi-GPU Cluster Bring-Up

On a Linux node with NVIDIA GPUs (**SM ≥ 8.0**, **CUDA Toolkit ≥ 12.5**, `CUDA.jl` ≥ 6.6, and `MPI.jl`):

```bash
compute-sanitizer --tool memcheck \
  mpiexec -n 4 julia --project=mpi_env scripts/run_mpi_dmrg.jl \
    --model=heisenberg_su2 --L=32 --chi=128 --sweeps=6 --backend=cuda
```

## Honest Verification Boundary

| Status | Scope & What Has Been Verified |
|---|---|
| **Verified on CPU & `MockGPUBackend`** | Full categorical sector invariants (CG orthogonality/completeness, Z-metric, F/R/A/B unitarity, pentagon with $N^{\mathbf{8}}_{\mathbf{88}}=2$, over/under-braid hexagons, 24 tetrahedral `6j` symmetries & $j=60$ `BigInt` overflow guard), tensor ops/contractions/partial-trace/SVD (`Float64`, `ComplexF64`, `Float32`/`ComplexF32` on `SU2`) with `NaN`-poisoned output arenas and 128B physical alignment guards, `CUDABackend` fail-fast error handling, wire serialization, and serial + `LocalMultiRankComm` Stoudenmire–White RSP-DMRG across all 11 models (including Spin-1 Haldane) vs. exact diagonalization. |
| **Verified via Live MPICH MPI (CPU)** | Multi-process `mpiexecjl` (`P = 2, 4`) runs via `ext/SymmetryCUDAMPIExt.jl` across `hubbard_su2`, `su3`, `fibonacci`, `xxz_o2`, and spin-1 `heisenberg_su2` matching exact diagonalization to `<= 7.82e-14` (`1.49e-12` gathered). |
| **Requires Real NVIDIA GPU Hardware (SM ≥ 8.0, CUDA ≥ 12.5)** | `ext/SymmetryCUDACUDAExt.jl` (`CUDA.CUBLAS.gemm_grouped_batched!` and `gemm_batched!`), CUDA-aware MPI / NVLink GPUDirect transport, `compute-sanitizer --tool memcheck` / `racecheck` validation, and lowering the planar 1D `Fermionic`/`Anyonic` DMRG environment contractions from host BLAS `mul!` to GPU batched GEMM. `cuTile.jl`, `cuTENSOR.jl`, and `NCCL.jl` are intentionally omitted until validated on multi-GPU hardware. |