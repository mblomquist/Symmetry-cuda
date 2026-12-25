# `symmetries_gpu` — Multi-Symmetry Tensor & Distributed GPU/MPI DMRG Layer

Trait-based multi-symmetry tensor, GPU contraction, and serial + Stoudenmire–White real-space parallel (RSP) DMRG engine modeled on `TensorKitSectors.jl` conventions and layered on top of `../poc_su2_gpu` (`AlignedArena`, `WeightedBlockGemm`, `color_waves`, backend adapters) and `../dmrg_su2_gpu` (`DMRGConfig`, `SweepStats`, `LocalMultiRankComm`, `MPICommBackend`).

## Supported Symmetry Classes

| Family | Fusion / Braiding Traits | Concrete Types | Verified Models |
|---|---|---|---|
| **Abelian** | `UniqueFusion`, `Bosonic` | `TrivialSector`, `ZNSector{N}` (`Z2`, `Z3`, `Z4`), `U1Sector` | TFIM (`Trivial`, `Z2`), 3-state Potts (`Z3`), XXZ (`U1`) |
| **Fermionic (super-vector spaces)** | `UniqueFusion` / `SimpleFusion`, `Fermionic` | `FermionParity` (`R(1,1)=-1`, `θ(1)=-1`), `FermionNumber`, `FermionSpin`, `HubbardAbelian`, `HubbardSU2`, `HubbardSO4` | Spinless $t$–$V$ chain (`FermionNumber`, zero JW strings), 1D Fermi–Hubbard (`HubbardAbelian`, `HubbardSU2`) |
| **Non-Abelian (multiplicity-free)** | `SimpleFusion`, `Bosonic` | `SU2Sector`, `O2Sector` (`CU1Sector`), `DihedralSector{N}` (`D3Sector`/`S3Sector`, `D4Sector`), `SO4Sector` | Heisenberg (`SU2`), XXZ (`O2`), 3-state Potts (`D3`/`S3`), spin-orbital chain (`SO4`) |
| **Non-Abelian (outer multiplicity)** | `GenericFusion`, `Bosonic` | `SU3Sector` (exact Gelfand–Tsetlin CGs, $N^8_{88}=2$) | $SU(3)$ Lai–Sutherland chain (`SU3Sector`) |
| **Topological / Non-Invertible** | `SimpleFusion`, `Anyonic` (`has_dense_cg = false`) | `FibonacciAnyon` (`d_τ = φ`, `ComplexF64`), `IsingAnyon` (`d_σ = √2`, `ComplexF64`) | Fibonacci Golden Chain, Ising Anyon Chain |
| **Composite Direct Products** | Derived via `⊠` (`deligne_product`) | Arbitrary `ProductSector{Tuple{S1, S2, ...}}` (e.g., `Z2SU2`, `FermionParity ⊠ SU3`, `Z2 ⊠ Fibonacci`) | Hubbard (`fZ2 ⊠ U1 ⊠ SU2`), `fZ2 ⊠ U1`, algebraic cross-products |

## Directory Layout

- `src/SymmetriesGPU.jl`: Module entrypoint and 161 public exports.
- `src/sector_interface.jl`: `AbstractSector`, `FusionStyle`, `BraidingStyle`, `SymSpace{S}`, default A/B bend symbols.
- `src/abelian_fermion_sectors.jl`: `TrivialSector`, `ZNSector{N}`, `U1Sector`, `FermionParity`.
- `src/nonabelian_sectors.jl`: `SU2Sector`, `O2Sector`, `DihedralSector{N}`, `SO4Sector`, `SU3Sector`, `FibonacciAnyon`, `IsingAnyon`.
- `src/product_sector.jl`: `ProductSector`, `⊠`, and physics aliases (`FermionNumber`, `FermionSpin`, `HubbardAbelian`, `HubbardSU2`, `HubbardSO4`, `Z2SU2`).
- `src/sym_tensor.jl`: `GenericFusionTree`, `SymTensor{S, T}` (128B-aligned arena), `sym_to_dense`, graded fermionic permutations, `sym_permute_and_bend`, `sym_partial_trace`, `sym_svd`.
- `src/sym_contraction.jl`: Wave-colored `WeightedBlockGemm` lowering (`CPUBackend`, `MockGPUBackend`, `CUDABackend` hook with fail-fast guard), non-aliasing & alignment contracts.
- `src/generic_dmrg.jl`: Canonical 8-wire `SymMPS`/`SymMPO`/`SymHeff2Site`, zero-swap planar contractions for `Fermionic` and `Anyonic` 1D networks, Lanczos eigensolver, generic wire serialization (`serialize_sym_tensor`/`deserialize_sym_tensor`), serial `sym_dmrg_serial!`, and Stoudenmire–White `sym_dmrg_realspace_parallel!` over `SerialComm`, `LocalMultiRankComm`, and `MPICommBackend`.
- `src/physics_models.jl`: 13 symmetric `SymMPO` builders + 10 exact diagonalization (ED) references.
- `scripts/verify_sectors.jl`: Exhaustive categorical & representation-theory verification (CG orthogonality/completeness, Z-metric duality, F-unitarity, pentagon, R-unitarity, both hexagons, A/B bends).
- `scripts/verify_tensors.jl`: Tensor ops, contractions, bends, partial trace, SVD, NaN-poisoning, and alignment/aliasing contracts across CPU & MockGPU.
- `scripts/verify_symmetries.jl`: End-to-end serialization, dense MPO parity, serial DMRG, `ComplexF64` DMRG, and P=2/P=4 Stoudenmire–White RSP-DMRG vs ED.
- `scripts/run_mpi_symmetries.jl`: Live multi-process MPI Stoudenmire–White DMRG runner across all 14 benchmark models.
- `mpi_env/Project.toml`: Preconfigured Julia environment linking `MPI`, `PoCSU2GPU`, `DMRGSU2GPU`, and `SymmetriesGPU`.

## Verified Test Results (CPU-Only VM)

All tests below were executed and verified on a CPU-only Linux VM (Julia 1.11.2, `MPI.jl` v0.20.29 / MPICH):

1. **Algebraic Sector Invariants (`verify_sectors.jl`)**:
   - **68,838 / 68,838 passed** (0 failed, global max error `2.120e-14`, 22 sector classes & products including `SU3Sector` all-adjoint pentagon with $N^8_{88}=2$).
2. **Tensor & Contraction Engine (`verify_tensors.jl`)**:
   - **3,266 / 3,266 passed** (0 failed, global max error `5.684e-14`) across all 14 symmetry classes, `CPUBackend` + `MockGPUBackend` (`:split_real_grouped` & `:bucketed_uniform_alpha`), `Float64` & `ComplexF64`, `poison_output=true`, and alignment/aliasing guards.
3. **End-to-End Multi-Symmetry DMRG (`verify_symmetries.jl`)**:
   - `--backend=cpu`: **73 / 73 passed** (0 failed; serial DMRG across all 14 models, `ComplexF64` DMRG, 32 wire-serialization round-trips, P=2 and P=4 Stoudenmire–White RSP-DMRG; max energy error vs ED `<= 5.17e-13`).
   - `--backend=mockgpu`: **73 / 73 passed** (0 failed; identical precision vs ED).
   - `--backend=cuda` (without `--allow-cpu-fallback`): **fail-fast verified** (explicit error when no NVIDIA GPU / `CUDA.jl` extension is loaded).
4. **Live Multi-Rank MPI Stoudenmire–White DMRG (`run_mpi_symmetries.jl`, MPICH)**:
   - `hubbard_su2` (`fZ2 ⊠ U1 ⊠ SU2`, `P=2`, `L=6`, `chi=64`, MockGPU): `|E_RSP - E_ED| = 7.99e-15`, `|E_gathered - E_ED| = 1.49e-12`
   - `su3` (`SU(3)` `GenericFusion`, `P=2`, `L=6`, `chi=36`, MockGPU): `|E_RSP - E_ED| = 3.02e-14`, `|E_gathered - E_ED| = 2.31e-14`
   - `fibonacci` (`FibonacciAnyon`, `P=4`, `L=8`, `chi=24`, MockGPU): `|E_RSP - E_ED| = 2.66e-15`, `|E_gathered - E_ED| = 1.33e-14`
   - `xxz_o2` (`O(2)/CU(1)`, `P=4`, `L=8`, `chi=24`, MockGPU): `|E_RSP - E_ED| = 3.60e-14`, `|E_gathered - E_ED| = 1.82e-14`
   - `potts_d3` (`D_3 ≅ S_3`, `P=2`, `L=6`, `chi=27`, CPU): `|E_RSP - E_ED| = 1.49e-13`, `|E_gathered - E_ED| = 3.93e-13`
   - `tv_fermion` (`fZ2 ⊠ U1`, `P=4`, `L=8`, `chi=24`, CPU): `|E_RSP - E_ED| = 5.33e-15`, `|E_gathered - E_ED| = 8.88e-16`

## Commands

```bash
# 1. Sector categorical & CG invariants
julia --project=symmetries_gpu symmetries_gpu/scripts/verify_sectors.jl

# 2. Generic tensor & contraction engine (CPU + MockGPU + guards)
julia --project=symmetries_gpu symmetries_gpu/scripts/verify_tensors.jl

# 3. End-to-end multi-symmetry DMRG (CPU and MockGPU)
julia --project=symmetries_gpu symmetries_gpu/scripts/verify_symmetries.jl --backend=cpu
julia --project=symmetries_gpu symmetries_gpu/scripts/verify_symmetries.jl --backend=mockgpu

# 4. Live multi-rank MPI Stoudenmire-White DMRG (instantiate mpi_env first if needed)
mpiexecjl --project=symmetries_gpu/mpi_env -n 4 julia symmetries_gpu/scripts/run_mpi_symmetries.jl \
    --model=fibonacci --L=8 --chi=24 --sweeps=6 --backend=mockgpu --compare-ed

mpiexecjl --project=symmetries_gpu/mpi_env -n 2 julia symmetries_gpu/scripts/run_mpi_symmetries.jl \
    --model=hubbard_su2 --L=6 --chi=64 --sweeps=6 --backend=mockgpu --compare-ed
```

## What Still Requires Real NVIDIA GPU Hardware

- **Unverified on GPU hardware**: `PoCSU2GPUCUDAExt`, `DMRGSU2GPUCUDAExt`, `DMRGSU2GPUNCCLExt`, and a dedicated `SymmetriesGPUCUDAExt` lowering `sym_execute_plan!(::CUDABackend, ...)` to `cuBLAS` / `cuTENSOR` (currently `CUDABackend` in `sym_contraction.jl` fails fast unless `allow_cpu_fallback=true`).
- **Planar 1D contractions for `Fermionic` and `Anyonic` DMRG**: `_planar_update_left_env`, `_planar_update_right_env`, and `_planar_apply_heff` in `src/generic_dmrg.jl` currently execute block GEMMs via host BLAS `mul!` (to avoid non-planar leg-crossing Koszul/braiding signs); lowering those planar contractions to GPU batched GEMM is straightforward follow-up work when validating on NVIDIA GPUs.
- **Hardware exit gate**: Run `verify_symmetries.jl --backend=cuda` and multi-GPU MPI/NCCL runs under `compute-sanitizer --tool memcheck` on NVIDIA SM >= 8.0 GPUs with CUDA >= 12.5.
- **`cuTile.jl`**: Intentionally excluded from this layer (quarantined post-M1 per `../RFC_SU2_GPU_POC.md`).
