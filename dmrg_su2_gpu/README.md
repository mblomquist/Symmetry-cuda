# `dmrg_su2_gpu/` — Multi-GPU / MPI SU(2)-Symmetric Real-Space Parallel DMRG

A modular Julia implementation of **SU(2)-symmetric 2-site DMRG** and **Stoudenmire & White (PRB 87, 155137, 2013) Real-Space Parallel DMRG**, built directly on top of the verified 16-gate SU(2) fusion-tree & aligned-arena engine in [`poc_su2_gpu/`](../poc_su2_gpu).

---

## Architecture Overview

1. **Zero-Dual-Mismatch SU(2) MPS/MPO/Environment Engine (`src/types.jl`, `src/mps_mpo.jl`, `src/eigensolver.jl`)**
   - Spin-adapted SU(2) Heisenberg MPO (`H = J ∑ S_i · S_{i+1}`) for arbitrary spin $s = \text{two\_s}/2$ (spin-1/2, spin-1 Haldane, spin-3/2, ...), with minimal bulk MPO bond space `SU2(0) => 2 ⊕ SU2(1) => 1` (dense dim 5).
   - Full two-pass reorthogonalized Lanczos eigensolver using $(2c+1)$-weighted SU(2) `dot`/`norm` and optimal 4-contraction `Heff2Site` (`L * Θ * W1 * W2 * R`).
2. **Stoudenmire & White (PRB 87, 155137) Real-Space Parallel DMRG (`src/dmrg_realspace_parallel.jl`, `src/dmrg_serial.jl`)**
   - Splits an $L$-site chain into $P$ contiguous partitions assigned to $P$ MPI ranks / GPUs (1 rank per GPU).
   - Maintains Vidal boundary inverse singular-value matrices $V_b = S_b^{-1}$ (diagonal per spin sector $j$, regularized by `v_reg`) at every inter-rank boundary.
   - Executes alternating odd/even half-sweeps in parallel across all GPUs with zero interior communication, meeting simultaneously at shared boundaries `(0|1), (2|3), ...` and `(1|2), (3|4), ...`.
   - Solves each boundary 2-site eigenproblem on the left partner with a single canonical $(2c+1)$-weighted SU(2) SVD and transmits the compact SU(2) tensors + canonical sector metadata to the right partner—guaranteeing **zero cross-rank SU(2) sector divergence**.
3. **GPU Execution Engine & 3-Tier Symmetry-Sector Dispatch (`src/gpu_dmrg_engine.jl`, `ext/DMRGSU2GPUCUDAExt.jl`)**
   - `DMRGExecutionContext` caches pointer-free Stage-A `PermutePlan`s and Stage-B byte-offset `ContractionPlan`s across Lanczos iterations (achieving >75–90% cache hit rates inside Krylov loops; zero cached raw `CuPtr`s).
   - `ext/DMRGSU2GPUCUDAExt.jl` implements device-resident `CuSU2Tensor` arenas, GPU Lanczos vector ops (`CUBLAS.nrm2`/`dotc`/`axpy!`/`scal!`), single-launch wave-colored `CUDA.CUBLAS.gemm_grouped_batched!` (real, CUDA ≥ 12.5), `(trans, shape, alpha, beta)`-bucketed `CUDA.CUBLAS.gemm_batched!` (complex), `cuTENSOR` v2.9 helper with `CUTENSOR_JIT_MODE_NONE` + `CUBLAS` fallback, and GPU per-sector `CUDA.CUSOLVER.gesvd!` with a single batched D2H kept-rank sync per bond.
4. **Compact Wire Serialization, MPI & NCCL Backends (`src/comm.jl`, `ext/DMRGSU2GPUMPIExt.jl`, `ext/DMRGSU2GPUNCCLExt.jl`)**
   - Serializes ONLY lightweight `(codomain, domain, req_align)` sector metadata + contiguous aligned multiplicity arena bytes (zero `FusionTree` serialization).
   - `LocalMultiRankComm`: deterministic in-process multi-rank backend for unit tests.
   - `DMRGSU2GPUMPIExt`: real `MPI.jl` backend (`COMM_TYPE_SHARED` 1-rank-per-GPU binding, deadlock-free 2-phase `Isend`/`Irecv!`/`Waitall`, CUDA-aware MPI stream synchronization contract).
   - `DMRGSU2GPUNCCLExt`: multi-GPU NVIDIA `NCCL.jl` + MPI-bootstrapped `UniqueID` backend with dual streams (`s_comp`, `s_comm`), `CuEvent` handoff, and grouped `NCCL.Send`/`NCCL.Recv!` over device arenas.

---

## Honest Verification Status

| Component | Verified Locally (CPU-Only 4-Core VM) | Needs Target Multi-GPU NVIDIA Hardware |
|---|---|---|
| SU(2) Heisenberg MPO & MPS vs. Exact Diagonalization (`S=1/2`, `S=1`, `Float64`/`ComplexF64`) | **Verified (`< 1e-13`)** | — |
| Serial 2-Site SU(2) DMRG vs. ED (`L=8, S=1/2`) | **Verified (`< 1e-13`)** | — |
| Stoudenmire–White RSP-DMRG (`P = 1, 2, 3, 4` via `LocalMultiRankComm`) vs. ED | **Verified (`< 1e-13`)** | — |
| **Live Multi-Process MPI** (`mpiexecjl -n 2` & `-n 4`, `DMRGSU2GPUMPIExt`) vs. ED & Serial DMRG | **Verified (`< 1e-13` on `L=8` & `< 1e-12` on `L=12`)** | CUDA-aware MPI (`MPI.has_cuda()`) GPUDirect RDMA test |
| GPU Lowering Contracts (`MockGPUBackend` + `DMRGExecutionContext` plan cache + `CUDABackend` fail-fast) | **Verified** | — |
| `ext/DMRGSU2GPUCUDAExt.jl` (`CUDA.jl` / `cuTENSOR` / `CUSOLVER`) | Syntax/AST audited only | **UNVERIFIED ON HARDWARE** — requires SM ≥ 8.0 + CUDA ≥ 12.5 + `compute-sanitizer --tool memcheck` |
| `ext/DMRGSU2GPUNCCLExt.jl` (`NCCL.jl` + MPI dual-stream NVLink) | Syntax/AST & upstream API audited only | **UNVERIFIED ON HARDWARE** — requires ≥ 2 NVIDIA GPUs + `NCCL_jll` + `compute-sanitizer --tool racecheck` |

---

## Exact Commands to Run

### 1. Full Verification Suite (CPU & `MockGPUBackend`)
```bash
# CPU backend (ED + Serial DMRG + P=1..4 Stoudenmire-White RSP-DMRG + Spin-1 Haldane + ComplexF64)
julia --project=dmrg_su2_gpu dmrg_su2_gpu/scripts/verify_dmrg.jl --backend=cpu

# MockGPUBackend (enforces physical 128B alignment, wave beta=0/1, real grouped GEMM & complex 4-real-split)
julia --project=dmrg_su2_gpu dmrg_su2_gpu/scripts/verify_dmrg.jl --backend=mockgpu
```

### 2. Real Multi-Process MPI Stoudenmire–White SU(2) DMRG (Runnable Now on Multi-Core CPU)
```bash
# 2-rank MPI on L=8 Spin-1/2 Heisenberg verified against Exact Diagonalization:
mpiexecjl --project=dmrg_su2_gpu/mpi_env -n 2 julia dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
    --L=8 --two-s=1 --nsweeps=5 --maxdim=32 --backend=cpu --check-ed

# 4-rank MPI on L=8 Spin-1/2 Heisenberg verified against Exact Diagonalization:
mpiexecjl --project=dmrg_su2_gpu/mpi_env -n 4 julia dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
    --L=8 --two-s=1 --nsweeps=5 --maxdim=32 --backend=cpu --check-ed

# 4-rank MPI on L=12 Spin-1/2 Heisenberg verified against Serial SU(2) DMRG (with MockGPUBackend):
mpiexecjl --project=dmrg_su2_gpu/mpi_env -n 4 julia dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
    --L=12 --two-s=1 --nsweeps=5 --maxdim=32 --backend=mockgpu --check-ed
```

### 3. Target Multi-GPU NVIDIA Cluster Bring-Up (Not Yet Executed on Hardware)
On a node with ≥ 2 NVIDIA GPUs (**SM ≥ 8.0, CUDA Toolkit ≥ 12.5**, `CUDA.jl` v6.6, `cuTENSOR.jl` v2.9, `MPI.jl`, and optionally `NCCL.jl`):
```bash
# Add CUDA, cuTENSOR (and optionally NCCL) into an execution environment with DMRGSU2GPU + MPI, then:
compute-sanitizer --tool memcheck \
  mpiexec -n 4 julia --project=dmrg_su2_gpu/mpi_env dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
    --L=32 --two-s=1 --nsweeps=6 --maxdim=128 --backend=cuda
```
