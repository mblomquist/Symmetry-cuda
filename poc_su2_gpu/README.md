# `poc_su2_gpu/` — Lightweight Isolated SU(2) Fusion-Tree & GPU-Adapter PoC

This directory is a **self-contained, isolated Milestone-0 Proof of Concept** validating the core mathematical, arena-alignment, wave-coloring, and backend-adapter interfaces scoped in [RFC_SU2_GPU_POC.md](../RFC_SU2_GPU_POC.md). It makes **zero modifications** to `ITensors.jl` or `NDTensors.jl`.

---

## Honest Status: What Is Real vs. Contract-Verified vs. Unverified vs. Deferred

| Component | Status | Notes |
|---|---|---|
| **SU(2) Representation Algebra** (`src/su2_algebra.jl`) | **Real & Verified on CPU** | Exact `Rational{BigInt}`-squared Condon–Shortley CG, Wigner $6j$ (overflow-safe past $j = 60$), $F$/$R$/$A$/$B$ symbols, dual metric $Z^{(j)}$, Frobenius–Schur $\nu_j = (-1)^{2j}$, bosonic twist $\theta_j = +1$. Pinned verbatim to `TensorKitSectors.jl` (`542d1eedb185`). |
| **Arbitrary-Rank Fusion-Tree Tensor & Operations** (`src/su2_tensor.jl`) | **Real & Verified on CPU** | `SU2Space`, arbitrary-rank left-associated `FusionTree`, pure-algebraic $F$/$R$/$A$/$B$ `permute_and_bend` (ranks 0–5+), `to_dense`, `dot`, `norm`, `adjoint`/`transpose`/`conj`, `tr`, `partial_trace`, and CPU reference $(2c+1)$-weighted `su2_svd` with deterministic truncation & entanglement entropy. |
| **Physically Aligned Arena & Wave-Colored Planner** (`src/arena.jl`, `src/contraction.jl`) | **Real & Verified on CPU** | Byte-backed `AlignedArena` using `posix_memalign` (enforcing physical `(UInt(ptr) + offset) % lcm(128, sizeof(T)) == 0`), complete 16-field `WeightedBlockGemm`, greedy conflict-free wave coloring (`beta=0/1`), in-degree-0 zero-fill, `NaN`-poisoned tests, non-aliasing guards, and general multi-leg contraction lowering. |
| **GPU Lowering Contract Verifier** (`MockGPUBackend` in `src/backends.jl`) | **Contract-Verified on CPU** | Validates physical alignment, arena bounds, fresh pointer-table materialization (no cached pointers), real grouped-GEMM batching, and complex `:split_real_grouped` (4-real-GEMM) + `:bucketed_uniform_alpha` lowering on a CPU-only host. |
| **NVIDIA GPU Adapter** (`ext/PoCSU2GPUCUDAExt.jl`, `CUDABackend`) | **Implemented Scaffold — UNVERIFIED on Real GPU Hardware** | Weak-dependency package extension for `CUDA.jl` v6.6 + `cuTENSOR.jl` v2.9 (`CUDA.CUBLAS.gemm_grouped_batched!` on CUDA ≥ 12.5 for real types; `(trans, shape, alpha, beta)`-bucketed `CUDA.CUBLAS.gemm_batched!` for complex types). **Not compiled or executed on NVIDIA hardware in this CPU-only VM.** Requesting `--backend=cuda` without a GPU throws a hard error unless `--allow-cpu-fallback` is explicitly passed. |
| **`cuTile.jl` Micro-Kernels** | **Explicitly Quarantined / Deferred (Post-M1)** | **Zero `cuTile.jl` code in `poc_su2_gpu/`** per external review `[BLOCKER-4]`. Requires CUDA 13 runtime+driver (`>= v"13.0"`), Julia ≥ 1.11, SM ≥ 8.0, real/split-complex, power-of-2 shapes, and disjoint buffers. |
| **Multi-GPU NVLink, `NCCL.jl`, `MPI.jl`, `cuTensorNet`, `SU(N ≥ 3)`, AD** | **Explicitly Deferred (Milestones 1–2)** | Out of scope for Milestone 0; architecture & FFI constraints documented in `RFC_SU2_GPU_POC.md` and `agent_reports/`. |

---

## Directory Layout

- `Project.toml` — Julia 1.11 stdlib-only core + `[weakdeps]`/`[extensions]` for `CUDA` / `cuTENSOR`.
- `src/PoCSU2GPU.jl` — Package entry point.
- `src/su2_algebra.jl` — Exact SU(2) CG, $6j$, $F$, $R$, $A$, $B$, $Z$ reference oracle.
- `src/arena.jl` — `posix_memalign`-backed physically aligned byte arena, bounds & alignment assertions, `NaN` poisoning, overlap checks.
- `src/su2_tensor.jl` — `SU2Space`, `FusionTree`, `SU2Tensor`, `to_dense`, pure-algebraic `permute_and_bend`, `partial_trace`, `(2c+1)`-weighted `su2_svd`.
- `src/contraction.jl` — `WeightedBlockGemm`, conflict-free wave coloring (`color_waves`), canonical/weighted/general multi-leg contraction planners.
- `src/backends.jl` — `CPUBackend`, `MockGPUBackend`, `CUDABackend` (strict opt-in fallback), `detect_gpu_stack()`.
- `ext/PoCSU2GPUCUDAExt.jl` — Optional `CUDA.jl`/`cuTENSOR.jl` GPU adapter scaffold (**unverified on hardware**).
- `scripts/verify_poc.jl` — 16-gate verification suite (G1–G16) + CPU timing & logical-vs-physical memory report.

---

## Exact Commands to Run

Requires **Julia 1.11+** (verified locally with Julia `1.11.2`).

```bash
# 1. Run full 16-gate verification on CPU reference backend:
julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl --backend=cpu

# 2. Run full 16-gate verification through MockGPUBackend (validates GPU lowering contracts on CPU):
julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl --backend=mockgpu

# 3. Verify --backend=cuda fails fast without GPU (expected hard error on CPU-only host):
julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl --backend=cuda

# 4. Run --backend=cuda with explicit opt-in CPU fallback:
julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl --backend=cuda --allow-cpu-fallback
```

### Target Hardware Verification Exit Gate (Not Yet Executed)
On an NVIDIA GPU node with **SM ≥ 8.0, CUDA Toolkit ≥ 12.5, and `CUDA.jl` v6.6 + `cuTENSOR.jl` v2.9**:
```bash
compute-sanitizer --tool memcheck \
  julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl --backend=cuda
```
