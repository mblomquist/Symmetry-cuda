# HPC Scaling, FFI Memory Ownership, and CI/Benchmarking Scoping Report for SU(2) Tensor Networks on NVIDIA GPUs (ITensor / NDTensors)

**Agent:** `hpc_scaling_scout`  
**Target Workspace:** `/home/antigravity/mblomquist/Symmetry-cuda`  
**Scope:** Intra-node & inter-node GPU scaling, Julia/CUDA/cuTENSOR/cuTensorNet/NCCL/MPI FFI memory & stream safety, and CPU/GPU CI & benchmarking architecture.

---

## Executive Summary

Scaling non-abelian $\mathrm{SU}(2)$-symmetric tensor networks on NVIDIA GPUs inside the `ITensors.jl` / `NDTensors.jl` ecosystem presents three structural challenges that distinguish it sharply from dense or abelian ($\mathrm{U}(1)$ / $\mathbb{Z}_N$) GPU tensor networks:

1. **Extreme power-law block-size skew + recoupling fan-out:** Wigner–Eckart factorization splits tensors into reduced multiplicity blocks whose sizes are heavily concentrated in low-spin sectors ($j \in \{0, \tfrac{1}{2}, 1, \tfrac{3}{2}\}$), while high-spin tails create hundreds to thousands of tiny blocks. Non-abelian recoupling ($F$-moves / Wigner $6j$/$9j$ symbols) also introduces per-edge scalar weights and multi-input write fan-in to the same output multiplicity block—breaking assumptions in abelian block-sparse APIs such as `cuTENSOR`'s experimental `cutensorBlockSparseContract`.
2. **Strict FFI lifetime, alignment, and stream-ordering hazards:** Upstream `CUDA.jl` (v6.x `CUDACore`, `cuTENSOR`, `cuTensorNet`), `NCCL.jl`, and `MPI.jl` enforce subtle ownership contracts—deferred non-finalizer resource release, 128-byte alignment and zero-offset constraints in `cuTENSOR`/`NDTensorscuTENSORExt`, zero stream awareness in `MPI.jl`'s `CUDAExt`, OS-thread pinning in `NCCL.group`, and non-inherited `CUDA.device!` state across Julia tasks.
3. **Phased verification and performance methodology:** A lightweight PoC must lock down exact dense-reference correctness, algebraic invariants, single-GPU memory alignment, and host-launch overhead *before* introducing intra-node multi-GPU partitioning (NVLink/NVSwitch) and only *after* intra-node scaling is verified should inter-node MPI/NCCL distribution be added.

All upstream package APIs, file locations, and library capabilities referenced below were verified directly against the upstream `JuliaGPU/CUDA.jl`, `JuliaGPU/NCCL.jl`, `JuliaParallel/MPI.jl`, `ITensor/ITensors.jl`, `ITensor/ITensorParallel.jl`, and NVIDIA cuQuantum/cuTENSOR/cuBLAS documentation. No benchmark numbers or unverified APIs are invented.

---

## 1. Intra-Node Multi-GPU Scaling (Before Inter-Node)

### 1.1 Why SU(2) Tensor Networks Exhibit Severe GPU Load Imbalance

Under $\mathrm{SU}(2)$ symmetry, an invariant rank-$r$ tensor factorizes via the Wigner–Eckart theorem into:
- **Structural (Clebsch–Gordan / fusion-tree) tensors**, determined solely by spin labels $(j_1, \dots, j_r)$ and intermediate fusion channels, carrying irrep dimensions $d_{\text{irrep}}(j) = 2j + 1$.
- **Reduced multiplicity tensors (blocks)** $M_{\vec{j}, \vec{c}}$ of shape $(m_{j_1}, \dots, m_{j_r})$, where $m_j$ is the multiplicity (degeneracy) of spin-$j$ multiplets on each bond.

In physical DMRG, TEBD/TDVP, and 2D PEPS/CTMRG simulations (e.g., spin-$\tfrac{1}{2}$/spin-1 Heisenberg, $J_1$-$J_2$, $t$-$J$, and Hubbard models), this structure creates a **highly skewed, heavy-tailed workload**:
- **Low-spin dominance (cubic FLOP concentration):** Most kept states concentrate in $j = 0, \tfrac{1}{2}, 1, \tfrac{3}{2}$. Because pairwise block contraction FLOPs scale as $\mathcal{O}(M_a N_b K_c)$ (cubic in multiplicity), the top few low-spin blocks frequently account for the vast majority of total FLOPs and peak HBM usage, while a single giant sector can easily become a straggler that limits intra-node parallel efficiency.
- **High-spin tail (launch-overhead bound):** High-spin sectors ($j \ge 2, \tfrac{5}{2}, \dots$) spawn hundreds to tens of thousands of tiny blocks ($m_j \in [1, 16]$) with negligible arithmetic intensity. Dispatching them one-by-one as individual `cuTENSOR` or `cuBLAS` calls makes execution host-launch-starved.
- **Non-abelian recoupling fan-in & scalar weights:** Contracting two $\mathrm{SU}(2)$ tensors produces an execution DAG of weighted block contractions:
  $$C_{\gamma} \;\mathrel{+}=\; \sum_{(\alpha, \beta) \to \gamma} w_{\alpha\beta\gamma} \, \operatorname{contract}(A_{\alpha}, B_{\beta})$$
  where $w_{\alpha\beta\gamma}$ is a real recoupling coefficient (product of Wigner $6j$/$9j$ symbols and phase factors). Multiple input pairs $(\alpha, \beta)$ accumulate into the **same** output block $C_\gamma$.

#### Upstream GPU Kernel Capabilities & Verified Constraints

| Upstream Primitive | Verified Location / Status | Fit for SU(2) Contractions | Verified Caveats / Blockers |
| :--- | :--- | :--- | :--- |
| `cuTENSOR.contract!` / `plan_contraction` | `JuliaGPU/CUDA.jl`: `lib/cutensor/src/operations.jl` | Tier-1 & Tier-2 dense multiplicity blocks (arbitrary rank/permutations, real & complex) | Requires **128-byte pointer alignment** (`CUTENSOR_ALIGNMENT = UInt32(128)` in `lib/cutensor/src/types.jl`). Also `ITensor/ITensors.jl` `NDTensors/ext/NDTensorscuTENSORExt/contract.jl` currently copies any `CuArray` with nonzero `.offset` (`to_zero_offset_cuarray`) — **must be bypassed** for packed block arenas. |
| `cuTENSOR.CuTensorBS` / `cutensorBlockSparseContract` | `JuliaGPU/CUDA.jl`: `lib/cutensor/src/blocksparse/` (experimental; cuTENSOR $\ge 2.3$) | Abelian unweighted block-sparse tensors only | Takes a **single global scalar** `alpha` and `beta` (verified in `lib/cutensor/src/libcutensor.jl:545`), not per-pair Wigner $6j$/$9j$ weights $w_{\alpha\beta\gamma}$. Requires host array of `CuPtr{Cvoid}` per block. Cannot directly encode weighted non-abelian recoupling without pre-absorbing weights into copied operands. |
| `cuBLAS.gemm_grouped_batched!` | `JuliaGPU/CUDA.jl`: `lib/cublas/src/wrappers.jl:1751` (wraps `cublasGemmGroupedBatchedEx` / `cublas{S,D}gemmGroupedBatched_64`, cuBLAS $\ge 12.5$) | Tier-3 small/medium **real** blocks (per-group `alpha::Vector` directly encodes Wigner $6j$/$9j$ weights; heterogeneous $(M_g, N_g, K_g)$ in 1 launch) | **Verified type gap:** `grouped_gemm_compute_type` (`wrappers.jl:1696`) currently supports only `Float16`, `BFloat16`, `Float32`, `Float64` — **NOT `ComplexF32` or `ComplexF64`**! Also concurrent groups do not guard against output-pointer aliasing (requires conflict-free wave coloring). |
| `cuBLAS.gemm_batched!` | `JuliaGPU/CUDA.jl`: `lib/cublas/src/wrappers.jl` | Uniform-shape batches for both real and complex (`ComplexF32`/`ComplexF64`) | All matrices in a batch must have identical `(M, N, K)` (verified in `CUDA.jl/NEWS.md` v6.x check) and share one `alpha`/`beta`. Useful via size bucketing + pre-scaling or real/imag split for complex TEBD/TDVP. |
| `cuTensorNet.CuNetwork` + `CuTensorNetworkSliceGroup` | `JuliaGPU/CUDA.jl`: `lib/cutensornet/src/network.jl` (replaces deprecated `CuTensorNetwork` in `CUDA.jl` v6.6 / `cuTensorNet` $\ge 2.9$) | Multi-tensor dense networks & **slicing oversized Tier-1 blocks** across intra-node GPUs | `CuTensorNetworkSliceGroup` restricts `contract!(net; slices=...)` to a subset of slices; `pack`/`unpack!` serializes `CuTensorNetworkContractionOptimizerInfo` for broadcast across GPUs. For distributed QR/SVD of oversized single blocks, `cuTensorNet` v2.14.0 adds experimental `cutensornetCreateDistributedTensorDescriptor` (low-level bindings only in `libcutensornet.jl`, not yet high-level in `CUDA.jl`). |

---

### 1.2 Intra-Node Execution Models: Multi-Task Single-Process vs. One-Process-Per-GPU

Before touching multi-node networking, intra-node multi-GPU scaling (e.g., 4–8× NVLink/NVSwitch GPUs on a single DGX/HGX node) should be designed cleanly. Two execution models exist in Julia:

1. **Model A — Single-Process Multi-GPU (`CUDA.device!` per task + `NCCL.Communicators(devs)`):**
   - **Mechanism:** One Julia process spawns one persistent worker task per GPU (`Threads.@spawn`), immediately binds `CUDA.device!(dev)` (required because newly spawned tasks do **not** inherit the parent task's active device, per `CUDA.jl/docs/src/usage/multigpu.md`), and constructs an intra-node communicator group with `NCCL.Communicators(devs)`.
   - **Advantages:** Zero MPI launch friction for interactive workstation/notebook PoCs; immutable $\mathrm{SU}(2)$ Clebsch–Gordan / Wigner $6j$/$9j$ tables and fusion-tree caches are shared in host RAM without duplication; lightweight host-side dynamic work stealing across GPUs.
   - **Hazards:** Julia's stop-the-world GC pauses all GPU-driving threads simultaneously; `NCCL.group` pins its calling task to a single OS thread and throws `ConcurrencyViolationError` if another task issues NCCL calls on that thread (`NCCL.jl/src/group.jl`); `cuTensorNet` distributed APIs (`cutensornetDistributedResetConfiguration`) assume MPI-style ranks rather than multi-device single-process sharing.

2. **Model B — One-Process-Per-GPU (Intra-Node MPI + `NCCL.jl` or CUDA-Aware MPI) [Recommended Primary Architecture]:**
   - **Mechanism:** Launch $G$ processes on a node (via `mpiexec` or Slurm `--gpus-per-task=1`), bind each rank to its node-local GPU using `MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, rank)` + `CUDA.device!(rank_loc)` (verified in `MPI.jl/docs/examples/alltoall_test_cuda_multigpu.jl`), and create an `NCCL.Communicator` per rank via `NCCL.UniqueID` broadcast over MPI (or use CUDA-aware MPI directly).
   - **Advantages:** Eliminates cross-GPU Julia GC lock/pause contention; guarantees strict 1:1 `CuContext`-to-process isolation (eliminating device-context mismatch bugs); directly supports `cuTensorNet`'s distributed contraction/SVD APIs; and scales seamlessly from 1 node (NVLink/NVSwitch) to multi-node clusters (InfiniBand/Slingshot) without rewriting the runtime.

**Recommendation:** Architect the distributed runtime around **Model B (one rank per GPU)** as the canonical HPC design, while keeping the block-partitioning planner and `NCCL` communication wrapper agnostic enough to run **Model A** in single-node development/testing if desired.

---

### 1.3 Concrete Partitioning Strategies for Skewed SU(2) Workloads

A single partitioning strategy fails on $\mathrm{SU}(2)$ tensor networks because giant low-spin blocks and tiny high-spin tails sit in completely opposite regimes of the roofline model. Use a **three-tier hybrid partitioning and dispatch strategy** governed by two tunable thresholds ($\tau_{\text{batch}}$, $\tau_{\text{slice}}$) based on block contraction FLOPs $W = 2 M N K$ and footprint $B$:

#### Tier 1: Giant Blocks ($W > \tau_{\text{slice}}$ or single block dominates wall time / exceeds HBM budget)
- **Where they arise:** Low-spin $j \in \{0, \tfrac{1}{2}, 1\}$ blocks in large-$\chi$ DMRG, 2D cylinder DMRG, or 2D PEPS environment contractions.
- **Intra-block multi-GPU partitioning:**
  1. **Output-tile / Split-K partitioning across NVLink GPUs:** Partition either the uncontracted output modes (2D block-grid, zero reduction) or the contracted mode $K$ (Split-K with a single `NCCL.Allreduce!` of the output tile over NVLink). Prefer uncontracted-mode tiling whenever $M \cdot N$ is large enough to saturate all $G$ GPUs, falling back to Split-K when $K \gg M, N$ (common in effective-Hamiltonian projections).
  2. **`cuTensorNet` Slice-Group Distribution (for multi-tensor subnetworks, e.g., PEPS/CTMRG):** Build a `CuNetwork` per GPU, run `rehearse_contraction` on rank 0 with a memory/slice budget, serialize the optimizer path with `cuTensorNet.pack(info)`, broadcast the byte vector, unpack with `cuTensorNet.unpack!`, assign disjoint `CuTensorNetworkSliceGroup` ranges to each GPU (note: fixed off-by-one bug in `CUDA.jl` v6.x `CuTensorNetworkSliceGroup(ids)`), execute `contract!(net; slices=group)`, and sum partial outputs via `NCCL.Allreduce!`.
  3. **Oversized SVD/QR Decomposition:** When a single spin sector's SVD dominates DMRG/TEBD truncation time or exceeds single-GPU VRAM, evaluate `cuTensorNet` v2.14.0+'s experimental distributed decomposition (`cutensornetCreateDistributedTensorDescriptor` + collective `cutensornetTensorSVD`/`QR` over the communicator bound by `cutensornetDistributedResetConfiguration`), or a custom NVLink tall-skinny QR / randomized-SVD path.

#### Tier 2: Medium Blocks ($\tau_{\text{batch}} \le W \le \tau_{\text{slice}}$)
- **Cost-Weighted Output-Owner Bin Packing (LPT):**
  - Group contraction tasks by **output multiplicity block** $C_\gamma$ so all incoming recoupling edges $(\alpha, \beta) \to \gamma$ execute on the GPU owning $C_\gamma$. This eliminates inter-GPU partial-sum reductions on output blocks.
  - Estimate each output block's execution cost using a roofline proxy:
    $$\hat{t}_\gamma = \sum_{(\alpha,\beta)\to\gamma} \max\!\left(\frac{2 M_\alpha N_\beta K_{\alpha\beta}}{P_{\text{peak}}},\; \frac{\operatorname{bytes}(A_\alpha) + \operatorname{bytes}(B_\beta) + 2\operatorname{bytes}(C_\gamma)}{B_{\text{HBM}}}\right) + t_{\text{launch}}$$
  - Sort output blocks descending by $\hat{t}_\gamma$ and assign each to the GPU with the minimum accumulated load that still satisfies its HBM capacity cap (Longest Processing Time first — LPT heuristic).
  - **2D Cyclic / Affinity-Aware Rebalancing Across Sweeps:** In DMRG, bond dimensions and sector multiplicities evolve gradually between adjacent sweeps. Retain the previous sweep's sector-to-GPU assignment (minimizing migration traffic) and trigger a full LPT rebalance only when measured or estimated load skew $\Lambda = \max_g L_g / \bar{L}$ exceeds a hysteresis threshold (e.g., $\Lambda > 1.15$).
  - **Dispatch:** Execute each medium block via cached `cuTENSOR.CuTensorPlan` (for arbitrary mode permutations) or `cuBLAS` GEMM (when modes are already matricized/contiguous).

#### Tier 3: High-Spin Tail / Tiny Blocks ($W < \tau_{\text{batch}}$)
- **Rule:** Never split or scatter individual tiny blocks across GPUs; network and launch latency dwarf microseconds of compute. Assign whole high-spin sector clusters to GPUs (filling residual LPT slack).
- **Conflict-Free Wave Coloring + Batched Execution:**
  1. Partition the contraction edge list $\{(\alpha_i, \beta_i, w_i) \to \gamma_i\}$ on each GPU into the minimum number of **conflict-free waves** (greedy edge coloring by output block ID $\gamma_i$) so no two contractions in the same wave write to the same $C_\gamma$. Wave 1 uses $\beta = 0$; waves $w > 1$ use $\beta = 1$.
  2. **Real precision (`Float64`, `Float32`):** Dispatch each wave in a single call to `cuBLAS.gemm_grouped_batched!` with per-group `alpha = w_i` (applying Wigner $6j$/$9j$ recoupling factors inside the GEMM epilogue with zero extra memory pass!).
  3. **Complex precision (`ComplexF64`, `ComplexF32`):** Because `CUDA.jl`'s `cuBLAS.gemm_grouped_batched!` currently rejects complex types (`grouped_gemm_compute_type` returns `nothing`), bucket tiny blocks by `(M, N, K)` into `cuBLAS.gemm_batched!` (with pre-scaled or 3M/4M real-imag grouped GEMM) **or** capture the entire small-block tail into a reusable **CUDA Graph** (`CUDA.@captured`) whenever the sector graph repeats across Lanczos/Krylov iterations (e.g., 10–50 `H_eff * ψ` matvecs per DMRG site!).
  4. **Tiny-block SVD:** For tiny sectors ($m_j \le 16$), avoid per-block `cuSOLVER`/`cuTensorNet` launch overhead by either batching small SVDs (e.g., cuSOLVER batched Jacobi SVD `gesvdjBatched`) or asynchronously offloading the tiny high-spin tail to multi-threaded host LAPACK on a concurrent Julia task while the GPU processes the dominant low-spin sectors.

---

### 1.4 Synchronization and Collective Overlap Opportunities

#### Verified Upstream Collective Constraints
- **`NCCL.jl` does NOT wrap variable-size collectives (`Alltoallv`):** Verified directly in `JuliaGPU/NCCL.jl/docs/src/index.md` and `src/collective.jl` (only fixed-size `Alltoall!`, `Allreduce!`, `Reduce!`, `Broadcast!`, `Allgather!`, `ReduceScatter!`, `Gather!`, `Scatter!`, plus `Send`/`Recv!`).
- **Idiomatic irregular SU(2) redistribution with `NCCL.jl`:** Pack all blocks destined from rank $r$ to peer $p$ into one contiguous device staging slice per peer, then issue all peer transfers inside a single `NCCL.group() do ... end` using `NCCL.Send` and `NCCL.Recv!` (the standard NVIDIA NCCL pattern for variable-size all-to-all). This coalesces small high-spin blocks into one bulk NVLink/RDMA transfer per peer.

#### Dual-Stream Compute/Communication Overlap Pattern
Each GPU rank maintains at least two explicit streams:
- `s_comp`: compute stream (task-local default or explicit `CuStream()`).
- `s_comm`: dedicated communication stream (`CuStream()` on the communicator's device; optionally high priority via `CUDA.priority!(:high)` so collectives preempt tail compute kernels when ready).

**Pipeline for Distributed Contraction / DMRG `H_eff * ψ`:**
1. **Local-resident vs. remote-dependent split:** Classify each GPU's assigned contraction edges into *local-ready* (both $A_\alpha$ and $B_\beta$ already resident) and *remote-waiting* (requires peer block via NVLink/MPI).
2. **Post async communication on `s_comm`:**
   - With `NCCL.jl`: enqueue grouped `NCCL.Send`/`NCCL.Recv!` on `s_comm` (using `stream=s_comm`). Record a `CuEvent` `ev_recv` on `s_comm` after the group exits.
   - With CUDA-aware `MPI.jl`: synchronize the producing stream first (`CUDA.synchronize(s_prod)` — mandatory because `MPI.jl` is stream-unaware!), then post `MPI.Isend` / `MPI.Irecv!` with `MPI.MultiRequest`.
3. **Overlap compute on `s_comp`:** While remote blocks are in flight, execute all local-ready Tier-1/Tier-2/Tier-3 contractions on `s_comp`.
4. **Device-side handoff (zero host stall for NCCL):** Call `CUDA.wait(ev_recv, s_comp)` (enqueueing a GPU-side stream wait without blocking the Julia host thread), then launch the remote-dependent contractions on `s_comp`.
5. **Upgrading `ITensorParallel.jl` for GPU DMRG:** Currently `ITensor/ITensorParallel.jl/src/mpisumterm.jl` and `mpi_extensions.jl` parallelize MPO sum terms by serializing entire `ITensor` objects to CPU bytes (`MPI.serialize`) and running `MPI.Gatherv!` to rank 0 + `MPI.Bcast!`. For GPU SU(2) DMRG, replace this with device-resident `NCCL.Allreduce!` (or CUDA-aware `MPI.Allreduce!`) directly over the flat multiplicity data buffer, overlapping reduction of finished sectors on `s_comm` with local contraction of remaining sectors on `s_comp`.

#### Structural Determinism Across Ranks (Critical Lesson from `ITensorParallel.jl`)
In `ITensor/ITensorParallel.jl/src/mpisumterm.jl`, the ITensor maintainers document a subtle distributed bug:
> *"Floating point precision errors have been seen to build up enough to make their block sparse structure inconsistent, especially when multithreading block sparse operations are involved."*

In multi-GPU SU(2) DMRG/TEBD, non-deterministic reduction orders across GPUs can cause near-threshold singular values or degenerate multiplets to truncate differently on different ranks, corrupting shared block-sparse index structures. **Mitigation:**
- Perform SVD truncation decisions (kept multiplet counts per spin $j$) canonically on rank 0 (or via a deterministic `Allgather` of singular values + identical rank-0 tie-breaking mask broadcast to all ranks), matching `ITensorParallel.jl`'s `replacebond!` broadcast discipline.
- Where deterministic block-sparse contraction is needed for debugging/reproducibility, enable `reproducible=true` (`CUTENSOR_OPERATION_DESCRIPTOR_BLOCKSPARSE_REPRODUCIBLE` in `lib/cutensor/src/blocksparse/operations.jl`) or fixed-order wave accumulation.

---

### 1.5 Inter-Node Scaling Architecture (Milestone 2 — After Intra-Node Is Proven)

Once single-node NVLink scaling is verified, inter-node scaling adds a second hierarchy level:
- **Process & topology mapping:** 1 MPI rank per GPU across $N$ nodes ($G_{\text{node}}$ GPUs/node); split `MPI.COMM_WORLD` into `comm_intra` (`MPI.COMM_TYPE_SHARED`) and `comm_inter`.
- **Transport selection:**
  - **Option 1 (Multi-node `NCCL.jl` bootstrapped via `MPI.jl`):** Rank 0 generates `NCCL.UniqueID()`, broadcasts via `MPI.Bcast!`, and all ranks construct a global `NCCL.Communicator`. NCCL automatically selects NVLink/NVSwitch intra-node and GPUDirect RDMA (InfiniBand/RoCE/Slingshot) inter-node, with full CUDA-stream integration.
  - **Option 2 (System CUDA-aware `MPI.jl`):** Required on clusters where `NCCL_jll` is incompatible (see packaging caveat below) or where `MPI.Alltoallv!` / `MPI.Iallreduce!` over Cray MPICH / Open MPI + UCX is preferred. Verify at startup via `MPI.has_cuda()` (Open MPI) or Cray `MPICH_GPU_SUPPORT_ENABLED=1` + `libmpi_gtl_cuda.so` preload (`MPI.jl/docs/src/usage.md`).
- **Verified Packaging / Runtime Caveat on HPC Clusters:**
  - `NCCL.jl/docs/src/index.md` explicitly states that **`NCCL_jll` has NO builds for a local CUDA toolkit (`local_toolkit=true`)** and only supports Linux.
  - Meanwhile, system CUDA-aware MPI / PETSc / cuQuantum modules on HPC supercomputers often require `CUDA.set_runtime_version!(local_toolkit=true)` so Julia and system MPI share the exact same CUDA driver/runtime ABI.
  - **Actionable design rule:** Abstract collective transport behind a thin internal interface (`SU2CommBackend`: `NCCLBackend` vs. `CUDAAwareMPIBackend` vs. `HostStagedMPIBackend`) so workstation/cloud/container deployments use `NCCL_jll` seamlessly while HPC clusters running `local_toolkit=true` can fall back cleanly to system CUDA-aware MPI (or system-linked `libnccl.so` if added later).

---

## 2. Memory Ownership, Stream Ordering, and Lifetime Hazards Across FFI Boundaries

Every hazard below is grounded in the verified implementation of `JuliaGPU/CUDA.jl` (v6.x), `JuliaGPU/NCCL.jl`, and `JuliaParallel/MPI.jl`.

### 2.1 Julia GC, `CUDA.jl` Stream-Ordered Memory Pools, and Deferred Destruction

- **No CUDA destroy calls inside GC finalizers:** As documented in `CUDACore/src/resources.jl` and `CUDA.jl/NEWS.md` (v6.5+), CUDA resource destruction can synchronize the entire GPU and stall/deadlock the GC thread. `CUDA.jl` uses `CUDACore.resource_finalizer` to retire resources onto a lock-free queue that is drained asynchronously by regular tasks (stream-ordered `cuMemFreeAsync` for pooled device/host/unified memory; blocking destroys deferred to OOM or `CUDA.reclaim()`).
- **Custom FFI wrappers MUST follow this pattern:** Any custom C/C++ wrapper (e.g., if binding `cutensornetDistributed*`, custom CUTLASS kernels, or raw `cuTENSOR` descriptors directly) must **never** call `cutensorDestroy*` / `cutensornetDestroy*` / `cudaFree` directly inside a raw `Base.finalizer`. Either wrap existing `CUDA.jl` structs or register cleanup with `CUDACore.resource_finalizer` (or explicit scoped `do`-blocks with deterministic `unsafe_destroy!`).
- **`CUDA.unsafe_free!` hazards with escaped pointers:** Calling `CUDA.unsafe_free!(buf)` eagerly returns `buf` to the stream-ordered memory pool on the stream that `CUDACore`'s `Managed` struct (`CUDACore/src/resources/managed.jl`) believes last used `buf`.
  - **Hazard:** If a raw `CuPtr` obtained via `pointer(buf)` was passed to an FFI call executing on a *different* stream `s2` (or to `MPI.Isend` / `NCCL.group`), calling `unsafe_free!(buf)` before `s2` / MPI finishes causes immediate memory reuse while the async consumer is still reading/writing → **silent corruption or illegal memory access**.
  - **Rule:** Never call `unsafe_free!` on buffers passed to non-blocking MPI until `MPI.Wait`/`Waitall` returns, or on buffers inside `NCCL.group` until the group closes and `s_comm` is synchronized/ordered.

### 2.2 `GC.@preserve` and Multi-Buffer Pointer Extraction Races

- **`Managed` stream-ownership tracking (`CUDACore/src/resources/managed.jl` & `CUDA.jl/docs/src/usage/multitasking.md`):**
  - `CUDA.jl` tracks the last stream/epoch that touched each `CuArray`. Taking `pointer(a)` attributes subsequent work to the *current task's stream* and marks the buffer `escaped = true`.
  - **Subtle concurrency hazard (verified in `NCCL.jl/src/communicator.jl`):** Converting multiple `CuArray`s to `CuPtr` one by one (`[pointer(b) for b in blocks]`) can yield between iterations if synchronization is triggered, allowing another task to acquire the first buffer on a different stream before the FFI call is enqueued!
  - **Subtle GC hazard:** When constructing a host `Vector{CuPtr{Cvoid}}` for `cutensorBlockSparseContract` or `cuBLAS.gemm_grouped_batched!`, the raw `CuPtr` vector does **not** root the underlying `CuArray` objects for Julia's GC. If an intermediate view/buffer becomes unreachable after `pointer(b)` is extracted, GC can retire it during a subsequent allocation before `ccall` executes.
  - **Mitigation:** Always wrap pointer-array extraction and the FFI `ccall` inside `GC.@preserve block_arrays begin ... end`, keep all SU(2) blocks inside a single long-lived parent `CuVector` arena (so one `GC.@preserve arena` roots every block!), and avoid yielding between pointer extraction and stream submission.

### 2.3 `cuTENSOR` & `cuTensorNet` Opaque Handles, Plans, Descriptors, and Workspaces

| Object | Upstream Lifecycle / Ownership Rule | Concrete Hazard & Required Guardrail |
| :--- | :--- | :--- |
| `cuTENSOR.handle()` / `cuTensorNet.handle()` | Task-local, context-bound borrowed handle (`HandleCache{CuContext, ...}` in `cuTENSOR.jl` & `cuTensorNet.jl`). | **Hazard:** Caching `handle()` in a global struct or passing it across tasks / `device!` switches violates cuTensorNet's strict rule that a handle's device cannot change after `cutensornetCreate()` (NVIDIA docs). **Guardrail:** Always call `cuTENSOR.handle()` / `cuTensorNet.handle()` dynamically on the executing task after `CUDA.device!`. |
| `cuTENSOR.CuTensorPlan` | Binds `plan.ctx = context()` and embeds `plan.workspace::CuVector{UInt8}` (`lib/cutensor/src/types.jl`). Ad-hoc `contract!` immediately calls `CUDACore.unsafe_free!(actual_plan)` after enqueue (`operations.jl:407`). | **Hazard 1:** Sharing one cached `CuTensorPlan` concurrently across two streams races on `plan.workspace`! **Hazard 2:** Re-creating plans per contraction adds severe CPU latency for hundreds of SU(2) blocks. **Guardrail:** Cache plans per `(CuContext, stream_id, shape/strides/modes/eltype/op)` with bounded LRU eviction + explicit `unsafe_free!`, OR decouple plan handles from per-stream scratchpad workspaces via the low-level `cutensorContract` API. |
| `cuTENSOR.CuTensor` alignment & offset | Enforces 128-byte alignment (`CUTENSOR_ALIGNMENT = UInt32(128)`); `NDTensorscuTENSORExt/contract.jl` copies any nonzero-offset `CuArray`. | **Hazard:** Packing SU(2) multiplicity blocks tightly into a flat `CuVector` triggers silent full-block device copies on every block after block 1! **Guardrail:** Pad every block's starting offset in the flat arena to a multiple of **128 bytes** (16 `Float64` / 8 `ComplexF64`), and invoke `cuTENSOR` via `CuTensorDescriptor` / low-level `contract!` bypassing `to_zero_offset_cuarray`. |
| `cuTensorNet.CuNetwork` & `Workspace` | `CuNetwork` owns `inputs`, `output`, `gradients`, `adjoint`, `info`, and `workspace::Workspace` (`device_scratch`, `device_cache`, `host_scratch` in `network.jl`). | **Hazard 1:** Updating data in a `constant=true` tensor without calling `purge_cache!(net)` returns stale intermediates. **Hazard 2:** `contract!(net; stream=s)` enforces `CUDACore.check_owned(stream)` — passing a foreign-context stream errors. **Hazard 3:** Using `cutensornetSetDeviceMemHandler` backed by `CUDA.try_pool_alloc`/`try_pool_free` **fails during CUDA Graph capture** (`CUDA.jl/docs/src/usage/memory.md`). **Guardrail:** Pre-allocate fixed `Workspace` buffers via `prepare_contraction!` outside graph capture; never use dynamic pool-callback mem handlers inside captured graphs. |
| `cuTensorNet` `tensor_svd!` / `tensor_qr!` | Allocates temporary device + host workspaces per call (`tensornet.jl`). | **Hazard:** Running hundreds of tiny high-spin sector SVDs through `tensor_svd!` causes severe descriptor + allocator churn. **Guardrail:** Reserve `tensor_svd!` for large/high-rank sectors; batch or CPU-offload tiny sectors. |

### 2.4 `MPI.jl` & `NCCL.jl` Stream-Ordering & Context Hazards

1. **`MPI.jl` is completely stream-unaware (`MPI.jl/ext/CUDAExt.jl`):**
   - `CUDAExt.jl` only defines `MPI.mpi_ptr_type(::CuArray{T}) = CuPtr{T}` and `MPI.Buffer(::CuArray)`. It does **not** synchronize `CUDA.stream()` before passing the device pointer to `MPI_Isend` / `MPI_Allreduce` / `MPI_Alltoallv`.
   - **Hazard:** Enqueuing a GPU contraction on `s_comp` and immediately calling `MPI.Isend(out_buf, ...)` on the same task races with the unfinished kernel!
   - **Guardrail:** Explicitly call `CUDA.synchronize(s_comp)` (or synchronize a recorded `CuEvent` via `CUDA.synchronize(ev)`) *before* any MPI call reads a `CuArray`, and *before* launching any GPU kernel that consumes an `MPI.Irecv!` buffer, call `MPI.Wait` / `MPI.Waitall`. Always use `MPI.Request` / `MPI.MultiRequest` (never `UnsafeRequest` unless buffers are explicitly pinned/rooted).
2. **`NCCL.jl` Communicator & Group Rules (`NCCL.jl/src/communicator.jl`, `group.jl`, `streams.md`):**
   - Communicators are **not** GC-finalized; always manage via `NCCL.Communicators(devs) do comms ... end` or explicit `NCCL.destroy(comm)` (`NCCL.abort(comm)` on error paths) to prevent shutdown hangs/leaks.
   - Never pass `per_thread_stream()` (throws `ArgumentError`); always ensure `stream` belongs to `NCCL.device(comm)`.
   - Never yield to another NCCL-calling task inside `NCCL.group() do ... end`, and never read/write/free buffers passed inside the group until the outermost `NCCL.group` block returns.
3. **Multi-GPU Task Device-Context Mismatch (`CUDA.jl/docs/src/usage/multigpu.md`):**
   - Every task created with `@async` or `Threads.@spawn` must call `CUDA.device!(dev)` as its first CUDA operation. Never assume parent-task device inheritance. Assert `CUDA.device(buf) == CUDA.device()` in debug/CI builds before FFI dispatch.

### 2.5 Pinned Host Memory for SU(2) Metadata & Fusion-Tree Staging

SU(2) block contractions frequently upload compact host metadata (pointer arrays, `(m, n, k, lda, ldb, ldc)` tables, recoupling scalars $w_{\alpha\beta\gamma}$, block offset maps):
- **Why naive `CUDA.pin` per step hurts performance:** Verified in `CUDACore/src/resources/pins.jl` — `cuMemHostUnregister` blocks until **all running GPU kernels finish**, so `CUDACore` defers unpinning until `CUDA.reclaim()` or >5% of host RAM is pending unregistration. Repeatedly pinning/dropping temporary arrays causes memory bloat followed by sudden global GPU stalls.
- **Synchronous `copyto!` caveat (`CUDA.jl/NEWS.md` v6.5+, issue #2510):** `copyto!(d_arr, pinned_h_arr)` now waits for the copy to finish so host mutations right after `copyto!` cannot corrupt in-flight H2D transfers.
- **Recommended Staging Pattern:**
  1. Pre-allocate a **double-buffered (ping-pong) pair of persistent page-locked host staging buffers** per GPU stream (via `CUDA.pin` once at initialization, or CUDA 13+ stream-ordered pooled `HostMemory`).
  2. Guard buffer reuse with `CuEvent` (`ev_h2d_done[slot]`): host writes step $t+1$'s pointer/weight metadata into slot `(t+1) % 2` after `CUDA.synchronize(ev_h2d_done[(t+1)%2])`, while the GPU executes step $t$ from slot `t % 2`.
  3. Because $\mathrm{SU}(2)$ recoupling graphs remain fixed across all Lanczos iterations at a given DMRG bond (and often across sweeps), **upload the contraction descriptor table once per bond** and reuse it device-side across all Krylov matvecs!

---

## 3. CI, Verification, and Benchmarking Requirements

### 3.1 CPU-Only CI Gates (Mandatory on Every PR — Standard GitHub Actions Runners)

Following `ITensor/ITensors.jl`'s `.github/workflows/TestsNDTensors.yml` pattern (`ubuntu-latest`, `nthreads: 2`, no GPU required), every pull request must pass five deterministic CPU-only gates:

1. **Gate 1 — Exact Dense-Reference Equivalence:**
   - Implement a clean CPU `to_dense(T_su2)` embedding using explicit Clebsch–Gordan fusion trees.
   - Test all core operations (contraction, permutation/braiding, addition/scaling, direct sum, QR, SVD, truncated SVD, Hermitian eigensolve) against dense `Array` / `NDTensors.DenseTensor` references across `Float64`, `Float32`, `ComplexF64`, and `ComplexF32`.
   - Assert relative Frobenius error $\|\text{to\_dense}(R_{\text{SU(2)}}) - R_{\text{dense}}\|_F / \|R_{\text{dense}}\|_F \le \epsilon$ (e.g., $10^{-12}$ for 64-bit, $10^{-5}$ for 32-bit).
2. **Gate 2 — Algebraic & Representation-Theoretic Invariants:**
   - **Clebsch–Gordan & Wigner $3j$/$6j$/$9j$ identities:** Orthogonality, completeness, triangle inequalities, parity/index-permutation symmetries, and the **Biedenharn–Elliott (pentagon) identity** for $6j$ symbols across integer and half-integer spins (e.g., $j \le 6$).
   - **Fusion-tree recoupling unitarity:** Verify $F^\dagger F = I$ for all $F$-moves and associator matrices.
   - **Contraction associativity:** Verify $((A \cdot B) \cdot C) \approx (A \cdot (B \cdot C))$ over non-trivial multi-leg contractions and cyclic index permutations.
   - **Quantum-dimension-weighted norm & SVD invariants:** Verify $\|A\|_F^2 = \sum_{j} (2j+1) \|M_j\|_F^2$, $A \approx U S V^\dagger$, $U^\dagger U \approx I$, $V^\dagger V \approx I$, and exact agreement between SU(2) discarded weight (weighted by $2j+1$) and dense SVD discarded weight.
3. **Gate 3 — Deterministic Randomized SU(2) Tensor Networks & Physics Regression:**
   - Seeded property-based tests (fixed `StableRNGs` / `MersenneTwister` seeds) over randomized ranks $r \in \{2,3,4,5,6\}$, mixed integer/half-integer spins, empty/zero-multiplicity sectors, singleton ($m_j = 1$) sectors, and non-contiguous permutations.
   - Small exact-diagonalization (ED) physics benchmarks on CPU: 4–8 site spin-$\tfrac{1}{2}$ Heisenberg and spin-1 AKLT/Heisenberg chains verifying ground-state energy (DMRG) and real-time Loschmidt echo / overlap (TEBD, `ComplexF64`) against dense ED to machine precision.
4. **Gate 4 — GPU Planner, Alignment, Coloring & Partitioner Verification (CPU-Runnable):**
   - Unit-test the flat-arena builder to assert **every block byte offset is 128-byte aligned** (`offset % 128 == 0`) with zero overlap.
   - Unit-test the wave-coloring scheduler to assert **zero duplicate output block targets $\gamma$ within any wave** and exact edge conservation (every $(\alpha, \beta, w) \to \gamma$ edge scheduled exactly once).
   - Unit-test the LPT cost-weighted multi-GPU partitioner on synthetic power-law skew profiles (asserting capacity bounds, partition completeness, and deterministic output).
   - Unit-test deterministic SVD truncation tie-breaking on artificially degenerate singular-value spectra.
5. **Gate 5 — Code Quality & Type Stability:**
   - `Aqua.jl` (ambiguities, unbound args, stale deps), `JET.jl` (zero dynamic dispatch / type instability in hot contraction-plan and wave-builder loops), and formatting check.

### 3.2 GPU & Multi-GPU Verification Gates (Self-Hosted GPU / HPC Runners)

Run on merge to `main`, release tags, and manual `workflow_dispatch`:
- **Single-GPU equivalence:** Re-run Gates 1–3 on `CuArray` backend (`Float64`, `Float32`, `ComplexF64`, `ComplexF32`), comparing directly against CPU SU(2) and CPU dense outputs.
- **Sanitizer pass (nightly / pre-release):** Run reduced-size GPU tests under NVIDIA `compute-sanitizer`:
  - `--tool memcheck` (out-of-bounds, misaligned 128-byte accesses, use-after-free from premature `unsafe_free!`).
  - `--tool racecheck` and `--tool synccheck` (shared-memory races, missing stream/event waits, grouped-GEMM output aliasing).
- **Multi-GPU functional tests (2-GPU & 4-GPU):**
  - Execute both single-process `NCCL.Communicators` and `mpiexec -n G` test scripts (following `MPI.jl`'s `runtests.jl` pattern), verifying exact tolerance agreement against single-GPU results under skewed block distributions and verifying identical truncated block-sparse index structures across all ranks.
- **FFI lifetime stress test:** Loop 1,000+ contraction + SVD cycles with tight `JULIA_CUDA_SOFT_MEMORY_LIMIT` and `GC.gc()` triggers to verify zero VRAM leaks (`CUDA.pool_status()` plateau), zero GC deadlocks, and clean `NCCL.destroy` / `CuTensorPlan` eviction.

### 3.3 HPC Benchmark Suite Design (Protocol & Metrics — No Synthetic Results)

Benchmarks should follow `ITensor/ITensorBenchmarks.jl`'s reproducible structure (fixed manifest, hardware metadata capture, separate warmup from timed steady-state ROI) without fabricating expected speedups:

#### Benchmark Workloads & Skew Profiles
1. **B1 — 1D Spin-$\tfrac{1}{2}$ & Spin-1 Heisenberg / $J_1$-$J_2$ DMRG (`Float64`):** 2-site `H_eff * ψ` Krylov matvec + truncated SVD across increasing SU(2) bond dimensions ($\chi_{\text{SU(2)}}$ multiplets and equivalent dense $\chi_{\text{dense}} = \sum_j (2j+1) m_j$). Captures classic power-law skew dominated by $j = 0, \tfrac{1}{2}, 1$.
2. **B2 — 2D Cylinder Hubbard / $t$-$J$ DMRG (`Float64`):** Larger MPO bond dimension $w$, broader medium-block distribution; tests Tier-2 LPT bin packing and MPO-term reduction overlap.
3. **B3 — 1D/2D TEBD / TDVP 2-Site Gate + SVD (`ComplexF64`):** Specifically exercises the **complex-precision path** where `CUDA.jl`'s `cuBLAS.gemm_grouped_batched!` is unavailable, quantifying the trade-off between size-bucketed `gemm_batched!`, real/imag grouped split, and CUDA Graph capture.
4. **B4 — 2D SU(2) PEPS / CTMRG Environment Contraction (`Float64` / `ComplexF64`):** Rank-4/5 tensors with high intermediate memory pressure; tests `cuTensorNet.CuNetwork` slicing and Tier-1 multi-GPU scaling.
5. **B5 — Synthetic Parametric Skew Microbenchmark:** Controlled Zipf/power-law block-size generator ($\alpha_{\text{skew}} \in \{0.5, 1.0, 1.5, 2.0\}$, block count $N_b \in [10^1, 10^4]$) to isolate the exact crossover thresholds $\tau_{\text{batch}}$ and $\tau_{\text{slice}}$ on each GPU architecture (e.g., A100, H100, B200).

#### Required Metrics & Measurement Hygiene
- **Block-Size Skew Characterization (logged per workload):** Total block count $N_b$, FLOP Gini coefficient, top-1 / top-5 sector FLOP share, median vs. p95/p99 block dimension, and average recoupling fan-in per output block.
- **Strong Scaling ($G \in \{1, 2, 4, 8\}$ intra-node GPUs; later $N \in \{1, 2, 4, 8\}$ nodes):** Fixed problem size; report wall-clock median/min/max over steady-state sweeps, parallel efficiency $E(G) = T(1) / (G \cdot T(G))$, compute load-imbalance factor $\Lambda = \max_g T_{\text{comp},g} / \text{mean}_g T_{\text{comp},g}$, and exposed (non-overlapped) communication fraction.
- **Weak Scaling:** Hold FLOPs/GPU approximately constant by scaling $\chi_{\text{SU(2)}}$ or MPO terms with $G$; report step time drift, communication-to-compute ratio, and peak HBM per GPU (`CUDA.pool_status()`).
- **Nsight Systems (`nsys`) Critical-Path & Launch-Overhead Audit:**
  - Warmup + exclude JIT compilation, plan creation, and graph capture; bracket steady-state iterations with `NVTX.jl` ranges and `--capture-range=cudaProfilerApi`.
  - Compute **interval unions** (never sum concurrent stream kernel durations) to decompose each iteration into:
    1. *Compute busy* (GEMM / cuTENSOR / SVD kernels),
    2. *Launch-starved / host overhead* (gaps where no GPU work is queued — catches small-block launch latency and Julia GC pauses),
    3. *Blocking communication & sync waits* (`NCCL` / `MPI` / stream sync),
    4. *H2D/D2H metadata transfers* (verify zero unexpected pageable copies).
  - Log host counters: kernel launches per contraction, median kernel duration ($\mu$s), Julia GC time fraction (`Base.gc_num()`), and `CUDA.reclaim()` count.
- **Nsight Compute (`ncu`) Roofline Checks:**
  - Profile representative Tier-1 (giant), Tier-2 (medium), and Tier-3 (batched tail) kernels separately.
  - Record SM throughput (`sm__throughput.avg.pct_of_peak_sustained_elapsed`), DRAM bandwidth (`dram__throughput.avg.pct_of_peak_sustained_elapsed`), FP64/FP32 Tensor Core pipe utilization, achieved occupancy, and arithmetic intensity (FLOP/byte) against the target GPU's empirical roofline.

---

## 4. Milestone Boundary: Lightweight PoC vs. Multi-GPU vs. Multi-Node

To prevent premature distributed complexity from derailing core correctness and single-GPU efficiency, features should be strictly gated across three milestones:

| Engineering Dimension | Milestone 0: Lightweight PoC (CPU + 1 GPU) | Milestone 1: Intra-Node Multi-GPU (NVLink / NVSwitch) | Milestone 2: Inter-Node HPC Scaling (Multi-Node Cluster) |
| :--- | :--- | :--- | :--- |
| **Core SU(2) Algebra & Storage** | Wigner $3j$/$6j$/$9j$, fusion trees, flat 128-byte-aligned `CuVector` block arena, dense embedding reference | Shared sector layout + distributed block ownership map; canonical rank-0 SVD truncation broadcast | Global distributed block directory with hierarchical node/rank affinity |
| **Contraction Execution** | Hybrid 1-GPU dispatcher: `cuTENSOR` (large/medium, direct descriptor bypassing `to_zero_offset_cuarray`) + wave-colored `cuBLAS.gemm_grouped_batched!` (real small blocks) + CUDA Graph / bucketed `gemm_batched!` (complex small blocks) | Three-tier partitioning: LPT cost-weighted Tier-2 assignment, Tier-1 split-K/output-tiling or `cuTensorNet.CuNetwork` slice groups (`pack`/`unpack!`), Tier-3 local coalesced waves | Hierarchical 2-level partitioning (inter-node coarse sector groups + intra-node fine LPT/slicing); optional `cuTensorNet` v2.14+ distributed SVD/QR for HBM-exceeding single blocks |
| **Memory & FFI Safety** | `GC.@preserve` arena rooting, per-`(ctx, stream)` bounded `CuTensorPlan` cache, persistent ping-pong pinned host staging buffers, zero raw-finalizer CUDA destroys | Strict 1-process-per-GPU (`CUDA.device!(rank_loc)`), dual streams (`s_comp`, `s_comm`), `CuEvent` handoff, `NCCL.group` lifetime discipline, explicit `NCCL.destroy` | Explicit `CUDA.synchronize` wrappers around `MPI.Isend`/`Irecv!`/`Alltoallv!`, `local_toolkit=true` vs. `NCCL_jll` transport abstraction |
| **Communication Backend** | None | `NCCL.jl` (grouped `Send`/`Recv!` for irregular block all-to-all; `Allreduce!` for Split-K & MPO sum terms); optional intra-node CUDA-aware `MPI.jl` | Multi-node `NCCL.jl` (MPI-bootstrapped `UniqueID`) AND system CUDA-aware `MPI.jl` (`MPI.has_cuda()` / Cray GTL) fallback |
| **CI Gates** | CPU-only Gates 1–5 on every PR + 1-GPU equivalence & `compute-sanitizer --tool memcheck` smoke test | 2/4-GPU `mpiexec` + `NCCL` correctness tests, rank-divergence truncation tests, `racecheck`/`synccheck` | Nightly/release multi-node HPC cluster CI job (Slurm) + precompilation-race guard (`pkg"precompile"` before `mpiexec`) |
| **Benchmark Targets** | Single-GPU roofline (`ncu`), launch-overhead & GC audit (`nsys`), crossover tuning ($\tau_{\text{batch}}$), CPU vs. 1-GPU crossover on B1/B3/B5 | Intra-node strong & weak scaling ($G=1,2,4,8$), load-imbalance factor $\Lambda$, comm/compute overlap ratio on B1–B5 | Multi-node strong & weak scaling ($N=1,2,4,8+$ nodes), NVLink vs. IB/Slingshot bottleneck attribution |

---

## 5. Key Verified Upstream References

- **`JuliaGPU/CUDA.jl`** (`lib/cutensor/src/cuTENSOR.jl`, `types.jl`, `operations.jl`, `blocksparse/types.jl`, `blocksparse/operations.jl`; `lib/cutensornet/src/cuTensorNet.jl`, `network.jl`, `tensornet.jl`, `libcutensornet.jl`; `lib/cublas/src/wrappers.jl`; `CUDACore/src/resources.jl`, `resources/managed.jl`, `resources/pins.jl`; `docs/src/usage/memory.md`, `multigpu.md`, `multitasking.md`; `NEWS.md`)
- **`JuliaGPU/NCCL.jl`** (`src/NCCL.jl`, `communicator.jl`, `group.jl`, `collective.jl`, `pointtopoint.jl`, `buffers.jl`; `docs/src/index.md`, `streams.md`)
- **`JuliaParallel/MPI.jl`** (`ext/CUDAExt.jl`, `src/nonblocking.jl`, `docs/src/usage.md`, `knownissues.md`, `docs/examples/alltoall_test_cuda_multigpu.jl`)
- **`ITensor/ITensors.jl` & `ITensor/ITensorParallel.jl`** (`NDTensors/ext/NDTensorscuTENSORExt/contract.jl`, `NDTensors/ext/NDTensorsCUDAExt/mul.jl`, `.github/workflows/TestsNDTensors.yml`; `ITensorParallel.jl/src/mpisumterm.jl`, `mpi_extensions.jl`)
- **NVIDIA cuQuantum / cuTENSOR / cuBLAS Documentation** (`cuTensorNet` v2.9+ `cutensornetNetwork*` API, v2.14.0 experimental `cutensornetCreateDistributedTensorDescriptor` & distributed QR/SVD, `cuTENSOR` v2.3+ experimental `cutensorBlockSparseContract`, `cuBLAS` $\ge 12.5$ `cublasGemmGroupedBatchedEx`)
