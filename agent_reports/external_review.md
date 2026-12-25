# Independent Adversarial External Review: `RFC_SU2_GPU_POC.md`

**Reviewed Artifact:** [RFC_SU2_GPU_POC.md](file:///home/antigravity/mblomquist/Symmetry-cuda/RFC_SU2_GPU_POC.md) (Draft v1, dated 2026-12-25)  
**Review Scope:** Strict review of what is written in `RFC_SU2_GPU_POC.md` only (no author scratchpads or scout reports consulted).  
**Review Disposition:** **REJECT — DO NOT START PoC IMPLEMENTATION.** Five `[BLOCKER]` issues must be resolved in the RFC before a single line of `poc_su2_gpu/` code is written.

---

## Summary Scorecard

| Severity | Count | Core Risk |
|---|---|---|
| **`[BLOCKER]`** | **5** | Silent SU(2) phase/norm/dual bugs; arena-layout & `WeightedBlockGemm` contradictions; unsafe GPU/FFI lifetime & `cuTENSOR` v2 API mismatches; `cuTile.jl` quarantine breach & untestable GPU stubs in M0; missing critical equivalence/edge-case tests |
| **`[MAJOR]`** | **7** | Reuse-vs-reimplement drift; `BigInt`→`Float64` overflow & rational mislabeling; `SU(N)` extensibility flaws; zero-sync SVD vs CPU planner contradiction; premature M1/M2/AD design traps; overstated compression metrics; missing Julia bootstrap/compat pins |
| **`[MINOR]`** | **9** | Precision/tolerance gaps, aliasing guard, overflow/domain checks, `T6`/`T1`/`T5` precision polish, missing upstream SHAs, legacy wrapper contradiction |

---

## `[BLOCKER]` Findings

### `[BLOCKER-1]` Underspecified & Partially Wrong SU(2) Recoupling Formulas (`F`, `R`, `A`, `B`, `Z`-Metric, and `isdual` Semantics)

**RFC References:** §3.1–§3.3 (L56–L73), §5.2 item 2 (L118–L120), §6 T1 & T5 (L150, L154).

The RFC claims to standardize on the Wigner–Eckart fusion-tree representation "to avoid silent physics errors" (L54), yet omits **every single closed-form equation** for `cg_coeff`, `wigner6j`, `fsymbol`, `asymbol`, `bsymbol`, and the dual metric `Z^{(j)}`—and the one partial formula it *does* write (L71) is wrong/ambiguous.

**Concrete Mathematical Counterexamples:**

1. **`A`/`B`-symbol dimension factor on L71 is wrong in both magnitude and phase.**  
   L71 states: "`A`/`B`-symbols (arrow bending carrying $\sqrt{d_a/d_c}$ and Frobenius–Schur phase $\nu_a = (-1)^{2a}$)." It omits which leg is bent, bending direction (splitting↔fusion, codomain↔domain), `isdual` flip, and exact leg-dependent phase.
   - *Counterexample 1a (wrong magnitude on $B$-bend):* Take $T: V_{1/2} \otimes V_{1/2} \leftarrow V_0$ ($a=1/2, b=1/2, c=0$) with $M = [1]$. Under Condon–Shortley CG normalization, $\|T\|_F^2 = (1/\sqrt{2})^2 + (-1/\sqrt{2})^2 = 1 = d_0 |M|^2$. Bend leg $b$ to domain to get $T': V_{1/2} \leftarrow V_0 \otimes V_{1/2}^*$ (new coupled sector $c' = a = 1/2$, $d_{1/2} = 2$). Because $C^{1/2,m}_{0,0;1/2,m} = 1$ gives basis norm squared $d_{1/2} = 2$, norm invariance requires $|M'| = \sqrt{d_0 / d_{1/2}} = \sqrt{d_c / d_a} = 1/\sqrt{2}$. Plugging in the RFC's $\sqrt{d_a / d_c} = \sqrt{2}$ yields $\|T'\|_F^2 = 2 \cdot (\sqrt{2})^2 = 4 \ne 1$ (**4× squared-norm error**).
   - *Counterexample 1b (wrong leg on $A$-bend):* Take $a=1, b=1/2, c=1/2$ and bend leg $a$ to domain to obtain $V_{1/2} \leftarrow V_1^* \otimes V_{1/2}$ (coupled sector is $b$, NOT $a$). Norm invariance requires $\sqrt{d_c / d_b} = \sqrt{2/2} = 1$, whereas $\sqrt{d_a / d_c} = \sqrt{3/2}$ yields a **1.5× squared-norm error**.
   - *Counterexample 1c (missing spin-triangle phase):* Under exact Condon–Shortley conventions (verified numerically to $< 10^{-12}$ for all $a, b \le 2$):
     $$C^{c, m_c}_{a, m_a; b, m_b} = (-1)^{a-b-c}(-1)^{b+m_b}\sqrt{\frac{d_c}{d_a}}\, C^{a, m_a}_{c, m_c; b, -m_b} \qquad (B\text{-bend})$$
     $$C^{c, m_c}_{a, m_a; b, m_b} = (-1)^{b-a-c}(-1)^{a-m_a}\sqrt{\frac{d_c}{d_b}}\, C^{b, m_b}_{a, -m_a; c, m_c} \qquad (A\text{-bend})$$
     For $(a, b, c) = (1, 1, 1)$, $\nu_1 = (-1)^{2\cdot 1} = +1$, yet the $A$/$B$ bending phase is $(-1)^{1-1-1} = -1$. Specifying only $\nu_a = (-1)^{2a}$ silently flips the sign on integer-spin triangles like $(1, 1, 1)$ and on $(1, 1/2, 1/2)$ where $\nu_1 = +1$ yet the $A$-bend phase is $-1$.

2. **Missing `fsymbol` formula & Racah-$W$ vs Wigner-$6j$ argument/sign traps.**  
   L71 references "$F$-symbols (Racah $W$ / Wigner $6j$)" and L120 lists `wigner6j`, `fsymbol` with no formula linking them, no tree associativity (left- vs right-associated), and no directionality ($|(ab)e,c;d\rangle \to |a,(bc)f;d\rangle$ vs its inverse).
   - *Counterexample 2a (dropped $(-1)^{a+b+c+d}$ phase):* For four spin-$1/2$ legs ($a=b=c=d=1/2$), $(-1)^{a+b+c+d} = (-1)^2 = +1$, so spin-$1/2$-only tests **miss** omitting $(-1)^{a+b+c+d}$. Unitarity $F^\dagger F = I$ also misses it! Yet for $(a,b,c,d)=(1/2, 1/2, 1, 1)$ with $e=0, f=1/2$, the true value is $[F^{1/2,1/2,1}_1]_{0,1/2} = -1/\sqrt{3} \approx -0.5774$, while dropping $(-1)^{a+b+c+d}$ gives $+1/\sqrt{3}$ (**sign flip**), violating the pentagon identity (`|p2 - p3| = 0.471` at $(a,b,c,d,f,x,z,y,w)=(1, 1/2, 1/2, 1, 1, 3/2, 1/2, 1, 1)$).
   - *Counterexample 2b (Racah-$W$ vs Wigner-$6j$ $(c, d)$ swap & $e \leftrightarrow f$ confusion):* Racah $W(a,b,c,d;e,f) = (-1)^{a+b+c+d} \begin{Bmatrix} a & b & e \\ d & c & f \end{Bmatrix}$ swaps $c$ and $d$ relative to $[F^{abc}_d]_{ef} = (-1)^{a+b+c+d}\sqrt{d_e d_f}\begin{Bmatrix} a & b & e \\ c & d & f \end{Bmatrix}$. On $(a,b,c,d)=(1/2, 1, 3/2, 2)$, allowed sectors are $e \in \{1/2, 3/2\}$ and $f \in \{3/2, 5/2\}$ ($e \ne f$): true $[F]_{e=1/2, f=5/2} = 2/\sqrt{5} \approx 0.8944$, whereas swapping $(c, d)$ or swapping $(e, f)$ violates triangle selection rules and returns `0.0`.

3. **Missing `isdual::Bool` / $Z$-metric (`ev`/`coev`) definition in `to_dense(T)`.**  
   L57 notes $\bar{j} = j$ and $\nu_j = (-1)^{2j}$; L61 adds `isdual::Bool`. Nowhere does the RFC specify the matrix $Z^{(j)}: V_j \to V_j^*$ used to embed `isdual == true` legs in `to_dense(T)`.
   - *Counterexample 3a:* $Z^{(j)}_{m',m} = (-1)^{j-m}\delta_{m',-m}$ and $\tilde{Z}^{(j)}_{m',m} = (-1)^{j+m}\delta_{m',-m}$ differ by $\nu_j = (-1)^{2j} = -1$ on **every** half-integer spin, and $(Z^{(j)})^2 = \nu_j I$. Without pinning one convention, `T5` can silently pass by using the same inconsistent `Z` inside both `to_dense` and `asymbol`/`bsymbol`.
   - *Counterexample 3b:* Even for integer spins where $\nu_1 = +1$, $Z^{(1)} = \mathrm{antidiag}(+1, -1, +1) \ne I_3$. Treating `isdual` as a no-op for integer spins silently corrupts $m = 0$ vs $m = \pm 1$ signs.

4. **Missing magnetic-index sum, non-adjacent braiding, twist vs Frobenius–Schur, `ComplexF64` adjoint rules, and rank-0/partial-trace factors.**
   - L63 omits $\sum_{m=-c}^{c}$ in $|f_1; c, m\rangle\langle f_2; c, m|$.
   - L71 states `R`-symbol is $(-1)^{j_1+j_2-j_3}$, which holds **only** for swapping two *adjacent* leaves sharing a vertex; swapping leaves $(2, 3)$ in $((j_1, j_2)e, j_3)d$ requires $F^{-1} R F$ (omitted).
   - L47 and L57 never distinguish the Frobenius–Schur indicator $\nu_j = (-1)^{2j}$ from the bosonic SU(2) ribbon twist $\theta_j = \nu_j R^{j,j}_0 = (-1)^{2j}(-1)^{2j} = +1$ (for all $j$, including half-integers). Confusing them introduces a silent $-1$ on half-integer loops.
   - §3 never defines `adjoint(T)` ($T^\dagger$ / `dag`: codomain↔domain swap, `isdual` preservation, `M^{(c)}_{(f_2,f_1)} = (M^{(c)}_{(f_1,f_2)})^\dagger`), `transpose(T)` (swap without conjugation), `conj(T)` (conjugate without swap), or sesquilinearity of $\langle A, B \rangle$ (L66, conjugate-linear in first arg `A` to match Julia `dot`).
   - §3.3 never states the quantum-dimension factor for **full rank-0 contraction** ($\sum_c (2c+1)\operatorname{tr}(M_A^{(c)} M_B^{(c)})$) or **partial trace** of $V_a \otimes V_b \to V_a \otimes V_b$ over $V_b$ (weight $d_c / d_a$, e.g., for $a=1, b=1/2$, $\sum_{c \in \{1/2, 3/2\}} \frac{2c+1}{2(1)+1} = \frac{2+4}{3} = 2 = d_{1/2}$).

**Acceptance Criteria to Clear `[BLOCKER-1]`:**
Add a formal, self-contained **Conventions Box** in §3 containing exact closed-form equations for:
1. Condon–Shortley CG, Racah `wigner6j`, and $[F^{abc}_d]_{ef} = (-1)^{a+b+c+d}\sqrt{d_e d_f}\begin{Bmatrix} a & b & e \\ c & d & f \end{Bmatrix}$ with explicit tree associativity and inverse $F^{-1} = F^T$.
2. Exact $R^{ab}_c$ (adjacent swap) plus $F^{-1} R F$ decomposition for non-adjacent permutations, and explicit distinction between $\nu_j = (-1)^{2j}$ and bosonic twist $\theta_j = +1$.
3. Exact `asymbol(a,b,c)` and `bsymbol(a,b,c)` showing source tree, target tree, `isdual` flag flip, inverse factor, and complete phase (matching Condon–Shortley identities above).
4. Exact $Z^{(j)}$ metric, `ev` vs `ev'` vs `coev` conventions, and magnetic sum $\sum_{m=-c}^c$ in `to_dense(T)`.
5. Exact rank-0 contraction ($d_c$), full trace ($d_c$), and partial trace ($d_c / d_a$) formulas.
6. Exact `ComplexF64` `adjoint`, `transpose`, `conj`, and `dot` semantics.
7. Explicit statement pinning these signs/normalizations to `TensorKit.jl` v0.17 (with an exact formula-equivalence table) **or** explicitly abandoning zero-copy `TensorKit.jl` interop in `poc_su2_gpu/`.

---

### `[BLOCKER-2]` Contradictory Arena Layout (`FusedGradedMatrix` vs Per-Tree 128B Blocks) & Incomplete `WeightedBlockGemm` Contract (`beta`, `transA/B`, Per-Edge Weights)

**RFC References:** §1.2 (L29), §3.2–§3.3 (L63–L64, L72–L73), §4.1 (L86–L87), §5.2 item 4 (L124–L128), §6 T7 (L156).

**Concrete Counterexamples:**

1. **Arena layout directly contradicts `GradedArrays.jl`'s `FusedGradedMatrix` zero-copy claim.**  
   L29 commits to `GradedArrays.jl`'s `FusedGradedMatrix` (`TensorKit.TensorMap.data`) for zero-copy `to_tensormap` interop, while L64 stores each $(f_1, f_2)$ pair as an un-fused dense tensor $M^{(c)}_{(f_1, f_2)}$ individually padded to 128-byte boundaries (L92).
   - *Counterexample:* Consider $(1/2, 1/2, 1/2) \leftarrow (1/2, 1/2)$ with $m_{1/2} = 2$ in coupled sector $c = 1/2$. There are two codomain trees: $f_1^{(0)}$ ($j_{12}=0$, `2×2×2 = 8` rows) and $f_1^{(1)}$ ($j_{12}=1$, `8` rows), and one domain tree ($4$ cols). `FusedGradedMatrix` stores a **single contiguous `16×4` matrix** (column stride = `16`, NOT `8`; the `f_1^{(1)}` slice starts at byte offset `8 * 8 = 64` bytes—**not** 128B-aligned!). Padding each `(f_1, f_2)` block to 128B breaks `16×4` contiguity, making both zero-copy `to_tensormap` and single-GEMM sector dispatch impossible.

2. **Missing `beta` (`0` vs `1`) accumulation flag and in-degree-0 zero-fill contract.**  
   L73 specifies $C_\gamma \mathrel{+}= \sum_{(\alpha,\beta)\to\gamma} w_{\alpha\beta\gamma}\,\mathrm{contract}(A_\alpha, B_\beta)$, partitioned into conflict-free waves (L126). Yet `WeightedBlockGemm` (L126–L127) lists only $w_{\alpha\beta\gamma}$, byte offsets, and `(M, N, K)`.
   - *Failure modes:* Executing `beta = 0` on every wave silently overwrites Wave 1 when Waves 2–3 hit the same output block $\gamma$. Executing `beta = 1` on Wave 1 over an unzeroed/recycled arena leaks stale memory or `NaN`. Structurally allowed output blocks $\gamma$ with **zero** incoming `(α, β)` edges retain garbage unless explicitly zeroed.

3. **Missing `transA`/`transB` and non-contiguous mode-permutation metadata.**  
   For rank-3 × rank-3 → rank-4 (Test T4), e.g., contracting $A(m_a, m_c, m_e)$ with $B(m_b, m_e, m_d)$ over middle index $e$, the multiplicity contraction is **not** a `(M, N, K)` GEMM without prior index permutation/packing—and `WeightedBlockGemm` has no `transA`, `transB` (`'N'`/`'T'`/`'C'`), `lda`, `ldb`, `ldc`, or permutation descriptor fields!

4. **Per-edge weight $w_{\alpha\beta\gamma}$ breaks `cuBLAS.gemm_batched!` and `cutensorBlockSparseContract` for `ComplexF32`/`ComplexF64`.**  
   L87 and L131 propose shape-bucketed `cuBLAS.gemm_batched!` and post-recoupled `cutensorBlockSparseContract` for complex heterogeneous tails. **Both APIs accept only ONE uniform scalar `alpha` and ONE scalar `beta` per call.**
   - *Counterexample:* In a rank-4 spin-$1/2$ contraction where channels share identical multiplicity shape `(M, N, K) = (4, 4, 4)` but carry distinct $F$-symbol weights $w_1 = -1/2$ and $w_2 = +\sqrt{3}/2$, you **cannot** place both into one `gemm_batched!` call with per-edge `alpha = w_k`. Without bucketing by `(transA, transB, M, N, K, alpha, beta)` (collapsing batch size), pre-scaling read-only inputs into scratch copies (extra memory/bandwidth, must not mutate shared `A`/`B`), or explicitly absorbing $w_k$ in a prior recouple pass, the complex path silently produces wrong results.

**Acceptance Criteria to Clear `[BLOCKER-2]`:**
1. Pick **one** canonical arena layout for `SU2Tensor`: either per-`(c, f_1, f_2)` 128B-aligned blocks (dropping the zero-copy `to_tensormap` claim and documenting explicit pack/unpack conversion) **or** fused per-`c` `FusedGradedMatrix` blocks (aligning sector starts to 128B and handling unaligned intra-sector views explicitly).
2. Fully specify the `WeightedBlockGemm` struct: `transA`, `transB` (supporting `'N'`, `'T'`, `'C'`), `M`, `N`, `K`, `lda`, `ldb`, `ldc`, `a_offset`, `b_offset`, `c_offset`, `alpha`, `beta` (enforcing `beta == 0` on first write to $\gamma$, `beta == 1` thereafter, plus explicit zero-fill for output blocks with in-degree 0).
3. Explicitly specify how `ComplexF32`/`ComplexF64` contractions with heterogeneous weights $w_{\alpha\beta\gamma}$ lower onto `gemm_batched!` / `cutensorBlockSparseContract` (e.g., exact weight-absorption kernel in Phase A or `(shape, trans, alpha, beta)` bucketing).

---

### `[BLOCKER-3]` Unsafe GPU Memory Lifetime, Alignment, `cuTENSOR` v2 API, `CUDA.@captured`, and Error-Handling Contracts

**RFC References:** §1.1 (L19), §4.1 (L86–L87), §4.2 rules 1–5 (L91–L96), §5.2 items 1, 3, 5 (L117, L123, L130–L131), §6 T7 (L156).

**Concrete Systems/FFI Counterexamples:**

1. **Offset alignment ≠ physical pointer alignment; `sizeof(T)` non-divisors; unaligned CPU arena; hard-coded `CUTENSOR_ALIGNMENT`.**  
   L92 and T7 (L156) check only `block.byte_offset % 128 == 0`, NOT `(UInt(pointer(arena)) + block.byte_offset) % 128 == 0`.
   - *Counterexample 3a:* Passing a nonzero-offset `SubArray` view as `arena::A` (allowed by generic `SU2Tensor{T, A}`) with `byte_offset = 0` fails physical 128B alignment while passing T7!
   - *Counterexample 3b:* For element types where `sizeof(T)` does not divide 128 (e.g., `ForwardDiff.Dual{Float64, 2}`, 24 bytes—relevant to AD in L46), there is no typed `CuVector{T}` element index aligned to 128 B except multiples of `lcm(128, 24) = 384` B (16 elements). Back the arena with `CuVector{UInt8}` or align to `lcm(align, sizeof(T))`.
   - *Counterexample 3c:* L130 claims `CPUBackend` operates over a "128B-aligned arena", yet standard Julia `Vector{T}(undef, n)` is **not** guaranteed 128B-aligned (typically 16B–64B).
   - *Counterexample 3d:* Hard-coding `CUTENSOR_ALIGNMENT = UInt32(128)` ignores `cutensorGetAlignmentRequirement`, and L92 mandates "padded with explicit zeros" without specifying who zeros `CuVector{T}(undef, n)` or reused output arenas.

2. **`GC.@preserve parent_arena` is insufficient for device pointer tables and cross-stream async execution.**  
   - *Counterexample 3e (missing pointer-array rooting):* `gemm_grouped_batched!` and `gemm_batched!` take **device arrays of device pointers** (`d_Aarray`, `d_Barray`, `d_Carray`), plus host staging arrays during async H2D copy. L94 roots only `parent_arena`, leaving `d_Aarray`/`d_Barray`/`d_Carray` and host staging buffers unprotected during `ccall`.
   - *Counterexample 3f (async cross-stream use-after-free):* `GC.@preserve` ends the microsecond the CPU `ccall` returns! Under the multi-stream architecture proposed in L95 and L110, Julia's GC finalizer executes on an arbitrary task with a different task-local `CUDA.stream()`, so `cuMemFreeAsync` can recycle `parent_arena` or `d_Aarray` **while `s_comp` is still reading it**.
   - *Counterexample 3g (stale cached `CuPtr`s):* Nowhere does §4.2 forbid caching raw `CuPtr` values inside signature-keyed `ContractionPlan`s (L125–L127). If `arena` is reallocated or swapped to another tensor with the same symmetry signature, cached `d_ptrs` become dangling GPU pointers.

3. **`cuTENSOR` v1 vs v2 API confusion, workspace safety, and `JIT_MODE_NONE` failure cliff.**  
   - L92 names `CuTensorDescriptor` (v1-style pointer-bearing wrapper phrasing) and L95 refers to `plan.workspace`, while L19/L86 target `cuTENSOR` v2.9.0. In `cuTENSOR` v2, tensor descriptors (`cutensorCreateTensorDescriptor`) do **not** bind data pointers and take an explicit `alignmentRequirement`; `cutensorPlan_t` does **not** embed a fixed workspace (workspace is passed to `cutensorContract` after `cutensorEstimateWorkspaceSize`).
   - L86 and L95 default to `CUTENSOR_JIT_MODE_NONE` with **no fallback** when `cutensorCreatePlan` returns `CUTENSOR_STATUS_NOT_SUPPORTED` (e.g., unsupported stride/layout/arch under precompiled-only kernels).
   - L95 advises calling `cutensorHandleResizePlanCache` above 64 entries without bounding memory or warning against mutating a shared/borrowed handle.

4. **CUDA Graphs (`CUDA.@captured`) proposed with zero capture-safety invariants.**  
   L87 recommends `CUDA.@captured` for `ComplexF64` small/heterogeneous tails without specifying: (a) pointer freezing (baked `arena` and `d_ptrs` addresses silently read stale tensors when operands swap/reallocate unless updated via graph params or copied into fixed scratch arenas), (b) fixed pre-allocated `cublasSetWorkspace`, (c) banning `cudaMalloc`, `cuMemFreeAsync`, lazy plan creation, and host syncs inside capture.

5. **Unexported internal finalizer, zero error-checking contract, wrong Julia module name, and CUDA 12.0 version mismatch.**  
   - L93 mandates `CUDACore.resource_finalizer` (an **unexported internal** detail of `CUDA.jl` v6.x) with no `[compat]` pin and no `CuContext`-liveness check during teardown / `device_reset!`.
   - §4.2 omits mandatory status-code checks on every `cublasStatus_t`, `cutensorStatus_t`, `cusolverStatus_t`, and `cudaError_t` return value, omits `CUDA.synchronize(stream)` before host readback/timing, and omits checking `d_info` Jacobi convergence for `gesvdjBatched!`.
   - L43, L87, L131 write `cuBLAS.gemm_grouped_batched!` / `cuBLAS.gemm_batched!` (the `CUDA.jl` submodule is `CUDA.CUBLAS`, not `cuBLAS`), and L117 mentions a "weak/dynamic hook" without `[weakdeps]`, `[extensions]`, or `[compat]` definitions in `Project.toml`.
   - **Version inconsistency:** L19 asserts Linux driver `>= 525.60.13` (CUDA 12.0) suffices, yet **CUDA 12.0 predates `cublas<t>gemmGroupedBatched`**—the RFC's primary real-precision backend (L43, L87, L131)!

**Acceptance Criteria to Clear `[BLOCKER-3]`:**
1. Rewrite §4.2 Rule 1 to check physical alignment `(UInt(pointer(arena)) + block.byte_offset) % align == 0`, align to `lcm(align, sizeof(T))` (or back with `CuVector{UInt8}`), query `cutensorGetAlignmentRequirement`, assert `block.byte_offset + block.bytes <= sizeof(arena)`, specify an exact typed byte-offset `CuPtr` helper, distinguish CPU relative-offset alignment from physical 128B allocation (`posix_memalign`), and assign zero-padding ownership.
2. Expand §4.2 Rule 3 to root `parent_arena`, `d_Aarray`/`d_Barray`/`d_Carray`, and H2D staging buffers; ban caching raw `CuPtr`s inside `ContractionPlan`; and enforce either strict single-stream execution for M0 or explicit `CuEvent`-guarded deferred pool retirement across streams.
3. Update `cuTENSOR` references to the exact v2 lifecycle (`cutensorCreateTensorDescriptor` → `cutensorCreateContraction` → `cutensorCreatePlan` → `cutensorEstimateWorkspaceSize` → `cutensorContract`), specify the `CUTENSOR_STATUS_NOT_SUPPORTED` fallback under `JIT_MODE_NONE`, and bound `cutensorHandleResizePlanCache` on an owned (non-borrowed) handle.
4. Defer `CUDA.@captured` out of M0 (or document all pointer-freeze, fixed-workspace, and invalidation rules).
5. Add mandatory status-code checking, `d_info` validation, `CUDA.synchronize(stream)` before timing/readback, public/compat-pinned finalizer handling (checking context validity), correct `CUDA.CUBLAS` module names, `[weakdeps]`/`[extensions]`/`[compat]` pins, and the true minimum CUDA Toolkit/driver version supporting `cublas<t>gemmGroupedBatched`.

---

### `[BLOCKER-4]` Premature `cuTile.jl` Quarantine Breach & Unverifiable "Real GPU Dispatch" Code in Milestone 0

**RFC References:** §1.1 (L17, L20), §4.3 (L99–L102), §5.1 (L109), §5.2 items 1 & 5 (L117, L131–L132), §6 T8 (L157).

1. **`CuTilePackAdapter` leaks experimental CUDA 13 complexity directly into `poc_su2_gpu/`.**  
   L100 itself admits `cuTile.jl` v1.2.0 requires CUDA 13 (driver ≥ 580, SM ≥ 8.0), lacks native `ComplexF32`/`ComplexF64`, reverses dimensions in Tile IR, demands compile-time power-of-2 shapes, and suffers ~1 s compile latency + specialization storms on irregular views. That makes it *actively mismatched* for irregular SU(2) block packing—yet L109, L117, L132, and T8 (L157) put `CuTilePackAdapter` into Milestone 0 on a CPU-only machine with **no GPU, no CUDA, and no Julia** (L17). Shipping an untestable stub and asserting it prints `"unsupported"` in T8 creates pure dead code and false confidence.

2. **The `CuTilePackAdapter` activation predicate on L132 is buggy.**  
   `CUDA.functional() && sm >= 8.0 && driver >= 580 && cuTile available` has four concrete bugs:
   - `CUDA.driver_version()` returns a CUDA API `VersionNumber` (e.g., `v"13.0.0"`), **not** the Linux NVIDIA kernel driver string/integer `580`—comparing against `580` either throws a `MethodError` or evaluates false forever.
   - Missing **CUDA 13 runtime/toolkit** check (driver ≥ 580 can still load CUDA 12.x toolkit/artifacts).
   - Missing `VERSION >= v"1.11"` check (L20).
   - Missing `!(T <: Complex)`, power-of-2 tile-shape, and disjoint-buffer guards required by §4.1 (L85) and §4.3 (L100).

3. **"Real GPU dispatch implementation" (L131) cannot be compiled or tested in M0 on the verified environment.**  
   Writing raw `CUDA.jl`/`CUBLAS`/`cuTENSOR` pointer-array `ccall` code with zero ability to compile, type-check, or run it on hardware virtually guarantees first-run crashes (wrong API signatures, stream/handle bugs, alignment faults). Further, **silent fallback** of `CUDABackend` to `CPUBackend` (L131, L157) masks broken drivers, missing `cuTENSOR`, or OOM errors with false-green tests.

**Acceptance Criteria to Clear `[BLOCKER-4]`:**
1. Remove `CuTilePackAdapter` and all `cuTile` references from `poc_su2_gpu/` (`Project.toml`, `src/backends.jl`, `scripts/verify_poc.jl`, T8). Quarantine `cuTile.jl` strictly to a post-M1 optional experiment branch once SM ≥ 8.0 + CUDA 13 hardware exists.
2. In Milestone 0, either (a) replace the uncompiled `CUDABackend` FFI implementation with a narrow `AbstractContractionBackend` interface plus a **CPU `MockGPUBackend` / arena-lowering contract test** (verifying physical/relative alignment, `(trans, shape, alpha, beta)` grouping, pointer-table generation, wave barriers, and zero-aliasing), **or** (b) make running `verify_poc.jl --backend=cuda` under `compute-sanitizer memcheck` on real SM ≥ 8.0 hardware a hard merge gate before declaring M0 complete.
3. Make CPU fallback strictly opt-in (e.g., `--allow-cpu-fallback`), so requesting `--backend=cuda` throws a hard error when GPU/CUDA/`cuTENSOR` is unavailable.

---

### `[BLOCKER-5]` Missing Critical Equivalence Tests & Edge Cases in the PoC Gate (§6)

**RFC References:** §6 T1–T8 (L148–L157), vs claims in §1.2 (L26, L29, L33), §3.2–§3.3 (L66–L73), §5.2 (L124–L136).

Passing T1–T8 **does not prevent silent physics or memory-corruption bugs**. The following essential tests are absent:

1. **Direct dense-CG verification of `F`, `R`, `A`, `B`, `Z` + Hexagon/Yang–Baxter:** T1 checks `F^\dagger F = I` and `6j` pentagon only. It does **not** test `R` at all, does **not** test `A`/`B` symbols, does **not** check $\sum_e [F^{abc}_d]_{ef} |(ab)e,c;d\rangle = |a,(bc)f;d\rangle$ (which catches sign drops and $(c,d)$ Racah swaps), does **not** test asymmetric `(e, f)` sets (`a=1/2, b=1, c=3/2, d=2`), and does **not** test the hexagon identity coupling `F` and `R`.
2. **`TensorKit.jl` / `WignerSymbols.jl` convention parity test:** Without cross-checking `fsymbol`/`rsymbol`/`asymbol`/`bsymbol`/`SU2Tensor` against upstream `TensorKit.jl` v0.17, T1–T6 can pass 100% internally while remaining silently incompatible with `GradedArrays.jl` (contradicting §1.2 L29).
3. **Empty / zero-dimension sectors & disallowed triples:** `SU2Space` with `m_j = 0`, empty `SU2Space`, disallowed triples (e.g., `(1/2, 1/2) -> 2`, `(1/2, 1/2) -> 1/2`), contractions sharing zero coupled sectors (0-byte arena; `norm == 0.0`, never `NaN`; `lda = max(1, m)`).
4. **Standalone rank-4 / rank-5 permutations & braiding:** Rank-3 trees have only 1 internal index and cannot catch ordering bugs in chained $F$-moves or non-adjacent swaps ($F^{-1} R F$). Must test rank-4 and rank-5 (2+ internal spins) permutations and rank-4 × rank-4 → rank-4 contractions.
5. **Dual-to-dual contractions, Frobenius–Schur double-bend $= -1$, twist $\theta_{1/2} = +1$, higher half-integers, and integer $Z^{(1)}$:** T5 names only $\nu_{1/2} = -1$. Add: (a) dual-to-dual contraction (both legs `isdual=true`), (b) same-side double-bend giving $\nu_j = -1$ for $j = 1/2, 3/2, 5/2$ vs opposite-side zigzag (snake) giving $+\mathrm{id}$, (c) bosonic ribbon twist $\theta_{1/2} = \nu_{1/2} R^{1/2,1/2}_0 = +1$, and (d) `isdual=true` on $j=1$ ($Z^{(1)} = \mathrm{antidiag}(+1,-1,+1)$).
6. **General rectangular, prime-sized, non-unitary multiplicity blocks:** Mandate distinct asymmetric multiplicities (e.g., $m_0 = 7, m_{1/2} = 3, m_1 = 5, m_{3/2} = 2$) with non-symmetric/non-unitary random matrices (fixed PRNG seeds). Square/symmetric/identity tests hide `(M, N, K)` swaps, `lda`/`ldb`/`ldc`, and row-vs-column-major bugs.
7. **`ComplexF64` `adjoint` vs `transpose` vs `conj` and sesquilinearity:** Explicitly test genuinely complex-phase entries (non-real imaginary parts) on: `adjoint(T)` vs `transpose(T)` vs `conj(T)`, `(A * B)' ≈ B' * A'`, and `dot(A, B) == conj(dot(B, A))` (T2 checks only `norm^2`).
8. **Simultaneous 2+ leg contraction:** Non-adjacent and reversed-order multi-leg contractions (e.g., `A[i, c1, j, c2] * B[c2, k, c1, l]`) requiring braiding, $F$-recoupling, and summing over an internal coupled channel $s \in c_1 \otimes c_2$.
9. **Full scalar rank-0 contraction ($0 \leftarrow 0$), rank-1 Schur check, trace, and partial trace:** Exercises the $d_c$ factor in rank-0 contraction/full trace and $d_c / d_a$ in partial trace (including dual/non-dual traced legs). Rank-1 with only $j > 0$ must be empty.
10. **Runtime multi-wave accumulation (`beta = 0` vs `beta = 1`) on a `NaN`-poisoned arena:** T7 is purely static. Add a runtime test with **$\ge 3$ waves** targeting the same output block $\gamma$ plus an output block with in-degree 0, pre-filling the entire output arena and padding bytes with `NaN`.
11. **Degenerate singular values & `(2c+1)`-weighted SVD truncation:** Weighted SVD is a flagship claim (§1.2 L26, §2 L44, §3.2 L67), yet §6 has **zero** SVD tests. Test dense singular-value multiset parity (`svd(to_dense(T))` == $\{\sigma_{c,k}\text{ repeated }2c+1\text{ times}\}$), within-sector and cross-sector degenerate singular values, no-multiplet-splitting under `maxdim`, `maxdim < d_c` policy, and discarded weight $\sum d_c \sigma^2 == \|T - T_{\text{trunc}}\|_F^2$—or explicitly defer SVD claims out of M0.
12. **T7 physical pointer alignment & bounds:** Assert `(UInt(pointer(arena)) + block.byte_offset) % 128 == 0`, `block.byte_offset + block.bytes <= sizeof(arena)`, non-overlap, and nonzero-offset `SubArray` arena view handling.

**Acceptance Criteria to Clear `[BLOCKER-5]`:**
Expand §6 with concrete test rows covering all 12 items above (specifying fixed PRNG seeds, explicit asymmetric spin/multiplicity fixtures, exact tolerances, and dense references), add the `TensorKit.jl`/`WignerSymbols.jl` parity check (or explicitly drop interop claims for M0), and either include a CPU reference weighted-SVD test or clearly mark SVD outside M0's pass gate.

---

## `[MAJOR]` Findings

### `[MAJOR-1]` Contradiction Between "Reuse Directly" (§2) and From-Scratch Reimplementation (§5.2)
- **Refs:** §2 (L41–L42) vs §5.2 (L117–L123).
- §2 rates Subsystem 1 (`TensorKitSectors.jl`, `WignerSymbols.jl`) as "Reuse directly (Low effort)", yet `poc_su2_gpu/` reimplements all SU(2) irrep/CG/6j/F/R/A/B/FusionTree/Tensor code from scratch using only Julia stdlib—creating immediate convention-drift risk.
- **Resolution:** Explicitly classify `poc_su2_gpu/`'s math module as a temporary stdlib-only reference oracle locked verbatim to `TensorKit.jl` v0.17 conventions, and add an optional cross-check test profile importing `TensorKit.jl` + `WignerSymbols.jl` when packages are available.

### `[MAJOR-2]` "Exact Rational/BigInt" CG & `6j` Mislabeling and `Float64` Overflow at $j \ge 57$
- **Refs:** §5.2 item 2 (L120), §6 T1 (L150).
- Clebsch–Gordan and Wigner $6j$ values are **signed square roots of rationals** ($\pm\sqrt{p/q}$), not rationals. Only the Racah alternating sum (after factoring out $\sqrt{\Delta}$) is a `Rational{BigInt}`. Moreover, computing `Float64(num) / Float64(den)` overflows to `NaN = Inf / Inf` starting at **$j = 57$**, because $(3\cdot 57 + 1)! = 172! > 1.7977 \times 10^{308}$ even when the ratio is $O(1)$.
- **Resolution:** Specify exact signature (`Float64` via `sign * sqrt(Float64(r::Rational{BigInt}))` using Julia's direct rational-to-float rounding, never `Float64(num)/Float64(den)`), document any spin cap, and add a higher-spin orthogonality/cancellation check (e.g., $j = 10$ cancellation + $j = 60$ overflow guard if unbounded).

### `[MAJOR-3]` `SU(N >= 3)` General Compact Group Extensibility Is Underspecified and Misstated
- **Refs:** §1 (L14), §3.1 (L58).
- Calling `SU(N >= 3)` $F$-symbols "rank-4 tensors" (L58) is misleading: for fixed `(a,b,c,d,e,f)` the outer-multiplicity block is rank-4 (`(μ₁, μ₂, ν₁, ν₂)`), whereas for fixed `(a,b,c,d)` it is **rank-6**. Additionally, `SU(N >= 3)` introduces **non-self-dual irreps** ($\bar{a} \ne a$), **complex** $F$/$R$/$A$/$B$ symbols (requiring `conj` and $R \ne R^{-1}$), and **matrix-valued `R`-symbols** over outer-multiplicity vertices—none of which fit scalar `SU2Irrep` signatures.
- **Resolution:** Fix the rank-4 vs rank-6 wording, define `dual(a)`, complex-valued symbol traits, and matrix-valued `R`/`F` interfaces—or explicitly scope `poc_su2_gpu/` to `SimpleFusion` self-dual real groups only.

### `[MAJOR-4]` "Zero-Sync Truncation" Contradicts CPU `ContractionPlan` + `gesvdjBatched!` / `tensor_svd!` Traps
- **Refs:** §1.2 (L32), §2 item 4 (L44), §4.1 row 6 (L88).
- (a) `gesvdjBatched!` requires **identical `(m, n)`** across the batch (forcing padding with spurious zero singular values or shape bucketing), produces full (non-thin) `U`/`V`, requires per-batch `lwork` queries, and silently outputs garbage if `d_info[i] > 0` (non-convergence) goes unchecked.
- (b) Hybrid GPU large + "async CPU LAPACK" tiny requires D2H+H2D syncs, breaking "zero-sync truncation".
- (c) `cuTensorNet.tensor_svd!` ignores SU(2) weights $d_c = 2c+1$, so it **must** run untruncated before global $(2c+1)$-weighted truncation.
- (d) Pure-GPU `findtruncated` conflicts with CPU-side `ContractionPlan` (L83), which requires post-truncation block ranks $m_c$ on the host to plan the next bond step.
- (e) `maxdim < d_c` policy (keep-0 vs keep-1) and entanglement entropy formula ($-\sum d_c p_c \ln p_c$, NOT $-(d_c p_c)\ln(d_c p_c)$) are unstated.
- **Resolution:** Specify one batched tiny D2H sync for kept ranks per bond (honest wording, not "zero-sync"), `gesvdjBatched!` bucketing + `d_info` check, untruncated `tensor_svd!`, `maxdim < d_c` rule, and entropy formula.

### `[MAJOR-5]` Premature Distributed (`MPI`/`NCCL`), `cuTensorNet`, and `AD` Specs Contain Hidden Design Traps
- **Refs:** §2 item 6 (L46), §4.2 rule 6 (L97), §5.1 (L110–L111).
- (a) **M1 "canonical rank-0 SVD truncation broadcast" (L110):** Ambiguous—if rank 0 solves/broadcasts full $U, S, V^\dagger$, it violates multi-GPU memory scaling and creates a serial NVLink bottleneck. Clarify that rank 0 broadcasts only kept-sector dimensions / threshold metadata.
- (b) **Rule 6 (L97):** Mandates `CUDA.synchronize(stream)` *before* `MPI.Isend`/`Irecv!`, omitting the mandatory **post-transfer `MPI.Wait`/`Waitall`** before GPU kernels reuse or free the buffer, plus zero-block peer handling and stream matching in `NCCL.group()` `Send`/`Recv!`.
- (c) **M2 `cuTensorNet` v2.14+ distributed QR/SVD (L111):** Clarify it runs *only* on individual dense multiplicity blocks $M^{(c)}$ (echoing L89), not raw SU(2) tensors, and cannot perform global $(2c+1)$-weighted truncation.
- (d) **AD row (L46):** Omits the degenerate singular-value gradient pole $1/(\sigma_i^2 - \sigma_j^2)$ (broadening/gauge fix) and the $d_c = 2c+1$ scaling mismatch between Euclidean and SU(2)-inner-product cotangents.
- **Resolution:** Split M1–M2 transport rules out of M0's mandatory FFI contract into a "Deferred M1–M2 Design Constraints" subsection and resolve points (a)–(d).

### `[MAJOR-6]` Overstated Memory Compression Ratio & Uncontrolled Benchmark Timing
- **Refs:** §1.2 (L33), §5.2 item 6 (L135).
- Computing compression against `to_dense(T)` without counting 128B padding, `BlockMeta`, `d_ptrs`, workspace, and cached `6j`/`F` tables severely inflates reported savings.
- *Counterexample:* A `1×1` `Float64` multiplicity block is 8 B padded to **128 B** (**16× bloat**). For spin $j = 2, m_j = 1$, dense $5\times 5$ `Float64` is 200 B vs 128 B arena + ~64 B `BlockMeta` ≈ 192 B (**~1×**, nowhere near 3–4×!). Also, L135 specifies wall-clock timing with no warmup, GC control, or sample statistics.
- **Resolution:** Report both logical compression and physical (padded arena + metadata + tables) compression; consider disabling 128B padding for tiny blocks ineligible for `cuTENSOR`; add warmup + min/median protocol and label CPU-only timings non-predictive of GPU roofline.

### `[MAJOR-7]` Missing Julia Bootstrap & Package Reproducibility Spec
- **Refs:** §1.1 (L17), §5.2 item 1 (L117).
- L17 notes Julia is **not** pre-installed on the devbox, yet L117 asserts `poc_su2_gpu/` runs "out-of-the-box on CPU with Julia ≥ 1.11" with no pinned toolchain version, install command, or `Manifest.toml`/`[compat]` strategy.
- **Resolution:** Specify exact Julia version and bootstrap method (e.g., `juliaup` / pinned tarball) plus `Project.toml` `[compat]` and `[weakdeps]`/`[extensions]` plan.

---

## `[MINOR]` Findings

1. **`[MINOR-1]` Precision coverage mismatch (§4.1 L87, §5.2 L128/L131, §6 L151/L154):** `backends.jl` cites `Float32`/`Float64`/`ComplexF32`/`ComplexF64`, while `contraction.jl` and tests list only `Float64`/`ComplexF64`. If `Float32`/`ComplexF32` are tested, specify relaxed tolerances (`~1e-5`–`1e-6`, not `1e-12`).
2. **`[MINOR-2]` `T2` `norm^2` rounding & zero-tensor guard (§6 L151):** Comparing `norm(T)^2` doubles relative rounding error and risks division by zero on empty/zero tensors. Use `isapprox` with explicit `rtol`/`atol`, test `T == 0`, and test `dot(A, B)` for $A \ne B$.
3. **`[MINOR-3]` Missing output-aliasing rule (§5.2 L124–L128):** Explicitly forbid `C === A`, `C === B`, or overlapping arena spans in `contract!(C, A, B, plan)` (and assert non-aliasing at runtime).
4. **`[MINOR-4]` `SU2Irrep` validation & `Int` overflow (§5.2 L119):** Assert `two_j >= 0`, guard `2*j + 1` / `two_j1 + two_j2` overflow on extreme inputs, and implement `fs_phase` via `iseven(two_j) ? 1 : -1` (avoiding `(-1)^j`).
5. **`[MINOR-5]` `T6` associativity disclaimer (§6 L155):** Note `((A * B) * C) ≈ (A * (B * C))` is necessary but *not sufficient* (a globally consistent wrong phase/norm still passes it) and must be paired with dense comparison.
6. **`[MINOR-6]` Zero-padding rationale & `UInt32(128)` type width (§4.2 L92):** Explain why padding bytes are zeroed (only required if whole-arena ops touch padding—which are already invalid due to $d_c$ weights!) and avoid mixing `UInt32` offsets with `Int` arithmetic.
7. **`[MINOR-7]` Incomplete upstream commit pinning (Header L5–L8, §1.1 L19–L20, §1.2 L23):** Only `ITensors.jl`, `ITensorBase.jl`, and `GradedArrays.jl` carry commit SHAs; add pinned tags/SHAs/release notes for `CUDA.jl` v6.6.0, `cuTENSOR` v2.9.0, `cuTensorNet` v2.16.0, `cuTile.jl` v1.2.0, and `TensorKit.jl` v0.17 claims.
8. **`[MINOR-8]` `T1` symmetry coverage & `T7` edge-conservation definition (§6 L150, L156):** Test all 24 classical tetrahedral `6j` symmetries (plus Regge symmetry) in `T1`; explicitly define "exact edge conservation" in `T7` (edge multiset equality between DAG and flattened waves).
9. **`[MINOR-9]` Legacy `ITensors.jl` thin storage wrapper contradiction (§2 L45 vs §1.2 L24–L27):** Table row 5 lists `ITensorsITensorBaseCompat.jl` (unverified whether upstream or new) and a "thin storage wrapper" over legacy `NDTensors`, contradicting §1.2's conclusion that `BlockOffsets{N}` cannot represent multiple internal fusion channels. Clarify that a legacy wrapper cannot support general SU(2) tensors.

---

## Minimum Go / No-Go Checklist Before Starting `poc_su2_gpu/`

- [ ] Add complete closed-form SU(2) Conventions Box (`CG`, `6j`, `F`, `R`, `A`, `B`, `Z`, `ev`/`coev`, `to_dense`, rank-0/trace/partial-trace, `adjoint`/`transpose`/`conj`, `TensorKit.jl` v0.17 parity or non-interop disclaimer). (`[BLOCKER-1]`)
- [ ] Resolve `FusedGradedMatrix` vs per-tree 128B arena contradiction; finalize `WeightedBlockGemm` fields (`transA`/`transB`, `beta`, zero-fill) and complex per-edge weight strategy. (`[BLOCKER-2]`)
- [ ] Fix §4.2 FFI rules: physical alignment + `lcm(align, sizeof(T))` + bounds check, pointer-array & cross-stream lifetime fencing, `cuTENSOR` v2 API lifecycle + `JIT_MODE_NONE` fallback, CUDA Graph capture rules (or defer), status/convergence checks, `CUDA.CUBLAS` naming, `[weakdeps]`/`[compat]`, and true minimum CUDA Toolkit version for `gemm_grouped_batched!`. (`[BLOCKER-3]`)
- [ ] Remove `CuTilePackAdapter` from `poc_su2_gpu/`; scope M0 `CUDABackend` honestly (either CPU `MockGPUBackend` contract tests or real-GPU exit gate) with strict opt-in CPU fallback. (`[BLOCKER-4]`)
- [ ] Expand §6 test matrix to cover all 12 missing equivalence/edge-case tests (`F`/`R`/`A`/`B`/`Z` vs dense CG, `TensorKit` parity, empty/zero-dim sectors, rank-4/5 braids, dual-to-dual & double-bend $= -1$ vs zigzag $= +1$, rectangular prime multiplicities, `ComplexF64` `adjoint`/`transpose`/`conj`, 2+ leg contraction, rank-0/trace/partial trace, `NaN`-poisoned ≥3-wave runtime `beta=0/1`, weighted SVD or explicit deferral, physical pointer alignment/bounds). (`[BLOCKER-5]`)
