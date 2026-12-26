# Mathematical Conventions & GPU/MPI Architecture

This document distills the categorical conventions, non-Abelian fusion-tree storage model, NVIDIA GPU execution pipeline, and Stoudenmire–White real-space parallel DMRG architecture implemented in `SymmetryCUDA`.

---

## 1. Formal Categorical Conventions (Pinned to `TensorKitSectors.jl`)

Every symmetry type `S <: AbstractSector` implements the unitary ribbon fusion category conventions of [`QuantumKitHub/TensorKitSectors.jl`](https://github.com/QuantumKitHub/TensorKitSectors.jl) (and Condon–Shortley Clebsch–Gordan conventions with descending magnetic basis $m = j, j-1, \dots, -j$):

1. **Simple Objects, Duals & Quantum Dimensions:**
   - Unique unit $\mathbb{1} = \text{sector\_unit}(S)$ with $d_{\mathbb{1}} = 1$, $\bar{\mathbb{1}} = \mathbb{1}$.
   - Dual $\bar{a} = \text{sector\_dual}(a)$ satisfies $\bar{\bar{a}} = a$, $d_{\bar{a}} = d_a$, and $N^{\mathbb{1}}_{a\bar{a}} = N^{\mathbb{1}}_{\bar{a}a} = 1$.
   - Fusion multiplicity $N^c_{ab} \in \mathbb{Z}_{\ge 0}$ obeys dimension conservation $\sum_c N^c_{ab} d_c = d_a d_b$ and Frobenius reciprocity $N^c_{ab} = N^b_{\bar{a}c} = N^a_{c\bar{b}}$.
2. **Frobenius–Schur Phase $\kappa_a$ & Ribbon Twist $\theta_a$:**
   - $\kappa_a = d_a\, [F^{a\bar{a}a}_a]_{\mathbb{1},\mathbb{1}}$ with $|\kappa_a| = 1$, $\kappa_{\bar{a}} = \overline{\kappa_a}$; for self-dual irreps $\kappa_a = \nu_a \in \{+1, -1\}$ (e.g., $\nu_j = (-1)^{2j}$ for $SU(2)$: $-1$ for half-integer pseudoreal spins, $+1$ for integer spins).
   - Ribbon twist $\theta_a = \kappa_a\, \overline{R^{a\bar{a}}_{\mathbb{1}}}$ obeys $R^{ab}_c R^{ba}_c = (\theta_c / (\theta_a \theta_b)) I$. Never confuse $\nu_j = -1$ with $\theta_j = +1$ for bosonic $SU(2)$! For `FermionParity`, $\theta_1 = -1$ while $\kappa_1 = +1$.
3. **Associator ($F$-Symbol) & Braiding ($R$-Symbol):**
   - $F^{abc}_d(e, f)$ maps left-associated $|(a,b)e, c; d\rangle$ to right-associated $|a, (b,c)f; d\rangle$. For $SU(2)$:
     $$[F^{abc}_d]_{ef} = (-1)^{a+b+c+d} \sqrt{d_e d_f} \begin{Bmatrix} a & b & e \\ c & d & f \end{Bmatrix}, \qquad R^{ab}_c = (-1)^{a+b-c}$$
   - **High-spin overflow safety:** Wigner $6j$ and CG coefficients are signed square roots of rationals $\pm\sqrt{p/q}$. We accumulate exact `Rational{BigInt}` factorials and round via `sqrt(Float64(r))` directly—never `Float64(num)/Float64(den)`, which overflows to `NaN` at $j \ge 57$ ($172! > 1.8 \times 10^{308}$).
   - $F$ and $R$ satisfy unitarity ($F^\dagger F = I$, $R^\dagger R = I$), the full multiplicity-aware **Pentagon equation**, and both over-braid and under-braid **Hexagon equations**.
4. **Dual Metric $Z^{(a)}$ and Left/Right Leg-Bending Symbols ($A, B$):**
   - For group representations (`has_dense_cg(S) == true`), the unitary dual metric $Z^{(a)}: V_a \to V_{\bar{a}}^*$ is:
     $$Z^{(a)}_{m_1, m_2} = \sqrt{d_a}\, C^{\mathbb{1}, 1}_{a, m_1;\, \bar{a}, m_2}, \qquad Z^{(a)} \overline{Z^{(\bar{a})}} = \kappa_a I_{d_a}$$
     For $SU(2)$, $Z^{(j)}_{m,-m} = (-1)^{j-m}$ (note $Z^{(1)} = \mathrm{antidiag}(+1,-1,+1) \ne I_3$).
   - Bending a codomain leg into the domain (flipping `isdual`) uses the unitary $A$ (left-bend) and $B$ (right-bend) symbols:
     $$A^{ab}_c = \sqrt{\frac{d_a d_b}{d_c}}\, \overline{\kappa_a\, F^{\bar{a}ab}_b(\mathbb{1}, c)}, \qquad B^{ab}_c = \sqrt{\frac{d_a d_b}{d_c}}\, F^{ab\bar{b}}_a(c, \mathbb{1})$$
   - On CG tensors (including outer multiplicity $\mu, \nu$):
     $$\sum_{m_a} \overline{Z^{(a)}_{m_a, m_{\bar{a}}}} C^{c, m_c; \mu}_{a, m_a; b, m_b} = \sqrt{\frac{d_c}{d_b}} \sum_\nu A^{ab}_{c;\,\mu\nu} \overline{C^{b, m_b; \nu}_{\bar{a}, m_{\bar{a}}; c, m_c}}, \qquad \sum_{m_b} \overline{Z^{(b)}_{m_b, m_{\bar{b}}}} C^{c, m_c; \mu}_{a, m_a; b, m_b} = \sqrt{\frac{d_c}{d_a}} \sum_\nu B^{ab}_{c;\,\mu\nu} \overline{C^{a, m_a; \nu}_{c, m_c; \bar{b}, m_{\bar{b}}}}$$
     Same-side double bends satisfy $A^{ab}_c \overline{A^{\bar{a}c}_b} = \overline{\kappa_a} I$ and $B^{ab}_c \overline{B^{c\bar{b}}_a} = \overline{\kappa_b} I$, whereas opposite-side zigzag bends yield $+\mathrm{id}$.
5. **Weighted Norms, Traces & SVD:**
   - A tensor $T: V^{\text{cod}}_1 \otimes \dots \otimes V^{\text{cod}}_{N_1} \leftarrow V^{\text{dom}}_1 \otimes \dots \otimes V^{\text{dom}}_{N_2}$ decomposes into degeneracy blocks $M^{(c)}_{(f_1, f_2)}$ weighted by the coupled quantum dimension $d_c$:
     $$\langle A, B \rangle = \sum_c d_c \sum_{(f_1, f_2)} \operatorname{tr}\!\left((M_A^{(c)}_{(f_1, f_2)})^\dagger M_B^{(c)}_{(f_1, f_2)}\right), \qquad \operatorname{tr}(T) = \sum_c d_c \operatorname{tr}(M^{(c)})$$
   - Partial trace over matching rightmost legs $(a, b) \leftarrow (a, b)$ multiplies each sector $c \in a \otimes b$ by $d_c / d_a$ (and matches outer-multiplicity vertices $v_1 = v_2$).
   - SVD factorizes each coupled sector $c$ independently without ever splitting a multiplet: discarded weight is $\epsilon^2 = \sum_{(c,k)\text{ dropped}} d_c \sigma_{c,k}^2 = \|T - T_{\text{trunc}}\|_F^2$ and entanglement entropy is $S_{\text{EE}} = -\sum_{c,k} d_c\, p_{c,k} \ln p_{c,k}$ with $p_{c,k} = \sigma_{c,k}^2 / \|T\|_F^2$.

---

## 2. Why Legacy Abelian `BlockOffsets{N}` Fails for Non-Abelian Symmetries

Legacy Abelian tensor libraries (such as `NDTensors.BlockSparse`) store blocks in a flat dictionary `BlockOffsets{N} = Dict{NTuple{N, Int}, Int}` keyed solely by the external leg sectors. This representation breaks down structurally in two ways once non-Abelian symmetries enter:

1. **Multiple Internal Fusion Channels (`SimpleFusion`):** Four spin-$1/2$ legs $(1/2, 1/2 \leftarrow 1/2, 1/2)$ share identical external irreps yet admit two orthogonal coupled channels $j_{\text{int}} \in \{0, 1\}$. External leg labels cannot disambiguate them, and naive block SVD misses the $d_c = 2c+1$ multiplet weights.
2. **Outer Multiplicity (`GenericFusion`) & Non-Self-Dual Irreps:** Higher-rank Lie groups such as $SU(3)$ have complex irreps ($\mathbf{3} = (1,0) \ne \bar{\mathbf{3}} = (0,1)$, so arrow orientation `isdual` is physically distinct) and outer multiplicity $N^c_{ab} > 1$:
   $$\mathbf{8} \otimes \mathbf{8} = (1,1) \otimes (1,1) = \mathbf{1} \oplus \mathbf{2 \cdot 8} \oplus \mathbf{10} \oplus \overline{\mathbf{10}} \oplus \mathbf{27}, \qquad N^{\mathbf{8}}_{\mathbf{88}} = 2$$
   Each trivalent vertex must therefore carry an explicit multiplicity label $\mu \in \{1, \dots, N^c_{ab}\}$. Consequently, `Fsymbol(a,b,c,d,e,f)` becomes a rank-4 array of shape $(N^e_{ab}, N^d_{ec}, N^f_{bc}, N^d_{af})$, while `Rsymbol`, `Asymbol`, and `Bsymbol` become square matrices of size $N \times N$.

`SymTensor{S, T}` solves both uniformly by keying every block on a canonical pair `(f_cod, f_dom)` of left-associated `GenericFusionTree{S}` values storing `(uncoupled, coupled, inner, vertices)`. Zero Clebsch–Gordan tensors ever reside on the GPU; only the degeneracy blocks and compiled scalar recoupling weights touch device memory.

---

## 3. Six-Trait Symmetry Taxonomy, Deligne Product `⊠`, and Zero-JW-String Fermions

Every symmetry class is classified by six orthogonal compile-time / algebraic traits:

| Trait | Values | Role in the Engine |
|---|---|---|
| `FusionStyle` | `UniqueFusion` < `SimpleFusion` < `GenericFusion` | Selects scalar vs. rank-4 $F$ / matrix $R,A,B$ and vertex indices |
| `BraidingStyle` | `Bosonic` < `Fermionic` < `Anyonic` | Selects symmetric, parity-graded, or non-involutive over/under braiding |
| `has_dense_cg` | `true` (groups/fermions) / `false` (anyons) | Gates `sym_to_dense` (impossible when $d_\tau = \varphi$ or $d_\sigma = \sqrt{2} \notin \mathbb{Z}$) |
| `symbol_eltype` | `Float64` / `ComplexF64` | Promotes contraction arena types when $F$/$R$ are complex |
| `fermion_parity` | `0` (even) / `1` (odd) | Drives graded super-vector swap signs $(-1)^{p_a p_b}$ |
| Dual & $\kappa_a$ | $\bar{a}$, $\kappa_a \in U(1)$ | Governs arrow flips, $Z$-metric duality, and double-bend phases |

- **Deligne Product (`⊠` / `ProductSector`):** Combines arbitrary factors $S_1 \boxtimes \dots \boxtimes S_k$ (e.g., `HubbardSU2 = FermionParity ⊠ U1Sector ⊠ SU2Sector`) by semilattice promotion on `FusionStyle` and `BraidingStyle`, bitwise XOR on `fermion_parity`, scalar multiplication of $F/R/A/B$ for multiplicity-free factors, and Kronecker product across `GenericFusion` outer-multiplicity indices.
- **Zero-Jordan–Wigner-String Fermions:** In `Fermionic` super-vector spaces ($\mathrm{sVec}$), exchanging two odd legs applies $R^{ab}_c = (-1)^{p_a p_b} N^c_{ab}$ and closing a loop applies $\theta_a = (-1)^{p_a}$. Non-local Jordan–Wigner string operators disappear completely from MPOs and 2D tensor networks; swap signs are pure CPU plan-time constants folded into the recoupling weight at zero extra GPU FLOPs.

---

## 4. NVIDIA GPU Execution Architecture

Under non-Abelian and composite symmetries, sector block sizes exhibit strong power-law skew (a few large low-spin blocks alongside hundreds of tiny high-spin tail blocks). Launching one cuBLAS kernel per block is host-launch-bound. `SymmetryCUDA` resolves this with a two-stage lowered execution pipeline:

1. **Physically 128-Byte Aligned Flat Arena (`AlignedArena{T}`):**
   - All degeneracy blocks of a `SymTensor` live in one contiguous byte buffer padded to `eff_align = lcm(req_align, sizeof(T))` (128 B for `Float32`/`Float64`/`ComplexF32`/`ComplexF64`; 384 B for 24-byte `NTuple{3,Float64}`).
   - CPU arenas allocate via `posix_memalign` (freed via `Libc.free` in the finalizer) so **physical** alignment `(UInt(pointer(arena)) + byte_offset) % eff_align == 0` is enforced identically to `cuMemAlloc` / `CUTENSOR_ALIGNMENT = 128`.
   - `ContractionPlan` stores **byte offsets only**—never raw `CuPtr`s. Device execution materializes pointer tables freshly under `GC.@preserve` on a single active stream (eliminating cross-stream `cuMemFreeAsync` use-after-free).
2. **Conflict-Free Wave Coloring (`color_waves`):**
   - Stage A performs CPU symbolic recoupling ($F/R/A/B$) and emits flat `WeightedBlockGemm` edges `(a_block_id, b_block_id, c_block_id, offsets, transA, transB, M, N, K, lda, ldb, ldc, alpha, beta)`.
   - Stage B greedily colors edges into parallel waves so **no two GEMMs in the same wave write to the same `c_block_id`**. Every output block receives `beta = 0` on its first writing wave (preventing `NaN`-poisoned arenas from leaking) and `beta = 1` on all subsequent waves; in-degree-0 blocks are explicitly zero-filled, and `C === A`/`C === B`/overlapping arenas are rejected.
3. **Why Real vs. Complex Dispatch Splits on NVIDIA GPUs:**
   - `CUDA.CUBLAS.gemm_grouped_batched!` (CUDA ≥ 12.5) accepts heterogeneous shapes and per-group `alpha`/`beta`, **but supports real floating-point types only**.
   - `cuTENSOR` v2.9 `cutensorBlockSparseContract` supports `ComplexF32`/`ComplexF64` and arbitrary permutations (best for large blocks / uniform-weight `UniqueFusion`), **but accepts only one uniform scalar `alpha` across all blocks** (and requires `CUTENSOR_JIT_MODE_NONE` by default to avoid 1–8 s JIT stalls).
   - Consequently, `SymmetryCUDA` provides two exact complex lowering modes (both verified on CPU by `MockGPUBackend`):
     - `:split_real_grouped`: when recoupling weights $\alpha \in \mathbb{R}$, decomposes $C = \alpha A B + \beta C$ into **4 real grouped GEMM calls** over planar $(\operatorname{Re}, \operatorname{Im})$ buffers.
     - `:bucketed_uniform_alpha`: buckets edges by exact `(transA, transB, M, N, K, alpha, beta)` for `CUDA.CUBLAS.gemm_batched!` (handling genuinely complex $\alpha$, as in anyonic or weighted DAG plans).
4. **Why `cuTile.jl` Is Out of Scope:**
   - `cuTile.jl` (experimental CUDA Tile IR) requires CUDA 13 runtime + driver ≥ 580, SM ≥ 8.0, no native complex types, power-of-2 tile shapes, and strictly disjoint buffers. It is quarantined to post-M1 experiments with zero code or dependencies in this package.

---

## 5. Canonical 8-Wire DMRG & Stoudenmire–White Real-Space Parallelism

### Canonical 8-Wire Zero-Dual-Mismatch Convention

Every MPS, MPO, and environment tensor keeps **`isdual = false` on all legs** by orienting codomain and domain so every wire connects `cod(false) ↔ dom(false)` with zero dual mismatches:

| Tensor | Codomain (`isdual = false`) | Domain (`isdual = false`) |
|---|---|---|
| MPS ket `A[i]` | `[V_L, V_s]` | `[V_R]` |
| MPS bra `A[i]'` | `[V_R]` | `[V_L, V_s]` |
| MPO `W[i]` | `[V_s_out, V_wR]` | `[V_wL, V_s_in]` |
| Left env `L` | `[V_L_bra, V_wL]` | `[V_L_ket]` |
| Right env `R` | `[V_R_ket]` | `[V_wR, V_R_bra]` |

For 1D `Fermionic` and `Anyonic` chains, environment updates and $H_{\text{eff}}\Theta$ contractions execute via **zero-swap planar contractions** along the fusion tree, avoiding non-planar leg crossings while preserving exact braiding and Koszul signs.

### Stoudenmire–White Real-Space Parallel DMRG (PRB 87, 155137)

1. **Partitioning & Vidal Inverse Boundaries:** The $L$-site chain is partitioned across $P$ MPI ranks (1 rank per GPU). At each inter-rank boundary $b$, both neighbors store the regularized inverse singular-value matrix $V_b = S_b^{-1}$ (diagonal per sector $c$, floored at `v_reg`).
2. **Zero-Communication Interior Half-Sweeps:** Ranks sweep in alternating directions (even ranks right, odd ranks left, then reverse) with zero interior communication until adjacent ranks meet simultaneously at shared boundaries `(0|1), (2|3), ...` and `(1|2), (3|4), ...`.
3. **Canonical Boundary Merge/Split:** At each shared boundary, the right partner sends its boundary site tensor and right environment over `comm` using **compact arena-only wire serialization** (lightweight `(codomain, domain, req_align)` metadata + raw aligned arena bytes, zero fusion-tree serialization). The left partner merges $\Theta = A_L V_b A_R$, solves the 2-site Lanczos eigenproblem, performs a single $d_c$-weighted `sym_svd`, updates $V_b = S_b^{-1}$, and sends the right factor back—guaranteeing **zero cross-rank symmetry-sector divergence** across all $P$ ranks.
