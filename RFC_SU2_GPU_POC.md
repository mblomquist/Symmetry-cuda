# RFC: Non-Abelian SU(2) Symmetry Support for ITensor/NDTensors on NVIDIA GPUs — Scoping & Lightweight PoC

**Status:** Revised v2 (All External Review Blockers Resolved)  
**Date:** 2026-12-25  
**Source Audits:**
- `agent_reports/symmetry_reuse_scout.md`
- `agent_reports/gpu_stack_scout.md`
- `agent_reports/hpc_scaling_scout.md`
- `agent_reports/external_review.md` (Independent Adversarial Review — 5 Blockers, 7 Majors, 9 Minors addressed below)

---

## 1. Executive Summary & Grounded Baseline

This RFC defines an incremental architecture and a lightweight, isolated Proof of Concept (`poc_su2_gpu/`) for adding non-Abelian symmetry support—starting with $\mathrm{SU}(2)$ and designed for clean extension to general compact groups—to the ITensor/NDTensors ecosystem on NVIDIA GPUs, without touching core `ITensors.jl` / `NDTensors.jl` code upfront.

### 1.1 Verified Local Environment, Julia Bootstrap & Target Hardware
- **Local devbox (verified CPU-only baseline):** Ubuntu 24.04.5 LTS (`x86_64`), 4 vCPU Intel Xeon @ 2.30 GHz, 15 GiB RAM, **no NVIDIA GPU**, **no CUDA driver/toolkit**, and **no pre-installed Julia**. Repository `/home/antigravity/mblomquist/Symmetry-cuda` starts at commit `689e8a8` (`README.md` only).
- **Pinned Julia Bootstrap for PoC Verification:** Official Julia **`1.11.2`** Linux `x86_64` tarball (`julia-1.11.2-linux-x86_64.tar.gz`) installed to `/home/antigravity/.local/bin/julia` (reproducible via `juliaup add 1.11.2` or tarball). `poc_su2_gpu/Project.toml` pins `[compat] julia = "1.11"` and uses only Julia standard libraries (`LinearAlgebra`, `Printf`, `Random`, `Test`) for core execution, with optional `[weakdeps]` / `[extensions]` for `CUDA` (`"6.6"`), `cuTENSOR` (`"6.6"`), and an optional parity test profile for `TensorKit` (`"0.17"`) + `WignerSymbols` (`"2"`).
- **Target NVIDIA GPU Hardware Prerequisites (verified upstream):**
  - **`CUDA.jl` `v6.6.0` / `cuTENSOR` `v2.9.0` (`CUTENSOR_jll` `2.9`) / `cuTensorNet` `v2.16.0` (`cuQuantum_jll` `26.11`):**
    - Baseline dense/block-sparse `cuTENSOR` & `cuTensorNet`: NVIDIA GPU **SM ≥ 7.5** (Turing `sm_75` deprecated in cuTENSOR v2.8+; Volta `sm_70` removed), CUDA Toolkit **≥ 12.0** (Linux driver ≥ 525.60.13); `cuTENSOR` JIT requires **SM ≥ 8.0**.
    - **Primary real-precision grouped-GEMM path (`CUDA.CUBLAS.gemm_grouped_batched!` / `cublas<t>gemmGroupedBatched_64`):** Requires **CUDA Toolkit ≥ 12.5** (Linux driver **≥ 555.42.02** on CUDA 12.5+ or **≥ 580.65.06** on CUDA 13.x).
  - **`cuTile.jl` `v1.2.0` (experimental CUDA Tile IR — DEFERRED out of Milestone 0):** Requires Julia **≥ 1.11**, **CUDA 13 runtime + NVIDIA driver ≥ 580** (`CUDA.driver_version() >= v"13.0"` and `CUDA.runtime_version() >= v"13.0"`), and **SM ≥ 8.0** (Ampere/Ada/Hopper/Blackwell/Rubin).

### 1.2 Core Architectural Decision: Do Not Retrofit Legacy `NDTensors.BlockSparse`
Upstream auditing across `ITensor/*` and `QuantumKitHub/*` (verified via `gh api`, Dec 2026) establishes three architectural ground truths:
- Verified upstream SHAs/releases: `ITensor/ITensors.jl` (`main` @ `6e8a243a5703`, `v0.9.34`, `NDTensors` `v0.4.35`), `ITensor/ITensorBase.jl` (`main` @ `d139f132dbe5`, `v0.16.18`), `ITensor/GradedArrays.jl` (`main` @ `f504a553931a`, `v0.17+`), `ITensor/TensorAlgebra.jl` (`main` @ `300d5e7c5ee0`, `v0.23.35`), `ITensor/BlockSparseArrays.jl` (`main` @ `5cb50a939f5b`, `v0.10.40`), `QuantumKitHub/TensorKit.jl` (`main` @ `494d13ed8912`, `v0.17`), `QuantumKitHub/TensorKitSectors.jl` (`main` @ `542d1eedb185`), `QuantumKitHub/WignerSymbols.jl` (`master` @ `ba1299ca4788`), `QuantumKitHub/SUNRepresentations.jl` (`main` @ `cae5c368f914`), `QuantumKitHub/MatrixAlgebraKit.jl` (`main` @ `afe38c88ec24`), `JuliaGPU/CUDA.jl` (`v6.6.0`), and `JuliaGPU/cuTile.jl` (`v1.2.0`).

1. **Legacy `NDTensors.BlockSparse` cannot host non-Abelian symmetries:** `BlockOffsets{N} = Dictionary{Block{N}, Int}` keys blocks exclusively by external leg block indices, which cannot represent multiple internal fusion channels for identical external irreps (e.g., four spin-$\tfrac{1}{2}$ legs fusing via $j_{\text{int}} \in \{0, 1\}$). Its `svd` assumes 1-to-1 row/col blocks without $d_c = 2c+1$ weights, and `NDTensorscuTENSORExt/contract.jl` copies every nonzero-offset `CuArray` slice via `to_zero_offset_cuarray`. Therefore, legacy `NDTensors` **cannot** support general SU(2) tensors via a thin `BlockSparse` wrapper; compatibility with legacy APIs must go through `ITensor/ITensorsITensorBaseCompat.jl` (upstream `v0.2.0`) over `ITensorBase.jl` + `GradedArrays.jl`.
2. **Next-gen ITensor (`ITensorBase.jl` + `GradedArrays.jl`) already delegates symmetry algebra & GPU tree permutations to `TensorKit.jl` + `TensorKitSectors.jl` + `MatrixAlgebraKit.jl`:** All of `ITensor/*` (`Apache-2.0`) and `QuantumKitHub/*` (`MIT`) are license-compatible. (`block2` and `YASTN` are **`GPL-3.0`** and are reference-only—never copy or link.)
3. **The unsolved NVIDIA GPU bottleneck is bulk block linear algebra:** Even in `TensorKit.jl` v0.17 + `GradedArrays.jl`, block-diagonal `mul!` and `svd_compact!` execute a sequential host loop launching one `cuBLAS`/`cuSOLVER` kernel per coupled sector, while `GradedArraysGPUArraysExt` copies singular values to CPU for truncation. Under $\mathrm{SU}(2)$, power-law sector skew (giant $j \in \{0, \tfrac{1}{2}, 1\}$ sectors vs. tiny high-spin tails) makes per-block dispatch host-launch-bound.

---

## 2. Subsystem Reuse & Effort Summary

| Subsystem | Decision | Effort | Primary Upstream / Custom Path |
|---|---|---|---|
| **1. Sector Algebra & Wigner/CG Backend (`SU(2)` + `SU(N)`)** | Reuse directly in production *(PoC uses a temporary stdlib-only reference oracle pinned verbatim to `TensorKitSectors.jl` conventions)* | **Low** | `TensorKitSectors.jl`, `WignerSymbols.jl`, `SUNRepresentations.jl` (MIT) |
| **2. Fusion-Tree Storage & GPU Permute/Braid/Trace** | Reuse & tune | **Medium** | `TensorKit.jl` + `TensorKitGPUArraysExt` + `GradedArrays.jl` (`FusedGradedMatrix`) |
| **3. Grouped/Batched CUDA Block-Diagonal GEMM** | Write new (CUDA) | **High** | Flat aligned arena + conflict-free wave-colored `CUDA.CUBLAS.gemm_grouped_batched!` (real), Phase-A weight-absorbed `CUDA.CUBLAS.gemm_batched!` / `cuTENSOR` v2.9 / split-real grouped GEMM (complex) |
| **4. GPU Block-Diagonal SVD/QR/Eigh & Batched-Rank Truncation** | Extend / write new | **High** | `MatrixAlgebraKit.jl` + size-thresholded `cuSOLVER` / bucketed `gesvdjBatched!` (with `d_info` checks) / untruncated `cuTensorNet.tensor_svd!` + GPU $(2c+1)$-weighted `findtruncated` with single batched D2H kept-rank sync per bond |
| **5. ITensor API Adapter** | Build on `ITensorBase` | **Medium** *(vs. **Very High** for legacy `ITensors.jl`/`NDTensors` retrofit)* | `ITensorBase.jl` + `GradedArrays.jl` + `ITensorsITensorBaseCompat.jl` (`v0.2.0`); no thin legacy `NDTensors.BlockSparse` wrapper |
| **6. GPU Non-Abelian AD Extensions** | Reuse + extend | **Medium** | Custom `ChainRulesCore`/`Mooncake`/`Enzyme` rules for grouped GEMM & SVD (including degenerate singular-value broadening $1/(\sigma_i^2 - \sigma_j^2)$ and $d_c = 2c+1$ cotangent inner-product metric) |
| **7. SU(2) Physics Layer (`SiteTypes`, Spherical `OpSum`, MPOs)** | Write new | **Very High** | Irreducible spin-$k$ tensor operators, `OpSum` compiler, fermionic grading + Frobenius–Schur phases |
| **8. Verification & HPC Benchmark Suite** | Write new | **Medium** | Exact dense-reference parity, algebraic/CG/TensorKit invariants, `compute-sanitizer`, `nsys`/`ncu` skew & roofline protocol |

---

## 3. Mathematical Conventions Box (SU(2), Pinned Verbatim to `TensorKit.jl` v0.17)

To eliminate silent phase, normalization, and dual-metric bugs, every mathematical operation in this RFC and `poc_su2_gpu/` is locked verbatim to `QuantumKitHub/TensorKitSectors.jl` (`542d1eedb185`, `src/irreps/su2irrep.jl` & `src/sectors.jl`) and Condon–Shortley conventions.

> ### Formal SU(2) Conventions Box
>
> **1. Irrep Representation (`SU2Irrep`):**
> - Labeled by exact doubled spin `two_j::Int` with validation `two_j >= 0`, representing $j = \text{two\_j}/2 \in \{0, \tfrac{1}{2}, 1, \tfrac{3}{2}, \dots\}$.
> - Quantum dimension $d_j = 2j + 1 = \text{two\_j} + 1$. Self-dual: $\bar{j} = j$.
> - **Frobenius–Schur indicator / phase:** $\nu_j = \kappa_j = (-1)^{2j} = (\text{iseven}(\text{two\_j})\ ?\ +1 : -1)$ ($+1$ for integer spins, $-1$ for half-integer spins).
> - **Bosonic SU(2) ribbon twist:** $\theta_j = \nu_j R^{j,j}_0 = (-1)^{2j}(-1)^{2j} = +1$ for **all** $j$ (never confuse $\nu_j = -1$ with $\theta_j = +1$).
> - Triangle selection rule $N^c_{ab} = 1$ iff $a + b + c \in \mathbb{Z}$ and $|a - b| \le c \le a + b$ (with `Int` overflow guards on `two_a + two_b`).
>
> **2. Condon–Shortley Clebsch–Gordan Coefficients & Numeric Precision:**
> - Magnetic basis ordering (matching `TensorKitSectors.fusiontensor`): index $k \in \{1, \dots, 2j+1\}$ maps to $m = j + 1 - k$ (descending: $+j, j-1, \dots, -j$).
> - Standard real Condon–Shortley CG coefficient $C^{c, m_c}_{a, m_a; b, m_b} = \langle a, m_a; b, m_b \mid c, m_c \rangle$ via Racah's exact alternating sum.
> - **Exact arithmetic & overflow avoidance:** CG and Wigner $6j$ values are signed square roots of rationals ($\pm \sqrt{p/q}$), not rationals. Compute the squared magnitude as a single reduced `r::Rational{BigInt}` using `BigInt` factorials and evaluate `sign * sqrt(Float64(r))` via Julia's direct `Float64(::Rational{BigInt})` rounding—**never** `Float64(numerator(r)) / Float64(denominator(r))`, which overflows to `NaN` at $j \ge 57$ ($172! > 1.8 \times 10^{308}$).
>
> **3. Wigner $6j$ and $F$-Symbol (Left-to-Right Associator):**
> - Racah $W$ and Wigner $6j$ relation: $W(a, b, d, c; e, f) = (-1)^{a+b+c+d} \begin{Bmatrix} a & b & e \\ c & d & f \end{Bmatrix}$.
> - **`Fsymbol(a, b, c, d, e, f)`** (`TensorKitSectors.jl/src/irreps/su2irrep.jl:55`):
>   $$[F^{abc}_d]_{ef} = \sqrt{d_e d_f}\, W(a, b, d, c; e, f) = (-1)^{a+b+c+d} \sqrt{d_e d_f} \begin{Bmatrix} a & b & e \\ c & d & f \end{Bmatrix}$$
> - **Exact CG identity (associativity direction):**
>   $$\sum_{m_e} C^{e, m_e}_{a, m_a; b, m_b}\, C^{d, m_d}_{e, m_e; c, m_c} = \sum_{f} [F^{abc}_d]_{ef} \sum_{m_f} C^{f, m_f}_{b, m_b; c, m_c}\, C^{d, m_d}_{a, m_a; f, m_f}$$
>   Here $F$ maps left-associated $|(a, b)e, c; d\rangle$ into right-associated $|a, (b, c)f; d\rangle$. Since $F$ is real orthogonal over allowed $(e, f)$, **$F^{-1} = F^T$** (i.e., $[(F^{abc}_d)^{-1}]_{fe} = [F^{abc}_d]_{ef}$).
>
> **4. Braiding ($R$-Symbol) & Non-Adjacent Permutations:**
> - Adjacent leaf swap $(a, b) \to (b, a)$ at a common vertex fusing to $c$:
>   $$R^{ab}_c = (-1)^{a + b - c} \quad (\text{if } N^c_{ab} = 1, \text{ else } 0), \qquad C^{c, m_c}_{b, m_b; a, m_a} = R^{ab}_c\, C^{c, m_c}_{a, m_a; b, m_b}$$
> - **Non-adjacent leaf swaps** (e.g., swapping positions $(2, 3)$ in left-associated $((a, b)e, c)d$): decompose via $F$-move → adjacent $R$-swap → $F^{-1}$:
>   $$B^{(23)}_{e, e'} = \sum_{f} [F^{abc}_d]_{ef}\, R^{bc}_f\, [F^{acb}_d]_{e' f}$$
>   (general permutations decompose into adjacent transpositions on left-associated trees via $F$ and $R$).
>
> **5. Dual Metric $Z^{(a)}$, Evaluation/Coevaluation, and Exact $A$/$B$-Bending Symbols:**
> - **Dual metric (`isdual == true` isomorphism $V_a \to V_a^*$):** Matching `TensorKitSectors.jl/src/sectors.jl:595`:
>   $$Z^{(a)}_{m_1, m_2} = \sqrt{d_a}\, C^{0, 0}_{a, m_1; a, m_2} = (-1)^{a - m_1}\, \delta_{m_1, -m_2}$$
>   Properties: $Z^{(a)}$ is real orthogonal, $(Z^{(a)})^T = (Z^{(a)})^{-1} = \nu_a Z^{(a)}$, $(Z^{(a)})^2 = \nu_a I_{d_a}$, and for integer $a = 1$ ($m \in \{+1, 0, -1\}$), $Z^{(1)} = \mathrm{antidiag}(+1, -1, +1) \ne I_3$.
> - **Cup/Cap (`ev` and `coev`):** $\operatorname{coev}_a = \sum_{m} Z^{(a)}_{m, -m} |a, m\rangle \otimes |a, -m\rangle$ and $\operatorname{ev}_a(|a, m_1\rangle \otimes |a, m_2\rangle) = Z^{(a)}_{m_1, m_2}$ (so zigzag $\sum_{m'} Z^{(a)}_{m_1, m'} Z^{(a)}_{m_2, m'} = \delta_{m_1, m_2}$ gives $+\mathrm{id}$, whereas same-side double-bend applies $(Z^{(a)})^2 = \nu_a I$ giving $\nu_a = (-1)^{2a}$!).
> - **Exact $A$-symbol & $B$-symbol** (`TensorKitSectors.jl/src/sectors.jl:575, 617`):
>   $$A^{ab}_c = \sqrt{\frac{d_a d_b}{d_c}}\, \nu_a\, [F^{\bar{a} a b}_b]_{0, c} = (-1)^{b - a - c}, \qquad B^{ab}_c = \sqrt{\frac{d_a d_b}{d_c}}\, [F^{a b \bar{b}}_a]_{c, 0} = (-1)^{a + b - c}$$
> - **Exact CG bending identities (verified to $< 10^{-15}$):**
>   - *Left-leg $A$-bend* (bending leg $a$ from codomain splitting $a, b \leftarrow c$ into domain with flipped `isdual`, yielding $b \leftarrow \bar{a}, c$):
>     $$\sum_{m_a} Z^{(a)}_{m_a, m'_a}\, C^{c, m_c}_{a, m_a; b, m_b} = \sqrt{\frac{d_c}{d_b}}\, A^{ab}_c\, C^{b, m_b}_{a, m'_a; c, m_c}$$
>     (Inverse $A$-unbend from $b \leftarrow \bar{a}, c$ to $a, b \leftarrow c$: multiplies by $\sqrt{\frac{d_b}{d_c}}\, \nu_a A^{ab}_c$ after applying $(Z^{(a)})^T = \nu_a Z^{(a)}$.)
>   - *Right-leg $B$-bend* (bending leg $b$ from codomain splitting $a, b \leftarrow c$ into domain with flipped `isdual`, yielding $a \leftarrow c, \bar{b}$):
>     $$\sum_{m_b} Z^{(b)}_{m_b, m'_b}\, C^{c, m_c}_{a, m_a; b, m_b} = \sqrt{\frac{d_c}{d_a}}\, B^{ab}_c\, C^{a, m_a}_{c, m_c; b, m'_b}$$
>     (Inverse $B$-unbend from $a \leftarrow c, \bar{b}$ to $a, b \leftarrow c$: multiplies by $\sqrt{\frac{d_a}{d_c}}\, \nu_b B^{ab}_c$.)
>
> **6. Bipartitioned Tensor Expansion `to_dense(T)` (with Explicit Magnetic Sum):**
> - A tensor $T: V^{\text{cod}}_1 \otimes \dots \otimes V^{\text{cod}}_{N_1} \leftarrow V^{\text{dom}}_1 \otimes \dots \otimes V^{\text{dom}}_{N_2}$ has `isdual::Bool` per space; following `TensorKit.jl`, domain spaces are stored un-dualized (the bra $\langle f_2|$ represents the incoming domain).
> - Left-associated CG tree tensor $\mathcal{C}(f; c, m)$ maps external magnetic states $(m_1, \dots, m_r)$ to coupled state $(c, m)$, with $Z^{(j_k)}$ contracted onto every leg $k$ whose `isdual == true`:
>   $$\tilde{\mathcal{C}}(f; c, m)_{m_1, \dots, m_r} = \sum_{m'_1, \dots, m'_r} \left(\prod_{k:\,\text{isdual}_k} Z^{(j_k)}_{m_k, m'_k}\right) \mathcal{C}(f; c, m)_{m'_1, \dots, m'_r}$$
> - Full dense embedding (explicit magnetic sum $\sum_{m=-c}^c$):
>   $$T_{\text{dense}} = \bigoplus_{c} \sum_{(f_1, f_2)} M^{(c)}_{(f_1, f_2)} \otimes \left( \sum_{m=-c}^{c} \tilde{\mathcal{C}}(f_1; c, m) \otimes \tilde{\mathcal{C}}(f_2; c, m)^* \right)$$
>   (Since SU(2) CGs and $Z^{(j)}$ are real, $\tilde{\mathcal{C}}^* = \tilde{\mathcal{C}}$.)
>
> **7. Inner Product, Norm, Rank-0 Contraction, Trace, Partial Trace, & Complex Operations:**
> - **Sesquilinear inner product (conjugate-linear in first arg, matching Julia `dot`):**
>   $$\langle A, B \rangle = \sum_{c} d_c \sum_{(f_1, f_2)} \operatorname{tr}\!\left((M_A^{(c)}_{(f_1, f_2)})^\dagger M_B^{(c)}_{(f_1, f_2)}\right) = \operatorname{dot}(\operatorname{to\_dense}(A), \operatorname{to\_dense}(B))$$
> - **Frobenius norm:** $\|T\|_F = \sqrt{\sum_c d_c \sum_{(f_1, f_2)} \|M^{(c)}_{(f_1, f_2)}\|_F^2} = \|\operatorname{to\_dense}(T)\|_F$.
> - **Full rank-0 contraction ($T_{\text{scalar}} = \operatorname{tr}(A B)$ for compatible $A: W \leftarrow V$, $B: V \leftarrow W$):** $\sum_c d_c \operatorname{tr}(M_A^{(c)} M_B^{(c)})$.
> - **Full trace ($T: V \leftarrow V$):** $\operatorname{tr}(T) = \sum_c d_c \operatorname{tr}(M^{(c)})$.
> - **Partial trace ($T: V_a \otimes V_b \leftarrow V_a \otimes V_b$ traced over $V_b$):**
>   $$(M_{\text{ptr}}^{(a)}) = \sum_{c \in a \otimes b} \frac{d_c}{d_a}\, M^{(c)}_{(a,b)\leftarrow(a,b)}$$
>   (General partial trace on higher-rank trees bends/braids traced legs to rightmost matching pair and applies $d_c / d_a$ per sector.)
> - **`ComplexF64` Unary Operations (all verified against dense equivalents):**
>   - `adjoint(T)` ($T^\dagger$): swaps codomain $\leftrightarrow$ domain, **preserves** each leg's `isdual`, and sets $(M_{T^\dagger})^{(c)}_{(f_2, f_1)} = (M_T^{(c)}_{(f_1, f_2)})^\dagger$. Matches `to_dense(T)'` as a `codomain × domain` matrix.
>   - `transpose(T)` ($T^T$): swaps codomain $\leftrightarrow$ domain **without** complex conjugation, applying the $A$/$B$ bending & dual-flip isomorphisms (or equivalently `conj(adjoint(T))`), matching `transpose(to_dense(T))`.
>   - `conj(T)`: conjugates entries of $M^{(c)}$ **without** swapping codomain $\leftrightarrow$ domain (and since SU(2) CGs & $Z^{(j)}$ are real, `to_dense(conj(T)) == conj(to_dense(T))` directly with unchanged `isdual`!).
> - **SVD & Entanglement Entropy:** For $T = U S V^\dagger$ over coupled sector $c$, dense singular values equal $\{\sigma_{c,k} \text{ repeated } d_c = 2c+1 \text{ times}\}$. Discarded weight is $\epsilon^2 = \sum_{(c,k)\text{ dropped}} d_c \sigma_{c,k}^2 = \|T - T_{\text{trunc}}\|_F^2$. Under `maxdim` (total dense states $\sum d_c m_c \le D_{\max}$), **multiplets are never split**; explicit `maxdim < d_c` policy: drop sectors whose $d_c$ exceeds remaining budget unless `keep_at_least_one_multiplet=true` is explicitly requested (in which case keep the single largest-weight multiplet and warn if $d_c > D_{\max}$). Entanglement entropy for normalized $\sum_{c,k} d_c p_{c,k} = 1$ ($p_{c,k} = \sigma_{c,k}^2 / \|T\|_F^2$) is $S_{\text{EE}} = -\sum_{c,k} d_c\, p_{c,k} \ln p_{c,k}$ (NOT $-(d_c p_{c,k})\ln(d_c p_{c,k})$).

### 3.1 Extensibility Scope: `SU(2)` vs. General Compact Groups (`SU(N ≥ 3)`)
- **`poc_su2_gpu/` is explicitly scoped to `SimpleFusion` self-dual real-CG compact groups (`SU(2)`).**
- Extending to general compact groups like `SU(N ≥ 3)` in production (`SUNRepresentations.jl` + `TensorKitSectors.jl`) requires four well-defined trait generalizations that do **not** break the arena/GEMM architecture:
  1. **Non-self-dual irreps:** `dual(a) != a` (e.g., $\mathbf{3} \ne \bar{\mathbf{3}}$ in $\mathrm{SU}(3)$), with dual metric $Z^{(a)}: V_a \to V_{\bar{a}}^*$.
  2. **Outer multiplicity (`GenericFusion`):** Fusion trees carry vertex multiplicity indices $\mu \in \{1, \dots, N^c_{ab}\}$. For fixed `(a,b,c,d,e,f)`, `Fsymbol` returns a rank-4 tensor indexed by $(\mu_1, \mu_2, \nu_1, \nu_2)$ (making the full $F^{abc}_d$ associator over `(e, f, μ₁, μ₂, ν₁, ν₂)` a **rank-6** object), and `Rsymbol(a,b,c)` becomes a matrix of shape $(N^c_{ab}, N^c_{ba})$.
  3. **Complex symbol values:** `F`, `R`, `A`, `B` can be complex ($R \ne R^{-1}$, $F^{-1} = F^\dagger$), so `fusionscalartype(I)` / `braidingscalartype(I)` promote arena element types when needed.
  4. **Same GPU execution layer:** Once Phase A's recoupling engine produces flat weighted block-GEMM waves, Phase B's aligned arena and grouped/batched CUDA kernels execute identically.

---

## 4. Arena Layout, Contraction Plan, and FFI Memory Ownership Contract

### 4.1 Canonical Arena Layout (Resolving `[BLOCKER-2]`)
To keep Milestone 0 completely unambiguous, `poc_su2_gpu/` adopts **one canonical layout**:
- **Per-`(c, f_1, f_2)` Aligned Block Arena (`SU2Tensor{T, A}`):**
  - Each nonzero fusion-tree pair $\beta = (c, f_1, f_2)$ owns a dense multiplicity block $M_\beta$ of shape `(m_cod..., m_dom...)` (matricized as `D_cod × D_dom` in column-major order) stored inside a single flat byte-backed arena (`arena::Vector{UInt8}` on CPU / `CuVector{UInt8}` on GPU, with typed views via `reinterpret` / typed `CuPtr{T}`).
  - **No false zero-copy `to_tensormap` claim in `poc_su2_gpu/`:** Because individual `(c, f_1, f_2)` blocks are padded to `align = lcm(req_align, sizeof(T))` byte boundaries (e.g., 128 B for `Float32`/`Float64`/`ComplexF32`/`ComplexF64`, 384 B for 24-byte `Dual{Float64,2}`), intra-sector slices are NOT tightly packed as a single `FusedGradedMatrix`. Interop with `GradedArrays.FusedGradedMatrix` / `TensorKit.TensorMap` uses explicit `pack_to_fused_matrix` / `unpack_from_fused_matrix` conversion (or, in production `GradedArrays.jl`, aligns only **sector starts** $M^{(c)}$ to 128 B while keeping intra-sector trees tightly packed for single-GEMM per sector).
  - **Tiny-block padding toggle (`min_align_bytes`):** Because padding a `1×1` `Float64` block (8 B) to 128 B causes **16×** memory bloat, the arena builder accepts `align_bytes::Int` (default `128` for `cuTENSOR`/GPU alignment verification, configurable to `sizeof(T)` for tiny CPU/cuBLAS-only blocks). Benchmark reports **always** log both *logical* compression (sum of active element bytes vs. dense tensor bytes) and *physical* compression (padded arena + `BlockMeta` + plan/table overhead vs. dense bytes).

### 4.2 Complete `WeightedBlockGemm` & Contraction Lowering Contract
Every binary SU(2) contraction lowers in two explicit stages:
- **Stage A (Symbolic Recoupling & Permutation):** Permutes/bends legs of $A$ and $B$ via exact $F$/$R$/$A$/$B$ tree transformations (handling arbitrary multi-leg contractions, non-adjacent legs, reversed contraction orders, and dual legs) so that contracted legs appear in matching canonical positions, emitting a flat, pointer-free `ContractionPlan`:
  - `output_blocks::Vector{BlockMeta}` (including any structurally allowed blocks with in-degree 0, which **must** be zero-initialized).
  - `waves::Vector{Vector{WeightedBlockGemm}}`, partitioned by greedy output-block edge coloring so **no two ops in the same wave write to the same `c_block_id`**.
  - **Complete `WeightedBlockGemm` struct (all fields mandatory):**
    ```julia
    struct WeightedBlockGemm{S<:Number}
        a_block_id::Int
        b_block_id::Int
        c_block_id::Int
        a_byte_offset::Int   # byte offset into A's arena (never a raw CuPtr!)
        b_byte_offset::Int   # byte offset into B's arena
        c_byte_offset::Int   # byte offset into C's arena
        transA::Char         # 'N', 'T', or 'C'
        transB::Char         # 'N', 'T', or 'C'
        M::Int               # rows of op(A) and C
        N::Int               # cols of op(B) and C
        K::Int               # inner contracted dimension
        lda::Int             # leading dim of A (>= max(1, transA=='N' ? M : K))
        ldb::Int             # leading dim of B (>= max(1, transB=='N' ? K : N))
        ldc::Int             # leading dim of C (>= max(1, M))
        alpha::S             # per-edge Wigner 6j/F/R/A/B recoupling weight
        beta::S              # STRICTLY zero(S) on first write to c_block_id, one(S) on subsequent waves
    end
    ```
  - **Runtime Aliasing & Zero-Init Invariants:**
    - `contract!(C, A, B, plan)` **forbids** `C === A`, `C === B`, or overlapping arena byte spans (`assert_non_aliasing(C, A, B)`).
    - Every output block with in-degree 0 is explicitly zero-filled (`fill_block_zero!`). Every wave enforces `beta == 0` on the first wave writing `c_block_id` and `beta == 1` on every subsequent wave (so `NaN`-poisoned output arenas never leak into results).

### 4.3 Handling Complex Per-Edge Recoupling Weights ($w_{\alpha\beta\gamma}$) on NVIDIA GPUs
Because `CUDA.CUBLAS.gemm_grouped_batched!` (`CUDA.jl` v6.6.0) currently supports **only real types** (`Float16`, `BFloat16`, `Float32`, `Float64`), while `CUDA.CUBLAS.gemm_batched!` and `cuTENSOR` `cutensorBlockSparseContract` accept **only one uniform scalar `alpha`/`beta`** per call:
- **Real (`Float32`, `Float64`):** Dispatch each conflict-free wave directly to `CUDA.CUBLAS.gemm_grouped_batched!` (CUDA ≥ 12.5) with per-group `alpha = [op.alpha for op in wave]` and `beta = [op.beta for op in wave]`.
- **Complex (`ComplexF32`, `ComplexF64`) — Two Exact, Non-Corrupting Paths:**
  1. **Primary (Canonical Post-Recoupled Path):** Absorb all real/complex recoupling weights $w_{\alpha\beta\gamma}$ during Stage A's fused permute+recouple pass (`KernelAbstractions` / `TensorKitGPUArraysExt` pattern) into the temporary recoupled input operands, so Stage B executes with uniform `alpha = 1` across shape-bucketed `CUDA.CUBLAS.gemm_batched!` or `cuTENSOR` v2.9 `cutensorBlockSparseContract`.
  2. **Direct Weighted DAG Path (when skipping Stage-A copy):** Since SU(2) recoupling weights $w_{\alpha\beta\gamma}$ are **real**, a complex matrix multiply $C = w \cdot A B + \beta C$ with $A = A_r + i A_i$, $B = B_r + i B_i$ decomposes cleanly into **4 real `CUDA.CUBLAS.gemm_grouped_batched!` calls** over planar `(Re, Im)` buffers (keeping full per-group `alpha = w` support with zero mutating copies of `A`/`B`), OR buckets by exact `(transA, transB, M, N, K, alpha, beta)` for `CUDA.CUBLAS.gemm_batched!`.

### 4.4 NVIDIA GPU Stack Boundary Matrix

| Workload Phase | Primary Backend | Optional / Secondary Backend | Explicit Anti-Patterns (Forbidden) |
|---|---|---|---|
| **1. Symbolic fusion-tree planning & sector matching** | **CPU (Julia)**, cached per signature | `cuTensorNet` (`cutensornetContractionOptimize`) *only* for outer multi-tensor topology ordering | GPU kernels, `cuTile.jl`, `cuTENSOR` |
| **2. Wigner 6j/9j/CG/F-symbol evaluation** | **CPU (Julia)** (`WignerSymbols.jl` / exact `BigInt` oracle, cached) | Compact device lookup table uploaded once per sector set | Computing 6j/CG per contraction on GPU |
| **3. Block packing, alignment & fused permute+recouple** | **`CUDA.jl` SIMT / `KernelAbstractions.jl`** (arbitrary shapes, native `ComplexF64`, absorbs $w_{\alpha\beta\gamma}$) | **`cuTile.jl` v1.2+** *(STRICTLY post-M1 optional experiment: CUDA 13 runtime+driver, Julia ≥ 1.11, SM ≥ 8.0, real/split-complex, power-of-2 shapes, disjoint buffers)* | `NDTensorscuTENSORExt` `to_zero_offset_cuarray`; per-view `cuTile` launches; shipping `cuTile` in M0 |
| **4. Large multiplicity blocks** ($d \gtrsim 64$) | **`cuTENSOR` v2.9** (v2 descriptor/plan API, `JIT_MODE_NONE` with explicit `NOT_SUPPORTED` fallback, pooled workspace) or **`CUDA.CUBLAS`** | `cutensorBlockSparseContract` (v2.8+ production) *only* for post-recoupled uniform-`alpha` identity-op contractions | `cuTile.jl` GEMM; uncached per-block plans with `JIT_MODE_DEFAULT` (1–8 s stalls) |
| **5. Small/heterogeneous block tail** ($d \lesssim 32$) | **Real:** wave-colored `CUDA.CUBLAS.gemm_grouped_batched!` (CUDA ≥ 12.5)<br>**Complex:** Stage-A weight-absorbed `CUDA.CUBLAS.gemm_batched!` / split-real grouped GEMM / `cutensorBlockSparseContract` | Post-M0 CUDA Graphs (only with frozen scratch arenas, fixed `cublasSetWorkspace`, zero allocs in capture) | Sequential host loop over blocks; passing `ComplexF64` to `gemm_grouped_batched!`; passing heterogeneous `alpha` into one `gemm_batched!` call |
| **6. Per-sector SVD / QR / Truncation** | Large: `CUDA.CUSOLVER` or untruncated `cuTensorNet.tensor_svd!`; Tiny: shape-bucketed `gesvdjBatched!` (with mandatory `d_info` check) or CPU LAPACK; Truncation: GPU $(2c+1)$-weighted `findtruncated` + **1 batched tiny D2H sync of kept ranks per bond** | Multi-stream `cuSOLVER` for medium blocks | Claiming "zero-sync" when CPU planner needs kept ranks; unbatched `cuSOLVER` on tiny blocks; ignoring `d_info` |
| **7. Outer multi-tensor slicing** | **`cuTensorNet` (`CuNetwork`)** for dense subnetworks / outer path oracle | Pairwise SU(2) engine executing optimizer tree | Feeding raw SU(2) tensors into `CuNetwork` |

### 4.5 Mandatory FFI Ownership, Alignment, Stream-Safety & Error-Checking Contract (M0–M1)
1. **Physical Pointer Alignment & Bounds Safety:**
   - Arena storage is byte-backed (`Vector{UInt8}` / `CuVector{UInt8}`); on CPU, aligned arenas use a 128-byte-aligned base allocation (`posix_memalign` via `ccall` or aligned offset slice from an over-allocated buffer) so **physical** alignment `(UInt(pointer(arena)) + block.byte_offset) % align == 0` holds—not merely relative `byte_offset % align == 0`!
   - Align every block to `align = lcm(req_align, sizeof(T))` where `req_align` is queried via `cutensorGetAlignmentRequirement` on GPU (default `128` on CPU).
   - Typed GPU block pointer helper: `block_ptr(arena::CuVector{UInt8}, offset::Int, ::Type{T}) = CuPtr{T}(UInt(pointer(arena)) + UInt(offset))` after asserting `(UInt(pointer(arena)) + offset) % align == 0` and `offset + nbytes <= sizeof(arena)`.
   - Zero-padding ownership: padding bytes are explicitly zeroed only if debugging/poisoning tests check them; all arena operations index strictly within `[offset, offset + nbytes)` (whole-arena norms/dot products are mathematically invalid anyway due to $d_c = 2c+1$ weights).
2. **GC Rooting, No Cached `CuPtr`s, and Stream-Safe Lifetimes:**
   - `ContractionPlan` stores **byte offsets only**—caching raw `CuPtr` values inside plans is strictly forbidden.
   - Wrap pointer-array construction, H2D staging buffers, device pointer arrays (`d_Aarray`, `d_Barray`, `d_Carray`), `parent_arena`s, and the FFI `ccall` inside `GC.@preserve arenaA arenaB arenaC d_Aarray d_Barray d_Carray h_stage`.
   - **M0 enforces strict single-stream execution** (all kernels + pointer uploads on the task's active stream, eliminating cross-stream `cuMemFreeAsync` use-after-free). Multi-stream M1+ requires explicit `CuEvent`-guarded deferred buffer retirement before `unsafe_free!` or pool return.
3. **`cuTENSOR` v2.9 Lifecycle & Fallbacks:**
   - Use exact v2 API: `cutensorCreateTensorDescriptor` (pointer-free, explicit `alignmentRequirement`) → `cutensorCreateContraction` → `cutensorCreatePlanPreference` → `cutensorEstimateWorkspaceSize` → `cutensorCreatePlan` → `cutensorContract` (passing an externally pooled per-stream scratch `CuVector{UInt8}`).
   - Default to `CUTENSOR_JIT_MODE_NONE`; if `cutensorCreatePlan` returns `CUTENSOR_STATUS_NOT_SUPPORTED`, fall back cleanly to `CUDA.CUBLAS` GEMM (or opt-in `CUTENSOR_JIT_MODE_DEFAULT` only when a disk kernel cache path is configured).
   - Never call `cutensorHandleResizePlanCache` on a borrowed/shared `cuTENSOR.handle()`; resize (with an explicit entry cap, e.g., `1024`) only on a dedicated owned handle.
4. **Finalizers, Status Checks & Synchronization:**
   - Prefer `CUDA.jl`'s public wrappers and scoped `do`-block resource managers (`unsafe_destroy!` at scope exit). Any custom deferred finalizer must check `CuContext` liveness (handling `CUDA.device_reset!` / teardown cleanly) and pin exact `CUDA` `[compat]` if touching internal hooks—never call blocking `cudaFree`/`cutensorDestroy*` directly in a raw GC finalizer.
   - Check every `cublasStatus_t`, `cutensorStatus_t`, `cusolverStatus_t`, and `cudaError_t` return code (throw on non-success), validate `d_info == 0` on `gesvdjBatched!` (falling back to QR/CPU on non-convergence), and call `CUDA.synchronize(stream)` before host readback or wall-clock timing.
5. **CUDA Graphs & Deferred M1–M2 Distributed Constraints:**
   - `CUDA.@captured` is **deferred out of M0** (M1 requires fixed pre-allocated scratch arenas for pointer stability, pre-allocated `cublasSetWorkspace`, zero allocations/plan-creation inside capture, and explicit graph invalidation on tensor reallocation).
   - **Deferred M1–M2 rules (not in M0):** 1-process-per-GPU (`CUDA.device!(rank_loc)`), dual streams (`s_comp`, `s_comm`) with `CuEvent` handoff; rank 0 broadcasts **only kept-sector rank/threshold metadata** after SVD (never full $U, S, V^\dagger$); `MPI.jl` requires BOTH pre-send `CUDA.synchronize(stream)` AND post-transfer `MPI.Wait`/`Waitall` before reusing/freeing buffers; `NCCL.group()` `Send`/`Recv!` skips zero-byte peers cleanly and verifies stream/device ownership; `cuTensorNet` v2.14+ distributed SVD/QR applies strictly to individual oversized dense multiplicity blocks $M^{(c)}$ (untruncated, followed by global $(2c+1)$-weighted truncation).

### 4.6 `cuTile.jl` Quarantine Policy (Resolving `[BLOCKER-4]`)
- **`cuTile.jl` is completely removed from Milestone 0 (`poc_su2_gpu/`).** Zero `cuTile` code, stubs, or dependencies exist in `poc_su2_gpu/`.
- Post-M1 experimental evaluation of `cuTile.jl` on real hardware must pass **all** of these activation guards:
  `VERSION >= v"1.11"` ∧ `CUDA.functional()` ∧ `CUDA.capability(dev) >= v"8.0"` ∧ `CUDA.driver_version() >= v"13.0"` ∧ `CUDA.runtime_version() >= v"13.0"` ∧ `!(T <: Complex)` ∧ power-of-2 tile shapes ∧ disjoint base buffers.

---

## 5. Phased Roadmap & Revised PoC Cut-Line (`poc_su2_gpu/`)

### 5.1 Milestone Progression
- **Milestone 0 — Lightweight Isolated PoC (`poc_su2_gpu/`, THIS RFC):** Proves exact SU(2) algebra & `TensorKit` v0.17 convention parity, multi-channel rank-2/3/4/5 fusion-tree recoupling/braiding/bending/partial-trace, `(2c+1)`-weighted SVD, physically 128B-aligned byte-backed arenas, multi-wave `WeightedBlockGemm` execution, CPU + `MockGPUBackend` contract verification, and an opt-in `CUDABackend` extension (explicitly flagged unverified on real GPU hardware until run with `--backend=cuda` under `compute-sanitizer --tool memcheck`). Zero edits to core ITensor libraries.
- **Milestone 1 — Intra-Node Multi-GPU (NVLink/NVSwitch):** Real SM ≥ 8.0 + CUDA ≥ 12.5 GPU bring-up, `compute-sanitizer` CI gate, 3-tier skewed partitioning (Split-K / LPT / coalesced waves), dual-stream `NCCL.jl` overlap, and `nsys`/`ncu` roofline benchmarks.
- **Milestone 2 — Inter-Node HPC Scaling & Post-M1 `cuTile.jl` Experiment:** Hierarchical MPI+NCCL (`SU2CommBackend` handling `local_toolkit=true`), optional `cuTensorNet` v2.14+ per-block distributed SVD, and strictly gated `cuTile.jl` micro-kernel benchmarking on CUDA 13 hardware.

### 5.2 Concrete PoC Cut-Line (`poc_su2_gpu/`)

#### What IS in `poc_su2_gpu/`
1. **`poc_su2_gpu/Project.toml` & `src/PoCSU2GPU.jl`:**
   - Pure Julia 1.11 stdlib core (`LinearAlgebra`, `Printf`, `Random`, `Test`) with `[weakdeps]` / `[extensions]` hooks for `CUDA` (`PoCSU2GPUCUDAExt`) and documented `[compat]`.
2. **`src/su2_algebra.jl` (Stdlib Reference Oracle Pinned Verbatim to `TensorKitSectors.jl`):**
   - `SU2Irrep(two_j::Int)` (with `two_j >= 0` & overflow checks), `dim`, `fs_phase` (`iseven(two_j) ? 1 : -1`), `twist` (`+1`).
   - Exact `BigInt`-rational-squared `cg_coeff` and `wigner6j` (`sign * sqrt(Float64(r))`—safe past $j = 60$), plus `fsymbol`, `rsymbol`, `asymbol`, `bsymbol`, `z_metric`, and host-side memoization cache.
3. **`src/su2_tensor.jl` (Arbitrary-Rank Fusion-Tree Tensor & Physically 128B-Aligned Byte Arena):**
   - `SU2Space` (supporting empty spaces, `m_j = 0`, `isdual::Bool`), `FusionTree` (left-associated trees of arbitrary rank 0..5+), `AlignedArena{T}` backed by physically 128B-aligned byte buffer (`posix_memalign` / over-allocated aligned slice) with configurable `align_bytes` (`lcm(req_align, sizeof(T))`).
   - `SU2Tensor{T}` supporting `to_dense`, `norm`, `dot`, `adjoint`, `transpose`, `conj`, `tr`, `partial_trace`, `permute_and_bend` (general $F$/$R$/$A$/$B$ tree transformations including rank-4/5 braids and non-adjacent swaps), and CPU reference `(2c+1)`-weighted `su2_svd` (with deterministic truncation, no-multiplet-splitting, `maxdim < d_c` policy, and entanglement entropy).
4. **`src/contraction.jl` (Wave-Colored `WeightedBlockGemm` Planner & Multi-Leg Contraction):**
   - Full `WeightedBlockGemm` struct (`transA`, `transB`, `M`, `N`, `K`, `lda`, `ldb`, `ldc`, byte offsets, `alpha`, `beta`), conflict-free wave coloring (`beta = 0` on first write, `beta = 1` thereafter), in-degree-0 zero-fill, strict non-aliasing check, and general multi-leg contraction lowering (including simultaneous 2+ leg contractions and rank-0 scalar contractions).
5. **`src/backends.jl` & `ext/PoCSU2GPUCUDAExt.jl`:**
   - `CPUBackend`: Real BLAS/Julia execution over the physically aligned arena.
   - `MockGPUBackend`: CPU contract verifier that enforces every GPU invariant on this CPU-only VM—physical pointer alignment `(UInt(ptr) + offset) % align == 0`, strict arena bounds, non-aliasing, zero cached raw pointers, `NaN`-poisoned wave execution, real grouped-GEMM batching, and complex Stage-A weight-absorbed uniform-`alpha` / 4-real-split grouped GEMM lowering.
   - `CUDABackend` (`ext/PoCSU2GPUCUDAExt.jl`): Clean, minimal `CUDA.CUBLAS` / `cuTENSOR` v2.9 adapter scaffold. Requesting `--backend=cuda` without a functional NVIDIA GPU **throws a hard error**; CPU fallback requires explicit `--allow-cpu-fallback`. Marked **UNVERIFIED ON GPU HARDWARE** in `README.md` until executed on real SM ≥ 8.0 + CUDA ≥ 12.5 hardware under `compute-sanitizer --tool memcheck`.
   - **Zero `cuTile.jl` code in `poc_su2_gpu/`.**
6. **`scripts/verify_poc.jl` & Honest `poc_su2_gpu/README.md`:**
   - Runs all 16 verification gates (§6), logs warmup + min/median CPU timing (explicitly labeled non-predictive of GPU roofline), and reports BOTH logical and physical (128B-padded + metadata) memory ratios.
   - `README.md` explicitly separates: (a) Executed & Verified on CPU, (b) Contract-Verified via `MockGPUBackend`, (c) Implemented but Unverified on Real GPU Hardware (`ext/PoCSU2GPUCUDAExt.jl`), and (d) Deferred to Milestones 1–2 (`cuTile.jl`, multi-GPU NVLink, `NCCL`/`MPI`, `cuTensorNet`).

#### What Is EXPLICITLY DEFERRED from `poc_su2_gpu/`
- Any edit to `ITensors.jl`, `NDTensors.jl`, `ITensorBase.jl`, or `GradedArrays.jl`.
- `cuTile.jl` (quarantined to post-M1 CUDA 13 experiment).
- CUDA Graph capture (`CUDA.@captured`), multi-stream overlap, NVLink multi-GPU, `NCCL.jl`, `MPI.jl`, `cuTensorNet` slicing/distributed SVD.
- `SU(N ≥ 3)` outer-multiplicity CGTs, fermionic `OpSum`/MPO compilers, and AD rules (`Enzyme`/`Mooncake`).

---

## 6. Verification & Equivalence Test Matrix (16-Gate PoC Pass Criteria)

All tests use deterministic fixed `MersenneTwister` seeds and compare against exact dense `Array` references (`Float64`/`ComplexF64` tol `1e-12`; `Float32`/`ComplexF32` tol `1e-5` unless noted).

| Gate | Exact Invariant / Edge Cases Tested | Tolerance / Criterion |
|---|---|---|
| **G1: Direct Dense-CG Verification of `F`, `R`, `A`, `B`, `Z`** | Verify `F`, `R`, `A`, `B`, `Z` directly against explicit Condon–Shortley CG contractions across all $a,b,c,d \le 2$ (including asymmetric $(e,f)$ case $(1/2, 1, 3/2, 2)$ and $(1/2, 1/2, 1, 1)$ where $(-1)^{a+b+c+d} = -1$). Verify `F^\dagger F = I`, all **24 tetrahedral `6j` symmetries**, **Biedenharn–Elliott pentagon**, **Hexagon identity** (coupling `F` & `R`), $j = 10$ orthogonality, and **$j = 60$ overflow guard** (no `NaN`/`Inf`). | `< 1e-13` |
| **G2: `TensorKit.jl` v0.17 Convention Parity** | Verify exact formula match with `TensorKitSectors.jl` (`542d1eedb185`) hardcoded reference values for `F`, `R`, `A`, `B`, `Z`, `fusiontensor` (plus optional live cross-check script when `TensorKit.jl`/`WignerSymbols.jl` are installed). | `< 1e-14` |
| **G3: Empty, Zero-Dim & Disallowed Sectors** | `SU2Space` with `m_j = 0`, empty `SU2Space`, disallowed triples `(1/2,1/2)->2`, `(1/2,1/2)->1/2`, zero-overlap contractions producing 0-byte arenas (`norm == 0.0`, no `NaN`, `lda = max(1, m)`). | Exact (`0.0`) |
| **G4: Rectangular Prime Non-Unitary Fixtures & Dense Embedding** | Asymmetric prime multiplicities ($m_0 = 7, m_{1/2} = 3, m_1 = 5, m_{3/2} = 2$), random non-symmetric/non-unitary blocks (`Float64`, `Float32`, `ComplexF64`, `ComplexF32`): verify `norm(T)` (via `isapprox`, not `norm^2`), zero tensor `T == 0`, and `dot(A, B)` ($A \ne B$, sesquilinear `dot(A,B) == conj(dot(B,A))`) against `to_dense`. | `1e-12` (64b) / `1e-5` (32b) |
| **G5: Standalone Rank-4 & Rank-5 Permutations & Non-Adjacent Braids** | Rank-4 and rank-5 tensors (2+ internal fusion indices) under arbitrary permutations including non-adjacent swaps ($F^{-1} R F$) vs. dense `permutedims(to_dense(T), perm)`. | `< 1e-12` |
| **G6: Dual-to-Dual, Frobenius–Schur Double-Bend vs. Zigzag, Twist & Integer $Z^{(1)}$** | (a) Dual-to-dual contraction (both legs `isdual=true`); (b) same-side double-bend giving $\nu_j = -1$ for $j \in \{1/2, 3/2, 5/2\}$ vs. opposite-side zigzag (snake) giving $+\mathrm{id}$; (c) bosonic twist $\theta_j = \nu_j R^{j,j}_0 = +1$; (d) integer dual metric $Z^{(1)} = \mathrm{antidiag}(+1,-1,+1) \ne I_3$. | `< 1e-13` |
| **G7: `ComplexF64` `adjoint`, `transpose`, `conj`** | Genuinely complex phases: verify `to_dense(adjoint(T)) ≈ to_dense(T)'`, `to_dense(transpose(T)) ≈ transpose(to_dense(T))`, `to_dense(conj(T)) ≈ conj(to_dense(T))`, and `(A * B)' ≈ B' * A'`. | `< 1e-12` |
| **G8: Canonical Block-Diagonal Contraction** | Rank-2 and rank-3 matched `(codomain ← domain)` contractions across `Float64`, `Float32`, `ComplexF64`, `ComplexF32` vs. dense matrix multiplication. | `1e-12` (64b) / `1e-5` (32b) |
| **G9: Non-Trivial $F$-Recoupled & Rank-4 × Rank-4 Contractions** | Rank-3 × Rank-3 → Rank-4 (including four $j = 1/2$ legs with $j_{\text{int}} \in \{0, 1\}$ and mixed $j = 1/2, 1, 3/2$) and Rank-4 × Rank-4 → Rank-4 contractions vs. exact dense contractions. | `< 1e-12` |
| **G10: Simultaneous 2+ Leg Contraction** | Non-adjacent and reversed-order 2-leg contractions (e.g., `A[i, c1, j, c2] * B[c2, k, c1, l]`) requiring braiding + $F$-recoupling + internal channel sum vs. dense contraction. | `< 1e-12` |
| **G11: Full Scalar Rank-0, Rank-1 Schur, Trace & Partial Trace** | Rank-0 scalar contraction ($d_c$ weight), rank-1 Schur check (empty when $j > 0$), full trace ($d_c$), and partial trace ($d_c / d_a$, dual & non-dual legs) vs. dense references. | `< 1e-12` |
| **G12: Contraction Associativity (Paired with Dense Reference)** | `((A * B) * C) ≈ (A * (B * C)) ≈ dense(A * B * C)` on a 3-tensor SU(2) chain (paired with dense reference so global phase errors cannot hide). | `< 1e-12` |
| **G13: Runtime `>= 3`-Wave `beta=0/1` on `NaN`-Poisoned Arena & Aliasing Rejection** | Construct a contraction with $\ge 3$ waves hitting the same output block $\gamma$ PLUS an in-degree-0 output block; pre-fill the **entire output arena (and padding)** with `NaN`; verify exact dense agreement (`!any(isnan, ...)`). Also verify `contract!(A, A, B, plan)` throws an aliasing error. | Exact / `< 1e-12` |
| **G14: Physical Pointer Alignment, Bounds & Edge Conservation** | Assert `(UInt(pointer(arena)) + block.byte_offset) % align == 0` (physical pointer, not just offset!), `byte_offset + bytes <= sizeof(arena)`, non-overlapping spans, rejection of misaligned `SubArray` views, and exact edge-multiset equality between DAG and flattened waves. | Exact (`==`) |
| **G15: `(2c+1)`-Weighted SVD, Degenerate Spectra & Entanglement Entropy** | Verify dense singular-value multiset parity (`svd(to_dense(T))` == $\{\sigma_{c,k}$ repeated $2c+1$ times$\}$), within-sector & cross-sector degenerate singular values, no-multiplet-splitting under `maxdim`, `maxdim < d_c` policy, discarded weight $\sum d_c \sigma^2 \approx \|T - T_{\text{trunc}}\|_F^2$, and entropy $-\sum d_c p_c \ln p_c$ vs. dense SVD. | `< 1e-12` |
| **G16: Backend Contract (`MockGPUBackend`) & Opt-In Fallback Gate** | Run contraction suite through `MockGPUBackend` (verifying real grouped GEMM + complex weight-absorbed/4-real-split lowering, pointer materialization, and alignment). Verify `--backend=cuda` throws a hard error without GPU, and succeeds with CPU fallback *only* when `--allow-cpu-fallback` is explicitly passed. | Exact |

---

## Appendix A: External Review Blocker & Major Resolution Log

| Review Finding | Resolution in RFC v2 |
|---|---|
| **`[BLOCKER-1]`** Wrong `A`/`B` formulas, missing closed-form `F`/`R`/`Z`/dual/partial-trace/`ComplexF64` rules | Added complete verified **Conventions Box (§3)** pinned verbatim to `TensorKitSectors.jl` (`542d1eedb185`), numerically verified to `< 1e-15` against Condon–Shortley CGs (`A = (-1)^(b-a-c)`, `B = (-1)^(a+b-c)`, `Z^{(a)}_{m,-m} = (-1)^(a-m)`, `F = (-1)^(a+b+c+d) sqrt(d_e d_f) 6j{a b e; c d f}`, `theta_j = +1` vs `nu_j = (-1)^(2j)`, rank-0/trace/partial-trace, `adjoint`/`transpose`/`conj`). |
| **`[BLOCKER-2]`** Arena layout contradiction (`FusedGradedMatrix` vs per-tree 128B), incomplete `WeightedBlockGemm`, complex per-edge weight bug | Committed unambiguously to per-`(c, f_1, f_2)` byte-backed aligned arena in M0 (§4.1, dropping false zero-copy `to_tensormap` claim), specified all 16 `WeightedBlockGemm` fields including `transA`/`transB`/`lda`/`ldb`/`ldc`/`beta` + in-degree-0 zero-fill (§4.2), and specified exact complex lowering via Stage-A weight absorption or 4-real-split `gemm_grouped_batched!` (§4.3). |
| **`[BLOCKER-3]`** Physical vs relative alignment, `GC.@preserve` gaps, `cuTENSOR` v1/v2 confusion, CUDA Graphs, `CUDA.CUBLAS` naming, CUDA 12.0 mismatch | Rewrote §4.5 with physical pointer alignment (`lcm(req_align, sizeof(T))`, `posix_memalign` on CPU, `cutensorGetAlignmentRequirement` on GPU), full buffer rooting + ban on cached `CuPtr`s + M0 single-stream rule, exact `cuTENSOR` v2.9 lifecycle + `NOT_SUPPORTED` fallback, deferred `CUDA.@captured` to M1, added status/`d_info`/sync checks, fixed `CUDA.CUBLAS` naming, `[weakdeps]`/`[compat]`, and updated grouped-GEMM minimum to **CUDA ≥ 12.5** (§1.1). |
| **`[BLOCKER-4]`** `cuTile.jl` quarantine breach, buggy driver predicate, uncompilable GPU stubs + silent fallback | Removed `cuTile.jl` completely from `poc_su2_gpu/` (§4.6, §5.2) with corrected post-M1 activation predicate; added CPU `MockGPUBackend` contract verifier, isolated `ext/PoCSU2GPUCUDAExt.jl` (honestly marked unverified on hardware), and made CPU fallback strictly opt-in (`--allow-cpu-fallback`). |
| **`[BLOCKER-5]`** 12 missing equivalence tests & edge cases | Expanded §6 into a **16-gate test matrix (G1–G16)** covering every single missing invariant, edge case, `NaN`-poisoned ≥3-wave runtime test, rank-4/5 braids, 2+ leg contractions, partial trace, `(2c+1)`-weighted SVD, and physical pointer alignment. |
| **`[MAJOR-1..7]` & `[MINOR-1..9]`** | Classified PoC math as a temporary stdlib oracle locked to `TensorKit` v0.17 (`[MAJOR-1]`); fixed rational-squared `Float64(r)` overflow at $j \ge 57$ (`[MAJOR-2]`); clarified `SU(N)` rank-6/non-self-dual/complex scope (`[MAJOR-3]`); replaced "zero-sync" with honest 1-batched-D2H-sync + `gesvdjBatched!`/`tensor_svd!` rules (`[MAJOR-4]`); moved & fixed M1–M2 distributed/AD rules (`[MAJOR-5]`); added logical vs. physical compression reporting + warmup/median timing (`[MAJOR-6]`); pinned Julia 1.11.2 bootstrap & `[compat]` (`[MAJOR-7]`); resolved all 9 `[MINOR]` items inline. |
