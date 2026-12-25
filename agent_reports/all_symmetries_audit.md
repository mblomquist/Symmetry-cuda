# Comprehensive Technical Audit of Tensor-Network Symmetry Classes for ITensor / TensorKit / QSpace / NVIDIA GPUs / MPI

**Role:** `all_symmetries_scout`  
**Date:** 2026-12-25  
**Workspace:** `/home/antigravity/mblomquist/Symmetry-cuda`  
**Scope:** Empirically grounded audit of every standard symmetry class used in tensor networks, DMRG, condensed matter, quantum chemistry, and lattice gauge theory — verified directly against upstream `QuantumKitHub/TensorKitSectors.jl`, `QuantumKitHub/SUNRepresentations.jl`, `ITensor/GradedArrays.jl`, `block-hczhai/block2-preview`, `tenpy/tenpy`, `tenpy/lasyten`, `QSpace v4` (SciPost Phys. Codebases 40, 2024), `NVIDIA cuTENSOR v2.9` / `cuBLAS` / `cuSOLVER`, and the local `Symmetry-cuda` codebase (`symmetries_gpu`, `poc_su2_gpu`, `dmrg_su2_gpu`).

---

## Executive Summary & Cross-Ecosystem Verification Map

Every tensor-network symmetry class is fully characterized by six algebraic traits — directly mirrored in `QuantumKitHub/TensorKitSectors.jl` (`src/sectors.jl`) and `symmetries_gpu/src/sector_interface.jl`:

1. **`FusionStyle`**: `UniqueFusion` (Abelian: single output $c$, $N^c_{ab} \in \{0,1\}$), `SimpleFusion` (multiplicity-free non-Abelian/anyon: multiple $c$, $N^c_{ab} \in \{0,1\}$), or `GenericFusion` (outer multiplicity: $N^c_{ab} \in \mathbb{Z}_{\ge 0}$, rank-4 $F$-symbols, matrix $R/A/B$-symbols).
2. **`BraidingStyle`**: `Bosonic` ($R^{ab}_c R^{ba}_c = I$, $\theta_a = +1$), `Fermionic` (symmetric braiding with $\theta_a = (-1)^{p_a}$, parity sign $(-1)^{p_a p_b}$), `Anyonic` ($R^{ab}_c R^{ba}_c \ne I$, general complex phases/twists), or `NoBraiding` (planar-only fusion categories such as `TambaraYamagami{N,K}`, `ZNElement`, `PlanarTrivial`).
3. **`UnitStyle`**: `SimpleUnit` (standard fusion categories with a single unit $\mathbb{1}$) vs. `GenericUnit` (multifusion categories, e.g. `IsingBimodule` in `TensorKitSectors.jl/src/multifusion.jl`).
4. **Dual / Self-Duality & Frobenius–Schur Phase**: $\bar{a} = \text{dual}(a)$ (non-self-dual for $\mathbb{Z}_{N \ge 3}$, $\mathrm{U}(1)$, $\mathrm{SU}(N \ge 3)$, $A_4$'s $1'/1''$; self-dual for $\mathbb{Z}_2$, $\mathrm{SU}(2)$, $\mathrm{O}(2)$, $D_N$, `Fib`, `Ising`) and $\kappa_a = \text{sign}(F^{a \bar{a} a}_a(\mathbb{1}, \mathbb{1}))$, with Frobenius–Schur indicator $\nu_a = \delta_{a,\bar{a}}\kappa_a \in \{+1, 0, -1\}$.
5. **Scalar Type (`sectorscalartype` / `symbol_eltype`)**: `Int`/`Float64` (real $F$ and $R$ symbols) vs. `ComplexF64` (complex $R$ in `FibonacciAnyon`/`IsingAnyon`, complex $F$ in `TambaraYamagami{N,K}` and `HeisenbergIrrep{N}`, 3-cocycles in `ZNElement`, or complex Hamiltonians/TEBD/TDVP).
6. **Dense Embedding (`has_dense_cg` / `fusiontensor`)**: `true` for all group representations (and parity-graded super-spaces up to categorical sign warnings) vs. `false` for non-invertible topological categories (`FibonacciAnyon`, `IsingAnyon`, `TambaraYamagami`).

### Verified Upstream Ecosystem Support Matrix

| Symmetry Class | `QuantumKitHub/TensorKitSectors.jl` | `QuantumKitHub/SUNRepresentations.jl` | `ITensor/GradedArrays.jl` | `QSpace v4` (Apache-2.0) | `block2` (LGPL/GPL-3.0) | `TeNPy v1` / `LASyTen` |
|---|---|---|---|---|---|---|
| **Trivial** | `Trivial` (`src/trivial.jl`) | via TKS | `Trivial` (`src/sector.jl`) | Empty sym | `NOPG`/no-sym | `ChargeInfo([])` / `no_symmetry` |
| **Abelian $\mathbb{Z}_N$, $\mathrm{U}(1)$** | `ZNIrrep{N}`, `LargeZNIrrep{N}`, `U1Irrep` (`src/irreps/{zn,u1}irrep.jl`) | via TKS | `Z{N}`, `Z2`, `U1` (`src/sector.jl`) | `Z_n`, `U(1)` (`A` abelian) | `SAnySymmTypes::{U1, ZN, LZ}` | `ChargeInfo(mod)` / `zn`, `u1` |
| **Fermionic ($\mathbb{Z}_2^f$, $\mathrm{U}(1)_f$, $\mathrm{SU}(2)_f$)** | `FermionParity` (`fℤ₂`), `FermionNumber` (`fU₁`), `FermionSpin` (`fSU₂`) (`src/fermions.jl`) | via `⊠` | `fZ2`, `fU1`, `fSU2` (`src/sector.jl`, `src/fermionic.jl`) | Fermionic signs via parity $Z$-operators (`getLocalSpace`) | `U1Fermi`, `SU2Fermi`, `ZNFermi`, `SGF`, `SZ`, `SU2` | Jordan-Wigner in v1 / `fermion_parity`, `fermion_number` in LASyTen |
| **Multiplicity-Free Non-Abelian ($\mathrm{SU}(2)$, $\mathrm{O}(2)$, $\mathrm{SO}(4)$)** | `SU2Irrep`, `CU1Irrep` (`O(2)`), `SU2Irrep ⊠ SU2Irrep` (subset for $\mathrm{SO}(4)$) | `SUNIrrep{2,1}` | `SU2`, `CU1`, `SU2 × SU2` | `SU(2)`, `SO(4)` ($D_2$) | `SU2Short/Long`, `SAnyT::init_su2` (supports $SU(2)\times SU(2)$ / $SO(4)$) | No in v1 / `su2` in LASyTen |
| **Finite & Molecular Point Groups ($D_N, S_3, S_4, A_4, D_{2h}, C_{2v}$)** | `DNIrrep{N}` (`D3Irrep`=$S_3$, `D4Irrep`), `A4Irrep` (`GenericFusion`!), `HeisenbergIrrep{N}`; $D_{2h} = \mathbb{Z}_2^3$, $C_{2v} = \mathbb{Z}_2^2$ | — | via `TensorKitSector(...)` & `Z2 × Z2 × Z2` | Abelian $\mathbb{Z}_2^k$ subgroups | `PointGroup` (`PGTypes::{C1, C2, CI, CS, D2, C2V, C2H, D2H}`) via XOR (`src/core/point_group.hpp`) | $\mathbb{Z}_2^k$ in v1 / via `zn` in LASyTen |
| **Higher-Rank Lie Groups ($\mathrm{SU}(N\ge 3)$, $\mathrm{SO}(N)$, $\mathrm{Sp}(2N)$, $G_2$)** | Interface ready (`GenericFusion`), delegates `SU(N)` | `SUNIrrep{N, N-1}` (`SU3Irrep`, `SU4Irrep`, `SU5Irrep`), `src/sector.jl`, `src/clebschgordan.jl` | `SU{N, M}` via `ext/GradedArraysSUNRepresentationsExt` | All classical semisimple $A_n$ (`SU(n)`), $B_n$ (`SO(2n+1)`), $C_n$ (`Sp(2n)`), $D_n$ (`SO(2n)`) in `RC_STORE` | Not supported (except `SU(2)` products) | No in v1 / `sun` (`Layout="packed_v1"` HDF5) in LASyTen |
| **Composite Direct Products ($\boxtimes$)** | `ProductSector{T}`, `NamedSector{T}` (`src/product.jl`, `src/named.jl`) | Arbitrary `⊠` | `TupleSectorProduct`, `NamedSectorProduct` (`src/sectorproduct.jl`) | Arbitrary combinations of $Z_n, U(1), A_n, B_n, C_n, D_n$ | `SAnyT<L>` (up to $L=6$ factors, `src/core/symmetry.hpp`) | Multi-charge `ChargeInfo` / `Symmetry` product in LASyTen |
| **Topological / Non-Invertible (`Fib`, `Ising`, `TY`, `Rep(G)`)** | `FibonacciAnyon`, `IsingAnyon`, `TambaraYamagami{N,K}`, `PlanarTrivial`, `ZNElement`, `IsingBimodule`, `TimeReversed{I}` | — | via `TensorKitSector(c)` wrapper | No (Lie-group CGT only) | No | No in v1 / `fibonacci`, `ising`, `su2_k`, `su3_3`, `zn_anyon`, `quantum_double_zn`, `toric_code` in LASyTen |

---

## 1. Trivial Symmetry (`Trivial`) — Dense Baseline

### Algebraic & Upstream Specification
- **Upstream Implementations:**
  - `TensorKitSectors.jl/src/trivial.jl`: `struct Trivial <: Sector end`, `FusionStyle = UniqueFusion()`, `BraidingStyle = Bosonic()`, `dim = 1`, `Nsymbol = true`, `Fsymbol = 1`, `Rsymbol = 1`, `sectorscalartype = Int`, `fusiontensor = fill(1, (1,1,1,1))`.
  - `GradedArrays.jl/src/sector.jl`: `struct Trivial <: Sector end` — explicitly distinct from `U1(0)` or `SU2(0)` (it is the identity of `sectorproduct`, so `Trivial ⊠ S == S`).
  - `LASyTen`: `factors/no_symmetry.rst` (`NoSymmetryBackend`).
- **Physics Use Cases:** Symmetry-broken ground states (e.g., arbitrary transverse+longitudinal magnetic fields), generic quantum circuits, dense benchmark baselines, and dense reference validation (`to_dense`).

### GPU & Multi-GPU Execution Characteristics
- **Memory & FLOPs:** Zero block fragmentation ($N_b = 1$), maximum arithmetic intensity, full dense $\chi_{\text{dense}}^3$ scaling.
- **Kernel Dispatch:** Single dense `cuTENSOR` (`cutensorContract`) or `cuBLAS` (`gemm!`) call; trivially eligible for `cutensorBlockSparseContract` with 1 block (though plain `cutensorContract` / `cuBLAS.gemm!` has lower descriptor overhead).
- **MPI / Multi-GPU:** Zero structural metadata sync; Stoudenmire–White boundary exchange sends dense $O(d \chi^2)$ site tensors and $O(w \chi^2)$ environments.

---

## 2. Abelian Discrete ($\mathbb{Z}_N$: $\mathbb{Z}_2, \mathbb{Z}_3, \mathbb{Z}_4, \dots$) & Continuous ($\mathrm{U}(1)$)

### Algebraic & Upstream Specification
- **Traits:** `FusionStyle = UniqueFusion()`, `BraidingStyle = Bosonic()`, `dim(q) = 1`, `Fsymbol = 1` (when admissible), `Rsymbol = 1`, `Asymbol = Bsymbol = 1`, `frobenius_schur_phase = +1`, `has_dense_cg = true`.
- **Discrete Cyclic Groups $\mathbb{Z}_N$:**
  - `TensorKitSectors.jl/src/irreps/znirrep.jl`: `ZNIrrep{N}` (stores `n::UInt8` for $N \le \text{SMALL\_ZN\_CUTOFF}$, with `Z2Irrep`, `Z3Irrep`, `Z4Irrep` aliases, `IteratorSize = HasLength()`) and `LargeZNIrrep{N}` (stores `n::UInt`, `IteratorSize = SizeUnknown()`).
  - **Non-Self-Duality:** $\bar{q} = (-q) \bmod N$, implemented unsigned-safely as `dual(c) = typeof(c)(N - c.n)`. Only $q = 0$ (and $q = N/2$ for even $N$) are self-dual; for $\mathbb{Z}_3$, $\bar{1} = 2 \ne 1$.
  - **Fusion:** $q_1 \otimes q_2 = (q_1 + q_2) \bmod N$.
  - `GradedArrays.jl/src/sector.jl`: `Z{N}` (`n::Int8`, $1 \le N \le 128$), `const Z2 = Z{2}`.
  - `TeNPy` (`tenpy/linalg/charges.py`): `ChargeInfo(mod=[N])` stores charges in `np.int64` with `mod > 1` denoting $\mathbb{Z}_N$.
- **Continuous $\mathrm{U}(1)$:**
  - `TensorKitSectors.jl/src/irreps/u1irrep.jl`: `U1Irrep(charge::HalfInt)` (uses `HalfIntegers.jl` to represent both integer particle numbers $N$ and half-integer $S^z$ eigenvalues of spin-$1/2$ chains!).
  - **Non-Self-Duality:** $\bar{q} = -q$ (`dual(c) = U1Irrep(-charge(c))`). Only $q = 0$ is self-dual.
  - **Fusion:** $q_1 \otimes q_2 = q_1 + q_2$.
  - `TeNPy`: `ChargeInfo(mod=[1])` (`mod == 1` denotes $\mathrm{U}(1)$).
  - `ITensor/ITensors.jl` legacy `QN`: `SVector{4, QNVal}` with integer charge and optional modulus $m$ (`m == 0` for $\mathbb{Z} / \mathrm{U}(1)$, `m > 1` for $\mathbb{Z}_m$).
- **Physics Use Cases:**
  - $\mathbb{Z}_2$: Transverse-field Ising model (TFIM), $\mathbb{Z}_2$ lattice gauge theory, toric code / surface code parity, boson parity in pairing Hamiltonians.
  - $\mathbb{Z}_3, \mathbb{Z}_4, \mathbb{Z}_N$: $N$-state Potts and clock models (e.g., 3-state Potts, 5-state complex CFT Potts), parafermion chains, $\mathbb{Z}_N$ lattice gauge theories.
  - $\mathrm{U}(1)$: XXZ spin chains ($S^z$ conservation), Bose–Hubbard model ($N$ conservation), spin-polarized fermions, U(1) quantum link models / Schwinger model (1+1D QED).

### GPU Skew & `cuTENSOR` `cutensorBlockSparseContract` Fit
- **Block-Size Skew on NVIDIA GPUs:**
  - **$\mathbb{Z}_2$ / $\mathbb{Z}_3$:** Very mild skew — typically 2–3 nearly balanced sectors of size $\sim \chi/2$ or $\chi/3$. High GPU utilization (large GEMMs, low block count $N_b \sim O(2^{r-1})$ to $O(3^{r-1})$).
  - **$\mathrm{U}(1)$:** Moderate-to-strong **Gaussian/binomial skew** around the central charge sector (e.g., $S^z = 0$ or half-filling $N = L/2$). For a bond with 10–30 active $S^z$ sectors, the central 3–5 sectors hold $>70\%$ of the states and $>85\%$ of contraction FLOPs, while extreme $|S^z|$ tails spawn dozens to hundreds of tiny blocks ($m_q \in [1, 16]$).
- **Exact Fit for `cuTENSOR` `cutensorBlockSparseContract` (Production in cuTENSOR $\ge 2.8$, current v2.9):**
  - Because `UniqueFusion` has **no intermediate fusion channels** and **all F/R/A/B-symbols are identically $+1$**, every admissible block contraction $(b_A, b_B) \to b_C$ has **uniform weight $w = 1$**!
  - Thus `Trivial`, $\mathbb{Z}_N$, and $\mathrm{U}(1)$ map **directly and losslessly** onto NVIDIA's `cutensorCreateBlockSparseTensorDescriptor` → `cutensorCreateBlockSparseContraction` → `cutensorBlockSparseContract` (supporting `Float32`, `Float64`, `ComplexF32`, `ComplexF64`, arbitrary per-block mode permutations, single plan execution without per-block kernel launches).
  - **Verified Caveats (`gpu_stack_scout.md`, `CUDA.jl/lib/cutensor/src/blocksparse/`):**
    1. All operators must be `CUTENSOR_OP_IDENTITY` (complex conjugation must be materialized prior to contraction).
    2. Every block pointer inside the flat byte arena must satisfy **128-byte physical alignment** (`CUTENSOR_ALIGNMENT = UInt32(128)`).
    3. Set `CUTENSOR_JIT_MODE_NONE` by default (avoiding 1–8 s blocking JIT stalls on diverse block shapes) and cache plans with externally pooled scratch workspace.
    4. Never route nonzero-offset views through legacy `NDTensorscuTENSORExt` (`to_zero_offset_cuarray` copies every block!).

---

## 3. Fermionic Grading (`FermionParity` $\mathbb{Z}_2^f$, `FermionNumber` $\mathrm{U}(1)_f$, `FermionSpin` $\mathrm{SU}(2)_f$, General $\mathbb{Z}_2^f \boxtimes G$)

### Algebraic & Upstream Specification
- **Category Theory (Super-Vector Spaces $\mathrm{sVec}$):**
  - Objects carry a $\mathbb{Z}_2$ parity $p_a \in \{0, 1\}$ (`fermionparity(a)::Bool`).
  - **Braiding Sign:** Exchanging two legs $(a, b)$ multiplies by $R^{ab}_c = (-1)^{p_a p_b} N^c_{ab}$. Note $(R^{ab}_c)(R^{ba}_c) = +1$, so `BraidingStyle = Fermionic() <: SymmetricBraiding` (still permutation-group statistics, not full braid-group statistics).
  - **Fermionic Twist:** $\theta_a = (-1)^{p_a}$, so $\theta_0 = +1$ (even/bosonic) and $\theta_1 = -1$ (odd/fermionic).
  - **Dual Bending & Traces:** Because $\theta_1 = -1$, closing a fermionic loop or taking a partial trace over a dual/non-dual pair requires inserting the twist $\theta_a$ (the parity operator $(-1)^{\hat{N}_f}$), yielding the **supertrace** $\text{str}(A) = \sum_a \theta_a \operatorname{tr}(A_a)$ when closing a braid-free loop.
- **Verified Upstream Implementations:**
  - `TensorKitSectors.jl/src/fermions.jl`:
    - `struct FermionParity <: Sector; isodd::Bool; end` (`const fℤ₂ = FermionParity`): `FusionStyle = UniqueFusion()`, `BraidingStyle = Fermionic()`, `sectorscalartype = Int`, `dual(f) = f`, `dim = 1`, `Fsymbol = Int(N...)`, `Rsymbol(a,b,c) = (a.isodd && b.isodd ? -1 : +1) * Nsymbol(a,b,c)`, `twist(a) = a.isodd ? -1 : +1`.
    - `const FermionNumber = U1Irrep ⊠ FermionParity` (`const fU₁ = FermionNumber`): convenience constructor `FermionNumber(a::Int) = U1Irrep(a) ⊠ FermionParity(isodd(a))` locks parity to particle number mod 2.
    - `const FermionSpin = SU2Irrep ⊠ FermionParity` (`const fSU₂ = FermionSpin`): `FermionSpin(j::Real) = SU2Irrep(j) ⊠ FermionParity(isodd(twice(j)))` locks parity to half-integer spin ($2j \bmod 2$).
    - **Subtle Warning in `fusiontensor`:** `TensorKitSectors.jl/src/fermions.jl` explicitly emits `@warn "FermionParity Arrays do not preserve categorical properties."` because a naive `Array` contraction ignores super-vector braiding signs!
  - `ITensor/GradedArrays.jl/src/sector.jl` & `src/fermionic.jl`:
    - Defines `fZ2` (wrapping `TKS.FermionParity`), `const fU1 = U1 × fZ2`, `const fSU2 = SU2 × fZ2`, and extends `fermionparity` safely across `ProductSector` via `xor`.
  - `block2` (`src/core/symmetry.hpp`): `SAnySymmTypes::{U1Fermi, SU2Fermi, ZNFermi}` encode fermionic parity directly inside quantum-number tags (`SAnyT::init_su2`, `init_sz`, `init_sgf`) for ab-initio quantum chemistry DMRG.
  - `QSpace v4`: Keeps symmetry sectors bosonic at the CGT level and applies local fermionic $Z$-parity operators explicitly in `getLocalSpace` / operator constructions.
  - `LASyTen`: Native `factors/fermion_parity.rst` and `factors/fermion_number.rst` inside `FusionTreeBackend`.

### Physics Impact: Eliminating Jordan–Wigner Strings
- In **1D DMRG**, Jordan–Wigner (JW) strings can be absorbed into local MPO operators at modest cost, though graded super-tensors already simplify multi-orbital / long-range quantum chemistry MPOs and automatic swap-gate sign bookkeeping.
- In **2D fPEPS / CTMRG / 2D cylinder Hubbard & $t$-$J$ / ab-initio quantum chemistry**, a 1D snake ordering creates non-local JW strings spanning entire cylinder widths ($L_y$). Using native $\mathbb{Z}_2^f$-graded super-vector spaces (`FermionParity` $\boxtimes G$) replaces all non-local JW strings with **purely local swap gates** $(-1)^{p_a p_b}$ applied at line crossings during tensor permutations and local twist factors $\theta_a = (-1)^{p_a}$ on contracted/bent legs.

### GPU Overhead & Contraction Dispatch
- **Virtually Zero GPU Overhead:** For any fixed contraction or permutation signature, the fermionic swap sign $s(f_{\text{src}}, f_{\text{dst}}) \in \{+1, -1\}$ is a **pure compile/plan-time constant** depending only on the sector parities of the permuted/braided legs!
  - **Abelian fermionic (`FermionParity`, `FermionNumber`, $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1) \boxtimes D_{2h}$):** Once Stage-A permutation/braiding folds $(-1)^{p_a p_b}$ into the permuted operand blocks (or during a single fused `KernelAbstractions` permute kernel as in `TensorKitGPUArraysExt`), all remaining contraction edges have uniform weight $+1$ and can execute directly via **`cuTENSOR` `cutensorBlockSparseContract`**!
  - **Non-Abelian fermionic (`FermionSpin`, $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1)_N \boxtimes \mathrm{SU}(2)_S$):** The sign $(-1)^{p_a p_b}$ simply multiplies the scalar $F$/$R$-recoupling weight $w_{\alpha\beta\gamma}$ on the CPU during contraction-plan construction (zero extra GPU flops, zero extra memory passes).

---

## 4. Non-Abelian Multiplicity-Free Continuous & Semi-Direct ($\mathrm{SU}(2)$, $\mathrm{O}(2)$/`CU(1)`, $\mathrm{SO}(4)$)

### Algebraic & Upstream Specification
All groups in this class have **`FusionStyle = SimpleFusion()`** ($N^c_{ab} \in \{0, 1\}$, scalar $F/R/A/B$-symbols), **`BraidingStyle = Bosonic()`** (or `Fermionic()` when combined with $\mathbb{Z}_2^f$), **`sectorscalartype = Float64`**, and **`has_dense_cg = true`**.

#### 4.1 $\mathrm{SU}(2)$ (`SU2Irrep`)
- **Upstream:** `TensorKitSectors.jl/src/irreps/su2irrep.jl` (`j::HalfInt >= 0`), `GradedArrays.jl` (`SU2`), `WignerSymbols.jl`, `block2` (`SU2Short/Long`), `QSpace v4` (`SU2`), `LASyTen` (`factors/su2.rst`), and local `poc_su2_gpu` / `dmrg_su2_gpu`.
- **Invariants:**
  - Self-dual: $\bar{j} = j$.
  - Irrep dimension: $d_j = 2j + 1$.
  - Fusion: $j_1 \otimes j_2 = \bigoplus_{j_3 = |j_1 - j_2|}^{j_1 + j_2} j_3$ (integer step).
  - $F$-symbol: $F^{j_1 j_2 j_3}_{j_4}(j_5, j_6) = \sqrt{(2j_5+1)(2j_6+1)}\, W(j_1, j_2, j_4, j_3; j_5, j_6)$ (Racah $W$ / Wigner $6j$).
  - $R$-symbol: $R^{j_1 j_2}_{j_3} = (-1)^{j_1 + j_2 - j_3}$.
  - **Frobenius–Schur Phase & Indicator:** $\kappa_j = \nu_j = (-1)^{2j} \in \{+1, -1\}$ ($+1$ for integer spins $j \in \mathbb{Z}$, **$-1$ for half-integer pseudoreal/quaternionic spins $j \in \mathbb{Z} + \frac{1}{2}$**). Every leg bend (`Asymbol`/`Bsymbol`), singlet contraction, and canonical SVD arrow flip must preserve $\nu_j = -1$ or half-integer spin physics silently breaks!
- **Physics:** Spin-$1/2$ & spin-$1$ Heisenberg / $J_1$-$J_2$ / Kagome / Shastry–Sutherland / Haldane chains, spin-adapted Hubbard & quantum chemistry ($\mathrm{U}(1) \boxtimes \mathrm{SU}(2)$).

#### 4.2 $\mathrm{O}(2) \cong \mathrm{U}(1) \rtimes \mathbb{Z}_2$ (`CU1Irrep` / Charge Conjugation)
- **Upstream:** `TensorKitSectors.jl/src/irreps/cu1irrep.jl` (`CU1Irrep(j::HalfInt, s::Int)`), `GradedArrays.jl/src/sector.jl` (`CU1`).
- **Irrep Structure & Invariants:**
  - Two 1D irreps at $j = 0$: $(0, s=0) = 0^+$ (trivial, $d = 1$) and $(0, s=1) = 0^-$ (sign / parity-odd under charge conjugation $C$, $d = 1$).
  - Infinite family of 2D irreps for $j > 0$ (`HalfInt`): $(j, s=2)$ spanning $\{+j, -j\}$ with **$d = 2$**.
  - **Self-Dual & Real:** Every irrep is self-dual (`dual(c) = c`) and strictly **real** with **Frobenius–Schur phase $\kappa_c = \nu_c = +1$** (`frobenius_schur_phase(::CU1Irrep) = 1` in `cu1irrep.jl:215`).
  - **Fusion:**
    - $0^\pm \otimes 0^\pm = 0^+$, $0^+ \otimes 0^- = 0^-$, $0^\pm \otimes j = j$.
    - $j \otimes j = 0^+ \oplus 0^- \oplus (2j)$ (for $j > 0$).
    - $j_1 \otimes j_2 = |j_1 - j_2| \oplus (j_1 + j_2)$ (for $j_1 \ne j_2 > 0$).
  - **$F$- and $R$-symbols:** Purely closed-form real `Float64` values in $\{0, \pm 1, \pm \frac{1}{2}, \pm \frac{\sqrt{2}}{2}\}$; $R^{a,b}_c = -1$ only when $c = 0^-$ and $a.j > 0$ (antisymmetric combination $(|+j,-j\rangle - |-j,+j\rangle)/\sqrt{2}$), else $+1$.
- **Physics:** **XXZ and XY spin models** (spin-flip $\mathbb{Z}_2$ combined with $S^z$ $\mathrm{U}(1)$), particle–hole symmetric Bose–Hubbard / spinless fermion models, classical 2D XY / $O(2)$ nonlinear sigma models. Compresses $\pm m$ $\mathrm{U}(1)$ sectors by $\sim 2\times$ in bond dimension ($\sim 4\times$ memory, $\sim 8\times$ FLOPs) relative to $\mathrm{U}(1)$ alone while keeping $F$-symbols trivial to evaluate (no Wigner $6j$ cost!).

#### 4.3 $\mathrm{SO}(4) \cong (\mathrm{SU}(2)_S \times \mathrm{SU}(2)_\eta) / \mathbb{Z}_2$
- **Algebraic Structure:**
  - The universal cover is $\mathrm{Spin}(4) \cong \mathrm{SU}(2)_S \times \mathrm{SU}(2)_\eta$, with irreps labeled by $(j_S, j_\eta) \in \frac{1}{2}\mathbb{Z}_{\ge 0} \times \frac{1}{2}\mathbb{Z}_{\ge 0}$ and dimension $d_{(j_S, j_\eta)} = (2j_S + 1)(2j_\eta + 1)$.
  - The $\mathbb{Z}_2$ quotient restricts $\mathrm{SO}(4)$ irreps to **integer sum** $j_S + j_\eta \in \mathbb{Z}$ (equivalently, $(2j_S + 2j_\eta) \bmod 2 = 0$: both integer or both half-integer).
  - **Crucial Consequence for Frobenius–Schur Phase:**
    $$\nu_{(j_S, j_\eta)} = \nu_{j_S} \cdot \nu_{j_\eta} = (-1)^{2j_S} (-1)^{2j_\eta} = (-1)^{2(j_S + j_\eta)} = +1$$
    Every true $\mathrm{SO}(4)$ irrep has $\nu = +1$ (real)! However, in the **half-filled bipartite Fermi–Hubbard model**, the local 4D site Hilbert space decomposes as:
    $$\mathcal{H}_{\text{site}} = \underbrace{(j_S = \tfrac{1}{2}, j_\eta = 0)}_{\{|\uparrow\rangle, |\downarrow\rangle\},\; p_f = 1} \;\oplus\; \underbrace{(j_S = 0, j_\eta = \tfrac{1}{2})}_{\{|0\rangle, |\uparrow\downarrow\rangle\},\; p_f = 0}$$
    Notice that these local states have $j_S + j_\eta = \frac{1}{2} \notin \mathbb{Z}$ — they are **spinor representations of $\mathrm{Spin}(4) = \mathrm{SU}(2)_S \times \mathrm{SU}(2)_\eta$** (with fermionic parity locked to $2j_S \bmod 2$, i.e. $\mathrm{SU}(2)_S^f \boxtimes \mathrm{SU}(2)_\eta$, where $\nu_{(1/2, 0)} = -1$ and $\nu_{(0, 1/2)} = -1$!). Only even-site / bosonic operators live in the projective $\mathrm{SO}(4)$ subcategory.
- **Upstream Representation:**
  - In `TensorKitSectors.jl` and `GradedArrays.jl`: directly constructed as `FermionSpin ⊠ SU2Irrep` (or `SU2Irrep ⊠ SU2Irrep` for bosonic $\mathrm{SO}(4)$ spin chains), automatically inheriting `SimpleFusion()`, `Float64` factorized Racah-$W$ $F$-symbols, and exact $\nu$ phases!
  - In `QSpace v4`: native $D_2 = \mathrm{SO}(4)$ Lie algebra (or `SU2 × SU2` spin + $\eta$-pseudospin).
  - In `block2`: `SAnyT::init_su2` supports multiple `SAnySymmTypes::SU2` factors (`src/core/symmetry.hpp`).
- **Compression Power:** On the 1D/2D bipartite half-filled Hubbard model, $\mathrm{SU}(2)_S \times \mathrm{SU}(2)_\eta$ collapses the 4D physical space into just 2 multiplets of reduced dimension 1 each, compressing bond dimensions by **$\sim 6\times$–$10\times$** over $\mathrm{U}(1)\times\mathrm{U}(1)$ ($\sim 200\times$–$1000\times$ FLOP reduction!).

---

## 5. Non-Abelian Finite & Molecular Point Groups ($D_N$, $S_3$, $S_4$, $A_4$, $D_{2h}$, $C_{2v}$)

A critical architectural distinction verified directly from upstream `block2` and `TensorKitSectors.jl` is that **standard quantum-chemistry Abelian point groups ($D_{2h}, C_{2v}, \dots$) belong to Class 2 (`UniqueFusion`)**, whereas **non-Abelian finite groups ($D_{N\ge 3}, S_3, S_4, A_4, H_N$)** split across `SimpleFusion` and `GenericFusion`!

### 5.1 Abelian Molecular Point Groups ($D_{2h}, C_{2v}, C_{2h}, D_2, C_s, C_2, C_i, C_1$)
- **Upstream Verification (`block-hczhai/block2-preview/src/core/point_group.hpp`):**
  - `enum struct PGTypes : uint8_t { C1, C2, CI, CS, D2, C2V, C2H, D2H, NOPG };`
  - Every one of these 8 Abelian subgroups of $D_{2h}$ (standard in PySCF / Molpro / FCIDUMP quantum chemistry) is isomorphic to $\mathbb{Z}_2^k$ ($k \in \{0, 1, 2, 3\}$):
    - $C_1 \cong \mathbb{Z}_1$ (1 irrep: $A$).
    - $C_2, C_i, C_s \cong \mathbb{Z}_2$ (2 irreps).
    - $C_{2v}, C_{2h}, D_2 \cong \mathbb{Z}_2 \times \mathbb{Z}_2$ (4 irreps; e.g., $C_{2v}$: $A_1, A_2, B_1, B_2$).
    - $D_{2h} \cong \mathbb{Z}_2 \times \mathbb{Z}_2 \times \mathbb{Z}_2$ (8 irreps: $A_{1g}, B_{1g}, B_{2g}, B_{3g}, A_{1u}, B_{1u}, B_{2u}, B_{3u}$).
  - **Algebraic Implementation:** Pure bitwise **XOR** (`a ⊻ b`), self-dual ($\bar{a} = a$), `UniqueFusion()`, `dim = 1`, `F = R = 1`, zero recoupling overhead! In `TensorKitSectors.jl` / `GradedArrays.jl`, modeled directly as `Z2Irrep ⊠ Z2Irrep` ($C_{2v}$) or `Z2Irrep ⊠ Z2Irrep ⊠ Z2Irrep` ($D_{2h}$), or as a packed `UInt8` XOR sector for minimal key width.
  - **GPU Impact:** Adds up to $8\times$ block sparsity ($D_{2h}$) with **zero** F-symbol weights — remains 100% compatible with `cutensorBlockSparseContract` (when paired with Abelian $N, S^z$) or simply partitions the $\mathrm{SU}(2)$-adapted MPO/MPS blocks by an extra XOR tag.

### 5.2 Non-Abelian Dihedral & Symmetric Groups ($D_N$ for $N \ge 3$, $S_3 \cong D_3$, $S_4 \cong O \cong T_d$)
- **Dihedral Groups $D_N$ (`DNIrrep{N}` in `TensorKitSectors.jl/src/irreps/dnirrep.jl`):**
  - **Irreps:** For odd $N$, $(N+3)/2$ irreps: two 1D irreps $A_1, A_2$ (`j=0, isodd=false/true`) and $(N-1)/2$ 2D irreps $\rho_k$ ($1 \le k \le (N-1)/2$, `dim=2`). For even $N$, $(N+6)/2$ irreps: four 1D irreps ($A_1, A_2$ at $j=0$; $B_1, B_2$ at $j=N/2$) and $(N-2)/2$ 2D irreps $\rho_k$.
  - **Traits:** `FusionStyle = SimpleFusion()` for $N \ge 3$ (`UniqueFusion()` for $N < 3$), `BraidingStyle = Bosonic()`, `sectorscalartype = Float64`, self-dual (`dual(a) = a`), `frobenius_schur_phase = +1`, `has_dense_cg = true`.
  - **Special Case $S_3 \cong D_3$ (`D3Irrep`):** 3 irreps ($1, 1', 2$); $2 \otimes 2 = 1 \oplus 1' \oplus 2$. Exact symmetry of the **3-state quantum/classical Potts model**, triangular/honeycomb lattice $C_{3v}$ point group, and $D_3$ molecular orbitals ($NH_3$, $BF_3$).
  - **Special Case $D_4$ (`D4Irrep`):** 5 irreps ($A_1, A_2, B_1, B_2, E$ with $\dim E = 2$); exact $C_{4v}/D_4$ point group of the 2D square lattice and 4-state clock/Ashkin–Teller models.
- **Symmetric / Octahedral Group $S_4 \cong O \cong T_d$:**
  - Order 24; 5 self-dual real irreps: $1$ ($A_1$), $1'$ ($A_2$), $2$ ($E$), $3$ ($T_2$), $3'$ ($T_1$) with $\sum d_i^2 = 1+1+4+9+9 = 24$.
  - **Multiplicity-Free (`SimpleFusion`)!** Crucially, even $3 \otimes 3 = 1 \oplus 2 \oplus 3 \oplus 3'$ has all $N^c_{ab} \in \{0, 1\}$, all irreps real ($\nu_a = +1$), `Float64` $F/R$ symbols.
  - **Physics:** 4-state Potts model, cubic/tetrahedral molecular point groups ($CH_4$, $SF_6$, $T_d$/$O_h = S_4 \times \mathbb{Z}_2$ in quantum chemistry), 3D cubic lattice symmetries. (Not yet built into `TensorKitSectors.jl`; straightforward to add as a `SimpleFusion` 5-sector `UInt8` type via `Fsymbol_from_fusiontensor`.)

### 5.3 Non-Abelian Finite Groups with Outer Multiplicity ($A_4$, Finite Heisenberg $H_N$)
- **Alternating / Chiral Tetrahedral Group $A_4 \cong T$ (`A4Irrep` in `TensorKitSectors.jl/src/irreps/a4irrep.jl`):**
  - Order 12; 4 irreps: three 1D irreps $1, 1', 1''$ (`n=0,1,2`, fusing as $\mathbb{Z}_3$, so $1'$ and $1''$ are **non-self-dual**: $\overline{1'} = 1''$) and one 3D real irrep $3$ (`n=3`, self-dual).
  - **Outer Multiplicity!** $3 \otimes 3 = 1 \oplus 1' \oplus 1'' \oplus \mathbf{2 \cdot 3}$ ($N^3_{3,3} = 2$: one antisymmetric channel with $R_{11} = -1$ and one symmetric channel with $R_{22} = +1$).
  - **Verified Upstream Traits (`a4irrep.jl`):** `FusionStyle = GenericFusion()`, `BraidingStyle = Bosonic()`, **`sectorscalartype = Float64`** (because the 3D triplet CG basis in `a4irrep.jl` is chosen strictly real!).
- **Finite Heisenberg Group $H_N$ (`HeisenbergIrrep{N}` in `TensorKitSectors.jl/src/irreps/heisenbergirrep.jl`, $N$ prime):**
  - $N^2$ 1D characters $\chi_{a,b}$ plus $N-1$ $N$-dimensional Schrödinger irreps $\pi_k$ ($k \in 1..N-1$, non-self-dual $\bar{\pi}_k = \pi_{N-k}$).
  - **Outer Multiplicity + Complex Symbols:** $\pi_k \otimes \pi_{k'} = N \cdot \pi_{(k+k')\bmod N}$ ($N^c_{ab} = N$ when $k+k' \not\equiv 0 \bmod N$!), `FusionStyle = GenericFusion()`, **`sectorscalartype = ComplexF64`** (roots of unity $\omega = e^{2\pi i / N}$). Serves as an ideal small finite-group stress test for complex `GenericFusion` GPU pipelines!

---

## 6. Higher-Rank Compact Lie Groups with Outer Multiplicity (`GenericFusion`: $\mathrm{SU}(N \ge 3)$, $\mathrm{SO}(N)$, $\mathrm{Sp}(2N)$, $G_2$)

### Algebraic Structure & Core Complexity Drivers
Moving from rank-1 $\mathrm{SU}(2)$ to higher-rank semisimple compact Lie groups ($r_{\text{sym}} \ge 2$) introduces **four qualitative jumps** over `SimpleFusion`:

1. **Multi-Component Weight / Dynkin Labels:** Irreps are labeled by $r_{\text{sym}}$ non-negative Dynkin integers $a = (a_1, \dots, a_{r_{\text{sym}}})$ (e.g., `SUNIrrep{N, N-1}` stores `NTuple{N-1, UInt8}`).
2. **Non-Self-Dual Irreps:** For $\mathrm{SU}(N \ge 3)$ (and $\mathrm{SO}(4k+2)$), generic irreps are complex/non-self-dual: $\overline{(a_1, \dots, a_{N-1})} = (a_{N-1}, \dots, a_1)$ — e.g., in $\mathrm{SU}(3)$, fundamental $\mathbf{3} = (1,0) \ne \bar{\mathbf{3}} = (0,1)$, $\nu_{\mathbf{3}} = 0$. Arrow orientation (`isdual`) is therefore physically non-trivial even on legs carrying the same dimension!
3. **Outer Multiplicity ($N^c_{ab} > 1$):**
   - **$\mathrm{SU}(3)$ ($A_2$):** First appears in adjoint $\otimes$ adjoint:
     $$\mathbf{8} \otimes \mathbf{8} = (1,1) \otimes (1,1) = \mathbf{1} \oplus \mathbf{2 \cdot 8} \oplus \mathbf{10} \oplus \overline{\mathbf{10}} \oplus \mathbf{27}, \qquad N^{\mathbf{8}}_{\mathbf{8},\mathbf{8}} = 2$$
     Higher irreps rapidly reach $N^c_{ab} \ge 3$–$10$ (e.g., $\mathbf{27}\otimes\mathbf{27}$ has $N^{\mathbf{27}}_{\mathbf{27},\mathbf{27}} = 3$).
   - **$\mathrm{SO}(N)$ ($B_n = \mathrm{SO}(2n+1)$ for $n \ge 2$; $D_n = \mathrm{SO}(2n)$ for $n \ge 3$):**
     - $\mathrm{SO}(3) \cong \mathrm{SU}(2)/\mathbb{Z}_2$ (integer spins only) and $\mathrm{SO}(4) \cong (\mathrm{SU}(2)\times\mathrm{SU}(2))/\mathbb{Z}_2$ are multiplicity-free (`SimpleFusion`).
     - For $N \ge 5$ ($\mathrm{SO}(5) \cong \mathrm{Sp}(4)/\mathbb{Z}_2$, $\mathrm{SO}(6) \cong \mathrm{SU}(4)/\mathbb{Z}_2$, $\mathrm{SO}(7)$, $\mathrm{SO}(8)$, ...), outer multiplicity appears generically; spinor irreps have nontrivial Frobenius–Schur indicators $\nu \in \{+1, 0, -1\}$ following Bott periodicity mod 8 ($\mathrm{Spin}(8k \pm 1), \mathrm{Spin}(8k)$ real $+1$; $\mathrm{Spin}(8k+3,4,5)$ pseudoreal $-1$; $\mathrm{Spin}(4k+2)$ complex $0$).
     - **Physics:** Spin-$3/2$ cold-atom $\mathrm{SO}(5)$ models, $\mathrm{SO}(N)$ bilinear–biquadratic spin chains (Tu–Zhang–Xiang AKLT states, Haldane phases), $\mathrm{SO}(8)$ two-leg Hubbard ladders.
   - **$\mathrm{Sp}(2N)$ ($C_n$, symplectic groups, $N \ge 2$):**
     - Fundamental $\mathbf{2N}$ is self-dual and **pseudoreal** ($\nu_{\mathbf{2N}} = -1$, generalizing $\mathrm{SU}(2) \cong \mathrm{Sp}(2)$).
     - $\mathrm{Sp}(4)$ ($\dim \mathbf{4} = 4$, $\mathbf{5} = (0,1)$, $\mathbf{10} = (2,0)$) and higher $\mathrm{Sp}(2N)$ exhibit outer multiplicity (e.g., $\mathbf{10}\otimes\mathbf{10}$ and $\mathbf{16}\otimes\mathbf{16}$ in $\mathrm{Sp}(4)$).
     - **Physics:** Spin-$3/2$ / $S = N - 1/2$ ultracold alkaline-earth fermions with exact $\mathrm{Sp}(2N)$ symmetry (Wu–Hu–Zhang), multi-channel Kondo / Hund's metals (`QSpace v4` charge-channel $\mathrm{Sp}(2N)$).
   - **Exceptional Group $G_2$ (rank 2, $\dim \mathfrak{g}_2 = 14$):**
     - All irreps are self-dual and **real** ($\nu_a = +1$); smallest irreps are $\mathbf{1}=(0,0)$, $\mathbf{7}=(1,0)$ (fundamental), $\mathbf{14}=(0,1)$ (adjoint), $\mathbf{27}=(2,0)$.
     - $\mathbf{7}\otimes\mathbf{7} = \mathbf{1}\oplus\mathbf{7}\oplus\mathbf{14}\oplus\mathbf{27}$ (multiplicity-free), while $\mathbf{14}\otimes\mathbf{27}$ and $\mathbf{27}\otimes\mathbf{27}$ have $N^c_{ab} \ge 2$.
     - **Physics:** $G_2$ Yang–Mills lattice gauge theory (trivial center $Z(G_2) = \{1\}$, benchmark testbed for confinement without center symmetry), topological phases (cosets realizing Fibonacci-like anyons from $G_2$ level-1 WZW).
4. **Tensor-Valued Symbols & Fusion-Tree Vertex Indices:**
   - Every trivalent fusion vertex carries an explicit outer-multiplicity index $\mu \in \{1, \dots, N^c_{ab}\}$.
   - **`Fsymbol(a,b,c,d,e,f)`** is a **rank-4 tensor** of shape $(N^e_{ab}, N^d_{ec}, N^f_{bc}, N^d_{af})$ (and contracting rank-4/5 tensors or computing general $9j$/tree recouplings involves rank-6 contractions over intermediate vertex multiplicities).
   - **`Rsymbol(a,b,c)`**, **`Asymbol(a,b,c)`**, **`Bsymbol(a,b,c)`** are **square matrices** of shape $(N^c_{ab} \times N^c_{ba})$, $(N^c_{ab} \times N^b_{\bar{a}c})$, and $(N^c_{ab} \times N^a_{c\bar{b}})$ respectively.

### Upstream Implementation Comparison: `SUNRepresentations.jl` vs. `QSpace v4` (`RC_STORE`) vs. `LASyTen`

| Dimension | `QuantumKitHub/SUNRepresentations.jl` (`MIT`) | `QSpace v4` (`Apache-2.0`, Weichselbaum 2024) | `tenpy/lasyten` (`Apache-2.0`) |
|---|---|---|---|
| **Supported Groups** | All $\mathrm{SU}(N)$ (`SUNIrrep{N, N-1}`, verified `SU3Irrep`, `SU4Irrep`, `SU5Irrep`; `Weyl`/`hook-content` exact integer `dim`, `Littlewood-Richardson` `Nsymbol`). | All classical semisimple Lie algebras: $A_n = \mathrm{SU}(n+1)$, $B_n = \mathrm{SO}(2n+1)$, $C_n = \mathrm{Sp}(2n)$, $D_n = \mathrm{SO}(2n)$, plus $\mathbb{Z}_n, \mathrm{U}(1)$. | $\mathrm{SU}(N)$ (`factors/sun.rst`) via precomputed/packed symbol generator. |
| **Algorithmic Basis** | Gelfand–Tsetlin (GT) patterns (`src/gtpatterns.jl`) + Alex–von Delft highest-weight nullspace + lowering (`src/clebschgordan.jl`: `highest_weight_CGC`, `lower_weight_CGC!`, `qrpos!` gauge fixing). | Bottom-up from defining irrep & sparse Lie algebra generators (`H_q^{1j}` Krylov solver for $1j$-symbols; iterative rank-3 CGT generation + canonical OM projection). | Fusion-tree $F$- and $R$-symbols (no explicit magnetic-index CGT contractions at runtime). |
| **Scalar Type** | **Strictly real `Float64`** (`sectorscalartype = fusionscalartype = braidingscalartype = Float64` in `src/sector.jl`!) via real GT gauge choice. | High-precision real/rationalized CGTs (double-precision exact at runtime; stored in `RC_STORE`). | Real `Float64` for standard $\mathrm{SU}(N)$ (complex for anyons). |
| **Contraction Recoupling** | Computes `Fsymbol` (rank-4 `Array{Float64,4}`), `Rsymbol` (`Matrix{Float64}`), `Asymbol`, `Bsymbol` on demand from sparse `CGC` via `@tensor`, then runs pure fusion-tree recoupling (independent of magnetic $d_a$!). | Explicit CGT contractions + tabulated **`X-symbols`** (Weichselbaum, PRB 2020, arXiv:1910.13736) mapping pairwise CGT contractions directly into canonical OM basis (`RC_STORE`). | Direct lookup of packed $F$- and $R$-symbol arrays during `FusionTreeBackend` permute/contract instruction generation. |
| **Caching & Persistence** | `MemoizationKit` RAM LRU (`maxsize = 10^5` for `SUN_Fsymbol`, `SUN_Rsymbol`, `SUN_CGC`) + persistent **disk cache** via custom compact `CGCSerializer` (`src/clebschgordan.jl`) storing sparse `SparseArray{T,4}` linear indices & values. | Persistent filesystem database **`RC_STORE`** storing exact CGTs, $1j$-symbols, and $X$-symbols once-and-for-all across runs. | **`Layout = "packed_v1"` HDF5** (`docs/changelog/latest/su_n_packed_symbols.txt`): 4 flat arrays per file instead of 1 HDF5 dataset per key; RAM index ~50 bytes/key + budgeted symbol cache. |
| **GPU Memory & Caching Impact** | **High advantage at runtime:** Once host-cached $F/R$-symbols compile into a `DeviceGenericTreeTransformer` / `ContractionPlan`, **zero CGTs ever touch GPU HBM**! Only degeneracy blocks + flat recoupling weight vectors reside on GPU. | **Poor direct GPU fit:** Explicit CGTs grow as $O(d_a d_b d_c \cdot \text{OM})$ (e.g., $\mathbf{27}\otimes\mathbf{27}\to\mathbf{27}$ has $27^3 \times 3 \approx 59\text{k}$ entries per single rank-3 CGT), saturating HBM if materialized on GPU; only the **`X-symbol` / fusion-tree** compiled form is GPU-friendly. | **Strong GPU fit:** Packed flat $F/R$ tables avoid HDF5 metadata thrash on CPU planning and lower cleanly to GPU block-GEMM instruction streams. |

**Subtle Real vs. Complex Note for $\mathrm{SU}(N)$:** Because `SUNRepresentations.jl` uses the real Gelfand–Tsetlin basis, `SUNIrrep` itself has **`Float64`** $F$- and $R$-symbols! Complex arithmetic (`ComplexF64`) is triggered for $\mathrm{SU}(N)$ **only** when (a) the physical Hamiltonian/time-evolution is complex (chiral spin liquids, complex hopping/flux, TEBD/TDVP), (b) an alternative complex Clebsch–Gordan phase convention is adopted, or (c) $\mathrm{SU}(N)$ is deformed to a quantum group / modular anyon category such as $\mathrm{SU}(3)_3$ (`LASyTen` `su3_3_anyon_category`).

---

## 7. Direct Product / Composite Symmetries (`ProductSector` / Deligne Product $\boxtimes$)

### Algebraic Factorization (Verified in `TensorKitSectors.jl/src/product.jl` & `GradedArrays.jl/src/sectorproduct.jl`)
In realistic condensed-matter and quantum-chemistry simulations, physical Hamiltonians almost always conserve a **product of 2–4 symmetries** $G = G_1 \boxtimes G_2 \boxtimes \dots \boxtimes G_k$:
- **Fermi–Hubbard / $t$-$J$:** $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1)_N \boxtimes \mathrm{SU}(2)_S$ (or `FermionNumber ⊠ SU2Irrep`, or `U1Irrep ⊠ FermionSpin`).
- **Ab-initio Quantum Chemistry:** $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1)_N \boxtimes \mathrm{SU}(2)_S \boxtimes D_{2h}$ (4 factors: parity + electron count + total spin + $\mathbb{Z}_2^3$ molecular point group, as in `block2`'s `SAnyT::init_su2`).
- **Two-Component / Spin-Charge Abelian:** $\mathrm{U}(1)_N \boxtimes \mathrm{U}(1)_{S^z}$ (or $\mathrm{U}(1)_\uparrow \boxtimes \mathrm{U}(1)_\downarrow$).
- **Spin Chain + Reflection / Parity / Sublattice:** $\mathrm{SU}(2) \boxtimes \mathbb{Z}_2$ or $\mathrm{SU}(3) \boxtimes \mathrm{U}(1)$.
- **Half-Filled Hubbard $\mathrm{SO}(4)$:** $\mathbb{Z}_2^f \boxtimes \mathrm{SU}(2)_S \boxtimes \mathrm{SU}(2)_\eta$.

#### Exact Trait-Lattice & Symbol Factorization Rules
For $P = S_1 \boxtimes S_2 \boxtimes \dots \boxtimes S_k$ (`ProductSector{Tuple{S1, S2, ...}}`), `TensorKitSectors.jl/src/product.jl` proves that every categorical invariant factorizes cleanly component-wise:
- **Traits (commutative associative `&` semilattices in `src/sectors.jl`):**
  - `FusionStyle`: `UniqueFusion < SimpleFusion < GenericFusion` (`mapreduce(FusionStyle, &, sectors)`).
  - `BraidingStyle`: `Bosonic < Fermionic < Anyonic < NoBraiding` (`mapreduce(BraidingStyle, &, sectors)`).
  - `UnitStyle`: `SimpleUnit < GenericUnit`.
  - `sectorscalartype`: promoted product type `typeof(prod(zero ∘ sectorscalartype, sectors))` (becomes `ComplexF64` as soon as *any* factor is complex!).
- **Scalar Invariants:**
  - $\text{unit}(P) = (\mathbb{1}_1, \dots, \mathbb{1}_k)$, $\quad \overline{(a_1, \dots, a_k)} = (\bar{a}_1, \dots, \bar{a}_k)$.
  - $d_{(a_1,\dots,a_k)} = \prod_{i=1}^k d_{a_i}$, $\quad \theta_{(a_1,\dots,a_k)} = \prod_{i=1}^k \theta_{a_i}$, $\quad \kappa_{(a_1,\dots,a_k)} = \prod_{i=1}^k \kappa_{a_i}$, $\quad \nu_{(a_1,\dots,a_k)} = \prod_{i=1}^k \nu_{a_i}$.
  - $p_{(a_1,\dots,a_k)} = \bigoplus_{i=1}^k p_{a_i}$ (bitwise `xor` of fermion parities).
  - $N^{\vec{c}}_{\vec{a},\vec{b}} = \prod_{i=1}^k N^{c_i}_{a_i, b_i}$.
- **$F$, $R$, $A$, $B$-Symbols and `fusiontensor` (`product.jl:98–190`):**
  - **When all factors are `MultiplicityFreeFusion` (`UniqueFusion` or `SimpleFusion`):** Pure **scalar products**!
    $$F^{\vec{a}\vec{b}\vec{c}}_{\vec{d}}(\vec{e},\vec{f}) = \prod_{i=1}^k F^{a_i b_i c_i}_{d_i}(e_i, f_i), \qquad R^{\vec{a}\vec{b}}_{\vec{c}} = \prod_{i=1}^k R^{a_i b_i}_{c_i}$$
    (and identically for $A^{\vec{a}\vec{b}}_{\vec{c}}$ and $B^{\vec{a}\vec{b}}_{\vec{c}}$).
  - **When one or more factors are `GenericFusion` (e.g., $\mathrm{SU}(3) \boxtimes \mathrm{U}(1) \boxtimes \mathbb{Z}_2^f$):** Recursive **Kronecker product** (`_kron_promote(V₁, V₂, heads, tails)` in `product.jl`): a scalar from a `UniqueFusion`/`SimpleFusion` factor multiplies the `Array`/`Matrix` of the `GenericFusion` factor without increasing multiplicity rank; two `GenericFusion` factors take their tensor/Kronecker product over outer-multiplicity indices (`fusiontensor` always uses `_kron`).
- **Named Products (`NamedSector` in `TensorKitSectors.jl/src/named.jl`; `NamedSectorProduct` in `GradedArrays.jl/src/sectorproduct.jl`):** Allows semantic keys like `Sector(N = U1(2), S = SU2(1/2), pg = Z2(0))` with automatic trivial-sector promotion when fusing tensors that omit unused symmetry factors.

### GPU Architecture Warning: Block-Count Multiplication
While composite symmetries maximize **bond-dimension compression** (e.g., $\mathrm{U}(1)\boxtimes\mathrm{SU}(2)\boxtimes D_{2h}$ can shrink individual multiplicity matrix dimensions by $10\times$–$30\times$), the **number of distinct symmetry sectors on a bond multiplies** across factors ($N_{\text{sec}} \le \prod_i N_{\text{sec}, i}$)! On NVIDIA GPUs, this pushes far more blocks into **Tier 3 ($d < 16$)**, making wave-colored batched/grouped GEMM and single-sync batched/hybrid SVD **strictly mandatory** — naive per-block cuBLAS/cuSOLVER dispatch is often *slower* than CPU on multi-symmetry quantum-chemistry/Hubbard tensors!

---

## 8. Topological / Non-Invertible Fusion Categories (`FibonacciAnyon`, `IsingAnyon`, `Rep(G)`, `TambaraYamagami`)

### Algebraic & Upstream Specification
Non-invertible fusion categories generalize group representations to algebraic objects lacking group inverses ($a \otimes \bar{a} = \mathbb{1} \oplus \dots$ with non-trivial extra channels) and/or lacking integer Hilbert-space dimensions (`has_dense_cg = false`).

#### 8.1 `FibonacciAnyon` (`TensorKitSectors.jl/src/anyons.jl`, `LASyTen` `fibonacci_anyon_category`)
- **Simple Objects:** $\{\mathbb{1}, \tau\}$ (`isunit::Bool`), self-dual ($\bar{\tau} = \tau$).
- **Fusion Rule:** $\tau \otimes \tau = \mathbb{1} \oplus \tau$ (`FusionStyle = SimpleFusion()`).
- **Irrational Quantum Dimension:** $d_{\mathbb{1}} = 1$, $d_\tau = \phi = \frac{1 + \sqrt{5}}{2} \approx 1.618033988749895$.
- **$F$-Symbol (`fusionscalartype = Float64`):** Non-trivial $2\times 2$ unitary block for $F^{\tau\tau\tau}_\tau(e,f)$:
  $$F^{\tau\tau\tau}_\tau = \begin{pmatrix} \phi^{-1} & \phi^{-1/2} \\ \phi^{-1/2} & -\phi^{-1} \end{pmatrix}, \qquad \kappa_\tau = \nu_\tau = +1$$
- **$R$-Symbol (`BraidingStyle = Anyonic()`, `braidingscalartype = ComplexF64`):**
  $$R^{\tau\tau}_{\mathbb{1}} = e^{+4\pi i / 5}, \qquad R^{\tau\tau}_\tau = e^{-3\pi i / 5}, \qquad \theta_\tau = e^{4\pi i / 5}$$
  Notice $R^{\tau\tau}_c R^{\tau\tau}_c \ne 1$ — over-crossings and under-crossings are **distinct** (`TimeReversed{FibonacciAnyon}` conjugates $R$).
- **`has_dense_cg = false`:** No `fusiontensor` exists because $\phi \notin \mathbb{Z}$; dense embedding is mathematically impossible! Verification must rely on algebraic pentagon/hexagon equations (`pentagon_equation`, `hexagon_equation` in `TensorKitSectors.jl`), golden-chain exact diagonalization in the fusion-path basis, and unitarity/associativity checks.

#### 8.2 `IsingAnyon` (`TensorKitSectors.jl/src/anyons.jl`, `LASyTen` `ising_anyon_category`)
- **Simple Objects:** $\{\mathbb{1}, \sigma, \psi\}$ (`label::UInt8` $\in \{0,1,2\}$), all self-dual.
- **Fusion Rules:** $\psi \otimes \psi = \mathbb{1}$, $\sigma \otimes \psi = \sigma$, $\sigma \otimes \sigma = \mathbb{1} \oplus \psi$ (`SimpleFusion()`).
- **Irrational Quantum Dimension:** $d_{\mathbb{1}} = d_\psi = 1$, $d_\sigma = \sqrt{2}$.
- **$F$-Symbol (`Float64`):** $F^{\sigma\sigma\sigma}_\sigma = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$, $F^{\sigma\psi\sigma}_\psi = F^{\psi\sigma\psi}_\sigma = -1$, all other admissible $+1$; $\nu_\sigma = \nu_\psi = +1$.
- **$R$-Symbol (`Anyonic()`, `ComplexF64`):**
  $$R^{\sigma\sigma}_{\mathbb{1}} = e^{-i\pi/8}, \qquad R^{\sigma\sigma}_\psi = e^{+3i\pi/8}, \qquad R^{\sigma\psi}_\sigma = R^{\psi\sigma}_\sigma = -i, \qquad R^{\psi\psi}_{\mathbb{1}} = -1$$
  Ribbon twists: $\theta_{\mathbb{1}} = 1$, $\theta_\sigma = e^{i\pi/8}$, $\theta_\psi = -1$.
- **`has_dense_cg = false`:** $d_\sigma = \sqrt{2} \notin \mathbb{Z}$.
- **Related Multifusion Category (`TensorKitSectors.jl/src/multifusion.jl`):** `IsingBimodule` realizes $\mathrm{Rep}(\mathbb{Z}_2) \oplus \mathrm{Rep}(\mathbb{Z}_2)$ with bimodule $\mathrm{Vec} \cong \{\sigma\}$ (`UnitStyle = GenericUnit()`).

#### 8.3 Tambara–Yamagami Categories $\mathrm{TY}(\mathbb{Z}_N, \chi, \kappa)$ (`TambaraYamagami{N, K}` in `TensorKitSectors.jl/src/ty.jl`)
- **Simple Objects:** Invertible group elements $g \in \mathbb{Z}_N$ ($d_g = 1$, $\bar{g} = -g \bmod N$) plus one self-dual non-invertible Kramers–Wannier duality defect $m$ ($d_m = \sqrt{N}$).
- **Fusion Rules:** $g \otimes h = (g+h)\bmod N$, $g \otimes m = m \otimes g = m$, $m \otimes m = \bigoplus_{g \in \mathbb{Z}_N} g$ (`SimpleFusion()`).
- **Frobenius–Schur Sign & Complex $F$-Symbols (`ty.jl`):**
  - Type parameter `K::Bool` fixes $\kappa_m = (-1)^K \in \{+1, -1\}$.
  - Symmetric bicharacter $\chi(g, h) = e^{2\pi i g h / N}$.
  - **`BraidingStyle = NoBraiding()`** (except $N=2, K=\text{false}$ which coincides with Ising, unbraided in `ty.jl`), **`fusionscalartype = ComplexF64`**!
  - $F^{mmm}_m(e, f) = \frac{(-1)^K}{\sqrt{N}} \overline{\chi(e, f)}$, $F^{gmh}_m = \chi(g, h)$, $F^{mgm}_h = \chi(g, h)$.
- **Physics:** Non-invertible Kramers–Wannier self-duality in 1D/2D Potts, clock, and Ashkin–Teller models, SPT/anomaly-inflow boundaries, anyonic chains.
- **`has_dense_cg = false`** (when $\sqrt{N} \notin \mathbb{Z}$, and even for square $N$, `TY` is a non-group fusion category with `NoBraiding()`).

#### 8.4 Representation Categories $\mathrm{Rep}(G)$ & Twisted Group Elements $\mathrm{Vec}_G^\omega$
- **$\mathrm{Rep}(G)$ (for non-Abelian finite $G$, e.g., $\mathrm{Rep}(S_3) = \mathrm{D}_3$, $\mathrm{Rep}(D_4)$, $\mathrm{Rep}(A_4)$):**
  - Structurally **non-invertible fusion categories** (objects with $d_a > 1$ have no inverse, e.g., $2 \otimes 2 = 1 \oplus 1' \oplus 2$ in $\mathrm{Rep}(S_3)$), widely studied as non-invertible symmetries after gauging a finite group $G$ (e.g., $\mathrm{Rep}(D_4)$ and $\mathrm{Rep}(S_3)$ anyonic chains and 2D SPT/symmetry-enriched topological phases).
  - **Key Distinction from `Fib`/`Ising`/`TY`:** $\mathrm{Rep}(G)$ is Tannakian (`Bosonic()` braiding, integer $d_a$, **`has_dense_cg = true`** with explicit `fusiontensor` CGCs!).
- **Twisted Group Elements $\mathrm{Vec}_G^\omega$ (`ZNElement` in `TensorKitSectors.jl/src/groupelements.jl`):**
  - `FusionStyle = UniqueFusion()`, `BraidingStyle = NoBraiding()`, `dim = 1`, but `Fsymbol = cocycle(a,b,c) = ω(a,b,c) ∈ U(1)` (**`ComplexF64`**) encoding anomalous 1+1D symmetries / $H^3(G, U(1))$ Dijkgraaf–Witten anomalies! Even though fusion is `UniqueFusion`, nontrivial $\omega(a,b,c)$ prevents unweighted `cutensorBlockSparseContract` unless cocycle phases are pre-absorbed in Stage A.

#### 8.5 GPU Implications of Topological / Anyonic Symmetries
1. **Forced `ComplexF64` Precision:** `FibonacciAnyon` and `IsingAnyon` require `ComplexF64` whenever braiding (`Rsymbol`) occurs (including 2D PEPS, non-planar contractions, or any permutation across braided legs); `TambaraYamagami{N,K}` requires `ComplexF64` even for **strictly planar** $F$-moves (`fusionscalartype = ComplexF64`)!
   - This **immediately triggers our complex grouped-GEMM lowering path** (see Section 9.3), bypassing `CUDA.CUBLAS.gemm_grouped_batched!` (which is real-only in `CUDA.jl` v6.6 / cuBLAS).
2. **Irrational Quantum-Dimension Weighting in SVD & Norms:**
   - Norm: $\|T\|_F^2 = \sum_c d_c \|M^{(c)}\|_F^2$ with floating-point $d_c \in \{1, \phi, \sqrt{2}, \sqrt{N}\}$.
   - SVD truncation error weights singular values by $d_c \sigma_k^2$, while `maxdim` must distinguish **reduced multiplet count** $\sum_c m_c$ from **quantum bond dimension** $\sum_c d_c m_c$ (which is irrational — `round(Int, sym_dim)` is **invalid** for anyons!). Notice `symmetries_gpu/src/sector_interface.jl:138–139` already separates `sym_dim(V)::Float64` from `sym_int_dim(V)::Int` — truncation for `has_dense_cg == false` must budget against `Float64` quantum dimension or reduced multiplicity count, never integer `dim`.
3. **Dense-Free GPU Verification:** Because `has_dense_cg = false`, CI cannot run `to_dense` checks; instead, GPU kernels must be verified directly against CPU fusion-tree reference tensors plus pentagon/hexagon/associativity/unitarity invariants.

---

## 9. GPU & Multi-GPU / MPI Impact Matrix Across All Symmetry Classes

### 9.1 Master Hardware, Compression, Kernel-Path, and MPI Matrix

| Symmetry Class | Representative Sectors | `FusionStyle` / `BraidingStyle` | `symbol_eltype` / `has_dense_cg` | Typical Bond Compression vs. Dense ($\chi_{\text{dense}} / \chi_{\text{red}}$) | Block-Count & Skew Profile on NVIDIA GPUs | Primary Contraction Path on NVIDIA GPUs | Complex Path Trigger? | Stoudenmire–White MPI Boundary BW Savings (vs. Dense) |
|---|---|---|---|---|---|---|---|---|
| **1. Trivial** | `Trivial` | `Unique` / `Bosonic` | `Int` / `true` | $1\times$ | 1 giant dense block; zero skew | Dense `cuBLAS.gemm!` / `cuTENSOR.contract!` | Only if $H$ complex | $1\times$ (baseline) |
| **2. Abelian Discrete** | `Z2`, `Z3`, `Z4`, `Z_N`, $D_{2h}$ ($\mathbb{Z}_2^3$), $C_{2v}$ ($\mathbb{Z}_2^2$) | `Unique` / `Bosonic` | `Int` / `true` | $\approx 1\times$ total states; blocks shrink by $N\times$ (up to $8\times$ for $D_{2h}$) | Low–moderate block count; nearly **uniform** block sizes | **`cutensorBlockSparseContract`** directly (no F-weights!) or large-block `cuBLAS` | Only if $H$ complex | $\approx N\times$ fewer elements in dense-matrix SVD / $O(N\times)$ sparser $L/R$ envs |
| **2b. Abelian Continuous** | `U(1)` ($N$, $S^z$) | `Unique` / `Bosonic` | `Int` / `true` | $1\times$ total states; central block $\sim 4$–$8\times$ smaller | 10–30 sectors/bond; **Gaussian/binomial skew** (tail blocks tiny) | **`cutensorBlockSparseContract`** directly (cached plan, `JIT_MODE_NONE`) | Only if $H$ complex | $\sim 5$–$15\times$ sparser boundary tensors $L_b, R_b, \Psi_R, V_b$ |
| **3. Fermionic Abelian** | `FermionParity` ($\mathbb{Z}_2^f$), `FermionNumber` ($\mathrm{U}(1)_f$), $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1) \boxtimes D_{2h}$ | `Unique` / `Fermionic` | `Int` / `true` | Same as underlying Abelian group (plus eliminates 2D JW MPO bloat) | Same as $\mathbb{Z}_2$/$\mathrm{U}(1)$/$D_{2h}$; parity splits sectors cleanly | Stage-A pre-signed blocks (zero extra GPU cost) $\to$ **`cutensorBlockSparseContract`** | Only if $H$ complex | Same as Abelian + eliminates long JW MPO bond dim $w$ in 2D |
| **4a. Multiplicity-Free Semi-Direct** | `O(2)` / `CU(1)` | `Simple` / `Bosonic` | `Float64` / `true` | $\sim 1.8$–$2.0\times$ over $\mathrm{U}(1)$ ($\sim 2\times$ states/multiplet for $j>0$) | Moderate block count; Gaussian skew in $j$ | Stage-A weight absorption OR wave-colored **`CUDA.CUBLAS.gemm_grouped_batched!`** | Only if $H$ complex | $\sim 3$–$4\times$ over $\mathrm{U}(1)$ ($\sim 20$–$50\times$ vs dense) |
| **4b. Multiplicity-Free Continuous** | `SU(2)`, `FermionSpin`, `SO(4)` ($\mathrm{SU}(2)^2$) | `Simple` / `Bosonic` or `Fermionic` | `Float64` / `true` | $\mathrm{SU}(2)$: **$3$–$4.5\times$**; $\mathrm{SO}(4)$: **$6$–$10\times$** | **Severe power-law skew**: $j \in \{0,\frac{1}{2},1\}$ dominate FLOPs; high-$j$ tail spawns $10^2$–$10^4$ tiny blocks | 3-tier hybrid: Tier-1 `cuBLAS`/`cuTENSOR`, Tier-2/3 wave-colored **`gemm_grouped_batched!`** (real) | Only if $H$ / TEBD complex | **$\sim 10$–$20\times$** ($\mathrm{SU}(2)$) to **$\sim 40$–$100\times$** ($\mathrm{SO}(4)$) boundary BW reduction |
| **5. Non-Abelian Finite Groups** | `D_N` ($N\ge 3$), `S_3`, `S_4` (`Simple`); `A_4`, `Heisenberg{N}` (`Generic`) | `Simple` or `Generic` / `Bosonic` | `Float64` (`D_N, S_4, A_4`); **`ComplexF64`** (`Heis{N}`) / `true` | $\sim 1.5$–$3\times$ ($d_a \in \{1, 2, 3\}$) | Small fixed sector count ($3$–$11$); mild-to-moderate skew; `A_4` adds OM $2\times$ fan-in | Wave-colored **`gemm_grouped_batched!`** (`Float64`); complex lowering for `Heisenberg{N}` | **Yes** for `Heisenberg{N}` | $\sim 2$–$9\times$ boundary BW reduction |
| **6. Higher-Rank Lie Groups (OM)** | `SU(N)` ($N\ge 3$), `SO(N\ge 5)`, `Sp(2N)`, `G_2` | `Generic` / `Bosonic` | `Float64` (GT/QSpace real gauge); `ComplexF64` (complex bases/$H$) / `true` | **Extreme: $5$–$30\times$+** ($\mathrm{SU}(3)$ $\sim 6$–$12\times$, $\mathrm{SU}(4)$ $\sim 15$–$30\times$) | **Extreme block-count explosion** from rank-4 $F$-symbols & OM vertices $\mu$; heavy tail of tiny $m_c$ blocks | Fused Stage-A OM-recoupling + wave-colored **`gemm_grouped_batched!`**; host-cached `SUNRepresentations`/`packed_v1` F/R tables | If complex basis / $H$ / TEBD | **Massive: $30$–$500\times$** smaller $L/R/\Psi_R/V_b$ buffers; higher metadata ratio |
| **7. Composite Products ($\boxtimes$)** | $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1)_N \boxtimes \mathrm{SU}(2)_S \boxtimes D_{2h}$ | `mapreduce(&)` (usually `Simple` or `Generic`) / `Fermionic` | Promoted product / `true` | **Highest practical in QC/Hubbard: $8$–$25\times$** | **Multiplicative block-count explosion** ($N_{\text{sec}} \approx \prod N_i$); majority of blocks land in Tier-3 ($d < 16$) | Wave-colored **`gemm_grouped_batched!`** (critical — single-block dispatch stalls!); Tier-3 CPU/batched SVD | If any factor or $H$ complex | **$50$–$400\times$** smaller boundary data; metadata serialization overhead becomes visible |
| **8. Topological / Non-Invertible** | `FibonacciAnyon`, `IsingAnyon`, `TambaraYamagami{N,K}`, `ZNElement` ($\omega$) | `Simple` (or `Unique` for `ZNElement`) / `Anyonic` or `NoBraiding` | **`ComplexF64`** (`R` in Fib/Ising; `F` in TY & $\omega$) / **`false`** | Moderate ($\phi \approx 1.62\times$, $\sqrt{2}\approx 1.41\times$, $\sqrt{N}\times$) | Very few sectors ($2$–$N+1$); **large, balanced** degeneracy blocks per sector! | **Complex lowering path** (`gemm_batched!` buckets, split-real grouped GEMM, or Stage-A weight absorption $\to$ `cutensorBlockSparseContract`) | **YES (inherent!)** | $\sim 2$–$4\times$ boundary BW reduction; **irrational $d_c$** in SVD sync |

---

### 9.2 `cuTENSOR` `cutensorBlockSparseContract` vs. Wave-Colored `gemm_grouped_batched!` vs. Stage-A Weight Absorption

Every contraction in `Symmetry-cuda` executes as two stages (as implemented in `dmrg_su2_gpu/src/gpu_dmrg_engine.jl` and `dmrg_su2_gpu/ext/DMRGSU2GPUCUDAExt.jl`):
- **Stage A (Permute / Braid / Bend / Recouple):** Transforms input tensors $A, B$ into canonical bipartitioned matricized form via a pointer-free cached `PermutePlan` (`src_block_id -> [(dst_block_id, weight)]`), applying $F$-, $R$-, $A$-, $B$-symbols and fermionic signs.
- **Stage B (Weighted Block-Diagonal GEMM):** Evaluates $C_\gamma \mathrel{+}= \sum_{(\alpha,\beta)\to\gamma} w_{\alpha\beta\gamma} \operatorname{op}(A_\alpha) \operatorname{op}(B_\beta)$ over 128-byte-aligned byte arenas (`CuVector{UInt8}`).

This cleanly separates symmetries into **three hardware execution regimes**:

1. **Regime I — Direct `cuTENSOR` `cutensorBlockSparseContract` (Zero Per-Edge Weights):**
   - **Eligible Symmetries:** `Trivial`, $\mathbb{Z}_N$, $\mathrm{U}(1)$, Abelian point groups ($D_{2h}, C_{2v}, \dots$), and Abelian fermionic symmetries (`FermionParity`, `FermionNumber`, $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1) \boxtimes D_{2h}$) once fermionic permutation signs $(-1)^{p_a p_b}$ are folded into the permuted block buffers.
   - **Why:** `cutensorBlockSparseContract` accepts only **global** `alpha, beta` scalars (`libcutensor.jl:545`), `CUTENSOR_OP_IDENTITY`, and identical shared-mode section extents. Unweighted Abelian contractions satisfy all of these natively for both **`Float32/Float64` and `ComplexF32/ComplexF64`**, fusing mode permutations and block contractions in one plan!
2. **Regime II — Stage-A Weight Absorption + Canonical Block-Diagonal GEMM (`cuBLAS` / `cutensorBlockSparseContract`):**
   - **Eligible Symmetries:** **ALL** non-Abelian and anyonic symmetries (`SU(2)`, `O(2)`, `SO(4)`, `D_N`, `A_4`, `SU(N)`, `Fib`, `Ising`, `TY`) **when** all recoupling weights $F/R/A/B$ are absorbed during Stage-A matricization into canonical coupled-sector matrices $M^{(c)}$ (the `TensorKit.TensorMap` / `GradedArrays.FusedGradedMatrix` paradigm!).
   - **Key Trade-Off:** Once Stage A packs all trees sharing coupled sector $c$ into one dense matrix $M^{(c)}_A$ and $M^{(c)}_B$, Stage B has **uniform weight $w = 1$** and **one GEMM per coupled sector $c$**! For large/medium sectors ($d \ge 64$, e.g., `FibonacciAnyon`, `IsingAnyon`, large-$\chi$ low-spin $\mathrm{SU}(2)$), Stage-A absorption yields huge dense matrices ideal for `cuBLAS.gemm!` or `cutensorBlockSparseContract` (including native `ComplexF64`!). However, for high-rank tensors or multi-factor products with many tiny sectors, full Stage-A dense materialization can inflate intermediate memory traffic compared to keeping unmerged fusion-tree blocks.
3. **Regime III — Conflict-Free Wave-Colored `CUDA.CUBLAS.gemm_grouped_batched!` (Weighted Unmerged Blocks):**
   - **Eligible Symmetries:** All `SimpleFusion` and `GenericFusion` real-valued contractions (`SU(2)`, `O(2)`, `SO(4)`, `D_N`, `S_3`, `S_4`, `A_4`, `SU(N)` in real GT gauge, $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1) \boxtimes \mathrm{SU}(2) \boxtimes D_{2h}$) in the **Tier-2 / Tier-3 small-to-medium block regime** ($d < 64$).
   - **Why:** Wave coloring (grouping edges so no two ops in a wave write to the same `c_block_id`, with $\beta = 0$ on wave 1 and $\beta = 1$ on waves $>1$) lets `CUDA.CUBLAS.gemm_grouped_batched!` apply heterogeneous $(M_g, N_g, K_g)$ **and** distinct per-edge recoupling scalars `alpha_v[g] = w_g` in a **single kernel launch per wave** — avoiding extra Stage-A write amplification!

---

### 9.3 Complex-Precision (`ComplexF64`) Trigger & Grouped-GEMM Lowering Path

As verified directly in `JuliaGPU/CUDA.jl` (`lib/cublas/src/wrappers.jl:1696`, `grouped_gemm_compute_type`) and implemented in `poc_su2_gpu/ext/PoCSU2GPUCUDAExt.jl:85–119` and `dmrg_su2_gpu/ext/DMRGSU2GPUCUDAExt.jl:510–568`, **`CUDA.CUBLAS.gemm_grouped_batched!` ONLY supports real floating-point types (`Float16`, `BFloat16`, `Float32`, `Float64`) — NOT `ComplexF32` or `ComplexF64`**.

- **Symmetries that *intrinsically* force `ComplexF64` (even for real Hamiltonians):**
  1. `FibonacciAnyon` (complex `Rsymbol` = $e^{4\pi i/5}, e^{-3\pi i/5}$ whenever braiding occurs).
  2. `IsingAnyon` (complex `Rsymbol` = $e^{-i\pi/8}, e^{3i\pi/8}, -i$ whenever braiding occurs).
  3. `TambaraYamagami{N, K}` for $N \ge 3$ (complex `Fsymbol` from bicharacter $e^{2\pi i g h / N}$ even in purely planar contractions!).
  4. `HeisenbergIrrep{N}` (complex `Fsymbol` & `Rsymbol` from $\omega = e^{2\pi i/N}$).
  5. Twisted `ZNElement` with nontrivial 3-cocycle $\omega \in H^3(\mathbb{Z}_N, U(1))$.
  6. Quantum-group / modular categories (`SU(2)_k`, `SU(3)_3`, `QuantumDouble(Z_N)` in `LASyTen`).
  7. Any symmetry (`SU(2)`, `SU(N)`, `U(1)`, etc.) under complex Hamiltonians (chiral/DM interactions, magnetic flux), complex CG conventions, or real-time evolution (TEBD/TDVP).
- **Verified Complex Lowering Paths in `Symmetry-cuda`:**
  1. **Exact-Key Bucketed `CUDA.CUBLAS.gemm_batched!` (Currently implemented in `PoCSU2GPUCUDAExt.jl` & `DMRGSU2GPUCUDAExt.jl`):** Buckets Tier-2/3 ops within each wave by exact `(transA, transB, M, N, K, alpha, beta)` and dispatches `CUDA.CUBLAS.gemm_batched!` (which natively supports `ComplexF32`/`ComplexF64`).
     - *Limitation for `GenericFusion` / `Anyons` / multi-factor products:* Because distinct recoupling weights `alpha` fragment buckets, a wave with 200 distinct complex $F/R$ weights can splinter into many 1-element buckets (falling back to individual `gemm!` launches!).
  2. **Recommended Complex Upgrade #1 — Stage-A Complex Weight Absorption $\to$ `cutensorBlockSparseContract` or `alpha = 1` `gemm_batched!`:** Absorbing complex $F/R$-weights during Stage-A permute/recouple eliminates `alpha` from the bucket key (merging all same-shape blocks into one `gemm_batched!` call) or feeds `cutensorBlockSparseContract` directly (which natively supports `ComplexF64`!).
  3. **Recommended Complex Upgrade #2 — Split-Real 4M/3M `gemm_grouped_batched!` or CUDA Graph Capture:** For tiny heterogeneous complex blocks with distinct `alpha`, splitting `C_re, C_im` into real matrices enables 4 (or Gauss 3M) `Float64` `gemm_grouped_batched!` launches per wave, or capturing the entire steady-state Lanczos matvec wave sequence in a single `CUDA.@captured` graph eliminates host launch latency completely.

---

### 9.4 Stoudenmire–White Real-Space Parallel MPI Boundary Bandwidth & Canonical-SVD Synchronization

Inspecting our verified implementation in `dmrg_su2_gpu/src/dmrg_realspace_parallel.jl` (`_rsp_boundary_exchange!`, lines 328–439), each boundary exchange between a paired left rank (`rank`) and right rank (`rank + 1`) transmits exactly **6 symmetric tensors**:
- Right $\to$ Left: `Ψ_R` (site tensor, $O(d_{\text{phys}} \chi^2)$), `R_env` (right MPO environment, $O(w \chi^2)$), `W_R` (MPO site tensor, negligible $O(w^2 d_{\text{phys}}^2)$).
- Left $\to$ Right: `Ψ_R_new` ($O(d_{\text{phys}} \chi^2)$), `V_new = S_new^{-1}` (diagonal bond matrix, $O(\chi)$), `L_new_for_R` (left MPO environment, $O(w \chi^2)$).

Across all symmetry classes, this protocol yields **two decisive distributed-HPC properties**:

1. **Quadratic Boundary Bandwidth Compression ($O(\chi_{\text{red}}^2 / \chi_{\text{dense}}^2)$):**
   - Dominant MPI payload is $2 \cdot (w + d_{\text{phys}}) \cdot \sum_c m_c^2$ (for diagonal-dominated $L/R$ environments) rather than dense $2 \cdot (w + d_{\text{phys}}) \cdot \chi_{\text{dense}}^2$.
   - Because $R_{\text{comp}} = \chi_{\text{dense}} / \chi_{\text{red}}$ enters **quadratically** (and is further sparsified by charge/irrep conservation across MPO bond sectors), boundary communication shrinks by:
     - **$\mathbb{Z}_2$:** $\sim 2\times$.
     - **$\mathrm{U}(1)$:** $\sim 5$–$15\times$.
     - **$\mathrm{SU}(2)$:** $\sim 10$–$20\times$ (at equivalent physical accuracy!).
     - **$\mathrm{SO}(4)$ / $\mathrm{U}(1)\boxtimes\mathrm{SU}(2)\boxtimes D_{2h}$:** $\sim 40$–$400\times$.
     - **$\mathrm{SU}(3)$/$\mathrm{SU}(4)$:** $\sim 30$–$500\times$!
   - *Subtle Metadata Caveat:* For high-factor composite symmetries ($\mathbb{Z}_2^f \boxtimes \mathrm{U}(1) \boxtimes \mathrm{SU}(2) \boxtimes D_{2h}$) or `GenericFusion` ($\mathrm{SU}(N\ge 3)$) at small $\chi$, the serialized fusion-tree/block-table metadata can become a non-trivial fraction of the tiny `V_new` or `Ψ_R` payload; compact integer/byte encoding of `SymSpace` + `FusionTree` descriptors (avoiding Julia `Serialization` overhead) is essential for low-latency MPI/NCCL transfers.
2. **Canonical-SVD Structural Synchronization Across All Symmetry Classes:**
   - As documented in `ITensor/ITensorParallel.jl/src/mpisumterm.jl` and solved in `dmrg_su2_gpu/src/dmrg_realspace_parallel.jl:380–420`, independent SVDs on two ranks can diverge in kept sector multiplicities due to floating-point tie-breaking on degenerate singular values — corrupting distributed block-sparse index structures.
   - Our Stoudenmire–White boundary protocol guarantees **100% identical sector structures on both ranks** by executing **one single canonical $d_c$-weighted SVD on the left partner** (`rank`), normalizing $\sum_c d_c \|S^{(c)}\|_F^2 = 1$, computing the exact per-sector inverse $V_{\text{new}}^{(c)} = (S_{\text{new}}^{(c)})^{-1}$ (regularized at `v_reg = 1e-12`), and sending `(Ψ_R_new, V_new, L_new_for_R)` directly to the right partner!
   - **Generalization Requirements Beyond $\mathrm{SU}(2)$:**
     - **Non-Self-Dual Sectors ($\mathbb{Z}_{N \ge 3}$, $\mathrm{U}(1)$, $\mathrm{SU}(N \ge 3)$, $A_4$):** `V_new = S_new^{-1}` must preserve exact leg arrow duality (`codomain = [V_bond(false)]`, `domain = [V_bond(false)]` in `TensorKit`/`Symmetry-cuda` convention where domain is implicitly dualized) so contracting `Ψ_L · V_b · Ψ_R` never swaps $q \leftrightarrow \bar{q}$!
     - **Fermionic Sectors ($\mathbb{Z}_2^f \boxtimes G$):** `S_new` and `V_new` are strictly parity-even ($p = 0$, diagonal in sector $c$), so inverting $S_b$ introduces **zero** fermionic sign ambiguity, while `permute_and_bend(svd_res.Vt, [1, 2], [3])` must consistently apply the fermionic twist $\theta_a = (-1)^{p_a}$ and swap signs on both boundary tensors.
     - **GenericFusion ($\mathrm{SU}(N \ge 3)$, $A_4$):** Each coupled sector matrix $M^{(c)}$ stacks all `(f_cod, f_dom)` fusion-tree pairs including outer-multiplicity vertices $\mu \in \{1..N^c_{ab}\}$. SVD decomposes $M^{(c)} = U^{(c)} S^{(c)} (V^{(c)})^\dagger$ **without ever touching or splitting outer-multiplicity channels** — `S_new` remains purely diagonal in coupled sector $c$ (`ncod=1, ndom=1`, trivial fusion tree with no vertices!), so `invert_singular_values` works unchanged!
     - **Topological / Anyonic Sectors (`Fib`, `Ising`, `TY`):** Global truncation weight uses `Float64` quantum dimension $d_c \in \{1, \phi, \sqrt{2}, \sqrt{N}\}$; `maxdim` must cap either reduced multiplicity count $\sum_c m_c$ or `Float64` total quantum dimension $\sum_c d_c m_c$ deterministically on the left partner, and `norm(S_new)^2 = sum(d_c * ||S^{(c)}||_F^2)` must remain exact in `Float64` even when tensor entries are `ComplexF64`.

---

## 10. Actionable Roadmap for `symmetries_gpu`

Building directly on the trait scaffold already started in `symmetries_gpu/src/sector_interface.jl`:

1. **Immediate Core Sector Suite (Tier 1 — Covers >95% of Condensed Matter, DMRG, and Quantum Chemistry):**
   - Implement/bridge: `Trivial`, `ZNIrrep{N}`, `U1Irrep`, `FermionParity` (`fℤ₂`), `SU2Irrep`, `CU1Irrep` (`O(2)`), `DNIrrep{N}` (`D3`=$S_3$, `D4`), `ProductSector` (enabling `FermionNumber`, `FermionSpin`, `SO(4)`, `D_{2h}`=$\mathbb{Z}_2^3$, `C_{2v}`=$\mathbb{Z}_2^2$, and $\mathbb{Z}_2^f \boxtimes \mathrm{U}(1)_N \boxtimes \mathrm{SU}(2)_S \boxtimes D_{2h}$).
   - Provide zero-overhead conversion/delegation adapters to `TensorKitSectors.jl` and `SUNRepresentations.jl` (for `SU(3)`/`SU(N)` `GenericFusion`) rather than duplicating Clebsch–Gordan generators.
2. **Topological & GenericFusion Verification Suite (Tier 2):**
   - Include `FibonacciAnyon`, `IsingAnyon`, `TambaraYamagami{N,K}` (`has_dense_cg = false`, `ComplexF64`), `A4Irrep` (tiny 4-sector `GenericFusion` smoke test!), and `SU3Irrep` ($\mathbf{8}\otimes\mathbf{8}\to 2\cdot\mathbf{8}$ outer multiplicity).
3. **Trait-Dispatched GPU Execution Planner (Tier 3):**
   - Dispatch Stage B automatically from `(fusion_style(S), braiding_style(S), T)`:
     - `UniqueFusion` (including pre-signed `Fermionic` and excluding nontrivial 3-cocycle `ZNElement`) $\to$ **`cuTENSOR` `cutensorBlockSparseContract`** (both real and complex, cached plans, `JIT_MODE_NONE`).
     - `SimpleFusion` / `GenericFusion` + real `Float32`/`Float64` $\to$ **3-tier hybrid** (Tier-1 `cuBLAS`/`cuTENSOR`, Tier-2/3 wave-colored `CUDA.CUBLAS.gemm_grouped_batched!`).
     - `SimpleFusion` / `GenericFusion` + `ComplexF32`/`ComplexF64` (including all braided anyons & `TY`) $\to$ **Stage-A weight absorption $\to$ `cutensorBlockSparseContract` / `alpha=1` `gemm_batched!`** (or split-real grouped GEMM / CUDA Graph capture for tiny-block regimes).
4. **Generalize `dmrg_realspace_parallel.jl` to `SymTensor{S, T}`:**
   - Replace `SU2Tensor`/`SU2Space` type annotations with `SymTensor{S, T}`/`SymSpace{S}`, replace hardcoded `(2c+1)` SVD weights with `sector_dim(c)::Float64`, and verify non-self-dual (`U(1)`, `Z_3`, `SU(3)`), fermionic (`fU1`, `fSU2`), and irrational-dimension (`Fib`, `Ising`) Stoudenmire–White boundary exchanges on CPU CI before multi-GPU bring-up.
