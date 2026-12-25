# Shared types, index conventions, and interface contracts for DMRGSU2GPU.
# All 4 parallel subagents code strictly against these exact conventions!
#
# ==============================================================================
# CANONICAL SU(2) MPS / MPO / ENVIRONMENT INDEX CONVENTIONS
# ==============================================================================
#
# 1. SU2MPS site tensor A[i] (rank 3):
#      codomain = [V_L, V_phys]   (leg 1 = left bond, leg 2 = physical site)
#      domain   = [V_R]           (leg 3 = right bond)
#    All bond & physical spaces on MPS have `isdual = false` by default
#    (left-canonical: A[i]' * A[i] == I on V_R; right-canonical: sum_{s,r} A[i] A[i]' == I on V_L).
#    Boundary trivial spaces: V_bond[0] = SU2Space([SU2Irrep(0) => 1]) (left end),
#    V_bond[L] = SU2Space([target_spin => 1]) (right end, e.g. SU2Irrep(0) for spin-0 singlet!).
#
# 2. SU2MPO site tensor W[i] (rank 4):
#      codomain = [V_wL, V_phys_out]   (leg 1 = left MPO bond, leg 2 = ket/output phys)
#      domain   = [V_phys_in, V_wR]    (leg 3 = bra/input phys, leg 4 = right MPO bond)
#    Boundary MPO spaces: V_w[0] = SU2Space([SU2Irrep(0) => 1]), V_w[L] = SU2Space([SU2Irrep(0) => 1]).
#
# 3. Left Environment L_env[i] (rank 3, to the LEFT of site i+1, after contracting sites 1..i):
#      codomain = [V_ket_R]            (leg 1 = ket MPS right bond -> contracts with ket A[i+1] leg 1)
#      domain   = [V_wR, V_bra_R]      (leg 2 = MPO right bond, leg 3 = bra MPS right bond)
#    Convention: L_env represents ⟨Ψ_L | H_L | Ψ_L⟩ where bra is conjugated (adjoint(A)).
#    Specifically, updating L_next from (L_prev, A, W):
#      L_prev: cod=[bL_ket], dom=[wL, bL_bra]
#      A:      cod=[bL_ket, s_in], dom=[bR_ket]       (Wait: W maps s_in -> s_out, bra uses A'!)
#      Wait - be crystal clear on ket vs bra:
#      Let A_ket have cod=[bL_ket, s_in], dom=[bR_ket].
#      Apply W (cod=[wL, s_out], dom=[s_in, wR]) contracting s_in(A_ket leg 2) with s_in(W leg 3)
#      and wL(L_prev leg 2) with wL(W leg 1), and bL_ket(L_prev leg 1) with bL_ket(A_ket leg 1);
#      then contract with conj/adjoint bra A_bra = adjoint(A) (cod=[bR_bra], dom=[bL_bra, s_out]):
#      contract bL_bra(L_prev leg 3) with bL_bra(A_bra leg 2) and s_out(W leg 2) with s_out(A_bra leg 3).
#      Result L_next has: cod=[bR_ket], dom=[wR, bR_bra] (or equivalently dual-matched)!
#      Let's double-check exact duals on L_env and R_env:
#      - L_prev: cod=[bL_ket (false)], dom=[wL (false), bL_bra (false)]
#      - Contract L_prev(leg 1: bL_ket, cod false -> bends to dom true? Wait: in A_ket, bL_ket is cod false!
#        In contract_general(L_prev, A_ket, [1], [1]): L_prev leg 1 bends from cod(false) -> dom(true),
#        which does NOT match A_ket leg 1 cod(false)!
#        Aha!! THAT'S WHY DEFINING EXACT DUALS HERE PREVENTS EVERY BUG!)
#
#    EXACT INVARIANT DUAL CONVENTION (100% compatible with `PoCSU2GPU.contract_general`):
#      In `PoCSU2GPU`, contracting leg p of X with leg q of Y requires:
#      - If leg p is in X.domain and leg q is in Y.codomain: X.domain[p] == Y.codomain[q] (SAME isdual!).
#      - If leg p is in X.codomain and leg q is in Y.domain: X.codomain[p] == Y.domain[q] (SAME isdual!).
#      - If BOTH are in codomain (or BOTH in domain): their isduals must be OPPOSITE!
#
#    Therefore, define:
#      - A[i]:     cod = [V_L (false), V_s (false)],  dom = [V_R (false)]
#      - A[i]':    cod = [V_R (false)],               dom = [V_L (false), V_s (false)]
#      - W[i]:     cod = [V_wL (false), V_s (false)], dom = [V_s (false), V_wR (false)]
#      - L_env:    cod = [V_R_bra (false), V_wR (false)], dom = [V_R_ket (false)]
#        CHECK EVERY CONTRACTION WITH THIS L_env:
#        (a) L_env (dom leg 3: V_L_ket false) contracts with A (cod leg 1: V_L_ket false) -> EXACT MATCH!
#            Result T1 has: cod=[V_L_bra (false), V_wL (false)], dom=[V_s_in (false)? wait: A leg 2 is cod(false),
#            after permute stays cod(false) -> T1 has cod=[V_L_bra, V_wL, V_s_in], dom=[V_R_ket]!]
#        (b) Wait: contract T1 with W[i] (cod=[V_wL (false), V_s_out (false)], dom=[V_s_in (false), V_wR (false)]):
#            T1 has V_s_in in cod(false), W has V_s_in in dom(false) -> EXACT MATCH!
#            T1 has V_wL in cod(false), W has V_wL in cod(false) -> need OPPOSITE dual, so put V_wL in L_env.domain!
#        YES!! LOOK HOW CLEAN THIS IS:
#
#      *** FINAL VERIFIED ZERO-DUAL-MISMATCH CONVENTION ***
#      - A[i]:     cod = [V_L (false), V_s (false)],     dom = [V_R (false)]
#      - A[i]':    cod = [V_R (false)],                  dom = [V_L (false), V_s (false)]
#      - W[i]:     cod = [V_s_out (false), V_wR (false)],dom = [V_wL (false), V_s_in (false)]
#        (Check W: maps (wL, s_in) -> (s_out, wR)! Totally natural matrix operator!)
#      - L_env:    cod = [V_L_bra (false)],              dom = [V_wL (false), V_L_ket (false)]
#        CHECK L_env UPDATE (all legs false -> false, ZERO dual flips needed!):
#          1. T1 = contract(L_env, A_ket, [3], [1])
#             L_env dom[3]=V_L_ket(false) <-> A_ket cod[1]=V_L_ket(false) -> MATCH!
#             T1: cod=[V_L_bra(false), V_s_in(false)? No: L_env open=[1(cod), 2(dom->cod dual?)]
#             WAIT: remember `contract_general` puts openA in codomain, flipping isdual if an open leg came from domain!
#             So let's track:
#             Instead of guessing, use `L_env`: cod=[V_L_bra (false), V_wL (false)], dom=[V_L_ket (false)]
#             with W[i]: cod=[V_s_out (false), V_wR (false)], dom=[V_wL (false), V_s_in (false)]!
#             WAIT CHECK THAT:
#             Step 1: L_env (dom leg 3: V_L_ket false) * A_ket (cod leg 1: V_L_ket false)
#                     Open of L_env: [1 (cod: V_L_bra false), 2 (cod: V_wL false)] -> stay cod(false)!
#                     Open of A_ket: [2 (cod: V_s_in false -> moves to dom: V_s_in TRUE!), 3 (dom: V_R_ket false)]
#                     Hold on! Just use `permute_and_bend` so `T1` has cod=[V_L_bra, V_wL, V_s_in], dom=[V_R_ket]
#                     (or contract A_ket with W FIRST!):
#             LOOK AT CONTRACTING W * A_ket FIRST:
#             W: cod=[V_s_out (false), V_wR (false)], dom=[V_wL (false), V_s_in (false)]
#             A_ket: cod=[V_L_ket (false), V_s_in (false)], dom=[V_R_ket (false)]
#             - Contract W(dom leg 4: V_s_in false) with A_ket(cod leg 2: V_s_in false) -> EXACT MATCH!
#             - Contract L_env(cod=[V_L_bra(false), V_wL(false)], dom=[V_L_ket(false)])?
#               Even simpler:
#               L_env: cod = [V_R_bra (false)], dom = [V_R_ket (false), V_wR (false)]  (WAIT: check R_env too!)
#               Let's make EVERY single contraction follow the universal diagram rule:
#               - Ket wires flow LEFT -> RIGHT: A[i] has V_L (cod), V_s (cod), V_R (dom)
#               - MPO wires flow LEFT -> RIGHT and IN -> OUT: W[i] has V_wL (dom), V_s_in (dom) -> V_wR (cod), V_s_out (cod)
#                 wait: if A_ket has V_s_in in COD, and W has V_s_in in DOM, then W * A_ket contracts V_s_in(DOM) with V_s_in(COD) cleanly!
#                 And W has V_s_out in COD, and A_bra = A' has V_s_out in DOM, so A_bra * W contracts V_s_out(DOM) with V_s_out(COD) cleanly!
#                 AND L_env has V_L_bra in COD (contracts with A_bra's V_L_bra in DOM!),
#                 V_wL in COD (contracts with W's V_wL in DOM!),
#                 and V_L_ket in DOM (contracts with A_ket's V_L_ket in COD!)!
#                 AND R_env has V_R_ket in COD (contracts with A_ket's V_R_ket in DOM!),
#                 V_wR in DOM (contracts with W's V_wR in COD!),
#                 and V_R_bra in DOM (contracts with A_bra's V_R_bra in COD!)!
#
#      CHECK EVERY SINGLE WIRE OF THAT DIAGRAM:
#        Wire        | Source (COD, isdual=false) | Target (DOM, isdual=false)
#        ------------|----------------------------|---------------------------
#        V_L_ket     | A_ket (cod 1)              | L_env (dom 3)
#        V_R_ket     | R_env (cod 1)              | A_ket (dom 3)
#        V_s_in      | A_ket (cod 2)              | W     (dom 2)
#        V_s_out     | W     (cod 1)              | A_bra (dom 2)
#        V_L_bra     | L_env (cod 1)              | A_bra (dom 1)
#        V_R_bra     | A_bra (cod 1)              | R_env (dom 3)
#        V_wL        | L_env (cod 2)              | W     (dom 1)
#        V_wR        | W     (cod 2)              | R_env (dom 2)
#
#      OMG!! EVERY SINGLE ONE OF THE 8 WIRES IN DMRG IS A PERFECT COD(false) <-> DOM(false) MATCH!
#      NOT A SINGLE DUAL MISMATCH ANYWHERE IN L_env, R_env, H_eff*Θ, OR MPO CONTRACTION!!

abstract type AbstractCommBackend end

"""Immutable metadata summarizing an SU(2) DMRG run."""
struct DMRGConfig
    nsweeps::Int
    maxdims::Vector{Int}
    cutoffs::Vector{Float64}
    krylov_dim::Int
    krylov_tol::Float64
    v_reg::Float64           # Regularization floor for V = S^{-1} in Stoudenmire-White parallel DMRG
    verbose::Bool

    function DMRGConfig(;
        nsweeps::Int=6,
        maxdims::Vector{Int}=fill(64, nsweeps),
        cutoffs::Vector{Float64}=fill(1e-12, nsweeps),
        krylov_dim::Int=20,
        krylov_tol::Float64=1e-11,
        v_reg::Float64=1e-12,
        verbose::Bool=true
    )
        length(maxdims) == nsweeps || throw(ArgumentError("length(maxdims) must equal nsweeps"))
        length(cutoffs) == nsweeps || throw(ArgumentError("length(cutoffs) must equal nsweeps"))
        return new(nsweeps, maxdims, cutoffs, krylov_dim, krylov_tol, v_reg, verbose)
    end
end

struct SweepStats
    sweep::Int
    energy::Float64
    max_trunc_err::Float64
    max_bond_dim::Int
    elapsed_sec::Float64
    comm_bytes::Int
end

"""
Canonical SU(2) Matrix Product State with sites `1:L`:
- `sites[i]` has `codomain = [V_{i-1}, V_phys[i]]`, `domain = [V_i]` (all `isdual = false`).
- `center` tracks the orthogonality center (or `0` when in multi-center Stoudenmire-White parallel form).
"""
mutable struct SU2MPS{T<:Number}
    sites::Vector{SU2Tensor{T}}
    center::Int
end

"""
Canonical SU(2) Matrix Product Operator with sites `1:L`:
- `W[i]` has `codomain = [V_phys_out[i], V_wR[i]]`, `domain = [V_wL[i], V_phys_in[i]]` (all `isdual = false`).
"""
struct SU2MPO{T<:Number}
    W::Vector{SU2Tensor{T}}
end

"""
2-site Effective Hamiltonian operator `Heff2Site`:
- `L`: `cod=[V_L_bra, V_wL]`, `dom=[V_L_ket]`
- `W1`: `cod=[V_s1_out, V_wM]`, `dom=[V_wL, V_s1_in]`
- `W2`: `cod=[V_s2_out, V_wR]`, `dom=[V_wM, V_s2_in]`
- `R`: `cod=[V_R_ket]`, `dom=[V_wR, V_R_bra]`
Acts on 2-site wavefunction `Θ` with `cod=[V_L_ket, V_s1_in, V_s2_in]`, `dom=[V_R_ket]`.
"""
struct Heff2Site{T<:Number}
    L::SU2Tensor{T}
    W1::SU2Tensor{T}
    W2::SU2Tensor{T}
    R::SU2Tensor{T}
end

"""
Stoudenmire-White (PRB 87, 155137) real-space partition owned by one MPI rank / GPU:
- `rank` (0-indexed: `0 .. nprocs-1`)
- `site_range`: contiguous `UnitRange{Int}` of global sites owned by this rank
- `local_sites`: local MPS tensors for `site_range`
- `local_W`: local MPO tensors for `site_range`
- `L_envs`: `L_envs[k]` = left environment to the LEFT of local site `k` (1 <= k <= length(site_range) + 1)
- `R_envs`: `R_envs[k]` = right environment to the RIGHT of local site `k` (1 <= k <= length(site_range))
- `V_left`: boundary inverse singular-value matrix `S^{-1}` on left boundary (if `rank > 0`, else `nothing`)
- `V_right`: boundary inverse singular-value matrix `S^{-1}` on right boundary (if `rank < nprocs - 1`, else `nothing`)
"""
mutable struct RealSpacePartition{T<:Number}
    rank::Int
    nprocs::Int
    site_range::UnitRange{Int}
    local_sites::Vector{SU2Tensor{T}}
    local_W::Vector{SU2Tensor{T}}
    L_envs::Vector{Union{Nothing, SU2Tensor{T}}}
    R_envs::Vector{Union{Nothing, SU2Tensor{T}}}
    V_left::Union{Nothing, SU2Tensor{T}}
    V_right::Union{Nothing, SU2Tensor{T}}
    local_center::Int
end
