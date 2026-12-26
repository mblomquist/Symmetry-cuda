# Generic Multi-Symmetry Serial 2-Site DMRG Engine for SymmetryCUDA.
#
# Supports every symmetry class implementing `AbstractSector`:
#   - Abelian (`UniqueFusion`, `Bosonic`): Trivial, Z_N, U(1)
#   - Fermionic (`Fermionic` braiding): FermionParity, FermionNumber, HubbardSU2, ...
#   - Non-Abelian Multiplicity-Free (`SimpleFusion`, `Bosonic`): D_N/S_3, O(2), SU(2), SO(4)
#   - Non-Abelian Outer-Multiplicity (`GenericFusion`, `Bosonic`): SU(3)
#   - Topological / Non-Invertible (`SimpleFusion`, `Anyonic`): FibonacciAnyon, IsingAnyon
#   - Composite Direct Products: ProductSector{Tuple{S1, S2, ...}}
#
# Canonical 8-wire zero-dual-mismatch convention (all spaces `isdual = false`):
#   - MPS site A[i]: cod = [V_L, V_s],          dom = [V_R]
#   - MPS bra A[i]': cod = [V_R],               dom = [V_L, V_s]
#   - MPO site W[i]: cod = [V_s_out, V_wR],     dom = [V_wL, V_s_in]
#   - Left env L:    cod = [V_L_bra, V_wL],     dom = [V_L_ket]
#   - Right env R:   cod = [V_R_ket],           dom = [V_wR, V_R_bra]
#   - 2-site Θ:      cod = [V_L, V_s1, V_s2],   dom = [V_R]

# ==============================================================================
# 1. Generic Symmetry-Agnostic DMRG Types
# ==============================================================================

"""
Canonical symmetry-preserving Matrix Product State with sites `1:L`:
- `sites[i]` has `codomain = [V_{i-1}, V_phys[i]]`, `domain = [V_i]` (all `isdual = false`).
- `center` tracks the orthogonality center (`1..L`, or `0` in multi-center parallel form).
"""
mutable struct SymMPS{S<:AbstractSector, T<:Number}
    sites::Vector{SymTensor{S, T}}
    center::Int
end

"""
Canonical symmetry-preserving Matrix Product Operator with sites `1:L`:
- `W[i]` has `codomain = [V_phys_out[i], V_wR[i]]`, `domain = [V_wL[i], V_phys_in[i]]` (all `isdual = false`).
"""
struct SymMPO{S<:AbstractSector, T<:Number}
    W::Vector{SymTensor{S, T}}
end

"""
2-site Effective Hamiltonian operator `SymHeff2Site{S, T}`:
- `L`:  `cod=[V_L_bra, V_wL]`,    `dom=[V_L_ket]`
- `W1`: `cod=[V_s1_out, V_wM]`,   `dom=[V_wL, V_s1_in]`
- `W2`: `cod=[V_s2_out, V_wR]`,   `dom=[V_wM, V_s2_in]`
- `R`:  `cod=[V_R_ket]`,          `dom=[V_wR, V_R_bra]`
Acts on 2-site wavefunction `Θ` with `cod=[V_L_ket, V_s1_in, V_s2_in]`, `dom=[V_R_ket]`.
"""
struct SymHeff2Site{S<:AbstractSector, T<:Number}
    L::SymTensor{S, T}
    W1::SymTensor{S, T}
    W2::SymTensor{S, T}
    R::SymTensor{S, T}
end

# ==============================================================================
# 2. Boundary Environments & Identity Helper
# ==============================================================================

"""
    sym_left_boundary_env(::Type{T}, V_ket::SymSpace{S}, V_w::SymSpace{S}) -> SymTensor{S, T}

Construct left boundary environment `L` with `codomain = [V_ket, V_w]`, `domain = [V_ket]`
initialized to the identity on `V_ket` coupled to the unit sector `sector_unit(S)` of `V_w`.
"""
function sym_left_boundary_env(
    ::Type{T}, V_ket::SymSpace{S}, V_w::SymSpace{S}
) where {S<:AbstractSector, T<:Number}
    u = sector_unit(S)
    sym_mult(V_w, u) >= 1 || throw(ArgumentError("Left boundary V_w must contain unit sector $u"))
    L = SymTensor{S, T}([V_ket, V_w], [V_ket]; zero_init=true)
    for bm in L.blocks
        fc = bm.f_cod
        fd = bm.f_dom
        if length(fc.uncoupled) == 2 && length(fd.uncoupled) == 1 &&
           fc.uncoupled[1] == fd.uncoupled[1] && fc.uncoupled[2] == u
            M = sym_block_tensor(L, bm) # shape (m_a, m_w0, m_a)
            for a in 1:size(M, 1)
                M[a, 1, a] = one(T)
            end
        end
    end
    return L
end

"""
    sym_right_boundary_env(::Type{T}, V_ket::SymSpace{S}, V_w::SymSpace{S}) -> SymTensor{S, T}

Construct right boundary environment `R` with `codomain = [V_ket]`, `domain = [V_w, V_ket]`
initialized to the identity on `V_ket` coupled to the unit sector `sector_unit(S)` of `V_w`.
"""
function sym_right_boundary_env(
    ::Type{T}, V_ket::SymSpace{S}, V_w::SymSpace{S}
) where {S<:AbstractSector, T<:Number}
    u = sector_unit(S)
    sym_mult(V_w, u) >= 1 || throw(ArgumentError("Right boundary V_w must contain unit sector $u"))
    R = SymTensor{S, T}([V_ket], [V_w, V_ket]; zero_init=true)
    for bm in R.blocks
        fc = bm.f_cod
        fd = bm.f_dom
        if length(fc.uncoupled) == 1 && length(fd.uncoupled) == 2 &&
           fd.uncoupled[1] == u && fd.uncoupled[2] == fc.uncoupled[1]
            M = sym_block_tensor(R, bm) # shape (m_a, m_w0, m_a)
            for a in 1:size(M, 1)
                M[a, 1, a] = one(T)
            end
        end
    end
    return R
end

function _sym_identity_tensor(::Type{T}, V::SymSpace{S}) where {S<:AbstractSector, T<:Number}
    Id = SymTensor{S, T}([V], [V]; zero_init=true)
    for bm in Id.blocks
        if bm.f_cod == bm.f_dom
            M = sym_block_matrix(Id, bm)
            n = min(size(M, 1), size(M, 2))
            for a in 1:n
                M[a, a] = one(T)
            end
        end
    end
    return Id
end

# ==============================================================================
# 3. Planar Zero-Swap Host-BLAS Environment & Heff Contractions
# ==============================================================================
# `Fermionic` non-`GenericFusion` and `Anyonic` 1D DMRG contractions execute via this
# zero-swap planar host-BLAS path (using only F-symbols and zero R-symbols) to avoid
# non-planar Koszul/braiding leg crossings in the 1D chain diagram and to guarantee exact
# Hermiticity of H_eff for non-symmetric `Anyonic` categories where R^{ba} R^{ab} != I.

@inline _use_planar_dmrg_contraction(::Type{S}) where {S<:AbstractSector} =
    (braiding_style(S) isa Anyonic) ||
    (braiding_style(S) isa Fermionic && !(fusion_style(S) isa GenericFusion))

function _planar_update_left_env(
    L::SymTensor{S, T},
    A::SymTensor{S, T},
    W::SymTensor{S, T}
) where {S<:AbstractSector, T<:Number}
    V_R = A.domain[1]
    V_wR = W.codomain[2]
    L_next = SymTensor{S, T}([V_R, V_wR], [V_R]; req_align=L.req_align, zero_init=true)

    L_map = Dict{Tuple{S, S, S}, Int}() # (a', w, a) -> idx
    for (i, bm) in enumerate(L.blocks)
        L_map[(bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2], bm.f_dom.uncoupled[1])] = i
    end
    A_by_a = Dict{S, Vector{Tuple{S, S, Int}}}() # a -> [(s, b, idx)]
    A_map = Dict{Tuple{S, S, S}, Int}()          # (a', s', b') -> idx
    for (i, bm) in enumerate(A.blocks)
        a, s = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        b = bm.f_dom.uncoupled[1]
        push!(get!(A_by_a, a, Tuple{S, S, Int}[]), (s, b, i))
        A_map[(a, s, b)] = i
    end
    W_by_ws = Dict{Tuple{S, S}, Vector{Tuple{S, S, S, Int}}}() # (w, s) -> [(s', w', c, idx)]
    for (i, bm) in enumerate(W.blocks)
        sp, wp = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        w, s = bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2]
        c = bm.f_cod.coupled
        push!(get!(W_by_ws, (w, s), Tuple{S, S, S, Int}[]), (sp, wp, c, i))
    end
    out_map = Dict{Tuple{S, S, S}, Int}() # (b', w', b) -> idx
    for (i, bm) in enumerate(L_next.blocks)
        out_map[(bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2], bm.f_dom.uncoupled[1])] = i
    end

    for ((ap, w, a), idxL) in L_map
        a_list = get(A_by_a, a, nothing)
        a_list === nothing && continue
        ML = sym_block_tensor(L, L.blocks[idxL]) # (m_ap, m_w, m_a)
        m_ap, m_w, m_a = size(ML)
        ML_mat = reshape(ML, m_ap * m_w, m_a)

        for (s, b, idxA) in a_list
            w_list = get(W_by_ws, (w, s), nothing)
            w_list === nothing && continue
            MA = sym_block_tensor(A, A.blocks[idxA]) # (m_a, m_s, m_b)
            _, m_s, m_b = size(MA)

            # T1[ap, w, s, b] = sum_a ML[ap, w, a] * MA[a, s, b]
            T1 = reshape(ML_mat * reshape(MA, m_a, m_s * m_b), m_ap, m_w * m_s, m_b)
            T1_ws = reshape(permutedims(T1, (2, 1, 3)), m_w * m_s, m_ap * m_b)

            for (sp, wp, c, idxW) in w_list
                f1 = sector_Fsymbol(ap, w, s, b, a, c)
                abs(f1) <= 1e-15 && continue

                MW = sym_block_tensor(W, W.blocks[idxW]) # (m_sp, m_wp, m_w, m_s)
                m_sp, m_wp = size(MW, 1), size(MW, 2)
                MW_mat = reshape(MW, m_sp * m_wp, m_w * m_s)

                T2_raw = reshape(MW_mat * T1_ws, m_sp, m_wp, m_ap, m_b)
                T2_mat = reshape(permutedims(T2_raw, (3, 1, 2, 4)), m_ap * m_sp, m_wp * m_b)

                for bp in sector_fusion(ap, sp)
                    idxAp = get(A_map, (ap, sp, bp), 0)
                    idxAp == 0 && continue
                    idxOut = get(out_map, (bp, wp, b), 0)
                    idxOut == 0 && continue

                    f2 = sector_Fsymbol(ap, sp, wp, b, bp, c)
                    coeff = convert(T, f1 * conj(f2))
                    abs(coeff) <= 1e-15 && continue

                    MAp = sym_block_tensor(A, A.blocks[idxAp]) # (m_ap, m_sp, m_bp)
                    m_bp = size(MAp, 3)
                    MAp_adj = reshape(MAp, m_ap * m_sp, m_bp)' # (m_bp, m_ap * m_sp)

                    MOut = sym_block_tensor(L_next, L_next.blocks[idxOut]) # (m_bp, m_wp, m_b)
                    MOut_mat = reshape(MOut, m_bp, m_wp * m_b)
                    mul!(MOut_mat, MAp_adj, T2_mat, coeff, one(T))
                end
            end
        end
    end

    return L_next
end

function _planar_update_right_env(
    R::SymTensor{S, T},
    B::SymTensor{S, T},
    W::SymTensor{S, T}
) where {S<:AbstractSector, T<:Number}
    V_L = B.codomain[1]
    V_wL = W.domain[1]
    R_prev = SymTensor{S, T}([V_L], [V_wL, V_L]; req_align=R.req_align, zero_init=true)

    R_map = Dict{Tuple{S, S, S}, Int}() # (b, w', b') -> idx
    for (i, bm) in enumerate(R.blocks)
        R_map[(bm.f_cod.uncoupled[1], bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2])] = i
    end
    B_by_b = Dict{S, Vector{Tuple{S, S, Int}}}() # b -> [(a, s, idx)]
    for (i, bm) in enumerate(B.blocks)
        a, s = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        b = bm.f_dom.uncoupled[1]
        push!(get!(B_by_b, b, Tuple{S, S, Int}[]), (a, s, i))
    end
    W_by_spwp = Dict{Tuple{S, S}, Vector{Tuple{S, S, S, Int}}}() # (s', w') -> [(w, s, c, idx)]
    for (i, bm) in enumerate(W.blocks)
        sp, wp = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        w, s = bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2]
        c = bm.f_cod.coupled
        push!(get!(W_by_spwp, (sp, wp), Tuple{S, S, S, Int}[]), (w, s, c, i))
    end
    out_map = Dict{Tuple{S, S, S}, Int}() # (a, w, a') -> idx
    for (i, bm) in enumerate(R_prev.blocks)
        out_map[(bm.f_cod.uncoupled[1], bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2])] = i
    end

    for ((b, wp, bp), idxR) in R_map
        b_list = get(B_by_b, b, nothing)
        bp_list = get(B_by_b, bp, nothing)
        (b_list === nothing || bp_list === nothing) && continue
        d_b = sector_dim(b)

        MR = sym_block_tensor(R, R.blocks[idxR]) # (m_b, m_wp, m_bp)
        m_b, m_wp, m_bp = size(MR)

        for (ap, sp, idxBp) in bp_list
            w_list = get(W_by_spwp, (sp, wp), nothing)
            w_list === nothing && continue

            MBp = sym_block_tensor(B, B.blocks[idxBp]) # (m_ap, m_sp, m_bp)
            m_ap, m_sp = size(MBp, 1), size(MBp, 2)
            K = reshape(
                reshape(MR, m_b * m_wp, m_bp) * reshape(MBp, m_ap * m_sp, m_bp)',
                m_b, m_wp, m_ap, m_sp
            )
            K_bap_spwp = reshape(permutedims(K, (1, 3, 4, 2)), m_b * m_ap, m_sp * m_wp)

            for (w, s, c, idxW) in w_list
                f2 = sector_Fsymbol(ap, sp, wp, b, bp, c)
                abs(f2) <= 1e-15 && continue

                MW = sym_block_tensor(W, W.blocks[idxW]) # (m_sp, m_wp, m_w, m_s)
                m_w, m_s = size(MW, 3), size(MW, 4)
                MW_mat = reshape(MW, m_sp * m_wp, m_w * m_s)

                KW = reshape(K_bap_spwp * MW_mat, m_b, m_ap, m_w, m_s)
                KW_sb_wap = reshape(permutedims(KW, (4, 1, 3, 2)), m_s * m_b, m_w * m_ap)

                for (a, s_b, idxB) in b_list
                    s_b == s || continue
                    idxOut = get(out_map, (a, w, ap), 0)
                    idxOut == 0 && continue

                    f1 = sector_Fsymbol(ap, w, s, b, a, c)
                    coeff = convert(T, (d_b / sector_dim(a)) * f1 * conj(f2))
                    abs(coeff) <= 1e-15 && continue

                    MB = sym_block_tensor(B, B.blocks[idxB]) # (m_a, m_s, m_b)
                    m_a = size(MB, 1)
                    MB_mat = reshape(MB, m_a, m_s * m_b)

                    MOut = sym_block_tensor(R_prev, R_prev.blocks[idxOut]) # (m_a, m_w, m_ap)
                    MOut_mat = reshape(MOut, m_a, m_w * m_ap)
                    mul!(MOut_mat, MB_mat, KW_sb_wap, coeff, one(T))
                end
            end
        end
    end

    return R_prev
end

function _planar_apply_heff(
    H::SymHeff2Site{S, T},
    theta::SymTensor{S, T}
) where {S<:AbstractSector, T<:Number}
    theta_out = SymTensor{S, T}(
        copy(theta.codomain), copy(theta.domain);
        req_align=theta.req_align, zero_init=true
    )

    L, W1, W2, R = H.L, H.W1, H.W2, H.R

    L_by_a = Dict{S, Vector{Tuple{S, S, Int}}}()
    for (i, bm) in enumerate(L.blocks)
        ap, w = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        a = bm.f_dom.uncoupled[1]
        push!(get!(L_by_a, a, Tuple{S, S, Int}[]), (ap, w, i))
    end
    W1_by_ws = Dict{Tuple{S, S}, Vector{Tuple{S, S, S, Int}}}()
    for (i, bm) in enumerate(W1.blocks)
        sp, wp = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        w, s = bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2]
        push!(get!(W1_by_ws, (w, s), Tuple{S, S, S, Int}[]), (sp, wp, bm.f_cod.coupled, i))
    end
    W2_by_ws = Dict{Tuple{S, S}, Vector{Tuple{S, S, S, Int}}}()
    for (i, bm) in enumerate(W2.blocks)
        sp, wp = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2]
        w, s = bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2]
        push!(get!(W2_by_ws, (w, s), Tuple{S, S, S, Int}[]), (sp, wp, bm.f_cod.coupled, i))
    end
    R_by_bw = Dict{Tuple{S, S}, Vector{Tuple{S, Int}}}()
    for (i, bm) in enumerate(R.blocks)
        b = bm.f_cod.uncoupled[1]
        w2, bp = bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2]
        push!(get!(R_by_bw, (b, w2), Tuple{S, Int}[]), (bp, i))
    end
    out_map = Dict{Tuple{S, S, S, S, S}, Int}()
    for (i, bm) in enumerate(theta_out.blocks)
        ap, s1p, s2p = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2], bm.f_cod.uncoupled[3]
        mp = bm.f_cod.inner[1]
        bp = bm.f_dom.uncoupled[1]
        out_map[(ap, s1p, s2p, mp, bp)] = i
    end

    # Stage 1: Apply L and W1 -> intermediate X1[(a', s1', m', w1, m, s2, b)]
    X1 = Dict{Tuple{S, S, S, S, S, S, S}, Array{T, 5}}()

    for bm in theta.blocks
        a, s1, s2 = bm.f_cod.uncoupled[1], bm.f_cod.uncoupled[2], bm.f_cod.uncoupled[3]
        m = bm.f_cod.inner[1]
        b = bm.f_dom.uncoupled[1]
        l_list = get(L_by_a, a, nothing)
        l_list === nothing && continue

        MTh = sym_block_tensor(theta, bm) # (m_a, m_s1, m_s2, m_b)
        m_a, m_s1, m_s2, m_b = size(MTh)
        MTh_mat = reshape(MTh, m_a, m_s1 * m_s2 * m_b)

        for (ap, w, idxL) in l_list
            w1_list = get(W1_by_ws, (w, s1), nothing)
            w1_list === nothing && continue

            ML = sym_block_tensor(L, L.blocks[idxL]) # (m_ap, m_w, m_a)
            m_ap, m_w = size(ML, 1), size(ML, 2)
            LTh = reshape(reshape(ML, m_ap * m_w, m_a) * MTh_mat, m_ap, m_w * m_s1, m_s2 * m_b)
            LTh_ws = reshape(permutedims(LTh, (2, 1, 3)), m_w * m_s1, m_ap * m_s2 * m_b)

            for (s1p, w1, c1, idxW1) in w1_list
                f1 = sector_Fsymbol(ap, w, s1, m, a, c1)
                abs(f1) <= 1e-15 && continue

                MW1 = sym_block_tensor(W1, W1.blocks[idxW1]) # (m_s1p, m_w1, m_w, m_s1)
                m_s1p, m_w1 = size(MW1, 1), size(MW1, 2)
                P_raw = reshape(reshape(MW1, m_s1p * m_w1, m_w * m_s1) * LTh_ws, m_s1p, m_w1, m_ap, m_s2, m_b)
                P_perm = permutedims(P_raw, (3, 1, 2, 4, 5))

                for mp in sector_fusion(ap, s1p)
                    sector_Nsymbol(mp, w1, m) > 0 || continue
                    f2 = sector_Fsymbol(ap, s1p, w1, m, mp, c1)
                    coeff = convert(T, f1 * conj(f2))
                    abs(coeff) <= 1e-15 && continue

                    key = (ap, s1p, mp, w1, m, s2, b)
                    if haskey(X1, key)
                        @. X1[key] += coeff * P_perm
                    else
                        X1[key] = coeff .* P_perm
                    end
                end
            end
        end
    end

    # Stage 2: Apply W2 and R -> accumulate into theta_out[(a', s1', s2', m', b')]
    for ((ap, s1p, mp, w1, m, s2, b), arrX) in X1
        w2_list = get(W2_by_ws, (w1, s2), nothing)
        w2_list === nothing && continue

        m_ap, m_s1p, m_w1, m_s2, m_b = size(arrX)
        d_b = sector_dim(b)
        X_ws = reshape(permutedims(arrX, (3, 4, 1, 2, 5)), m_w1 * m_s2, m_ap * m_s1p * m_b)

        for (s2p, w2, c2, idxW2) in w2_list
            r_list = get(R_by_bw, (b, w2), nothing)
            r_list === nothing && continue

            f3 = sector_Fsymbol(mp, w1, s2, b, m, c2)
            abs(f3) <= 1e-15 && continue

            MW2 = sym_block_tensor(W2, W2.blocks[idxW2]) # (m_s2p, m_w2, m_w1, m_s2)
            m_s2p, m_w2 = size(MW2, 1), size(MW2, 2)
            Q_raw = reshape(reshape(MW2, m_s2p * m_w2, m_w1 * m_s2) * X_ws, m_s2p, m_w2, m_ap, m_s1p, m_b)
            Q_mat = reshape(permutedims(Q_raw, (3, 4, 1, 5, 2)), m_ap * m_s1p * m_s2p, m_b * m_w2)

            for (bp, idxR) in r_list
                idxOut = get(out_map, (ap, s1p, s2p, mp, bp), 0)
                idxOut == 0 && continue

                f4 = sector_Fsymbol(mp, s2p, w2, b, bp, c2)
                coeff = convert(T, (d_b / sector_dim(bp)) * f3 * conj(f4))
                abs(coeff) <= 1e-15 && continue

                MR = sym_block_tensor(R, R.blocks[idxR]) # (m_b, m_w2, m_bp)
                m_bp = size(MR, 3)
                MR_mat = reshape(MR, m_b * m_w2, m_bp)

                MOut = sym_block_tensor(theta_out, theta_out.blocks[idxOut]) # (m_ap, m_s1p, m_s2p, m_bp)
                MOut_mat = reshape(MOut, m_ap * m_s1p * m_s2p, m_bp)
                mul!(MOut_mat, Q_mat, MR_mat, coeff, one(T))
            end
        end
    end

    return theta_out
end

function _planar_contract_LR(
    L::SymTensor{S, T},
    R::SymTensor{S, T}
) where {S<:AbstractSector, T<:Number}
    R_map = Dict{Tuple{S, S, S}, Int}() # (b, w, b') -> idx
    for (i, bm) in enumerate(R.blocks)
        R_map[(bm.f_cod.uncoupled[1], bm.f_dom.uncoupled[1], bm.f_dom.uncoupled[2])] = i
    end
    acc = zero(T)
    for bmL in L.blocks
        bp, w = bmL.f_cod.uncoupled[1], bmL.f_cod.uncoupled[2]
        b = bmL.f_dom.uncoupled[1]
        idxR = get(R_map, (b, w, bp), 0)
        idxR == 0 && continue
        ML = sym_block_tensor(L, bmL)            # (m_bp, m_w, m_b)
        MR = sym_block_tensor(R, R.blocks[idxR]) # (m_b, m_w, m_bp)
        s = zero(T)
        for β in 1:size(ML, 3), ω in 1:size(ML, 2), βp in 1:size(ML, 1)
            s += ML[βp, ω, β] * MR[β, ω, βp]
        end
        acc += convert(T, sector_dim(b)) * s
    end
    return acc
end

# ==============================================================================
# 4. Environment Updates, Effective Hamiltonian, Expectation, Lanczos
# ==============================================================================

"""
    sym_update_left_env(L::SymTensor{S, T}, A::SymTensor{S, T}, W::SymTensor{S, T};
                        backend=CPUBackend()) -> SymTensor{S, T}

Advance the left environment one site to the right under the canonical 8-wire convention:
- `L`: `cod=[V_L_bra, V_wL]`, `dom=[V_L_ket]`
- `A`: `cod=[V_L_ket, V_s]`,  `dom=[V_R_ket]`
- `W`: `cod=[V_s, V_wR]`,     `dom=[V_wL, V_s]`
Returns `L_next` with `cod=[V_R_bra, V_wR]`, `dom=[V_R_ket]`.
"""
function sym_update_left_env(
    L::SymTensor{S, T},
    A::SymTensor{S, T},
    W::SymTensor{S, T};
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    if _use_planar_dmrg_contraction(S)
        return _planar_update_left_env(L, A, W)
    end
    T1 = sym_contract_general(L, A, [3], [1]; backend=backend)
    T2 = sym_contract_general(T1, W, [2, 3], [3, 4]; backend=backend)
    A_bra = sym_adjoint(A)
    T3 = sym_contract_general(A_bra, T2, [2, 3], [1, 3]; backend=backend)
    return sym_permute_and_bend(T3, [1, 3], [2])
end

"""
    sym_update_right_env(R::SymTensor{S, T}, B::SymTensor{S, T}, W::SymTensor{S, T};
                         backend=CPUBackend()) -> SymTensor{S, T}

Advance the right environment one site to the left under the canonical 8-wire convention:
- `R`: `cod=[V_R_ket]`,       `dom=[V_wR, V_R_bra]`
- `B`: `cod=[V_L_ket, V_s]`,  `dom=[V_R_ket]`
- `W`: `cod=[V_s, V_wR]`,     `dom=[V_wL, V_s]`
Returns `R_prev` with `cod=[V_L_ket]`, `dom=[V_wL, V_L_bra]`.
"""
function sym_update_right_env(
    R::SymTensor{S, T},
    B::SymTensor{S, T},
    W::SymTensor{S, T};
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    if _use_planar_dmrg_contraction(S)
        return _planar_update_right_env(R, B, W)
    end
    T1, _ = sym_contract_canonical(B, R; backend=backend)
    T2 = sym_contract_general(T1, W, [2, 3], [4, 2]; backend=backend)
    B_bra = sym_adjoint(B)
    T3 = sym_contract_general(T2, B_bra, [2, 3], [1, 3]; backend=backend)
    return sym_permute_and_bend(T3, [1], [2, 3])
end

"""
    sym_apply_heff(H::SymHeff2Site{S, T}, theta::SymTensor{S, T};
                   backend=CPUBackend(), contract_fn=nothing) -> SymTensor{S, T}

Apply the 2-site effective Hamiltonian `H = (L, W1, W2, R)` to `theta`
(`cod=[V_L, V_s1, V_s2]`, `dom=[V_R]`).
"""
function sym_apply_heff(
    H::SymHeff2Site{S, T},
    theta::SymTensor{S, T};
    backend::AbstractBackend=CPUBackend(),
    contract_fn=nothing
) where {S<:AbstractSector, T<:Number}
    if _use_planar_dmrg_contraction(S)
        return _planar_apply_heff(H, theta)
    end
    cfn = contract_fn !== nothing ? contract_fn :
        ((A, B, la, lb) -> sym_contract_general(A, B, la, lb; backend=backend))

    T1 = cfn(H.L, theta, [3], [1])
    T2 = cfn(T1, H.W1, [2, 3], [3, 4])
    T3 = cfn(T2, H.W2, [5, 2], [3, 4])
    return cfn(T3, H.R, [2, 5], [1, 2])
end

"""
    sym_mps_expectation(mps::SymMPS{S, T}, mpo::SymMPO{S, T};
                        backend=CPUBackend()) -> Float64

Compute the exact Rayleigh quotient `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` for any symmetry sector `S`.
"""
function sym_mps_expectation(
    mps::SymMPS{S, T},
    mpo::SymMPO{S, T};
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    L = length(mps.sites)
    L == length(mpo.W) || throw(DimensionMismatch("MPS length $L != MPO length $(length(mpo.W))"))
    L >= 1 || throw(ArgumentError("MPS/MPO must have at least 1 site"))

    # Numerator: ⟨ψ|H|ψ⟩
    L_env = sym_left_boundary_env(T, mps.sites[1].codomain[1], mpo.W[1].domain[1])
    for i in 1:L
        L_env = sym_update_left_env(L_env, mps.sites[i], mpo.W[i]; backend=backend)
    end
    R_env = sym_right_boundary_env(T, mps.sites[L].domain[1], mpo.W[L].codomain[2])
    num = if _use_planar_dmrg_contraction(S)
        _planar_contract_LR(L_env, R_env)
    else
        num_t = sym_contract_general(L_env, R_env, [1, 2, 3], [3, 2, 1]; backend=backend)
        isempty(num_t.blocks) ? zero(T) : sym_block_matrix(num_t, 1)[1, 1]
    end

    # Denominator: ⟨ψ|ψ⟩ via zero-swap planar transfer matrix
    N_env = _sym_identity_tensor(T, mps.sites[1].codomain[1])
    for i in 1:L
        A = mps.sites[i]
        A_mat = sym_permute_and_bend(A, [1], [3, 2])
        T1_mat, _ = sym_contract_canonical(N_env, A_mat; backend=backend)
        T1 = sym_permute_and_bend(T1_mat, [1, 3], [2])
        N_env, _ = sym_contract_canonical(sym_adjoint(A), T1; backend=backend)
    end
    den = sym_tr(N_env)
    abs(den) > 0 || throw(ArgumentError("MPS has zero norm in sym_mps_expectation"))
    return Float64(real(num / den))
end

"""
    sym_lanczos_ground_state(apply_fn, v0::SymTensor{S, T};
                             krylov_dim::Int=20, tol::Float64=1e-11)
        -> (energy::Float64, psi::SymTensor{S, T}, n_iter::Int, residual::Float64)

Full two-pass reorthogonalized (CGS / DGKS) Lanczos eigensolver for Hermitian operators
acting on `SymTensor{S, T}`.
"""
function sym_lanczos_ground_state(
    apply_fn,
    v0::SymTensor{S, T};
    krylov_dim::Int=20,
    tol::Float64=1e-11
) where {S<:AbstractSector, T<:Number}
    krylov_dim >= 1 || throw(ArgumentError("krylov_dim must be >= 1, got $krylov_dim"))
    n0 = Float64(sym_norm(v0))
    n0 > 0.0 || throw(ArgumentError("Initial Krylov vector v0 must have non-zero norm"))

    q1 = sym_copy(v0)
    sym_scale!(q1, one(T) / convert(T, n0))

    Q = SymTensor{S, T}[q1]
    alphas = Float64[]
    betas = Float64[]
    sizehint!(Q, krylov_dim)
    sizehint!(alphas, krylov_dim)
    sizehint!(betas, max(0, krylov_dim - 1))

    breakdown_tol = max(1e-14, 10.0 * Float64(eps(real(T))))

    energy = 0.0
    c_min = Float64[1.0]
    n_iter = 0
    residual = Inf

    for k in 1:krylov_dim
        w = apply_fn(Q[k])

        α = Float64(real(sym_dot(Q[k], w)))
        push!(alphas, α)

        sym_axpy!(-convert(T, α), Q[k], w)
        if k > 1
            sym_axpy!(-convert(T, betas[k - 1]), Q[k - 1], w)
        end

        # Two-pass full reorthogonalization against Q[1:k]
        for _ in 1:2
            for j in 1:k
                h = sym_dot(Q[j], w)
                if abs(h) > 0.0
                    sym_axpy!(-convert(T, h), Q[j], w)
                end
            end
        end

        β = Float64(sym_norm(w))

        if k == 1
            energy = alphas[1]
            c_min = Float64[1.0]
        else
            T_mat = SymTridiagonal(alphas, betas)
            F = eigen(T_mat)
            energy = Float64(F.values[1])
            c_min = Vector{Float64}(F.vectors[:, 1])
        end

        residual = β * abs(c_min[end])
        n_iter = k

        if β < breakdown_tol || residual <= tol
            break
        end

        if k < krylov_dim
            push!(betas, β)
            sym_scale!(w, one(T) / convert(T, β))
            push!(Q, w)
        end
    end

    psi = SymTensor{S, T}(
        copy(v0.codomain), copy(v0.domain);
        req_align=v0.req_align, zero_init=true
    )
    for j in eachindex(c_min)
        sym_axpy!(convert(T, c_min[j]), Q[j], psi)
    end
    nrm_psi = Float64(sym_norm(psi))
    if nrm_psi > 0.0
        sym_scale!(psi, one(T) / convert(T, nrm_psi))
    end

    return (energy, psi, n_iter, residual)
end

# ==============================================================================
# 5. Zero-Swap Canonicalization (`sym_orthogonalize!`) & Generic Random MPS
# ==============================================================================

function _sym_left_orthogonalize_step!(
    mps::SymMPS{S, T}, i::Int;
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    A = mps.sites[i]
    F = sym_svd(A; maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=true)
    R_fac, _ = sym_contract_canonical(F.S_tensor, F.Vt; backend=backend)
    A_next_mat = sym_permute_and_bend(mps.sites[i + 1], [1], [3, 2])
    prod_mat, _ = sym_contract_canonical(R_fac, A_next_mat; backend=backend)
    mps.sites[i] = F.U
    mps.sites[i + 1] = sym_permute_and_bend(prod_mat, [1, 3], [2])
    return mps
end

function _sym_right_orthogonalize_step!(
    mps::SymMPS{S, T}, i::Int;
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    A = mps.sites[i]
    A_mat = sym_permute_and_bend(A, [1], [3, 2])
    F = sym_svd(A_mat; maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=true)
    B = sym_permute_and_bend(F.Vt, [1, 3], [2])
    L_fac, _ = sym_contract_canonical(F.U, F.S_tensor; backend=backend)
    A_prev, _ = sym_contract_canonical(mps.sites[i - 1], L_fac; backend=backend)
    mps.sites[i - 1] = A_prev
    mps.sites[i] = B
    return mps
end

"""
    sym_orthogonalize!(mps::SymMPS{S, T}, target_center::Int;
                       backend=CPUBackend()) -> SymMPS{S, T}

Move the orthogonality center of `mps` to `target_center` via quantum-dimension weighted
`sym_svd` with zero braiding swaps.
"""
function sym_orthogonalize!(
    mps::SymMPS{S, T},
    target_center::Int;
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    L = length(mps.sites)
    1 <= target_center <= L || throw(BoundsError("target_center=$target_center out of 1:$L"))

    if mps.center == 0 || mps.center < 1 || mps.center > L
        for i in 1:(target_center - 1)
            _sym_left_orthogonalize_step!(mps, i; backend=backend)
        end
        for i in L:-1:(target_center + 1)
            _sym_right_orthogonalize_step!(mps, i; backend=backend)
        end
    elseif mps.center < target_center
        for i in mps.center:(target_center - 1)
            _sym_left_orthogonalize_step!(mps, i; backend=backend)
        end
    elseif mps.center > target_center
        for i in mps.center:-1:(target_center + 1)
            _sym_right_orthogonalize_step!(mps, i; backend=backend)
        end
    end

    mps.center = target_center
    return mps
end

"""
    sym_random_mps(rng::AbstractRNG, ::Type{T}, phys_spaces::Vector{SymSpace{S}},
                   target_sector::S; maxdim::Int=16) -> SymMPS{S, T}

Construct a unit-normalized, right-canonical (`center = 1`) symmetric MPS for any
`S <: AbstractSector`.
"""
function sym_random_mps(
    rng::AbstractRNG,
    ::Type{T},
    phys_spaces::Vector{SymSpace{S}},
    target_sector::S;
    maxdim::Int=16
) where {S<:AbstractSector, T<:Number}
    L = length(phys_spaces)
    L >= 1 || throw(ArgumentError("phys_spaces must be non-empty"))
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1, got $maxdim"))

    u = sector_unit(S)
    mult_cap = max(maxdim, 1)

    # Forward reachability: bond b (0..L) -> Dict{S, Int}
    fwd = Vector{Dict{S, Int}}(undef, L + 1)
    fwd[1] = Dict{S, Int}(u => 1)
    for b in 1:L
        nxt = Dict{S, Int}()
        for (a, ma) in fwd[b]
            for (s, ms) in phys_spaces[b].sectors
                for c in sector_fusion(a, s)
                    n_abc = sector_Nsymbol(a, s, c)
                    n_abc == 0 && continue
                    add = min(mult_cap, ma * ms * n_abc)
                    nxt[c] = min(mult_cap, get(nxt, c, 0) + add)
                end
            end
        end
        fwd[b + 1] = nxt
    end

    haskey(fwd[L + 1], target_sector) ||
        throw(ArgumentError("Target sector $target_sector is unreachable for chain of length $L"))

    # Backward reachability via Frobenius reciprocity: N^c_{a, s} == N^a_{c, dual(s)}
    bwd = Vector{Dict{S, Int}}(undef, L + 1)
    bwd[L + 1] = Dict{S, Int}(target_sector => 1)
    for b in L:-1:1
        prv = Dict{S, Int}()
        for (c, mc) in bwd[b + 1]
            for (s, ms) in phys_spaces[b].sectors
                sd = sector_dual(s)
                for a in sector_fusion(c, sd)
                    n_asc = sector_Nsymbol(a, s, c)
                    n_asc == 0 && continue
                    add = min(mult_cap, mc * ms * n_asc)
                    prv[a] = min(mult_cap, get(prv, a, 0) + add)
                end
            end
        end
        bwd[b] = prv
    end

    # Guaranteed connected path from unit -> target_sector
    path = Vector{S}(undef, L + 1)
    path[1] = u
    path[L + 1] = target_sector
    for b in 2:L
        a_prev = path[b - 1]
        cands = S[]
        for (s, _) in phys_spaces[b - 1].sectors
            for c in sector_fusion(a_prev, s)
                if haskey(bwd[b], c)
                    push!(cands, c)
                end
            end
        end
        unique!(cands)
        isempty(cands) && throw(ArgumentError("Failed to find connected sector path at bond $(b - 1)"))
        sort!(cands; by=x -> (sector_dim(x), x))
        path[b] = cands[1]
    end

    # Build bond spaces V_bonds[1 .. L+1] respecting maxdim budget
    V_bonds = Vector{SymSpace{S}}(undef, L + 1)
    V_bonds[1] = SymSpace{S}([u => 1]; isdual=false)
    V_bonds[L + 1] = SymSpace{S}([target_sector => 1]; isdual=false)

    budget = Float64(maxdim) + 1e-9
    for b in 2:L
        common = [c for c in keys(fwd[b]) if haskey(bwd[b], c)]
        sort!(common; by=x -> (sector_dim(x), x))
        cap_mult = Dict{S, Int}(c => min(fwd[b][c], bwd[b][c]) for c in common)

        mults = Dict{S, Int}()
        p_sec = path[b]
        mults[p_sec] = 1
        cur_dim = sector_dim(p_sec)

        for c in common
            haskey(mults, c) && continue
            dc = sector_dim(c)
            if cur_dim + dc <= budget
                mults[c] = 1
                cur_dim += dc
            end
        end

        included = sort!(collect(keys(mults)); by=x -> (sector_dim(x), x))
        progress = true
        while progress
            progress = false
            for c in included
                dc = sector_dim(c)
                if mults[c] < cap_mult[c] && cur_dim + dc <= budget
                    mults[c] += 1
                    cur_dim += dc
                    progress = true
                end
            end
        end

        V_bonds[b] = SymSpace{S}([c => m for (c, m) in mults]; isdual=false)
    end

    sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        Ai = SymTensor{S, T}([V_bonds[i], phys_spaces[i]], [V_bonds[i + 1]]; zero_init=true)
        for bm in Ai.blocks
            M = sym_block_matrix(Ai, bm)
            randn!(rng, M)
        end
        sites[i] = Ai
    end

    mps = SymMPS{S, T}(sites, L)
    sym_orthogonalize!(mps, 1)

    nrm = Float64(sym_norm(mps.sites[1]))
    nrm > 0.0 || throw(ErrorException("Generated random SymMPS{$S, $T} has zero norm"))
    sym_scale!(mps.sites[1], one(T) / convert(T, nrm))
    return mps
end

sym_random_mps(
    rng::AbstractRNG, ::Type{T}, L::Int, V_phys::SymSpace{S}, target_sector::S;
    maxdim::Int=16
) where {S<:AbstractSector, T<:Number} =
    sym_random_mps(rng, T, fill(V_phys, L), target_sector; maxdim=maxdim)

sym_random_mps(
    rng::AbstractRNG, phys_spaces::Vector{SymSpace{S}}, target_sector::S;
    maxdim::Int=16
) where {S<:AbstractSector} =
    sym_random_mps(rng, Float64, phys_spaces, target_sector; maxdim=maxdim)

# ==============================================================================
# 6. Dense Conversion Helpers (for sectors with `has_dense_cg(S) == true`)
# ==============================================================================

"""
    sym_mpo_to_dense(mpo::SymMPO{S, T}) -> Matrix{T}

Contract a `SymMPO` into a dense `(D_out × D_in)` matrix in standard `kron` site ordering
(site 1 slowest, site `L` fastest). Requires `has_dense_cg(S) == true`.
"""
function sym_mpo_to_dense(mpo::SymMPO{S, T}) where {S<:AbstractSector, T<:Number}
    has_dense_cg(S) || throw(ArgumentError("sym_mpo_to_dense requires has_dense_cg($S) == true"))
    L = length(mpo.W)
    L >= 1 || throw(ArgumentError("SymMPO must have at least 1 site"))

    D1 = sym_to_dense(mpo.W[1]) # (d1_out, D_1, D_0=1, d1_in)
    size(D1, 3) == 1 || throw(DimensionMismatch("Left MPO boundary must have dense dim 1, got $(size(D1, 3))"))
    d1_out, DR, _, d1_in = size(D1)
    cur = permutedims(reshape(D1, d1_out, DR, d1_in), (1, 3, 2))
    R_prev, C_prev = d1_out, d1_in

    for i in 2:L
        Wi = sym_to_dense(mpo.W[i]) # (d_out, D_R, D_L, d_in)
        d_out, D_R, D_L, d_in = size(Wi)
        D_L == size(cur, 3) || throw(DimensionMismatch("MPO bond dim mismatch at site $i: $(size(cur, 3)) vs $D_L"))

        W_mat = reshape(permutedims(Wi, (3, 1, 4, 2)), D_L, d_out * d_in * D_R)
        prod_mat = reshape(cur, R_prev * C_prev, D_L) * W_mat
        prod5 = reshape(prod_mat, R_prev, C_prev, d_out, d_in, D_R)
        cur = reshape(permutedims(prod5, (3, 1, 4, 2, 5)), d_out * R_prev, d_in * C_prev, D_R)
        R_prev *= d_out
        C_prev *= d_in
    end

    size(cur, 3) == 1 || throw(DimensionMismatch("Right MPO boundary must have dense dim 1, got $(size(cur, 3))"))
    return Matrix{T}(cur[:, :, 1])
end

"""
    sym_mps_to_dense(mps::SymMPS{S, T}; m_index::Int=1) -> Vector{T}

Contract a `SymMPS` into a dense state vector in standard `kron` site ordering.
Requires `has_dense_cg(S) == true`.
"""
function sym_mps_to_dense(mps::SymMPS{S, T}; m_index::Int=1) where {S<:AbstractSector, T<:Number}
    has_dense_cg(S) || throw(ArgumentError("sym_mps_to_dense requires has_dense_cg($S) == true"))
    L = length(mps.sites)
    L >= 1 || throw(ArgumentError("SymMPS must have at least 1 site"))

    A1 = sym_to_dense(mps.sites[1]) # (D_0=1, d_1, D_1)
    size(A1, 1) == 1 || throw(DimensionMismatch("Left MPS boundary must have dense dim 1, got $(size(A1, 1))"))
    _, d1, D1 = size(A1)
    cur = Matrix{T}(reshape(A1, d1, D1))
    N_prev = d1

    for i in 2:L
        Ai = sym_to_dense(mps.sites[i]) # (D_L, d_i, D_R)
        D_L, d_i, D_R = size(Ai)
        D_L == size(cur, 2) || throw(DimensionMismatch("MPS bond dim mismatch at site $i: $(size(cur, 2)) vs $D_L"))
        prod_mat = cur * reshape(Ai, D_L, d_i * D_R)
        prod3 = reshape(prod_mat, N_prev, d_i, D_R)
        cur = reshape(permutedims(prod3, (2, 1, 3)), d_i * N_prev, D_R)
        N_prev *= d_i
    end

    D_end = size(cur, 2)
    1 <= m_index <= D_end || throw(BoundsError("m_index=$m_index out of 1:$D_end"))
    if D_end == 1
        return Vector{T}(cur[:, 1])
    else
        scale = convert(T, sqrt(Float64(D_end)))
        return Vector{T}(scale .* cur[:, m_index])
    end
end

# ==============================================================================
# 7. Serial 2-Site DMRG (`sym_dmrg_two_site_step!`, `sym_dmrg_serial!`)
# ==============================================================================

"""
    sym_dmrg_two_site_step!(L, W1, W2, R, A1, A2, dir::Symbol;
                            maxdim=64, cutoff=1e-12, krylov_dim=20, krylov_tol=1e-11,
                            backend=CPUBackend())
        -> (A1_new, A2_new, S_tensor, energy, trunc_err)

Execute one 2-site symmetric DMRG optimization step using zero-swap planar bends.
"""
function sym_dmrg_two_site_step!(
    L::SymTensor{S, T},
    W1::SymTensor{S, T},
    W2::SymTensor{S, T},
    R::SymTensor{S, T},
    A1::SymTensor{S, T},
    A2::SymTensor{S, T},
    dir::Symbol;
    maxdim::Int=64,
    cutoff::Float64=1e-12,
    krylov_dim::Int=20,
    krylov_tol::Float64=1e-11,
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    (dir === :right || dir === :left) ||
        throw(ArgumentError("dir must be :right or :left, got :$dir"))

    # 1. Zero-swap 2-site merge
    A2_mat = sym_permute_and_bend(A2, [1], [3, 2])
    theta_mat0, _ = sym_contract_canonical(A1, A2_mat; backend=backend)
    theta0 = sym_permute_and_bend(theta_mat0, [1, 2, 4], [3])
    nrm0 = Float64(sym_norm(theta0))
    if nrm0 > 0.0
        sym_scale!(theta0, one(T) / convert(T, nrm0))
    end

    # 2. Local 2-site Lanczos ground-state eigensolve
    H = SymHeff2Site{S, T}(L, W1, W2, R)
    apply_fn = v -> sym_apply_heff(H, v; backend=backend)
    energy_raw, theta_opt, _n_iter, _res = sym_lanczos_ground_state(
        apply_fn, theta0; krylov_dim=krylov_dim, tol=krylov_tol
    )
    energy = Float64(real(energy_raw))

    # 3. Zero-swap matricization & quantum-dimension weighted SVD
    theta_mat = sym_permute_and_bend(theta_opt, [1, 2], [4, 3])
    svd_res = sym_svd(
        theta_mat;
        maxdim=maxdim,
        cutoff=cutoff,
        keep_at_least_one_multiplet=true
    )

    S_tens = svd_res.S_tensor
    s_norm_sq = Float64(sym_norm(S_tens))^2
    total_sq = s_norm_sq + Float64(svd_res.discarded_weight)
    trunc_err = total_sq > 0.0 ? Float64(svd_res.discarded_weight) / total_sq : 0.0
    if s_norm_sq > 0.0
        sym_scale!(S_tens, one(T) / convert(T, sqrt(s_norm_sq)))
    end

    # 4. Reconstruct canonical A1_new, A2_new
    if dir === :right
        A1_new = svd_res.U
        SVt, _ = sym_contract_canonical(S_tens, svd_res.Vt; backend=backend)
        A2_new = sym_permute_and_bend(SVt, [1, 3], [2])
    else
        A1_new, _ = sym_contract_canonical(svd_res.U, S_tens; backend=backend)
        A2_new = sym_permute_and_bend(svd_res.Vt, [1, 3], [2])
    end

    return (A1_new, A2_new, S_tens, energy, trunc_err)
end

"""
    sym_dmrg_serial!(mps::SymMPS{S, T}, mpo::SymMPO{S, T}, cfg::DMRGConfig;
                     backend=CPUBackend()) -> Vector{SweepStats}

Run `cfg.nsweeps` full left→right and right→left 2-site DMRG sweeps in-place on `mps`.
"""
function sym_dmrg_serial!(
    mps::SymMPS{S, T},
    mpo::SymMPO{S, T},
    cfg::DMRGConfig;
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
    L = length(mps.sites)
    length(mpo.W) == L || throw(DimensionMismatch("MPS length ($L) != MPO length ($(length(mpo.W)))"))
    L >= 2 || throw(ArgumentError("2-site DMRG requires at least 2 sites, got $L"))

    sym_orthogonalize!(mps, 1; backend=backend)
    nrm_init = Float64(sym_norm(mps.sites[1]))
    if nrm_init > 0.0
        sym_scale!(mps.sites[1], one(T) / convert(T, nrm_init))
    end

    L_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, L)
    R_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, L)

    L_envs[1] = sym_left_boundary_env(T, mps.sites[1].codomain[1], mpo.W[1].domain[1])
    R_envs[L] = sym_right_boundary_env(T, mps.sites[L].domain[1], mpo.W[L].codomain[2])
    for i in (L - 1):-1:1
        R_envs[i] = sym_update_right_env(R_envs[i + 1], mps.sites[i + 1], mpo.W[i + 1]; backend=backend)
    end

    stats = Vector{SweepStats}(undef, cfg.nsweeps)

    for sweep in 1:cfg.nsweeps
        t0 = time()
        maxdim = cfg.maxdims[sweep]
        cutoff = cfg.cutoffs[sweep]
        max_trunc_err = 0.0
        max_bond_dim = 0
        sweep_energy = NaN

        # Half-sweep 1: Left -> Right
        for i in 1:(L - 1)
            A1_new, A2_new, _S, e, terr = sym_dmrg_two_site_step!(
                L_envs[i], mpo.W[i], mpo.W[i + 1], R_envs[i + 1],
                mps.sites[i], mps.sites[i + 1], :right;
                maxdim=maxdim, cutoff=cutoff,
                krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
                backend=backend
            )
            mps.sites[i] = A1_new
            mps.sites[i + 1] = A2_new
            mps.center = i + 1
            L_envs[i + 1] = sym_update_left_env(L_envs[i], A1_new, mpo.W[i]; backend=backend)

            sweep_energy = e
            max_trunc_err = max(max_trunc_err, terr)
            max_bond_dim = max(max_bond_dim, round(Int, sym_dim(A1_new.domain[1])))
        end

        # Half-sweep 2: Right -> Left
        for i in (L - 1):-1:1
            A1_new, A2_new, _S, e, terr = sym_dmrg_two_site_step!(
                L_envs[i], mpo.W[i], mpo.W[i + 1], R_envs[i + 1],
                mps.sites[i], mps.sites[i + 1], :left;
                maxdim=maxdim, cutoff=cutoff,
                krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
                backend=backend
            )
            mps.sites[i] = A1_new
            mps.sites[i + 1] = A2_new
            mps.center = i
            R_envs[i] = sym_update_right_env(R_envs[i + 1], A2_new, mpo.W[i + 1]; backend=backend)

            sweep_energy = e
            max_trunc_err = max(max_trunc_err, terr)
            max_bond_dim = max(max_bond_dim, round(Int, sym_dim(A1_new.domain[1])))
        end

        elapsed = time() - t0
        stats[sweep] = SweepStats(sweep, sweep_energy, max_trunc_err, max_bond_dim, elapsed, 0)
        if cfg.verbose
            println(
                "  [Serial ", S, " DMRG] sweep=", sweep,
                " E=", round(sweep_energy; digits=12),
                " max_bond=", max_bond_dim,
                " max_trunc=", max_trunc_err,
                " time=", round(elapsed; digits=3), "s"
            )
        end
    end

    return stats
end
