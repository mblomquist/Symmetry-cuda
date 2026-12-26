# Multi-Symmetry Physics Benchmark Models for SymmetryCUDA.
#
# Provides 11 pedagogically distinct symmetric MPO builders under the canonical
# 8-wire zero-dual-mismatch convention:
#   W[i]: codomain = [V_phys (isdual=false), V_wR (isdual=false)],
#         domain   = [V_wL   (isdual=false), V_phys (isdual=false)],
# with V_w[0] = SymSpace{S}([u => 1]), V_w[L] = SymSpace{S}([u => 1]), u = sector_unit(S).
# In bulk V_w, unit sector `u` slot 1 is "start" (pre-interaction identity)
# and slot 2 is "done" (post-interaction identity).
#
# Models:
#   1. tfim_trivial   — TrivialSector TFIM
#   2. tfim_z2        — Z2Sector TFIM
#   3. potts_d3       — D3Sector (S_3) 3-state quantum Potts chain
#   4. xxz_u1         — U1Sector spin-1/2 XXZ chain
#   5. xxz_o2         — O2Sector (CU(1)) spin-1/2 XXZ chain
#   6. tv_fermion     — FermionNumber (fZ2 ⊠ U(1)) spinless t-V fermion chain
#   7. hubbard_su2    — HubbardSU2 (fZ2 ⊠ U(1) ⊠ SU(2)) 1D Fermi-Hubbard chain
#   8. heisenberg_su2 — SU2Sector spin-s Heisenberg chain (two_s=1 spin-1/2, two_s=2 spin-1)
#   9. su3            — SU3Sector (GenericFusion) Lai-Sutherland permutation chain
#  10. fibonacci      — FibonacciAnyon (Anyonic) golden chain
#  11. ising          — IsingAnyon (Anyonic) σ-chain

# ==============================================================================
# Shared MPO Construction Helpers
# ==============================================================================

@inline function _mpo_set_block!(
    W::SymTensor{S, T},
    s_out::S, wR::S, wL::S, s_in::S, c::S,
    val::Number;
    m_s_out::Int=1, m_wR::Int=1, m_wL::Int=1, m_s_in::Int=1,
    v_cod::Int=1, v_dom::Int=1,
    add::Bool=false
) where {S<:AbstractSector, T<:Number}
    fc = GenericFusionTree{S}(S[s_out, wR], c, S[], Int[v_cod])
    fd = GenericFusionTree{S}(S[wL, s_in], c, S[], Int[v_dom])
    idx = W.block_index[(fc, fd)]
    A = sym_block_tensor(W, idx) # shape (m_s_out, m_wR, m_wL, m_s_in)
    if add
        A[m_s_out, m_wR, m_wL, m_s_in] += convert(T, val)
    else
        A[m_s_out, m_wR, m_wL, m_s_in] = convert(T, val)
    end
    return W
end

function _mpo_fill_identity!(
    W::SymTensor{S, T}, V_phys::SymSpace{S}, i::Int, L::Int
) where {S<:AbstractSector, T<:Number}
    u = sector_unit(S)
    L == 1 && return W
    for (s, ms) in V_phys.sectors
        fc = GenericFusionTree{S}(S[s, u], s, S[], Int[1])
        fd = GenericFusionTree{S}(S[u, s], s, S[], Int[1])
        A = sym_block_tensor(W, W.block_index[(fc, fd)]) # (ms, m_wR_u, m_wL_u, ms)
        if i == 1
            for m in 1:ms
                A[m, 1, 1, m] = one(T) # start -> start
            end
        elseif i == L
            for m in 1:ms
                A[m, 1, 2, m] = one(T) # done -> end
            end
        else
            for m in 1:ms
                A[m, 1, 1, m] = one(T) # start -> start
                A[m, 2, 2, m] = one(T) # done -> done
            end
        end
    end
    return W
end

@inline _mpo_done_slot(i::Int, L::Int) = i == L ? 1 : 2

"""
    _build_chain_mpo(::Type{S}, ::Type{T}, L::Int, V_phys::SymSpace{S}, V_w::SymSpace{S}, fill_site!) -> SymMPO{S, T}

Allocate a homogeneous open-boundary `SymMPO{S, T}` of length `L`, populate start/done
identity channels on every site, and invoke `fill_site!(Wi, i, d_slot)` per site.
"""
function _build_chain_mpo(
    ::Type{S},
    ::Type{T},
    L::Int,
    V_phys::SymSpace{S},
    V_w::SymSpace{S},
    fill_site!
) where {S<:AbstractSector, T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    u = sector_unit(S)
    V_w0 = SymSpace{S}([u => 1]; isdual=false)
    V_wL = SymSpace{S}([u => 1]; isdual=false)
    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        fill_site!(Wi, i, _mpo_done_slot(i, L))
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

_build_chain_mpo(
    fill_site!, ::Type{S}, ::Type{T}, L::Int, V_phys::SymSpace{S}, V_w::SymSpace{S}
) where {S<:AbstractSector, T<:Number} =
    _build_chain_mpo(S, T, L, V_phys, V_w, fill_site!)

# Shared 3-bond-state projector MPO builder for anyonic chains H = -J ∑ P^1_{xx}(i, i+1)
function _build_anyon_projector_mpo(
    ::Type{S},
    ::Type{T},
    L::Int,
    phys_sec::S,
    bond_sec::S;
    c_shift::Float64,
    c_emit::Float64,
    c_abs::Float64
) where {S<:AbstractSector, T<:Number}
    u = sector_unit(S)
    V_phys = SymSpace{S}([phys_sec => 1]; isdual=false)
    V_w    = SymSpace{S}([u => 2, bond_sec => 1]; isdual=false)
    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if i < L
            _mpo_set_block!(Wi, phys_sec, u, u, phys_sec, phys_sec, c_shift; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, phys_sec, bond_sec, u, phys_sec, phys_sec, c_emit; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, phys_sec, u, bond_sec, phys_sec, phys_sec, c_abs; m_wR=d_slot, m_wL=1)
        end
    end
end

"""Return the physical `SymSpace{S}` of a homogeneous `SymMPO{S, T}`."""
mpo_phys_space(mpo::SymMPO) = mpo.W[1].codomain[1]

"""Return the vector of per-site physical spaces `[W[i].codomain[1] for i in 1:L]`."""
mpo_phys_spaces(mpo::SymMPO) = [W.codomain[1] for W in mpo.W]

# ==============================================================================
# 1. Transverse-Field Ising Model — TrivialSector
#    H = -J ∑_{i=1}^{L-1} σ^z_i σ^z_{i+1} - h ∑_{i=1}^L σ^x_i
# ==============================================================================

"""
    build_tfim_trivial_mpo([T=Float64], L::Int; J=1.0, h=0.7) -> SymMPO{TrivialSector, T}

Trivial-symmetry MPO for the 1D TFIM in the computational Z-basis `{|↑⟩, |↓⟩}`.
"""
function build_tfim_trivial_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.7) where {T<:Number}
    S = TrivialSector
    u = TrivialSector()
    V_phys = SymSpace{S}([u => 2]; isdual=false)
    V_w    = SymSpace{S}([u => 3]; isdual=false) # 1=start, 2=done, 3=σ^z
    fc = GenericFusionTree{S}(S[u, u], u, S[], Int[1])
    fd = GenericFusionTree{S}(S[u, u], u, S[], Int[1])

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        A = sym_block_tensor(Wi, Wi.block_index[(fc, fd)]) # (2, mR, mL, 2)
        A[1, d_slot, 1, 2] = convert(T, -h)
        A[2, d_slot, 1, 1] = convert(T, -h)
        if i < L
            A[1, 3, 1, 1] = one(T)
            A[2, 3, 1, 2] = -one(T)
        end
        if i > 1
            A[1, d_slot, 3, 1] = convert(T, -J)
            A[2, d_slot, 3, 2] = convert(T, J)
        end
    end
end

build_tfim_trivial_mpo(L::Int; J::Real=1.0, h::Real=0.7) =
    build_tfim_trivial_mpo(Float64, L; J=J, h=h)

tfim_trivial_target_sector(L::Int) = TrivialSector()

# ==============================================================================
# 2. Transverse-Field Ising Model — Z2Sector
# ==============================================================================

"""
    build_tfim_z2_mpo([T=Float64], L::Int; J=1.0, h=0.7) -> SymMPO{Z2Sector, T}

Z_2-symmetric MPO for the 1D TFIM in the X-basis `{|+⟩ = Z2(0), |-⟩ = Z2(1)}`, where
`σ^x` is diagonal (`±1`) and `σ^z` flips Z_2 parity.
"""
function build_tfim_z2_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.7) where {T<:Number}
    S = Z2Sector
    z0, z1 = Z2Sector(0), Z2Sector(1)
    V_phys = SymSpace{S}([z0 => 1, z1 => 1]; isdual=false)
    V_w    = SymSpace{S}([z0 => 2, z1 => 1]; isdual=false)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        _mpo_set_block!(Wi, z0, z0, z0, z0, z0, -h; m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, z1, z0, z0, z1, z1,  h; m_wR=d_slot, m_wL=1)
        if i < L
            _mpo_set_block!(Wi, z1, z1, z0, z0, z0, 1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, z0, z1, z0, z1, z1, 1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, z1, z0, z1, z0, z1, -J; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, z0, z0, z1, z1, z0, -J; m_wR=d_slot, m_wL=1)
        end
    end
end

build_tfim_z2_mpo(L::Int; J::Real=1.0, h::Real=0.7) =
    build_tfim_z2_mpo(Float64, L; J=J, h=h)

tfim_z2_target_sector(L::Int) = Z2Sector(0)

# ==============================================================================
# 3. 3-State Quantum Potts Chain — D3Sector (D_3 ≅ S_3)
#    H = -J ∑_{i=1}^{L-1} (Z_i Z†_{i+1} + Z†_i Z_{i+1}) - h ∑_{i=1}^L (X_i + X†_i)
# ==============================================================================

"""
    build_potts_d3_mpo([T=Float64], L::Int; J=1.0, h=0.8) -> SymMPO{D3Sector, T}

Non-Abelian `D_3 ≅ S_3`-symmetric MPO for the 3-state quantum Potts chain with physical
space `A1 ⊕ E` (`D3Sector(0, false) ⊕ D3Sector(1, false)`), fusing both `Z` and `Z†` bond
channels into a single 2D irrep `E`.
"""
function build_potts_d3_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.8) where {T<:Number}
    S = D3Sector
    A1 = D3Sector(0, false)
    E  = D3Sector(1, false)
    V_phys = SymSpace{S}([A1 => 1, E => 1]; isdual=false)
    V_w    = SymSpace{S}([A1 => 2, E => 1]; isdual=false)
    sq2 = sqrt(2.0)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        _mpo_set_block!(Wi, A1, A1, A1, A1, A1, -2.0 * h;    m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, E,  A1, A1, E,  E,   Float64(h); m_wR=d_slot, m_wL=1)
        if i < L
            _mpo_set_block!(Wi, E,  E, A1, A1, A1, sq2; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, A1, E, A1, E,  E,  1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, E,  E, A1, E,  E,  1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, E,  A1, E, A1, E,  -J;       m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, A1, A1, E, E,  A1, -J * sq2; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, E,  A1, E, E,  E,  -J;       m_wR=d_slot, m_wL=1)
        end
    end
end

build_potts_d3_mpo(L::Int; J::Real=1.0, h::Real=0.8) =
    build_potts_d3_mpo(Float64, L; J=J, h=h)

potts_d3_target_sector(L::Int) = D3Sector(0, false)

# ==============================================================================
# 4. Spin-1/2 XXZ Chain — U1Sector
#    H = ∑_{i=1}^{L-1} (Jxy * (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + Delta * S^z_i S^z_{i+1})
# ==============================================================================

"""
    build_xxz_u1_mpo([T=Float64], L::Int; Jxy=1.0, Delta=1.5) -> SymMPO{U1Sector, T}

U(1)-symmetric MPO for the spin-1/2 XXZ chain with doubled magnetization `2 S^z ∈ {-1, +1}`.
"""
function build_xxz_u1_mpo(::Type{T}, L::Int; Jxy::Real=1.0, Delta::Real=1.5) where {T<:Number}
    S = U1Sector
    u0, up, dn = U1Sector(0), U1Sector(1), U1Sector(-1)
    wp, wm     = U1Sector(2), U1Sector(-2)
    V_phys = SymSpace{S}([dn => 1, up => 1]; isdual=false)
    V_w    = SymSpace{S}([u0 => 3, wm => 1, wp => 1]; isdual=false)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if i < L
            _mpo_set_block!(Wi, up, u0, u0, up, up,  0.5; m_wR=3, m_wL=1)
            _mpo_set_block!(Wi, dn, u0, u0, dn, dn, -0.5; m_wR=3, m_wL=1)
            _mpo_set_block!(Wi, up, wm, u0, dn, dn,  1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, dn, wp, u0, up, up,  1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, up, u0, u0, up, up,  0.5 * Delta; m_wR=d_slot, m_wL=3)
            _mpo_set_block!(Wi, dn, u0, u0, dn, dn, -0.5 * Delta; m_wR=d_slot, m_wL=3)
            _mpo_set_block!(Wi, dn, u0, wm, up, dn,  0.5 * Jxy;   m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, up, u0, wp, dn, up,  0.5 * Jxy;   m_wR=d_slot, m_wL=1)
        end
    end
end

build_xxz_u1_mpo(L::Int; Jxy::Real=1.0, Delta::Real=1.5) =
    build_xxz_u1_mpo(Float64, L; Jxy=Jxy, Delta=Delta)

xxz_u1_target_sector(L::Int) = isodd(L) ? U1Sector(1) : U1Sector(0)

# ==============================================================================
# 5. Spin-1/2 XXZ Chain — O2Sector (O(2) ≅ U(1) ⋊ Z_2)
# ==============================================================================

"""
    build_xxz_o2_mpo([T=Float64], L::Int; Jxy=1.0, Delta=1.5) -> SymMPO{O2Sector, T}

Non-Abelian `O(2) ≅ U(1) ⋊ Z_2` MPO for the spin-1/2 XXZ chain.
"""
function build_xxz_o2_mpo(::Type{T}, L::Int; Jxy::Real=1.0, Delta::Real=1.5) where {T<:Number}
    S = O2Sector
    op, om = O2Sector(0, 0), O2Sector(0, 1)
    d1, d2 = O2Sector(1, 2), O2Sector(2, 2)
    V_phys = SymSpace{S}([d1 => 1]; isdual=false)
    V_w    = SymSpace{S}([op => 2, om => 1, d2 => 1]; isdual=false)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if i < L
            _mpo_set_block!(Wi, d1, om, op, d1, d1, 0.5; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, d1, d2, op, d1, d1, 1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, d1, op, om, d1, d1, 0.5 * Delta; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, d1, op, d2, d1, d1, 0.5 * Jxy;   m_wR=d_slot, m_wL=1)
        end
    end
end

build_xxz_o2_mpo(L::Int; Jxy::Real=1.0, Delta::Real=1.5) =
    build_xxz_o2_mpo(Float64, L; Jxy=Jxy, Delta=Delta)

"""
    xxz_o2_target_sector(L::Int) -> O2Sector

Ground-state O(2) sector for antiferromagnetic spin-1/2 XXZ (`Jxy > 0`):
- odd `L`: doublet `O2Sector(1, 2)`
- even `L` with `L/2` odd: `O2Sector(0, 1)` (`0-`, Marshall sign `-1`)
- even `L` with `L/2` even: `O2Sector(0, 0)` (`0+`, Marshall sign `+1`)
"""
function xxz_o2_target_sector(L::Int)
    isodd(L) && return O2Sector(1, 2)
    return isodd(L ÷ 2) ? O2Sector(0, 1) : O2Sector(0, 0)
end

# ==============================================================================
# 6. Spinless Interacting Fermions (t-V Chain) — FermionNumber (fZ2 ⊠ U(1))
#    H = -t ∑_{i=1}^{L-1} (c†_i c_{i+1} + c†_{i+1} c_i) + V ∑_{i=1}^{L-1} n_i n_{i+1}
# ==============================================================================

"""
    build_spinless_fermion_mpo([T=Float64], L::Int; t=1.0, V=0.5) -> SymMPO{FermionNumber, T}

Fermionic `FermionNumber = FermionParity ⊠ U1Sector` MPO for the 1D spinless t-V chain
with zero Jordan-Wigner strings.
"""
function build_spinless_fermion_mpo(::Type{T}, L::Int; t::Real=1.0, V::Real=0.5) where {T<:Number}
    S = FermionNumber
    f0, f1, fm1 = FermionNumber(0), FermionNumber(1), FermionNumber(-1)
    V_phys = SymSpace{S}([f0 => 1, f1 => 1]; isdual=false)
    V_w    = SymSpace{S}([f0 => 3, fm1 => 1, f1 => 1]; isdual=false)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if i < L
            _mpo_set_block!(Wi, f1, f0,  f0, f1, f1, 1.0; m_wR=3, m_wL=1)
            _mpo_set_block!(Wi, f1, fm1, f0, f0, f0, -t;  m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, f0, f1,  f0, f1, f1, -t;  m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, f1, f0, f0,  f1, f1, V;   m_wR=d_slot, m_wL=3)
            _mpo_set_block!(Wi, f0, f0, fm1, f1, f0, 1.0; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, f1, f0, f1,  f0, f1, 1.0; m_wR=d_slot, m_wL=1)
        end
    end
end

build_spinless_fermion_mpo(L::Int; t::Real=1.0, V::Real=0.5) =
    build_spinless_fermion_mpo(Float64, L; t=t, V=V)

spinless_fermion_target_sector(L::Int, N_elec::Int=L ÷ 2) = FermionNumber(N_elec)

# ==============================================================================
# 7. 1D Fermi-Hubbard Chain — HubbardSU2 (fZ2 ⊠ U(1) ⊠ SU(2))
#    H = -t ∑_{i,σ} (c†_{iσ} c_{i+1,σ} + h.c.) + U ∑_i n_{i↑} n_{i↓}
# ==============================================================================

"""
    build_hubbard_su2_mpo([T=Float64], L::Int; t=1.0, U=4.0) -> SymMPO{HubbardSU2, T}

Spin-adapted `HubbardSU2 = FermionParity ⊠ U1(N) ⊠ SU2(S)` MPO for the 1D Fermi-Hubbard
chain with empty `(0, 0)`, singly-occupied doublet `(1, 1/2)`, and doubly-occupied singlet `(2, 0)`.
"""
function build_hubbard_su2_mpo(::Type{T}, L::Int; t::Real=1.0, U::Real=4.0) where {T<:Number}
    S = HubbardSU2
    s0, s1, s2 = HubbardSU2(0, 0), HubbardSU2(1, 1), HubbardSU2(2, 0)
    wm1, wp1   = HubbardSU2(-1, 1), HubbardSU2(1, 1)
    V_phys = SymSpace{S}([s0 => 1, s1 => 1, s2 => 1]; isdual=false)
    V_w    = SymSpace{S}([s0 => 2, wm1 => 1, wp1 => 1]; isdual=false)
    sq2 = sqrt(2.0)
    tf  = Float64(t)

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        _mpo_set_block!(Wi, s2, s0, s0, s2, s2, U; m_wR=d_slot, m_wL=1)
        if i < L
            _mpo_set_block!(Wi, s1, wm1, s0, s0, s0,  sq2; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s2, wm1, s0, s1, s1, -1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s0, wp1, s0, s1, s1,  1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s1, wp1, s0, s2, s2,  sq2; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, s0, s0, wm1, s1, s0,  sq2 * tf; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s1, s0, wm1, s2, s1, -tf;       m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s1, s0, wp1, s0, s1, -tf;       m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s2, s0, wp1, s1, s2, -sq2 * tf; m_wR=d_slot, m_wL=1)
        end
    end
end

build_hubbard_su2_mpo(L::Int; t::Real=1.0, U::Real=4.0) =
    build_hubbard_su2_mpo(Float64, L; t=t, U=U)

hubbard_su2_target_sector(L::Int, N_elec::Int=L, two_s::Int=isodd(N_elec) ? 1 : 0) =
    HubbardSU2(N_elec, two_s)

# ==============================================================================
# 8. Spin-s SU(2) Heisenberg Chain — SU2Sector (two_s=1 spin-1/2, two_s=2 spin-1)
#    H = J ∑_{i=1}^{L-1} S_i ⋅ S_{i+1}
# ==============================================================================

"""
    build_heisenberg_su2_mpo([T=Float64], L::Int; J=1.0, two_s=1) -> SymMPO{SU2Sector, T}

SU(2)-symmetric spin-`s` (`s = two_s / 2`) Heisenberg MPO using Condon-Shortley
Wigner-Eckart bond channel `SU2Sector(2)` (spin-1 vector operator).
"""
function build_heisenberg_su2_mpo(::Type{T}, L::Int; J::Real=1.0, two_s::Int=1) where {T<:Number}
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))
    S = SU2Sector
    j0, js, j1 = SU2Sector(0), SU2Sector(two_s), SU2Sector(2)
    V_phys = SymSpace{S}([js => 1]; isdual=false)
    V_w    = two_s > 0 ? SymSpace{S}([j0 => 2, j1 => 1]; isdual=false) :
                         SymSpace{S}([j0 => 2]; isdual=false)
    s = two_s / 2.0
    s_norm = sqrt(s * (s + 1.0))
    c_emit = s_norm
    c_abs  = -Float64(J) * s_norm

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if two_s > 0
            if i < L
                _mpo_set_block!(Wi, js, j1, j0, js, js, c_emit; m_wR=1, m_wL=1)
            end
            if i > 1
                _mpo_set_block!(Wi, js, j0, j1, js, js, c_abs; m_wR=d_slot, m_wL=1)
            end
        end
    end
end

build_heisenberg_su2_mpo(L::Int; J::Real=1.0, two_s::Int=1) =
    build_heisenberg_su2_mpo(Float64, L; J=J, two_s=two_s)

heisenberg_su2_target_sector(L::Int; two_s::Int=1) =
    isodd(L * two_s) ? SU2Sector(two_s) : SU2Sector(0)

# ==============================================================================
# 9. SU(3) Lai-Sutherland Permutation Chain — SU3Sector (GenericFusion)
#    H = J ∑_{i=1}^{L-1} P_{i, i+1}   on fundamental 3 = SU3Sector(1, 0) sites
# ==============================================================================

"""
    build_su3_lai_sutherland_mpo([T=Float64], L::Int; J=1.0) -> SymMPO{SU3Sector, T}

SU(3)-symmetric MPO (`GenericFusion` with outer multiplicity) for the Lai-Sutherland
permutation chain `H = J ∑ P_{i, i+1}` on fundamental `3 = SU3Sector(1, 0)` sites,
using `P_{12} = (1/3) I + (8/3) ∑_{a=1}^8 E^a_1 A^a_2` through the adjoint 8 channel.
"""
function build_su3_lai_sutherland_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    S = SU3Sector
    u, fund, adj = SU3Sector(0, 0), SU3Sector(1, 0), SU3Sector(1, 1)
    V_phys = SymSpace{S}([fund => 1]; isdual=false)
    V_w    = SymSpace{S}([u => 2, adj => 1]; isdual=false)

    c_scale = sqrt(8.0 / 3.0)
    c_emit  = c_scale
    c_abs   = Float64(J) * c_scale
    c_shift = Float64(J) / 3.0

    return _build_chain_mpo(S, T, L, V_phys, V_w) do Wi, i, d_slot
        if i < L
            _mpo_set_block!(Wi, fund, u,   u, fund, fund, c_shift; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, fund, adj, u, fund, fund, c_emit;  m_wR=1,      m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, fund, u, adj, fund, fund, c_abs; m_wR=d_slot, m_wL=1)
        end
    end
end

build_su3_lai_sutherland_mpo(L::Int; J::Real=1.0) =
    build_su3_lai_sutherland_mpo(Float64, L; J=J)

"""
    su3_lai_sutherland_target_sector(L::Int) -> SU3Sector

Ground-state SU(3) irrep for antiferromagnetic (`J > 0`) Lai-Sutherland chain on `L`
fundamental `(1, 0)` sites:
- `L % 3 == 0`: singlet `SU3Sector(0, 0)`
- `L % 3 == 1`: fundamental `SU3Sector(1, 0)`
- `L % 3 == 2`: anti-fundamental `SU3Sector(0, 1)`
"""
function su3_lai_sutherland_target_sector(L::Int)
    m = mod(L, 3)
    m == 0 && return SU3Sector(0, 0)
    m == 1 && return SU3Sector(1, 0)
    return SU3Sector(0, 1)
end

# ==============================================================================
# 10. Fibonacci Golden Chain — FibonacciAnyon (Anyonic)
#     H = -J ∑_{i=1}^{L-1} P^1_{ττ}(i, i+1)
# ==============================================================================

"""
    build_fibonacci_golden_chain_mpo([T=ComplexF64], L::Int; J=1.0) -> SymMPO{FibonacciAnyon, T}

Exact 3-bond-state anyonic MPO (`V_w = [I => 2, τ => 1]`) for the Fibonacci Golden Chain
`H = -J ∑ P^1_{ττ}(i, i+1)`, using `P^1_{ττ} = φ^{-2} I + φ^{-1} M_τ` (`φ = (1 + √5)/2`).
"""
function build_fibonacci_golden_chain_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    φ = Float64(MathConstants.golden)
    Jf = Float64(J)
    τ = FibonacciAnyon(:τ)
    return _build_anyon_projector_mpo(
        FibonacciAnyon, T, L, τ, τ;
        c_shift=-Jf / (φ * φ),
        c_emit=1.0 / sqrt(φ),
        c_abs=-Jf / sqrt(φ)
    )
end

build_fibonacci_golden_chain_mpo(L::Int; J::Real=1.0) =
    build_fibonacci_golden_chain_mpo(ComplexF64, L; J=J)

fibonacci_golden_chain_target_sector(L::Int) =
    L == 1 ? FibonacciAnyon(:τ) : FibonacciAnyon(:I)

# ==============================================================================
# 11. Ising Anyon Chain — IsingAnyon (Anyonic)
#     H = -J ∑_{i=1}^{L-1} P^1_{σσ}(i, i+1)
# ==============================================================================

"""
    build_ising_anyon_chain_mpo([T=ComplexF64], L::Int; J=1.0) -> SymMPO{IsingAnyon, T}

Exact 3-bond-state anyonic MPO (`V_w = [I => 2, ψ => 1]`) for the Ising anyon chain
`H = -J ∑ P^1_{σσ}(i, i+1)`, using `P^1_{σσ} = (1/2) I + (1/2) M_ψ`.
"""
function build_ising_anyon_chain_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    Jf = Float64(J)
    return _build_anyon_projector_mpo(
        IsingAnyon, T, L, IsingAnyon(:σ), IsingAnyon(:ψ);
        c_shift=-0.5 * Jf,
        c_emit=sqrt(0.5),
        c_abs=-Jf * sqrt(0.5)
    )
end

build_ising_anyon_chain_mpo(L::Int; J::Real=1.0) =
    build_ising_anyon_chain_mpo(ComplexF64, L; J=J)

ising_anyon_chain_target_sector(L::Int) =
    isodd(L) ? IsingAnyon(:σ) : IsingAnyon(:I)

# ==============================================================================
# Model Registry for CLI Drivers & Benchmarks
# ==============================================================================

"""
Registry mapping canonical model name strings (`"tfim_trivial"`, `"tfim_z2"`, `"potts_d3"`,
`"xxz_u1"`, `"xxz_o2"`, `"tv_fermion"`, `"hubbard_su2"`, `"heisenberg_su2"`, `"su3"`,
`"fibonacci"`, `"ising"`) to builder metadata `(sector, default_eltype, build, target,
ed_symbol, ed_max_L, description)`.
"""
const MODEL_REGISTRY = Dict{String, NamedTuple}(
    "tfim_trivial" => (
        sector=TrivialSector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_tfim_trivial_mpo(T, L),
        target=(L; two_s::Int=1) -> tfim_trivial_target_sector(L),
        ed_symbol=:ed_tfim_ground_energy,
        ed_max_L=1000,
        description="TFIM (Trivial)"
    ),
    "tfim_z2" => (
        sector=Z2Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_tfim_z2_mpo(T, L),
        target=(L; two_s::Int=1) -> tfim_z2_target_sector(L),
        ed_symbol=:ed_tfim_ground_energy,
        ed_max_L=1000,
        description="TFIM (Z_2)"
    ),
    "potts_d3" => (
        sector=D3Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_potts_d3_mpo(T, L),
        target=(L; two_s::Int=1) -> potts_d3_target_sector(L),
        ed_symbol=:ed_potts3_ground_energy,
        ed_max_L=8,
        description="3-State Potts (D_3 ≅ S_3)"
    ),
    "xxz_u1" => (
        sector=U1Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_xxz_u1_mpo(T, L),
        target=(L; two_s::Int=1) -> xxz_u1_target_sector(L),
        ed_symbol=:ed_xxz_ground_energy,
        ed_max_L=12,
        description="Spin-1/2 XXZ (U(1))"
    ),
    "xxz_o2" => (
        sector=O2Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_xxz_o2_mpo(T, L),
        target=(L; two_s::Int=1) -> xxz_o2_target_sector(L),
        ed_symbol=:ed_xxz_ground_energy,
        ed_max_L=12,
        description="Spin-1/2 XXZ (O(2)/CU(1))"
    ),
    "tv_fermion" => (
        sector=FermionNumber,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_spinless_fermion_mpo(T, L),
        target=(L; two_s::Int=1) -> spinless_fermion_target_sector(L),
        ed_symbol=:ed_spinless_fermion_ground_energy,
        ed_max_L=14,
        description="Spinless Fermion t-V (fZ2 ⊠ U(1))"
    ),
    "hubbard_su2" => (
        sector=HubbardSU2,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_hubbard_su2_mpo(T, L),
        target=(L; two_s::Int=1) -> hubbard_su2_target_sector(L),
        ed_symbol=:ed_hubbard_ground_energy,
        ed_max_L=8,
        description="1D Fermi-Hubbard (fZ2 ⊠ U(1) ⊠ SU(2))"
    ),
    "heisenberg_su2" => (
        sector=SU2Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_heisenberg_su2_mpo(T, L; two_s=two_s),
        target=(L; two_s::Int=1) -> heisenberg_su2_target_sector(L; two_s=two_s),
        ed_symbol=:ed_heisenberg_su2_ground_energy,
        ed_max_L=12,
        description="Heisenberg (SU(2))"
    ),
    "su3" => (
        sector=SU3Sector,
        default_eltype=Float64,
        build=(T, L; two_s::Int=1) -> build_su3_lai_sutherland_mpo(T, L),
        target=(L; two_s::Int=1) -> su3_lai_sutherland_target_sector(L),
        ed_symbol=:ed_su3_lai_sutherland_ground_energy,
        ed_max_L=9,
        description="SU(3) Lai-Sutherland Chain"
    ),
    "fibonacci" => (
        sector=FibonacciAnyon,
        default_eltype=ComplexF64,
        build=(T, L; two_s::Int=1) -> build_fibonacci_golden_chain_mpo(T, L),
        target=(L; two_s::Int=1) -> fibonacci_golden_chain_target_sector(L),
        ed_symbol=:ed_fibonacci_golden_chain_ground_energy,
        ed_max_L=16,
        description="Fibonacci Golden Chain (Anyonic)"
    ),
    "ising" => (
        sector=IsingAnyon,
        default_eltype=ComplexF64,
        build=(T, L; two_s::Int=1) -> build_ising_anyon_chain_mpo(T, L),
        target=(L; two_s::Int=1) -> ising_anyon_chain_target_sector(L),
        ed_symbol=:ed_ising_anyon_chain_ground_energy,
        ed_max_L=16,
        description="Ising Anyon Chain (Anyonic)"
    ),
)
