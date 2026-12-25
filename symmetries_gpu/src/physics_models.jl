# Multi-Symmetry Physics Benchmark Models for SymmetriesGPU:
# Symmetric MPO Builders (Canonical 8-Wire Zero-Dual-Mismatch Convention),
# Default Ground-State Target Sector Helpers, and Exact Diagonalization (ED) References
# across ALL symmetry classes:
#
#   1. TFIM (TrivialSector & Z2Sector)
#   2. 3-State Quantum Potts (Z3Sector & D3Sector/S_3)
#   3. Spin-1/2 XXZ Chain (U1Sector & O2Sector/CU1Sector)
#   4. Spinless Interacting Fermions t-V Chain (FermionNumber = FermionParity ⊠ U1Sector)
#   5. 1D Fermi-Hubbard Chain (HubbardAbelian & HubbardSU2)
#   6. Spin-1/2 Heisenberg Chain (SU2Sector)
#   7. SO(4) Bilinear Spin-Orbital Chain (SO4Sector)
#   8. SU(3) Lai-Sutherland Permutation Chain (SU3Sector, GenericFusion)
#   9. Fibonacci Golden Chain (FibonacciAnyon, Anyonic)
#  10. Ising Anyon Chain (IsingAnyon, Anyonic)
#
# Every SymMPO{S, T} obeys the canonical 8-wire convention:
#   W[i]: codomain = [V_phys (isdual=false), V_wR (isdual=false)],
#         domain   = [V_wL   (isdual=false), V_phys (isdual=false)],
#   with V_w[0] = SymSpace{S}([u => 1]), V_w[L] = SymSpace{S}([u => 1]), u = sector_unit(S).
#   In bulk V_w, unit sector `u` slot 1 is "start" (pre-interaction identity)
#   and slot 2 is "done" (post-interaction identity).

# ==============================================================================
# Internal MPO Block Construction Helpers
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

# Populate start->start and done->done identity channels on all physical sectors of V_phys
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

"""Return the physical `SymSpace{S}` of a `SymMPO{S, T}` (assuming homogeneous chain)."""
mpo_phys_space(mpo::SymMPO) = mpo.W[1].codomain[1]

"""Return the vector of per-site physical spaces `[W[i].codomain[1] for i in 1:L]`."""
mpo_phys_spaces(mpo::SymMPO) = [W.codomain[1] for W in mpo.W]

# ==============================================================================
# 1. Transverse-Field Ising Model (TFIM):
#    H = -J ∑_{i=1}^{L-1} σ^z_i σ^z_{i+1} - h ∑_{i=1}^L σ^x_i
# ==============================================================================

"""
    build_tfim_trivial_mpo([T=Float64], L::Int; J=1.0, h=0.7) -> SymMPO{TrivialSector, T}

Trivial-symmetry MPO for the 1D Transverse-Field Ising Model
`H = -J ∑ σ^z_i σ^z_{i+1} - h ∑ σ^x_i` in the computational Z-basis `{|↑⟩, |↓⟩}`.
"""
function build_tfim_trivial_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.7) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = TrivialSector
    u = TrivialSector()
    V_phys = SymSpace{S}([u => 2]; isdual=false)
    V_w0 = SymSpace{S}([u => 1]; isdual=false)
    V_wL = SymSpace{S}([u => 1]; isdual=false)
    V_w  = SymSpace{S}([u => 3]; isdual=false) # 1=start, 2=done, 3=σ^z

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    fc = GenericFusionTree{S}(S[u, u], u, S[], Int[1])
    fd = GenericFusionTree{S}(S[u, u], u, S[], Int[1])

    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        A = sym_block_tensor(Wi, Wi.block_index[(fc, fd)]) # (2, mR, mL, 2)
        d_slot = _mpo_done_slot(i, L)

        # Local field -h σ^x: start(1) -> done(d_slot)
        A[1, d_slot, 1, 2] = convert(T, -h)
        A[2, d_slot, 1, 1] = convert(T, -h)

        # Emit σ^z: start(1) -> slot 3
        if i < L
            A[1, 3, 1, 1] = one(T)
            A[2, 3, 1, 2] = -one(T)
        end
        # Absorb -J σ^z: slot 3 -> done(d_slot)
        if i > 1
            A[1, d_slot, 3, 1] = convert(T, -J)
            A[2, d_slot, 3, 2] = convert(T, J)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_tfim_trivial_mpo(L::Int; J::Real=1.0, h::Real=0.7) =
    build_tfim_trivial_mpo(Float64, L; J=J, h=h)

tfim_trivial_target_sector(L::Int) = TrivialSector()

"""
    build_tfim_z2_mpo([T=Float64], L::Int; J=1.0, h=0.7) -> SymMPO{Z2Sector, T}

Z_2-symmetric MPO for the 1D Transverse-Field Ising Model
`H = -J ∑ σ^z_i σ^z_{i+1} - h ∑ σ^x_i` in the X-basis `{|+⟩ = Z2(0), |-⟩ = Z2(1)}`,
where `σ^x` is diagonal (`±1`) and `σ^z` flips Z_2 parity.
"""
function build_tfim_z2_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.7) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = Z2Sector
    z0, z1 = Z2Sector(0), Z2Sector(1)
    V_phys = SymSpace{S}([z0 => 1, z1 => 1]; isdual=false)
    V_w0 = SymSpace{S}([z0 => 1]; isdual=false)
    V_wL = SymSpace{S}([z0 => 1]; isdual=false)
    V_w  = SymSpace{S}([z0 => 2, z1 => 1]; isdual=false)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # Local field -h σ^x (diagonal in X-basis)
        _mpo_set_block!(Wi, z0, z0, z0, z0, z0, -h; m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, z1, z0, z0, z1, z1,  h; m_wR=d_slot, m_wL=1)

        # Emit σ^z (flips Z2 charge): wL=z0(1) -> wR=z1(1)
        if i < L
            _mpo_set_block!(Wi, z1, z1, z0, z0, z0, 1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, z0, z1, z0, z1, z1, 1.0; m_wR=1, m_wL=1)
        end
        # Absorb -J σ^z: wL=z1(1) -> wR=z0(d_slot)
        if i > 1
            _mpo_set_block!(Wi, z1, z0, z1, z0, z1, -J; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, z0, z0, z1, z1, z0, -J; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_tfim_z2_mpo(L::Int; J::Real=1.0, h::Real=0.7) =
    build_tfim_z2_mpo(Float64, L; J=J, h=h)

tfim_z2_target_sector(L::Int) = Z2Sector(0)

"""
    ed_tfim_ground_energy(L::Int; J=1.0, h=0.7) -> Float64

Exact diagonalization ground-state energy of the 1D TFIM `H = -J ∑ σ^z_i σ^z_{i+1} - h ∑ σ^x_i`.
Uses exact Z_2-parity-blocked dense ED for `L <= 12` and exact free-Majorana Jordan-Wigner
diagonalization (`O(L^3)`) for arbitrary `L > 12`.
"""
function ed_tfim_ground_energy(L::Int; J::Real=1.0, h::Real=0.7)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    Jf, hf = Float64(J), Float64(h)
    if L <= 12
        # Build exact 2^L Hamiltonian in Z-basis (bit k = 0 -> +1, bit k = 1 -> -1)
        dim = 1 << L
        H = zeros(Float64, dim, dim)
        for s in 0:(dim - 1)
            col = s + 1
            diag_val = 0.0
            for i in 0:(L - 2)
                si = ((s >> i) & 1) == 0 ? 1.0 : -1.0
                sj = ((s >> (i + 1)) & 1) == 0 ? 1.0 : -1.0
                diag_val -= Jf * si * sj
            end
            H[col, col] = diag_val
            for i in 0:(L - 1)
                s2 = xor(s, 1 << i)
                H[s2 + 1, col] -= hf
            end
        end
        return Float64(eigmin(Symmetric(H)))
    else
        # Exact Jordan-Wigner free-fermion singular values of the L×L BdG coupling matrix B:
        # H = -∑_i (h c†_i c_i ...) -> E_0 = -∑_{k=1}^L σ_k(M) where M_{i,i} = h, M_{i,i+1} = J
        M = zeros(Float64, L, L)
        for i in 1:L
            M[i, i] = hf
            if i < L
                M[i, i + 1] = Jf
            end
        end
        return -sum(svdvals(M))
    end
end

# ==============================================================================
# 2. 3-State Quantum Potts Chain:
#    H = -J ∑_{i=1}^{L-1} (Z_i Z†_{i+1} + Z†_i Z_{i+1}) - h ∑_{i=1}^L (X_i + X†_i)
# ==============================================================================

"""
    build_potts_z3_mpo([T=Float64], L::Int; J=1.0, h=0.8) -> SymMPO{Z3Sector, T}

Z_3-symmetric MPO for the 3-state quantum Potts chain in the Fourier (X-eigenstate) basis
`{|q=0⟩, |q=1⟩, |q=2⟩}` where `X + X† = diag(2, -1, -1)` is diagonal and `Z` shifts `q -> q+1 mod 3`.
All matrix elements are purely real.
"""
function build_potts_z3_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.8) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = Z3Sector
    q0, q1, q2 = Z3Sector(0), Z3Sector(1), Z3Sector(2)
    V_phys = SymSpace{S}([q0 => 1, q1 => 1, q2 => 1]; isdual=false)
    V_w0 = SymSpace{S}([q0 => 1]; isdual=false)
    V_wL = SymSpace{S}([q0 => 1]; isdual=false)
    # Bulk bond: q0 => 2 (start, done), q2 (= -1 mod 3) carries Z, q1 (= +1 mod 3) carries Z†
    V_w  = SymSpace{S}([q0 => 2, q1 => 1, q2 => 1]; isdual=false)

    qs = (q0, q1, q2)
    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # Local field -h (X + X†): diag(-2h, +h, +h)
        _mpo_set_block!(Wi, q0, q0, q0, q0, q0, -2.0 * h; m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, q1, q0, q0, q1, q1,  Float64(h); m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, q2, q0, q0, q2, q2,  Float64(h); m_wR=d_slot, m_wL=1)

        if i < L
            # Emit Z (q -> q+1 mod 3) into wR = q2 (-1 mod 3)
            for k in 0:2
                s_in = Z3Sector(k)
                s_out = Z3Sector(k + 1)
                _mpo_set_block!(Wi, s_out, q2, q0, s_in, s_in, 1.0; m_wR=1, m_wL=1)
            end
            # Emit Z† (q -> q-1 mod 3) into wR = q1 (+1 mod 3)
            for k in 0:2
                s_in = Z3Sector(k)
                s_out = Z3Sector(k - 1)
                _mpo_set_block!(Wi, s_out, q1, q0, s_in, s_in, 1.0; m_wR=1, m_wL=1)
            end
        end
        if i > 1
            # Absorb -J Z† (q -> q-1 mod 3) from wL = q2 (-1 mod 3) -> wR = q0(d_slot)
            for k in 0:2
                s_in = Z3Sector(k)
                s_out = Z3Sector(k - 1)
                _mpo_set_block!(Wi, s_out, q0, q2, s_in, s_out, -J; m_wR=d_slot, m_wL=1)
            end
            # Absorb -J Z (q -> q+1 mod 3) from wL = q1 (+1 mod 3) -> wR = q0(d_slot)
            for k in 0:2
                s_in = Z3Sector(k)
                s_out = Z3Sector(k + 1)
                _mpo_set_block!(Wi, s_out, q0, q1, s_in, s_out, -J; m_wR=d_slot, m_wL=1)
            end
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_potts_z3_mpo(L::Int; J::Real=1.0, h::Real=0.8) =
    build_potts_z3_mpo(Float64, L; J=J, h=h)

potts_z3_target_sector(L::Int) = Z3Sector(0)

"""
    build_potts_d3_mpo([T=Float64], L::Int; J=1.0, h=0.8) -> SymMPO{D3Sector, T}

Non-Abelian `D_3 ≅ S_3`-symmetric MPO for the 3-state quantum Potts chain with physical space
`1 ⊕ 2 = A1 ⊕ E` (`D3Sector(0, false) ⊕ D3Sector(1, false)`), fusing both `Z` and `Z†` bond
channels into a single 2D irrep `E` (`V_w = [A1 => 2, E => 1]`).
"""
function build_potts_d3_mpo(::Type{T}, L::Int; J::Real=1.0, h::Real=0.8) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = D3Sector
    A1 = D3Sector(0, false)
    E  = D3Sector(1, false)
    V_phys = SymSpace{S}([A1 => 1, E => 1]; isdual=false)
    V_w0 = SymSpace{S}([A1 => 1]; isdual=false)
    V_wL = SymSpace{S}([A1 => 1]; isdual=false)
    V_w  = SymSpace{S}([A1 => 2, E => 1]; isdual=false)

    sq2 = sqrt(2.0)
    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # Local field -h (X + X†): -2h on A1, +h on E
        _mpo_set_block!(Wi, A1, A1, A1, A1, A1, -2.0 * h; m_wR=d_slot, m_wL=1)
        _mpo_set_block!(Wi, E,  A1, A1, E,  E,   Float64(h); m_wR=d_slot, m_wL=1)

        # Emit doublet (Z†, Z) into wR = E (coupled from wL = A1(1))
        if i < L
            _mpo_set_block!(Wi, E,  E, A1, A1, A1, sq2; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, A1, E, A1, E,  E,  1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, E,  E, A1, E,  E,  1.0; m_wR=1, m_wL=1)
        end
        # Absorb -J (Z, Z†) from wL = E into wR = A1(d_slot)
        if i > 1
            _mpo_set_block!(Wi, E,  A1, E, A1, E,  -J;       m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, A1, A1, E, E,  A1, -J * sq2; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, E,  A1, E, E,  E,  -J;       m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_potts_d3_mpo(L::Int; J::Real=1.0, h::Real=0.8) =
    build_potts_d3_mpo(Float64, L; J=J, h=h)

potts_d3_target_sector(L::Int) = D3Sector(0, false)

"""
    ed_potts3_ground_energy(L::Int; J=1.0, h=0.8) -> Float64

Exact diagonalization ground-state energy of the 3-state quantum Potts chain
`H = -J ∑ (Z_i Z†_{i+1} + Z†_i Z_{i+1}) - h ∑ (X_i + X†_i)` in the clock basis (dim `3^L`).
"""
function ed_potts3_ground_energy(L::Int; J::Real=1.0, h::Real=0.8)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    Jf, hf = Float64(J), Float64(h)
    dim = 3^L
    H = zeros(Float64, dim, dim)
    pow3 = [3^k for k in 0:(L - 1)]
    digits_buf = Vector{Int}(undef, L)

    for idx in 0:(dim - 1)
        col = idx + 1
        tmp = idx
        for k in 1:L
            digits_buf[k] = tmp % 3
            tmp ÷= 3
        end
        # Diagonal clock interaction: Z_i Z†_{i+1} + h.c. = 2 if q_i == q_{i+1}, else -1
        diag_val = 0.0
        for k in 1:(L - 1)
            diag_val -= Jf * (digits_buf[k] == digits_buf[k + 1] ? 2.0 : -1.0)
        end
        H[col, col] = diag_val
        # Off-diagonal transverse field -h (X_i + X†_i)
        for k in 1:L
            qk = digits_buf[k]
            for dq in (1, 2)
                qk_new = (qk + dq) % 3
                idx2 = idx + (qk_new - qk) * pow3[k]
                H[idx2 + 1, col] -= hf
            end
        end
    end
    return Float64(eigmin(Symmetric(H)))
end

# ==============================================================================
# 3. Spin-1/2 XXZ Chain:
#    H = ∑_{i=1}^{L-1} (Jxy * (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + Delta * S^z_i S^z_{i+1})
# ==============================================================================

"""
    build_xxz_u1_mpo([T=Float64], L::Int; Jxy=1.0, Delta=1.5) -> SymMPO{U1Sector, T}

U(1)-symmetric MPO for the spin-1/2 XXZ chain with doubled magnetization `2 S^z ∈ {-1, +1}`.
"""
function build_xxz_u1_mpo(::Type{T}, L::Int; Jxy::Real=1.0, Delta::Real=1.5) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = U1Sector
    u0 = U1Sector(0)
    up = U1Sector(1)
    dn = U1Sector(-1)
    wp = U1Sector(2)
    wm = U1Sector(-2)

    V_phys = SymSpace{S}([dn => 1, up => 1]; isdual=false)
    V_w0 = SymSpace{S}([u0 => 1]; isdual=false)
    V_wL = SymSpace{S}([u0 => 1]; isdual=false)
    # u0: 1=start, 2=done, 3=S^z; wm(-2)=S^+ emitted; wp(+2)=S^- emitted
    V_w  = SymSpace{S}([u0 => 3, wm => 1, wp => 1]; isdual=false)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            # Emit S^z into u0(3)
            _mpo_set_block!(Wi, up, u0, u0, up, up,  0.5; m_wR=3, m_wL=1)
            _mpo_set_block!(Wi, dn, u0, u0, dn, dn, -0.5; m_wR=3, m_wL=1)
            # Emit S^+ (dn -> up) into wm(-2)
            _mpo_set_block!(Wi, up, wm, u0, dn, dn, 1.0; m_wR=1, m_wL=1)
            # Emit S^- (up -> dn) into wp(+2)
            _mpo_set_block!(Wi, dn, wp, u0, up, up, 1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb Delta * S^z from u0(3) -> u0(d_slot)
            _mpo_set_block!(Wi, up, u0, u0, up, up,  0.5 * Delta; m_wR=d_slot, m_wL=3)
            _mpo_set_block!(Wi, dn, u0, u0, dn, dn, -0.5 * Delta; m_wR=d_slot, m_wL=3)
            # Absorb (Jxy/2) * S^- (up -> dn) from wm(-2) -> u0(d_slot)
            _mpo_set_block!(Wi, dn, u0, wm, up, dn, 0.5 * Jxy; m_wR=d_slot, m_wL=1)
            # Absorb (Jxy/2) * S^+ (dn -> up) from wp(+2) -> u0(d_slot)
            _mpo_set_block!(Wi, up, u0, wp, dn, up, 0.5 * Jxy; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_xxz_u1_mpo(L::Int; Jxy::Real=1.0, Delta::Real=1.5) =
    build_xxz_u1_mpo(Float64, L; Jxy=Jxy, Delta=Delta)

xxz_u1_target_sector(L::Int) = isodd(L) ? U1Sector(1) : U1Sector(0)

"""
    build_xxz_o2_mpo([T=Float64], L::Int; Jxy=1.0, Delta=1.5) -> SymMPO{O2Sector, T}

Non-Abelian `O(2) ≅ U(1) ⋊ Z_2` (`CU1Sector`) MPO for the spin-1/2 XXZ chain.
The physical site is the single `two_j = 1` doublet `O2Sector(1, 2)`, `S^z` is carried
by the parity-odd 1D irrep `O2Sector(0, 1)`, and `(S^+, S^-)` are unified into the single
2D irrep `O2Sector(2, 2)`.
"""
function build_xxz_o2_mpo(::Type{T}, L::Int; Jxy::Real=1.0, Delta::Real=1.5) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = O2Sector
    op = O2Sector(0, 0) # 0+ (trivial)
    om = O2Sector(0, 1) # 0- (charge-conjugation odd -> σ^z)
    d1 = O2Sector(1, 2) # spin-1/2 doublet (2S^z = ±1)
    d2 = O2Sector(2, 2) # spin-flip doublet (2S^z = ±2)

    V_phys = SymSpace{S}([d1 => 1]; isdual=false)
    V_w0 = SymSpace{S}([op => 1]; isdual=false)
    V_wL = SymSpace{S}([op => 1]; isdual=false)
    V_w  = SymSpace{S}([op => 2, om => 1, d2 => 1]; isdual=false)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            # Emit S^z = 0.5 σ^z into om (0-)
            _mpo_set_block!(Wi, d1, om, op, d1, d1, 0.5; m_wR=1, m_wL=1)
            # Emit (S^-, S^+) doublet into d2
            _mpo_set_block!(Wi, d1, d2, op, d1, d1, 1.0; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb Delta * S^z from om -> op(d_slot)
            _mpo_set_block!(Wi, d1, op, om, d1, d1, 0.5 * Delta; m_wR=d_slot, m_wL=1)
            # Absorb (Jxy/2) * (S^+, S^-) from d2 -> op(d_slot)
            _mpo_set_block!(Wi, d1, op, d2, d1, d1, 0.5 * Jxy; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_xxz_o2_mpo(L::Int; Jxy::Real=1.0, Delta::Real=1.5) =
    build_xxz_o2_mpo(Float64, L; Jxy=Jxy, Delta=Delta)

"""
    xxz_o2_target_sector(L::Int) -> O2Sector

Ground-state O(2) sector for antiferromagnetic spin-1/2 XXZ (`Jxy > 0`):
- odd `L`: doublet `O2Sector(1, 2)`
- even `L` with `L/2` odd (`L = 2, 6, 10, ...`): `O2Sector(0, 1)` (`0-`, Marshall sign `-1`)
- even `L` with `L/2` even (`L = 4, 8, 12, ...`): `O2Sector(0, 0)` (`0+`, Marshall sign `+1`)
"""
function xxz_o2_target_sector(L::Int)
    isodd(L) && return O2Sector(1, 2)
    return isodd(L ÷ 2) ? O2Sector(0, 1) : O2Sector(0, 0)
end

"""
    ed_xxz_ground_energy(L::Int; Jxy=1.0, Delta=1.5) -> Float64

Exact diagonalization ground-state energy of the spin-1/2 XXZ chain over all `S^z` blocks.
"""
function ed_xxz_ground_energy(L::Int; Jxy::Real=1.0, Delta::Real=1.5)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    L == 1 && return 0.0
    jxy = Float64(Jxy)
    del = Float64(Delta)
    best_E = Inf

    # Diagonalize each fixed-magnetization sector (n_up = 0..L) independently
    dim_all = 1 << L
    by_nup = [Int[] for _ in 0:L]
    for s in 0:(dim_all - 1)
        push!(by_nup[count_ones(s) + 1], s)
    end

    for states in by_nup
        d = length(states)
        idx = Dict{Int, Int}()
        sizehint!(idx, d)
        for (k, s) in enumerate(states)
            idx[s] = k
        end
        H = zeros(Float64, d, d)
        for (col, s) in enumerate(states)
            diag_val = 0.0
            for i in 0:(L - 2)
                bi = (s >> i) & 1
                bj = (s >> (i + 1)) & 1
                diag_val += del * (bi == bj ? 0.25 : -0.25)
                if bi != bj
                    s2 = xor(s, (1 << i) | (1 << (i + 1)))
                    H[idx[s2], col] += 0.5 * jxy
                end
            end
            H[col, col] = diag_val
        end
        e0 = Float64(eigmin(Symmetric(H)))
        best_E = min(best_E, e0)
    end
    return best_E
end

# ==============================================================================
# 4. Spinless Interacting Fermions (t-V Chain):
#    H = -t ∑_{i=1}^{L-1} (c†_i c_{i+1} + c†_{i+1} c_i) + V ∑_{i=1}^{L-1} n_i n_{i+1}
# ==============================================================================

"""
    build_spinless_fermion_mpo([T=Float64], L::Int; t=1.0, V=0.5) -> SymMPO{FermionNumber, T}

Fermionic `FermionNumber = FermionParity ⊠ U1Sector` MPO for the 1D spinless t-V chain.
Contains ZERO Jordan-Wigner string operators: nearest-neighbor fermionic creation/annihilation
channels carry odd `FermionParity` on the MPO bond (`fZ2(1) ⊠ U1(±1)`).
"""
function build_spinless_fermion_mpo(::Type{T}, L::Int; t::Real=1.0, V::Real=0.5) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = FermionNumber
    f0  = FermionNumber(0)
    f1  = FermionNumber(1)
    fm1 = FermionNumber(-1)

    V_phys = SymSpace{S}([f0 => 1, f1 => 1]; isdual=false)
    V_w0 = SymSpace{S}([f0 => 1]; isdual=false)
    V_wL = SymSpace{S}([f0 => 1]; isdual=false)
    # f0: 1=start, 2=done, 3=n_i; fm1: -t c† emitted; f1: -t c emitted
    V_w  = SymSpace{S}([f0 => 3, fm1 => 1, f1 => 1]; isdual=false)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            # Emit n_i into f0(3)
            _mpo_set_block!(Wi, f1, f0, f0, f1, f1, 1.0; m_wR=3, m_wL=1)
            # Emit -t c†_i (f0 -> f1) into fm1
            _mpo_set_block!(Wi, f1, fm1, f0, f0, f0, -t; m_wR=1, m_wL=1)
            # Emit -t c_i (f1 -> f0) into f1
            _mpo_set_block!(Wi, f0, f1, f0, f1, f1, -t; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb V n_{i+1} from f0(3) -> f0(d_slot)
            _mpo_set_block!(Wi, f1, f0, f0, f1, f1, V; m_wR=d_slot, m_wL=3)
            # Absorb c_{i+1} (f1 -> f0) from fm1 -> f0(d_slot)
            _mpo_set_block!(Wi, f0, f0, fm1, f1, f0, 1.0; m_wR=d_slot, m_wL=1)
            # Absorb c†_{i+1} (f0 -> f1) from f1 -> f0(d_slot)
            _mpo_set_block!(Wi, f1, f0, f1, f0, f1, 1.0; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_spinless_fermion_mpo(L::Int; t::Real=1.0, V::Real=0.5) =
    build_spinless_fermion_mpo(Float64, L; t=t, V=V)

spinless_fermion_target_sector(L::Int, N_elec::Int=L ÷ 2) = FermionNumber(N_elec)

"""
    ed_spinless_fermion_ground_energy(L::Int, N_elec::Int; t=1.0, V=0.5) -> Float64

Exact Jordan-Wigner diagonalization ground-state energy of the 1D spinless t-V chain
in the fixed particle-number sector `N_elec`.
"""
function ed_spinless_fermion_ground_energy(L::Int, N_elec::Int; t::Real=1.0, V::Real=0.5)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    (0 <= N_elec <= L) || throw(ArgumentError("N_elec=$N_elec out of range 0:$L"))
    tf, Vf = Float64(t), Float64(V)

    states = Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_elec]
    d = length(states)
    idx = Dict{Int, Int}(s => k for (k, s) in enumerate(states))
    H = zeros(Float64, d, d)
    for (col, s) in enumerate(states)
        diag_val = 0.0
        for i in 0:(L - 2)
            ni = (s >> i) & 1
            nj = (s >> (i + 1)) & 1
            diag_val += Vf * ni * nj
            if ni != nj
                # Nearest-neighbor fermion hop has Jordan-Wigner sign +1
                s2 = xor(s, (1 << i) | (1 << (i + 1)))
                H[idx[s2], col] -= tf
            end
        end
        H[col, col] = diag_val
    end
    return Float64(eigmin(Symmetric(H)))
end

# ==============================================================================
# 5. 1D Fermi-Hubbard Chain:
#    H = -t ∑_{i,σ} (c†_{iσ} c_{i+1,σ} + h.c.) + U ∑_i n_{i↑} n_{i↓}
# ==============================================================================

"""
    build_hubbard_abelian_mpo([T=Float64], L::Int; t=1.0, U=4.0) -> SymMPO{HubbardAbelian, T}

Fermionic `HubbardAbelian = FermionParity ⊠ U1(N_↑) ⊠ U1(N_↓)` MPO for the 1D Fermi-Hubbard
chain using local canonical Fock basis `{|0⟩, |↑⟩, |↓⟩, |↑↓⟩ = c†_↑ c†_↓ |0⟩}` and local
fermion-parity-dressed nearest-neighbor hopping operators `(c†_{iσ} P_i) ⊗ c_{i+1,σ} + h.c.`
(zero Jordan-Wigner strings across bonds).
"""
function build_hubbard_abelian_mpo(::Type{T}, L::Int; t::Real=1.0, U::Real=4.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = HubbardAbelian
    s00 = HubbardAbelian(0, 0)
    s10 = HubbardAbelian(1, 0)
    s01 = HubbardAbelian(0, 1)
    s11 = HubbardAbelian(1, 1)
    wm10 = HubbardAbelian(-1, 0)
    wp10 = HubbardAbelian(1, 0)
    wm01 = HubbardAbelian(0, -1)
    wp01 = HubbardAbelian(0, 1)

    V_phys = SymSpace{S}([s00 => 1, s10 => 1, s01 => 1, s11 => 1]; isdual=false)
    V_w0 = SymSpace{S}([s00 => 1]; isdual=false)
    V_wL = SymSpace{S}([s00 => 1]; isdual=false)
    V_w  = SymSpace{S}([s00 => 2, wm10 => 1, wp10 => 1, wm01 => 1, wp01 => 1]; isdual=false)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # On-site Hubbard repulsion U n_↑ n_↓ on |↑↓⟩ = s11
        _mpo_set_block!(Wi, s11, s00, s00, s11, s11, U; m_wR=d_slot, m_wL=1)

        if i < L
            # Spin-↑: -t (c†_↑ P) emitted into wm10 (-1, 0)
            # |0⟩ -> |↑⟩: +1;  |↓⟩ -> -|↑↓⟩: -1
            _mpo_set_block!(Wi, s10, wm10, s00, s00, s00, -t; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s11, wm10, s00, s01, s01,  t; m_wR=1, m_wL=1)

            # Spin-↑: -t (P c_↑) emitted into wp10 (+1, 0)
            # |↑⟩ -> |0⟩: +1;  |↑↓⟩ -> -|↓⟩: -1
            _mpo_set_block!(Wi, s00, wp10, s00, s10, s10, -t; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s01, wp10, s00, s11, s11,  t; m_wR=1, m_wL=1)

            # Spin-↓: -t (c†_↓ P) emitted into wm01 (0, -1)
            # |0⟩ -> |↓⟩: +1;  |↑⟩ -> c†_↓(-|↑⟩) = +|↑↓⟩: +1
            _mpo_set_block!(Wi, s01, wm01, s00, s00, s00, -t; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s11, wm01, s00, s10, s10, -t; m_wR=1, m_wL=1)

            # Spin-↓: -t (P c_↓) emitted into wp01 (0, +1)
            # |↓⟩ -> |0⟩: +1;  |↑↓⟩ -> P(-|↑⟩) = +|↑⟩: +1
            _mpo_set_block!(Wi, s00, wp01, s00, s01, s01, -t; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s10, wp01, s00, s11, s11, -t; m_wR=1, m_wL=1)
        end
        if i > 1
            # Spin-↑: absorb c_↑ from wm10 -> s00(d_slot)
            _mpo_set_block!(Wi, s00, s00, wm10, s10, s00, 1.0; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s01, s00, wm10, s11, s01, 1.0; m_wR=d_slot, m_wL=1)

            # Spin-↑: absorb c†_↑ from wp10 -> s00(d_slot)
            _mpo_set_block!(Wi, s10, s00, wp10, s00, s10, 1.0; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s11, s00, wp10, s01, s11, 1.0; m_wR=d_slot, m_wL=1)

            # Spin-↓: absorb c_↓ from wm01 -> s00(d_slot)
            # |↓⟩ -> |0⟩: +1;  |↑↓⟩ -> -|↑⟩: -1
            _mpo_set_block!(Wi, s00, s00, wm01, s01, s00,  1.0; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s10, s00, wm01, s11, s10, -1.0; m_wR=d_slot, m_wL=1)

            # Spin-↓: absorb c†_↓ from wp01 -> s00(d_slot)
            # |0⟩ -> |↓⟩: +1;  |↑⟩ -> -|↑↓⟩: -1
            _mpo_set_block!(Wi, s01, s00, wp01, s00, s01,  1.0; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s11, s00, wp01, s10, s11, -1.0; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_hubbard_abelian_mpo(L::Int; t::Real=1.0, U::Real=4.0) =
    build_hubbard_abelian_mpo(Float64, L; t=t, U=U)

hubbard_abelian_target_sector(L::Int, N_up::Int=L ÷ 2, N_dn::Int=L - (L ÷ 2)) =
    HubbardAbelian(N_up, N_dn)

"""
    build_hubbard_su2_mpo([T=Float64], L::Int; t=1.0, U=4.0) -> SymMPO{HubbardSU2, T}

Spin-adapted `HubbardSU2 = FermionParity ⊠ U1(N) ⊠ SU2(S)` MPO for the 1D Fermi-Hubbard chain:
- Physical space: empty `(even, 0, j=0)`, singly-occupied doublet `(odd, 1, j=1/2)`,
  and doubly-occupied singlet `(even, 2, j=0)`.
- Bulk MPO bond space: `[w0=(0, 0) => 2, wm1=(-1, 1/2) => 1, wp1=(+1, 1/2) => 1]`.
"""
function build_hubbard_su2_mpo(::Type{T}, L::Int; t::Real=1.0, U::Real=4.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = HubbardSU2
    s0  = HubbardSU2(0, 0)   # |0⟩
    s1  = HubbardSU2(1, 1)   # |↑⟩, |↓⟩ (j = 1/2)
    s2  = HubbardSU2(2, 0)   # |↑↓⟩
    wm1 = HubbardSU2(-1, 1)  # spin-1/2 creation bond
    wp1 = HubbardSU2(1, 1)   # spin-1/2 annihilation bond

    V_phys = SymSpace{S}([s0 => 1, s1 => 1, s2 => 1]; isdual=false)
    V_w0 = SymSpace{S}([s0 => 1]; isdual=false)
    V_wL = SymSpace{S}([s0 => 1]; isdual=false)
    V_w  = SymSpace{S}([s0 => 2, wm1 => 1, wp1 => 1]; isdual=false)

    sq2 = sqrt(2.0)
    tf = Float64(t)
    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # On-site Hubbard interaction U n_↑ n_↓ on doubly-occupied singlet s2
        _mpo_set_block!(Wi, s2, s0, s0, s2, s2, U; m_wR=d_slot, m_wL=1)

        if i < L
            # Emit spin-1/2 creation doublet into wm1
            _mpo_set_block!(Wi, s1, wm1, s0, s0, s0,  sq2; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s2, wm1, s0, s1, s1, -1.0; m_wR=1, m_wL=1)
            # Emit spin-1/2 annihilation doublet into wp1
            _mpo_set_block!(Wi, s0, wp1, s0, s1, s1,  1.0; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, s1, wp1, s0, s2, s2,  sq2; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb spin-1/2 annihilation doublet from wm1 -> s0(d_slot)
            _mpo_set_block!(Wi, s0, s0, wm1, s1, s0,  sq2 * tf; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s1, s0, wm1, s2, s1, -tf;       m_wR=d_slot, m_wL=1)
            # Absorb spin-1/2 creation doublet from wp1 -> s0(d_slot)
            _mpo_set_block!(Wi, s1, s0, wp1, s0, s1, -tf;       m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, s2, s0, wp1, s1, s2, -sq2 * tf; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_hubbard_su2_mpo(L::Int; t::Real=1.0, U::Real=4.0) =
    build_hubbard_su2_mpo(Float64, L; t=t, U=U)

hubbard_su2_target_sector(L::Int, N_elec::Int=L, two_s::Int=isodd(N_elec) ? 1 : 0) =
    HubbardSU2(N_elec, two_s)

"""
    ed_hubbard_ground_energy(L::Int, N_up::Int, N_dn::Int; t=1.0, U=4.0) -> Float64

Exact diagonalization ground-state energy of the 1D Fermi-Hubbard chain in the fixed
`(N_up, N_dn)` sector using exact spin-separated Fock bitmasks (dim `binomial(L, N_up) * binomial(L, N_dn)`).
"""
function ed_hubbard_ground_energy(L::Int, N_up::Int, N_dn::Int; t::Real=1.0, U::Real=4.0)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    (0 <= N_up <= L && 0 <= N_dn <= L) ||
        throw(ArgumentError("(N_up, N_dn) = ($N_up, $N_dn) out of range 0:$L"))
    tf, Uf = Float64(t), Float64(U)

    up_states = Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_up]
    dn_states = Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_dn]
    n_up, n_dn = length(up_states), length(dn_states)
    up_idx = Dict{Int, Int}(s => k for (k, s) in enumerate(up_states))
    dn_idx = Dict{Int, Int}(s => k for (k, s) in enumerate(dn_states))

    # Build 1-species tight-binding hopping matrices H_hop_up, H_hop_dn
    H_up = zeros(Float64, n_up, n_up)
    for (col, s) in enumerate(up_states)
        for i in 0:(L - 2)
            if (((s >> i) & 1) != ((s >> (i + 1)) & 1))
                s2 = xor(s, (1 << i) | (1 << (i + 1)))
                H_up[up_idx[s2], col] -= tf
            end
        end
    end
    H_dn = zeros(Float64, n_dn, n_dn)
    for (col, s) in enumerate(dn_states)
        for i in 0:(L - 2)
            if (((s >> i) & 1) != ((s >> (i + 1)) & 1))
                s2 = xor(s, (1 << i) | (1 << (i + 1)))
                H_dn[dn_idx[s2], col] -= tf
            end
        end
    end

    # Assemble full (n_up * n_dn) × (n_up * n_dn) Hamiltonian:
    # H = H_up ⊗ I_dn + I_up ⊗ H_dn + U * diag(count_ones(s_up & s_dn))
    dim = n_up * n_dn
    H = kron(H_up, Matrix{Float64}(I, n_dn, n_dn)) +
        kron(Matrix{Float64}(I, n_up, n_up), H_dn)
    idx_tot = 0
    for su in up_states, sd in dn_states
        idx_tot += 1
        H[idx_tot, idx_tot] += Uf * count_ones(su & sd)
    end
    return Float64(eigmin(Symmetric(H)))
end

# ==============================================================================
# 6. Spin-s (default Spin-1/2) SU(2) Heisenberg Chain:
#    H = J ∑_{i=1}^{L-1} S_i ⋅ S_{i+1}
# ==============================================================================

"""
    build_heisenberg_su2_mpo([T=Float64], L::Int; J=1.0, two_s=1) -> SymMPO{SU2Sector, T}

SU(2)-symmetric spin-`s` (`s = two_s / 2`) Heisenberg MPO for `H = J ∑ S_i ⋅ S_{i+1}`,
using Condon-Shortley Wigner-Eckart bond channel `SU2Sector(2)` (spin-1 vector operator).
"""
function build_heisenberg_su2_mpo(::Type{T}, L::Int; J::Real=1.0, two_s::Int=1) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))
    S = SU2Sector
    j0 = SU2Sector(0)
    js = SU2Sector(two_s)
    j1 = SU2Sector(2)

    V_phys = SymSpace{S}([js => 1]; isdual=false)
    V_w0 = SymSpace{S}([j0 => 1]; isdual=false)
    V_wL = SymSpace{S}([j0 => 1]; isdual=false)
    V_w  = two_s > 0 ? SymSpace{S}([j0 => 2, j1 => 1]; isdual=false) : SymSpace{S}([j0 => 2]; isdual=false)

    s = two_s / 2.0
    s_norm = sqrt(s * (s + 1.0))
    c_emit = s_norm
    c_abs  = -Float64(J) * s_norm

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if two_s > 0
            if i < L
                _mpo_set_block!(Wi, js, j1, j0, js, js, c_emit; m_wR=1, m_wL=1)
            end
            if i > 1
                _mpo_set_block!(Wi, js, j0, j1, js, js, c_abs; m_wR=d_slot, m_wL=1)
            end
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_heisenberg_su2_mpo(L::Int; J::Real=1.0, two_s::Int=1) =
    build_heisenberg_su2_mpo(Float64, L; J=J, two_s=two_s)

heisenberg_su2_target_sector(L::Int; two_s::Int=1) =
    isodd(L * two_s) ? SU2Sector(two_s) : SU2Sector(0)

"""
    ed_heisenberg_su2_ground_energy(L::Int; J=1.0, two_s=1) -> Float64

Exact diagonalization ground-state energy of the spin-`s` Heisenberg chain `H = J ∑ S_i ⋅ S_{i+1}`.
"""
function ed_heisenberg_su2_ground_energy(L::Int; J::Real=1.0, two_s::Int=1)
    if two_s == 1
        return ed_xxz_ground_energy(L; Jxy=J, Delta=J)
    end
    H = DMRGSU2GPU.dense_heisenberg_hamiltonian(L; two_s=two_s, J=J)
    return Float64(eigmin(Symmetric(H)))
end

# ==============================================================================
# 7. SO(4) Bilinear Spin-Orbital / Two-Channel Chain:
#    H = ∑_{i=1}^{L-1} (J1 * S_i ⋅ S_{i+1} + J2 * T_i ⋅ T_{i+1})
# ==============================================================================

"""
    build_so4_chain_mpo([T=Float64], L::Int; J1=1.0, J2=0.7) -> SymMPO{SO4Sector, T}

SO(4)-symmetric MPO (`SO(4) ≅ (SU(2)_1 × SU(2)_2)/Z_2`) on physical vector sites
`SO4Sector(1, 1)` (`j1 = 1/2, j2 = 1/2`, dim 4) for the bilinear spin-orbital chain
`H = ∑ (J1 S_i ⋅ S_{i+1} + J2 T_i ⋅ T_{i+1})`.
"""
function build_so4_chain_mpo(::Type{T}, L::Int; J1::Real=1.0, J2::Real=0.7) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = SO4Sector
    s0 = SO4Sector(0, 0)
    sp = SO4Sector(1, 1) # (j1=1/2, j2=1/2), dim 4
    v1 = SO4Sector(2, 0) # spin-1 on channel 1 (dim 3)
    v2 = SO4Sector(0, 2) # spin-1 on channel 2 (dim 3)

    V_phys = SymSpace{S}([sp => 1]; isdual=false)
    V_w0 = SymSpace{S}([s0 => 1]; isdual=false)
    V_wL = SymSpace{S}([s0 => 1]; isdual=false)
    V_w  = SymSpace{S}([s0 => 2, v1 => 1, v2 => 1]; isdual=false)

    s_norm = sqrt(0.75) # sqrt(s(s+1)) for s = 1/2
    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            _mpo_set_block!(Wi, sp, v1, s0, sp, sp, s_norm; m_wR=1, m_wL=1)
            _mpo_set_block!(Wi, sp, v2, s0, sp, sp, s_norm; m_wR=1, m_wL=1)
        end
        if i > 1
            _mpo_set_block!(Wi, sp, s0, v1, sp, sp, -Float64(J1) * s_norm; m_wR=d_slot, m_wL=1)
            _mpo_set_block!(Wi, sp, s0, v2, sp, sp, -Float64(J2) * s_norm; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_so4_chain_mpo(L::Int; J1::Real=1.0, J2::Real=0.7) =
    build_so4_chain_mpo(Float64, L; J1=J1, J2=J2)

so4_chain_target_sector(L::Int) = isodd(L) ? SO4Sector(1, 1) : SO4Sector(0, 0)

"""
    ed_so4_chain_ground_energy(L::Int; J1=1.0, J2=0.7) -> Float64

Exact ground-state energy of the SO(4) bilinear spin-orbital chain
`H = ∑ (J1 S_i ⋅ S_{i+1} + J2 T_i ⋅ T_{i+1}) = E_0^{Heis}(L; J1) + E_0^{Heis}(L; J2)`.
"""
function ed_so4_chain_ground_energy(L::Int; J1::Real=1.0, J2::Real=0.7)
    return ed_heisenberg_su2_ground_energy(L; J=J1, two_s=1) +
           ed_heisenberg_su2_ground_energy(L; J=J2, two_s=1)
end

# ==============================================================================
# 8. SU(3) Lai-Sutherland Permutation Chain:
#    H = J ∑_{i=1}^{L-1} P_{i, i+1}   on fundamental 3 = SU3Sector(1, 0) sites
# ==============================================================================

"""
    build_su3_lai_sutherland_mpo([T=Float64], L::Int; J=1.0) -> SymMPO{SU3Sector, T}

SU(3)-symmetric MPO (`GenericFusion` with outer multiplicity) for the Lai-Sutherland
permutation chain `H = J ∑ P_{i, i+1}` on fundamental `3 = SU3Sector(1, 0)` sites.

Uses the exact adjoint-channel identity `P_{12} = (1/3) I + (8/3) ∑_{a=1}^8 E^a_1 A^a_2`
through the 8-dimensional adjoint bond `SU3Sector(1, 1)` (`V_w = [(0,0) => 2, (1,1) => 1]`).
"""
function build_su3_lai_sutherland_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = SU3Sector
    u    = SU3Sector(0, 0) # singlet 1
    fund = SU3Sector(1, 0) # fundamental 3
    adj  = SU3Sector(1, 1) # adjoint 8

    V_phys = SymSpace{S}([fund => 1]; isdual=false)
    V_w0 = SymSpace{S}([u => 1]; isdual=false)
    V_wL = SymSpace{S}([u => 1]; isdual=false)
    V_w  = SymSpace{S}([u => 2, adj => 1]; isdual=false)

    # Exact CG normalization: ∑_a C(3, 8 -> 3) conj(C(8, 3 -> 3)) = (3/8) * (P_{12} - I/3)
    c_scale = sqrt(8.0 / 3.0)
    c_emit  = c_scale
    c_abs   = Float64(J) * c_scale
    c_shift = Float64(J) / 3.0

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        # Constant (J/3) I per bond (L - 1 bonds total, placed on sites 1 .. L-1)
        if i < L
            _mpo_set_block!(Wi, fund, u, u, fund, fund, c_shift; m_wR=d_slot, m_wL=1)
            # Emit adjoint 8 generator
            _mpo_set_block!(Wi, fund, adj, u, fund, fund, c_emit; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb adjoint 8 generator
            _mpo_set_block!(Wi, fund, u, adj, fund, fund, c_abs; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_su3_lai_sutherland_mpo(L::Int; J::Real=1.0) =
    build_su3_lai_sutherland_mpo(Float64, L; J=J)

"""
    su3_lai_sutherland_target_sector(L::Int) -> SU3Sector

Ground-state SU(3) irrep for antiferromagnetic (`J > 0`) Lai-Sutherland chain on `L`
fundamental `(1, 0)` sites:
- `L % 3 == 0`: singlet `SU3Sector(0, 0)` (dim 1)
- `L % 3 == 1`: fundamental `SU3Sector(1, 0)` (dim 3)
- `L % 3 == 2`: anti-fundamental `SU3Sector(0, 1)` (dim 3)
"""
function su3_lai_sutherland_target_sector(L::Int)
    m = mod(L, 3)
    m == 0 && return SU3Sector(0, 0)
    m == 1 && return SU3Sector(1, 0)
    return SU3Sector(0, 1)
end

"""
    ed_su3_lai_sutherland_ground_energy(L::Int; J=1.0) -> Float64

Exact diagonalization ground-state energy of the SU(3) Lai-Sutherland chain
`H = J ∑_{i=1}^{L-1} P_{i, i+1}` on `3^L` states, exploiting color-number `(N_1, N_2, N_3)`
block diagonalization.
"""
function ed_su3_lai_sutherland_ground_energy(L::Int; J::Real=1.0)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    L == 1 && return 0.0
    Jf = Float64(J)

    # For J > 0, the global ground state always lies in the most balanced color-weight sector
    # (N1, N2, N3) with |Ni - Nj| <= 1; for J <= 0, ferromagnetic (L, 0, 0) gives E = J*(L-1).
    if Jf <= 0.0
        return Jf * (L - 1)
    end

    # Enumerate states in the balanced color-weight sector (n0, n1, n2)
    q, rem = divrem(L, 3)
    n0 = q + (rem >= 1 ? 1 : 0)
    n1 = q + (rem >= 2 ? 1 : 0)
    n2 = q

    # Recursive enumeration of all length-L base-3 words with counts (n0, n1, n2)
    words = Vector{Vector{Int}}()
    buf = Vector{Int}(undef, L)
    function _gen(pos::Int, r0::Int, r1::Int, r2::Int)
        if pos > L
            push!(words, copy(buf))
            return
        end
        if r0 > 0; buf[pos] = 0; _gen(pos + 1, r0 - 1, r1, r2); end
        if r1 > 0; buf[pos] = 1; _gen(pos + 1, r0, r1 - 1, r2); end
        if r2 > 0; buf[pos] = 2; _gen(pos + 1, r0, r1, r2 - 1); end
    end
    _gen(1, n0, n1, n2)

    # Encode words as integers for O(1) lookup
    encode(w) = foldl((acc, d) -> 3 * acc + d, w; init=0)
    codes = Int[encode(w) for w in words]
    idx_map = Dict{Int, Int}(c => k for (k, c) in enumerate(codes))
    d = length(words)
    H = zeros(Float64, d, d)
    pow3 = [3^(L - i) for i in 1:L]

    for (col, w) in enumerate(words)
        c = codes[col]
        diag_val = 0.0
        for i in 1:(L - 1)
            ci, cj = w[i], w[i + 1]
            if ci == cj
                diag_val += Jf
            else
                c2 = c + (cj - ci) * pow3[i] + (ci - cj) * pow3[i + 1]
                H[idx_map[c2], col] += Jf
            end
        end
        H[col, col] = diag_val
    end
    return Float64(eigmin(Symmetric(H)))
end

# ==============================================================================
# 9. Fibonacci Golden Chain:
#    H = -J ∑_{i=1}^{L-1} P^1_{ττ}(i, i+1)   on τ anyons (FibonacciAnyon)
# ==============================================================================

"""
    build_fibonacci_golden_chain_mpo([T=ComplexF64], L::Int; J=1.0) -> SymMPO{FibonacciAnyon, T}

Exact 3-bond-state anyonic MPO (`V_w = [I => 2, τ => 1]`) for the Fibonacci Golden Chain
`H = -J ∑_{i=1}^{L-1} P^1_{ττ}(i, i+1)`, derived from the Fibonacci F-matrix identity:
`P^1_{ττ} = φ^{-2} I + φ^{-1} M_τ`, where `φ = (1 + √5)/2`.
"""
function build_fibonacci_golden_chain_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = FibonacciAnyon
    u = FibonacciAnyon(:I)
    τ = FibonacciAnyon(:τ)
    φ = Float64(MathConstants.golden)

    V_phys = SymSpace{S}([τ => 1]; isdual=false)
    V_w0 = SymSpace{S}([u => 1]; isdual=false)
    V_wL = SymSpace{S}([u => 1]; isdual=false)
    V_w  = SymSpace{S}([u => 2, τ => 1]; isdual=false)

    Jf = Float64(J)
    c_shift = -Jf / (φ * φ)
    c_emit  = 1.0 / sqrt(φ)
    c_abs   = -Jf / sqrt(φ)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            # Constant -J / φ^2 per bond (sites 1 .. L-1)
            _mpo_set_block!(Wi, τ, u, u, τ, τ, c_shift; m_wR=d_slot, m_wL=1)
            # Emit τ bond operator
            _mpo_set_block!(Wi, τ, τ, u, τ, τ, c_emit; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb τ bond operator
            _mpo_set_block!(Wi, τ, u, τ, τ, τ, c_abs; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_fibonacci_golden_chain_mpo(L::Int; J::Real=1.0) =
    build_fibonacci_golden_chain_mpo(ComplexF64, L; J=J)

fibonacci_golden_chain_target_sector(L::Int) =
    L == 1 ? FibonacciAnyon(:τ) : FibonacciAnyon(:I)

# Generic exact fusion-tree ED for H = -J ∑_{i=1}^{L-1} P^1_{xx}(i, i+1) on L anyons `x`
function _ed_anyon_projector_chain(L::Int, x::S, total_charge::S; J::Real=1.0) where {S<:AbstractSector}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    u = sector_unit(S)
    L == 1 && (total_charge == x ? (return 0.0) : throw(ArgumentError("L=1 requires total_charge == $x")))

    # Enumerate all valid left-associated fusion paths (a_0=u, a_1=x, ..., a_L=total_charge)
    paths = Vector{Vector{S}}()
    cur = Vector{S}(undef, L + 1)
    cur[1] = u
    function _dfs(step::Int)
        if step == L + 1
            if cur[L + 1] == total_charge
                push!(paths, copy(cur))
            end
            return
        end
        for nxt in sector_fusion(cur[step], x)
            cur[step + 1] = nxt
            _dfs(step + 1)
        end
    end
    _dfs(1)
    isempty(paths) && throw(ArgumentError("No valid fusion tree for L=$L anyons of type $x fusing to $total_charge"))

    d = length(paths)
    path_idx = Dict{Vector{S}, Int}(p => k for (k, p) in enumerate(paths))
    H = zeros(ComplexF64, d, d)
    Jf = Float64(J)

    for (col, p) in enumerate(paths)
        for i in 1:(L - 1)
            a = p[i]       # bond before site i
            m = p[i + 1]   # bond between site i and i+1
            b = p[i + 2]   # bond after site i+1
            # P^1_{xx} only connects a == b (since N^b_{a, 1} = δ_{a,b})
            a == b || continue
            fm = sector_Fsymbol(a, x, x, b, m, u)
            abs(fm) <= 1e-15 && continue
            for mp in sector_fusion(a, x)
                sector_Nsymbol(mp, x, b) > 0 || continue
                fmp = sector_Fsymbol(a, x, x, b, mp, u)
                abs(fmp) <= 1e-15 && continue
                p2 = copy(p)
                p2[i + 1] = mp
                row = path_idx[p2]
                H[row, col] -= Jf * conj(fmp) * fm
            end
        end
    end
    return Float64(eigmin(Hermitian(H)))
end

"""
    ed_fibonacci_golden_chain_ground_energy(L::Int, total_charge; J=1.0) -> Float64

Exact diagonalization ground-state energy of the Fibonacci Golden Chain
`H = -J ∑_{i=1}^{L-1} P^1_{ττ}(i, i+1)` in the fusion-tree Hilbert space of `L` `τ`-anyons
fusing to `total_charge` (`FibonacciAnyon(:I)` or `FibonacciAnyon(:τ)`, or `:I` / `:τ`).
"""
function ed_fibonacci_golden_chain_ground_energy(
    L::Int, total_charge::Union{FibonacciAnyon, Symbol}=fibonacci_golden_chain_target_sector(L);
    J::Real=1.0
)
    tc = total_charge isa Symbol ? FibonacciAnyon(total_charge) : total_charge
    return _ed_anyon_projector_chain(L, FibonacciAnyon(:τ), tc; J=J)
end

# ==============================================================================
# 10. Ising Anyon Chain:
#     H = -J ∑_{i=1}^{L-1} P^1_{σσ}(i, i+1)   on σ anyons (IsingAnyon)
# ==============================================================================

"""
    build_ising_anyon_chain_mpo([T=ComplexF64], L::Int; J=1.0) -> SymMPO{IsingAnyon, T}

Exact 3-bond-state anyonic MPO (`V_w = [I => 2, ψ => 1]`) for the Ising anyon chain
`H = -J ∑_{i=1}^{L-1} P^1_{σσ}(i, i+1)` on `σ`-anyons, derived from the Ising F-matrix identity:
`P^1_{σσ} = (1/2) I + (1/2) M_ψ`.
"""
function build_ising_anyon_chain_mpo(::Type{T}, L::Int; J::Real=1.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    S = IsingAnyon
    u = IsingAnyon(:I)
    σ = IsingAnyon(:σ)
    ψ = IsingAnyon(:ψ)

    V_phys = SymSpace{S}([σ => 1]; isdual=false)
    V_w0 = SymSpace{S}([u => 1]; isdual=false)
    V_wL = SymSpace{S}([u => 1]; isdual=false)
    V_w  = SymSpace{S}([u => 2, ψ => 1]; isdual=false)

    Jf = Float64(J)
    c_shift = -0.5 * Jf
    c_emit  = sqrt(0.5)
    c_abs   = -Jf * sqrt(0.5)

    W_sites = Vector{SymTensor{S, T}}(undef, L)
    for i in 1:L
        VL = i == 1 ? V_w0 : V_w
        VR = i == L ? V_wL : V_w
        Wi = SymTensor{S, T}([V_phys, VR], [VL, V_phys]; zero_init=true)
        _mpo_fill_identity!(Wi, V_phys, i, L)
        d_slot = _mpo_done_slot(i, L)

        if i < L
            # Constant -0.5 * J per bond (sites 1 .. L-1)
            _mpo_set_block!(Wi, σ, u, u, σ, σ, c_shift; m_wR=d_slot, m_wL=1)
            # Emit ψ bond operator
            _mpo_set_block!(Wi, σ, ψ, u, σ, σ, c_emit; m_wR=1, m_wL=1)
        end
        if i > 1
            # Absorb ψ bond operator
            _mpo_set_block!(Wi, σ, u, ψ, σ, σ, c_abs; m_wR=d_slot, m_wL=1)
        end
        W_sites[i] = Wi
    end
    return SymMPO{S, T}(W_sites)
end

build_ising_anyon_chain_mpo(L::Int; J::Real=1.0) =
    build_ising_anyon_chain_mpo(ComplexF64, L; J=J)

ising_anyon_chain_target_sector(L::Int) =
    isodd(L) ? IsingAnyon(:σ) : IsingAnyon(:I)

"""
    ed_ising_anyon_chain_ground_energy(L::Int, total_charge; J=1.0) -> Float64

Exact diagonalization ground-state energy of the Ising anyon chain
`H = -J ∑_{i=1}^{L-1} P^1_{σσ}(i, i+1)` in the fusion-tree Hilbert space of `L` `σ`-anyons
fusing to `total_charge` (`IsingAnyon(:I)` or `IsingAnyon(:ψ)` for even `L`; `IsingAnyon(:σ)` for odd `L`).
"""
function ed_ising_anyon_chain_ground_energy(
    L::Int, total_charge::Union{IsingAnyon, Symbol}=ising_anyon_chain_target_sector(L);
    J::Real=1.0
)
    tc = total_charge isa Symbol ? IsingAnyon(total_charge) : total_charge
    return _ed_anyon_projector_chain(L, IsingAnyon(:σ), tc; J=J)
end
