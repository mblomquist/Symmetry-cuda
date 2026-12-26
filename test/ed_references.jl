# Exact Diagonalization (ED) reference oracles for all 11 SymmetryCUDA benchmark models.
# Included by `test/test_dmrg.jl` and `scripts/run_mpi_dmrg.jl --compare-ed`.

using LinearAlgebra
using SymmetryCUDA

# ==============================================================================
# 1. Transverse-Field Ising Model (TFIM):
#    H = -J ∑_{i=1}^{L-1} σ^z_i σ^z_{i+1} - h ∑_{i=1}^L σ^x_i
# ==============================================================================

"""
    ed_tfim_ground_energy(L::Int; J=1.0, h=0.7) -> Float64

Exact ground-state energy of the open 1D TFIM for ANY `L >= 1` via the exact
Jordan-Wigner Bogoliubov-de Gennes (BdG) singular-value decomposition `E_0 = -∑ σ_k(M)`
where `M` is the `L × L` bidiagonal matrix with diagonal `h` and superdiagonal `J`.
"""
function ed_tfim_ground_energy(L::Int; J::Real=1.0, h::Real=0.7)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    Jf, hf = Float64(J), Float64(h)
    M = zeros(Float64, L, L)
    @inbounds for i in 1:L
        M[i, i] = hf
        if i < L
            M[i, i + 1] = Jf
        end
    end
    return -sum(svdvals(M))
end

# ==============================================================================
# 2. 3-State Quantum Potts Chain:
#    H = -J ∑_{i=1}^{L-1} (Z_i Z†_{i+1} + Z†_i Z_{i+1}) - h ∑_{i=1}^L (X_i + X†_i)
# ==============================================================================

"""
    ed_potts3_ground_energy(L::Int; J=1.0, h=0.8) -> Float64

Exact diagonalization ground-state energy of the 3-state quantum Potts chain in the
clock basis (dimension `3^L`).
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
        diag_val = 0.0
        for k in 1:(L - 1)
            diag_val -= Jf * (digits_buf[k] == digits_buf[k + 1] ? 2.0 : -1.0)
        end
        H[col, col] = diag_val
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
#    H = ∑_{i=1}^{L-1} (Jxy (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + Delta S^z_i S^z_{i+1})
# ==============================================================================

"""
    ed_xxz_ground_energy(L::Int; Jxy=1.0, Delta=1.5) -> Float64

Exact `S^z`-sector-blocked diagonalization ground-state energy of the spin-1/2 XXZ chain.
"""
function ed_xxz_ground_energy(L::Int; Jxy::Real=1.0, Delta::Real=1.5)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    L == 1 && return 0.0
    jxy, del = Float64(Jxy), Float64(Delta)

    by_nup = [Int[] for _ in 0:L]
    for s in 0:((1 << L) - 1)
        push!(by_nup[count_ones(s) + 1], s)
    end

    best_E = Inf
    for n_up in 0:(L ÷ 2) # spin-flip symmetry: E(n_up) == E(L - n_up)
        states = by_nup[n_up + 1]
        d = length(states)
        idx = Dict{Int, Int}(s => k for (k, s) in enumerate(states))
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
        best_E = min(best_E, Float64(eigmin(Symmetric(H))))
    end
    return best_E
end

# ==============================================================================
# 4. Spinless Interacting Fermions (t-V Chain) & 5. 1D Fermi-Hubbard Chain
# ==============================================================================

# Deduplicated single-species nearest-neighbor tight-binding hopping matrix on Fock bitmasks
function _tight_binding_hopping_matrix(L::Int, states::Vector{Int}, t::Float64)
    n = length(states)
    idx = Dict{Int, Int}(s => k for (k, s) in enumerate(states))
    H = zeros(Float64, n, n)
    for (col, s) in enumerate(states)
        for i in 0:(L - 2)
            if (((s >> i) & 1) != ((s >> (i + 1)) & 1))
                # Nearest-neighbor fermion hop has Jordan-Wigner sign +1
                s2 = xor(s, (1 << i) | (1 << (i + 1)))
                H[idx[s2], col] -= t
            end
        end
    end
    return H
end

"""
    ed_spinless_fermion_ground_energy(L::Int, N_elec=L÷2; t=1.0, V=0.5) -> Float64

Exact diagonalization ground-state energy of the 1D spinless t-V chain
`H = -t ∑ (c†_i c_{i+1} + h.c.) + V ∑ n_i n_{i+1}` in particle sector `N_elec`.
"""
function ed_spinless_fermion_ground_energy(L::Int, N_elec::Int=L ÷ 2; t::Real=1.0, V::Real=0.5)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    (0 <= N_elec <= L) || throw(ArgumentError("N_elec=$N_elec out of range 0:$L"))
    tf, Vf = Float64(t), Float64(V)

    states = Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_elec]
    H = _tight_binding_hopping_matrix(L, states, tf)
    for (col, s) in enumerate(states)
        diag_val = 0.0
        for i in 0:(L - 2)
            diag_val += Vf * (((s >> i) & 1) * ((s >> (i + 1)) & 1))
        end
        H[col, col] += diag_val
    end
    return Float64(eigmin(Symmetric(H)))
end

"""
    ed_hubbard_ground_energy(L::Int, N_up=L÷2, N_dn=L-(L÷2); t=1.0, U=4.0) -> Float64

Exact diagonalization ground-state energy of the 1D Fermi-Hubbard chain
`H = -t ∑_{i,σ} (c†_{iσ} c_{i+1,σ} + h.c.) + U ∑_i n_{i↑} n_{i↓}` in sector `(N_up, N_dn)`.
"""
function ed_hubbard_ground_energy(L::Int, N_up::Int=L ÷ 2, N_dn::Int=L - (L ÷ 2); t::Real=1.0, U::Real=4.0)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    (0 <= N_up <= L && 0 <= N_dn <= L) || throw(ArgumentError("(N_up, N_dn) = ($N_up, $N_dn) out of range 0:$L"))
    tf, Uf = Float64(t), Float64(U)

    up_states = Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_up]
    dn_states = N_dn == N_up ? up_states : Int[s for s in 0:((1 << L) - 1) if count_ones(s) == N_dn]
    n_up, n_dn = length(up_states), length(dn_states)

    H_up = _tight_binding_hopping_matrix(L, up_states, tf)
    H_dn = N_dn == N_up ? H_up : _tight_binding_hopping_matrix(L, dn_states, tf)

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
# 6. Spin-s SU(2) Heisenberg Chain (two_s = 1 spin-1/2, two_s = 2 spin-1 Haldane, ...)
#    H = J ∑_{i=1}^{L-1} S_i ⋅ S_{i+1}
# ==============================================================================

"""
    ed_heisenberg_su2_ground_energy(L::Int; J=1.0, two_s=1) -> Float64

Exact `S^z`-sector-blocked diagonalization ground-state energy of the spin-`s`
(`s = two_s / 2`) Heisenberg chain `H = J ∑ S_i ⋅ S_{i+1}`.
"""
function ed_heisenberg_su2_ground_energy(L::Int; J::Real=1.0, two_s::Int=1)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))
    (L == 1 || two_s == 0) && return 0.0
    two_s == 1 && return ed_xxz_ground_energy(L; Jxy=J, Delta=J)

    Jf = Float64(J)
    s = two_s / 2.0
    d = two_s + 1
    ms = [s - k for k in 0:two_s] # descending magnetic numbers m = s, s-1, ..., -s
    # Raising (k -> k-1) and lowering (k -> k+1) amplitudes
    c_raise = [k > 0 ? sqrt(s * (s + 1.0) - ms[k + 1] * (ms[k + 1] + 1.0)) : 0.0 for k in 0:two_s]
    c_lower = [k < two_s ? sqrt(s * (s + 1.0) - ms[k + 1] * (ms[k + 1] - 1.0)) : 0.0 for k in 0:two_s]

    pow_d = [d^(L - i) for i in 1:L]
    max_K = two_s * L
    by_K = [Int[] for _ in 0:(max_K ÷ 2)]
    digits_buf = Vector{Int}(undef, L)
    for code in 0:(d^L - 1)
        tmp = code
        K = 0
        for i in L:-1:1
            k = tmp % d
            tmp ÷= d
            K += k
        end
        if K <= (max_K ÷ 2)
            push!(by_K[K + 1], code)
        end
    end

    best_E = Inf
    for states in by_K
        isempty(states) && continue
        n = length(states)
        idx = Dict{Int, Int}(c => k for (k, c) in enumerate(states))
        H = zeros(Float64, n, n)
        for (col, code) in enumerate(states)
            tmp = code
            for i in L:-1:1
                digits_buf[i] = tmp % d
                tmp ÷= d
            end
            diag_val = 0.0
            for i in 1:(L - 1)
                ki, kj = digits_buf[i], digits_buf[i + 1]
                diag_val += Jf * ms[ki + 1] * ms[kj + 1]
                if ki > 0 && kj < two_s
                    c2 = code - pow_d[i] + pow_d[i + 1]
                    H[idx[c2], col] += 0.5 * Jf * c_raise[ki + 1] * c_lower[kj + 1]
                end
                if ki < two_s && kj > 0
                    c2 = code + pow_d[i] - pow_d[i + 1]
                    H[idx[c2], col] += 0.5 * Jf * c_lower[ki + 1] * c_raise[kj + 1]
                end
            end
            H[col, col] = diag_val
        end
        best_E = min(best_E, Float64(eigmin(Symmetric(H))))
    end
    return best_E
end

# ==============================================================================
# 7. SU(3) Lai-Sutherland Permutation Chain: H = J ∑_{i=1}^{L-1} P_{i, i+1}
# ==============================================================================

"""
    ed_su3_lai_sutherland_ground_energy(L::Int; J=1.0) -> Float64

Exact diagonalization ground-state energy of the SU(3) Lai-Sutherland chain in the
balanced color-number `(N_1, N_2, N_3)` sector (or ferromagnetic `J*(L-1)` for `J <= 0`).
"""
function ed_su3_lai_sutherland_ground_energy(L::Int; J::Real=1.0)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    L == 1 && return 0.0
    Jf = Float64(J)
    Jf <= 0.0 && return Jf * (L - 1)

    q, rem = divrem(L, 3)
    n0, n1, n2 = q + (rem >= 1 ? 1 : 0), q + (rem >= 2 ? 1 : 0), q

    words = Vector{Vector{Int}}()
    buf = Vector{Int}(undef, L)
    function _gen(pos::Int, r0::Int, r1::Int, r2::Int)
        if pos > L
            push!(words, copy(buf))
            return
        end
        r0 > 0 && (buf[pos] = 0; _gen(pos + 1, r0 - 1, r1, r2))
        r1 > 0 && (buf[pos] = 1; _gen(pos + 1, r0, r1 - 1, r2))
        r2 > 0 && (buf[pos] = 2; _gen(pos + 1, r0, r1, r2 - 1))
    end
    _gen(1, n0, n1, n2)

    codes = Int[foldl((acc, dg) -> 3 * acc + dg, w; init=0) for w in words]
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
# 8 & 9. Topological Anyon Chains (Fibonacci Golden Chain & Ising Anyon Chain)
#    H = -J ∑_{i=1}^{L-1} P^1_{xx}(i, i+1) in exact fusion-tree path basis
# ==============================================================================

function _ed_anyon_projector_chain(L::Int, x::S, total_charge::S; J::Real=1.0) where {S<:AbstractSector}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    u = sector_unit(S)
    L == 1 && (total_charge == x ? (return 0.0) : throw(ArgumentError("L=1 requires total_charge == $x")))

    paths = Vector{Vector{S}}()
    cur = Vector{S}(undef, L + 1)
    cur[1] = u
    function _dfs(step::Int)
        if step == L + 1
            cur[L + 1] == total_charge && push!(paths, copy(cur))
            return
        end
        for nxt in sector_fusion(cur[step], x)
            cur[step + 1] = nxt
            _dfs(step + 1)
        end
    end
    _dfs(1)
    isempty(paths) && throw(ArgumentError("No valid fusion tree for L=$L of $x fusing to $total_charge"))

    d = length(paths)
    path_idx = Dict{Vector{S}, Int}(p => k for (k, p) in enumerate(paths))
    H = zeros(ComplexF64, d, d)
    Jf = Float64(J)

    for (col, p) in enumerate(paths)
        for i in 1:(L - 1)
            a, m, b = p[i], p[i + 1], p[i + 2]
            a == b || continue
            fm = sector_Fsymbol(a, x, x, b, m, u)
            abs(fm) <= 1e-15 && continue
            for mp in sector_fusion(a, x)
                sector_Nsymbol(mp, x, b) > 0 || continue
                fmp = sector_Fsymbol(a, x, x, b, mp, u)
                abs(fmp) <= 1e-15 && continue
                p2 = copy(p)
                p2[i + 1] = mp
                H[path_idx[p2], col] -= Jf * conj(fmp) * fm
            end
        end
    end
    return Float64(eigmin(Hermitian(H)))
end

function ed_fibonacci_golden_chain_ground_energy(
    L::Int, total_charge::Union{FibonacciAnyon, Symbol}=(L == 1 ? FibonacciAnyon(:τ) : FibonacciAnyon(:I));
    J::Real=1.0
)
    tc = total_charge isa Symbol ? FibonacciAnyon(total_charge) : total_charge
    return _ed_anyon_projector_chain(L, FibonacciAnyon(:τ), tc; J=J)
end

function ed_ising_anyon_chain_ground_energy(
    L::Int, total_charge::Union{IsingAnyon, Symbol}=(isodd(L) ? IsingAnyon(:σ) : IsingAnyon(:I));
    J::Real=1.0
)
    tc = total_charge isa Symbol ? IsingAnyon(total_charge) : total_charge
    return _ed_anyon_projector_chain(L, IsingAnyon(:σ), tc; J=J)
end

# ==============================================================================
# Unified Model Dispatch Helper (for scripts/run_mpi_dmrg.jl --compare-ed)
# ==============================================================================

"""
    ed_energy_for_model(model::String, L::Int; two_s=1, ...) -> Union{Float64, Nothing}

Return the exact diagonalization ground-state energy for any of the 11 benchmark models,
or `nothing` if `L` exceeds the tractable dense ED cap for that model.
"""
function ed_energy_for_model(
    model::String, L::Int;
    two_s::Int=1,
    J::Union{Nothing, Real}=nothing,
    h::Union{Nothing, Real}=nothing,
    Jxy::Union{Nothing, Real}=nothing,
    Delta::Union{Nothing, Real}=nothing,
    t::Union{Nothing, Real}=nothing,
    V::Union{Nothing, Real}=nothing,
    U::Union{Nothing, Real}=nothing,
    N_elec::Union{Nothing, Int}=nothing,
    charge_sym::Union{Nothing, Symbol}=nothing
)
    m = lowercase(model)
    if m == "tfim_trivial" || m == "tfim_z2"
        return ed_tfim_ground_energy(L; J=something(J, 1.0), h=something(h, 0.7))
    elseif m == "potts_d3"
        return L <= 8 ? ed_potts3_ground_energy(L; J=something(J, 1.0), h=something(h, 0.8)) : nothing
    elseif m == "xxz_u1" || m == "xxz_o2"
        return L <= 12 ? ed_xxz_ground_energy(L; Jxy=something(Jxy, 1.0), Delta=something(Delta, 1.5)) : nothing
    elseif m == "tv_fermion" || m == "spinless_fermion"
        ne = something(N_elec, L ÷ 2)
        return L <= 14 ? ed_spinless_fermion_ground_energy(L, ne; t=something(t, 1.0), V=something(V, 0.5)) : nothing
    elseif m == "hubbard_su2"
        ntot = something(N_elec, L)
        two_spin = isodd(ntot) ? 1 : 0
        n_up = (ntot + two_spin) ÷ 2
        n_dn = (ntot - two_spin) ÷ 2
        return L <= 8 ? ed_hubbard_ground_energy(L, n_up, n_dn; t=something(t, 1.0), U=something(U, 4.0)) : nothing
    elseif m == "heisenberg_su2" || m == "heisenberg"
        cap = two_s == 1 ? 12 : (two_s == 2 ? 8 : 6)
        return L <= cap ? ed_heisenberg_su2_ground_energy(L; J=something(J, 1.0), two_s=two_s) : nothing
    elseif m == "su3" || m == "su3_lai_sutherland"
        return L <= 9 ? ed_su3_lai_sutherland_ground_energy(L; J=something(J, 1.0)) : nothing
    elseif m == "fibonacci" || m == "fibonacci_golden_chain"
        tc = charge_sym === nothing ? (L == 1 ? FibonacciAnyon(:τ) : FibonacciAnyon(:I)) : FibonacciAnyon(charge_sym)
        return L <= 16 ? ed_fibonacci_golden_chain_ground_energy(L, tc; J=something(J, 1.0)) : nothing
    elseif m == "ising" || m == "ising_anyon"
        tc = charge_sym === nothing ? (isodd(L) ? IsingAnyon(:σ) : IsingAnyon(:I)) : IsingAnyon(charge_sym)
        return L <= 16 ? ed_ising_anyon_chain_ground_energy(L, tc; J=something(J, 1.0)) : nothing
    else
        throw(ArgumentError("Unsupported model for ED reference: $model"))
    end
end
