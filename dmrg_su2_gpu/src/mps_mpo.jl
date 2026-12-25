# SU(2)-symmetric MPS, Heisenberg MPO, environment contractions, canonicalization,
# arena-level linear algebra, and exact dense verification utilities.
#
# Strictly obeys the 8-wire zero-dual-mismatch convention defined in `types.jl`:
#   - MPS site A[i]: cod = [V_L (false), V_s (false)],      dom = [V_R (false)]
#   - MPS bra A[i]': cod = [V_R (false)],                   dom = [V_L (false), V_s (false)]
#   - MPO site W[i]: cod = [V_s_out (false), V_wR (false)], dom = [V_wL (false), V_s_in (false)]
#   - Left env L:    cod = [V_L_bra (false), V_wL (false)], dom = [V_L_ket (false)]
#   - Right env R:   cod = [V_R_ket (false)],               dom = [V_wR (false), V_R_bra (false)]

# ------------------------------------------------------------------------------
# Arena-Level Linear Combinations for SU2Tensor (Krylov / Eigensolver Support)
# ------------------------------------------------------------------------------

"""
    su2_copy(X::SU2Tensor{T}) -> SU2Tensor{T}

Deep copy of `X` preserving exact block layout and physical arena alignment.
"""
function su2_copy(X::SU2Tensor{T}) where {T<:Number}
    new_arena = AlignedArena{T}(X.arena.nbytes; req_align=X.req_align, zero_init=false)
    if X.arena.nbytes > 0
        copyto!(new_arena.bytes, X.arena.bytes)
    end
    return SU2Tensor{T}(
        copy(X.codomain),
        copy(X.domain),
        copy(X.blocks),
        copy(X.block_index),
        new_arena,
        X.req_align
    )
end

"""
    su2_scale!(α, X::SU2Tensor{T}) -> X

In-place scalar multiplication `X ← α * X` over active multiplicity blocks.
"""
function su2_scale!(α::Number, X::SU2Tensor{T}) where {T<:Number}
    a = convert(T, α)
    a == one(T) && return X
    for bm in X.blocks
        M = block_matrix(X, bm)
        M .*= a
    end
    return X
end

"""
    su2_axpy!(α, X::SU2Tensor{T}, Y::SU2Tensor{T}) -> Y

In-place linear combination `Y ← Y + α * X` over matching `(f_cod, f_dom)` blocks.
"""
function su2_axpy!(α::Number, X::SU2Tensor{T}, Y::SU2Tensor{T}) where {T<:Number}
    (X.codomain == Y.codomain && X.domain == Y.domain) ||
        throw(DimensionMismatch("su2_axpy! requires identical codomain and domain spaces"))
    a = convert(T, α)
    a == zero(T) && return Y

    same_layout = length(X.blocks) == length(Y.blocks)
    if same_layout
        for i in eachindex(X.blocks)
            bmX = X.blocks[i]
            bmY = Y.blocks[i]
            if bmX.f_cod == bmY.f_cod && bmX.f_dom == bmY.f_dom
                MX = block_matrix(X, bmX)
                MY = block_matrix(Y, bmY)
                @. MY += a * MX
            else
                idxY = get(Y.block_index, (bmX.f_cod, bmX.f_dom), 0)
                idxY == 0 && continue
                MX = block_matrix(X, bmX)
                MY = block_matrix(Y, idxY)
                @. MY += a * MX
            end
        end
    else
        for bmX in X.blocks
            idxY = get(Y.block_index, (bmX.f_cod, bmX.f_dom), 0)
            idxY == 0 && continue
            MX = block_matrix(X, bmX)
            MY = block_matrix(Y, idxY)
            @. MY += a * MX
        end
    end
    return Y
end

# ------------------------------------------------------------------------------
# Exact Spin-Adapted SU(2) Heisenberg MPO & Dense ED Verification
# ------------------------------------------------------------------------------

"""
    su2_heisenberg_mpo(::Type{T}, L::Int; two_s::Int=1, J::Real=1.0) -> SU2MPO{T}

Construct the exact SU(2)-symmetric Heisenberg spin-`s` (`s = two_s / 2`) MPO for
`H = J * ∑_{i=1}^{L-1} S_i ⋅ S_{i+1}`.

Index convention per site `i`:
- `W[i]` has `codomain = [V_phys, V_wR]`, `domain = [V_wL, V_phys]` (all `isdual = false`).
- `V_w[0] = SU2Space([SU2Irrep(0) => 1])`, `V_w[L] = SU2Space([SU2Irrep(0) => 1])`.
- Bulk `V_w = SU2Space([SU2Irrep(0) => 2, SU2Irrep(2) => 1])` where `SU2(0)` index `1` is
  the pre-interaction identity channel, `SU2(0)` index `2` is the post-interaction identity
  channel, and `SU2(1)` (`two_j = 2`) carries the spin-1 vector operator `S`.

By Condon-Shortley Wigner-Eckart algebra:
`∑_q ⟨s, m_out; 1, q | s, m_in⟩ ⟨1, q; s, m'_in | s, m'_out⟩ = -(1 / (s(s+1))) ⟨m_out, m'_out | S_i ⋅ S_{i+1} | m_in, m'_in⟩`,
so setting `α_emit = √(s(s+1))` and `α_absorb = -J √(s(s+1))` gives the exact Heisenberg
interaction for any spin `s = two_s / 2`.
"""
function su2_heisenberg_mpo(::Type{T}, L::Int; two_s::Int=1, J::Real=1.0) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))

    js = SU2Irrep(two_s)
    j0 = SU2Irrep(0)
    j1 = SU2Irrep(2)

    V_phys = SU2Space([js => 1]; isdual=false)
    V_w0 = SU2Space([j0 => 1]; isdual=false)
    V_wL = SU2Space([j0 => 1]; isdual=false)
    V_w = SU2Space([j0 => 2, j1 => 1]; isdual=false)

    W_sites = Vector{SU2Tensor{T}}(undef, L)
    if L == 1
        W_sites[1] = SU2Tensor{T}([V_phys, V_wL], [V_w0, V_phys]; zero_init=true)
        return SU2MPO{T}(W_sites)
    end

    s = two_s / 2.0
    s_norm = sqrt(s * (s + 1.0))
    c_emit = convert(T, s_norm)
    c_absorb = convert(T, -Float64(J) * s_norm)

    f_s0 = FusionTree([js, j0], js, SU2Irrep[])
    f_0s = FusionTree([j0, js], js, SU2Irrep[])
    has_spin1 = two_s > 0
    f_s1 = has_spin1 ? FusionTree([js, j1], js, SU2Irrep[]) : nothing
    f_1s = has_spin1 ? FusionTree([j1, js], js, SU2Irrep[]) : nothing

    for i in 1:L
        V_left = i == 1 ? V_w0 : V_w
        V_right = i == L ? V_wL : V_w
        Wi = SU2Tensor{T}([V_phys, V_right], [V_left, V_phys]; zero_init=true)

        # Identity channel (j_L = 0 -> j_R = 0): block_matrix has shape (m_R(0), m_L(0))
        M_id = block_matrix(Wi, Wi.block_index[(f_s0, f_0s)])
        if i == 1
            # (a_L = 1 -> a_R = 1): start -> start
            M_id[1, 1] = one(T)
            if has_spin1
                M_emit = block_matrix(Wi, Wi.block_index[(f_s1, f_0s)])
                M_emit[1, 1] = c_emit
            end
        elseif i == L
            # (a_L = 2 -> a_R = 1): done -> end
            M_id[1, 2] = one(T)
            if has_spin1
                M_abs = block_matrix(Wi, Wi.block_index[(f_s0, f_1s)])
                M_abs[1, 1] = c_absorb
            end
        else
            # Bulk site: start -> start (1,1), done -> done (2,2)
            M_id[1, 1] = one(T)
            M_id[2, 2] = one(T)
            if has_spin1
                # Emit spin-1 from start (a_L = 1 -> a_R = 1)
                M_emit = block_matrix(Wi, Wi.block_index[(f_s1, f_0s)])
                M_emit[1, 1] = c_emit
                # Absorb spin-1 into done (a_L = 1 -> a_R = 2)
                M_abs = block_matrix(Wi, Wi.block_index[(f_s0, f_1s)])
                M_abs[2, 1] = c_absorb
            end
        end

        W_sites[i] = Wi
    end

    return SU2MPO{T}(W_sites)
end

su2_heisenberg_mpo(L::Int; two_s::Int=1, J::Real=1.0) =
    su2_heisenberg_mpo(Float64, L; two_s=two_s, J=J)

"""
    dense_heisenberg_hamiltonian(L::Int; two_s::Int=1, J::Real=1.0) -> Matrix{Float64}

Exact dense ED Hamiltonian matrix `H = J * ∑_{i=1}^{L-1} S_i ⋅ S_{i+1}` in the descending
magnetic basis `m = s, s-1, ..., -s` matching `PoCSU2GPU`, with standard `kron` site ordering
(site 1 outermost / slowest, site `L` innermost / fastest).
"""
function dense_heisenberg_hamiltonian(L::Int; two_s::Int=1, J::Real=1.0)
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))

    s = two_s / 2.0
    d = two_s + 1
    N_tot = d^L
    H = zeros(Float64, N_tot, N_tot)
    L == 1 && return H

    ms = [s - (k - 1) for k in 1:d]
    Sz = diagm(0 => ms)
    Sp = zeros(Float64, d, d)
    Sm = zeros(Float64, d, d)
    for k in 1:(d - 1)
        m_low = ms[k + 1]
        Sp[k, k + 1] = sqrt(s * (s + 1.0) - m_low * (m_low + 1.0))
        m_hi = ms[k]
        Sm[k + 1, k] = sqrt(s * (s + 1.0) - m_hi * (m_hi - 1.0))
    end

    h2 = Float64(J) * (kron(Sz, Sz) + 0.5 * (kron(Sp, Sm) + kron(Sm, Sp)))

    for i in 1:(L - 1)
        dim_l = d^(i - 1)
        dim_r = d^(L - i - 1)
        I_l = Matrix{Float64}(I, dim_l, dim_l)
        I_r = Matrix{Float64}(I, dim_r, dim_r)
        H .+= kron(kron(I_l, h2), I_r)
    end
    return H
end

"""
    mpo_to_dense(mpo::SU2MPO{T}) -> Matrix{T}

Contract an `SU2MPO` into a dense `(d^L × d^L)` matrix in the exact `kron` site ordering
matching `dense_heisenberg_hamiltonian`. Intended for exact ED verification on small `L <= 6`.
"""
function mpo_to_dense(mpo::SU2MPO{T}) where {T<:Number}
    L = length(mpo.W)
    L >= 1 || throw(ArgumentError("SU2MPO must have at least 1 site"))

    # W[1]: (d_1_out, D_1, D_0=1, d_1_in)
    D1 = to_dense(mpo.W[1])
    size(D1, 3) == 1 || throw(DimensionMismatch("Left MPO boundary must have dense dim 1, got $(size(D1, 3))"))
    d1_out, DR, _, d1_in = size(D1)
    # cur has shape (R_prev, C_prev, D_curr)
    cur = permutedims(reshape(D1, d1_out, DR, d1_in), (1, 3, 2))
    R_prev, C_prev = d1_out, d1_in

    for i in 2:L
        Wi = to_dense(mpo.W[i]) # (d_out, D_R, D_L, d_in)
        d_out, D_R, D_L, d_in = size(Wi)
        D_L == size(cur, 3) || throw(DimensionMismatch("MPO bond dim mismatch at site $i: $(size(cur, 3)) vs $D_L"))

        # Multiply (R_prev*C_prev, D_L) * (D_L, d_out*d_in*D_R)
        W_mat = reshape(permutedims(Wi, (3, 1, 4, 2)), D_L, d_out * d_in * D_R)
        prod_mat = reshape(cur, R_prev * C_prev, D_L) * W_mat
        prod5 = reshape(prod_mat, R_prev, C_prev, d_out, d_in, D_R)
        # Put new site index fastest to match kron(site_1, ..., site_i)
        cur = reshape(permutedims(prod5, (3, 1, 4, 2, 5)), d_out * R_prev, d_in * C_prev, D_R)
        R_prev *= d_out
        C_prev *= d_in
    end

    size(cur, 3) == 1 || throw(DimensionMismatch("Right MPO boundary must have dense dim 1, got $(size(cur, 3))"))
    return Matrix{T}(cur[:, :, 1])
end

"""
    mps_to_dense(mps::SU2MPS{T}; m_index::Int=1) -> Vector{T}

Contract an `SU2MPS` into a dense `d^L` state vector in the exact `kron` site ordering
matching `dense_heisenberg_hamiltonian`.
When the right boundary carries a non-trivial total spin `J > 0` (`dim(V_R) = 2J + 1`),
extracts the `m_index`-th magnetic component (`m_index = 1` is highest weight `m = +J`)
rescaled by `√(2J + 1)` so its Euclidean norm equals `norm(mps)`.
"""
function mps_to_dense(mps::SU2MPS{T}; m_index::Int=1) where {T<:Number}
    L = length(mps.sites)
    L >= 1 || throw(ArgumentError("SU2MPS must have at least 1 site"))

    # A[1]: (D_0=1, d_1, D_1)
    A1 = to_dense(mps.sites[1])
    size(A1, 1) == 1 || throw(DimensionMismatch("Left MPS boundary must have dense dim 1, got $(size(A1, 1))"))
    _, d1, D1 = size(A1)
    cur = Matrix{T}(reshape(A1, d1, D1))
    N_prev = d1

    for i in 2:L
        Ai = to_dense(mps.sites[i]) # (D_L, d_i, D_R)
        D_L, d_i, D_R = size(Ai)
        D_L == size(cur, 2) || throw(DimensionMismatch("MPS bond dim mismatch at site $i: $(size(cur, 2)) vs $D_L"))
        prod_mat = cur * reshape(Ai, D_L, d_i * D_R)
        prod3 = reshape(prod_mat, N_prev, d_i, D_R)
        # Put new site index fastest to match kron(site_1, ..., site_i)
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

# ------------------------------------------------------------------------------
# Boundary & Bulk Environment Contractions (8-Wire Zero-Dual-Mismatch)
# ------------------------------------------------------------------------------

"""
    left_boundary_env(::Type{T}, V_ket::SU2Space, V_w::SU2Space) -> SU2Tensor{T}

Construct left boundary environment `L` with `codomain = [V_ket, V_w]`, `domain = [V_ket]`
initialized to the identity on `V_ket` (coupled to the trivial `SU2(0)` channel of `V_w`).
"""
function left_boundary_env(::Type{T}, V_ket::SU2Space, V_w::SU2Space) where {T<:Number}
    j0 = SU2Irrep(0)
    multiplicity(V_w, j0) >= 1 || throw(ArgumentError("Left boundary V_w must contain SU2(0)"))
    L = SU2Tensor{T}([V_ket, V_w], [V_ket]; zero_init=true)
    for (j, mj) in V_ket.sectors
        f_cod = FusionTree([j, j0], j, SU2Irrep[])
        f_dom = FusionTree([j], j, SU2Irrep[])
        idx = get(L.block_index, (f_cod, f_dom), 0)
        idx == 0 && continue
        M = block_tensor(L, L.blocks[idx]) # shape (mj, m_w0, mj)
        for a in 1:mj
            M[a, 1, a] = one(T)
        end
    end
    return L
end

"""
    right_boundary_env(::Type{T}, V_ket::SU2Space, V_w::SU2Space) -> SU2Tensor{T}

Construct right boundary environment `R` with `codomain = [V_ket]`, `domain = [V_w, V_ket]`
initialized to the identity on `V_ket` (coupled to the trivial `SU2(0)` channel of `V_w`).
"""
function right_boundary_env(::Type{T}, V_ket::SU2Space, V_w::SU2Space) where {T<:Number}
    j0 = SU2Irrep(0)
    multiplicity(V_w, j0) >= 1 || throw(ArgumentError("Right boundary V_w must contain SU2(0)"))
    R = SU2Tensor{T}([V_ket], [V_w, V_ket]; zero_init=true)
    for (j, mj) in V_ket.sectors
        f_cod = FusionTree([j], j, SU2Irrep[])
        f_dom = FusionTree([j0, j], j, SU2Irrep[])
        idx = get(R.block_index, (f_cod, f_dom), 0)
        idx == 0 && continue
        M = block_tensor(R, R.blocks[idx]) # shape (mj, m_w0, mj)
        for a in 1:mj
            M[a, 1, a] = one(T)
        end
    end
    return R
end

"""
    update_left_env(L::SU2Tensor{T}, A::SU2Tensor{T}, W::SU2Tensor{T};
                    backend=CPUBackend()) -> SU2Tensor{T}

Advance the left environment one site to the right:
- `L`: `cod=[V_L_bra, V_wL]`, `dom=[V_L_ket]`
- `A`: `cod=[V_L_ket, V_s]`, `dom=[V_R_ket]`
- `W`: `cod=[V_s, V_wR]`, `dom=[V_wL, V_s]`
- Returns `L_next`: `cod=[V_R_bra, V_wR]`, `dom=[V_R_ket]` (all `isdual = false`).
"""
function update_left_env(
    L::SU2Tensor{T},
    A::SU2Tensor{T},
    W::SU2Tensor{T};
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    # Step 1: T1 = L * A on V_L_ket (L leg 3 <-> A leg 1)
    # T1: cod=[V_L_bra(F), V_wL(F)], dom=[V_s_in(T), V_R_ket(F)]
    T1 = contract_general(L, A, [3], [1]; backend=backend)

    # Step 2: T2 = T1 * W on (V_wL, V_s_in) (T1 legs [2, 3] <-> W legs [3, 4])
    # T2: cod=[V_L_bra(F), V_R_ket(T)], dom=[V_s_out(T), V_wR(T)]
    T2 = contract_general(T1, W, [2, 3], [3, 4]; backend=backend)

    # Step 3: T3 = A' * T2 on (V_L_bra, V_s_out) (A' legs [2, 3] <-> T2 legs [1, 3])
    # A': cod=[V_R_bra(F)], dom=[V_L_bra(F), V_s_out(F)]
    # T3: cod=[V_R_bra(F)], dom=[V_R_ket(F), V_wR(T)]
    A_bra = adjoint(A)
    T3 = contract_general(A_bra, T2, [2, 3], [1, 3]; backend=backend)

    # Step 4: Restore canonical L_env bipartition cod=[V_R_bra(F), V_wR(F)], dom=[V_R_ket(F)]
    return permute_and_bend(T3, [1, 3], [2])
end

"""
    update_right_env(R::SU2Tensor{T}, B::SU2Tensor{T}, W::SU2Tensor{T};
                     backend=CPUBackend()) -> SU2Tensor{T}

Advance the right environment one site to the left:
- `R`: `cod=[V_R_ket]`, `dom=[V_wR, V_R_bra]`
- `B`: `cod=[V_L_ket, V_s]`, `dom=[V_R_ket]`
- `W`: `cod=[V_s, V_wR]`, `dom=[V_wL, V_s]`
- Returns `R_prev`: `cod=[V_L_ket]`, `dom=[V_wL, V_L_bra]` (all `isdual = false`).
"""
function update_right_env(
    R::SU2Tensor{T},
    B::SU2Tensor{T},
    W::SU2Tensor{T};
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    # Step 1: T1 = B * R on V_R_ket (canonical: B.domain == [V_R_ket] == R.codomain)
    # T1: cod=[V_L_ket(F), V_s_in(F)], dom=[V_wR(F), V_R_bra(F)]
    T1, _ = contract_canonical(B, R; backend=backend)

    # Step 2: T2 = T1 * W on (V_s_in, V_wR) (T1 legs [2, 3] <-> W legs [4, 2])
    # T2: cod=[V_L_ket(F), V_R_bra(T)], dom=[V_s_out(T), V_wL(F)]
    T2 = contract_general(T1, W, [2, 3], [4, 2]; backend=backend)

    # Step 3: T3 = T2 * B' on (V_R_bra, V_s_out) (T2 legs [2, 3] <-> B' legs [1, 3])
    # B': cod=[V_R_bra(F)], dom=[V_L_bra(F), V_s_out(F)]
    # T3: cod=[V_L_ket(F), V_wL(T)], dom=[V_L_bra(F)]
    B_bra = adjoint(B)
    T3 = contract_general(T2, B_bra, [2, 3], [1, 3]; backend=backend)

    # Step 4: Restore canonical R_env bipartition cod=[V_L_ket(F)], dom=[V_wL(F), V_L_bra(F)]
    return permute_and_bend(T3, [1], [2, 3])
end

"""
    mps_expectation(mps::SU2MPS{T}, mpo::SU2MPO{T}; backend=CPUBackend()) -> Float64

Compute exact Rayleigh quotient `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` by left-to-right SU(2) environment
contraction (works for unnormalized, single-center, or multi-center MPS).
"""
function mps_expectation(
    mps::SU2MPS{T},
    mpo::SU2MPO{T};
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    L = length(mps.sites)
    L == length(mpo.W) || throw(DimensionMismatch("MPS length $L != MPO length $(length(mpo.W))"))
    L >= 1 || throw(ArgumentError("MPS/MPO must have at least 1 site"))

    # Numerator: ⟨ψ|H|ψ⟩
    L_env = left_boundary_env(T, mps.sites[1].codomain[1], mpo.W[1].domain[1])
    for i in 1:L
        L_env = update_left_env(L_env, mps.sites[i], mpo.W[i]; backend=backend)
    end
    R_env = right_boundary_env(T, mps.sites[L].domain[1], mpo.W[L].codomain[2])
    num_t = contract_general(L_env, R_env, [1, 2, 3], [3, 2, 1]; backend=backend)
    num = isempty(num_t.blocks) ? zero(T) : block_matrix(num_t, 1)[1, 1]

    # Denominator: ⟨ψ|ψ⟩ via transfer matrix
    V0 = mps.sites[1].codomain[1]
    N_env = SU2Tensor{T}([V0], [V0]; zero_init=true)
    for (j, mj) in V0.sectors
        f = FusionTree([j], j, SU2Irrep[])
        M = block_matrix(N_env, N_env.block_index[(f, f)])
        for a in 1:mj
            M[a, a] = one(T)
        end
    end
    for i in 1:L
        A = mps.sites[i]
        T1 = contract_general(N_env, A, [2], [1]; backend=backend)
        N_env = contract_general(adjoint(A), T1, [2, 3], [1, 2]; backend=backend)
    end
    den = tr(N_env)
    abs(den) > 0 || throw(ArgumentError("MPS has zero norm in mps_expectation"))
    return Float64(real(num / den))
end

# ------------------------------------------------------------------------------
# Canonicalization (`orthogonalize!`) & Random SU(2) MPS Construction
# ------------------------------------------------------------------------------

function _left_orthogonalize_step!(
    mps::SU2MPS{T}, i::Int;
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    A = mps.sites[i]
    F = su2_svd(A; maxdim=nothing, cutoff=0.0)
    R_fac, _ = contract_canonical(F.S_tensor, F.Vt; backend=backend)
    # R_fac: cod=[V_bond(F)], dom=[V_i(F)]
    # A_next: cod=[V_i(F), V_s(F)], dom=[V_{i+1}(F)]
    A_next = contract_general(R_fac, mps.sites[i + 1], [2], [1]; backend=backend)
    # A_next: cod=[V_bond(F)], dom=[V_s(T), V_{i+1}(F)] -> restore [V_bond(F), V_s(F)] <- [V_{i+1}(F)]
    mps.sites[i] = F.U
    mps.sites[i + 1] = permute_and_bend(A_next, [1, 2], [3])
    return mps
end

function _right_orthogonalize_step!(
    mps::SU2MPS{T}, i::Int;
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    A = mps.sites[i]
    # Bend V_s into domain: cod=[V_{i-1}(F)], dom=[V_s(T), V_i(F)]
    A_mat = permute_and_bend(A, [1], [2, 3])
    F = su2_svd(A_mat; maxdim=nothing, cutoff=0.0)
    # Unbend Vt back to canonical MPS form: cod=[V_bond(F), V_s(F)], dom=[V_i(F)]
    B = permute_and_bend(F.Vt, [1, 2], [3])
    # Absorb U * S into site i - 1 (already canonical: sites[i-1].domain == [V_{i-1}] == U.codomain)
    L_fac, _ = contract_canonical(F.U, F.S_tensor; backend=backend)
    A_prev, _ = contract_canonical(mps.sites[i - 1], L_fac; backend=backend)
    mps.sites[i - 1] = A_prev
    mps.sites[i] = B
    return mps
end

"""
    orthogonalize!(mps::SU2MPS{T}, target_center::Int; backend=CPUBackend()) -> SU2MPS{T}

Move the orthogonality center of `mps` to `target_center` via exact `(2c+1)`-weighted
`su2_svd` so that sites `1:(target_center-1)` are left-canonical and sites
`(target_center+1):L` are right-canonical.
"""
function orthogonalize!(
    mps::SU2MPS{T},
    target_center::Int;
    backend::AbstractSU2Backend=CPUBackend()
) where {T<:Number}
    L = length(mps.sites)
    1 <= target_center <= L || throw(BoundsError("target_center=$target_center out of 1:$L"))

    if mps.center == 0 || mps.center < 1 || mps.center > L
        # Full canonicalization from both ends into target_center
        for i in 1:(target_center - 1)
            _left_orthogonalize_step!(mps, i; backend=backend)
        end
        for i in L:-1:(target_center + 1)
            _right_orthogonalize_step!(mps, i; backend=backend)
        end
    elseif mps.center < target_center
        for i in mps.center:(target_center - 1)
            _left_orthogonalize_step!(mps, i; backend=backend)
        end
    elseif mps.center > target_center
        for i in mps.center:-1:(target_center + 1)
            _right_orthogonalize_step!(mps, i; backend=backend)
        end
    end

    mps.center = target_center
    return mps
end

"""
    random_su2_mps(rng::AbstractRNG, ::Type{T}, L::Int;
                   two_s::Int=1, target_two_j::Int=0, maxdim::Int=16) -> SU2MPS{T}

Construct a valid, normalized, right-canonical (`center = 1`) SU(2)-symmetric MPS with
physical spin `s = two_s / 2` and total spin `J = target_two_j / 2`.
Every site tensor `A[i]` has `codomain = [V_{i-1}, V_phys]`, `domain = [V_i]` (all `isdual = false`).
"""
function random_su2_mps(
    rng::AbstractRNG,
    ::Type{T},
    L::Int;
    two_s::Int=1,
    target_two_j::Int=0,
    maxdim::Int=16
) where {T<:Number}
    L >= 1 || throw(ArgumentError("Chain length L must be >= 1, got $L"))
    two_s >= 0 || throw(ArgumentError("two_s must be >= 0, got $two_s"))
    target_two_j >= 0 || throw(ArgumentError("target_two_j must be >= 0, got $target_two_j"))
    maxdim >= 1 || throw(ArgumentError("maxdim must be >= 1, got $maxdim"))

    js = SU2Irrep(two_s)
    V_phys = SU2Space([js => 1]; isdual=false)

    # Exact forward and backward reachable sector multiplicities (capped to avoid overflow)
    mult_cap = max(maxdim, 1)
    fwd = Vector{Dict{Int, Int}}(undef, L + 1)
    fwd[1] = Dict(0 => 1)
    for b in 1:L
        nxt = Dict{Int, Int}()
        for (tj, m) in fwd[b]
            for c in fusion_product(SU2Irrep(tj), js)
                nxt[c.two_j] = min(mult_cap, get(nxt, c.two_j, 0) + m)
            end
        end
        fwd[b + 1] = nxt
    end

    haskey(fwd[L + 1], target_two_j) ||
        throw(ArgumentError("Total spin target_two_j=$target_two_j is unreachable for L=$L sites with two_s=$two_s"))

    bwd = Vector{Dict{Int, Int}}(undef, L + 1)
    bwd[L + 1] = Dict(target_two_j => 1)
    for b in L:-1:1
        prv = Dict{Int, Int}()
        for (tj, m) in bwd[b + 1]
            for c in fusion_product(SU2Irrep(tj), js)
                prv[c.two_j] = min(mult_cap, get(prv, c.two_j, 0) + m)
            end
        end
        bwd[b] = prv
    end

    # Guaranteed connected spin path from 0 -> target_two_j (smallest allowed spin at each step)
    path = Vector{Int}(undef, L + 1)
    path[1] = 0
    path[L + 1] = target_two_j
    for b in 2:L
        prev_j = SU2Irrep(path[b - 1])
        cands = [c.two_j for c in fusion_product(prev_j, js) if haskey(bwd[b], c.two_j)]
        isempty(cands) && throw(ArgumentError("Failed to find connected spin path at bond $(b - 1)"))
        path[b] = minimum(cands)
    end

    # Build bond spaces V_bonds[1 .. L+1] (bond index b = 0 .. L)
    V_bonds = Vector{SU2Space}(undef, L + 1)
    V_bonds[1] = SU2Space([SU2Irrep(0) => 1]; isdual=false)
    V_bonds[L + 1] = SU2Space([SU2Irrep(target_two_j) => 1]; isdual=false)

    for b in 2:L
        common_tjs = sort!(collect(intersect(keys(fwd[b]), keys(bwd[b]))))
        cap_mult = Dict(tj => min(fwd[b][tj], bwd[b][tj]) for tj in common_tjs)

        mults = Dict{Int, Int}()
        # Always include the guaranteed path spin with multiplicity 1
        p_tj = path[b]
        mults[p_tj] = 1
        cur_dim = p_tj + 1

        # Add remaining reachable sectors (ascending spin) with multiplicity 1 within maxdim
        for tj in common_tjs
            haskey(mults, tj) && continue
            d_j = tj + 1
            if cur_dim + d_j <= maxdim
                mults[tj] = 1
                cur_dim += d_j
            end
        end

        # Fill remaining budget round-robin up to exact Hilbert-space multiplicity caps
        included = sort!(collect(keys(mults)))
        progress = true
        while progress
            progress = false
            for tj in included
                d_j = tj + 1
                if mults[tj] < cap_mult[tj] && cur_dim + d_j <= maxdim
                    mults[tj] += 1
                    cur_dim += d_j
                    progress = true
                end
            end
        end

        V_bonds[b] = SU2Space([SU2Irrep(tj) => m for (tj, m) in mults]; isdual=false)
    end

    sites = Vector{SU2Tensor{T}}(undef, L)
    for i in 1:L
        sites[i] = rand_su2_tensor(rng, T, [V_bonds[i], V_phys], [V_bonds[i + 1]])
    end

    mps = SU2MPS{T}(sites, L)
    orthogonalize!(mps, 1)

    nrm = norm(mps.sites[1])
    nrm > 0.0 || throw(ErrorException("Generated random SU(2) MPS has zero norm"))
    su2_scale!(one(T) / convert(T, nrm), mps.sites[1])
    return mps
end
