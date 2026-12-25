# 2-site SU(2) Effective Hamiltonian application (`apply_heff`) and
# full-reorthogonalized SU(2) Lanczos ground-state eigensolver (`lanczos_ground_state`).
#
# Uses the exact 8-wire zero-dual-mismatch convention from `types.jl`:
#   - L:     cod=[V_L_bra(F), V_wL(F)],                  dom=[V_L_ket(F)]
#   - W1:    cod=[V_s1_out(F), V_wM(F)],                 dom=[V_wL(F), V_s1_in(F)]
#   - W2:    cod=[V_s2_out(F), V_wR(F)],                 dom=[V_wM(F), V_s2_in(F)]
#   - R:     cod=[V_R_ket(F)],                           dom=[V_wR(F), V_R_bra(F)]
#   - theta: cod=[V_L_ket(F), V_s1_in(F), V_s2_in(F)],   dom=[V_R_ket(F)]
#
# Note: `PoCSU2GPU.dot` and `PoCSU2GPU.norm` already include the exact `(2c+1)`
# quantum-dimension weights, so `lanczos_ground_state` operates directly on the
# physical Hilbert space inner product.

"""
    apply_heff(H::Heff2Site{T}, theta::SU2Tensor{T};
               backend=CPUBackend(), ctx=nothing, contract_fn=nothing) -> SU2Tensor{T}

Apply the 2-site effective Hamiltonian `H = (L, W1, W2, R)` to the 2-site wavefunction
`theta` (`cod=[V_L, V_s1, V_s2]`, `dom=[V_R]`), returning `theta_out` with the exact same
`(codomain, domain)` and `isdual` flags.

Accepts an optional `contract_fn(A, B, legsA, legsB)` hook (or execution context `ctx`
defining `contract_via_ctx(ctx, A, B, legsA, legsB)`) so cached plans / GPU-resident
contractions can be plugged in without circular module dependencies.
"""
function apply_heff(
    H::Heff2Site{T},
    theta::SU2Tensor{T};
    backend::AbstractSU2Backend=CPUBackend(),
    ctx=nothing,
    contract_fn=nothing
) where {T<:Number}
    cfn = if contract_fn !== nothing
        contract_fn
    elseif ctx !== nothing && isdefined(@__MODULE__, :contract_via_ctx)
        (A, B, la, lb) -> contract_via_ctx(ctx, A, B, la, lb)
    else
        (A, B, la, lb) -> contract_general(A, B, la, lb; backend=backend)
    end

    # Step 1: T1 = L * theta on V_L_ket (L leg 3 <-> theta leg 1)
    # T1: cod=[V_L_bra(F), V_wL(F)], dom=[V_s1_in(T), V_s2_in(T), V_R_ket(F)]
    T1 = cfn(H.L, theta, [3], [1])

    # Step 2: T2 = T1 * W1 on (V_wL, V_s1_in) (T1 legs [2, 3] <-> W1 legs [3, 4])
    # T2: cod=[V_L_bra(F), V_s2_in(F), V_R_ket(T)], dom=[V_s1_out(T), V_wM(T)]
    T2 = cfn(T1, H.W1, [2, 3], [3, 4])

    # Step 3: T3 = T2 * W2 on (V_wM, V_s2_in) (T2 legs [5, 2] <-> W2 legs [3, 4])
    # T3: cod=[V_L_bra(F), V_R_ket(T), V_s1_out(F)], dom=[V_s2_out(T), V_wR(T)]
    T3 = cfn(T2, H.W2, [5, 2], [3, 4])

    # Step 4: theta_out = T3 * R on (V_R_ket, V_wR) (T3 legs [2, 5] <-> R legs [1, 2])
    # theta_out: cod=[V_L_bra(F), V_s1_out(F), V_s2_out(F)], dom=[V_R_bra(F)]
    theta_out = cfn(T3, H.R, [2, 5], [1, 2])
    return theta_out
end

"""
    lanczos_ground_state(apply_fn, v0::SU2Tensor{T};
                         krylov_dim::Int=20, tol::Float64=1e-11)
        -> (energy::Float64, psi::SU2Tensor{T}, n_iter::Int, residual::Float64)

Full-reorthogonalized (two-pass CGS / DGKS) Lanczos eigensolver for the lowest eigenpair
of a Hermitian linear operator `apply_fn` acting on `SU2Tensor{T}` states.

Uses `PoCSU2GPU.dot` and `PoCSU2GPU.norm` (which incorporate the `(2c+1)` SU(2) weights),
handles exact invariant-subspace breakdown (`β < 1e-14`) on small Hilbert spaces cleanly,
and returns a unit-normalized eigenstate `psi` (`norm(psi) ≈ 1.0`).
"""
function lanczos_ground_state(
    apply_fn,
    v0::SU2Tensor{T};
    krylov_dim::Int=20,
    tol::Float64=1e-11
) where {T<:Number}
    krylov_dim >= 1 || throw(ArgumentError("krylov_dim must be >= 1, got $krylov_dim"))
    n0 = norm(v0)
    n0 > 0.0 || throw(ArgumentError("Initial Krylov vector v0 must have non-zero norm"))

    q1 = su2_copy(v0)
    su2_scale!(one(T) / convert(T, n0), q1)

    Q = SU2Tensor{T}[q1]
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

        α = Float64(real(dot(Q[k], w)))
        push!(alphas, α)

        # Standard three-term Lanczos recurrence
        su2_axpy!(-convert(T, α), Q[k], w)
        if k > 1
            su2_axpy!(-convert(T, betas[k - 1]), Q[k - 1], w)
        end

        # Full two-pass reorthogonalization against all Krylov basis vectors Q[1:k]
        for _ in 1:2
            for j in 1:k
                h = dot(Q[j], w)
                if abs(h) > 0.0
                    su2_axpy!(-convert(T, h), Q[j], w)
                end
            end
        end

        β = norm(w)

        # Solve k x k real symmetric tridiagonal projected eigenproblem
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
            su2_scale!(one(T) / convert(T, β), w)
            push!(Q, w)
        end
    end

    # Reconstruct ground-state Ritz vector psi = ∑_j c_min[j] * Q[j]
    psi = SU2Tensor{T}(copy(v0.codomain), copy(v0.domain); req_align=v0.req_align, zero_init=true)
    for j in eachindex(c_min)
        su2_axpy!(convert(T, c_min[j]), Q[j], psi)
    end
    nrm_psi = norm(psi)
    if nrm_psi > 0.0
        su2_scale!(one(T) / convert(T, nrm_psi), psi)
    end

    return (energy, psi, n_iter, residual)
end
