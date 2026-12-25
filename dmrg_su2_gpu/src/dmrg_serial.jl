# Serial 2-site SU(2)-symmetric DMRG engine for DMRGSU2GPU.
#
# Uses the zero-dual-mismatch canonical conventions from `types.jl`:
# - MPS site `A[i]`:  `cod = [V_L (false), V_s (false)]`, `dom = [V_R (false)]`
# - MPO site `W[i]`:  `cod = [V_s_out (false), V_wR (false)]`, `dom = [V_wL (false), V_s_in (false)]`
# - Left env `L[i]`:  `cod = [V_L_bra (false), V_wL (false)]`, `dom = [V_L_ket (false)]`
# - Right env `R[i]`: `cod = [V_R_ket (false)]`, `dom = [V_wR (false), V_R_bra (false)]`
# - 2-site `Θ`:       `cod = [V_L_ket (false), V_s1 (false), V_s2 (false)]`, `dom = [V_R_ket (false)]`

"""Build the binary contraction closure from `(backend, ctx)`."""
function _make_step_contract_fn(backend::AbstractSU2Backend, ctx)
    if ctx !== nothing
        return (A, B, la, lb) -> dmrg_contract(ctx, A, B, la, lb)
    else
        return (A, B, la, lb) -> contract_general(A, B, la, lb; backend=backend)
    end
end

"""
    dmrg_two_site_step!(L, W1, W2, R, A1, A2, dir::Symbol;
                        maxdim=64, cutoff=1e-12, krylov_dim=20, krylov_tol=1e-11,
                        backend=CPUBackend(), ctx=nothing)
        -> (A1_new, A2_new, S, energy, trunc_err)

Execute a single 2-site SU(2) DMRG optimization step on adjacent sites `(A1, A2)`:
1. Form the 2-site wavefunction `Θ` with `cod = [V_L, V_s1, V_s2]`, `dom = [V_R]` (all `isdual = false`).
2. Solve the local ground-state eigenproblem for `Heff2Site(L, W1, W2, R)` via Lanczos.
3. Matricize `Θ_opt` into `cod = [V_L(false), V_s1(false)]`, `dom = [V_s2(true), V_R(false)]`
   and split via `(2c+1)`-weighted `su2_svd` (never splitting SU(2) multiplets).
4. Unbend `Vt` back to `cod = [V_bond(false), V_s2(false)]`, `dom = [V_R(false)]` and absorb
   the normalized singular-value tensor `S` into `A2_new` (`dir == :right`) or `A1_new` (`dir == :left`).
"""
function dmrg_two_site_step!(
    L::SU2Tensor{T},
    W1::SU2Tensor{T},
    W2::SU2Tensor{T},
    R::SU2Tensor{T},
    A1::SU2Tensor{T},
    A2::SU2Tensor{T},
    dir::Symbol;
    maxdim::Int=64,
    cutoff::Float64=1e-12,
    krylov_dim::Int=20,
    krylov_tol::Float64=1e-11,
    backend::AbstractSU2Backend=CPUBackend(),
    ctx=nothing
) where {T<:Number}
    (dir === :right || dir === :left) ||
        throw(ArgumentError("dir must be :right or :left, got :$dir"))

    contract_fn = _make_step_contract_fn(backend, ctx)

    # 1. Form 2-site initial guess Θ:
    #    contract_fn(A1, A2, [3], [1]) yields cod=[V_L(false), V_s1(false)], dom=[V_s2(true), V_R(false)].
    #    Unbending leg 3 from domain back to codomain flips V_s2 back to isdual=false,
    #    producing cod=[V_L(false), V_s1(false), V_s2(false)], dom=[V_R(false)].
    theta_mat0 = contract_fn(A1, A2, [3], [1])
    theta0 = permute_and_bend(theta_mat0, [1, 2, 3], [4])
    nrm0 = norm(theta0)
    if nrm0 > 0.0
        su2_scale!(inv(nrm0), theta0)
    end

    # 2. Solve local 2-site effective Hamiltonian via Lanczos
    H = Heff2Site{T}(L, W1, W2, R)
    apply_fn = v -> apply_heff(H, v; backend=backend, contract_fn=contract_fn)
    energy_raw, theta_opt, _n_iter, _res = lanczos_ground_state(
        apply_fn, theta0; krylov_dim=krylov_dim, tol=krylov_tol
    )
    energy = Float64(real(energy_raw))

    # 3. Matricize Θ_opt -> cod=[V_L(false), V_s1(false)], dom=[V_s2(true), V_R(false)]
    #    and run exact (2c+1)-weighted SU(2) SVD
    theta_mat = permute_and_bend(theta_opt, [1, 2], [3, 4])
    svd_res = su2_svd(
        theta_mat;
        maxdim=maxdim,
        cutoff=cutoff,
        keep_at_least_one_multiplet=true
    )

    S = svd_res.S_tensor
    s_norm_sq = norm(S)^2
    total_sq = s_norm_sq + svd_res.discarded_weight
    trunc_err = total_sq > 0.0 ? svd_res.discarded_weight / total_sq : 0.0
    if s_norm_sq > 0.0
        su2_scale!(inv(sqrt(s_norm_sq)), S)
    end

    # 4. Reconstruct left/right site tensors while preserving all isdual=false MPS conventions:
    #    - svd_res.U has cod=[V_L(false), V_s1(false)], dom=[V_bond(false)] (exact left-canonical A1)
    #    - svd_res.Vt has cod=[V_bond(false)], dom=[V_s2(true), V_R(false)];
    #      permute_and_bend(Vt, [1, 2], [3]) flips V_s2 back to isdual=false (exact right-canonical B2)
    if dir === :right
        A1_new = svd_res.U
        SVt = contract_fn(S, svd_res.Vt, [2], [1])
        A2_new = permute_and_bend(SVt, [1, 2], [3])
    else
        A1_new = contract_fn(svd_res.U, S, [3], [1])
        A2_new = permute_and_bend(svd_res.Vt, [1, 2], [3])
    end

    return (A1_new, A2_new, S, energy, trunc_err)
end

"""
    dmrg_serial!(mps::SU2MPS{T}, mpo::SU2MPO{T}, cfg::DMRGConfig;
                 backend=CPUBackend(), ctx=nothing) -> Vector{SweepStats}

Run `cfg.nsweeps` full left→right and right→left 2-site SU(2) DMRG sweeps in-place on `mps`.
Returns per-sweep convergence statistics `Vector{SweepStats}`.
"""
function dmrg_serial!(
    mps::SU2MPS{T},
    mpo::SU2MPO{T},
    cfg::DMRGConfig;
    backend::AbstractSU2Backend=CPUBackend(),
    ctx=nothing
) where {T<:Number}
    L = length(mps.sites)
    length(mpo.W) == L || throw(DimensionMismatch("MPS length ($L) != MPO length ($(length(mpo.W)))"))
    L >= 2 || throw(ArgumentError("2-site DMRG requires at least 2 sites, got $L"))

    # Bring MPS into canonical form with orthogonality center at site 1 and unit norm
    orthogonalize!(mps, 1; backend=backend)
    nrm_init = norm(mps.sites[1])
    if nrm_init > 0.0
        su2_scale!(inv(nrm_init), mps.sites[1])
    end

    # Pre-allocate environment caches:
    # - L_envs[i]: left environment to the LEFT of site i (covering sites 1..i-1)
    # - R_envs[i]: right environment to the RIGHT of site i (covering sites i+1..L)
    L_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, L)
    R_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, L)

    L_envs[1] = left_boundary_env(T, mps.sites[1].codomain[1], mpo.W[1].domain[1])
    R_envs[L] = right_boundary_env(T, mps.sites[L].domain[1], mpo.W[L].codomain[2])
    for i in (L - 1):-1:1
        R_envs[i] = update_right_env(R_envs[i + 1], mps.sites[i + 1], mpo.W[i + 1]; backend=backend)
    end

    stats = Vector{SweepStats}(undef, cfg.nsweeps)

    for sweep in 1:cfg.nsweeps
        t0 = time()
        maxdim = cfg.maxdims[sweep]
        cutoff = cfg.cutoffs[sweep]
        max_trunc_err = 0.0
        max_bond_dim = 0
        sweep_energy = NaN

        # Half-sweep 1: Left -> Right (bonds 1 .. L-1)
        for i in 1:(L - 1)
            A1_new, A2_new, _S, e, terr = dmrg_two_site_step!(
                L_envs[i], mpo.W[i], mpo.W[i + 1], R_envs[i + 1],
                mps.sites[i], mps.sites[i + 1], :right;
                maxdim=maxdim, cutoff=cutoff,
                krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
                backend=backend, ctx=ctx
            )
            mps.sites[i] = A1_new
            mps.sites[i + 1] = A2_new
            mps.center = i + 1
            L_envs[i + 1] = update_left_env(L_envs[i], A1_new, mpo.W[i]; backend=backend)

            sweep_energy = e
            max_trunc_err = max(max_trunc_err, terr)
            max_bond_dim = max(max_bond_dim, dim(A1_new.domain[1]))
        end

        # Half-sweep 2: Right -> Left (bonds L-1 .. 1)
        for i in (L - 1):-1:1
            A1_new, A2_new, _S, e, terr = dmrg_two_site_step!(
                L_envs[i], mpo.W[i], mpo.W[i + 1], R_envs[i + 1],
                mps.sites[i], mps.sites[i + 1], :left;
                maxdim=maxdim, cutoff=cutoff,
                krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
                backend=backend, ctx=ctx
            )
            mps.sites[i] = A1_new
            mps.sites[i + 1] = A2_new
            mps.center = i
            R_envs[i] = update_right_env(R_envs[i + 1], A2_new, mpo.W[i + 1]; backend=backend)

            sweep_energy = e
            max_trunc_err = max(max_trunc_err, terr)
            max_bond_dim = max(max_bond_dim, dim(A1_new.domain[1]))
        end

        elapsed = time() - t0
        stats[sweep] = SweepStats(sweep, sweep_energy, max_trunc_err, max_bond_dim, elapsed, 0)
        if cfg.verbose
            println(
                "  [Serial SU(2) DMRG] sweep=", sweep,
                " E=", round(sweep_energy; digits=12),
                " max_bond=", max_bond_dim,
                " max_trunc=", max_trunc_err,
                " time=", round(elapsed; digits=3), "s"
            )
        end
    end

    return stats
end
