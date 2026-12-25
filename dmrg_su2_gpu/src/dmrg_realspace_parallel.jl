# Stoudenmire & White (PRB 87, 155137, 2013) Real-Space Parallel SU(2) DMRG engine.
#
# Wavefunction representation across P ranks (0-indexed: 0 .. P-1):
#   |Ψ⟩ = M_0 · V_0 · M_1 · V_1 · ... · V_{P-2} · M_{P-1}
# where:
# - M_p is the local MPS block owned by rank p on `site_range[p]` with its own local
#   orthogonality center `local_center`.
# - V_b = S_b^{-1} is the exact SU(2)-symmetric diagonal inverse singular-value matrix on
#   boundary b between rank b (site e_b) and rank b+1 (site s_{b+1}).
#
# Alternating Stoudenmire-White sweep schedule (Fig. 2 of PRB 87, 155137):
# - Start of sweep:
#     Even ranks (0, 2, ...) have `local_center = 1`, valid `L_envs[1]` & `R_envs[1..n_loc]`.
#     Odd  ranks (1, 3, ...) have `local_center = n_loc`, valid `L_envs[1..n_loc]` & `R_envs[n_loc]`.
# - Half-Sweep 1 (100% parallel, 0 comm):
#     Even ranks sweep RIGHT (1 -> n_loc); Odd ranks sweep LEFT (n_loc -> 1).
# - Phase 1 Boundary Exchange (all (0|1), (2|3), ... in parallel):
#     Even rank p meets Odd rank p+1; p solves 2-site Lanczos + single canonical SU(2) SVD,
#     guaranteeing identical SU(2) sector structures on both sides of the boundary.
# - Half-Sweep 2 (100% parallel, 0 comm):
#     Even ranks sweep LEFT (n_loc -> 1); Odd ranks sweep RIGHT (1 -> n_loc).
# - Phase 2 Boundary Exchange (all (1|2), (3|4), ... in parallel):
#     Odd rank p meets Even rank p+1; identical mirror of Phase 1.

# Distinct point-to-point message tags (well within MPI's guaranteed 0..32767 range)
const _RSP_TAG_PHASE1_BASE = 100
const _RSP_TAG_PHASE2_BASE = 200
const _RSP_TAG_GATHER_BASE = 300

function _rsp_contract_fn(backend::AbstractSU2Backend, ctx)
    if ctx !== nothing
        return (A, B, la, lb) -> dmrg_contract(ctx, A, B, la, lb)
    else
        return (A, B, la, lb) -> contract_general(A, B, la, lb; backend=backend)
    end
end

"""
    partition_chain(L::Int, P::Int) -> Vector{UnitRange{Int}}

Split a chain of length `L` into `P` contiguous balanced partitions.
Requires `L >= 2` for `P == 1` and `L >= 2 * P` for `P >= 2` so every rank owns at least
2 sites (and at least 1 interior bond).
"""
function partition_chain(L::Int, P::Int)
    P >= 1 || throw(ArgumentError("Number of partitions P must be >= 1, got $P"))
    min_L = max(2, 2 * P)
    L >= min_L || throw(ArgumentError("Chain length L=$L must be >= $min_L for P=$P partitions"))

    base, rem = divrem(L, P)
    ranges = Vector{UnitRange{Int}}(undef, P)
    pos = 1
    for p in 1:P
        len = base + (p <= rem ? 1 : 0)
        ranges[p] = pos:(pos + len - 1)
        pos += len
    end
    return ranges
end

"""
    invert_singular_values(S::SU2Tensor{T}; v_reg::Float64=1e-12) -> SU2Tensor{T}

Compute the exact SU(2)-symmetric diagonal inverse `V = S^{-1}` per spin sector `c`,
preserving `codomain = [V_bond]` and `domain = [V_bond]`.
Singular values with `|σ| > v_reg` are inverted exactly (`1 / σ`); entries with
`|σ| <= v_reg` are regularized to zero to prevent numerical blow-up.
"""
function invert_singular_values(S::SU2Tensor{T}; v_reg::Float64=1e-12) where {T<:Number}
    (ncod(S) == 1 && ndom(S) == 1 && S.codomain == S.domain) ||
        throw(ArgumentError("invert_singular_values requires square rank-2 diagonal SU2Tensor"))

    V = SU2Tensor{T}(copy(S.codomain), copy(S.domain); req_align=S.req_align, zero_init=true)
    for bm in S.blocks
        bm.f_cod == bm.f_dom || continue
        M_S = block_matrix(S, bm)
        idx_v = get(V.block_index, (bm.f_cod, bm.f_dom), 0)
        idx_v == 0 && continue
        M_V = block_matrix(V, idx_v)
        n = min(bm.nrows, bm.ncols)
        for k in 1:n
            val = M_S[k, k]
            if abs(val) > v_reg
                M_V[k, k] = inv(val)
            else
                M_V[k, k] = zero(T)
            end
        end
    end
    return V
end

"""
    init_realspace_partition(mps::SU2MPS{T}, mpo::SU2MPO{T}, comm::AbstractCommBackend;
                             backend=CPUBackend(), v_reg=1e-12) -> RealSpacePartition{T}

Initialize the local `RealSpacePartition{T}` for rank `comm_rank(comm)` from a globally
consistent `mps` and `mpo` without mutating the inputs.

Constructs the exact Vidal-boundary mixed-canonical form:
- Even ranks start at `local_center = 1` (with valid `L_envs[1]` and `R_envs[1..n_loc]`),
  ready to sweep RIGHT.
- Odd ranks start at `local_center = n_loc` (with valid `L_envs[1..n_loc]` and `R_envs[n_loc]`),
  ready to sweep LEFT.
"""
function init_realspace_partition(
    mps::SU2MPS{T},
    mpo::SU2MPO{T},
    comm::AbstractCommBackend;
    backend::AbstractSU2Backend=CPUBackend(),
    v_reg::Float64=1e-12
) where {T<:Number}
    rank = comm_rank(comm)
    nprocs = comm_size(comm)
    L = length(mps.sites)
    length(mpo.W) == L || throw(DimensionMismatch("MPS length ($L) != MPO length ($(length(mpo.W)))"))

    ranges = partition_chain(L, nprocs)
    site_range = ranges[rank + 1]
    n_loc = length(site_range)

    # Work on an isolated copy so concurrent in-process tasks sharing `mps` never race
    work = SU2MPS{T}([su2_copy(A) for A in mps.sites], mps.center)
    orthogonalize!(work, 1; backend=backend)
    nrm_init = norm(work.sites[1])
    if nrm_init > 0.0
        su2_scale!(inv(nrm_init), work.sites[1])
    end

    # Build global right environments in the right-canonical gauge of `work.sites[2..L]`
    R_glob = Vector{SU2Tensor{T}}(undef, L)
    R_glob[L] = right_boundary_env(T, work.sites[L].domain[1], mpo.W[L].codomain[2])
    for i in (L - 1):-1:1
        R_glob[i] = update_right_env(R_glob[i + 1], work.sites[i + 1], mpo.W[i + 1]; backend=backend)
    end

    L_left_boundary = left_boundary_env(T, work.sites[1].codomain[1], mpo.W[1].domain[1])

    # Single-rank fast path: standard canonical form at site 1
    if nprocs == 1
        local_W = [su2_copy(mpo.W[i]) for i in 1:L]
        L_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, L + 1)
        R_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, L)
        L_envs[1] = L_left_boundary
        for i in 1:L
            R_envs[i] = R_glob[i]
        end
        return RealSpacePartition{T}(
            0, 1, 1:L, work.sites, local_W, L_envs, R_envs, nothing, nothing, 1
        )
    end

    # Multi-rank exact Vidal-boundary decomposition:
    # Sweep orthogonality center 1 -> L via exact SU(2) SVDs so that at every inter-rank
    # boundary b (site e_b = last(ranges[b + 1])), we record exact (S_b, V_b, L_b, R_b)
    # in the exact same SU(2) bond basis V'_{e_b}.
    boundary_site_to_idx = Dict{Int, Int}(last(ranges[b]) => b for b in 1:(nprocs - 1))

    A_all = Vector{SU2Tensor{T}}(undef, L)
    S_bound = Vector{SU2Tensor{T}}(undef, nprocs - 1)
    V_bound = Vector{SU2Tensor{T}}(undef, nprocs - 1)
    L_bound = Vector{SU2Tensor{T}}(undef, nprocs - 1)
    R_bound = Vector{SU2Tensor{T}}(undef, nprocs - 1)

    L_cur = L_left_boundary
    C_cur = work.sites[1]

    for i in 1:(L - 1)
        svd_i = su2_svd(C_cur; cutoff=0.0, keep_at_least_one_multiplet=true)
        A_all[i] = svd_i.U
        S_i = svd_i.S_tensor
        Vt_i = svd_i.Vt

        # Transform right-canonical site i+1 into the V'_i basis:
        # B_next_mat has cod=[V'_i(false)], dom=[V_{s_{i+1}}(true), V_{i+1}(false)]
        B_next_mat = contract_general(Vt_i, work.sites[i + 1], [2], [1]; backend=backend)
        L_cur = update_left_env(L_cur, A_all[i], mpo.W[i]; backend=backend)

        b_idx = get(boundary_site_to_idx, i, 0)
        if b_idx != 0
            B_next = permute_and_bend(B_next_mat, [1, 2], [3])
            S_bound[b_idx] = S_i
            V_bound[b_idx] = invert_singular_values(S_i; v_reg=v_reg)
            L_bound[b_idx] = L_cur
            # R_glob[i+1] covers sites (i+2..L) in V_{i+1} basis; contracting B_next (V'_i -> V_{i+1})
            # yields the exact right environment to the right of site i in the V'_i basis.
            R_bound[b_idx] = update_right_env(R_glob[i + 1], B_next, mpo.W[i + 1]; backend=backend)
        end

        C_cur_mat = contract_general(S_i, B_next_mat, [2], [1]; backend=backend)
        C_cur = permute_and_bend(C_cur_mat, [1, 2], [3])
    end
    A_all[L] = C_cur

    # Assemble rank `rank`'s local MPS block M_p = A_all[s_p..e_p-1] * (A_all[e_p] * S_p)
    # (for p == nprocs - 1, A_all[L] already carries the orthogonality center).
    local_sites = Vector{SU2Tensor{T}}(undef, n_loc)
    local_W = [su2_copy(mpo.W[i]) for i in site_range]
    for (k, g_idx) in enumerate(site_range)
        local_sites[k] = su2_copy(A_all[g_idx])
    end
    if rank < nprocs - 1
        local_sites[n_loc] = contract_general(
            local_sites[n_loc], S_bound[rank + 1], [3], [1]; backend=backend
        )
    end

    L_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, n_loc + 1)
    R_envs = Vector{Union{Nothing, SU2Tensor{T}}}(nothing, n_loc)

    L_envs[1] = rank == 0 ? L_left_boundary : L_bound[rank]
    R_envs[n_loc] = rank == nprocs - 1 ? R_glob[L] : R_bound[rank + 1]

    V_left = rank == 0 ? nothing : V_bound[rank]
    V_right = rank == nprocs - 1 ? nothing : V_bound[rank + 1]

    if isodd(rank)
        # Odd ranks start at their RIGHT end (local_center = n_loc) ready to sweep LEFT.
        # Sites 1..(n_loc - 1) are already left-canonical; build L_envs[2..n_loc].
        for k in 1:(n_loc - 1)
            L_envs[k + 1] = update_left_env(L_envs[k], local_sites[k], local_W[k]; backend=backend)
        end
        local_center = n_loc
    else
        # Even ranks start at their LEFT end (local_center = 1) ready to sweep RIGHT.
        # Shift local center from n_loc down to 1 without altering the outer boundary spaces,
        # and build R_envs[1..(n_loc - 1)] from R_envs[n_loc].
        for k in n_loc:-1:2
            mat = permute_and_bend(local_sites[k], [1], [2, 3])
            svd_k = su2_svd(mat; cutoff=0.0, keep_at_least_one_multiplet=true)
            local_sites[k] = permute_and_bend(svd_k.Vt, [1, 2], [3])
            US = contract_general(svd_k.U, svd_k.S_tensor, [2], [1]; backend=backend)
            local_sites[k - 1] = contract_general(local_sites[k - 1], US, [3], [1]; backend=backend)
            R_envs[k - 1] = update_right_env(R_envs[k], local_sites[k], local_W[k]; backend=backend)
        end
        local_center = 1
    end

    return RealSpacePartition{T}(
        rank, nprocs, site_range, local_sites, local_W, L_envs, R_envs, V_left, V_right, local_center
    )
end

"""Sweep `part` locally from left to right (`1 -> n_loc - 1`), updating `L_envs`."""
function _rsp_local_sweep_right!(
    part::RealSpacePartition{T},
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractSU2Backend,
    ctx
) where {T<:Number}
    n_loc = length(part.local_sites)
    min_e = Inf
    max_trunc = 0.0
    max_bond = 0

    for k in 1:(n_loc - 1)
        A1_new, A2_new, _S, e, terr = dmrg_two_site_step!(
            part.L_envs[k], part.local_W[k], part.local_W[k + 1], part.R_envs[k + 1],
            part.local_sites[k], part.local_sites[k + 1], :right;
            maxdim=maxdim, cutoff=cutoff,
            krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
            backend=backend, ctx=ctx
        )
        part.local_sites[k] = A1_new
        part.local_sites[k + 1] = A2_new
        part.local_center = k + 1
        part.L_envs[k + 1] = update_left_env(part.L_envs[k], A1_new, part.local_W[k]; backend=backend)

        min_e = min(min_e, e)
        max_trunc = max(max_trunc, terr)
        max_bond = max(max_bond, dim(A1_new.domain[1]))
    end

    return (min_e, max_trunc, max_bond)
end

"""Sweep `part` locally from right to left (`n_loc - 1 -> 1`), updating `R_envs`."""
function _rsp_local_sweep_left!(
    part::RealSpacePartition{T},
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractSU2Backend,
    ctx
) where {T<:Number}
    n_loc = length(part.local_sites)
    min_e = Inf
    max_trunc = 0.0
    max_bond = 0

    for k in (n_loc - 1):-1:1
        A1_new, A2_new, _S, e, terr = dmrg_two_site_step!(
            part.L_envs[k], part.local_W[k], part.local_W[k + 1], part.R_envs[k + 1],
            part.local_sites[k], part.local_sites[k + 1], :left;
            maxdim=maxdim, cutoff=cutoff,
            krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
            backend=backend, ctx=ctx
        )
        part.local_sites[k] = A1_new
        part.local_sites[k + 1] = A2_new
        part.local_center = k
        part.R_envs[k] = update_right_env(part.R_envs[k + 1], A2_new, part.local_W[k + 1]; backend=backend)

        min_e = min(min_e, e)
        max_trunc = max(max_trunc, terr)
        max_bond = max(max_bond, dim(A1_new.domain[1]))
    end

    return (min_e, max_trunc, max_bond)
end

"""
Execute one deadlock-free Stoudenmire-White boundary 2-site DMRG update between a paired
left rank (`is_left_partner == true`, partner = `rank + 1`) and right rank
(`is_left_partner == false`, partner = `rank - 1`).

Protocol:
1. Right partner sends `(Ψ_R, R_env, W_R)` to left partner.
2. Left partner forms `Θ = Ψ_L · V_b · Ψ_R`, solves 2-site Lanczos on `Heff2Site(L_env, W_L, W_R, R_env)`,
   runs a single canonical `(2c+1)`-weighted SU(2) SVD -> `(U, S_new, Vt)`, computes `V_new = S_new^{-1}`,
   updates its own `(Ψ_L_new = U * S_new, R_envs[end], V_right = V_new)`, and sends
   `(Ψ_R_new = S_new * B_new, V_new, L_new)` back to right partner.
3. Right partner updates `(local_sites[1], V_left, L_envs[1])`.
Both ranks share identical SU(2) bond sectors from the single canonical SVD.
"""
function _rsp_boundary_exchange!(
    part::RealSpacePartition{T},
    comm::AbstractCommBackend,
    is_left_partner::Bool,
    tag_base::Int,
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractSU2Backend,
    ctx
) where {T<:Number}
    tag_psi_r = tag_base + 1
    tag_r_env = tag_base + 2
    tag_w_r = tag_base + 3
    tag_psi_r_new = tag_base + 4
    tag_v_new = tag_base + 5
    tag_l_new = tag_base + 6

    comm_bytes = 0
    if is_left_partner
        partner = part.rank + 1
        n_loc = length(part.local_sites)

        # 1. Receive right-boundary data from partner
        Psi_R = comm_recv_tensor(comm, partner, tag_psi_r, T)
        R_env = comm_recv_tensor(comm, partner, tag_r_env, T)
        W_R = comm_recv_tensor(comm, partner, tag_w_r, T)

        Psi_L = part.local_sites[n_loc]
        L_env = part.L_envs[n_loc]
        W_L = part.local_W[n_loc]
        V_b = part.V_right

        contract_fn = _rsp_contract_fn(backend, ctx)

        # 2. Form merged 2-site initial guess Θ = Ψ_L · V_b · Ψ_R
        LV = contract_fn(Psi_L, V_b, [3], [1])
        theta_mat0 = contract_fn(LV, Psi_R, [3], [1])
        theta0 = permute_and_bend(theta_mat0, [1, 2, 3], [4])
        nrm0 = norm(theta0)
        if nrm0 > 0.0
            su2_scale!(inv(nrm0), theta0)
        end

        # 3. Solve 2-site effective Hamiltonian via Lanczos
        H_bnd = Heff2Site{T}(L_env, W_L, W_R, R_env)
        apply_fn = v -> apply_heff(H_bnd, v; backend=backend, contract_fn=contract_fn)
        e_raw, theta_opt, _n_iter, _res = lanczos_ground_state(
            apply_fn, theta0; krylov_dim=cfg.krylov_dim, tol=cfg.krylov_tol
        )
        e_bnd = Float64(real(e_raw))

        # 4. Single canonical (2c+1)-weighted SU(2) SVD
        theta_mat = permute_and_bend(theta_opt, [1, 2], [3, 4])
        svd_res = su2_svd(
            theta_mat;
            maxdim=maxdim,
            cutoff=cutoff,
            keep_at_least_one_multiplet=true
        )

        S_new = svd_res.S_tensor
        s_norm_sq = norm(S_new)^2
        total_sq = s_norm_sq + svd_res.discarded_weight
        trunc_err = total_sq > 0.0 ? svd_res.discarded_weight / total_sq : 0.0
        if s_norm_sq > 0.0
            su2_scale!(inv(sqrt(s_norm_sq)), S_new)
        end

        V_new = invert_singular_values(S_new; v_reg=cfg.v_reg)

        U = svd_res.U
        B_new = permute_and_bend(svd_res.Vt, [1, 2], [3])

        Psi_L_new = contract_fn(U, S_new, [3], [1])
        SVt = contract_fn(S_new, svd_res.Vt, [2], [1])
        Psi_R_new = permute_and_bend(SVt, [1, 2], [3])

        L_new_for_R = update_left_env(L_env, U, W_L; backend=backend)
        R_new_for_L = update_right_env(R_env, B_new, W_R; backend=backend)

        # 5. Update left partner state (ready to sweep LEFT)
        part.local_sites[n_loc] = Psi_L_new
        part.R_envs[n_loc] = R_new_for_L
        part.L_envs[n_loc + 1] = L_new_for_R
        part.V_right = V_new
        part.local_center = n_loc

        # 6. Send updated right-partner boundary tensors
        comm_bytes += comm_send_tensor!(comm, partner, tag_psi_r_new, Psi_R_new)
        comm_bytes += comm_send_tensor!(comm, partner, tag_v_new, V_new)
        comm_bytes += comm_send_tensor!(comm, partner, tag_l_new, L_new_for_R)

        return (e_bnd, trunc_err, dim(S_new.domain[1]), comm_bytes)
    else
        partner = part.rank - 1

        # 1. Send right-boundary state/env/MPO to left partner
        comm_bytes += comm_send_tensor!(comm, partner, tag_psi_r, part.local_sites[1])
        comm_bytes += comm_send_tensor!(comm, partner, tag_r_env, part.R_envs[1])
        comm_bytes += comm_send_tensor!(comm, partner, tag_w_r, part.local_W[1])

        # 2. Receive updated site, V_new, and L_env from left partner (ready to sweep RIGHT)
        part.local_sites[1] = comm_recv_tensor(comm, partner, tag_psi_r_new, T)
        part.V_left = comm_recv_tensor(comm, partner, tag_v_new, T)
        part.L_envs[1] = comm_recv_tensor(comm, partner, tag_l_new, T)
        part.local_center = 1

        bond_dim = dim(part.V_left.domain[1])
        return (Inf, 0.0, bond_dim, comm_bytes)
    end
end

"""
    dmrg_realspace_parallel!(part::RealSpacePartition{T}, cfg::DMRGConfig,
                             comm::AbstractCommBackend;
                             backend=CPUBackend(), ctx=nothing) -> Vector{SweepStats}

Execute `cfg.nsweeps` full Stoudenmire-White (PRB 87, 155137, 2013) real-space parallel
2-site SU(2) DMRG sweeps across all ranks in `comm`.

Each sweep performs:
1. Half-Sweep 1: even ranks sweep right, odd ranks sweep left (parallel, zero comm).
2. Phase 1 Boundary Exchange: all `(0|1), (2|3), ...` pairs update in parallel.
3. Half-Sweep 2: even ranks sweep left, odd ranks sweep right (parallel, zero comm).
4. Phase 2 Boundary Exchange: all `(1|2), (3|4), ...` pairs update in parallel.

Global `energy`, `max_trunc_err`, `max_bond_dim`, and `comm_bytes` are aggregated via
`comm_allreduce_*` at the end of every sweep.
"""
function dmrg_realspace_parallel!(
    part::RealSpacePartition{T},
    cfg::DMRGConfig,
    comm::AbstractCommBackend;
    backend::AbstractSU2Backend=CPUBackend(),
    ctx=nothing
) where {T<:Number}
    rank = part.rank
    nprocs = part.nprocs
    rank == comm_rank(comm) || throw(ArgumentError("part.rank ($rank) != comm_rank(comm) ($(comm_rank(comm)))"))
    nprocs == comm_size(comm) || throw(ArgumentError("part.nprocs ($nprocs) != comm_size(comm) ($(comm_size(comm)))"))

    stats = Vector{SweepStats}(undef, cfg.nsweeps)

    for sweep in 1:cfg.nsweeps
        comm_barrier(comm)
        t0 = time()

        maxdim = cfg.maxdims[sweep]
        cutoff = cfg.cutoffs[sweep]
        local_energy = Inf
        local_max_trunc = 0.0
        local_max_bond = 0
        local_comm_bytes = 0

        if nprocs == 1
            # Single-rank path: standard right + left sweep
            e1, t1, b1 = _rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend, ctx)
            e2, t2, b2 = _rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend, ctx)
            local_energy = min(e1, e2)
            local_max_trunc = max(t1, t2)
            local_max_bond = max(b1, b2)
        else
            # --- Phase 1a: Half-Sweep 1 (Even -> Right, Odd -> Left) ---
            e1, t1, b1 = if iseven(rank)
                _rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend, ctx)
            else
                _rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend, ctx)
            end
            local_energy = min(local_energy, e1)
            local_max_trunc = max(local_max_trunc, t1)
            local_max_bond = max(local_max_bond, b1)

            # --- Phase 1b: Even-Odd Boundary Exchange: (0|1), (2|3), ... ---
            if iseven(rank) && (rank + 1 < nprocs)
                eb, tb, bb, cb = _rsp_boundary_exchange!(
                    part, comm, true, _RSP_TAG_PHASE1_BASE, maxdim, cutoff, cfg, backend, ctx
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            elseif isodd(rank)
                eb, tb, bb, cb = _rsp_boundary_exchange!(
                    part, comm, false, _RSP_TAG_PHASE1_BASE, maxdim, cutoff, cfg, backend, ctx
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            end

            # --- Phase 2a: Half-Sweep 2 (Even -> Left, Odd -> Right) ---
            e2, t2, b2 = if iseven(rank)
                _rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend, ctx)
            else
                _rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend, ctx)
            end
            local_energy = min(local_energy, e2)
            local_max_trunc = max(local_max_trunc, t2)
            local_max_bond = max(local_max_bond, b2)

            # --- Phase 2b: Odd-Even Boundary Exchange: (1|2), (3|4), ... ---
            if isodd(rank) && (rank + 1 < nprocs)
                eb, tb, bb, cb = _rsp_boundary_exchange!(
                    part, comm, true, _RSP_TAG_PHASE2_BASE, maxdim, cutoff, cfg, backend, ctx
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            elseif iseven(rank) && (rank > 0)
                eb, tb, bb, cb = _rsp_boundary_exchange!(
                    part, comm, false, _RSP_TAG_PHASE2_BASE, maxdim, cutoff, cfg, backend, ctx
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            end
        end

        # Aggregate global sweep metrics across all ranks
        global_energy = comm_allreduce_min(comm, local_energy)
        global_max_trunc = comm_allreduce_max(comm, local_max_trunc)
        global_max_bond = round(Int, comm_allreduce_max(comm, Float64(local_max_bond)))
        global_comm_bytes = comm_allreduce_sum(comm, local_comm_bytes)
        elapsed = time() - t0

        stats[sweep] = SweepStats(
            sweep, global_energy, global_max_trunc, global_max_bond, elapsed, global_comm_bytes
        )
        if cfg.verbose && rank == 0
            println(
                "  [Parallel SU(2) DMRG P=", nprocs, "] sweep=", sweep,
                " E=", round(global_energy; digits=12),
                " max_bond=", global_max_bond,
                " max_trunc=", global_max_trunc,
                " comm_bytes=", global_comm_bytes,
                " time=", round(elapsed; digits=3), "s"
            )
        end
    end

    return stats
end

"""
    gather_mps(part::RealSpacePartition{T}, comm::AbstractCommBackend) -> Union{Nothing, SU2MPS{T}}

Gather all distributed `RealSpacePartition{T}` slices onto rank 0 and stitch the Vidal-boundary
matrices `V_b` into the rightmost site of each rank `p < P - 1` so that the assembled global
`SU2MPS{T}` represents the exact global state `|Ψ⟩ = M_0 · V_0 · M_1 · V_1 · ... · M_{P-1}`.

Returns the canonicalized, unit-normalized global `SU2MPS{T}` on rank 0, and `nothing` on
all other ranks (`rank > 0`).
"""
function gather_mps(
    part::RealSpacePartition{T},
    comm::AbstractCommBackend
) where {T<:Number}
    rank = comm_rank(comm)
    nprocs = comm_size(comm)
    n_loc = length(part.local_sites)

    # Determine local site counts for every rank via exact integer allreduce
    n_per_rank = [comm_allreduce_sum(comm, rank == p ? n_loc : 0) for p in 0:(nprocs - 1)]

    # Stitch `V_right` onto the rightmost site of each rank p < nprocs - 1
    stitched = Vector{SU2Tensor{T}}(undef, n_loc)
    for k in 1:(n_loc - 1)
        stitched[k] = su2_copy(part.local_sites[k])
    end
    if rank < nprocs - 1 && part.V_right !== nothing
        stitched[n_loc] = contract_general(
            part.local_sites[n_loc], part.V_right, [3], [1]; backend=CPUBackend()
        )
    else
        stitched[n_loc] = su2_copy(part.local_sites[n_loc])
    end

    if rank == 0
        all_sites = SU2Tensor{T}[]
        sizehint!(all_sites, sum(n_per_rank))
        append!(all_sites, stitched)

        for p in 1:(nprocs - 1)
            np = n_per_rank[p + 1]
            for k in 1:np
                push!(all_sites, comm_recv_tensor(comm, p, _RSP_TAG_GATHER_BASE + k, T))
            end
        end

        global_mps = SU2MPS{T}(all_sites, 0)
        orthogonalize!(global_mps, 1; backend=CPUBackend())
        nrm = norm(global_mps.sites[1])
        if nrm > 0.0
            su2_scale!(inv(nrm), global_mps.sites[1])
        end
        return global_mps
    else
        for k in 1:n_loc
            comm_send_tensor!(comm, 0, _RSP_TAG_GATHER_BASE + k, stitched[k])
        end
        return nothing
    end
end
