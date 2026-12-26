# Stoudenmire & White (PRB 87, 155137, 2013) Real-Space Parallel 2-Site DMRG Engine.
#
# Wavefunction representation across P ranks (0-indexed: 0 .. P-1):
#   |Ψ⟩ = M_0 · V_0 · M_1 · V_1 · ... · V_{P-2} · M_{P-1}
# where:
# - M_p is the local MPS block owned by rank p on `site_range[p]` with its own local
#   orthogonality center `local_center`.
# - V_b = S_b^{-1} is the exact symmetry-preserving diagonal inverse singular-value matrix
#   on boundary b between rank b and rank b + 1.

const _SYM_RSP_TAG_PHASE1_BASE = 400
const _SYM_RSP_TAG_PHASE2_BASE = 500
const _SYM_RSP_TAG_GATHER_BASE = 600

"""
    partition_chain(L::Int, nprocs::Int) -> Vector{UnitRange{Int}}

Split a chain of length `L` into `nprocs` contiguous balanced partitions.
Requires `L >= 2` for `nprocs == 1` and `L >= 2 * nprocs` for `nprocs >= 2` so every rank
owns at least 2 sites (and at least 1 interior bond).
"""
function partition_chain(L::Int, nprocs::Int)
    nprocs >= 1 || throw(ArgumentError("Number of partitions nprocs must be >= 1, got $nprocs"))
    min_L = max(2, 2 * nprocs)
    L >= min_L || throw(ArgumentError("Chain length L=$L must be >= $min_L for nprocs=$nprocs partitions"))

    base, rem = divrem(L, nprocs)
    ranges = Vector{UnitRange{Int}}(undef, nprocs)
    pos = 1
    for p in 1:nprocs
        len = base + (p <= rem ? 1 : 0)
        ranges[p] = pos:(pos + len - 1)
        pos += len
    end
    return ranges
end

"""
Stoudenmire-White real-space partition owned by one MPI rank / GPU for an arbitrary
symmetry sector `S <: AbstractSector`.
"""
mutable struct SymRealSpacePartition{S<:AbstractSector, T<:Number}
    rank::Int
    nprocs::Int
    site_range::UnitRange{Int}
    local_sites::Vector{SymTensor{S, T}}
    local_W::Vector{SymTensor{S, T}}
    L_envs::Vector{Union{Nothing, SymTensor{S, T}}}
    R_envs::Vector{Union{Nothing, SymTensor{S, T}}}
    V_left::Union{Nothing, SymTensor{S, T}}
    V_right::Union{Nothing, SymTensor{S, T}}
    local_center::Int
end

"""
    sym_invert_singular_values(S_tens::SymTensor{S, T}; v_reg::Float64=1e-12) -> SymTensor{S, T}

Compute the exact sector-diagonal inverse `V = S^{-1}` with regularization floor `v_reg`.
"""
function sym_invert_singular_values(
    S_tens::SymTensor{S, T}; v_reg::Float64=1e-12
) where {S<:AbstractSector, T<:Number}
    (length(S_tens.codomain) == 1 && length(S_tens.domain) == 1 && S_tens.codomain == S_tens.domain) ||
        throw(ArgumentError("sym_invert_singular_values requires square rank-2 diagonal SymTensor"))

    V = SymTensor{S, T}(
        copy(S_tens.codomain), copy(S_tens.domain);
        req_align=S_tens.req_align, zero_init=true
    )
    for bm in S_tens.blocks
        bm.f_cod == bm.f_dom || continue
        M_S = sym_block_matrix(S_tens, bm)
        idx_v = get(V.block_index, (bm.f_cod, bm.f_dom), 0)
        idx_v == 0 && continue
        M_V = sym_block_matrix(V, idx_v)
        n = min(size(M_S, 1), size(M_S, 2))
        for k in 1:n
            val = M_S[k, k]
            M_V[k, k] = abs(val) > v_reg ? inv(val) : zero(T)
        end
    end
    return V
end

"""
    sym_init_realspace_partition(mps::SymMPS{S, T}, mpo::SymMPO{S, T},
                                 comm::AbstractCommBackend;
                                 backend=CPUBackend(), v_reg=1e-12)
        -> SymRealSpacePartition{S, T}

Initialize the local Stoudenmire-White `SymRealSpacePartition{S, T}` for rank
`comm_rank(comm)` in exact Vidal-boundary mixed-canonical form for any symmetry `S`.
"""
function sym_init_realspace_partition(
    mps::SymMPS{S, T},
    mpo::SymMPO{S, T},
    comm::AbstractCommBackend;
    backend::AbstractBackend=CPUBackend(),
    v_reg::Float64=1e-12
) where {S<:AbstractSector, T<:Number}
    rank = comm_rank(comm)
    nprocs = comm_size(comm)
    L = length(mps.sites)
    length(mpo.W) == L || throw(DimensionMismatch("MPS length ($L) != MPO length ($(length(mpo.W)))"))

    ranges = partition_chain(L, nprocs)
    site_range = ranges[rank + 1]
    n_loc = length(site_range)

    # Isolated copy so concurrent in-process tasks never race on shared input tensors
    work = SymMPS{S, T}([sym_copy(A) for A in mps.sites], mps.center)
    sym_orthogonalize!(work, 1; backend=backend)
    nrm_init = Float64(sym_norm(work.sites[1]))
    if nrm_init > 0.0
        sym_scale!(work.sites[1], one(T) / convert(T, nrm_init))
    end

    R_glob = Vector{SymTensor{S, T}}(undef, L)
    R_glob[L] = sym_right_boundary_env(T, work.sites[L].domain[1], mpo.W[L].codomain[2])
    for i in (L - 1):-1:1
        R_glob[i] = sym_update_right_env(R_glob[i + 1], work.sites[i + 1], mpo.W[i + 1]; backend=backend)
    end
    L_left_boundary = sym_left_boundary_env(T, work.sites[1].codomain[1], mpo.W[1].domain[1])

    if nprocs == 1
        local_W = [sym_copy(mpo.W[i]) for i in 1:L]
        L_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, L + 1)
        R_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, L)
        L_envs[1] = L_left_boundary
        for i in 1:L
            R_envs[i] = R_glob[i]
        end
        return SymRealSpacePartition{S, T}(
            0, 1, 1:L, work.sites, local_W, L_envs, R_envs, nothing, nothing, 1
        )
    end

    boundary_site_to_idx = Dict{Int, Int}(last(ranges[b]) => b for b in 1:(nprocs - 1))

    A_all   = Vector{SymTensor{S, T}}(undef, L)
    S_bound = Vector{SymTensor{S, T}}(undef, nprocs - 1)
    V_bound = Vector{SymTensor{S, T}}(undef, nprocs - 1)
    L_bound = Vector{SymTensor{S, T}}(undef, nprocs - 1)
    R_bound = Vector{SymTensor{S, T}}(undef, nprocs - 1)

    L_cur = L_left_boundary
    C_cur = work.sites[1]

    for i in 1:(L - 1)
        svd_i = sym_svd(C_cur; maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=true)
        A_all[i] = svd_i.U
        S_i = svd_i.S_tensor
        Vt_i = svd_i.Vt

        next_mat = sym_permute_and_bend(work.sites[i + 1], [1], [3, 2])
        B_next_mat, _ = sym_contract_canonical(Vt_i, next_mat; backend=backend)
        L_cur = sym_update_left_env(L_cur, A_all[i], mpo.W[i]; backend=backend)

        b_idx = get(boundary_site_to_idx, i, 0)
        if b_idx != 0
            B_next = sym_permute_and_bend(B_next_mat, [1, 3], [2])
            S_bound[b_idx] = S_i
            V_bound[b_idx] = sym_invert_singular_values(S_i; v_reg=v_reg)
            L_bound[b_idx] = L_cur
            R_bound[b_idx] = sym_update_right_env(R_glob[i + 1], B_next, mpo.W[i + 1]; backend=backend)
        end

        C_cur_mat, _ = sym_contract_canonical(S_i, B_next_mat; backend=backend)
        C_cur = sym_permute_and_bend(C_cur_mat, [1, 3], [2])
    end
    A_all[L] = C_cur

    local_sites = Vector{SymTensor{S, T}}(undef, n_loc)
    local_W = [sym_copy(mpo.W[i]) for i in site_range]
    for (k, g_idx) in enumerate(site_range)
        local_sites[k] = sym_copy(A_all[g_idx])
    end
    if rank < nprocs - 1
        local_sites[n_loc], _ = sym_contract_canonical(
            local_sites[n_loc], S_bound[rank + 1]; backend=backend
        )
    end

    L_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, n_loc + 1)
    R_envs = Vector{Union{Nothing, SymTensor{S, T}}}(nothing, n_loc)

    L_envs[1] = rank == 0 ? L_left_boundary : L_bound[rank]
    R_envs[n_loc] = rank == nprocs - 1 ? R_glob[L] : R_bound[rank + 1]

    V_left = rank == 0 ? nothing : V_bound[rank]
    V_right = rank == nprocs - 1 ? nothing : V_bound[rank + 1]

    if isodd(rank)
        for k in 1:(n_loc - 1)
            L_envs[k + 1] = sym_update_left_env(L_envs[k], local_sites[k], local_W[k]; backend=backend)
        end
        local_center = n_loc
    else
        for k in n_loc:-1:2
            mat = sym_permute_and_bend(local_sites[k], [1], [3, 2])
            svd_k = sym_svd(mat; maxdim=nothing, cutoff=0.0, keep_at_least_one_multiplet=true)
            local_sites[k] = sym_permute_and_bend(svd_k.Vt, [1, 3], [2])
            US, _ = sym_contract_canonical(svd_k.U, svd_k.S_tensor; backend=backend)
            local_sites[k - 1], _ = sym_contract_canonical(local_sites[k - 1], US; backend=backend)
            R_envs[k - 1] = sym_update_right_env(R_envs[k], local_sites[k], local_W[k]; backend=backend)
        end
        local_center = 1
    end

    return SymRealSpacePartition{S, T}(
        rank, nprocs, site_range, local_sites, local_W, L_envs, R_envs, V_left, V_right, local_center
    )
end

function _sym_rsp_local_sweep_right!(
    part::SymRealSpacePartition{S, T},
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractBackend
) where {S<:AbstractSector, T<:Number}
    n_loc = length(part.local_sites)
    min_e = Inf
    max_trunc = 0.0
    max_bond = 0

    for k in 1:(n_loc - 1)
        A1_new, A2_new, _S, e, terr = sym_dmrg_two_site_step!(
            part.L_envs[k], part.local_W[k], part.local_W[k + 1], part.R_envs[k + 1],
            part.local_sites[k], part.local_sites[k + 1], :right;
            maxdim=maxdim, cutoff=cutoff,
            krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
            backend=backend
        )
        part.local_sites[k] = A1_new
        part.local_sites[k + 1] = A2_new
        part.local_center = k + 1
        part.L_envs[k + 1] = sym_update_left_env(part.L_envs[k], A1_new, part.local_W[k]; backend=backend)

        min_e = min(min_e, e)
        max_trunc = max(max_trunc, terr)
        max_bond = max(max_bond, round(Int, sym_dim(A1_new.domain[1])))
    end

    return (min_e, max_trunc, max_bond)
end

function _sym_rsp_local_sweep_left!(
    part::SymRealSpacePartition{S, T},
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractBackend
) where {S<:AbstractSector, T<:Number}
    n_loc = length(part.local_sites)
    min_e = Inf
    max_trunc = 0.0
    max_bond = 0

    for k in (n_loc - 1):-1:1
        A1_new, A2_new, _S, e, terr = sym_dmrg_two_site_step!(
            part.L_envs[k], part.local_W[k], part.local_W[k + 1], part.R_envs[k + 1],
            part.local_sites[k], part.local_sites[k + 1], :left;
            maxdim=maxdim, cutoff=cutoff,
            krylov_dim=cfg.krylov_dim, krylov_tol=cfg.krylov_tol,
            backend=backend
        )
        part.local_sites[k] = A1_new
        part.local_sites[k + 1] = A2_new
        part.local_center = k
        part.R_envs[k] = sym_update_right_env(part.R_envs[k + 1], A2_new, part.local_W[k + 1]; backend=backend)

        min_e = min(min_e, e)
        max_trunc = max(max_trunc, terr)
        max_bond = max(max_bond, round(Int, sym_dim(A1_new.domain[1])))
    end

    return (min_e, max_trunc, max_bond)
end

function _sym_rsp_boundary_exchange!(
    part::SymRealSpacePartition{S, T},
    comm::AbstractCommBackend,
    is_left_partner::Bool,
    tag_base::Int,
    maxdim::Int,
    cutoff::Float64,
    cfg::DMRGConfig,
    backend::AbstractBackend
) where {S<:AbstractSector, T<:Number}
    tag_psi_r     = tag_base + 1
    tag_r_env     = tag_base + 2
    tag_w_r       = tag_base + 3
    tag_psi_r_new = tag_base + 4
    tag_v_new     = tag_base + 5
    tag_l_new     = tag_base + 6

    comm_bytes = 0
    if is_left_partner
        partner = part.rank + 1
        n_loc = length(part.local_sites)

        Psi_R = comm_recv_tensor(comm, partner, tag_psi_r, S, T)
        R_env = comm_recv_tensor(comm, partner, tag_r_env, S, T)
        W_R   = comm_recv_tensor(comm, partner, tag_w_r, S, T)

        Psi_L = part.local_sites[n_loc]
        L_env = part.L_envs[n_loc]
        W_L   = part.local_W[n_loc]
        V_b   = part.V_right

        # Zero-swap 2-site merge: Θ = Ψ_L · V_b · Ψ_R
        LV, _ = sym_contract_canonical(Psi_L, V_b; backend=backend)
        Psi_R_mat = sym_permute_and_bend(Psi_R, [1], [3, 2])
        theta_mat0, _ = sym_contract_canonical(LV, Psi_R_mat; backend=backend)
        theta0 = sym_permute_and_bend(theta_mat0, [1, 2, 4], [3])
        nrm0 = Float64(sym_norm(theta0))
        if nrm0 > 0.0
            sym_scale!(theta0, one(T) / convert(T, nrm0))
        end

        H_bnd = SymHeff2Site{S, T}(L_env, W_L, W_R, R_env)
        apply_fn = v -> sym_apply_heff(H_bnd, v; backend=backend)
        e_raw, theta_opt, _n_iter, _res = sym_lanczos_ground_state(
            apply_fn, theta0; krylov_dim=cfg.krylov_dim, tol=cfg.krylov_tol
        )
        e_bnd = Float64(real(e_raw))

        # Single canonical SVD guarantees identical sector spaces on both sides of the boundary
        theta_mat = sym_permute_and_bend(theta_opt, [1, 2], [4, 3])
        svd_res = sym_svd(
            theta_mat;
            maxdim=maxdim,
            cutoff=cutoff,
            keep_at_least_one_multiplet=true
        )

        S_new = svd_res.S_tensor
        s_norm_sq = Float64(sym_norm(S_new))^2
        total_sq = s_norm_sq + Float64(svd_res.discarded_weight)
        trunc_err = total_sq > 0.0 ? Float64(svd_res.discarded_weight) / total_sq : 0.0
        if s_norm_sq > 0.0
            sym_scale!(S_new, one(T) / convert(T, sqrt(s_norm_sq)))
        end

        V_new = sym_invert_singular_values(S_new; v_reg=cfg.v_reg)

        U = svd_res.U
        B_new = sym_permute_and_bend(svd_res.Vt, [1, 3], [2])

        Psi_L_new, _ = sym_contract_canonical(U, S_new; backend=backend)
        SVt, _ = sym_contract_canonical(S_new, svd_res.Vt; backend=backend)
        Psi_R_new = sym_permute_and_bend(SVt, [1, 3], [2])

        L_new_for_R = sym_update_left_env(L_env, U, W_L; backend=backend)
        R_new_for_L = sym_update_right_env(R_env, B_new, W_R; backend=backend)

        part.local_sites[n_loc] = Psi_L_new
        part.R_envs[n_loc] = R_new_for_L
        part.L_envs[n_loc + 1] = L_new_for_R
        part.V_right = V_new
        part.local_center = n_loc

        comm_bytes += comm_send_tensor!(comm, partner, tag_psi_r_new, Psi_R_new)
        comm_bytes += comm_send_tensor!(comm, partner, tag_v_new, V_new)
        comm_bytes += comm_send_tensor!(comm, partner, tag_l_new, L_new_for_R)

        return (e_bnd, trunc_err, round(Int, sym_dim(S_new.domain[1])), comm_bytes)
    else
        partner = part.rank - 1

        comm_bytes += comm_send_tensor!(comm, partner, tag_psi_r, part.local_sites[1])
        comm_bytes += comm_send_tensor!(comm, partner, tag_r_env, part.R_envs[1])
        comm_bytes += comm_send_tensor!(comm, partner, tag_w_r, part.local_W[1])

        part.local_sites[1] = comm_recv_tensor(comm, partner, tag_psi_r_new, S, T)
        part.V_left         = comm_recv_tensor(comm, partner, tag_v_new, S, T)
        part.L_envs[1]      = comm_recv_tensor(comm, partner, tag_l_new, S, T)
        part.local_center = 1

        bond_dim = round(Int, sym_dim(part.V_left.domain[1]))
        return (Inf, 0.0, bond_dim, comm_bytes)
    end
end

"""
    sym_dmrg_realspace_parallel!(part::SymRealSpacePartition{S, T}, cfg::DMRGConfig,
                                 comm::AbstractCommBackend;
                                 backend=CPUBackend()) -> Vector{SweepStats}

Execute `cfg.nsweeps` full Stoudenmire-White real-space parallel 2-site DMRG sweeps
across all ranks in `comm`.
"""
function sym_dmrg_realspace_parallel!(
    part::SymRealSpacePartition{S, T},
    cfg::DMRGConfig,
    comm::AbstractCommBackend;
    backend::AbstractBackend=CPUBackend()
) where {S<:AbstractSector, T<:Number}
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
            e1, t1, b1 = _sym_rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend)
            e2, t2, b2 = _sym_rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend)
            local_energy = min(e1, e2)
            local_max_trunc = max(t1, t2)
            local_max_bond = max(b1, b2)
        else
            # Phase 1a: Half-Sweep 1 (Even -> Right, Odd -> Left)
            e1, t1, b1 = if iseven(rank)
                _sym_rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend)
            else
                _sym_rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend)
            end
            local_energy = min(local_energy, e1)
            local_max_trunc = max(local_max_trunc, t1)
            local_max_bond = max(local_max_bond, b1)

            # Phase 1b: Even-Odd Boundary Exchange (0|1), (2|3), ...
            if iseven(rank) && (rank + 1 < nprocs)
                eb, tb, bb, cb = _sym_rsp_boundary_exchange!(
                    part, comm, true, _SYM_RSP_TAG_PHASE1_BASE, maxdim, cutoff, cfg, backend
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            elseif isodd(rank)
                eb, tb, bb, cb = _sym_rsp_boundary_exchange!(
                    part, comm, false, _SYM_RSP_TAG_PHASE1_BASE, maxdim, cutoff, cfg, backend
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            end

            # Phase 2a: Half-Sweep 2 (Even -> Left, Odd -> Right)
            e2, t2, b2 = if iseven(rank)
                _sym_rsp_local_sweep_left!(part, maxdim, cutoff, cfg, backend)
            else
                _sym_rsp_local_sweep_right!(part, maxdim, cutoff, cfg, backend)
            end
            local_energy = min(local_energy, e2)
            local_max_trunc = max(local_max_trunc, t2)
            local_max_bond = max(local_max_bond, b2)

            # Phase 2b: Odd-Even Boundary Exchange (1|2), (3|4), ...
            if isodd(rank) && (rank + 1 < nprocs)
                eb, tb, bb, cb = _sym_rsp_boundary_exchange!(
                    part, comm, true, _SYM_RSP_TAG_PHASE2_BASE, maxdim, cutoff, cfg, backend
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            elseif iseven(rank) && (rank > 0)
                eb, tb, bb, cb = _sym_rsp_boundary_exchange!(
                    part, comm, false, _SYM_RSP_TAG_PHASE2_BASE, maxdim, cutoff, cfg, backend
                )
                local_energy = min(local_energy, eb)
                local_max_trunc = max(local_max_trunc, tb)
                local_max_bond = max(local_max_bond, bb)
                local_comm_bytes += cb
            end
        end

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
                "  [Parallel ", S, " DMRG P=", nprocs, "] sweep=", sweep,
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
    sym_gather_mps(part::SymRealSpacePartition{S, T},
                   comm::AbstractCommBackend) -> Union{Nothing, SymMPS{S, T}}

Gather all distributed `SymRealSpacePartition{S, T}` slices onto rank 0, stitch the
Vidal-boundary matrices `V_b` into each rank's rightmost site, and return the canonicalized,
unit-normalized global `SymMPS{S, T}` on rank 0 (and `nothing` on ranks `> 0`).
"""
function sym_gather_mps(
    part::SymRealSpacePartition{S, T},
    comm::AbstractCommBackend
) where {S<:AbstractSector, T<:Number}
    rank = comm_rank(comm)
    nprocs = comm_size(comm)
    n_loc = length(part.local_sites)

    n_per_rank = [comm_allreduce_sum(comm, rank == p ? n_loc : 0) for p in 0:(nprocs - 1)]

    stitched = Vector{SymTensor{S, T}}(undef, n_loc)
    for k in 1:(n_loc - 1)
        stitched[k] = sym_copy(part.local_sites[k])
    end
    if rank < nprocs - 1 && part.V_right !== nothing
        stitched[n_loc], _ = sym_contract_canonical(
            part.local_sites[n_loc], part.V_right; backend=CPUBackend()
        )
    else
        stitched[n_loc] = sym_copy(part.local_sites[n_loc])
    end

    if rank == 0
        all_sites = SymTensor{S, T}[]
        sizehint!(all_sites, sum(n_per_rank))
        append!(all_sites, stitched)

        for p in 1:(nprocs - 1)
            np = n_per_rank[p + 1]
            for k in 1:np
                push!(all_sites, comm_recv_tensor(comm, p, _SYM_RSP_TAG_GATHER_BASE + k, S, T))
            end
        end

        global_mps = SymMPS{S, T}(all_sites, 0)
        sym_orthogonalize!(global_mps, 1; backend=CPUBackend())
        nrm = Float64(sym_norm(global_mps.sites[1]))
        if nrm > 0.0
            sym_scale!(global_mps.sites[1], one(T) / convert(T, nrm))
        end
        return global_mps
    else
        for k in 1:n_loc
            comm_send_tensor!(comm, 0, _SYM_RSP_TAG_GATHER_BASE + k, stitched[k])
        end
        return nothing
    end
end
