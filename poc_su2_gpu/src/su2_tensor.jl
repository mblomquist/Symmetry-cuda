# SU(2) graded vector spaces, arbitrary-rank left-associated fusion trees,
# physically aligned SU2Tensor, exact dense CG embedding, pure-algebraic F/R/A/B
# permute/bend/trace operations, and (2c+1)-weighted SVD.

"""
    SU2Space(sectors::Vector{Pair{SU2Irrep, Int}}; isdual::Bool=false)

Graded SU(2) representation space `V = ⊕_j V_j ⊗ C^{m_j}` with optional `isdual` flag.
Zero-multiplicity entries (`m_j == 0`) are dropped cleanly; negative multiplicities throw.
"""
struct SU2Space
    sectors::Vector{Pair{SU2Irrep, Int}}
    isdual::Bool

    function SU2Space(sectors::Vector{Pair{SU2Irrep, Int}}; isdual::Bool=false)
        acc = Dict{SU2Irrep, Int}()
        for (j, m) in sectors
            m >= 0 || throw(ArgumentError("Multiplicity must be >= 0 for $j, got $m"))
            if m > 0
                acc[j] = get(acc, j, 0) + m
            end
        end
        sorted = sort!(collect(acc); by=first)
        return new(sorted, isdual)
    end
end

SU2Space(; isdual::Bool=false) = SU2Space(Pair{SU2Irrep, Int}[]; isdual=isdual)

Base.:(==)(a::SU2Space, b::SU2Space) = a.isdual == b.isdual && a.sectors == b.sectors
Base.hash(a::SU2Space, h::UInt) = hash(a.isdual, hash(a.sectors, h))

dual(V::SU2Space) = SU2Space(copy(V.sectors); isdual=!V.isdual)
Base.conj(V::SU2Space) = dual(V)

"""Total dense dimension `∑_j (2j+1) * m_j`."""
dim(V::SU2Space) = sum((dim(j) * m for (j, m) in V.sectors); init=0)

"""Multiplicity `m_j` of irrep `j` in `V` (0 if absent)."""
function multiplicity(V::SU2Space, j::SU2Irrep)
    for (s, m) in V.sectors
        s == j && return m
    end
    return 0
end

"""Dense index range `(offset+1):(offset + dim(j)*m_j)` for sector `j` in `V`."""
function sector_dense_range(V::SU2Space, target::SU2Irrep)
    off = 0
    for (j, m) in V.sectors
        len = dim(j) * m
        if j == target
            return (off + 1):(off + len)
        end
        off += len
    end
    return 1:0
end

"""
    FusionTree(uncoupled::Vector{SU2Irrep}, coupled::SU2Irrep, inner::Vector{SU2Irrep})

Left-associated SU(2) fusion tree of arbitrary rank `N = length(uncoupled) >= 0`:
- `N == 0`: `coupled == SU2Irrep(0)`, `inner == []`
- `N == 1`: `coupled == uncoupled[1]`, `inner == []`
- `N == 2`: `is_allowed(uncoupled[1], uncoupled[2], coupled)`, `inner == []`
- `N >= 3`: `length(inner) == N - 2`, fusing `(((j1, j2)->inner[1]), j3)->inner[2] ... -> coupled`.
"""
struct FusionTree
    uncoupled::Vector{SU2Irrep}
    coupled::SU2Irrep
    inner::Vector{SU2Irrep}

    function FusionTree(uncoupled::Vector{SU2Irrep}, coupled::SU2Irrep, inner::Vector{SU2Irrep})
        N = length(uncoupled)
        if N == 0
            coupled == unit(SU2Irrep) || throw(ArgumentError("Rank-0 FusionTree must couple to SU2(0)"))
            isempty(inner) || throw(ArgumentError("Rank-0 FusionTree must have empty inner"))
        elseif N == 1
            coupled == uncoupled[1] || throw(ArgumentError("Rank-1 FusionTree coupled must equal uncoupled[1]"))
            isempty(inner) || throw(ArgumentError("Rank-1 FusionTree must have empty inner"))
        elseif N == 2
            is_allowed(uncoupled[1], uncoupled[2], coupled) || throw(ArgumentError("Disallowed triple ($uncoupled -> $coupled)"))
            isempty(inner) || throw(ArgumentError("Rank-2 FusionTree must have empty inner"))
        else
            length(inner) == N - 2 || throw(ArgumentError("Rank-$N FusionTree requires $(N-2) inner spins"))
            is_allowed(uncoupled[1], uncoupled[2], inner[1]) || throw(ArgumentError("Invalid inner[1]"))
            for k in 2:(N - 2)
                is_allowed(inner[k - 1], uncoupled[k + 1], inner[k]) || throw(ArgumentError("Invalid inner[$k]"))
            end
            is_allowed(inner[end], uncoupled[end], coupled) || throw(ArgumentError("Invalid top coupling"))
        end
        return new(uncoupled, coupled, inner)
    end
end

Base.:(==)(a::FusionTree, b::FusionTree) =
    a.coupled == b.coupled && a.uncoupled == b.uncoupled && a.inner == b.inner
Base.hash(a::FusionTree, h::UInt) = hash(a.inner, hash(a.uncoupled, hash(a.coupled, h)))
Base.length(f::FusionTree) = length(f.uncoupled)
function Base.isless(a::FusionTree, b::FusionTree)
    a.coupled != b.coupled && return isless(a.coupled, b.coupled)
    a.uncoupled != b.uncoupled && return isless(a.uncoupled, b.uncoupled)
    return isless(a.inner, b.inner)
end

"""Enumerate all valid left-associated `FusionTree`s for `spaces` coupling to `c`."""
function all_fusion_trees(spaces::Vector{SU2Space}, c::SU2Irrep)
    N = length(spaces)
    out = FusionTree[]
    if N == 0
        c == unit(SU2Irrep) && push!(out, FusionTree(SU2Irrep[], c, SU2Irrep[]))
        return out
    elseif N == 1
        multiplicity(spaces[1], c) > 0 && push!(out, FusionTree([c], c, SU2Irrep[]))
        return out
    elseif N == 2
        for (j1, _) in spaces[1].sectors, (j2, _) in spaces[2].sectors
            is_allowed(j1, j2, c) && push!(out, FusionTree([j1, j2], c, SU2Irrep[]))
        end
        return sort!(out)
    else
        # Recursive left-associated enumeration: (prefix of length N-1 -> e), then (e, jN -> c)
        prefix_spaces = spaces[1:(N - 1)]
        for (jN, _) in spaces[N].sectors
            for e in fusion_product(c, jN) # symmetric selection rule
                for fprev in all_fusion_trees(prefix_spaces, e)
                    new_inner = N == 3 ? [e] : vcat(fprev.inner, [e])
                    push!(out, FusionTree(vcat(fprev.uncoupled, [jN]), c, new_inner))
                end
            end
        end
        return sort!(out)
    end
end

"""All possible coupled sectors `c` reachable by `spaces`."""
function reachable_sectors(spaces::Vector{SU2Space})
    N = length(spaces)
    if N == 0
        return [unit(SU2Irrep)]
    end
    cur = Set{SU2Irrep}(j for (j, _) in spaces[1].sectors)
    for k in 2:N
        nxt = Set{SU2Irrep}()
        for a in cur, (b, _) in spaces[k].sectors
            for c in fusion_product(a, b)
                push!(nxt, c)
            end
        end
        cur = nxt
    end
    return sort!(collect(cur))
end

"""
    tree_cg(f::FusionTree, isduals::Vector{Bool}) -> Array{Float64}

Dense Clebsch-Gordan tree tensor `C̃(f; c, m)` of shape `(d(j1), ..., d(jN), d(c))`
with dual metric `Z^{(jk)}` applied to each leg `k` where `isduals[k] == true`.
"""
function tree_cg(f::FusionTree, isduals::Vector{Bool})
    N = length(f)
    length(isduals) == N || throw(ArgumentError("isduals length mismatch"))
    if N == 0
        return ones(Float64, 1)
    elseif N == 1
        d = dim(f.uncoupled[1])
        M = Matrix{Float64}(I, d, d)
        return isduals[1] ? z_metric(f.uncoupled[1]) * M : M
    end

    # Build raw left-associated CG tensor of shape (d1, ..., dN, dc)
    cur = fusion_tensor(f.uncoupled[1], f.uncoupled[2], N == 2 ? f.coupled : f.inner[1])
    for k in 3:N
        e_prev = f.inner[k - 2]
        e_next = k == N ? f.coupled : f.inner[k - 1]
        C_step = fusion_tensor(e_prev, f.uncoupled[k], e_next) # (d_eprev, d_jk, d_enext)
        sz = size(cur)
        lead = prod(sz[1:(end - 1)])
        cur_mat = reshape(cur, lead, sz[end])
        step_mat = reshape(C_step, sz[end], dim(f.uncoupled[k]) * dim(e_next))
        prod_mat = cur_mat * step_mat
        cur = reshape(prod_mat, sz[1:(end - 1)]..., dim(f.uncoupled[k]), dim(e_next))
    end

    # Apply Z^{(j_k)} on every dualized leg k: sum_{m'} Z[m, m'] * C[..., m', ...]
    for k in 1:N
        if isduals[k]
            Z = z_metric(f.uncoupled[k])
            sz = size(cur)
            pre = k == 1 ? 1 : prod(sz[1:(k - 1)])
            dk = sz[k]
            post = prod(sz[(k + 1):end])
            # Reshape to (pre, dk, post), apply Z along mode 2
            cur3 = reshape(cur, pre, dk, post)
            out3 = similar(cur3)
            for p in 1:post, i in 1:pre
                # out3[i, :, p] = Z * cur3[i, :, p]
                for r in 1:dk
                    s = 0.0
                    for c_idx in 1:dk
                        s += Z[r, c_idx] * cur3[i, c_idx, p]
                    end
                    out3[i, r, p] = s
                end
            end
            cur = reshape(out3, sz)
        end
    end
    return cur
end

# ------------------------------------------------------------------------------
# Pure-Algebraic Elementary Fusion-Tree Moves (F, R, A, B — Zero Dense CGs)
# ------------------------------------------------------------------------------

"""Adjacent swap of positions `(k, k+1)` in left-associated `FusionTree` `f`."""
function swap_tree_adjacent(f::FusionTree, k::Int)
    N = length(f)
    1 <= k <= N - 1 || throw(ArgumentError("Invalid swap index $k for rank-$N tree"))
    res = Tuple{FusionTree, Float64}[]
    if k == 1
        j1, j2 = f.uncoupled[1], f.uncoupled[2]
        d = N == 2 ? f.coupled : f.inner[1]
        w = rsymbol(j1, j2, d)
        if w != 0.0
            new_u = copy(f.uncoupled)
            new_u[1], new_u[2] = j2, j1
            push!(res, (FusionTree(new_u, f.coupled, copy(f.inner)), w))
        end
        return res
    else
        a = k == 2 ? f.uncoupled[1] : f.inner[k - 2]
        b = f.uncoupled[k]
        c = f.uncoupled[k + 1]
        e = f.inner[k - 1]
        d = k + 1 == N ? f.coupled : f.inner[k]
        for ep in fusion_product(a, c)
            is_allowed(ep, b, d) || continue
            w = 0.0
            for fl in fusion_product(b, c)
                is_allowed(a, fl, d) || continue
                w += fsymbol(a, b, c, d, e, fl) * rsymbol(b, c, fl) * fsymbol(a, c, b, d, ep, fl)
            end
            if abs(w) > 1e-15
                new_u = copy(f.uncoupled)
                new_u[k], new_u[k + 1] = c, b
                new_in = copy(f.inner)
                new_in[k - 1] = ep
                push!(res, (FusionTree(new_u, f.coupled, new_in), w))
            end
        end
        return res
    end
end

"""Right-bend rightmost leg `b` of `f1` (with `isdual = d_b`) to rightmost position of `f2` (`!d_b`)."""
function bend_right_cod_to_dom(f1::FusionTree, f2::FusionTree, d_b::Bool)
    N1, N2 = length(f1), length(f2)
    N1 >= 1 || throw(ArgumentError("Cannot bend from rank-0 codomain"))
    b = f1.uncoupled[N1]
    c = f1.coupled
    a = N1 == 1 ? unit(SU2Irrep) : (N1 == 2 ? f1.uncoupled[1] : f1.inner[N1 - 2])

    f1_new = if N1 == 1
        FusionTree(SU2Irrep[], unit(SU2Irrep), SU2Irrep[])
    elseif N1 == 2
        FusionTree([a], a, SU2Irrep[])
    else
        FusionTree(f1.uncoupled[1:(N1 - 1)], a, f1.inner[1:(N1 - 3)])
    end

    f2_new = if N2 == 0
        FusionTree([b], a, SU2Irrep[])
    elseif N2 == 1
        FusionTree([f2.uncoupled[1], b], a, SU2Irrep[])
    else
        FusionTree(vcat(f2.uncoupled, [b]), a, vcat(f2.inner, [c]))
    end

    w = (d_b ? fs_phase(b) : 1.0) * sqrt(Float64(dim(c)) / Float64(dim(a))) * bsymbol(a, b, c)
    return (f1_new, f2_new, w)
end

"""Exact inverse of `bend_right_cod_to_dom`: move rightmost leg `b` of `f2` (`isdual = d_b`) to `f1` (`!d_b`)."""
function unbend_right_dom_to_cod(f1::FusionTree, f2::FusionTree, d_b::Bool)
    N1, N2 = length(f1), length(f2)
    N2 >= 1 || throw(ArgumentError("Cannot unbend from rank-0 domain"))
    b = f2.uncoupled[N2]
    a = f1.coupled
    c = N2 == 1 ? unit(SU2Irrep) : (N2 == 2 ? f2.uncoupled[1] : f2.inner[N2 - 2])

    f1_new = if N1 == 0
        FusionTree([b], c, SU2Irrep[])
    elseif N1 == 1
        FusionTree([f1.uncoupled[1], b], c, SU2Irrep[])
    else
        FusionTree(vcat(f1.uncoupled, [b]), c, vcat(f1.inner, [a]))
    end

    f2_new = if N2 == 1
        FusionTree(SU2Irrep[], unit(SU2Irrep), SU2Irrep[])
    elseif N2 == 2
        FusionTree([c], c, SU2Irrep[])
    else
        FusionTree(f2.uncoupled[1:(N2 - 1)], c, f2.inner[1:(N2 - 3)])
    end

    # Inverse of bend_right_cod_to_dom from (!d_b) -> d_b
    w = ((!d_b) ? fs_phase(b) : 1.0) * sqrt(Float64(dim(a)) / Float64(dim(c))) * bsymbol(a, b, c)
    return (f1_new, f2_new, w)
end

"""
    bend_left_cod_to_dom_2leg(a, b, c, d_a::Bool) -> Float64

Exact `asymbol` left-leg bending factor for splitting vertex `(a, b) -> c` bending leg `a`
(with `isdual = d_a`) into domain `b <- (a*, c)` (`!d_a`):
`Z^{(a)} C^c_{a,b} = sqrt(d_c / d_b) * A^{a,b}_c * C^b_{a, c}`.
"""
function bend_left_cod_to_dom_2leg(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep, d_a::Bool)
    return (d_a ? fs_phase(a) : 1.0) * sqrt(Float64(dim(c)) / Float64(dim(b))) * asymbol(a, b, c)
end

"""
    recouple_tree_pair(f1, f2, cod_duals, dom_duals, p_cod, p_dom)

Compute exact pure-algebraic F/R/B recoupling expansion of basis pair `|f1; c⟩⟨f2; c|`
under arbitrary permutation and bipartition `(p_cod, p_dom)` of `1:(N1+N2)`.
Returns `(Dict{(f1_new, f2_new) => weight}, new_cod_duals, new_dom_duals)`.
"""
function recouple_tree_pair(
    f1::FusionTree, f2::FusionTree,
    cod_duals::Vector{Bool}, dom_duals::Vector{Bool},
    p_cod::Vector{Int}, p_dom::Vector{Int}
)
    N1, N2 = length(f1), length(f2)
    N = N1 + N2
    length(p_cod) + length(p_dom) == N || throw(ArgumentError("Invalid permutation length"))

    # Track current leg IDs and dual flags along the sequence of elementary moves
    cur_cod_ids = collect(1:N1)
    cur_dom_ids = collect((N1 + 1):N)
    cur_cod_duals = copy(cod_duals)
    cur_dom_duals = copy(dom_duals)

    state = Dict{Tuple{FusionTree, FusionTree}, Float64}((f1, f2) => 1.0)

    # Step 1: Unbend all domain legs to codomain (rightmost first -> reverses order temporarily)
    while !isempty(cur_dom_ids)
        d_b = pop!(cur_dom_duals)
        id_b = pop!(cur_dom_ids)
        push!(cur_cod_duals, !d_b)
        push!(cur_cod_ids, id_b)
        nxt = Dict{Tuple{FusionTree, FusionTree}, Float64}()
        for ((t1, t2), w) in state
            t1n, t2n, wb = unbend_right_dom_to_cod(t1, t2, d_b)
            nxt[(t1n, t2n)] = get(nxt, (t1n, t2n), 0.0) + w * wb
        end
        state = nxt
    end

    # Step 2: Bubble-sort cur_cod_ids into target order `[p_cod..., reverse(p_dom)...]`
    # Note: bending rightmost legs from codomain to domain appends to domain in reverse order!
    # So to land `p_dom = [d1, d2, ..., dk]` in domain order, we place `[p_cod..., dk, ..., d2, d1]` in codomain!
    target_order = vcat(p_cod, reverse(p_dom))
    for i in 1:N
        pos = findfirst(==(target_order[i]), cur_cod_ids)
        pos === nothing && throw(ArgumentError("Invalid permutation: missing index $(target_order[i])"))
        while pos > i
            k = pos - 1
            cur_cod_ids[k], cur_cod_ids[k + 1] = cur_cod_ids[k + 1], cur_cod_ids[k]
            cur_cod_duals[k], cur_cod_duals[k + 1] = cur_cod_duals[k + 1], cur_cod_duals[k]
            nxt = Dict{Tuple{FusionTree, FusionTree}, Float64}()
            for ((t1, t2), w) in state
                for (t1n, ws) in swap_tree_adjacent(t1, k)
                    nxt[(t1n, t2)] = get(nxt, (t1n, t2), 0.0) + w * ws
                end
            end
            state = nxt
            pos -= 1
        end
    end

    # Step 3: Bend rightmost `length(p_dom)` legs into domain
    for _ in 1:length(p_dom)
        d_b = pop!(cur_cod_duals)
        id_b = pop!(cur_cod_ids)
        push!(cur_dom_duals, !d_b)
        push!(cur_dom_ids, id_b)
        nxt = Dict{Tuple{FusionTree, FusionTree}, Float64}()
        for ((t1, t2), w) in state
            t1n, t2n, wb = bend_right_cod_to_dom(t1, t2, d_b)
            nxt[(t1n, t2n)] = get(nxt, (t1n, t2n), 0.0) + w * wb
        end
        state = nxt
    end

    # Prune numerical zeros
    filter!(kv -> abs(kv.second) > 1e-14, state)
    return (state, cur_cod_duals, cur_dom_duals)
end

# ------------------------------------------------------------------------------
# BlockMeta & SU2Tensor backed by physically aligned byte arena
# ------------------------------------------------------------------------------

struct BlockMeta
    coupled::SU2Irrep
    f_cod::FusionTree
    f_dom::FusionTree
    cod_dims::Vector{Int}
    dom_dims::Vector{Int}
    nrows::Int        # prod(cod_dims)
    ncols::Int        # prod(dom_dims)
    byte_offset::Int  # aligned byte offset in arena
    nbytes::Int       # nrows * ncols * sizeof(T)
end

"""
    SU2Tensor{T}

Per-`(c, f_cod, f_dom)` aligned-arena SU(2) symmetric tensor with explicit `(codomain, domain)`
bipartition. Every multiplicity block starts at a physically `lcm(req_align, sizeof(T))`-byte
aligned address inside `arena::AlignedArena{T}`.
"""
struct SU2Tensor{T<:Number}
    codomain::Vector{SU2Space}
    domain::Vector{SU2Space}
    blocks::Vector{BlockMeta}
    block_index::Dict{Tuple{FusionTree, FusionTree}, Int}
    arena::AlignedArena{T}
    req_align::Int
end

Base.eltype(::SU2Tensor{T}) where {T} = T
ncod(T_su2::SU2Tensor) = length(T_su2.codomain)
ndom(T_su2::SU2Tensor) = length(T_su2.domain)
rank(T_su2::SU2Tensor) = ncod(T_su2) + ndom(T_su2)
nblocks(T_su2::SU2Tensor) = length(T_su2.blocks)

"""Construct an `SU2Tensor{T}` with all structurally allowed `(f_cod, f_dom)` blocks allocated in a physically aligned arena."""
function SU2Tensor{T}(
    codomain::Vector{SU2Space}, domain::Vector{SU2Space};
    req_align::Int=DEFAULT_GPU_ALIGNMENT, zero_init::Bool=true
) where {T<:Number}
    eff_align = effective_alignment(req_align, T)
    cod_sectors = reachable_sectors(codomain)
    dom_sectors = Set(reachable_sectors(domain))
    common_sectors = [c for c in cod_sectors if c in dom_sectors]

    metas = BlockMeta[]
    bidx = Dict{Tuple{FusionTree, FusionTree}, Int}()
    cur_off = 0

    for c in common_sectors
        fcods = all_fusion_trees(codomain, c)
        fdoms = all_fusion_trees(domain, c)
        for f1 in fcods, f2 in fdoms
            cdims = [multiplicity(codomain[k], f1.uncoupled[k]) for k in 1:length(codomain)]
            ddims = [multiplicity(domain[k], f2.uncoupled[k]) for k in 1:length(domain)]
            nr = isempty(cdims) ? 1 : prod(cdims)
            nc = isempty(ddims) ? 1 : prod(ddims)
            (nr == 0 || nc == 0) && continue
            nb = nr * nc * sizeof(T)
            cur_off = align_up(cur_off, eff_align)
            push!(metas, BlockMeta(c, f1, f2, cdims, ddims, nr, nc, cur_off, nb))
            bidx[(f1, f2)] = length(metas)
            cur_off += nb
        end
    end

    total_bytes = cur_off == 0 ? 0 : align_up(cur_off, eff_align)
    arena = AlignedArena{T}(total_bytes; req_align=req_align, zero_init=zero_init)
    return SU2Tensor{T}(codomain, domain, metas, bidx, arena, req_align)
end

"""Construct a random `SU2Tensor{T}` with deterministic `rng`."""
function rand_su2_tensor(
    rng::AbstractRNG, ::Type{T},
    codomain::Vector{SU2Space}, domain::Vector{SU2Space};
    req_align::Int=DEFAULT_GPU_ALIGNMENT
) where {T<:Number}
    t = SU2Tensor{T}(codomain, domain; req_align=req_align, zero_init=true)
    for bm in t.blocks
        M = block_matrix(t, bm)
        randn!(rng, M)
    end
    return t
end

"""Matrix view (`nrows × ncols`) of block `bm` inside `t.arena`."""
block_matrix(t::SU2Tensor, bm::BlockMeta) = block_array(t.arena, bm.byte_offset, (bm.nrows, bm.ncols))
block_matrix(t::SU2Tensor, i::Int) = block_matrix(t, t.blocks[i])

"""Multi-index tensor view `(cod_dims..., dom_dims...)` of block `bm` inside `t.arena`."""
function block_tensor(t::SU2Tensor, bm::BlockMeta)
    dims = Tuple(vcat(bm.cod_dims, bm.dom_dims))
    return isempty(dims) ? block_array(t.arena, bm.byte_offset, (1,)) : block_array(t.arena, bm.byte_offset, dims)
end

"""Logical active element bytes (excluding alignment padding and metadata)."""
logical_bytes(t::SU2Tensor) = sum((bm.nbytes for bm in t.blocks); init=0)

"""Physical memory footprint (padded arena + estimated BlockMeta overhead)."""
function physical_bytes(t::SU2Tensor)
    meta_bytes = length(t.blocks) * (sizeof(BlockMeta) + 64)
    return sizeof(t.arena) + meta_bytes
end

"""Exact dense expansion `to_dense(t)` of shape `(dim.(codomain)..., dim.(domain)...)`."""
function to_dense(t::SU2Tensor{T}) where {T}
    all_spaces = vcat(t.codomain, t.domain)
    dense_shape = Tuple(dim(V) for V in all_spaces)
    if isempty(dense_shape)
        # Rank-0 scalar tensor
        val = isempty(t.blocks) ? zero(T) : block_matrix(t, 1)[1, 1]
        out = Array{T, 0}(undef)
        out[] = val
        return out
    end
    out = zeros(T, dense_shape...)
    isempty(t.blocks) && return out

    cod_duals = [V.isdual for V in t.codomain]
    dom_duals = [V.isdual for V in t.domain]
    N1, N2 = ncod(t), ndom(t)

    for bm in t.blocks
        C1 = tree_cg(bm.f_cod, cod_duals) # (d_cod..., d_c)
        C2 = tree_cg(bm.f_dom, dom_duals) # (d_dom..., d_c)
        dc = dim(bm.coupled)
        d_cod_prod = N1 == 0 ? 1 : prod(size(C1)[1:N1])
        d_dom_prod = N2 == 0 ? 1 : prod(size(C2)[1:N2])
        # Explicit magnetic sum: sum_{m=1}^{dc} C1[..., m] * conj(C2[..., m]) (real CGs)
        cg_proj = reshape(C1, d_cod_prod, dc) * transpose(reshape(C2, d_dom_prod, dc))
        cg_full = reshape(cg_proj, (N1 == 0 ? () : size(C1)[1:N1])..., (N2 == 0 ? () : size(C2)[1:N2])...)

        M = block_tensor(t, bm)
        # Compute dense slice ranges per leg
        ranges = UnitRange{Int}[]
        for k in 1:N1
            push!(ranges, sector_dense_range(t.codomain[k], bm.f_cod.uncoupled[k]))
        end
        for k in 1:N2
            push!(ranges, sector_dense_range(t.domain[k], bm.f_dom.uncoupled[k]))
        end

        # Interleave magnetic index (fast) and multiplicity index (slow) per leg:
        # Each leg k has size d_k * m_k, reshaped as (d_k, m_k).
        d_legs = vcat([dim(j) for j in bm.f_cod.uncoupled], [dim(j) for j in bm.f_dom.uncoupled])
        m_legs = vcat(bm.cod_dims, bm.dom_dims)
        N = N1 + N2
        sub_out = reshape(view(out, ranges...), Tuple(vcat([[d_legs[k], m_legs[k]] for k in 1:N]...))...)

        # Direct tensor product cg_full(d1..dN) * M(m1..mN) -> sub_out(d1,m1, ..., dN,mN)
        cg_v = reshape(cg_full, Tuple(d_legs))
        M_v = reshape(M, Tuple(m_legs))
        for Im in CartesianIndices(M_v), Id in CartesianIndices(cg_v)
            val = T(cg_v[Id]) * M_v[Im]
            if val != zero(T)
                idx = ntuple(i -> isodd(i) ? Id[(i + 1) ÷ 2] : Im[i ÷ 2], 2 * N)
                sub_out[idx...] += val
            end
        end
    end
    return out
end

"""Quantum-dimension-weighted Frobenius norm `sqrt(∑_c (2c+1) ||M^{(c)}||_F^2)`."""
function LinearAlgebra.norm(t::SU2Tensor{T}) where {T}
    acc = 0.0
    for bm in t.blocks
        M = block_matrix(t, bm)
        s = sum(abs2, M)
        acc += Float64(dim(bm.coupled)) * Float64(s)
    end
    return sqrt(acc)
end

"""Sesquilinear SU(2) inner product `⟨A, B⟩ = ∑_c (2c+1) tr(M_A^† M_B)` (conjugate-linear in `A`)."""
function LinearAlgebra.dot(A::SU2Tensor{TA}, B::SU2Tensor{TB}) where {TA, TB}
    (A.codomain == B.codomain && A.domain == B.domain) ||
        throw(DimensionMismatch("dot requires identical codomain and domain spaces"))
    acc = zero(promote_type(TA, TB))
    for bmA in A.blocks
        idxB = get(B.block_index, (bmA.f_cod, bmA.f_dom), 0)
        idxB == 0 && continue
        MA = block_matrix(A, bmA)
        MB = block_matrix(B, idxB)
        acc += dim(bmA.coupled) * dot(MA, MB)
    end
    return acc
end

"""`conj(T)`: conjugates entries of `M^{(c)}` without swapping codomain/domain (matches `conj(to_dense(T))`)."""
function Base.conj(t::SU2Tensor{T}) where {T}
    out = SU2Tensor{T}(copy(t.codomain), copy(t.domain); req_align=t.req_align, zero_init=true)
    for (i, bm) in enumerate(t.blocks)
        block_matrix(out, i) .= conj.(block_matrix(t, bm))
    end
    return out
end

"""`adjoint(T)` (`T'`): swaps codomain ↔ domain, preserves `isdual`, sets `M_{T'}(f2, f1) = M_T(f1, f2)'`."""
function Base.adjoint(t::SU2Tensor{T}) where {T}
    out = SU2Tensor{T}(copy(t.domain), copy(t.codomain); req_align=t.req_align, zero_init=true)
    for bm in t.blocks
        idx_out = out.block_index[(bm.f_dom, bm.f_cod)]
        block_matrix(out, idx_out) .= adjoint(block_matrix(t, bm))
    end
    return out
end

"""`transpose(T)`: swaps codomain ↔ domain without complex conjugation (matches `transpose(to_dense(T))`)."""
Base.transpose(t::SU2Tensor) = conj(adjoint(t))

"""
    permute_and_bend(t::SU2Tensor{T}, p_cod::Vector{Int}, p_dom::Vector{Int}) -> SU2Tensor{T}

Pure-algebraic F/R/B permutation and codomain/domain bipartition.
Guarantees `to_dense(permute_and_bend(t, p_cod, p_dom)) ≈ permutedims(to_dense(t), [p_cod..., p_dom...])`.
"""
function permute_and_bend(t::SU2Tensor{T}, p_cod::Vector{Int}, p_dom::Vector{Int}) where {T}
    N1, N2 = ncod(t), ndom(t)
    N = N1 + N2
    all_spaces = vcat(t.codomain, t.domain)
    perm = vcat(p_cod, p_dom)
    sort(perm) == collect(1:N) || throw(ArgumentError("p_cod ∪ p_dom must be a permutation of 1:$N"))

    # Determine output spaces (flipping `isdual` whenever a leg crosses codomain ↔ domain)
    new_cod = SU2Space[]
    for id in p_cod
        V = all_spaces[id]
        crossed = id > N1
        push!(new_cod, crossed ? dual(V) : V)
    end
    new_dom = SU2Space[]
    for id in p_dom
        V = all_spaces[id]
        crossed = id <= N1
        push!(new_dom, crossed ? dual(V) : V)
    end

    out = SU2Tensor{T}(new_cod, new_dom; req_align=t.req_align, zero_init=true)
    isempty(t.blocks) && return out

    cod_duals = [V.isdual for V in t.codomain]
    dom_duals = [V.isdual for V in t.domain]

    for bm in t.blocks
        terms, _, _ = recouple_tree_pair(bm.f_cod, bm.f_dom, cod_duals, dom_duals, p_cod, p_dom)
        M_src = block_tensor(t, bm)
        M_perm = N == 0 ? M_src : permutedims(M_src, perm)
        for ((f1_new, f2_new), w) in terms
            idx_out = get(out.block_index, (f1_new, f2_new), 0)
            idx_out == 0 && continue
            M_dst = block_tensor(out, out.blocks[idx_out])
            M_dst .+= T(w) .* M_perm
        end
    end
    return out
end

"""Full trace `tr(T) = ∑_c (2c+1) tr(M^{(c)})` for square `T: V ← V`."""
function LinearAlgebra.tr(t::SU2Tensor{T}) where {T}
    t.codomain == t.domain || throw(DimensionMismatch("tr requires codomain == domain"))
    acc = zero(T)
    for bm in t.blocks
        bm.f_cod == bm.f_dom || continue
        M = block_matrix(t, bm)
        acc += dim(bm.coupled) * tr(M)
    end
    return acc
end

"""
    partial_trace(t::SU2Tensor{T}, cod_leg::Int, dom_leg::Int) -> SU2Tensor{T}

Exact SU(2) partial trace over matching `(cod_leg, dom_leg)` pair (same space & `isdual`),
using pure-algebraic permutation + `d_c / d_a` quantum-dimension ratio.
"""
function partial_trace(t::SU2Tensor{T}, cod_leg::Int, dom_leg::Int) where {T}
    N1, N2 = ncod(t), ndom(t)
    1 <= cod_leg <= N1 || throw(BoundsError("cod_leg $cod_leg out of 1:$N1"))
    1 <= dom_leg <= N2 || throw(BoundsError("dom_leg $dom_leg out of 1:$N2"))
    t.codomain[cod_leg] == t.domain[dom_leg] ||
        throw(DimensionMismatch("partial_trace requires identical traced space and isdual"))

    # Move traced legs to rightmost codomain and rightmost domain positions
    p_cod = vcat([k for k in 1:N1 if k != cod_leg], [cod_leg])
    p_dom = vcat([N1 + k for k in 1:N2 if k != dom_leg], [N1 + dom_leg])
    t_ord = permute_and_bend(t, p_cod, p_dom)

    new_cod = t_ord.codomain[1:(N1 - 1)]
    new_dom = t_ord.domain[1:(N2 - 1)]
    out = SU2Tensor{T}(new_cod, new_dom; req_align=t.req_align, zero_init=true)

    for bm in t_ord.blocks
        f1, f2 = bm.f_cod, bm.f_dom
        # Traced legs must have identical irrep b, and remaining subtrees must couple to same a!
        b1 = f1.uncoupled[end]
        b2 = f2.uncoupled[end]
        b1 == b2 || continue

        a1 = N1 == 1 ? unit(SU2Irrep) : (N1 == 2 ? f1.uncoupled[1] : f1.inner[N1 - 2])
        a2 = N2 == 1 ? unit(SU2Irrep) : (N2 == 2 ? f2.uncoupled[1] : f2.inner[N2 - 2])
        a1 == a2 || continue

        f1_sub = if N1 == 1
            FusionTree(SU2Irrep[], unit(SU2Irrep), SU2Irrep[])
        elseif N1 == 2
            FusionTree([a1], a1, SU2Irrep[])
        else
            FusionTree(f1.uncoupled[1:(N1 - 1)], a1, f1.inner[1:(N1 - 3)])
        end
        f2_sub = if N2 == 1
            FusionTree(SU2Irrep[], unit(SU2Irrep), SU2Irrep[])
        elseif N2 == 2
            FusionTree([a2], a2, SU2Irrep[])
        else
            FusionTree(f2.uncoupled[1:(N2 - 1)], a2, f2.inner[1:(N2 - 3)])
        end

        idx_out = get(out.block_index, (f1_sub, f2_sub), 0)
        idx_out == 0 && continue

        # Weight = d_c / d_a
        w = Float64(dim(bm.coupled)) / Float64(dim(a1))
        M_src = block_tensor(t_ord, bm)
        M_dst = block_tensor(out, out.blocks[idx_out])
        m_b = bm.cod_dims[end]
        d_cod_sub = N1 == 1 ? 1 : prod(bm.cod_dims[1:(N1 - 1)])
        d_dom_sub = N2 == 1 ? 1 : prod(bm.dom_dims[1:(N2 - 1)])

        # Trace over last codomain axis (size m_b) and last domain axis (size m_b)
        src4 = reshape(M_src, d_cod_sub, m_b, d_dom_sub, m_b)
        dst2 = reshape(M_dst, d_cod_sub, d_dom_sub)
        for ib in 1:m_b
            dst2 .+= T(w) .* view(src4, :, ib, :, ib)
        end
    end
    return out
end

# ------------------------------------------------------------------------------
# CPU Reference (2c+1)-Weighted SU(2) SVD & Truncation
# ------------------------------------------------------------------------------

struct SU2SVDResult{T<:Number, R<:Real}
    U::SU2Tensor{T}
    S_sectors::Vector{Pair{SU2Irrep, Vector{R}}}
    S_tensor::SU2Tensor{T}
    Vt::SU2Tensor{T}
    discarded_weight::Float64
    entanglement_entropy::Float64
    kept_dense_dim::Int
end

"""
    su2_svd(t::SU2Tensor{T}; maxdim::Union{Int,Nothing}=nothing, cutoff::Float64=0.0,
            keep_at_least_one_multiplet::Bool=false) -> SU2SVDResult

CPU reference `(2c+1)`-weighted SU(2) SVD over coupled sectors `c`.
- Never splits multiplets: every singular value `σ_{c,k}` carries weight `d_c = 2c+1`.
- Deterministic tie-breaking by `(σ descending, two_j ascending, local_idx ascending)`.
- Explicit `maxdim < d_c` policy: skips sectors whose `d_c` exceeds remaining budget unless
  `keep_at_least_one_multiplet=true` forces keeping the single largest-weight multiplet.
"""
function su2_svd(
    t::SU2Tensor{T};
    maxdim::Union{Int, Nothing}=nothing,
    cutoff::Float64=0.0,
    keep_at_least_one_multiplet::Bool=false
) where {T<:Number}
    R = real(T)
    # Group blocks by coupled sector c into dense fused sector matrices M^{(c)}
    sectors = sort!(unique([bm.coupled for bm in t.blocks]))
    sector_svds = Dict{SU2Irrep, Tuple{Matrix{T}, Vector{R}, Matrix{T}, Vector{FusionTree}, Vector{FusionTree}, Vector{Int}, Vector{Int}}}()

    # Track all (σ, d_c, two_j, local_k) candidates for deterministic global truncation
    candidates = Tuple{Float64, Int, Int, Int}[] # (σ, d_c, two_j, k)

    for c in sectors
        fcods = all_fusion_trees(t.codomain, c)
        fdoms = all_fusion_trees(t.domain, c)
        row_sizes = [isempty(t.codomain) ? 1 : prod(multiplicity(t.codomain[i], f.uncoupled[i]) for i in 1:ncod(t)) for f in fcods]
        col_sizes = [isempty(t.domain) ? 1 : prod(multiplicity(t.domain[i], f.uncoupled[i]) for i in 1:ndom(t)) for f in fdoms]
        D_cod, D_dom = sum(row_sizes), sum(col_sizes)
        (D_cod == 0 || D_dom == 0) && continue

        M_c = zeros(T, D_cod, D_dom)
        r_off = 0
        for (ri, f1) in enumerate(fcods)
            rs = row_sizes[ri]
            c_off = 0
            for (ci, f2) in enumerate(fdoms)
                cs = col_sizes[ci]
                idx = get(t.block_index, (f1, f2), 0)
                if idx != 0
                    M_c[(r_off + 1):(r_off + rs), (c_off + 1):(c_off + cs)] .= block_matrix(t, idx)
                end
                c_off += cs
            end
            r_off += rs
        end

        F = svd(M_c)
        sector_svds[c] = (F.U, Vector{R}(F.S), Matrix{T}(F.Vt), fcods, fdoms, row_sizes, col_sizes)
        dc = dim(c)
        for (k, σ) in enumerate(F.S)
            push!(candidates, (Float64(σ), dc, c.two_j, k))
        end
    end

    # Deterministic sort: largest σ first, then smallest two_j, then smallest k
    sort!(candidates; by=x -> (-x[1], x[3], x[4]))

    total_norm_sq = sum((Float64(dc) * σ^2 for (σ, dc, _, _) in candidates); init=0.0)

    # Decide kept (two_j, k) pairs respecting cutoff and maxdim without splitting multiplets
    kept_set = Set{Tuple{Int, Int}}()
    kept_dense = 0
    discarded_sq = 0.0

    # First apply cutoff (relative to total_norm_sq if > 0)
    # Accumulate smallest weights from tail if cutoff > 0
    cutoff_drop = Set{Tuple{Int, Int}}()
    if cutoff > 0.0 && total_norm_sq > 0.0
        tail_acc = 0.0
        for (σ, dc, tj, k) in reverse(candidates)
            w_sq = Float64(dc) * σ^2
            if (tail_acc + w_sq) / total_norm_sq <= cutoff
                tail_acc += w_sq
                push!(cutoff_drop, (tj, k))
            else
                break
            end
        end
    end

    for (σ, dc, tj, k) in candidates
        if (tj, k) in cutoff_drop
            discarded_sq += Float64(dc) * σ^2
            continue
        end
        if maxdim === nothing || kept_dense + dc <= maxdim
            push!(kept_set, (tj, k))
            kept_dense += dc
        elseif keep_at_least_one_multiplet && isempty(kept_set)
            push!(kept_set, (tj, k))
            kept_dense += dc
        else
            discarded_sq += Float64(dc) * σ^2
        end
    end

    # Build bond space V_bond and construct U, S_tensor, Vt
    bond_pairs = Pair{SU2Irrep, Int}[]
    kept_s_sectors = Pair{SU2Irrep, Vector{R}}[]
    kept_indices = Dict{SU2Irrep, Vector{Int}}()

    for c in sectors
        haskey(sector_svds, c) || continue
        (_, S_c, _, _, _, _, _) = sector_svds[c]
        ks = [k for k in 1:length(S_c) if (c.two_j, k) in kept_set]
        if !isempty(ks)
            push!(bond_pairs, c => length(ks))
            push!(kept_s_sectors, c => S_c[ks])
            kept_indices[c] = ks
        end
    end

    V_bond = SU2Space(bond_pairs; isdual=false)
    U_t = SU2Tensor{T}(copy(t.codomain), [V_bond]; req_align=t.req_align, zero_init=true)
    S_t = SU2Tensor{T}([V_bond], [V_bond]; req_align=t.req_align, zero_init=true)
    Vt_t = SU2Tensor{T}([V_bond], copy(t.domain); req_align=t.req_align, zero_init=true)

    for (c, ks) in kept_indices
        (Uc, Sc, Vtc, fcods, fdoms, row_sizes, col_sizes) = sector_svds[c]
        f_bond = FusionTree([c], c, SU2Irrep[])

        # Fill U_t
        r_off = 0
        for (ri, f1) in enumerate(fcods)
            rs = row_sizes[ri]
            idx_u = U_t.block_index[(f1, f_bond)]
            block_matrix(U_t, idx_u) .= Uc[(r_off + 1):(r_off + rs), ks]
            r_off += rs
        end

        # Fill S_t
        idx_s = S_t.block_index[(f_bond, f_bond)]
        Ms = block_matrix(S_t, idx_s)
        for (i, k) in enumerate(ks)
            Ms[i, i] = T(Sc[k])
        end

        # Fill Vt_t
        c_off = 0
        for (ci, f2) in enumerate(fdoms)
            cs = col_sizes[ci]
            idx_vt = Vt_t.block_index[(f_bond, f2)]
            block_matrix(Vt_t, idx_vt) .= Vtc[ks, (c_off + 1):(c_off + cs)]
            c_off += cs
        end
    end

    # Entanglement entropy S_EE = -∑ d_c * p_{c,k} * ln(p_{c,k}) over kept states normalized to 1
    kept_norm_sq = sum((Float64(dim(c)) * sum(abs2, svec) for (c, svec) in kept_s_sectors); init=0.0)
    S_ee = 0.0
    if kept_norm_sq > 0.0
        for (c, svec) in kept_s_sectors
            dc = Float64(dim(c))
            for σ in svec
                p = Float64(σ)^2 / kept_norm_sq
                if p > 0.0
                    S_ee -= dc * p * log(p)
                end
            end
        end
    end

    return SU2SVDResult{T, R}(U_t, kept_s_sectors, S_t, Vt_t, discarded_sq, S_ee, kept_dense)
end
