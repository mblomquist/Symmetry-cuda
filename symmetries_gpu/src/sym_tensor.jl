# Generic multi-symmetry fusion trees, physically 128B-aligned SymTensor storage,
# exact dense CG expansion (including fermionic super-spaces & non-self-dual irreps),
# pure-algebraic F/R/A/B permute/bend/trace operations (supporting UniqueFusion,
# SimpleFusion, GenericFusion, Bosonic, Fermionic, and Anyonic categories),
# and quantum-dimension-weighted SVD.

# ------------------------------------------------------------------------------
# Space Helpers (canonical isdual semantics matching TensorKit.jl & PoCSU2GPU)
# ------------------------------------------------------------------------------

"""
    sym_tree_sector(V::SymSpace{S}, s::S) -> S

Effective irrep carried in a fusion tree for stored space sector `s ∈ V.sectors`:
- `V.isdual == false`: `s`
- `V.isdual == true`:  `sector_dual(s)`
"""
@inline sym_tree_sector(V::SymSpace{S}, s::S) where {S<:AbstractSector} =
    V.isdual ? sector_dual(s) : s

"""
    sym_space_sector(V::SymSpace{S}, u::S) -> S

Stored sector `s ∈ V.sectors` corresponding to fusion-tree uncoupled irrep `u`.
Exact involution inverse of `sym_tree_sector`.
"""
@inline sym_space_sector(V::SymSpace{S}, u::S) where {S<:AbstractSector} =
    V.isdual ? sector_dual(u) : u

"""Multiplicity in `V` corresponding to fusion-tree uncoupled irrep `u`."""
@inline sym_tree_mult(V::SymSpace{S}, u::S) where {S<:AbstractSector} =
    sym_mult(V, sym_space_sector(V, u))

"""Dense index range `(offset+1):(offset + round(Int, sector_dim(s)) * m_s)` for stored sector `target` in `V`."""
function sym_sector_dense_range(V::SymSpace{S}, target::S) where {S<:AbstractSector}
    off = 0
    for (s, m) in V.sectors
        len = round(Int, sector_dim(s)) * m
        if s == target
            return (off + 1):(off + len)
        end
        off += len
    end
    return 1:0
end

# ------------------------------------------------------------------------------
# Outer-Multiplicity-Aware GenericFusionTree{S<:AbstractSector}
# ------------------------------------------------------------------------------

"""
    GenericFusionTree{S<:AbstractSector}(uncoupled, coupled, inner, vertices)

Left-associated fusion tree of arbitrary rank `N = length(uncoupled) >= 0` parameterized
over any `S <: AbstractSector`:
- `N == 0`: `coupled == sector_unit(S)`, `inner == S[]`, `vertices == Int[]`
- `N == 1`: `coupled == uncoupled[1]`, `inner == S[]`, `vertices == Int[]`
- `N == 2`: `inner == S[]`, `length(vertices) == 1` with `1 <= vertices[1] <= N^{coupled}_{u1, u2}`
- `N >= 3`: `length(inner) == N - 2`, `length(vertices) == N - 1`, fusing
  `(((u1, u2) -> inner[1]; v1), u3) -> inner[2]; v2 ... -> coupled; v_{N-1}`.

For `UniqueFusion` and `SimpleFusion`, all vertex labels equal `1`; for `GenericFusion`
(e.g. SU(3) `8 ⊗ 8 -> 8`), vertex labels range over `1:sector_Nsymbol(a, b, c)`.
"""
struct GenericFusionTree{S<:AbstractSector}
    uncoupled::Vector{S}
    coupled::S
    inner::Vector{S}
    vertices::Vector{Int}

    function GenericFusionTree{S}(
        uncoupled::Vector{S}, coupled::S, inner::Vector{S}, vertices::Vector{Int}
    ) where {S<:AbstractSector}
        N = length(uncoupled)
        if N == 0
            coupled == sector_unit(S) ||
                throw(ArgumentError("Rank-0 GenericFusionTree must couple to $(sector_unit(S)), got $coupled"))
            isempty(inner) || throw(ArgumentError("Rank-0 GenericFusionTree must have empty inner"))
            isempty(vertices) || throw(ArgumentError("Rank-0 GenericFusionTree must have empty vertices"))
        elseif N == 1
            coupled == uncoupled[1] ||
                throw(ArgumentError("Rank-1 GenericFusionTree coupled $coupled != uncoupled[1] $(uncoupled[1])"))
            isempty(inner) || throw(ArgumentError("Rank-1 GenericFusionTree must have empty inner"))
            isempty(vertices) || throw(ArgumentError("Rank-1 GenericFusionTree must have empty vertices"))
        elseif N == 2
            isempty(inner) || throw(ArgumentError("Rank-2 GenericFusionTree must have empty inner"))
            length(vertices) == 1 || throw(ArgumentError("Rank-2 GenericFusionTree requires 1 vertex label"))
            Nmult = sector_Nsymbol(uncoupled[1], uncoupled[2], coupled)
            (1 <= vertices[1] <= Nmult) ||
                throw(ArgumentError("Invalid vertex $(vertices[1]) for ($(uncoupled[1]), $(uncoupled[2])) -> $coupled (N=$Nmult)"))
        else
            length(inner) == N - 2 ||
                throw(ArgumentError("Rank-$N GenericFusionTree requires $(N - 2) inner irreps, got $(length(inner))"))
            length(vertices) == N - 1 ||
                throw(ArgumentError("Rank-$N GenericFusionTree requires $(N - 1) vertex labels, got $(length(vertices))"))
            N1 = sector_Nsymbol(uncoupled[1], uncoupled[2], inner[1])
            (1 <= vertices[1] <= N1) ||
                throw(ArgumentError("Invalid vertex[1]=$(vertices[1]) for ($(uncoupled[1]), $(uncoupled[2])) -> $(inner[1]) (N=$N1)"))
            for k in 2:(N - 2)
                Nk = sector_Nsymbol(inner[k - 1], uncoupled[k + 1], inner[k])
                (1 <= vertices[k] <= Nk) ||
                    throw(ArgumentError("Invalid vertex[$k]=$(vertices[k]) for ($(inner[k - 1]), $(uncoupled[k + 1])) -> $(inner[k]) (N=$Nk)"))
            end
            Ntop = sector_Nsymbol(inner[end], uncoupled[end], coupled)
            (1 <= vertices[end] <= Ntop) ||
                throw(ArgumentError("Invalid top vertex=$(vertices[end]) for ($(inner[end]), $(uncoupled[end])) -> $coupled (N=$Ntop)"))
        end
        return new{S}(uncoupled, coupled, inner, vertices)
    end
end

GenericFusionTree(uncoupled::Vector{S}, coupled::S, inner::Vector{S}, vertices::Vector{Int}) where {S<:AbstractSector} =
    GenericFusionTree{S}(uncoupled, coupled, inner, vertices)

GenericFusionTree(uncoupled::Vector{S}, coupled::S, inner::Vector{S}) where {S<:AbstractSector} =
    GenericFusionTree{S}(uncoupled, coupled, inner, ones(Int, max(0, length(uncoupled) - 1)))

Base.:(==)(a::GenericFusionTree{S}, b::GenericFusionTree{S}) where {S} =
    a.coupled == b.coupled && a.uncoupled == b.uncoupled && a.inner == b.inner && a.vertices == b.vertices
Base.hash(a::GenericFusionTree, h::UInt) =
    hash(a.vertices, hash(a.inner, hash(a.uncoupled, hash(a.coupled, h))))
Base.length(f::GenericFusionTree) = length(f.uncoupled)

function Base.isless(a::GenericFusionTree{S}, b::GenericFusionTree{S}) where {S}
    a.coupled != b.coupled && return isless(a.coupled, b.coupled)
    a.uncoupled != b.uncoupled && return isless(a.uncoupled, b.uncoupled)
    a.inner != b.inner && return isless(a.inner, b.inner)
    return isless(a.vertices, b.vertices)
end

"""Enumerate all valid left-associated `GenericFusionTree{S}`s for `spaces` coupling to `c`."""
function all_sym_trees(spaces::Vector{SymSpace{S}}, c::S) where {S<:AbstractSector}
    N = length(spaces)
    out = GenericFusionTree{S}[]
    if N == 0
        c == sector_unit(S) && push!(out, GenericFusionTree{S}(S[], c, S[], Int[]))
        return out
    elseif N == 1
        sym_tree_mult(spaces[1], c) > 0 && push!(out, GenericFusionTree{S}(S[c], c, S[], Int[]))
        return out
    elseif N == 2
        for (s1, _) in spaces[1].sectors, (s2, _) in spaces[2].sectors
            u1 = sym_tree_sector(spaces[1], s1)
            u2 = sym_tree_sector(spaces[2], s2)
            Nmult = sector_Nsymbol(u1, u2, c)
            for v in 1:Nmult
                push!(out, GenericFusionTree{S}(S[u1, u2], c, S[], Int[v]))
            end
        end
        return sort!(out)
    else
        prefix_spaces = spaces[1:(N - 1)]
        for (sN, _) in spaces[N].sectors
            uN = sym_tree_sector(spaces[N], sN)
            # Non-self-dual safe selection rule: N^c_{e, uN} > 0 <=> e ∈ c ⊗ dual(uN)
            for e in sector_fusion(c, sector_dual(uN))
                Nmult = sector_Nsymbol(e, uN, c)
                Nmult > 0 || continue
                for fprev in all_sym_trees(prefix_spaces, e)
                    new_u = vcat(fprev.uncoupled, S[uN])
                    new_in = N == 3 ? S[e] : vcat(fprev.inner, S[e])
                    for v in 1:Nmult
                        new_v = vcat(fprev.vertices, Int[v])
                        push!(out, GenericFusionTree{S}(new_u, c, new_in, new_v))
                    end
                end
            end
        end
        return sort!(out)
    end
end

"""All possible coupled sectors `c` reachable by `spaces`."""
function sym_reachable_sectors(spaces::Vector{SymSpace{S}}) where {S<:AbstractSector}
    N = length(spaces)
    N == 0 && return S[sector_unit(S)]
    cur = Set{S}(sym_tree_sector(spaces[1], s) for (s, _) in spaces[1].sectors)
    for k in 2:N
        nxt = Set{S}()
        for a in cur, (sb, _) in spaces[k].sectors
            b = sym_tree_sector(spaces[k], sb)
            for c in sector_fusion(a, b)
                sector_Nsymbol(a, b, c) > 0 && push!(nxt, c)
            end
        end
        cur = nxt
    end
    return sort!(collect(cur))
end

# ------------------------------------------------------------------------------
# Dense Clebsch-Gordan Fusion Tree Tensor (when has_dense_cg(S) == true)
# ------------------------------------------------------------------------------

"""
    sym_tree_cg(f::GenericFusionTree{S}, isduals::Vector{Bool}) -> Array

Dense Clebsch-Gordan tree tensor `C̃(f; c, m)` of shape `(d(u1), ..., d(uN), d(c))`.
For each leg `k` with `isduals[k] == true`, contracts `conj.(sector_z_metric(sector_dual(u_k)))`
mapping the tree irrep `u_k = dual(s_k)` onto the dense basis of stored sector `s_k`
(matching `TensorKit.jl`'s `fusiontensor(::FusionTree)` exactly).
"""
function sym_tree_cg(f::GenericFusionTree{S}, isduals::Vector{Bool}) where {S<:AbstractSector}
    has_dense_cg(S) ||
        throw(ArgumentError("Sector $S does not have a dense CG expansion (has_dense_cg($S) == false)"))
    N = length(f)
    length(isduals) == N || throw(ArgumentError("isduals length mismatch: got $(length(isduals)), expected $N"))
    T0 = symbol_eltype(S)
    if N == 0
        return ones(T0, 1)
    elseif N == 1
        u = f.uncoupled[1]
        d = round(Int, sector_dim(u))
        if isduals[1]
            return Matrix(conj.(sector_z_metric(sector_dual(u))))
        else
            return Matrix{T0}(I, d, d)
        end
    end

    # Build raw left-associated CG tensor of shape (d1, ..., dN, dc)
    c1 = N == 2 ? f.coupled : f.inner[1]
    C1_4 = sector_cg_tensor(f.uncoupled[1], f.uncoupled[2], c1)
    cur = Array(view(C1_4, :, :, :, f.vertices[1]))
    for k in 3:N
        e_prev = f.inner[k - 2]
        e_next = k == N ? f.coupled : f.inner[k - 1]
        C_step_4 = sector_cg_tensor(e_prev, f.uncoupled[k], e_next)
        C_step = view(C_step_4, :, :, :, f.vertices[k - 1])
        sz = size(cur)
        lead = prod(sz[1:(end - 1)])
        d_uk = round(Int, sector_dim(f.uncoupled[k]))
        d_enext = round(Int, sector_dim(e_next))
        cur_mat = reshape(cur, lead, sz[end])
        step_mat = reshape(C_step, sz[end], d_uk * d_enext)
        prod_mat = cur_mat * step_mat
        cur = reshape(prod_mat, sz[1:(end - 1)]..., d_uk, d_enext)
    end

    # Apply conj.(Z^{(s_k)}) where s_k = sector_dual(u_k) on every dualized leg k
    for k in 1:N
        if isduals[k]
            Z = conj.(sector_z_metric(sector_dual(f.uncoupled[k])))
            Tcur = promote_type(eltype(cur), eltype(Z))
            sz = size(cur)
            pre = k == 1 ? 1 : prod(sz[1:(k - 1)])
            dk = sz[k]
            post = prod(sz[(k + 1):end])
            cur3 = reshape(cur, pre, dk, post)
            out3 = Array{Tcur, 3}(undef, pre, dk, post)
            for p in 1:post, i in 1:pre
                for r in 1:dk
                    s = zero(Tcur)
                    for c_idx in 1:dk
                        s += Tcur(Z[r, c_idx]) * Tcur(cur3[i, c_idx, p])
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
# Pure-Algebraic Elementary Fusion-Tree Moves (ALL Fusion & Braiding Styles)
# ------------------------------------------------------------------------------

"""
    sym_swap_adjacent(f::GenericFusionTree{S}, k::Int; inv::Bool=false)
        -> Vector{Tuple{GenericFusionTree{S}, symbol_eltype(S)}}

Pure-algebraic elementary braid (Artin generator) swapping adjacent positions `(k, k+1)`
in left-associated `GenericFusionTree{S}` `f`.
- `UniqueFusion` / `SimpleFusion`: `R` at `k == 1`; `F * R * F^†` at `k >= 2`.
- `GenericFusion`: contracts outer-multiplicity vertex indices `(μ₁, μ₂) -> (ν₁, ν₂)`
  using rank-4 `sector_Fsymbol` and matrix `sector_Rsymbol`.
- `inv == false`: over-braid (`R^{b,c}`); `inv == true`: inverse under-braid (`(R^{c,b})^†`).
  For `Bosonic` and `Fermionic` (`R^{ab} R^{ba} = I`), `inv` has no effect.
"""
function sym_swap_adjacent(
    f::GenericFusionTree{S}, k::Int; inv::Bool=false
) where {S<:AbstractSector}
    N = length(f)
    1 <= k <= N - 1 || throw(ArgumentError("Invalid swap index $k for rank-$N tree"))
    WT = symbol_eltype(S)
    res = Tuple{GenericFusionTree{S}, WT}[]
    fstyle = fusion_style(S)

    if k == 1
        u1, u2 = f.uncoupled[1], f.uncoupled[2]
        d = N == 2 ? f.coupled : f.inner[1]
        new_u = copy(f.uncoupled)
        new_u[1], new_u[2] = u2, u1
        if fstyle isa GenericFusion
            Rmat = inv ? adjoint(sector_Rsymbol(u2, u1, d)) : sector_Rsymbol(u1, u2, d)
            μ = f.vertices[1]
            for ν in axes(Rmat, 2)
                w = WT(Rmat[μ, ν])
                abs(w) > 1e-15 || continue
                new_v = copy(f.vertices)
                new_v[1] = ν
                push!(res, (GenericFusionTree{S}(new_u, f.coupled, copy(f.inner), new_v), w))
            end
        else
            w = WT(inv ? conj(sector_Rsymbol(u2, u1, d)) : sector_Rsymbol(u1, u2, d))
            if abs(w) > 1e-15
                push!(res, (GenericFusionTree{S}(new_u, f.coupled, copy(f.inner), copy(f.vertices)), w))
            end
        end
        return res
    end

    # k >= 2: |((a, b)_{e, μ}, c)_{d, ν}⟩ -> ∑ |((a, c)_{ep, μ'}, b)_{d, ν'}⟩ via F * R * F^†
    a = k == 2 ? f.uncoupled[1] : f.inner[k - 2]
    b = f.uncoupled[k]
    c = f.uncoupled[k + 1]
    e = f.inner[k - 1]
    d = k + 1 == N ? f.coupled : f.inner[k]

    if fstyle isa GenericFusion
        μ = f.vertices[k - 1]
        ν = f.vertices[k]
        # Precompute M_f[ρ', σ] = sum_ρ R_eff[ρ, ρ'] * F1[μ, ν, ρ, σ]
        intermediates = Tuple{S, Matrix{WT}}[]
        for fl in sector_fusion(b, c)
            sector_Nsymbol(a, fl, d) > 0 || continue
            F1 = sector_Fsymbol(a, b, c, d, e, fl) # (N^e_{ab}, N^d_{ec}, N^{fl}_{bc}, N^d_{a,fl})
            Rmat = inv ? adjoint(sector_Rsymbol(c, b, fl)) : sector_Rsymbol(b, c, fl) # (N^{fl}_{bc}, N^{fl}_{cb})
            F1_slice = view(F1, μ, ν, :, :)
            M_f = Matrix{WT}(transpose(Rmat) * F1_slice) # (N^{fl}_{cb}, N^d_{a,fl})
            push!(intermediates, (fl, M_f))
        end

        for ep in sector_fusion(a, c)
            N_ep = sector_Nsymbol(a, c, ep)
            N_d = sector_Nsymbol(ep, b, d)
            (N_ep > 0 && N_d > 0) || continue
            W = zeros(WT, N_ep, N_d)
            for (fl, M_f) in intermediates
                F2 = sector_Fsymbol(a, c, b, d, ep, fl) # (N^{ep}_{ac}, N^d_{ep,b}, N^{fl}_{cb}, N^d_{a,fl})
                for σ in axes(M_f, 2), ρp in axes(M_f, 1)
                    mval = M_f[ρp, σ]
                    iszero(mval) && continue
                    for νp in 1:N_d, μp in 1:N_ep
                        W[μp, νp] += mval * conj(WT(F2[μp, νp, ρp, σ]))
                    end
                end
            end
            for νp in 1:N_d, μp in 1:N_ep
                w = W[μp, νp]
                abs(w) > 1e-15 || continue
                new_u = copy(f.uncoupled)
                new_u[k], new_u[k + 1] = c, b
                new_in = copy(f.inner)
                new_in[k - 1] = ep
                new_v = copy(f.vertices)
                new_v[k - 1] = μp
                new_v[k] = νp
                push!(res, (GenericFusionTree{S}(new_u, f.coupled, new_in, new_v), w))
            end
        end
    else
        # UniqueFusion or SimpleFusion (scalar F and R)
        for ep in sector_fusion(a, c)
            sector_Nsymbol(ep, b, d) > 0 || continue
            w = zero(WT)
            for fl in sector_fusion(b, c)
                sector_Nsymbol(a, fl, d) > 0 || continue
                r_val = inv ? conj(sector_Rsymbol(c, b, fl)) : sector_Rsymbol(b, c, fl)
                w += WT(sector_Fsymbol(a, b, c, d, e, fl) * r_val * conj(sector_Fsymbol(a, c, b, d, ep, fl)))
            end
            if abs(w) > 1e-15
                new_u = copy(f.uncoupled)
                new_u[k], new_u[k + 1] = c, b
                new_in = copy(f.inner)
                new_in[k - 1] = ep
                push!(res, (GenericFusionTree{S}(new_u, f.coupled, new_in, copy(f.vertices)), w))
            end
        end
    end
    return res
end

"""
    sym_bend_right_cod_to_dom(f1::GenericFusionTree{S}, f2::GenericFusionTree{S}, d_b::Bool)
        -> Vector{Tuple{GenericFusionTree{S}, GenericFusionTree{S}, symbol_eltype(S)}}

Planar right-bend of rightmost codomain leg `b` (with space `isdual = d_b`) from `f1`
to the rightmost position of `f2` (flipping `isdual -> !d_b` and tree irrep `b -> dual(b)`).
Matches `TensorKit.jl`'s `bendright` for all fusion/braiding styles, including non-self-dual
and outer-multiplicity (`GenericFusion`) sectors.
"""
function sym_bend_right_cod_to_dom(
    f1::GenericFusionTree{S}, f2::GenericFusionTree{S}, d_b::Bool
) where {S<:AbstractSector}
    N1, N2 = length(f1), length(f2)
    N1 >= 1 || throw(ArgumentError("Cannot bend from rank-0 codomain"))
    WT = symbol_eltype(S)
    b = f1.uncoupled[N1]
    b_bar = sector_dual(b)
    c = f1.coupled
    a = N1 == 1 ? sector_unit(S) : (N1 == 2 ? f1.uncoupled[1] : f1.inner[N1 - 2])

    f1_new = if N1 == 1
        GenericFusionTree{S}(S[], sector_unit(S), S[], Int[])
    elseif N1 == 2
        GenericFusionTree{S}(S[a], a, S[], Int[])
    else
        GenericFusionTree{S}(f1.uncoupled[1:(N1 - 1)], a, f1.inner[1:(N1 - 3)], f1.vertices[1:(N1 - 2)])
    end

    u2_new = vcat(f2.uncoupled, S[b_bar])
    in2_new = N2 <= 1 ? S[] : vcat(f2.inner, S[c])

    coeff0 = WT(sqrt(sector_dim(c) / sector_dim(a)))
    if d_b
        coeff0 *= WT(conj(sector_fs_phase(b_bar)))
    end

    res = Tuple{GenericFusionTree{S}, GenericFusionTree{S}, WT}[]
    if fusion_style(S) isa GenericFusion
        Bmat = sector_Bsymbol(a, b, c)
        μ = N1 > 1 ? f1.vertices[end] : 1
        for ν in axes(Bmat, 2)
            w = coeff0 * WT(Bmat[μ, ν])
            abs(w) > 1e-15 || continue
            v2_new = N2 == 0 ? Int[] : vcat(f2.vertices, Int[ν])
            f2_new = GenericFusionTree{S}(u2_new, a, in2_new, v2_new)
            push!(res, (f1_new, f2_new, w))
        end
    else
        w = coeff0 * WT(sector_Bsymbol(a, b, c))
        if abs(w) > 1e-15
            v2_new = N2 == 0 ? Int[] : vcat(f2.vertices, Int[1])
            f2_new = GenericFusionTree{S}(u2_new, a, in2_new, v2_new)
            push!(res, (f1_new, f2_new, w))
        end
    end
    return res
end

"""
    sym_unbend_right_dom_to_cod(f1::GenericFusionTree{S}, f2::GenericFusionTree{S}, d_b::Bool)
        -> Vector{Tuple{GenericFusionTree{S}, GenericFusionTree{S}, symbol_eltype(S)}}

Exact algebraic inverse of `sym_bend_right_cod_to_dom` (matching `TensorKit.jl`'s `bendleft`):
moves rightmost domain leg of `f2` (`isdual = d_b`) to rightmost position of `f1` (`!d_b`).
"""
function sym_unbend_right_dom_to_cod(
    f1::GenericFusionTree{S}, f2::GenericFusionTree{S}, d_b::Bool
) where {S<:AbstractSector}
    length(f2) >= 1 || throw(ArgumentError("Cannot unbend from rank-0 domain"))
    raw = sym_bend_right_cod_to_dom(f2, f1, d_b)
    return [(t1_new, t2_new, conj(w)) for (t2_new, t1_new, w) in raw]
end

"""
    sym_bend_left_cod_to_dom_2leg(a::S, b::S, c::S, d_a::Bool)

Exact `sector_Asymbol` left-leg bending factor for splitting vertex `(a, b) -> c` bending
leg `a` (`isdual = d_a`) into domain `b <- (dual(a), c)` (`!d_a`).
Returns a scalar for `UniqueFusion`/`SimpleFusion`, or a matrix for `GenericFusion`.
"""
function sym_bend_left_cod_to_dom_2leg(a::S, b::S, c::S, d_a::Bool) where {S<:AbstractSector}
    WT = symbol_eltype(S)
    coeff0 = WT(sqrt(sector_dim(c) / sector_dim(b))) * (d_a ? WT(sector_fs_phase(a)) : one(WT))
    return coeff0 * sector_Asymbol(a, b, c)
end

"""
    sym_recouple_tree_pair(f1, f2, cod_duals, dom_duals, p_cod, p_dom; levels=nothing, inv_braid=false)

Compute exact pure-algebraic F/R/B recoupling expansion of basis pair `|f1; c⟩⟨f2; c|`
under arbitrary permutation and bipartition `(p_cod, p_dom)` of `1:(N1 + N2)`.
Returns `(Dict{(f1_new, f2_new) => weight}, new_cod_duals, new_dom_duals)`.
"""
function sym_recouple_tree_pair(
    f1::GenericFusionTree{S}, f2::GenericFusionTree{S},
    cod_duals::Vector{Bool}, dom_duals::Vector{Bool},
    p_cod::Vector{Int}, p_dom::Vector{Int};
    levels::Union{Nothing, Vector{Int}}=nothing,
    inv_braid::Bool=false
) where {S<:AbstractSector}
    N1, N2 = length(f1), length(f2)
    N = N1 + N2
    length(p_cod) + length(p_dom) == N || throw(ArgumentError("Invalid permutation length"))
    WT = symbol_eltype(S)
    KType = Tuple{GenericFusionTree{S}, GenericFusionTree{S}}

    cur_cod_ids = collect(1:N1)
    cur_dom_ids = collect((N1 + 1):N)
    cur_cod_duals = copy(cod_duals)
    cur_dom_duals = copy(dom_duals)

    state = Dict{KType, WT}((f1, f2) => one(WT))

    # Step 1: Planar unbend of all domain legs to codomain (rightmost first)
    while !isempty(cur_dom_ids)
        d_b = pop!(cur_dom_duals)
        id_b = pop!(cur_dom_ids)
        push!(cur_cod_duals, !d_b)
        push!(cur_cod_ids, id_b)
        nxt = Dict{KType, WT}()
        for ((t1, t2), w) in state
            for (t1n, t2n, wb) in sym_unbend_right_dom_to_cod(t1, t2, d_b)
                nxt[(t1n, t2n)] = get(nxt, (t1n, t2n), zero(WT)) + w * wb
            end
        end
        state = nxt
    end

    # Step 2: Bubble-sort cur_cod_ids into planar target `[p_cod..., reverse(p_dom)...]`
    target_order = vcat(p_cod, reverse(p_dom))
    for i in 1:N
        pos = findfirst(==(target_order[i]), cur_cod_ids)
        pos === nothing && throw(ArgumentError("Invalid permutation: missing index $(target_order[i])"))
        while pos > i
            k = pos - 1
            id_left, id_right = cur_cod_ids[k], cur_cod_ids[k + 1]
            use_inv = levels === nothing ? inv_braid : (levels[id_left] > levels[id_right])
            cur_cod_ids[k], cur_cod_ids[k + 1] = id_right, id_left
            cur_cod_duals[k], cur_cod_duals[k + 1] = cur_cod_duals[k + 1], cur_cod_duals[k]
            nxt = Dict{KType, WT}()
            for ((t1, t2), w) in state
                for (t1n, ws) in sym_swap_adjacent(t1, k; inv=use_inv)
                    nxt[(t1n, t2)] = get(nxt, (t1n, t2), zero(WT)) + w * ws
                end
            end
            state = nxt
            pos -= 1
        end
    end

    # Step 3: Planar bend of rightmost `length(p_dom)` legs into domain
    for _ in 1:length(p_dom)
        d_b = pop!(cur_cod_duals)
        id_b = pop!(cur_cod_ids)
        push!(cur_dom_duals, !d_b)
        push!(cur_dom_ids, id_b)
        nxt = Dict{KType, WT}()
        for ((t1, t2), w) in state
            for (t1n, t2n, wb) in sym_bend_right_cod_to_dom(t1, t2, d_b)
                nxt[(t1n, t2n)] = get(nxt, (t1n, t2n), zero(WT)) + w * wb
            end
        end
        state = nxt
    end

    filter!(kv -> abs(kv.second) > 1e-14, state)
    return (state, cur_cod_duals, cur_dom_duals)
end

# ------------------------------------------------------------------------------
# SymBlockMeta & Physically 128B-Aligned SymTensor{S, T}
# ------------------------------------------------------------------------------

struct SymBlockMeta{S<:AbstractSector}
    coupled::S
    f_cod::GenericFusionTree{S}
    f_dom::GenericFusionTree{S}
    cod_dims::Vector{Int}
    dom_dims::Vector{Int}
    nrows::Int        # prod(cod_dims)
    ncols::Int        # prod(dom_dims)
    byte_offset::Int  # aligned byte offset in arena
    nbytes::Int       # nrows * ncols * sizeof(T)
end

"""
    SymTensor{S<:AbstractSector, T<:Number}

Generic symmetric tensor parameterized over any `S <: AbstractSector` with explicit
`(codomain, domain)` bipartition. Every `(c, f_cod, f_dom)` multiplicity block starts at
a physically `lcm(req_align, sizeof(T))`-byte aligned address inside `arena::AlignedArena{T}`.
"""
struct SymTensor{S<:AbstractSector, T<:Number}
    codomain::Vector{SymSpace{S}}
    domain::Vector{SymSpace{S}}
    blocks::Vector{SymBlockMeta{S}}
    block_index::Dict{Tuple{GenericFusionTree{S}, GenericFusionTree{S}}, Int}
    arena::PoCSU2GPU.AlignedArena{T}
    req_align::Int
end

Base.eltype(::SymTensor{S, T}) where {S, T} = T
sector_type(::SymTensor{S}) where {S} = S
sector_type(::Type{SymTensor{S, T}}) where {S, T} = S
sym_ncod(t::SymTensor) = length(t.codomain)
sym_ndom(t::SymTensor) = length(t.domain)
sym_rank(t::SymTensor) = sym_ncod(t) + sym_ndom(t)
sym_nblocks(t::SymTensor) = length(t.blocks)

"""Construct a `SymTensor{S, T}` with all allowed `(f_cod, f_dom)` blocks in a physically aligned arena."""
function SymTensor{S, T}(
    codomain::Vector{SymSpace{S}}, domain::Vector{SymSpace{S}};
    req_align::Int=PoCSU2GPU.DEFAULT_GPU_ALIGNMENT, zero_init::Bool=true
) where {S<:AbstractSector, T<:Number}
    eff_align = PoCSU2GPU.effective_alignment(req_align, T)
    cod_sectors = sym_reachable_sectors(codomain)
    dom_sectors = Set(sym_reachable_sectors(domain))
    common_sectors = [c for c in cod_sectors if c in dom_sectors]

    metas = SymBlockMeta{S}[]
    bidx = Dict{Tuple{GenericFusionTree{S}, GenericFusionTree{S}}, Int}()
    cur_off = 0

    for c in common_sectors
        fcods = all_sym_trees(codomain, c)
        fdoms = all_sym_trees(domain, c)
        for f1 in fcods, f2 in fdoms
            cdims = [sym_tree_mult(codomain[k], f1.uncoupled[k]) for k in 1:length(codomain)]
            ddims = [sym_tree_mult(domain[k], f2.uncoupled[k]) for k in 1:length(domain)]
            nr = isempty(cdims) ? 1 : prod(cdims)
            nc = isempty(ddims) ? 1 : prod(ddims)
            (nr == 0 || nc == 0) && continue
            nb = nr * nc * sizeof(T)
            cur_off = PoCSU2GPU.align_up(cur_off, eff_align)
            push!(metas, SymBlockMeta{S}(c, f1, f2, cdims, ddims, nr, nc, cur_off, nb))
            bidx[(f1, f2)] = length(metas)
            cur_off += nb
        end
    end

    total_bytes = cur_off == 0 ? 0 : PoCSU2GPU.align_up(cur_off, eff_align)
    arena = PoCSU2GPU.AlignedArena{T}(total_bytes; req_align=req_align, zero_init=zero_init)
    return SymTensor{S, T}(codomain, domain, metas, bidx, arena, req_align)
end

SymTensor{T}(
    codomain::Vector{SymSpace{S}}, domain::Vector{SymSpace{S}};
    req_align::Int=PoCSU2GPU.DEFAULT_GPU_ALIGNMENT, zero_init::Bool=true
) where {S<:AbstractSector, T<:Number} =
    SymTensor{S, T}(codomain, domain; req_align=req_align, zero_init=zero_init)

"""Construct a random `SymTensor{S, T}` with deterministic `rng`."""
function rand_sym_tensor(
    rng::AbstractRNG, ::Type{T},
    codomain::Vector{SymSpace{S}}, domain::Vector{SymSpace{S}};
    req_align::Int=PoCSU2GPU.DEFAULT_GPU_ALIGNMENT
) where {S<:AbstractSector, T<:Number}
    t = SymTensor{S, T}(codomain, domain; req_align=req_align, zero_init=true)
    for bm in t.blocks
        M = sym_block_matrix(t, bm)
        randn!(rng, M)
    end
    return t
end

rand_sym_tensor(
    ::Type{T}, codomain::Vector{SymSpace{S}}, domain::Vector{SymSpace{S}};
    req_align::Int=PoCSU2GPU.DEFAULT_GPU_ALIGNMENT
) where {S<:AbstractSector, T<:Number} =
    rand_sym_tensor(Random.default_rng(), T, codomain, domain; req_align=req_align)

"""Matrix view (`nrows × ncols`) of block `bm` inside `t.arena`."""
sym_block_matrix(t::SymTensor, bm::SymBlockMeta) =
    PoCSU2GPU.block_array(t.arena, bm.byte_offset, (bm.nrows, bm.ncols))
sym_block_matrix(t::SymTensor, i::Int) = sym_block_matrix(t, t.blocks[i])

"""Multi-index tensor view `(cod_dims..., dom_dims...)` of block `bm` inside `t.arena`."""
function sym_block_tensor(t::SymTensor, bm::SymBlockMeta)
    dims = Tuple(vcat(bm.cod_dims, bm.dom_dims))
    return isempty(dims) ? PoCSU2GPU.block_array(t.arena, bm.byte_offset, (1,)) :
                           PoCSU2GPU.block_array(t.arena, bm.byte_offset, dims)
end
sym_block_tensor(t::SymTensor, i::Int) = sym_block_tensor(t, t.blocks[i])

"""Logical active element bytes (excluding alignment padding and metadata)."""
sym_logical_bytes(t::SymTensor) = sum((bm.nbytes for bm in t.blocks); init=0)

"""Physical memory footprint (padded arena + estimated SymBlockMeta overhead)."""
function sym_physical_bytes(t::SymTensor)
    meta_bytes = length(t.blocks) * (sizeof(SymBlockMeta{sector_type(t)}) + 64)
    return sizeof(t.arena) + meta_bytes
end

@inline function _sym_output_eltype(::Type{S}, ::Type{T}) where {S<:AbstractSector, T<:Number}
    return symbol_eltype(S) <: Complex ? complex(T) : T
end

function _sym_convert_eltype(::Type{Tout}, t::SymTensor{S, T}) where {S<:AbstractSector, Tout<:Number, T<:Number}
    Tout === T && return t
    out = SymTensor{S, Tout}(copy(t.codomain), copy(t.domain); req_align=t.req_align, zero_init=true)
    for (i, bm) in enumerate(t.blocks)
        sym_block_matrix(out, i) .= Tout.(sym_block_matrix(t, bm))
    end
    return out
end

# ------------------------------------------------------------------------------
# Exact Dense Expansion & Fermionic Graded Permutation Reference
# ------------------------------------------------------------------------------

"""
    sym_to_dense(t::SymTensor{S, T}) -> Array

Exact dense expansion of shape `(sym_int_dim.(codomain)..., sym_int_dim.(domain)...)`
for any sector with `has_dense_cg(S) == true`. Throws `ArgumentError` for non-invertible
anyonic sectors without dense CG tensors.
"""
function sym_to_dense(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    has_dense_cg(S) ||
        throw(ArgumentError("Sector $S does not support dense CG expansion (has_dense_cg($S) == false)"))
    Tout = _sym_output_eltype(S, T)
    all_spaces = vcat(t.codomain, t.domain)
    dense_shape = Tuple(sym_int_dim(V) for V in all_spaces)
    if isempty(dense_shape)
        val = isempty(t.blocks) ? zero(Tout) : Tout(sym_block_matrix(t, 1)[1, 1])
        out = Array{Tout, 0}(undef)
        out[] = val
        return out
    end

    cod_duals = [V.isdual for V in t.codomain]
    dom_duals = [V.isdual for V in t.domain]
    N1, N2 = sym_ncod(t), sym_ndom(t)
    N = N1 + N2

    # Check if CG tensors introduce complex entries even when Tout is real
    if !isempty(t.blocks) && !(Tout <: Complex)
        C1_probe = sym_tree_cg(t.blocks[1].f_cod, cod_duals)
        if eltype(C1_probe) <: Complex
            Tout = complex(Tout)
        end
    end

    out = zeros(Tout, dense_shape...)
    isempty(t.blocks) && return out

    for bm in t.blocks
        C1 = sym_tree_cg(bm.f_cod, cod_duals) # (d_cod..., d_c)
        C2 = sym_tree_cg(bm.f_dom, dom_duals) # (d_dom..., d_c)
        if (eltype(C1) <: Complex || eltype(C2) <: Complex) && !(eltype(out) <: Complex)
            Tout = complex(eltype(out))
            out = Complex.(out)
        end
        dc = round(Int, sector_dim(bm.coupled))
        d_cod_prod = N1 == 0 ? 1 : prod(size(C1)[1:N1])
        d_dom_prod = N2 == 0 ? 1 : prod(size(C2)[1:N2])
        # Exact magnetic sum: sum_{m=1}^{dc} C1[..., m] * conj(C2[..., m])
        cg_proj = reshape(C1, d_cod_prod, dc) * adjoint(reshape(C2, d_dom_prod, dc))
        cg_full = reshape(cg_proj, (N1 == 0 ? () : size(C1)[1:N1])..., (N2 == 0 ? () : size(C2)[1:N2])...)

        M = sym_block_tensor(t, bm)
        ranges = UnitRange{Int}[]
        for k in 1:N1
            sk = sym_space_sector(t.codomain[k], bm.f_cod.uncoupled[k])
            push!(ranges, sym_sector_dense_range(t.codomain[k], sk))
        end
        for k in 1:N2
            sk = sym_space_sector(t.domain[k], bm.f_dom.uncoupled[k])
            push!(ranges, sym_sector_dense_range(t.domain[k], sk))
        end

        d_legs = vcat(
            [round(Int, sector_dim(u)) for u in bm.f_cod.uncoupled],
            [round(Int, sector_dim(u)) for u in bm.f_dom.uncoupled]
        )
        m_legs = vcat(bm.cod_dims, bm.dom_dims)
        sub_out = reshape(view(out, ranges...), Tuple(vcat([[d_legs[k], m_legs[k]] for k in 1:N]...))...)

        cg_v = reshape(cg_full, Tuple(d_legs))
        M_v = reshape(M, Tuple(m_legs))
        Tcur = eltype(out)
        for Im in CartesianIndices(M_v), Id in CartesianIndices(cg_v)
            val = Tcur(cg_v[Id]) * Tcur(M_v[Im])
            if val != zero(Tcur)
                idx = ntuple(i -> isodd(i) ? Id[(i + 1) ÷ 2] : Im[i ÷ 2], 2 * N)
                sub_out[idx...] += val
            end
        end
    end
    return out
end

function _space_dense_parities(V::SymSpace{S}) where {S<:AbstractSector}
    p = zeros(Int, sym_int_dim(V))
    off = 0
    for (s, m) in V.sectors
        len = round(Int, sector_dim(s)) * m
        par = fermion_parity(sym_tree_sector(V, s)) & 1
        if par != 0
            p[(off + 1):(off + len)] .= 1
        end
        off += len
    end
    return p
end

"""
    sym_graded_permutedims(arr::AbstractArray, spaces::Vector{SymSpace{S}}, perm::Vector{Int})

Dense graded permutation for `Bosonic` (standard `permutedims`) and `Fermionic` spaces
(multiplying each entry by `(-1)^{# odd-odd inversions in perm}`).
"""
function sym_graded_permutedims(
    arr::AbstractArray{T}, spaces::Vector{SymSpace{S}}, perm::Vector{Int}
) where {S<:AbstractSector, T<:Number}
    N = length(spaces)
    N == 0 && return copy(arr)
    out = permutedims(arr, perm)
    if !(braiding_style(S) isa Fermionic)
        return out
    end
    parities = [_space_dense_parities(V) for V in spaces]
    # Precompute inversion pairs (a, b) with a < b and perm[a] > perm[b]
    inv_pairs = Tuple{Int, Int}[]
    for a in 1:N, b in (a + 1):N
        if perm[a] > perm[b]
            push!(inv_pairs, (a, b))
        end
    end
    isempty(inv_pairs) && return out
    for J in CartesianIndices(out)
        odd_cross = 0
        for (a, b) in inv_pairs
            odd_cross += parities[perm[a]][J[a]] & parities[perm[b]][J[b]]
        end
        if isodd(odd_cross)
            out[J] = -out[J]
        end
    end
    return out
end

"""
    sym_fermionic_permute_dense(arr, codomain, domain, p_cod, p_dom)

Exact dense reference for `sym_permute_and_bend(t, p_cod, p_dom)` under both `Bosonic` and
`Fermionic` braiding, accounting for the planar codomain/domain cyclic leg ordering
`[1..N1, N1+N2..N1+1] -> [p_cod..., reverse(p_dom)...]` (Koszul reversal sign when bending
multiple odd fermion legs across codomain ↔ domain).
"""
function sym_fermionic_permute_dense(
    arr::AbstractArray{T},
    codomain::Vector{SymSpace{S}}, domain::Vector{SymSpace{S}},
    p_cod::Vector{Int}, p_dom::Vector{Int}
) where {S<:AbstractSector, T<:Number}
    N1, N2 = length(codomain), length(domain)
    N = N1 + N2
    perm = vcat(p_cod, p_dom)
    N == 0 && return copy(arr)
    out = permutedims(arr, perm)
    if !(braiding_style(S) isa Fermionic)
        return out
    end
    all_spaces = vcat(codomain, domain)
    parities = [_space_dense_parities(V) for V in all_spaces]

    # Planar source order -> planar destination order
    planar_src = vcat(collect(1:N1), reverse(collect((N1 + 1):N)))
    planar_dst = vcat(p_cod, reverse(p_dom))
    src_pos = Dict(id => idx for (idx, id) in enumerate(planar_src))
    dst_in_out = Dict(id => idx for (idx, id) in enumerate(perm))

    # Pairs (i < j) in planar_dst that were inverted relative to planar_src
    inv_pairs = Tuple{Int, Int, Int, Int}[] # (id_i, out_axis_i, id_j, out_axis_j)
    for i in 1:N, j in (i + 1):N
        id_i, id_j = planar_dst[i], planar_dst[j]
        if src_pos[id_i] > src_pos[id_j]
            push!(inv_pairs, (id_i, dst_in_out[id_i], id_j, dst_in_out[id_j]))
        end
    end
    isempty(inv_pairs) && return out

    for J in CartesianIndices(out)
        odd_cross = 0
        for (id_i, ax_i, id_j, ax_j) in inv_pairs
            odd_cross += parities[id_i][J[ax_i]] & parities[id_j][J[ax_j]]
        end
        if isodd(odd_cross)
            out[J] = -out[J]
        end
    end
    return out
end

# ------------------------------------------------------------------------------
# Basic Operations: norm, dot, conj, adjoint, transpose, tr, copy, scale!, axpy!
# ------------------------------------------------------------------------------

"""Quantum-dimension-weighted Frobenius norm `sqrt(∑_c d_c ||M^{(c)}||_F^2)`."""
function sym_norm(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    acc = 0.0
    for bm in t.blocks
        M = sym_block_matrix(t, bm)
        acc += sector_dim(bm.coupled) * Float64(sum(abs2, M))
    end
    return sqrt(acc)
end
LinearAlgebra.norm(t::SymTensor) = sym_norm(t)

"""Sesquilinear symmetric inner product `⟨A, B⟩ = ∑_c d_c tr(M_A^† M_B)` (conjugate-linear in `A`)."""
function sym_dot(A::SymTensor{S, TA}, B::SymTensor{S, TB}) where {S<:AbstractSector, TA, TB}
    (A.codomain == B.codomain && A.domain == B.domain) ||
        throw(DimensionMismatch("sym_dot requires identical codomain and domain spaces"))
    R = promote_type(TA, TB, Float64)
    acc = zero(R)
    for bmA in A.blocks
        idxB = get(B.block_index, (bmA.f_cod, bmA.f_dom), 0)
        idxB == 0 && continue
        MA = sym_block_matrix(A, bmA)
        MB = sym_block_matrix(B, idxB)
        acc += sector_dim(bmA.coupled) * dot(MA, MB)
    end
    return acc
end
LinearAlgebra.dot(A::SymTensor{S}, B::SymTensor{S}) where {S} = sym_dot(A, B)

"""Deep copy of `t` backed by a freshly allocated physically aligned arena."""
function sym_copy(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    out = SymTensor{S, T}(copy(t.codomain), copy(t.domain); req_align=t.req_align, zero_init=false)
    if sizeof(t.arena) > 0
        copyto!(out.arena.bytes, t.arena.bytes)
    end
    return out
end
Base.copy(t::SymTensor) = sym_copy(t)

"""In-place scaling `t *= α` across all multiplicity blocks."""
function sym_scale!(t::SymTensor{S, T}, α::Number) where {S<:AbstractSector, T<:Number}
    a = T(α)
    for bm in t.blocks
        sym_block_matrix(t, bm) .*= a
    end
    return t
end

"""In-place `Y += α * X` across all matching `(f_cod, f_dom)` blocks."""
function sym_axpy!(α::Number, X::SymTensor{S, TX}, Y::SymTensor{S, TY}) where {S<:AbstractSector, TX, TY}
    (X.codomain == Y.codomain && X.domain == Y.domain) ||
        throw(DimensionMismatch("sym_axpy! requires identical codomain and domain spaces"))
    a = TY(α)
    for bmX in X.blocks
        idxY = get(Y.block_index, (bmX.f_cod, bmX.f_dom), 0)
        idxY == 0 && continue
        sym_block_matrix(Y, idxY) .+= a .* sym_block_matrix(X, bmX)
    end
    return Y
end

function Base.:+(A::SymTensor{S, TA}, B::SymTensor{S, TB}) where {S<:AbstractSector, TA, TB}
    (A.codomain == B.codomain && A.domain == B.domain) ||
        throw(DimensionMismatch("+ requires identical codomain and domain spaces"))
    T = promote_type(TA, TB)
    out = _sym_convert_eltype(T, sym_copy(A))
    return sym_axpy!(one(T), B, out)
end

function Base.:-(A::SymTensor{S, TA}, B::SymTensor{S, TB}) where {S<:AbstractSector, TA, TB}
    (A.codomain == B.codomain && A.domain == B.domain) ||
        throw(DimensionMismatch("- requires identical codomain and domain spaces"))
    T = promote_type(TA, TB)
    out = _sym_convert_eltype(T, sym_copy(A))
    return sym_axpy!(-one(T), B, out)
end

function Base.:*(α::Number, A::SymTensor{S, TA}) where {S<:AbstractSector, TA}
    T = promote_type(typeof(α), TA)
    out = _sym_convert_eltype(T, sym_copy(A))
    return sym_scale!(out, α)
end
Base.:*(A::SymTensor, α::Number) = α * A

"""`sym_conj(t)`: conjugates entries of every multiplicity block `M^{(c)}` (matches `conj(sym_to_dense(t))` for real CGs)."""
function sym_conj(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    out = SymTensor{S, T}(copy(t.codomain), copy(t.domain); req_align=t.req_align, zero_init=true)
    for (i, bm) in enumerate(t.blocks)
        sym_block_matrix(out, i) .= conj.(sym_block_matrix(t, bm))
    end
    return out
end
Base.conj(t::SymTensor) = sym_conj(t)

"""`sym_adjoint(t)` (`t'`): swaps codomain ↔ domain, preserves `isdual`, sets `M_{t'}(f2, f1) = M_t(f1, f2)'`."""
function sym_adjoint(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    out = SymTensor{S, T}(copy(t.domain), copy(t.codomain); req_align=t.req_align, zero_init=true)
    for bm in t.blocks
        idx_out = out.block_index[(bm.f_dom, bm.f_cod)]
        sym_block_matrix(out, idx_out) .= adjoint(sym_block_matrix(t, bm))
    end
    return out
end
Base.adjoint(t::SymTensor) = sym_adjoint(t)

"""`sym_transpose(t)`: swaps codomain ↔ domain without complex conjugation of block entries."""
sym_transpose(t::SymTensor) = sym_conj(sym_adjoint(t))
Base.transpose(t::SymTensor) = sym_transpose(t)

"""Full categorical trace `tr(t) = ∑_c d_c tr(M^{(c)})` for square `t: V ← V`."""
function sym_tr(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    t.codomain == t.domain || throw(DimensionMismatch("sym_tr requires codomain == domain"))
    R = promote_type(T, Float64)
    acc = zero(R)
    for bm in t.blocks
        bm.f_cod == bm.f_dom || continue
        M = sym_block_matrix(t, bm)
        acc += sector_dim(bm.coupled) * tr(M)
    end
    return acc
end
LinearAlgebra.tr(t::SymTensor) = sym_tr(t)

# ------------------------------------------------------------------------------
# Pure-Algebraic Permute/Bend & Partial Trace
# ------------------------------------------------------------------------------

"""
    sym_permute_and_bend(t::SymTensor{S, T}, p_cod::Vector{Int}, p_dom::Vector{Int};
                         levels=nothing, inv_braid=false) -> SymTensor{S, Tout}

Pure-algebraic F/R/B permutation and codomain/domain bipartition for ANY rank and ANY
symmetry `S <: AbstractSector`. Promotes `T` to `complex(T)` automatically if `symbol_eltype(S)`
is complex.
"""
function sym_permute_and_bend(
    t::SymTensor{S, T}, p_cod::Vector{Int}, p_dom::Vector{Int};
    levels::Union{Nothing, Vector{Int}}=nothing,
    inv_braid::Bool=false
) where {S<:AbstractSector, T<:Number}
    N1, N2 = sym_ncod(t), sym_ndom(t)
    N = N1 + N2
    all_spaces = vcat(t.codomain, t.domain)
    perm = vcat(p_cod, p_dom)
    sort(perm) == collect(1:N) || throw(ArgumentError("p_cod ∪ p_dom must be a permutation of 1:$N"))

    Tout = _sym_output_eltype(S, T)

    # Fast-path exact identity permutation/bipartition
    if p_cod == collect(1:N1) && p_dom == collect((N1 + 1):N)
        return _sym_convert_eltype(Tout, sym_copy(t))
    end

    # Flip `isdual` whenever a leg crosses codomain ↔ domain
    new_cod = SymSpace{S}[]
    for id in p_cod
        V = all_spaces[id]
        crossed = id > N1
        push!(new_cod, crossed ? sym_dual(V) : V)
    end
    new_dom = SymSpace{S}[]
    for id in p_dom
        V = all_spaces[id]
        crossed = id <= N1
        push!(new_dom, crossed ? sym_dual(V) : V)
    end

    out = SymTensor{S, Tout}(new_cod, new_dom; req_align=t.req_align, zero_init=true)
    isempty(t.blocks) && return out

    cod_duals = [V.isdual for V in t.codomain]
    dom_duals = [V.isdual for V in t.domain]

    for bm in t.blocks
        terms, _, _ = sym_recouple_tree_pair(
            bm.f_cod, bm.f_dom, cod_duals, dom_duals, p_cod, p_dom;
            levels=levels, inv_braid=inv_braid
        )
        M_src = sym_block_tensor(t, bm)
        M_perm = N == 0 ? M_src : permutedims(M_src, perm)
        for ((f1_new, f2_new), w) in terms
            idx_out = get(out.block_index, (f1_new, f2_new), 0)
            idx_out == 0 && continue
            M_dst = sym_block_tensor(out, out.blocks[idx_out])
            M_dst .+= Tout(w) .* M_perm
        end
    end
    return out
end

"""
    sym_partial_trace(t::SymTensor{S, T}, cod_leg::Int, dom_leg::Int) -> SymTensor{S, Tout}

Exact categorical partial trace over matching `(cod_leg, dom_leg)` pair (same space & `isdual`)
for ANY symmetry `S <: AbstractSector` (including `GenericFusion` vertex matching `v1 == v2`,
non-self-dual irreps, fermions, and irrational quantum dimensions `d_c / d_a`).
"""
function sym_partial_trace(t::SymTensor{S, T}, cod_leg::Int, dom_leg::Int) where {S<:AbstractSector, T<:Number}
    N1, N2 = sym_ncod(t), sym_ndom(t)
    1 <= cod_leg <= N1 || throw(BoundsError("cod_leg $cod_leg out of 1:$N1"))
    1 <= dom_leg <= N2 || throw(BoundsError("dom_leg $dom_leg out of 1:$N2"))
    t.codomain[cod_leg] == t.domain[dom_leg] ||
        throw(DimensionMismatch("sym_partial_trace requires identical traced space and isdual"))

    p_cod = vcat([k for k in 1:N1 if k != cod_leg], [cod_leg])
    p_dom = vcat([N1 + k for k in 1:N2 if k != dom_leg], [N1 + dom_leg])
    t_ord = sym_permute_and_bend(t, p_cod, p_dom)
    Tout = eltype(t_ord)

    new_cod = t_ord.codomain[1:(N1 - 1)]
    new_dom = t_ord.domain[1:(N2 - 1)]
    out = SymTensor{S, Tout}(new_cod, new_dom; req_align=t.req_align, zero_init=true)
    unit_s = sector_unit(S)

    for bm in t_ord.blocks
        f1, f2 = bm.f_cod, bm.f_dom
        b1 = f1.uncoupled[end]
        b2 = f2.uncoupled[end]
        b1 == b2 || continue

        a1 = N1 == 1 ? unit_s : (N1 == 2 ? f1.uncoupled[1] : f1.inner[N1 - 2])
        a2 = N2 == 1 ? unit_s : (N2 == 2 ? f2.uncoupled[1] : f2.inner[N2 - 2])
        a1 == a2 || continue

        # For GenericFusion, outer-multiplicity vertex labels on the traced splitting/fusion pair must match!
        v1 = N1 >= 2 ? f1.vertices[end] : 1
        v2 = N2 >= 2 ? f2.vertices[end] : 1
        v1 == v2 || continue

        f1_sub = if N1 == 1
            GenericFusionTree{S}(S[], unit_s, S[], Int[])
        elseif N1 == 2
            GenericFusionTree{S}(S[a1], a1, S[], Int[])
        else
            GenericFusionTree{S}(f1.uncoupled[1:(N1 - 1)], a1, f1.inner[1:(N1 - 3)], f1.vertices[1:(N1 - 2)])
        end
        f2_sub = if N2 == 1
            GenericFusionTree{S}(S[], unit_s, S[], Int[])
        elseif N2 == 2
            GenericFusionTree{S}(S[a2], a2, S[], Int[])
        else
            GenericFusionTree{S}(f2.uncoupled[1:(N2 - 1)], a2, f2.inner[1:(N2 - 3)], f2.vertices[1:(N2 - 2)])
        end

        idx_out = get(out.block_index, (f1_sub, f2_sub), 0)
        idx_out == 0 && continue

        w = sector_dim(bm.coupled) / sector_dim(a1)
        M_src = sym_block_tensor(t_ord, bm)
        M_dst = sym_block_tensor(out, out.blocks[idx_out])
        m_b = bm.cod_dims[end]
        d_cod_sub = N1 == 1 ? 1 : prod(bm.cod_dims[1:(N1 - 1)])
        d_dom_sub = N2 == 1 ? 1 : prod(bm.dom_dims[1:(N2 - 1)])

        src4 = reshape(M_src, d_cod_sub, m_b, d_dom_sub, m_b)
        dst2 = reshape(M_dst, d_cod_sub, d_dom_sub)
        for ib in 1:m_b
            dst2 .+= Tout(w) .* view(src4, :, ib, :, ib)
        end
    end
    return out
end

# ------------------------------------------------------------------------------
# Quantum-Dimension-Weighted Symmetric SVD & Truncation (Groups & Anyons)
# ------------------------------------------------------------------------------

struct SymSVDResult{S<:AbstractSector, T<:Number, R<:Real}
    U::SymTensor{S, T}
    S_sectors::Vector{Pair{S, Vector{R}}}
    S_tensor::SymTensor{S, T}
    Vt::SymTensor{S, T}
    discarded_weight::Float64
    entanglement_entropy::Float64
    kept_quantum_dim::Float64
    kept_multiplet_dim::Int
    kept_dense_dim::Int
end

"""
    sym_svd(t::SymTensor{S, T}; maxdim=nothing, cutoff=0.0,
            keep_at_least_one_multiplet=false) -> SymSVDResult{S, T, real(T)}

Quantum-dimension-weighted symmetric SVD over coupled sectors `c`:
- Works for arbitrary `S <: AbstractSector`, including integer group dimensions AND irrational
  quantum dimensions (`φ`, `√2`) for Fibonacci/Ising anyons.
- Never splits multiplets: each singular value `σ_{c,k}` carries exact weight `d_c = sector_dim(c)`.
- Exact discarded weight `∑_{dropped} d_c σ^2` and entanglement entropy `-∑_{kept} d_c p ln p`.
- Deterministic tie-breaking by `(σ descending, sector order ascending, local index ascending)`.
- `maxdim` (when provided) bounds total kept quantum dimension `∑ d_c m_c <= maxdim`.
"""
function sym_svd(
    t::SymTensor{S, T};
    maxdim::Union{Real, Nothing}=nothing,
    cutoff::Float64=0.0,
    keep_at_least_one_multiplet::Bool=false
) where {S<:AbstractSector, T<:Number}
    R = real(T)
    sectors = sort!(unique([bm.coupled for bm in t.blocks]))
    sector_svds = Dict{S, Tuple{Matrix{T}, Vector{R}, Matrix{T}, Vector{GenericFusionTree{S}}, Vector{GenericFusionTree{S}}, Vector{Int}, Vector{Int}}}()

    # (σ, d_c, sector_idx, local_k)
    candidates = Tuple{Float64, Float64, Int, Int}[]

    for (c_idx, c) in enumerate(sectors)
        fcods = all_sym_trees(t.codomain, c)
        fdoms = all_sym_trees(t.domain, c)
        row_sizes = [isempty(t.codomain) ? 1 : prod(sym_tree_mult(t.codomain[i], f.uncoupled[i]) for i in 1:sym_ncod(t)) for f in fcods]
        col_sizes = [isempty(t.domain) ? 1 : prod(sym_tree_mult(t.domain[i], f.uncoupled[i]) for i in 1:sym_ndom(t)) for f in fdoms]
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
                    M_c[(r_off + 1):(r_off + rs), (c_off + 1):(c_off + cs)] .= sym_block_matrix(t, idx)
                end
                c_off += cs
            end
            r_off += rs
        end

        F = svd(M_c)
        sector_svds[c] = (F.U, Vector{R}(F.S), Matrix{T}(F.Vt), fcods, fdoms, row_sizes, col_sizes)
        dc = Float64(sector_dim(c))
        for (k, σ) in enumerate(F.S)
            push!(candidates, (Float64(σ), dc, c_idx, k))
        end
    end

    sort!(candidates; by=x -> (-x[1], x[3], x[4]))
    total_norm_sq = sum((dc * σ^2 for (σ, dc, _, _) in candidates); init=0.0)

    cutoff_drop = Set{Tuple{Int, Int}}()
    if cutoff > 0.0 && total_norm_sq > 0.0
        tail_acc = 0.0
        for (σ, dc, c_idx, k) in reverse(candidates)
            w_sq = dc * σ^2
            if (tail_acc + w_sq) / total_norm_sq <= cutoff
                tail_acc += w_sq
                push!(cutoff_drop, (c_idx, k))
            else
                break
            end
        end
    end

    kept_set = Set{Tuple{Int, Int}}()
    kept_qdim = 0.0
    kept_mult = 0
    discarded_sq = 0.0

    for (σ, dc, c_idx, k) in candidates
        if (c_idx, k) in cutoff_drop
            discarded_sq += dc * σ^2
            continue
        end
        if maxdim === nothing || kept_qdim + dc <= Float64(maxdim) + 1e-12
            push!(kept_set, (c_idx, k))
            kept_qdim += dc
            kept_mult += 1
        elseif keep_at_least_one_multiplet && isempty(kept_set)
            push!(kept_set, (c_idx, k))
            kept_qdim += dc
            kept_mult += 1
        else
            discarded_sq += dc * σ^2
        end
    end

    bond_pairs = Pair{S, Int}[]
    kept_s_sectors = Pair{S, Vector{R}}[]
    kept_indices = Dict{S, Vector{Int}}()

    for (c_idx, c) in enumerate(sectors)
        haskey(sector_svds, c) || continue
        (_, S_c, _, _, _, _, _) = sector_svds[c]
        ks = [k for k in 1:length(S_c) if (c_idx, k) in kept_set]
        if !isempty(ks)
            push!(bond_pairs, c => length(ks))
            push!(kept_s_sectors, c => S_c[ks])
            kept_indices[c] = ks
        end
    end

    V_bond = SymSpace{S}(bond_pairs; isdual=false)
    U_t = SymTensor{S, T}(copy(t.codomain), SymSpace{S}[V_bond]; req_align=t.req_align, zero_init=true)
    S_t = SymTensor{S, T}(SymSpace{S}[V_bond], SymSpace{S}[V_bond]; req_align=t.req_align, zero_init=true)
    Vt_t = SymTensor{S, T}(SymSpace{S}[V_bond], copy(t.domain); req_align=t.req_align, zero_init=true)

    for (c, ks) in kept_indices
        (Uc, Sc, Vtc, fcods, fdoms, row_sizes, col_sizes) = sector_svds[c]
        f_bond = GenericFusionTree{S}(S[c], c, S[], Int[])

        r_off = 0
        for (ri, f1) in enumerate(fcods)
            rs = row_sizes[ri]
            idx_u = U_t.block_index[(f1, f_bond)]
            sym_block_matrix(U_t, idx_u) .= Uc[(r_off + 1):(r_off + rs), ks]
            r_off += rs
        end

        idx_s = S_t.block_index[(f_bond, f_bond)]
        Ms = sym_block_matrix(S_t, idx_s)
        for (i, k) in enumerate(ks)
            Ms[i, i] = T(Sc[k])
        end

        c_off = 0
        for (ci, f2) in enumerate(fdoms)
            cs = col_sizes[ci]
            idx_vt = Vt_t.block_index[(f_bond, f2)]
            sym_block_matrix(Vt_t, idx_vt) .= Vtc[ks, (c_off + 1):(c_off + cs)]
            c_off += cs
        end
    end

    # Entanglement entropy S_EE = -∑ d_c * p_{c,k} * ln(p_{c,k})
    kept_norm_sq = sum((Float64(sector_dim(c)) * sum(abs2, svec) for (c, svec) in kept_s_sectors); init=0.0)
    S_ee = 0.0
    if kept_norm_sq > 0.0
        for (c, svec) in kept_s_sectors
            dc = Float64(sector_dim(c))
            for σ in svec
                p = Float64(σ)^2 / kept_norm_sq
                if p > 0.0
                    S_ee -= dc * p * log(p)
                end
            end
        end
    end

    kept_dense = has_dense_cg(S) ? round(Int, kept_qdim) : kept_mult
    return SymSVDResult{S, T, R}(U_t, kept_s_sectors, S_t, Vt_t, discarded_sq, S_ee, kept_qdim, kept_mult, kept_dense)
end
