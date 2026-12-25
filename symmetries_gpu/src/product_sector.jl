# Composite direct-product symmetry sector `ProductSector{Tup<:Tuple}` (Deligne product `⊠`)
# combining arbitrary AbstractSector components with automatic trait promotion,
# scalar/Kronecker F, R, A, B symbols, and Kronecker Z-metric and CG tensors.

struct ProductSector{Tup<:Tuple{Vararg{AbstractSector}}} <: AbstractSector
    sectors::Tup
    ProductSector{Tup}(t::Tup) where {Tup<:Tuple{Vararg{AbstractSector}}} = new{Tup}(t)
end

ProductSector(t::Tup) where {Tup<:Tuple{Vararg{AbstractSector}}} = ProductSector{Tup}(t)
ProductSector(s::AbstractSector...) = ProductSector(s)
ProductSector{Tup}(args::AbstractSector...) where {Tup<:Tuple{Vararg{AbstractSector}}} =
    ProductSector{Tup}(convert(Tup, args))

# ==============================================================================
# Deligne product infix operator `⊠` (value-level and type-level, auto-flattened)
# ==============================================================================

⊠(a::AbstractSector, b::AbstractSector) = ProductSector((a, b))
⊠(a::ProductSector, b::AbstractSector) = ProductSector((a.sectors..., b))
⊠(a::AbstractSector, b::ProductSector) = ProductSector((a, b.sectors...))
⊠(a::ProductSector, b::ProductSector) = ProductSector((a.sectors..., b.sectors...))

⊠(::Type{S1}, ::Type{S2}) where {S1<:AbstractSector, S2<:AbstractSector} =
    ProductSector{Tuple{S1, S2}}
⊠(::Type{ProductSector{T1}}, ::Type{S2}) where {T1<:Tuple, S2<:AbstractSector} =
    ProductSector{Tuple{T1.parameters..., S2}}
⊠(::Type{S1}, ::Type{ProductSector{T2}}) where {S1<:AbstractSector, T2<:Tuple} =
    ProductSector{Tuple{S1, T2.parameters...}}
⊠(::Type{ProductSector{T1}}, ::Type{ProductSector{T2}}) where {T1<:Tuple, T2<:Tuple} =
    ProductSector{Tuple{T1.parameters..., T2.parameters...}}

⊠(a, b, c, rest...) = ⊠(⊠(a, b), c, rest...)
const deligne_product = ⊠

# ==============================================================================
# Basic Julia interface
# ==============================================================================

Base.getindex(a::ProductSector, i::Int) = a.sectors[i]
Base.length(a::ProductSector) = length(a.sectors)
Base.iterate(a::ProductSector, args...) = iterate(a.sectors, args...)
Base.Tuple(a::ProductSector) = a.sectors

Base.:(==)(a::ProductSector{T}, b::ProductSector{T}) where {T} = a.sectors == b.sectors
Base.hash(a::ProductSector, h::UInt) = hash(a.sectors, hash(:ProductSector, h))
Base.isless(a::ProductSector{T}, b::ProductSector{T}) where {T} = isless(a.sectors, b.sectors)

function Base.show(io::IO, a::ProductSector)
    print(io, "(")
    for (i, s) in enumerate(a.sectors)
        i > 1 && print(io, " ⊠ ")
        show(io, s)
    end
    print(io, ")")
end

# ==============================================================================
# Trait promotion rules
# ==============================================================================

_combine_fusion(::UniqueFusion, ::UniqueFusion) = UniqueFusion()
_combine_fusion(::GenericFusion, ::FusionStyle) = GenericFusion()
_combine_fusion(::FusionStyle, ::GenericFusion) = GenericFusion()
_combine_fusion(::GenericFusion, ::GenericFusion) = GenericFusion()
_combine_fusion(::FusionStyle, ::FusionStyle) = SimpleFusion()

_combine_braiding(::Bosonic, ::Bosonic) = Bosonic()
_combine_braiding(::Anyonic, ::BraidingStyle) = Anyonic()
_combine_braiding(::BraidingStyle, ::Anyonic) = Anyonic()
_combine_braiding(::Anyonic, ::Anyonic) = Anyonic()
_combine_braiding(::BraidingStyle, ::BraidingStyle) = Fermionic()

@inline _product_sector_types(::Type{ProductSector{Tup}}) where {Tup<:Tuple} = fieldtypes(Tup)

function fusion_style(::Type{ProductSector{Tup}}) where {Tup<:Tuple}
    ts = fieldtypes(Tup)
    isempty(ts) && return UniqueFusion()
    st = fusion_style(ts[1])
    for i in 2:length(ts)
        st = _combine_fusion(st, fusion_style(ts[i]))
    end
    return st
end

function braiding_style(::Type{ProductSector{Tup}}) where {Tup<:Tuple}
    ts = fieldtypes(Tup)
    isempty(ts) && return Bosonic()
    st = braiding_style(ts[1])
    for i in 2:length(ts)
        st = _combine_braiding(st, braiding_style(ts[i]))
    end
    return st
end

function symbol_eltype(::Type{ProductSector{Tup}}) where {Tup<:Tuple}
    for S in fieldtypes(Tup)
        symbol_eltype(S) === ComplexF64 && return ComplexF64
    end
    return Float64
end

function has_dense_cg(::Type{ProductSector{Tup}}) where {Tup<:Tuple}
    for S in fieldtypes(Tup)
        has_dense_cg(S) || return false
    end
    return true
end

@inline function fermion_parity(a::ProductSector)
    acc = 0
    for s in a.sectors
        acc += fermion_parity(s)
    end
    return mod(acc, 2)
end

# ==============================================================================
# Category / representation operations
# ==============================================================================

@inline function sector_unit(::Type{ProductSector{Tup}}) where {Tup<:Tuple}
    return ProductSector{Tup}(map(sector_unit, fieldtypes(Tup)))
end

@inline function sector_dual(a::ProductSector{Tup}) where {Tup<:Tuple}
    return ProductSector{Tup}(map(sector_dual, a.sectors))
end

@inline function sector_dim(a::ProductSector)
    d = 1.0
    for s in a.sectors
        d *= sector_dim(s)
    end
    return d
end

@inline function sector_Nsymbol(a::P, b::P, c::P) where {P<:ProductSector}
    n = 1
    for i in 1:length(a.sectors)
        n *= sector_Nsymbol(a.sectors[i], b.sectors[i], c.sectors[i])
        n == 0 && return 0
    end
    return n
end

function sector_fusion(a::P, b::P) where {P<:ProductSector}
    lists = map(sector_fusion, a.sectors, b.sectors)
    out = Vector{P}(undef, prod(length, lists))
    idx = 0
    for t in Iterators.product(lists...)
        idx += 1
        @inbounds out[idx] = P(t)
    end
    return sort!(out)
end

function sector_fs_phase(a::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    acc = one(T)
    for s in a.sectors
        acc *= T(sector_fs_phase(s))
    end
    return acc
end

function sector_twist(a::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    acc = one(T)
    for s in a.sectors
        acc *= T(sector_twist(s))
    end
    return acc
end

# Lifting helpers for GenericFusion Kronecker products
function _lift_fsymbol(::Type{T}, a::S, b::S, c::S, d::S, e::S, f::S) where {T, S<:AbstractSector}
    F = sector_Fsymbol(a, b, c, d, e, f)
    if fusion_style(S) isa GenericFusion
        return Array{T, 4}(F)
    else
        n1 = sector_Nsymbol(a, b, e)
        n2 = sector_Nsymbol(e, c, d)
        n3 = sector_Nsymbol(b, c, f)
        n4 = sector_Nsymbol(a, f, d)
        return fill(T(F), n1, n2, n3, n4)
    end
end

function _lift_rsymbol(::Type{T}, a::S, b::S, c::S) where {T, S<:AbstractSector}
    R = sector_Rsymbol(a, b, c)
    if fusion_style(S) isa GenericFusion
        return Matrix{T}(R)
    else
        n1 = sector_Nsymbol(a, b, c)
        n2 = sector_Nsymbol(b, a, c)
        return fill(T(R), n1, n2)
    end
end

function _lift_asymbol(::Type{T}, a::S, b::S, c::S) where {T, S<:AbstractSector}
    A = sector_Asymbol(a, b, c)
    if fusion_style(S) isa GenericFusion
        return Matrix{T}(A)
    else
        n1 = sector_Nsymbol(a, b, c)
        n2 = sector_Nsymbol(sector_dual(a), c, b)
        return fill(T(A), n1, n2)
    end
end

function _lift_bsymbol(::Type{T}, a::S, b::S, c::S) where {T, S<:AbstractSector}
    B = sector_Bsymbol(a, b, c)
    if fusion_style(S) isa GenericFusion
        return Matrix{T}(B)
    else
        n1 = sector_Nsymbol(a, b, c)
        n2 = sector_Nsymbol(c, sector_dual(b), a)
        return fill(T(B), n1, n2)
    end
end

function sector_Fsymbol(a::P, b::P, c::P, d::P, e::P, f::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    K = length(a.sectors)
    if fusion_style(P) isa GenericFusion
        acc = _lift_fsymbol(T, a[1], b[1], c[1], d[1], e[1], f[1])
        for i in 2:K
            acc = _kron4(acc, _lift_fsymbol(T, a[i], b[i], c[i], d[i], e[i], f[i]))
        end
        return acc
    else
        acc = one(T)
        for i in 1:K
            v = sector_Fsymbol(a[i], b[i], c[i], d[i], e[i], f[i])
            v == 0 && return zero(T)
            acc *= T(v)
        end
        return acc
    end
end

function sector_Rsymbol(a::P, b::P, c::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    K = length(a.sectors)
    if fusion_style(P) isa GenericFusion
        acc = _lift_rsymbol(T, a[1], b[1], c[1])
        for i in 2:K
            acc = kron(acc, _lift_rsymbol(T, a[i], b[i], c[i]))
        end
        return acc
    else
        acc = one(T)
        for i in 1:K
            v = sector_Rsymbol(a[i], b[i], c[i])
            v == 0 && return zero(T)
            acc *= T(v)
        end
        return acc
    end
end

function sector_Asymbol(a::P, b::P, c::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    K = length(a.sectors)
    if fusion_style(P) isa GenericFusion
        acc = _lift_asymbol(T, a[1], b[1], c[1])
        for i in 2:K
            acc = kron(acc, _lift_asymbol(T, a[i], b[i], c[i]))
        end
        return acc
    else
        acc = one(T)
        for i in 1:K
            v = sector_Asymbol(a[i], b[i], c[i])
            v == 0 && return zero(T)
            acc *= T(v)
        end
        return acc
    end
end

function sector_Bsymbol(a::P, b::P, c::P) where {P<:ProductSector}
    T = symbol_eltype(P)
    K = length(a.sectors)
    if fusion_style(P) isa GenericFusion
        acc = _lift_bsymbol(T, a[1], b[1], c[1])
        for i in 2:K
            acc = kron(acc, _lift_bsymbol(T, a[i], b[i], c[i]))
        end
        return acc
    else
        acc = one(T)
        for i in 1:K
            v = sector_Bsymbol(a[i], b[i], c[i])
            v == 0 && return zero(T)
            acc *= T(v)
        end
        return acc
    end
end

function sector_z_metric(a::P) where {P<:ProductSector}
    has_dense_cg(P) || throw(ArgumentError("$P contains a non-invertible anyonic factor (has_dense_cg == false)"))
    T = symbol_eltype(P)
    acc = Matrix{T}(sector_z_metric(a[1]))
    for i in 2:length(a.sectors)
        acc = kron(acc, Matrix{T}(sector_z_metric(a[i])))
    end
    return acc
end

function sector_cg_tensor(a::P, b::P, c::P) where {P<:ProductSector}
    has_dense_cg(P) || throw(ArgumentError("$P contains a non-invertible anyonic factor (has_dense_cg == false)"))
    T = symbol_eltype(P)
    acc = Array{T, 4}(sector_cg_tensor(a[1], b[1], c[1]))
    for i in 2:length(a.sectors)
        acc = _kron4(acc, Array{T, 4}(sector_cg_tensor(a[i], b[i], c[i])))
    end
    return acc
end

# ==============================================================================
# Standard composite symmetry aliases and convenience constructors
# ==============================================================================

const FermionNumber  = ProductSector{Tuple{FermionParity, U1Sector}}
const FermionSpin    = ProductSector{Tuple{FermionParity, SU2Sector}}
const HubbardAbelian = ProductSector{Tuple{FermionParity, U1Sector, U1Sector}}
const HubbardSU2     = ProductSector{Tuple{FermionParity, U1Sector, SU2Sector}}
const HubbardSO4     = ProductSector{Tuple{FermionParity, SO4Sector}}
const Z2SU2          = ProductSector{Tuple{ZNSector{2}, SU2Sector}}

FermionNumber(q::Integer) = FermionNumber(FermionParity(isodd(q)), U1Sector(q))
FermionSpin(two_j::Integer) = FermionSpin(FermionParity(isodd(two_j)), SU2Sector(Int(two_j)))
HubbardAbelian(n_up::Integer, n_dn::Integer) =
    HubbardAbelian(FermionParity(isodd(n_up + n_dn)), U1Sector(n_up), U1Sector(n_dn))
HubbardSU2(q::Integer, two_j::Integer) =
    HubbardSU2(FermionParity(isodd(q)), U1Sector(q), SU2Sector(Int(two_j)))
Z2SU2(p::Integer, two_j::Integer) = Z2SU2(ZNSector{2}(p), SU2Sector(Int(two_j)))
