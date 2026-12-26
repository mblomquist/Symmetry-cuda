# Abelian and Fermionic symmetry sectors under the unified AbstractSector interface:
#   - TrivialSector : trivial group {1} (UniqueFusion, Bosonic)
#   - ZNSector{N}   : cyclic group Z_N, non-self-dual for N >= 3 (UniqueFusion, Bosonic)
#   - U1Sector      : compact Abelian group U(1), non-self-dual (UniqueFusion, Bosonic)
#   - FermionParity : super-vector space grading Z_2^f (UniqueFusion, Fermionic)
#
# Conventions match QuantumKitHub/TensorKitSectors.jl verbatim.

# ==============================================================================
# Shared trait-dispatched defaults for UniqueFusion (Abelian / Fermionic) sectors
# ==============================================================================

@inline _unique_dim(::UniqueFusion, ::AbstractSector) = 1.0
@inline _unique_fs_phase(::UniqueFusion, ::AbstractSector) = 1.0
@inline _unique_twist(::Bosonic, ::AbstractSector) = 1.0
@inline function _unique_Fsymbol(::UniqueFusion, a::S, b::S, c::S, d::S, e::S, f::S) where {S<:AbstractSector}
    ok = (sector_Nsymbol(a, b, e) == 1) &
         (sector_Nsymbol(e, c, d) == 1) &
         (sector_Nsymbol(b, c, f) == 1) &
         (sector_Nsymbol(a, f, d) == 1)
    return ok ? 1.0 : 0.0
end
@inline _unique_Rsymbol(::UniqueFusion, ::Bosonic, a::S, b::S, c::S) where {S<:AbstractSector} =
    Float64(sector_Nsymbol(a, b, c))
@inline _unique_Asymbol(::UniqueFusion, a::S, b::S, c::S) where {S<:AbstractSector} =
    Float64(sector_Nsymbol(a, b, c))
@inline _unique_Bsymbol(::UniqueFusion, a::S, b::S, c::S) where {S<:AbstractSector} =
    Float64(sector_Nsymbol(a, b, c))
@inline _unique_z_metric(::UniqueFusion, ::AbstractSector) = ones(Float64, 1, 1)
@inline _unique_cg_tensor(::UniqueFusion, a::S, b::S, c::S) where {S<:AbstractSector} =
    sector_Nsymbol(a, b, c) == 1 ? ones(Float64, 1, 1, 1, 1) : zeros(Float64, 1, 1, 1, 0)

@inline sector_dim(a::S) where {S<:AbstractSector} = _unique_dim(fusion_style(S), a)
@inline sector_fs_phase(a::S) where {S<:AbstractSector} = _unique_fs_phase(fusion_style(S), a)
@inline sector_twist(a::S) where {S<:AbstractSector} = _unique_twist(braiding_style(S), a)
@inline sector_Fsymbol(a::S, b::S, c::S, d::S, e::S, f::S) where {S<:AbstractSector} =
    _unique_Fsymbol(fusion_style(S), a, b, c, d, e, f)
@inline sector_Rsymbol(a::S, b::S, c::S) where {S<:AbstractSector} =
    _unique_Rsymbol(fusion_style(S), braiding_style(S), a, b, c)
@inline sector_Asymbol(a::S, b::S, c::S) where {S<:AbstractSector} =
    _unique_Asymbol(fusion_style(S), a, b, c)
@inline sector_Bsymbol(a::S, b::S, c::S) where {S<:AbstractSector} =
    _unique_Bsymbol(fusion_style(S), a, b, c)
@inline sector_z_metric(a::S) where {S<:AbstractSector} = _unique_z_metric(fusion_style(S), a)
@inline sector_cg_tensor(a::S, b::S, c::S) where {S<:AbstractSector} =
    _unique_cg_tensor(fusion_style(S), a, b, c)

# ==============================================================================
# 1. TrivialSector
# ==============================================================================

struct TrivialSector <: AbstractSector end

fusion_style(::Type{TrivialSector}) = UniqueFusion()

Base.isless(::TrivialSector, ::TrivialSector) = false
Base.show(io::IO, ::TrivialSector) = print(io, "Trivial()")

@inline sector_unit(::Type{TrivialSector}) = TrivialSector()
@inline sector_dual(a::TrivialSector) = a
@inline sector_Nsymbol(::TrivialSector, ::TrivialSector, ::TrivialSector) = 1
@inline sector_fusion(::TrivialSector, ::TrivialSector) = TrivialSector[TrivialSector()]

# ==============================================================================
# 2. ZNSector{N}
# ==============================================================================

struct ZNSector{N} <: AbstractSector
    charge::Int
    function ZNSector{N}(q::Integer) where {N}
        (N isa Int && N >= 1) || throw(ArgumentError("ZNSector{N} requires integer N >= 1, got $N"))
        return new{N}(mod(Int(q), N))
    end
end

const Z2 = ZNSector{2}
const Z3 = ZNSector{3}
const Z4 = ZNSector{4}
const Z2Sector = ZNSector{2}
const Z3Sector = ZNSector{3}
const Z4Sector = ZNSector{4}

fusion_style(::Type{ZNSector{N}}) where {N} = UniqueFusion()

Base.:(==)(a::ZNSector{N}, b::ZNSector{N}) where {N} = a.charge == b.charge
Base.hash(a::ZNSector{N}, h::UInt) where {N} = hash(a.charge, hash((:ZNSector, N), h))
Base.isless(a::ZNSector{N}, b::ZNSector{N}) where {N} = isless(a.charge, b.charge)
Base.show(io::IO, a::ZNSector{N}) where {N} = print(io, "Z", N, "(", a.charge, ")")

@inline sector_unit(::Type{ZNSector{N}}) where {N} = ZNSector{N}(0)
@inline sector_dual(a::ZNSector{N}) where {N} = ZNSector{N}(mod(-a.charge, N))
@inline sector_Nsymbol(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N} =
    mod(a.charge + b.charge, N) == c.charge ? 1 : 0
@inline sector_fusion(a::ZNSector{N}, b::ZNSector{N}) where {N} =
    ZNSector{N}[ZNSector{N}(mod(a.charge + b.charge, N))]

# ==============================================================================
# 3. U1Sector
# ==============================================================================

struct U1Sector <: AbstractSector
    charge::Int
    U1Sector(q::Integer) = new(Int(q))
end

fusion_style(::Type{U1Sector}) = UniqueFusion()

Base.:(==)(a::U1Sector, b::U1Sector) = a.charge == b.charge
Base.hash(a::U1Sector, h::UInt) = hash(a.charge, hash(:U1Sector, h))
Base.isless(a::U1Sector, b::U1Sector) = isless(a.charge, b.charge)
Base.show(io::IO, a::U1Sector) = print(io, "U1(", a.charge, ")")

@inline sector_unit(::Type{U1Sector}) = U1Sector(0)
@inline sector_dual(a::U1Sector) = U1Sector(-a.charge)
@inline sector_Nsymbol(a::U1Sector, b::U1Sector, c::U1Sector) = (a.charge + b.charge == c.charge) ? 1 : 0
@inline sector_fusion(a::U1Sector, b::U1Sector) = U1Sector[U1Sector(a.charge + b.charge)]

# ==============================================================================
# 4. FermionParity (Z_2^f)
# ==============================================================================

struct FermionParity <: AbstractSector
    odd::Bool
    FermionParity(odd::Bool) = new(odd)
    FermionParity(n::Integer) = new(isodd(n))
end

fusion_style(::Type{FermionParity}) = UniqueFusion()
braiding_style(::Type{FermionParity}) = Fermionic()
@inline fermion_parity(a::FermionParity) = a.odd ? 1 : 0

Base.:(==)(a::FermionParity, b::FermionParity) = a.odd == b.odd
Base.hash(a::FermionParity, h::UInt) = hash(a.odd, hash(:FermionParity, h))
Base.isless(a::FermionParity, b::FermionParity) = isless(a.odd, b.odd)
Base.show(io::IO, a::FermionParity) = print(io, "fZ2(", Int(a.odd), ")")

@inline sector_unit(::Type{FermionParity}) = FermionParity(false)
@inline sector_dual(a::FermionParity) = a
@inline sector_Nsymbol(a::FermionParity, b::FermionParity, c::FermionParity) =
    (xor(a.odd, b.odd) == c.odd) ? 1 : 0
@inline sector_fusion(a::FermionParity, b::FermionParity) =
    FermionParity[FermionParity(xor(a.odd, b.odd))]

@inline function sector_Rsymbol(a::FermionParity, b::FermionParity, c::FermionParity)
    sector_Nsymbol(a, b, c) == 0 && return 0.0
    return (a.odd && b.odd) ? -1.0 : 1.0
end
@inline sector_twist(a::FermionParity) = a.odd ? -1.0 : 1.0
