# Abelian and Fermionic symmetry sectors under the unified AbstractSector interface:
#   - TrivialSector : trivial group {1} (UniqueFusion, Bosonic)
#   - ZNSector{N}   : cyclic group Z_N, non-self-dual for N >= 3 (UniqueFusion, Bosonic)
#   - U1Sector      : compact Abelian group U(1), non-self-dual (UniqueFusion, Bosonic)
#   - FermionParity : super-vector space grading Z_2^f (UniqueFusion, Fermionic)
#
# Conventions match QuantumKitHub/TensorKitSectors.jl verbatim.

# ==============================================================================
# 1. TrivialSector
# ==============================================================================

struct TrivialSector <: AbstractSector end

fusion_style(::Type{TrivialSector}) = UniqueFusion()
braiding_style(::Type{TrivialSector}) = Bosonic()
has_dense_cg(::Type{TrivialSector}) = true
symbol_eltype(::Type{TrivialSector}) = Float64
fermion_parity(::TrivialSector) = 0

Base.isless(::TrivialSector, ::TrivialSector) = false
Base.show(io::IO, ::TrivialSector) = print(io, "Trivial()")

@inline sector_unit(::Type{TrivialSector}) = TrivialSector()
@inline sector_dual(a::TrivialSector) = a
@inline sector_dim(::TrivialSector) = 1.0
@inline sector_Nsymbol(::TrivialSector, ::TrivialSector, ::TrivialSector) = 1
@inline sector_fusion(::TrivialSector, ::TrivialSector) = TrivialSector[TrivialSector()]
@inline sector_Fsymbol(::TrivialSector, ::TrivialSector, ::TrivialSector, ::TrivialSector, ::TrivialSector, ::TrivialSector) = 1.0
@inline sector_Rsymbol(::TrivialSector, ::TrivialSector, ::TrivialSector) = 1.0
@inline sector_fs_phase(::TrivialSector) = 1.0
@inline sector_twist(::TrivialSector) = 1.0
@inline sector_Asymbol(::TrivialSector, ::TrivialSector, ::TrivialSector) = 1.0
@inline sector_Bsymbol(::TrivialSector, ::TrivialSector, ::TrivialSector) = 1.0
@inline sector_z_metric(::TrivialSector) = ones(Float64, 1, 1)
@inline sector_cg_tensor(::TrivialSector, ::TrivialSector, ::TrivialSector) = ones(Float64, 1, 1, 1, 1)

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
braiding_style(::Type{ZNSector{N}}) where {N} = Bosonic()
has_dense_cg(::Type{ZNSector{N}}) where {N} = true
symbol_eltype(::Type{ZNSector{N}}) where {N} = Float64
fermion_parity(::ZNSector) = 0

Base.:(==)(a::ZNSector{N}, b::ZNSector{N}) where {N} = a.charge == b.charge
Base.hash(a::ZNSector{N}, h::UInt) where {N} = hash(a.charge, hash((:ZNSector, N), h))
Base.isless(a::ZNSector{N}, b::ZNSector{N}) where {N} = isless(a.charge, b.charge)
Base.show(io::IO, a::ZNSector{N}) where {N} = print(io, "Z", N, "(", a.charge, ")")

@inline sector_unit(::Type{ZNSector{N}}) where {N} = ZNSector{N}(0)
@inline sector_dual(a::ZNSector{N}) where {N} = ZNSector{N}(mod(-a.charge, N))
@inline sector_dim(::ZNSector) = 1.0
@inline sector_Nsymbol(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N} =
    mod(a.charge + b.charge, N) == c.charge ? 1 : 0
@inline sector_fusion(a::ZNSector{N}, b::ZNSector{N}) where {N} =
    ZNSector{N}[ZNSector{N}(mod(a.charge + b.charge, N))]

@inline function sector_Fsymbol(
    a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N},
    d::ZNSector{N}, e::ZNSector{N}, f::ZNSector{N}
) where {N}
    ok = (sector_Nsymbol(a, b, e) == 1) &
         (sector_Nsymbol(e, c, d) == 1) &
         (sector_Nsymbol(b, c, f) == 1) &
         (sector_Nsymbol(a, f, d) == 1)
    return ok ? 1.0 : 0.0
end

@inline sector_Rsymbol(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N} =
    Float64(sector_Nsymbol(a, b, c))
@inline sector_fs_phase(::ZNSector) = 1.0
@inline sector_twist(::ZNSector) = 1.0
@inline sector_Asymbol(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N} =
    Float64(sector_Nsymbol(a, b, c))
@inline sector_Bsymbol(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N} =
    Float64(sector_Nsymbol(a, b, c))
@inline sector_z_metric(::ZNSector) = ones(Float64, 1, 1)
@inline function sector_cg_tensor(a::ZNSector{N}, b::ZNSector{N}, c::ZNSector{N}) where {N}
    return sector_Nsymbol(a, b, c) == 1 ? ones(Float64, 1, 1, 1, 1) : zeros(Float64, 1, 1, 1, 0)
end

# ==============================================================================
# 3. U1Sector
# ==============================================================================

struct U1Sector <: AbstractSector
    charge::Int
    U1Sector(q::Integer) = new(Int(q))
end

fusion_style(::Type{U1Sector}) = UniqueFusion()
braiding_style(::Type{U1Sector}) = Bosonic()
has_dense_cg(::Type{U1Sector}) = true
symbol_eltype(::Type{U1Sector}) = Float64
fermion_parity(::U1Sector) = 0

Base.:(==)(a::U1Sector, b::U1Sector) = a.charge == b.charge
Base.hash(a::U1Sector, h::UInt) = hash(a.charge, hash(:U1Sector, h))
Base.isless(a::U1Sector, b::U1Sector) = isless(a.charge, b.charge)
Base.show(io::IO, a::U1Sector) = print(io, "U1(", a.charge, ")")

@inline sector_unit(::Type{U1Sector}) = U1Sector(0)
@inline sector_dual(a::U1Sector) = U1Sector(-a.charge)
@inline sector_dim(::U1Sector) = 1.0
@inline sector_Nsymbol(a::U1Sector, b::U1Sector, c::U1Sector) = (a.charge + b.charge == c.charge) ? 1 : 0
@inline sector_fusion(a::U1Sector, b::U1Sector) = U1Sector[U1Sector(a.charge + b.charge)]

@inline function sector_Fsymbol(
    a::U1Sector, b::U1Sector, c::U1Sector,
    d::U1Sector, e::U1Sector, f::U1Sector
)
    ok = (sector_Nsymbol(a, b, e) == 1) &
         (sector_Nsymbol(e, c, d) == 1) &
         (sector_Nsymbol(b, c, f) == 1) &
         (sector_Nsymbol(a, f, d) == 1)
    return ok ? 1.0 : 0.0
end

@inline sector_Rsymbol(a::U1Sector, b::U1Sector, c::U1Sector) = Float64(sector_Nsymbol(a, b, c))
@inline sector_fs_phase(::U1Sector) = 1.0
@inline sector_twist(::U1Sector) = 1.0
@inline sector_Asymbol(a::U1Sector, b::U1Sector, c::U1Sector) = Float64(sector_Nsymbol(a, b, c))
@inline sector_Bsymbol(a::U1Sector, b::U1Sector, c::U1Sector) = Float64(sector_Nsymbol(a, b, c))
@inline sector_z_metric(::U1Sector) = ones(Float64, 1, 1)
@inline function sector_cg_tensor(a::U1Sector, b::U1Sector, c::U1Sector)
    return sector_Nsymbol(a, b, c) == 1 ? ones(Float64, 1, 1, 1, 1) : zeros(Float64, 1, 1, 1, 0)
end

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
has_dense_cg(::Type{FermionParity}) = true
symbol_eltype(::Type{FermionParity}) = Float64
@inline fermion_parity(a::FermionParity) = a.odd ? 1 : 0

Base.:(==)(a::FermionParity, b::FermionParity) = a.odd == b.odd
Base.hash(a::FermionParity, h::UInt) = hash(a.odd, hash(:FermionParity, h))
Base.isless(a::FermionParity, b::FermionParity) = isless(a.odd, b.odd)
Base.show(io::IO, a::FermionParity) = print(io, "fZ2(", Int(a.odd), ")")

@inline sector_unit(::Type{FermionParity}) = FermionParity(false)
@inline sector_dual(a::FermionParity) = a
@inline sector_dim(::FermionParity) = 1.0
@inline sector_Nsymbol(a::FermionParity, b::FermionParity, c::FermionParity) =
    (xor(a.odd, b.odd) == c.odd) ? 1 : 0
@inline sector_fusion(a::FermionParity, b::FermionParity) =
    FermionParity[FermionParity(xor(a.odd, b.odd))]

@inline function sector_Fsymbol(
    a::FermionParity, b::FermionParity, c::FermionParity,
    d::FermionParity, e::FermionParity, f::FermionParity
)
    ok = (sector_Nsymbol(a, b, e) == 1) &
         (sector_Nsymbol(e, c, d) == 1) &
         (sector_Nsymbol(b, c, f) == 1) &
         (sector_Nsymbol(a, f, d) == 1)
    return ok ? 1.0 : 0.0
end

@inline function sector_Rsymbol(a::FermionParity, b::FermionParity, c::FermionParity)
    sector_Nsymbol(a, b, c) == 0 && return 0.0
    return (a.odd && b.odd) ? -1.0 : 1.0
end

@inline sector_fs_phase(::FermionParity) = 1.0
@inline sector_twist(a::FermionParity) = a.odd ? -1.0 : 1.0
@inline sector_Asymbol(a::FermionParity, b::FermionParity, c::FermionParity) =
    Float64(sector_Nsymbol(a, b, c))
@inline sector_Bsymbol(a::FermionParity, b::FermionParity, c::FermionParity) =
    Float64(sector_Nsymbol(a, b, c))
@inline sector_z_metric(::FermionParity) = ones(Float64, 1, 1)
@inline function sector_cg_tensor(a::FermionParity, b::FermionParity, c::FermionParity)
    return sector_Nsymbol(a, b, c) == 1 ? ones(Float64, 1, 1, 1, 1) : zeros(Float64, 1, 1, 1, 0)
end
