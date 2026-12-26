# Unified trait-based AbstractSector interface modeled on TensorKitSectors.jl
# supporting ALL standard tensor-network symmetry categories:
#   - Abelian (`UniqueFusion`): Trivial, Z_N, U(1)
#   - Fermionic (`Fermionic` braiding): FermionParity (Z_2^f), FermionNumber, FermionSpin
#   - Non-Abelian Multiplicity-Free (`SimpleFusion`): SU(2), O(2)/CU(1), D_N/S_3, SO(4)
#   - Non-Abelian Outer-Multiplicity (`GenericFusion`): SU(3) (and general SU(N), SO(N), Sp(2N))
#   - Topological / Non-Invertible (`Anyonic`): Fibonacci, Ising
#   - Composite Direct Products: ProductSector{Tuple{S1, S2, ...}} (e.g., Z_2^f ⊠ U(1) ⊠ SU(2))

abstract type AbstractSector end

# Fusion style traits
abstract type FusionStyle end
struct UniqueFusion <: FusionStyle end    # Abelian: a ⊗ b = c (single unique channel, N=1)
struct SimpleFusion <: FusionStyle end    # Multiplicity-free non-Abelian / anyon: N^c_{ab} ∈ {0, 1}
struct GenericFusion <: FusionStyle end   # General compact groups (SU(N>=3), etc.): N^c_{ab} ∈ Z_{>=0}

# Braiding style traits
abstract type BraidingStyle end
struct Bosonic <: BraidingStyle end       # Symmetric monoidal, R^2 = I, θ_a = +1
struct Fermionic <: BraidingStyle end     # Super-vector spaces, R^{a,b} carries (-1)^{p_a p_b}, θ_a = (-1)^{p_a}
struct Anyonic <: BraidingStyle end       # General braided fusion category (R^{ab} R^{ba} != I, complex R)

# Required trait queries (defined per concrete sector type S <: AbstractSector)
fusion_style(::Type{<:AbstractSector}) = SimpleFusion()
fusion_style(a::S) where {S<:AbstractSector} = fusion_style(S)

braiding_style(::Type{<:AbstractSector}) = Bosonic()
braiding_style(a::S) where {S<:AbstractSector} = braiding_style(S)

"""Whether `fusiontensor` / `to_dense` exists (true for all group/fermion representations; false for non-invertible anyons)."""
has_dense_cg(::Type{<:AbstractSector}) = true
has_dense_cg(a::S) where {S<:AbstractSector} = has_dense_cg(S)

"""Scalar type of F/R/A/B symbols (`Float64` or `ComplexF64`)."""
symbol_eltype(::Type{<:AbstractSector}) = Float64
symbol_eltype(a::S) where {S<:AbstractSector} = symbol_eltype(S)

"""Fermionic parity `0` (bosonic/even) or `1` (fermionic/odd) for graded super-spaces."""
fermion_parity(::AbstractSector) = 0

# Required category / representation operations (every S <: AbstractSector implements these):
# - sector_unit(::Type{S}) -> S                : trivial unit irrep 1
# - sector_dual(a::S) -> S                     : dual irrep ā
# - sector_dim(a::S) -> Float64                : quantum dimension d_a (integer for groups, irrational for anyons)
# - sector_Nsymbol(a::S, b::S, c::S) -> Int    : fusion multiplicity N^c_{a,b} >= 0
# - sector_fusion(a::S, b::S) -> Vector{S}     : all c with N^c_{a,b} > 0
# - sector_Fsymbol(a::S, b::S, c::S, d::S, e::S, f::S):
#       For UniqueFusion / SimpleFusion -> scalar (Float64 or ComplexF64)
#       For GenericFusion -> Array{T, 4} of shape (N^e_{ab}, N^d_{ec}, N^f_{bc}, N^d_{af})
# - sector_Rsymbol(a::S, b::S, c::S):
#       For UniqueFusion / SimpleFusion -> scalar (Float64 or ComplexF64)
#       For GenericFusion -> Matrix{T} of shape (N^c_{ab}, N^c_{ba})
# - sector_fs_phase(a::S) -> Number            : Frobenius-Schur phase κ_a = sign/phase of F^{a ā a}_a(1, 1)
# - sector_twist(a::S) -> Number               : ribbon twist θ_a
# - sector_Asymbol(a::S, b::S, c::S)           : left-bend symbol A^{ab}_c (scalar or Matrix of shape (N^c_{ab}, N^b_{ā c}))
# - sector_Bsymbol(a::S, b::S, c::S)           : right-bend symbol B^{ab}_c (scalar or Matrix of shape (N^c_{ab}, N^a_{c b̄}))
# - sector_z_metric(a::S) -> Matrix{T}         : dual metric Z^{(a)} of size (d_a × d_a) (when has_dense_cg(S))
# - sector_cg_tensor(a::S, b::S, c::S) -> Array{T, 4} : CG tensor of shape (d_a, d_b, d_c, N^c_{ab}) (when has_dense_cg(S))

function sector_unit end
function sector_dual end
function sector_dim end
function sector_Nsymbol end
function sector_fusion end
function sector_Fsymbol end
function sector_Rsymbol end
function sector_fs_phase end
function sector_twist end
function sector_Asymbol end
function sector_Bsymbol end
function sector_z_metric end
function sector_cg_tensor end

# Default derived formulas matching TensorKitSectors.jl
function default_Asymbol(a::S, b::S, c::S) where {S<:AbstractSector}
    N = sector_Nsymbol(a, b, c)
    T = symbol_eltype(S)
    if fusion_style(S) isa GenericFusion
        N == 0 && return zeros(T, 0, 0)
        da, db, dc = sector_dim(a), sector_dim(b), sector_dim(c)
        F = sector_Fsymbol(sector_dual(a), a, b, b, sector_unit(S), c)
        M = reshape(F, N, sector_Nsymbol(sector_dual(a), c, b))
        return (sqrt(da * db / dc)) .* conj.(sector_fs_phase(a) .* M)
    else
        N == 0 && return zero(T)
        da, db, dc = sector_dim(a), sector_dim(b), sector_dim(c)
        F = sector_Fsymbol(sector_dual(a), a, b, b, sector_unit(S), c)
        return T(sqrt(da * db / dc) * conj(sector_fs_phase(a) * F))
    end
end

function default_Bsymbol(a::S, b::S, c::S) where {S<:AbstractSector}
    N = sector_Nsymbol(a, b, c)
    T = symbol_eltype(S)
    if fusion_style(S) isa GenericFusion
        N == 0 && return zeros(T, 0, 0)
        da, db, dc = sector_dim(a), sector_dim(b), sector_dim(c)
        F = sector_Fsymbol(a, b, sector_dual(b), a, c, sector_unit(S))
        M = reshape(F, N, sector_Nsymbol(c, sector_dual(b), a))
        return (sqrt(da * db / dc)) .* M
    else
        N == 0 && return zero(T)
        da, db, dc = sector_dim(a), sector_dim(b), sector_dim(c)
        F = sector_Fsymbol(a, b, sector_dual(b), a, c, sector_unit(S))
        return T(sqrt(da * db / dc) * F)
    end
end

# 4D Kronecker product along each axis (outer factor slow, inner factor fast, matching `kron`),
# shared by SO4Sector and ProductSector.
function _kron4(A::AbstractArray{T1, 4}, B::AbstractArray{T2, 4}) where {T1, T2}
    T = promote_type(T1, T2)
    a1, a2, a3, a4 = size(A)
    b1, b2, b3, b4 = size(B)
    out = Array{T, 4}(undef, a1 * b1, a2 * b2, a3 * b3, a4 * b4)
    (isempty(A) || isempty(B)) && return out
    @inbounds for i4 in 1:a4, j4 in 1:b4
        o4 = (i4 - 1) * b4 + j4
        for i3 in 1:a3, j3 in 1:b3
            o3 = (i3 - 1) * b3 + j3
            for i2 in 1:a2, j2 in 1:b2
                o2 = (i2 - 1) * b2 + j2
                for i1 in 1:a1, j1 in 1:b1
                    o1 = (i1 - 1) * b1 + j1
                    out[o1, o2, o3, o4] = A[i1, i2, i3, i4] * B[j1, j2, j3, j4]
                end
            end
        end
    end
    return out
end

# Generic space representation (fusion trees & symmetric tensors live in tensor.jl)
struct SymSpace{S<:AbstractSector}
    sectors::Vector{Pair{S, Int}}
    isdual::Bool

    function SymSpace{S}(sectors::Vector{Pair{S, Int}}; isdual::Bool=false) where {S<:AbstractSector}
        acc = Dict{S, Int}()
        for (s, m) in sectors
            m >= 0 || throw(ArgumentError("Multiplicity must be >= 0 for $s, got $m"))
            if m > 0
                acc[s] = get(acc, s, 0) + m
            end
        end
        sorted = sort!(collect(acc); by=first)
        return new{S}(sorted, isdual)
    end
end

SymSpace(sectors::Vector{Pair{S, Int}}; isdual::Bool=false) where {S<:AbstractSector} =
    SymSpace{S}(sectors; isdual=isdual)
SymSpace(::Type{S}; isdual::Bool=false) where {S<:AbstractSector} =
    SymSpace{S}(Pair{S, Int}[]; isdual=isdual)

Base.:(==)(a::SymSpace{S}, b::SymSpace{S}) where {S} = a.isdual == b.isdual && a.sectors == b.sectors
Base.hash(a::SymSpace, h::UInt) = hash(a.isdual, hash(a.sectors, h))
sym_dual(V::SymSpace{S}) where {S} = SymSpace{S}(copy(V.sectors); isdual=!V.isdual)
sym_dim(V::SymSpace) = sum((sector_dim(s) * m for (s, m) in V.sectors); init=0.0)
sym_int_dim(V::SymSpace) = sum((round(Int, sector_dim(s)) * m for (s, m) in V.sectors); init=0)
function sym_mult(V::SymSpace{S}, target::S) where {S}
    for (s, m) in V.sectors
        s == target && return m
    end
    return 0
end
