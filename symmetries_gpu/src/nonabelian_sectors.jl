# Non-Abelian and Anyonic symmetry sectors under the unified AbstractSector interface:
#   - SU2Sector        : SU(2) wrapping PoCSU2GPU.SU2Irrep (SimpleFusion, Bosonic)
#   - O2Sector / CU1Sector : O(2) ≅ U(1) ⋊ Z_2 (SimpleFusion, Bosonic)
#   - DihedralSector{N}: Dihedral group D_N (e.g. D_3 ≅ S_3, D_4) (SimpleFusion for N>=3, Bosonic)
#   - SO4Sector        : SO(4) ≅ (SU(2) × SU(2)) / Z_2 (SimpleFusion, Bosonic)
#   - SU3Sector        : SU(3) with Dynkin labels (p, q), non-self-dual & outer multiplicity N>=2 (GenericFusion, Bosonic)
#   - FibonacciAnyon   : Fibonacci modular tensor category {I, τ} (SimpleFusion, Anyonic)
#   - IsingAnyon       : Ising modular tensor category {I, σ, ψ} (SimpleFusion, Anyonic)

# ==============================================================================
# Internal helpers for deriving F- and R-symbols directly from dense CG tensors
# ==============================================================================

function _fsymbol_from_cg_dense(a::S, b::S, c::S, d::S, e::S, f::S) where {S<:AbstractSector}
    T = symbol_eltype(S)
    Nabe = sector_Nsymbol(a, b, e)
    Necd = sector_Nsymbol(e, c, d)
    Nbcf = sector_Nsymbol(b, c, f)
    Nafd = sector_Nsymbol(a, f, d)
    if Nabe == 0 || Necd == 0 || Nbcf == 0 || Nafd == 0
        return fusion_style(S) isa GenericFusion ? zeros(T, Nabe, Necd, Nbcf, Nafd) : zero(T)
    end
    A = sector_cg_tensor(a, b, e) # (da, db, de, Nabe)
    B = @view sector_cg_tensor(e, c, d)[:, :, 1, :] # (de, dc, Necd)
    C = sector_cg_tensor(b, c, f) # (db, dc, df, Nbcf)
    D = @view sector_cg_tensor(a, f, d)[:, :, 1, :] # (da, df, Nafd)

    da, db, de, _ = size(A)
    dc = size(B, 2)
    df = size(C, 3)

    # Left tree: L[ma, mb, mc, μ, ν] = sum_{me} A[ma, mb, me, μ] * B[me, mc, ν]
    Ap = reshape(permutedims(A, (1, 2, 4, 3)), da * db * Nabe, de)
    Bm = reshape(B, de, dc * Necd)
    L5 = reshape(Ap * Bm, da, db, Nabe, dc, Necd)
    Lm = reshape(permutedims(L5, (1, 2, 4, 3, 5)), da * db * dc, Nabe * Necd)

    # Right tree: R[ma, mb, mc, κ, λ] = sum_{mf} C[mb, mc, mf, κ] * D[ma, mf, λ]
    Cp = reshape(permutedims(C, (1, 2, 4, 3)), db * dc * Nbcf, df)
    Dp = reshape(permutedims(D, (2, 1, 3)), df, da * Nafd)
    R5 = reshape(Cp * Dp, db, dc, Nbcf, da, Nafd)
    Rm = reshape(permutedims(R5, (4, 1, 2, 3, 5)), da * db * dc, Nbcf * Nafd)

    # F[μ, ν, κ, λ] = sum_{ma,mb,mc} conj(R[ma,mb,mc,κ,λ]) * L[ma,mb,mc,μ,ν]
    Fmat = transpose(Lm) * conj.(Rm)
    F4 = reshape(T.(Fmat), Nabe, Necd, Nbcf, Nafd)
    return fusion_style(S) isa GenericFusion ? F4 : F4[1, 1, 1, 1]
end

function _rsymbol_from_cg_dense(a::S, b::S, c::S) where {S<:AbstractSector}
    T = symbol_eltype(S)
    N = sector_Nsymbol(a, b, c)
    if N == 0
        return fusion_style(S) isa GenericFusion ? zeros(T, 0, 0) : zero(T)
    end
    A = @view sector_cg_tensor(a, b, c)[:, :, 1, :] # (da, db, N)
    B = @view sector_cg_tensor(b, a, c)[:, :, 1, :] # (db, da, N)
    da, db, _ = size(A)
    Bp = permutedims(B, (2, 1, 3)) # (da, db, N)
    Rmat = transpose(reshape(A, da * db, N)) * conj.(reshape(Bp, da * db, N))
    R = Matrix{T}(Rmat)
    return fusion_style(S) isa GenericFusion ? R : R[1, 1]
end

# 4D Kronecker product along each axis (outer factor slow, inner factor fast, matching `kron`)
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

# ==============================================================================
# 1. SU2Sector (wraps PoCSU2GPU.SU2Irrep)
# ==============================================================================

struct SU2Sector <: AbstractSector
    irrep::PoCSU2GPU.SU2Irrep
end

SU2Sector(two_j::Int) = SU2Sector(PoCSU2GPU.SU2Irrep(two_j))
su2_from_spin(j::Real) = SU2Sector(PoCSU2GPU.irrep_from_spin(j))

fusion_style(::Type{SU2Sector}) = SimpleFusion()
braiding_style(::Type{SU2Sector}) = Bosonic()
has_dense_cg(::Type{SU2Sector}) = true
symbol_eltype(::Type{SU2Sector}) = Float64
fermion_parity(::SU2Sector) = 0

Base.:(==)(a::SU2Sector, b::SU2Sector) = a.irrep == b.irrep
Base.hash(a::SU2Sector, h::UInt) = hash(a.irrep, hash(:SU2Sector, h))
Base.isless(a::SU2Sector, b::SU2Sector) = isless(a.irrep, b.irrep)
Base.show(io::IO, a::SU2Sector) = show(io, a.irrep)

@inline sector_unit(::Type{SU2Sector}) = SU2Sector(PoCSU2GPU.unit(PoCSU2GPU.SU2Irrep))
@inline sector_dual(a::SU2Sector) = SU2Sector(PoCSU2GPU.dual(a.irrep))
@inline sector_dim(a::SU2Sector) = Float64(PoCSU2GPU.dim(a.irrep))
@inline sector_Nsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector) =
    PoCSU2GPU.is_allowed(a.irrep, b.irrep, c.irrep) ? 1 : 0
@inline sector_fusion(a::SU2Sector, b::SU2Sector) =
    SU2Sector[SU2Sector(c) for c in PoCSU2GPU.fusion_product(a.irrep, b.irrep)]
@inline sector_Fsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector, d::SU2Sector, e::SU2Sector, f::SU2Sector) =
    PoCSU2GPU.fsymbol(a.irrep, b.irrep, c.irrep, d.irrep, e.irrep, f.irrep)
@inline sector_Rsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector) =
    PoCSU2GPU.rsymbol(a.irrep, b.irrep, c.irrep)
@inline sector_fs_phase(a::SU2Sector) = PoCSU2GPU.fs_phase(a.irrep)
@inline sector_twist(a::SU2Sector) = PoCSU2GPU.twist(a.irrep)
@inline sector_Asymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector) =
    PoCSU2GPU.asymbol(a.irrep, b.irrep, c.irrep)
@inline sector_Bsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector) =
    PoCSU2GPU.bsymbol(a.irrep, b.irrep, c.irrep)
@inline sector_z_metric(a::SU2Sector) = PoCSU2GPU.z_metric(a.irrep)
function sector_cg_tensor(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    da = PoCSU2GPU.dim(a.irrep)
    db = PoCSU2GPU.dim(b.irrep)
    dc = PoCSU2GPU.dim(c.irrep)
    PoCSU2GPU.is_allowed(a.irrep, b.irrep, c.irrep) || return zeros(Float64, da, db, dc, 0)
    return reshape(PoCSU2GPU.fusion_tensor(a.irrep, b.irrep, c.irrep), da, db, dc, 1)
end

# ==============================================================================
# 2. O2Sector / CU1Sector (U(1) ⋊ Z_2 ≅ O(2), matching TensorKitSectors.CU1Irrep)
# ==============================================================================

"""
    O2Sector(two_j::Int, s::Int = ifelse(two_j > 0, 2, 0))

Irreps of O(2) ≅ U(1) ⋊ C (`CU1Irrep`), storing exact doubled U(1) charge `two_j >= 0`:
- `two_j == 0, s == 0`: trivial 1D irrep `0+` (dim 1)
- `two_j == 0, s == 1`: parity-odd 1D irrep `0-` (dim 1)
- `two_j > 0,  s == 2`: 2D doublet irrep `j = two_j / 2` (dim 2)
"""
struct O2Sector <: AbstractSector
    two_j::Int
    s::Int
    function O2Sector(two_j::Int, s::Int = ifelse(two_j > 0, 2, 0))
        if (two_j > 0 && s == 2) || (two_j == 0 && (s == 0 || s == 1))
            return new(two_j, s)
        end
        throw(ArgumentError("Invalid O2Sector(two_j=$two_j, s=$s)"))
    end
end

const CU1Sector = O2Sector

function o2_from_j(j::Real, s::Int = ifelse(j > 0, 2, 0))
    tj = round(Int, 2 * j)
    abs(2 * j - tj) <= 1e-12 || throw(ArgumentError("O(2) charge $j is not a valid half-integer"))
    return O2Sector(tj, s)
end

fusion_style(::Type{O2Sector}) = SimpleFusion()
braiding_style(::Type{O2Sector}) = Bosonic()
has_dense_cg(::Type{O2Sector}) = true
symbol_eltype(::Type{O2Sector}) = Float64
fermion_parity(::O2Sector) = 0

Base.:(==)(a::O2Sector, b::O2Sector) = a.two_j == b.two_j && a.s == b.s
Base.hash(a::O2Sector, h::UInt) = hash(a.s, hash(a.two_j, hash(:O2Sector, h)))
Base.isless(a::O2Sector, b::O2Sector) = (a.two_j < b.two_j) || (a.two_j == b.two_j && a.s < b.s)
function Base.show(io::IO, a::O2Sector)
    if a.two_j == 0
        print(io, "O2(0", a.s == 0 ? "+" : "-", ")")
    elseif iseven(a.two_j)
        print(io, "O2(", a.two_j ÷ 2, ")")
    else
        print(io, "O2(", a.two_j, "/2)")
    end
end

@inline sector_unit(::Type{O2Sector}) = O2Sector(0, 0)
@inline sector_dual(a::O2Sector) = a
@inline sector_dim(a::O2Sector) = a.two_j == 0 ? 1.0 : 2.0

function sector_Nsymbol(a::O2Sector, b::O2Sector, c::O2Sector)
    if c.s == 0
        return (a.two_j == b.two_j && ((a.s == 2 && b.s == 2) || (a.s == b.s))) ? 1 : 0
    elseif c.s == 1
        return (a.two_j == b.two_j && ((a.s == 2 && b.s == 2) || (a.s != b.s))) ? 1 : 0
    else
        return (c.two_j == a.two_j + b.two_j || c.two_j == abs(a.two_j - b.two_j)) ? 1 : 0
    end
end

function sector_fusion(a::O2Sector, b::O2Sector)
    if a.two_j == 0 && b.two_j == 0
        return O2Sector[O2Sector(0, xor(a.s, b.s))]
    elseif a.two_j == 0
        return O2Sector[b]
    elseif b.two_j == 0
        return O2Sector[a]
    elseif a == b
        return O2Sector[O2Sector(0, 0), O2Sector(0, 1), O2Sector(a.two_j + b.two_j, 2)]
    else
        return O2Sector[O2Sector(abs(a.two_j - b.two_j), 2), O2Sector(a.two_j + b.two_j, 2)]
    end
end

function sector_Fsymbol(
    a::O2Sector, b::O2Sector, c::O2Sector,
    d::O2Sector, e::O2Sector, f::O2Sector
)
    (sector_Nsymbol(a, b, e) == 1 && sector_Nsymbol(e, c, d) == 1 &&
     sector_Nsymbol(b, c, f) == 1 && sector_Nsymbol(a, f, d) == 1) || return 0.0

    op = O2Sector(0, 0)
    om = O2Sector(0, 1)

    (a == op || b == op || c == op) && return 1.0
    ((a == om && b == om) || (a == om && c == om) || (b == om && c == om)) && return 1.0

    if a == om
        d.two_j == 0 && return 1.0
        return (d.two_j == c.two_j - b.two_j) ? -1.0 : 1.0
    end
    if b == om
        return (d.two_j == abs(a.two_j - c.two_j)) ? -1.0 : 1.0
    end
    if c == om
        return (d.two_j == a.two_j - b.two_j) ? -1.0 : 1.0
    end

    # a, b, c all have two_j > 0
    s = sqrt(0.5)
    if a == b && b == c
        if d == a
            if e.two_j == 0
                if f.two_j == 0
                    return f.s == 1 ? -0.5 : 0.5
                else
                    return e.s == 1 ? -s : s
                end
            else
                return f.two_j == 0 ? s : 0.0
            end
        else
            return 1.0
        end
    end
    if a == b # != c
        if d == c
            if f.two_j == b.two_j + c.two_j
                return e.s == 1 ? -s : s
            else
                return s
            end
        else
            return 1.0
        end
    end
    if b == c
        if d == a
            if e.two_j == a.two_j + b.two_j
                return s
            else
                return f.s == 1 ? -s : s
            end
        else
            return 1.0
        end
    end
    if a == c
        if d == b
            return e.two_j == f.two_j ? 0.0 : 1.0
        else
            return d.s == 1 ? -1.0 : 1.0
        end
    end
    if d == om
        return b.two_j == a.two_j + c.two_j ? -1.0 : 1.0
    end
    return 1.0
end

@inline function sector_Rsymbol(a::O2Sector, b::O2Sector, c::O2Sector)
    sector_Nsymbol(a, b, c) == 0 && return 0.0
    return (c.s == 1 && a.two_j > 0) ? -1.0 : 1.0
end

@inline sector_fs_phase(::O2Sector) = 1.0
@inline sector_twist(::O2Sector) = 1.0
@inline sector_Asymbol(a::O2Sector, b::O2Sector, c::O2Sector) = default_Asymbol(a, b, c)
@inline sector_Bsymbol(a::O2Sector, b::O2Sector, c::O2Sector) = default_Bsymbol(a, b, c)
@inline sector_z_metric(a::O2Sector) = a.two_j == 0 ? ones(Float64, 1, 1) : [0.0 1.0; 1.0 0.0]

function sector_cg_tensor(a::O2Sector, b::O2Sector, c::O2Sector)
    da = round(Int, sector_dim(a))
    db = round(Int, sector_dim(b))
    dc = round(Int, sector_dim(c))
    Nabc = sector_Nsymbol(a, b, c)
    C = zeros(Float64, da, db, dc, Nabc)
    Nabc == 0 && return C
    if c.two_j == 0
        if a.two_j == 0 && b.two_j == 0
            C[1, 1, 1, 1] = 1.0
        else
            inv_sq2 = sqrt(0.5)
            C[1, 2, 1, 1] = inv_sq2
            C[2, 1, 1, 1] = c.s == 0 ? inv_sq2 : -inv_sq2
        end
    elseif a.two_j == 0
        C[1, 1, 1, 1] = 1.0
        C[1, 2, 2, 1] = a.s == 1 ? -1.0 : 1.0
    elseif b.two_j == 0
        C[1, 1, 1, 1] = 1.0
        C[2, 1, 2, 1] = b.s == 1 ? -1.0 : 1.0
    elseif c.two_j == a.two_j + b.two_j
        C[1, 1, 1, 1] = 1.0
        C[2, 2, 2, 1] = 1.0
    elseif c.two_j == a.two_j - b.two_j
        C[1, 2, 1, 1] = 1.0
        C[2, 1, 2, 1] = 1.0
    elseif c.two_j == b.two_j - a.two_j
        C[2, 1, 1, 1] = 1.0
        C[1, 2, 2, 1] = 1.0
    end
    return C
end

# ==============================================================================
# 3. DihedralSector{N} (D_N = Z_N ⋊ Z_2, e.g. D_3 ≅ S_3, D_4)
# ==============================================================================

"""
    DihedralSector{N}(j::Int, isodd::Bool = false)

Irreps of the dihedral group `D_N = Z_N ⋊ Z_2`:
- `j == 0`, `isodd ∈ {false, true}`: 1D irreps `A1` (`0+`) and `A2` (`0-`)
- `iseven(N) && 2*j == N`, `isodd ∈ {false, true}`: 1D irreps `B1` (`(N/2)+`) and `B2` (`(N/2)-`)
- `0 < 2*j < N`, `isodd == false`: 2D irreps `E_j`
"""
struct DihedralSector{N} <: AbstractSector
    j::Int
    isodd::Bool
    function DihedralSector{N}(j::Integer, isodd::Bool = false) where {N}
        (N isa Int && N >= 1) || throw(ArgumentError("DihedralSector{N} requires integer N >= 1, got $N"))
        ji = Int(j)
        (0 <= ji <= (N ÷ 2)) || throw(DomainError(ji, "DihedralSector{$N} requires 0 <= j <= $(N ÷ 2)"))
        (!isodd || ji == 0 || (iseven(N) && 2 * ji == N)) ||
            throw(DomainError((ji, isodd), "DihedralSector{$N} only allows isodd=true for 1D irreps"))
        return new{N}(ji, isodd)
    end
end

const D3Sector = DihedralSector{3}
const S3Sector = DihedralSector{3}
const D4Sector = DihedralSector{4}

fusion_style(::Type{DihedralSector{N}}) where {N} = N < 3 ? UniqueFusion() : SimpleFusion()
braiding_style(::Type{DihedralSector{N}}) where {N} = Bosonic()
has_dense_cg(::Type{DihedralSector{N}}) where {N} = true
symbol_eltype(::Type{DihedralSector{N}}) where {N} = Float64
fermion_parity(::DihedralSector) = 0

Base.:(==)(a::DihedralSector{N}, b::DihedralSector{N}) where {N} = a.j == b.j && a.isodd == b.isodd
Base.hash(a::DihedralSector{N}, h::UInt) where {N} = hash(a.isodd, hash(a.j, hash((:DihedralSector, N), h)))
Base.isless(a::DihedralSector{N}, b::DihedralSector{N}) where {N} =
    (a.j < b.j) || (a.j == b.j && isless(a.isodd, b.isodd))

function Base.show(io::IO, a::DihedralSector{N}) where {N}
    if a.j == 0 || (iseven(N) && 2 * a.j == N)
        print(io, "D", N, "(", a.j, a.isodd ? "-" : "+", ")")
    else
        print(io, "D", N, "(", a.j, ")")
    end
end

@inline sector_unit(::Type{DihedralSector{N}}) where {N} = DihedralSector{N}(0, false)
@inline sector_dual(a::DihedralSector{N}) where {N} = a
@inline sector_dim(a::DihedralSector{N}) where {N} = (a.j == 0 || 2 * a.j == N) ? 1.0 : 2.0

function all_dihedral_sectors(::Type{DihedralSector{N}}) where {N}
    res = DihedralSector{N}[DihedralSector{N}(0, false), DihedralSector{N}(0, true)]
    for j in 1:((N - 1) ÷ 2)
        push!(res, DihedralSector{N}(j, false))
    end
    if iseven(N)
        push!(res, DihedralSector{N}(N ÷ 2, false))
        push!(res, DihedralSector{N}(N ÷ 2, true))
    end
    return res
end

function sector_Nsymbol(a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N}) where {N}
    j_ok = (c.j == min(a.j + b.j, N - (a.j + b.j))) || (c.j == abs(a.j - b.j))
    s_ok = (sector_dim(c) != 1.0) || (sector_dim(a) != 1.0) || (xor(a.isodd, b.isodd) == c.isodd)
    return (j_ok && s_ok) ? 1 : 0
end

function sector_fusion(a::DihedralSector{N}, b::DihedralSector{N}) where {N}
    out = DihedralSector{N}[]
    for c in all_dihedral_sectors(DihedralSector{N})
        sector_Nsymbol(a, b, c) == 1 && push!(out, c)
    end
    return out
end

function sector_cg_tensor(a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N}) where {N}
    da = round(Int, sector_dim(a))
    db = round(Int, sector_dim(b))
    dc = round(Int, sector_dim(c))
    Nabc = sector_Nsymbol(a, b, c)
    C = zeros(Float64, da, db, dc, Nabc)
    Nabc == 0 && return C

    inv_sq2 = sqrt(0.5)
    if c.j == 0
        if (a.j == 0 && b.j == 0) || (2 * a.j == N && 2 * b.j == N)
            C[1, 1, 1, 1] = 1.0
        else
            C[1, 2, 1, 1] = inv_sq2
            C[2, 1, 1, 1] = c.isodd ? -inv_sq2 : inv_sq2
        end
    elseif 2 * c.j == N
        if (2 * a.j == N) || (2 * b.j == N)
            C[1, 1, 1, 1] = 1.0
        else
            C[1, 1, 1, 1] = inv_sq2
            C[2, 2, 1, 1] = c.isodd ? -inv_sq2 : inv_sq2
        end
    elseif a.j == 0
        C[1, 1, 1, 1] = 1.0
        C[1, 2, 2, 1] = a.isodd ? -1.0 : 1.0
    elseif b.j == 0
        C[1, 1, 1, 1] = 1.0
        C[2, 1, 2, 1] = b.isodd ? -1.0 : 1.0
    elseif 2 * a.j == N
        C[1, 1, 2, 1] = 1.0
        C[1, 2, 1, 1] = a.isodd ? -1.0 : 1.0
    elseif 2 * b.j == N
        C[1, 1, 2, 1] = 1.0
        C[2, 1, 1, 1] = b.isodd ? -1.0 : 1.0
    elseif c.j == a.j + b.j
        C[1, 1, 1, 1] = 1.0
        C[2, 2, 2, 1] = 1.0
    elseif c.j == N - (a.j + b.j)
        C[1, 1, 2, 1] = 1.0
        C[2, 2, 1, 1] = 1.0
    elseif c.j == a.j - b.j
        C[1, 2, 1, 1] = 1.0
        C[2, 1, 2, 1] = 1.0
    elseif c.j == b.j - a.j
        C[1, 2, 2, 1] = 1.0
        C[2, 1, 1, 1] = 1.0
    end
    return C
end

const _DN_FSYM_CACHE = Dict{Tuple{Int, NTuple{6, Tuple{Int, Bool}}}, Float64}()

function sector_Fsymbol(
    a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N},
    d::DihedralSector{N}, e::DihedralSector{N}, f::DihedralSector{N}
) where {N}
    (sector_Nsymbol(a, b, e) == 1 && sector_Nsymbol(e, c, d) == 1 &&
     sector_Nsymbol(b, c, f) == 1 && sector_Nsymbol(a, f, d) == 1) || return 0.0
    key = (N, ((a.j, a.isodd), (b.j, b.isodd), (c.j, c.isodd),
               (d.j, d.isodd), (e.j, e.isodd), (f.j, f.isodd)))
    return get!(_DN_FSYM_CACHE, key) do
        _fsymbol_from_cg_dense(a, b, c, d, e, f)
    end
end

@inline function sector_Rsymbol(a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N}) where {N}
    sector_Nsymbol(a, b, c) == 0 && return 0.0
    is_antisym = (c.j == 0) && c.isodd && !(a.j == 0 && b.j == 0) && !(2 * a.j == N && 2 * b.j == N)
    return is_antisym ? -1.0 : 1.0
end

@inline sector_fs_phase(::DihedralSector) = 1.0
@inline sector_twist(::DihedralSector) = 1.0
@inline sector_Asymbol(a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N}) where {N} =
    default_Asymbol(a, b, c)
@inline sector_Bsymbol(a::DihedralSector{N}, b::DihedralSector{N}, c::DihedralSector{N}) where {N} =
    default_Bsymbol(a, b, c)
@inline sector_z_metric(a::DihedralSector{N}) where {N} =
    sector_dim(a) == 1.0 ? ones(Float64, 1, 1) : [0.0 1.0; 1.0 0.0]

# ==============================================================================
# 4. SO4Sector (SO(4) ≅ (SU(2)_1 × SU(2)_2) / Z_2)
# ==============================================================================

"""
    SO4Sector(two_j1::Int, two_j2::Int)

Irreps of SO(4) ≅ (SU(2) × SU(2)) / Z_2, labeled by `(two_j1, two_j2)` with
`two_j1 >= 0`, `two_j2 >= 0`, and `iseven(two_j1 + two_j2)` (integer `j1 + j2`).
"""
struct SO4Sector <: AbstractSector
    two_j1::Int
    two_j2::Int
    function SO4Sector(two_j1::Int, two_j2::Int)
        (two_j1 >= 0 && two_j2 >= 0) ||
            throw(ArgumentError("SO4Sector requires two_j1 >= 0, two_j2 >= 0, got ($two_j1, $two_j2)"))
        iseven(two_j1 + two_j2) ||
            throw(ArgumentError("SO4Sector requires iseven(two_j1 + two_j2), got ($two_j1, $two_j2)"))
        return new(two_j1, two_j2)
    end
end

fusion_style(::Type{SO4Sector}) = SimpleFusion()
braiding_style(::Type{SO4Sector}) = Bosonic()
has_dense_cg(::Type{SO4Sector}) = true
symbol_eltype(::Type{SO4Sector}) = Float64
fermion_parity(::SO4Sector) = 0

Base.:(==)(a::SO4Sector, b::SO4Sector) = a.two_j1 == b.two_j1 && a.two_j2 == b.two_j2
Base.hash(a::SO4Sector, h::UInt) = hash(a.two_j2, hash(a.two_j1, hash(:SO4Sector, h)))
Base.isless(a::SO4Sector, b::SO4Sector) =
    (a.two_j1 + a.two_j2 < b.two_j1 + b.two_j2) ||
    (a.two_j1 + a.two_j2 == b.two_j1 + b.two_j2 && (a.two_j1 < b.two_j1 || (a.two_j1 == b.two_j1 && a.two_j2 < b.two_j2)))
function Base.show(io::IO, a::SO4Sector)
    s1 = iseven(a.two_j1) ? string(a.two_j1 ÷ 2) : "$(a.two_j1)/2"
    s2 = iseven(a.two_j2) ? string(a.two_j2 ÷ 2) : "$(a.two_j2)/2"
    print(io, "SO4(", s1, ", ", s2, ")")
end

@inline _so4_parts(a::SO4Sector) = (PoCSU2GPU.SU2Irrep(a.two_j1), PoCSU2GPU.SU2Irrep(a.two_j2))

@inline sector_unit(::Type{SO4Sector}) = SO4Sector(0, 0)
@inline sector_dual(a::SO4Sector) = a
@inline sector_dim(a::SO4Sector) = Float64((a.two_j1 + 1) * (a.two_j2 + 1))

@inline function sector_Nsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a)
    b1, b2 = _so4_parts(b)
    c1, c2 = _so4_parts(c)
    return (PoCSU2GPU.is_allowed(a1, b1, c1) && PoCSU2GPU.is_allowed(a2, b2, c2)) ? 1 : 0
end

function sector_fusion(a::SO4Sector, b::SO4Sector)
    a1, a2 = _so4_parts(a)
    b1, b2 = _so4_parts(b)
    out = SO4Sector[
        SO4Sector(c1.two_j, c2.two_j)
        for c1 in PoCSU2GPU.fusion_product(a1, b1)
        for c2 in PoCSU2GPU.fusion_product(a2, b2)
    ]
    return sort!(out)
end

@inline function sector_Fsymbol(
    a::SO4Sector, b::SO4Sector, c::SO4Sector,
    d::SO4Sector, e::SO4Sector, f::SO4Sector
)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    d1, d2 = _so4_parts(d); e1, e2 = _so4_parts(e); f1, f2 = _so4_parts(f)
    return PoCSU2GPU.fsymbol(a1, b1, c1, d1, e1, f1) * PoCSU2GPU.fsymbol(a2, b2, c2, d2, e2, f2)
end

@inline function sector_Rsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return PoCSU2GPU.rsymbol(a1, b1, c1) * PoCSU2GPU.rsymbol(a2, b2, c2)
end

@inline sector_fs_phase(a::SO4Sector) = 1.0 # (-1)^(two_j1 + two_j2) = +1 since sum is even
@inline sector_twist(::SO4Sector) = 1.0

@inline function sector_Asymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return PoCSU2GPU.asymbol(a1, b1, c1) * PoCSU2GPU.asymbol(a2, b2, c2)
end

@inline function sector_Bsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return PoCSU2GPU.bsymbol(a1, b1, c1) * PoCSU2GPU.bsymbol(a2, b2, c2)
end

function sector_z_metric(a::SO4Sector)
    a1, a2 = _so4_parts(a)
    return kron(PoCSU2GPU.z_metric(a1), PoCSU2GPU.z_metric(a2))
end

function sector_cg_tensor(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    da1, da2 = PoCSU2GPU.dim(a1), PoCSU2GPU.dim(a2)
    db1, db2 = PoCSU2GPU.dim(b1), PoCSU2GPU.dim(b2)
    dc1, dc2 = PoCSU2GPU.dim(c1), PoCSU2GPU.dim(c2)
    sector_Nsymbol(a, b, c) == 0 && return zeros(Float64, da1 * da2, db1 * db2, dc1 * dc2, 0)
    C1 = reshape(PoCSU2GPU.fusion_tensor(a1, b1, c1), da1, db1, dc1, 1)
    C2 = reshape(PoCSU2GPU.fusion_tensor(a2, b2, c2), da2, db2, dc2, 1)
    return _kron4(C1, C2)
end

# ==============================================================================
# 5. SU3Sector (Dynkin labels (p, q), GenericFusion with outer multiplicity)
# ==============================================================================

"""
    SU3Sector(p::Int, q::Int)

Irreps of SU(3) labeled by Dynkin labels `(p, q)` with `p >= 0, q >= 0`:
`1=(0,0), 3=(1,0), 3̄=(0,1), 6=(2,0), 6̄=(0,2), 8=(1,1), 10=(3,0), 10̄=(0,3), 27=(2,2)`.
Supports non-self-dual irreps (`dual((p,q)) = (q,p)`) and outer multiplicity
(`N^{(1,1)}_{(1,1),(1,1)} = 2`), with exact Gelfand-Tsetlin CG tensors and
derived rank-4 F-symbols, matrix R/A/B-symbols, and dual metrics.
"""
struct SU3Sector <: AbstractSector
    p::Int
    q::Int
    function SU3Sector(p::Integer, q::Integer)
        pi, qi = Int(p), Int(q)
        (pi >= 0 && qi >= 0) || throw(ArgumentError("SU3Sector requires p >= 0, q >= 0, got ($pi, $qi)"))
        return new(pi, qi)
    end
end

fusion_style(::Type{SU3Sector}) = GenericFusion()
braiding_style(::Type{SU3Sector}) = Bosonic()
has_dense_cg(::Type{SU3Sector}) = true
symbol_eltype(::Type{SU3Sector}) = Float64
fermion_parity(::SU3Sector) = 0

Base.:(==)(a::SU3Sector, b::SU3Sector) = a.p == b.p && a.q == b.q
Base.hash(a::SU3Sector, h::UInt) = hash(a.q, hash(a.p, hash(:SU3Sector, h)))
function Base.isless(a::SU3Sector, b::SU3Sector)
    da, db = _su3_int_dim(a), _su3_int_dim(b)
    da != db && return da < db
    (a.p + a.q != b.p + b.q) && return (a.p + a.q < b.p + b.q)
    return (a.p < b.p) || (a.p == b.p && a.q < b.q)
end
Base.show(io::IO, a::SU3Sector) = print(io, "SU3(", a.p, ",", a.q, ")")

@inline _su3_int_dim(a::SU3Sector) = ((a.p + 1) * (a.q + 1) * (a.p + a.q + 2)) ÷ 2
@inline sector_unit(::Type{SU3Sector}) = SU3Sector(0, 0)
@inline sector_dual(a::SU3Sector) = SU3Sector(a.q, a.p)
@inline sector_dim(a::SU3Sector) = Float64(_su3_int_dim(a))
@inline sector_twist(::SU3Sector) = 1.0

# Gelfand-Tsetlin representation data for SU(3) irrep (p, q)
struct _SU3GTData
    irrep::SU3Sector
    dim::Int
    patterns::Vector{NTuple{3, Int}}          # (m12, m22, m11) in descending canonical order (index 1 = HW)
    pat_to_idx::Dict{NTuple{3, Int}, Int}
    weights::Vector{Tuple{Int, Int}}          # (H1, H2) eigenvalues for each GT state
    E12::Matrix{Float64}                      # simple raising operator 1 (raises m11)
    E21::Matrix{Float64}                      # E12'
    E23::Matrix{Float64}                      # simple raising operator 2 (raises m12 or m22)
    E32::Matrix{Float64}                      # E23'
end

const _SU3_GT_CACHE = Dict{SU3Sector, _SU3GTData}()
const _SU3_FUSION_CACHE = Dict{Tuple{SU3Sector, SU3Sector}, Dict{SU3Sector, Int}}()
const _SU3_CG_CACHE = Dict{NTuple{3, SU3Sector}, Array{Float64, 4}}()
const _SU3_FSYM_CACHE = Dict{NTuple{6, SU3Sector}, Array{Float64, 4}}()
const _SU3_RSYM_CACHE = Dict{NTuple{3, SU3Sector}, Matrix{Float64}}()
const _SU3_Z_CACHE = Dict{SU3Sector, Matrix{Float64}}()
const _SU3_FS_PHASE_CACHE = Dict{SU3Sector, Float64}()

function _su3_gt_data(a::SU3Sector)
    return get!(_SU3_GT_CACHE, a) do
        p, q = a.p, a.q
        m13, m23, m33 = p + q, q, 0
        patterns = NTuple{3, Int}[]
        for m12 in m13:-1:m23
            for m22 in m23:-1:0
                for m11 in m12:-1:m22
                    push!(patterns, (m12, m22, m11))
                end
            end
        end
        d = length(patterns)
        pat_to_idx = Dict{NTuple{3, Int}, Int}()
        weights = Vector{Tuple{Int, Int}}(undef, d)
        for (idx, (m12, m22, m11)) in enumerate(patterns)
            pat_to_idx[(m12, m22, m11)] = idx
            h1 = 2 * m11 - m12 - m22
            h2 = 2 * (m12 + m22) - m11 - (p + 2 * q)
            weights[idx] = (h1, h2)
        end

        E12 = zeros(Float64, d, d)
        E23 = zeros(Float64, d, d)
        for (col, (m12, m22, m11)) in enumerate(patterns)
            # E12 raises m11 -> m11 + 1
            if m11 < m12
                row = pat_to_idx[(m12, m22, m11 + 1)]
                E12[row, col] = sqrt(Float64((m12 - m11) * (m11 - m22 + 1)))
            end
            # E23 raises m12 -> m12 + 1
            if m12 < m13
                row = pat_to_idx[(m12 + 1, m22, m11)]
                num = Float64((m13 - m12) * (m12 - m23 + 1) * (m12 - m33 + 2) * (m12 - m11 + 1))
                den = Float64((m12 - m22 + 1) * (m12 - m22 + 2))
                E23[row, col] = sqrt(num / den)
            end
            # E23 raises m22 -> m22 + 1
            if m22 < m23 && m22 < m11
                row = pat_to_idx[(m12, m22 + 1, m11)]
                num = Float64((m13 - m22 + 1) * (m23 - m22) * (m22 - m33 + 1) * (m11 - m22))
                den = Float64((m12 - m22 + 1) * (m12 - m22))
                E23[row, col] = sqrt(num / den)
            end
        end
        _SU3GTData(a, d, patterns, pat_to_idx, weights, E12, Matrix(transpose(E12)), E23, Matrix(transpose(E23)))
    end
end

# Exact Brauer-Klimyk (Weyl character) formula for SU(3) tensor product multiplicities
function _su3_fusion_dict(a::SU3Sector, b::SU3Sector)
    return get!(_SU3_FUSION_CACHE, (a, b)) do
        # Iterate over weights of the smaller irrep for efficiency
        lam, mu = _su3_int_dim(a) >= _su3_int_dim(b) ? (a, b) : (b, a)
        gt_mu = _su3_gt_data(mu)
        # Tally weight multiplicities in mu
        wmult = Dict{Tuple{Int, Int}, Int}()
        for w in gt_mu.weights
            wmult[w] = get(wmult, w, 0) + 1
        end
        acc = Dict{SU3Sector, Int}()
        for ((w1, w2), m) in wmult
            # gamma = lambda + w + rho, with rho = (1, 1)
            ga = lam.p + w1 + 1
            gb = lam.q + w2 + 1
            # 3-vector representation (x1, x2, x3) = (ga + gb, gb, 0)
            x1, x2, x3 = ga + gb, gb, 0
            (x1 == x2 || x2 == x3 || x1 == x3) && continue
            # Sort (x1, x2, x3) strictly descending and track permutation sign
            sgn = 1
            if x1 < x2
                x1, x2 = x2, x1
                sgn = -sgn
            end
            if x2 < x3
                x2, x3 = x3, x2
                sgn = -sgn
            end
            if x1 < x2
                x1, x2 = x2, x1
                sgn = -sgn
            end
            p3 = (x1 - x2) - 1
            q3 = (x2 - x3) - 1
            sec = SU3Sector(p3, q3)
            acc[sec] = get(acc, sec, 0) + sgn * m
        end
        filter!(kv -> kv.second > 0, acc)
        return acc
    end
end

@inline sector_Nsymbol(a::SU3Sector, b::SU3Sector, c::SU3Sector) = get(_su3_fusion_dict(a, b), c, 0)

function sector_fusion(a::SU3Sector, b::SU3Sector)
    return sort!(collect(keys(_su3_fusion_dict(a, b))))
end

# Canonicalize an orthonormal K x N basis V_null so its column space has a deterministic gauge
function _canonicalize_hw_basis(V::Matrix{Float64})
    K, N = size(V)
    N == 0 && return V
    # Select the first N linearly independent rows of V
    pivots = Int[]
    sub = zeros(Float64, 0, N)
    for r in 1:K
        row = V[r:r, :]
        if isempty(pivots)
            if norm(row) > 1e-10
                push!(pivots, r)
                sub = row
            end
        else
            cand = vcat(sub, row)
            if minimum(svdvals(cand)) > 1e-10
                push!(pivots, r)
                sub = cand
            end
        end
        length(pivots) == N && break
    end
    length(pivots) == N || error("Failed to find $N independent pivot rows in SU(3) HW nullspace")
    # Find orthogonal Q (N x N) such that sub * Q is lower triangular with positive diagonal
    F = qr(Matrix(transpose(sub)))
    Q = Matrix(F.Q)
    R = Matrix(F.R)
    for j in 1:N
        if R[j, j] < 0
            Q[:, j] .= -Q[:, j]
        end
    end
    return V * Q
end

function sector_cg_tensor(a::SU3Sector, b::SU3Sector, c::SU3Sector)
    N = sector_Nsymbol(a, b, c)
    da, db, dc = _su3_int_dim(a), _su3_int_dim(b), _su3_int_dim(c)
    N == 0 && return zeros(Float64, da, db, dc, 0)

    return get!(_SU3_CG_CACHE, (a, b, c)) do
        # Exact identity for trivial unit factors (guarantees exact triangle equations)
        if a.p == 0 && a.q == 0
            C = zeros(Float64, 1, db, dc, 1)
            for k in 1:dc
                C[1, k, k, 1] = 1.0
            end
            return C
        elseif b.p == 0 && b.q == 0
            C = zeros(Float64, da, 1, dc, 1)
            for k in 1:dc
                C[k, 1, k, 1] = 1.0
            end
            return C
        end

        gta = _su3_gt_data(a)
        gtb = _su3_gt_data(b)
        gtc = _su3_gt_data(c)

        # 1. Collect product basis pairs (ia, ib) with exact weight (c.p, c.q)
        hw_pairs = Tuple{Int, Int}[]
        for ia in 1:da
            w1a, w2a = gta.weights[ia]
            for ib in 1:db
                w1b, w2b = gtb.weights[ib]
                if w1a + w1b == c.p && w2a + w2b == c.q
                    push!(hw_pairs, (ia, ib))
                end
            end
        end
        K = length(hw_pairs)

        # Target weight subspaces for E12 (+2, -1) and E23 (-1, +2)
        t12_idx = Dict{Tuple{Int, Int}, Int}()
        t23_idx = Dict{Tuple{Int, Int}, Int}()
        for ia in 1:da
            w1a, w2a = gta.weights[ia]
            for ib in 1:db
                w1b, w2b = gtb.weights[ib]
                if w1a + w1b == c.p + 2 && w2a + w2b == c.q - 1
                    t12_idx[(ia, ib)] = length(t12_idx) + 1
                elseif w1a + w1b == c.p - 1 && w2a + w2b == c.q + 2
                    t23_idx[(ia, ib)] = length(t23_idx) + 1
                end
            end
        end

        M12 = zeros(Float64, length(t12_idx), K)
        M23 = zeros(Float64, length(t23_idx), K)
        for (col, (ia, ib)) in enumerate(hw_pairs)
            # E12^(a) ⊗ I_b + I_a ⊗ E12^(b)
            for ja in 1:da
                v = gta.E12[ja, ia]
                if v != 0.0
                    M12[t12_idx[(ja, ib)], col] += v
                end
            end
            for jb in 1:db
                v = gtb.E12[jb, ib]
                if v != 0.0
                    M12[t12_idx[(ia, jb)], col] += v
                end
            end
            # E23^(a) ⊗ I_b + I_a ⊗ E23^(b)
            for ja in 1:da
                v = gta.E23[ja, ia]
                if v != 0.0
                    M23[t23_idx[(ja, ib)], col] += v
                end
            end
            for jb in 1:db
                v = gtb.E23[jb, ib]
                if v != 0.0
                    M23[t23_idx[(ia, jb)], col] += v
                end
            end
        end

        A_hw = vcat(M12, M23)
        if isempty(A_hw)
            V_raw = Matrix{Float64}(I, K, K)
        else
            sv = svd(A_hw; full=true)
            # Nullspace = last N columns of sv.V (verify singular values vanish)
            V_raw = Matrix(sv.V[:, (K - N + 1):K])
            if size(A_hw, 1) >= K - N + 1
                max_null_sv = maximum(sv.S[(K - N + 1):min(size(A_hw, 1), K)]; init=0.0)
                max_null_sv < 1e-10 || error("SU(3) HW nullspace singular value too large: $max_null_sv for ($a, $b -> $c)")
            end
        end
        V_hw = _canonicalize_hw_basis(V_raw)

        # 2. Populate all dc states via exact GT lowering recursion
        # Apply E_op^(a⊗b) to a (da x db) matrix M: E_a * M + M * E_b^T
        C = zeros(Float64, da, db, dc, N)
        E21a, E21bT = gta.E21, Matrix(transpose(gtb.E21))
        E32a, E32bT = gta.E32, Matrix(transpose(gtb.E32))
        m13, m23 = c.p + c.q, c.q

        for mu in 1:N
            # Set highest-weight state (index 1 = (m13, m23, m13))
            hw_mat = zeros(Float64, da, db)
            for (k, (ia, ib)) in enumerate(hw_pairs)
                hw_mat[ia, ib] = V_hw[k, mu]
            end
            C[:, :, 1, mu] = hw_mat

            for m12 in m13:-1:m23
                for m22 in m23:-1:0
                    # Top SU(2) state (m11 = m12)
                    idx_top = gtc.pat_to_idx[(m12, m22, m12)]
                    if m12 == m13
                        if m22 < m23
                            idx_par = gtc.pat_to_idx[(m13, m22 + 1, m13)]
                            beta = gtc.E32[idx_top, idx_par]
                            P = @view C[:, :, idx_par, mu]
                            C[:, :, idx_top, mu] = (E32a * P + P * E32bT) ./ beta
                        end
                    else
                        idx_par = gtc.pat_to_idx[(m12 + 1, m22, m12)]
                        beta1 = gtc.E32[idx_top, idx_par]
                        P = @view C[:, :, idx_par, mu]
                        res = E32a * P + P * E32bT
                        if m22 > 0
                            idx_sib = gtc.pat_to_idx[(m12 + 1, m22 - 1, m12)]
                            beta2 = gtc.E32[idx_sib, idx_par]
                            if beta2 != 0.0
                                res .-= beta2 .* (@view C[:, :, idx_sib, mu])
                            end
                        end
                        C[:, :, idx_top, mu] = res ./ beta1
                    end

                    # Lower m11 via E21
                    for m11 in (m12 - 1):-1:m22
                        idx_cur = gtc.pat_to_idx[(m12, m22, m11)]
                        idx_par = gtc.pat_to_idx[(m12, m22, m11 + 1)]
                        alpha = gtc.E21[idx_cur, idx_par]
                        P = @view C[:, :, idx_par, mu]
                        C[:, :, idx_cur, mu] = (E21a * P + P * E21bT) ./ alpha
                    end
                end
            end
        end
        return C
    end
end

function sector_Fsymbol(
    a::SU3Sector, b::SU3Sector, c::SU3Sector,
    d::SU3Sector, e::SU3Sector, f::SU3Sector
)
    key = (a, b, c, d, e, f)
    return get!(_SU3_FSYM_CACHE, key) do
        _fsymbol_from_cg_dense(a, b, c, d, e, f)
    end
end

function sector_Rsymbol(a::SU3Sector, b::SU3Sector, c::SU3Sector)
    key = (a, b, c)
    return get!(_SU3_RSYM_CACHE, key) do
        _rsymbol_from_cg_dense(a, b, c)
    end
end

function sector_z_metric(a::SU3Sector)
    return get!(_SU3_Z_CACHE, a) do
        C = sector_cg_tensor(a, sector_dual(a), sector_unit(SU3Sector))
        sqrt(sector_dim(a)) .* C[:, :, 1, 1]
    end
end

function sector_fs_phase(a::SU3Sector)
    return get!(_SU3_FS_PHASE_CACHE, a) do
        u = sector_unit(SU3Sector)
        val = sector_Fsymbol(a, sector_dual(a), a, a, u, u)[1, 1, 1, 1]
        val >= 0.0 ? 1.0 : -1.0
    end
end

sector_Asymbol(a::SU3Sector, b::SU3Sector, c::SU3Sector) = default_Asymbol(a, b, c)
sector_Bsymbol(a::SU3Sector, b::SU3Sector, c::SU3Sector) = default_Bsymbol(a, b, c)

# ==============================================================================
# 6. FibonacciAnyon (SimpleFusion, Anyonic, has_dense_cg = false)
# ==============================================================================

const _FIB_PHI = Float64(MathConstants.golden)

struct FibonacciAnyon <: AbstractSector
    isunit::Bool
    FibonacciAnyon(isunit::Bool) = new(isunit)
    function FibonacciAnyon(s::Symbol)
        if s === :I || s === Symbol("1")
            return new(true)
        elseif s === :τ || s === :tau
            return new(false)
        else
            throw(ArgumentError("Unknown FibonacciAnyon symbol :$s (expected :I or :τ/:tau)"))
        end
    end
end

fusion_style(::Type{FibonacciAnyon}) = SimpleFusion()
braiding_style(::Type{FibonacciAnyon}) = Anyonic()
has_dense_cg(::Type{FibonacciAnyon}) = false
symbol_eltype(::Type{FibonacciAnyon}) = ComplexF64
fermion_parity(::FibonacciAnyon) = 0

Base.:(==)(a::FibonacciAnyon, b::FibonacciAnyon) = a.isunit == b.isunit
Base.hash(a::FibonacciAnyon, h::UInt) = hash(a.isunit, hash(:FibonacciAnyon, h))
Base.isless(a::FibonacciAnyon, b::FibonacciAnyon) = isless(!a.isunit, !b.isunit)
Base.show(io::IO, a::FibonacciAnyon) = print(io, "Fibonacci(", a.isunit ? ":I" : ":τ", ")")

@inline sector_unit(::Type{FibonacciAnyon}) = FibonacciAnyon(true)
@inline sector_dual(a::FibonacciAnyon) = a
@inline sector_dim(a::FibonacciAnyon) = a.isunit ? 1.0 : _FIB_PHI
@inline sector_Nsymbol(a::FibonacciAnyon, b::FibonacciAnyon, c::FibonacciAnyon) =
    (Int(a.isunit) + Int(b.isunit) + Int(c.isunit) != 2) ? 1 : 0

function sector_fusion(a::FibonacciAnyon, b::FibonacciAnyon)
    a.isunit && return FibonacciAnyon[b]
    b.isunit && return FibonacciAnyon[a]
    return FibonacciAnyon[FibonacciAnyon(true), FibonacciAnyon(false)]
end

function sector_Fsymbol(
    a::FibonacciAnyon, b::FibonacciAnyon, c::FibonacciAnyon,
    d::FibonacciAnyon, e::FibonacciAnyon, f::FibonacciAnyon
)
    (sector_Nsymbol(a, b, e) == 1 && sector_Nsymbol(e, c, d) == 1 &&
     sector_Nsymbol(b, c, f) == 1 && sector_Nsymbol(a, f, d) == 1) || return ComplexF64(0.0)
    if !a.isunit && !b.isunit && !c.isunit && !d.isunit
        if e.isunit && f.isunit
            return ComplexF64(1.0 / _FIB_PHI)
        elseif !e.isunit && !f.isunit
            return ComplexF64(-1.0 / _FIB_PHI)
        else
            return ComplexF64(1.0 / sqrt(_FIB_PHI))
        end
    end
    return ComplexF64(1.0)
end

function sector_Rsymbol(a::FibonacciAnyon, b::FibonacciAnyon, c::FibonacciAnyon)
    sector_Nsymbol(a, b, c) == 0 && return ComplexF64(0.0)
    (a.isunit || b.isunit) && return ComplexF64(1.0)
    return c.isunit ? cispi(-4 / 5) : cispi(3 / 5)
end

@inline sector_fs_phase(::FibonacciAnyon) = ComplexF64(1.0)
@inline sector_twist(a::FibonacciAnyon) = a.isunit ? ComplexF64(1.0) : cispi(4 / 5)
@inline sector_Asymbol(a::FibonacciAnyon, b::FibonacciAnyon, c::FibonacciAnyon) = default_Asymbol(a, b, c)
@inline sector_Bsymbol(a::FibonacciAnyon, b::FibonacciAnyon, c::FibonacciAnyon) = default_Bsymbol(a, b, c)
sector_z_metric(::FibonacciAnyon) = throw(ArgumentError("FibonacciAnyon is non-invertible anyonic (has_dense_cg == false)"))
sector_cg_tensor(::FibonacciAnyon, ::FibonacciAnyon, ::FibonacciAnyon) =
    throw(ArgumentError("FibonacciAnyon is non-invertible anyonic (has_dense_cg == false)"))

# ==============================================================================
# 7. IsingAnyon (SimpleFusion, Anyonic, has_dense_cg = false)
# ==============================================================================

struct IsingAnyon <: AbstractSector
    label::UInt8
    function IsingAnyon(label::UInt8)
        label <= 0x02 || throw(ArgumentError("Invalid IsingAnyon label $label"))
        return new(label)
    end
    function IsingAnyon(s::Symbol)
        if s === :I || s === Symbol("1")
            return new(0x00)
        elseif s === :σ || s === :sigma
            return new(0x01)
        elseif s === :ψ || s === :psi
            return new(0x02)
        else
            throw(ArgumentError("Unknown IsingAnyon symbol :$s (expected :I, :σ/:sigma, or :ψ/:psi)"))
        end
    end
end

@inline _ising_is_sigma(a::IsingAnyon) = isodd(a.label)

fusion_style(::Type{IsingAnyon}) = SimpleFusion()
braiding_style(::Type{IsingAnyon}) = Anyonic()
has_dense_cg(::Type{IsingAnyon}) = false
symbol_eltype(::Type{IsingAnyon}) = ComplexF64
fermion_parity(::IsingAnyon) = 0

Base.:(==)(a::IsingAnyon, b::IsingAnyon) = a.label == b.label
Base.hash(a::IsingAnyon, h::UInt) = hash(a.label, hash(:IsingAnyon, h))
Base.isless(a::IsingAnyon, b::IsingAnyon) = isless(a.label, b.label)
function Base.show(io::IO, a::IsingAnyon)
    s = a.label == 0x00 ? ":I" : (a.label == 0x01 ? ":σ" : ":ψ")
    print(io, "Ising(", s, ")")
end

@inline sector_unit(::Type{IsingAnyon}) = IsingAnyon(0x00)
@inline sector_dual(a::IsingAnyon) = a
@inline sector_dim(a::IsingAnyon) = _ising_is_sigma(a) ? sqrt(2.0) : 1.0

function sector_Nsymbol(a::IsingAnyon, b::IsingAnyon, c::IsingAnyon)
    nσ = Int(_ising_is_sigma(a)) + Int(_ising_is_sigma(b)) + Int(_ising_is_sigma(c))
    return (nσ == 2 || (nσ == 0 && xor(a.label, b.label, c.label) == 0x00)) ? 1 : 0
end

function sector_fusion(a::IsingAnyon, b::IsingAnyon)
    if _ising_is_sigma(a) && _ising_is_sigma(b)
        return IsingAnyon[IsingAnyon(0x00), IsingAnyon(0x02)]
    elseif _ising_is_sigma(a) || _ising_is_sigma(b)
        return IsingAnyon[IsingAnyon(0x01)]
    else
        return IsingAnyon[IsingAnyon(xor(a.label, b.label))]
    end
end

function sector_Fsymbol(
    a::IsingAnyon, b::IsingAnyon, c::IsingAnyon,
    d::IsingAnyon, e::IsingAnyon, f::IsingAnyon
)
    (sector_Nsymbol(a, b, e) == 1 && sector_Nsymbol(e, c, d) == 1 &&
     sector_Nsymbol(b, c, f) == 1 && sector_Nsymbol(a, f, d) == 1) || return ComplexF64(0.0)
    σ = IsingAnyon(0x01)
    ψ = IsingAnyon(0x02)
    if a == σ && b == σ && c == σ && d == σ
        return (e == ψ && f == ψ) ? ComplexF64(-sqrt(0.5)) : ComplexF64(sqrt(0.5))
    end
    if e == σ && f == σ
        if (a == σ && c == σ && b == ψ && d == ψ) || (a == ψ && c == ψ && b == σ && d == σ)
            return ComplexF64(-1.0)
        end
    end
    return ComplexF64(1.0)
end

function sector_Rsymbol(a::IsingAnyon, b::IsingAnyon, c::IsingAnyon)
    sector_Nsymbol(a, b, c) == 0 && return ComplexF64(0.0)
    I_sec = IsingAnyon(0x00)
    σ = IsingAnyon(0x01)
    ψ = IsingAnyon(0x02)
    if c == I_sec
        if a == σ && b == σ
            return cispi(-1 / 8)
        elseif a == ψ && b == ψ
            return ComplexF64(-1.0)
        end
    elseif c == σ && ((a == σ && b == ψ) || (a == ψ && b == σ))
        return ComplexF64(0.0, -1.0)
    elseif c == ψ && a == σ && b == σ
        return cispi(3 / 8)
    end
    return ComplexF64(1.0)
end

@inline sector_fs_phase(::IsingAnyon) = ComplexF64(1.0)
@inline function sector_twist(a::IsingAnyon)
    a.label == 0x00 && return ComplexF64(1.0)
    a.label == 0x01 && return cispi(1 / 8)
    return ComplexF64(-1.0)
end
@inline sector_Asymbol(a::IsingAnyon, b::IsingAnyon, c::IsingAnyon) = default_Asymbol(a, b, c)
@inline sector_Bsymbol(a::IsingAnyon, b::IsingAnyon, c::IsingAnyon) = default_Bsymbol(a, b, c)
sector_z_metric(::IsingAnyon) = throw(ArgumentError("IsingAnyon is non-invertible anyonic (has_dense_cg == false)"))
sector_cg_tensor(::IsingAnyon, ::IsingAnyon, ::IsingAnyon) =
    throw(ArgumentError("IsingAnyon is non-invertible anyonic (has_dense_cg == false)"))
