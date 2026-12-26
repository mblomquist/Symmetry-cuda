# Exact SU(2) and SO(4) ≅ (SU(2) × SU(2)) / Z_2 symmetry sectors.
#
# Conventions match TensorKitSectors.jl and Condon-Shortley Clebsch-Gordan conventions:
# - SU(2) irreps are stored as exact doubled spin `two_j::Int >= 0` (so j = two_j / 2).
# - CG and Wigner 6j coefficients are evaluated as signed square roots of exact
#   `Rational{BigInt}` values via `sign * sqrt(Float64(r))` so j >= 57 never overflows Float64.

# ==============================================================================
# 1. SU2Sector (SimpleFusion, Bosonic)
# ==============================================================================

struct SU2Sector <: AbstractSector
    two_j::Int
    function SU2Sector(two_j::Integer)
        tj = Int(two_j)
        tj >= 0 || throw(ArgumentError("SU2Sector requires two_j >= 0, got $tj"))
        return new(tj)
    end
end

fusion_style(::Type{SU2Sector}) = SimpleFusion()
braiding_style(::Type{SU2Sector}) = Bosonic()
has_dense_cg(::Type{SU2Sector}) = true
symbol_eltype(::Type{SU2Sector}) = Float64
fermion_parity(::SU2Sector) = 0

Base.:(==)(a::SU2Sector, b::SU2Sector) = a.two_j == b.two_j
Base.hash(a::SU2Sector, h::UInt) = hash(a.two_j, hash(:SU2Sector, h))
Base.isless(a::SU2Sector, b::SU2Sector) = isless(a.two_j, b.two_j)
Base.show(io::IO, s::SU2Sector) =
    iseven(s.two_j) ? print(io, "SU2(", s.two_j ÷ 2, ")") : print(io, "SU2(", s.two_j, "/2)")

@inline sector_unit(::Type{SU2Sector}) = SU2Sector(0)
@inline sector_dual(a::SU2Sector) = a
@inline sector_dim(a::SU2Sector) = Float64(a.two_j + 1)

"""Frobenius-Schur indicator/phase ν_j = (-1)^(2j) ∈ {+1, -1}."""
@inline sector_fs_phase(a::SU2Sector) = iseven(a.two_j) ? 1.0 : -1.0

"""Bosonic SU(2) ribbon twist θ_j = ν_j * R^{j,j}_0 = +1 for all j."""
@inline sector_twist(::SU2Sector) = 1.0

"""Triangle selection rule N^c_{a,b} ∈ {0, 1} with Int128 overflow guard."""
@inline function sector_Nsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    ta, tb, tc = Int128(a.two_j), Int128(b.two_j), Int128(c.two_j)
    return (iseven(ta + tb + tc) && abs(ta - tb) <= tc <= ta + tb) ? 1 : 0
end

"""All allowed fusion channels c ∈ a ⊗ b sorted ascending."""
function sector_fusion(a::SU2Sector, b::SU2Sector)
    ta, tb = a.two_j, b.two_j
    hi, ov = Base.add_with_overflow(ta, tb)
    ov && throw(OverflowError("SU2Sector fusion overflow for two_j=($ta, $tb)"))
    return SU2Sector[SU2Sector(tc) for tc in abs(ta - tb):2:hi]
end

# Exact BigInt factorial and symbol caches for Racah sums
const _SU2_FACT_CACHE = Dict{Int, BigInt}(0 => big(1), 1 => big(1))
function _su2_bigfact(n::Int)
    n < 0 && throw(ArgumentError("negative factorial $n"))
    return get!(_SU2_FACT_CACHE, n) do
        factorial(big(n))
    end
end

const _SU2_CG_CACHE = Dict{NTuple{6, Int}, Float64}()
const _SU2_W6J_CACHE = Dict{NTuple{6, Int}, Float64}()

"""Exact Condon-Shortley Clebsch-Gordan coefficient ⟨a, m_a; b, m_b | c, m_c⟩ via Rational{BigInt}."""
function _su2_cg_coeff(a::SU2Sector, two_ma::Int, b::SU2Sector, two_mb::Int, c::SU2Sector, two_mc::Int)
    ta, tb, tc = a.two_j, b.two_j, c.two_j
    (two_ma + two_mb == two_mc) || return 0.0
    (abs(two_ma) <= ta && abs(two_mb) <= tb && abs(two_mc) <= tc) || return 0.0
    (iseven(ta + two_ma) && iseven(tb + two_mb) && iseven(tc + two_mc)) || return 0.0
    sector_Nsymbol(a, b, c) == 1 || return 0.0

    key = (ta, two_ma, tb, two_mb, tc, two_mc)
    return get!(_SU2_CG_CACHE, key) do
        j12_3 = (ta + tb - tc) ÷ 2
        j13_2 = (ta + tc - tb) ÷ 2
        j23_1 = (tb + tc - ta) ÷ 2
        s = (ta + tb + tc) ÷ 2

        pref_sq = (big(tc + 1) * _su2_bigfact(j12_3) * _su2_bigfact(j13_2) * _su2_bigfact(j23_1)) // _su2_bigfact(s + 1)
        m_fac = _su2_bigfact((ta + two_ma) ÷ 2) * _su2_bigfact((ta - two_ma) ÷ 2) *
                _su2_bigfact((tb + two_mb) ÷ 2) * _su2_bigfact((tb - two_mb) ÷ 2) *
                _su2_bigfact((tc + two_mc) ÷ 2) * _su2_bigfact((tc - two_mc) ÷ 2)

        kmin = max(0, (tb - tc - two_ma) ÷ 2, (ta - tc + two_mb) ÷ 2)
        kmax = min(j12_3, (ta - two_ma) ÷ 2, (tb + two_mb) ÷ 2)

        acc = big(0) // big(1)
        for k in kmin:kmax
            den = _su2_bigfact(k) *
                  _su2_bigfact(j12_3 - k) *
                  _su2_bigfact((ta - two_ma) ÷ 2 - k) *
                  _su2_bigfact((tb + two_mb) ÷ 2 - k) *
                  _su2_bigfact((tc - tb + two_ma) ÷ 2 + k) *
                  _su2_bigfact((tc - ta - two_mb) ÷ 2 + k)
            acc += (iseven(k) ? 1 : -1) // den
        end
        acc == 0 && return 0.0
        r = pref_sq * m_fac * acc * acc
        return (acc > 0 ? 1.0 : -1.0) * sqrt(Float64(r))
    end
end

function _su2_tri_delta_sq(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    sector_Nsymbol(a, b, c) == 1 || return big(0) // big(1)
    ta, tb, tc = a.two_j, b.two_j, c.two_j
    return (_su2_bigfact((ta + tb - tc) ÷ 2) *
            _su2_bigfact((ta + tc - tb) ÷ 2) *
            _su2_bigfact((tb + tc - ta) ÷ 2)) // _su2_bigfact((ta + tb + tc) ÷ 2 + 1)
end

"""
    su2_wigner6j(a, b, e, c, d, f) -> Float64

Exact Wigner 6j symbol `{a b e; c d f}` via Racah's exact `Rational{BigInt}` formula.
Safe against Float64 overflow even for high spins (e.g. `j >= 60`).
"""
function su2_wigner6j(
    a::SU2Sector, b::SU2Sector, e::SU2Sector,
    c::SU2Sector, d::SU2Sector, f::SU2Sector
)
    key = (a.two_j, b.two_j, e.two_j, c.two_j, d.two_j, f.two_j)
    return get!(_SU2_W6J_CACHE, key) do
        d1 = _su2_tri_delta_sq(a, b, e)
        d2 = _su2_tri_delta_sq(c, d, e)
        d3 = _su2_tri_delta_sq(a, d, f)
        d4 = _su2_tri_delta_sq(b, c, f)
        (d1 == 0 || d2 == 0 || d3 == 0 || d4 == 0) && return 0.0

        ta, tb, te, tc, td, tf = a.two_j, b.two_j, e.two_j, c.two_j, d.two_j, f.two_j
        tmin = max((ta + tb + te) ÷ 2, (tc + td + te) ÷ 2, (ta + td + tf) ÷ 2, (tb + tc + tf) ÷ 2)
        tmax = min((ta + tb + tc + td) ÷ 2, (ta + tc + te + tf) ÷ 2, (tb + td + te + tf) ÷ 2)

        acc = big(0) // big(1)
        for t in tmin:tmax
            num = (iseven(t) ? 1 : -1) * _su2_bigfact(t + 1)
            den = _su2_bigfact(t - (ta + tb + te) ÷ 2) *
                  _su2_bigfact(t - (tc + td + te) ÷ 2) *
                  _su2_bigfact(t - (ta + td + tf) ÷ 2) *
                  _su2_bigfact(t - (tb + tc + tf) ÷ 2) *
                  _su2_bigfact((ta + tb + tc + td) ÷ 2 - t) *
                  _su2_bigfact((ta + tc + te + tf) ÷ 2 - t) *
                  _su2_bigfact((tb + td + te + tf) ÷ 2 - t)
            acc += num // den
        end
        acc == 0 && return 0.0
        r = d1 * d2 * d3 * d4 * acc * acc
        return (acc > 0 ? 1.0 : -1.0) * sqrt(Float64(r))
    end
end

"""TensorKitSectors.jl exact F-symbol `[F^{a b c}_d]_{e, f} = (-1)^(a+b+c+d) sqrt(d_e d_f) {a b e; c d f}`."""
function sector_Fsymbol(
    a::SU2Sector, b::SU2Sector, c::SU2Sector,
    d::SU2Sector, e::SU2Sector, f::SU2Sector
)
    (sector_Nsymbol(a, b, e) == 1 && sector_Nsymbol(e, c, d) == 1 &&
     sector_Nsymbol(b, c, f) == 1 && sector_Nsymbol(a, f, d) == 1) || return 0.0
    ph = iseven((a.two_j + b.two_j + c.two_j + d.two_j) ÷ 2) ? 1.0 : -1.0
    return ph * sqrt(sector_dim(e) * sector_dim(f)) * su2_wigner6j(a, b, e, c, d, f)
end

"""Adjacent braiding symbol `R^{a,b}_c = (-1)^(a+b-c)`."""
@inline function sector_Rsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    sector_Nsymbol(a, b, c) == 1 || return 0.0
    return iseven((a.two_j + b.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""Left-leg bending symbol `A^{a,b}_c = (-1)^(b-a-c)`."""
@inline function sector_Asymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    sector_Nsymbol(a, b, c) == 1 || return 0.0
    return iseven((b.two_j - a.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""Right-leg bending symbol `B^{a,b}_c = (-1)^(a+b-c)`."""
@inline function sector_Bsymbol(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    sector_Nsymbol(a, b, c) == 1 || return 0.0
    return iseven((a.two_j + b.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""Dual metric `Z^{(a)}_{k1, k2} = (-1)^(a - m1) δ_{m1, -m2}` in descending magnetic basis."""
function sector_z_metric(a::SU2Sector)
    d = a.two_j + 1
    Z = zeros(Float64, d, d)
    for k in 1:d
        two_m = a.two_j - 2 * (k - 1)
        k2 = d + 1 - k
        Z[k, k2] = iseven((a.two_j - two_m) ÷ 2) ? 1.0 : -1.0
    end
    return Z
end

"""Exact Condon-Shortley CG tensor `C[ka, kb, kc, 1] = ⟨a, m_a; b, m_b | c, m_c⟩`."""
function sector_cg_tensor(a::SU2Sector, b::SU2Sector, c::SU2Sector)
    da, db, dc = a.two_j + 1, b.two_j + 1, c.two_j + 1
    sector_Nsymbol(a, b, c) == 1 || return zeros(Float64, da, db, dc, 0)
    C = zeros(Float64, da, db, dc, 1)
    for kc in 1:dc
        two_mc = c.two_j - 2 * (kc - 1)
        for kb in 1:db
            two_mb = b.two_j - 2 * (kb - 1)
            for ka in 1:da
                two_ma = a.two_j - 2 * (ka - 1)
                if two_ma + two_mb == two_mc
                    C[ka, kb, kc, 1] = _su2_cg_coeff(a, two_ma, b, two_mb, c, two_mc)
                end
            end
        end
    end
    return C
end

# ==============================================================================
# 2. SO4Sector (SO(4) ≅ (SU(2)_1 × SU(2)_2) / Z_2, SimpleFusion, Bosonic)
# ==============================================================================

"""
    SO4Sector(two_j1::Int, two_j2::Int)

Irreps of SO(4) ≅ (SU(2) × SU(2)) / Z_2, labeled by `(two_j1, two_j2)` with
`two_j1 >= 0`, `two_j2 >= 0`, and `iseven(two_j1 + two_j2)` (integer `j1 + j2`).
"""
struct SO4Sector <: AbstractSector
    two_j1::Int
    two_j2::Int
    function SO4Sector(two_j1::Integer, two_j2::Integer)
        t1, t2 = Int(two_j1), Int(two_j2)
        (t1 >= 0 && t2 >= 0) ||
            throw(ArgumentError("SO4Sector requires two_j1 >= 0, two_j2 >= 0, got ($t1, $t2)"))
        iseven(t1 + t2) ||
            throw(ArgumentError("SO4Sector requires iseven(two_j1 + two_j2), got ($t1, $t2)"))
        return new(t1, t2)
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

@inline _so4_parts(a::SO4Sector) = (SU2Sector(a.two_j1), SU2Sector(a.two_j2))

@inline sector_unit(::Type{SO4Sector}) = SO4Sector(0, 0)
@inline sector_dual(a::SO4Sector) = a
@inline sector_dim(a::SO4Sector) = Float64((a.two_j1 + 1) * (a.two_j2 + 1))

@inline function sector_Nsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a)
    b1, b2 = _so4_parts(b)
    c1, c2 = _so4_parts(c)
    return (sector_Nsymbol(a1, b1, c1) == 1 && sector_Nsymbol(a2, b2, c2) == 1) ? 1 : 0
end

function sector_fusion(a::SO4Sector, b::SO4Sector)
    a1, a2 = _so4_parts(a)
    b1, b2 = _so4_parts(b)
    out = SO4Sector[
        SO4Sector(c1.two_j, c2.two_j)
        for c1 in sector_fusion(a1, b1)
        for c2 in sector_fusion(a2, b2)
    ]
    return sort!(out)
end

@inline function sector_Fsymbol(
    a::SO4Sector, b::SO4Sector, c::SO4Sector,
    d::SO4Sector, e::SO4Sector, f::SO4Sector
)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    d1, d2 = _so4_parts(d); e1, e2 = _so4_parts(e); f1, f2 = _so4_parts(f)
    return sector_Fsymbol(a1, b1, c1, d1, e1, f1) * sector_Fsymbol(a2, b2, c2, d2, e2, f2)
end

@inline function sector_Rsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return sector_Rsymbol(a1, b1, c1) * sector_Rsymbol(a2, b2, c2)
end

@inline sector_fs_phase(::SO4Sector) = 1.0 # (-1)^(two_j1 + two_j2) = +1 since sum is even
@inline sector_twist(::SO4Sector) = 1.0

@inline function sector_Asymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return sector_Asymbol(a1, b1, c1) * sector_Asymbol(a2, b2, c2)
end

@inline function sector_Bsymbol(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    return sector_Bsymbol(a1, b1, c1) * sector_Bsymbol(a2, b2, c2)
end

function sector_z_metric(a::SO4Sector)
    a1, a2 = _so4_parts(a)
    return kron(sector_z_metric(a1), sector_z_metric(a2))
end

function sector_cg_tensor(a::SO4Sector, b::SO4Sector, c::SO4Sector)
    a1, a2 = _so4_parts(a); b1, b2 = _so4_parts(b); c1, c2 = _so4_parts(c)
    sector_Nsymbol(a, b, c) == 0 && return zeros(
        Float64,
        (a.two_j1 + 1) * (a.two_j2 + 1),
        (b.two_j1 + 1) * (b.two_j2 + 1),
        (c.two_j1 + 1) * (c.two_j2 + 1),
        0
    )
    return _kron4(sector_cg_tensor(a1, b1, c1), sector_cg_tensor(a2, b2, c2))
end
