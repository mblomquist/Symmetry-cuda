# Exact SU(2) representation algebra pinned verbatim to TensorKitSectors.jl (542d1eedb185)
# and Condon-Shortley Clebsch-Gordan conventions.
#
# Notes:
# - Irreps are stored as exact doubled spin `two_j::Int >= 0` (so j = two_j / 2).
# - CG and Wigner 6j coefficients are signed square roots of exact `Rational{BigInt}`
#   values, evaluated via `sign * sqrt(Float64(r))` so j >= 57 never overflows Float64.

struct SU2Irrep
    two_j::Int
    function SU2Irrep(two_j::Int)
        two_j >= 0 || throw(ArgumentError("SU2Irrep requires two_j >= 0, got $two_j"))
        return new(two_j)
    end
end

"""Construct SU2Irrep from spin j (Integer or half-integer Float64/Rational)."""
function irrep_from_spin(j::Real)
    tj = round(Int, 2 * j)
    abs(2 * j - tj) <= 1e-12 || throw(ArgumentError("Spin $j is not a valid half-integer"))
    return SU2Irrep(tj)
end

Base.show(io::IO, s::SU2Irrep) = iseven(s.two_j) ? print(io, "SU2(", s.two_j ÷ 2, ")") : print(io, "SU2(", s.two_j, "/2)")
Base.isless(a::SU2Irrep, b::SU2Irrep) = isless(a.two_j, b.two_j)

@inline dim(s::SU2Irrep) = s.two_j + 1
@inline dual(s::SU2Irrep) = s
@inline unit(::Type{SU2Irrep}) = SU2Irrep(0)

"""Frobenius-Schur indicator/phase ν_j = (-1)^(2j) ∈ {+1, -1}."""
@inline fs_phase(s::SU2Irrep) = iseven(s.two_j) ? 1.0 : -1.0

"""Bosonic SU(2) ribbon twist θ_j = ν_j * R^{j,j}_0 = +1 for all j."""
@inline twist(::SU2Irrep) = 1.0

"""Triangle selection rule N^c_{a,b} ∈ {false, true} with Int overflow guard."""
function is_allowed(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    ta, tb, tc = Int128(a.two_j), Int128(b.two_j), Int128(c.two_j)
    return iseven(ta + tb + tc) && abs(ta - tb) <= tc <= ta + tb
end

"""All allowed fusion channels c ∈ a ⊗ b sorted ascending."""
function fusion_product(a::SU2Irrep, b::SU2Irrep)
    ta, tb = a.two_j, b.two_j
    hi, ov = Base.add_with_overflow(ta, tb)
    ov && throw(OverflowError("SU2Irrep fusion_product overflow for two_j=($ta, $tb)"))
    return [SU2Irrep(tc) for tc in abs(ta - tb):2:hi]
end

# Exact BigInt factorial cache for Racah sums
const _FACT_CACHE = Dict{Int, BigInt}(0 => big(1), 1 => big(1))
function _bigfact(n::Int)
    n < 0 && throw(ArgumentError("negative factorial $n"))
    return get!(_FACT_CACHE, n) do
        factorial(big(n))
    end
end

const _CG_CACHE = Dict{NTuple{6, Int}, Float64}()
const _W6J_CACHE = Dict{NTuple{6, Int}, Float64}()

"""
    cg_coeff(a, two_ma, b, two_mb, c, two_mc) -> Float64

Exact Condon-Shortley Clebsch-Gordan coefficient ⟨a, m_a; b, m_b | c, m_c⟩
where `two_m = 2m ∈ {-two_j, -two_j+2, ..., +two_j}`.
Computed via `Rational{BigInt}` squared magnitude to avoid Float64 factorial overflow.
"""
function cg_coeff(a::SU2Irrep, two_ma::Int, b::SU2Irrep, two_mb::Int, c::SU2Irrep, two_mc::Int)
    ta, tb, tc = a.two_j, b.two_j, c.two_j
    (two_ma + two_mb == two_mc) || return 0.0
    (abs(two_ma) <= ta && abs(two_mb) <= tb && abs(two_mc) <= tc) || return 0.0
    (iseven(ta + two_ma) && iseven(tb + two_mb) && iseven(tc + two_mc)) || return 0.0
    is_allowed(a, b, c) || return 0.0

    key = (ta, two_ma, tb, two_mb, tc, two_mc)
    return get!(_CG_CACHE, key) do
        j12_3 = (ta + tb - tc) ÷ 2
        j13_2 = (ta + tc - tb) ÷ 2
        j23_1 = (tb + tc - ta) ÷ 2
        s = (ta + tb + tc) ÷ 2

        pref_sq = (big(tc + 1) * _bigfact(j12_3) * _bigfact(j13_2) * _bigfact(j23_1)) // _bigfact(s + 1)
        m_fac = _bigfact((ta + two_ma) ÷ 2) * _bigfact((ta - two_ma) ÷ 2) *
                _bigfact((tb + two_mb) ÷ 2) * _bigfact((tb - two_mb) ÷ 2) *
                _bigfact((tc + two_mc) ÷ 2) * _bigfact((tc - two_mc) ÷ 2)

        kmin = max(0, (tb - tc - two_ma) ÷ 2, (ta - tc + two_mb) ÷ 2)
        kmax = min(j12_3, (ta - two_ma) ÷ 2, (tb + two_mb) ÷ 2)

        acc = big(0) // big(1)
        for k in kmin:kmax
            den = _bigfact(k) *
                  _bigfact(j12_3 - k) *
                  _bigfact((ta - two_ma) ÷ 2 - k) *
                  _bigfact((tb + two_mb) ÷ 2 - k) *
                  _bigfact((tc - tb + two_ma) ÷ 2 + k) *
                  _bigfact((tc - ta - two_mb) ÷ 2 + k)
            acc += (iseven(k) ? 1 : -1) // den
        end
        acc == 0 && return 0.0
        r = pref_sq * m_fac * acc * acc
        return (acc > 0 ? 1.0 : -1.0) * sqrt(Float64(r))
    end
end

function _tri_delta_sq(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    is_allowed(a, b, c) || return big(0) // big(1)
    ta, tb, tc = a.two_j, b.two_j, c.two_j
    return (_bigfact((ta + tb - tc) ÷ 2) *
            _bigfact((ta + tc - tb) ÷ 2) *
            _bigfact((tb + tc - ta) ÷ 2)) // _bigfact((ta + tb + tc) ÷ 2 + 1)
end

"""
    wigner6j(a, b, e, c, d, f) -> Float64

Exact Wigner 6j symbol {a b e; c d f} via Racah's exact Rational{BigInt} formula.
Safe against Float64 overflow even for high spins (e.g. j >= 60).
"""
function wigner6j(a::SU2Irrep, b::SU2Irrep, e::SU2Irrep, c::SU2Irrep, d::SU2Irrep, f::SU2Irrep)
    key = (a.two_j, b.two_j, e.two_j, c.two_j, d.two_j, f.two_j)
    return get!(_W6J_CACHE, key) do
        d1 = _tri_delta_sq(a, b, e)
        d2 = _tri_delta_sq(c, d, e)
        d3 = _tri_delta_sq(a, d, f)
        d4 = _tri_delta_sq(b, c, f)
        (d1 == 0 || d2 == 0 || d3 == 0 || d4 == 0) && return 0.0

        ta, tb, te, tc, td, tf = a.two_j, b.two_j, e.two_j, c.two_j, d.two_j, f.two_j
        tmin = max((ta + tb + te) ÷ 2, (tc + td + te) ÷ 2, (ta + td + tf) ÷ 2, (tb + tc + tf) ÷ 2)
        tmax = min((ta + tb + tc + td) ÷ 2, (ta + tc + te + tf) ÷ 2, (tb + td + te + tf) ÷ 2)

        acc = big(0) // big(1)
        for t in tmin:tmax
            num = (iseven(t) ? 1 : -1) * _bigfact(t + 1)
            den = _bigfact(t - (ta + tb + te) ÷ 2) *
                  _bigfact(t - (tc + td + te) ÷ 2) *
                  _bigfact(t - (ta + td + tf) ÷ 2) *
                  _bigfact(t - (tb + tc + tf) ÷ 2) *
                  _bigfact((ta + tb + tc + td) ÷ 2 - t) *
                  _bigfact((ta + tc + te + tf) ÷ 2 - t) *
                  _bigfact((tb + td + te + tf) ÷ 2 - t)
            acc += num // den
        end
        acc == 0 && return 0.0
        r = d1 * d2 * d3 * d4 * acc * acc
        return (acc > 0 ? 1.0 : -1.0) * sqrt(Float64(r))
    end
end

"""
    fsymbol(a, b, c, d, e, f) -> Float64

TensorKitSectors.jl exact F-symbol:
`[F^{a b c}_d]_{e, f} = (-1)^(a+b+c+d) * sqrt(d_e * d_f) * {a b e; c d f}`
mapping left-associated `|(a,b)e, c; d⟩` to right-associated `|a, (b,c)f; d⟩`.
"""
function fsymbol(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep, d::SU2Irrep, e::SU2Irrep, f::SU2Irrep)
    (is_allowed(a, b, e) && is_allowed(e, c, d) && is_allowed(b, c, f) && is_allowed(a, f, d)) || return 0.0
    ph = iseven((a.two_j + b.two_j + c.two_j + d.two_j) ÷ 2) ? 1.0 : -1.0
    return ph * sqrt(Float64(dim(e)) * Float64(dim(f))) * wigner6j(a, b, e, c, d, f)
end

"""
    rsymbol(a, b, c) -> Float64

Adjacent braiding symbol `R^{a,b}_c = (-1)^(a+b-c)` matching `TensorKitSectors.jl`.
"""
function rsymbol(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    is_allowed(a, b, c) || return 0.0
    return iseven((a.two_j + b.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""
    asymbol(a, b, c) -> Float64

Left-leg bending symbol `A^{a,b}_c = sqrt(d_a d_b / d_c) * ν_a * F(a, a, b, b, 0, c) = (-1)^(b-a-c)`
matching `TensorKitSectors.jl/src/sectors.jl:575`.
"""
function asymbol(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    is_allowed(a, b, c) || return 0.0
    return iseven((b.two_j - a.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""
    bsymbol(a, b, c) -> Float64

Right-leg bending symbol `B^{a,b}_c = sqrt(d_a d_b / d_c) * F(a, b, b, a, c, 0) = (-1)^(a+b-c)`
matching `TensorKitSectors.jl/src/sectors.jl:617`.
"""
function bsymbol(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    is_allowed(a, b, c) || return 0.0
    return iseven((a.two_j + b.two_j - c.two_j) ÷ 2) ? 1.0 : -1.0
end

"""
    z_metric(a::SU2Irrep) -> Matrix{Float64}

Dual isomorphism `Z^{(a)}_{k1, k2} = sqrt(d_a) * C^{0,0}_{a, m1; a, m2} = (-1)^(a - m1) δ_{m1, -m2}`
in descending magnetic basis `k = 1:dim(a) ↔ m = a + 1 - k` (`two_m = two_j - 2*(k - 1)`).
Satisfies `(Z^{(a)})^T = (Z^{(a)})^{-1} = ν_a Z^{(a)}` and `(Z^{(a)})^2 = ν_a I`.
"""
function z_metric(a::SU2Irrep)
    d = dim(a)
    Z = zeros(Float64, d, d)
    for k in 1:d
        two_m = a.two_j - 2 * (k - 1)
        k2 = d + 1 - k # corresponds to -two_m
        Z[k, k2] = iseven((a.two_j - two_m) ÷ 2) ? 1.0 : -1.0
    end
    return Z
end

"""
    fusion_tensor(a, b, c) -> Array{Float64, 3}

Exact CG tensor `C[ka, kb, kc] = ⟨a, m_a; b, m_b | c, m_c⟩` in descending magnetic basis,
matching `TensorKitSectors.fusiontensor(a, b, c)[:, :, :, 1]`.
"""
function fusion_tensor(a::SU2Irrep, b::SU2Irrep, c::SU2Irrep)
    da, db, dc = dim(a), dim(b), dim(c)
    C = zeros(Float64, da, db, dc)
    is_allowed(a, b, c) || return C
    for kc in 1:dc
        two_mc = c.two_j - 2 * (kc - 1)
        for kb in 1:db
            two_mb = b.two_j - 2 * (kb - 1)
            for ka in 1:da
                two_ma = a.two_j - 2 * (ka - 1)
                if two_ma + two_mb == two_mc
                    C[ka, kb, kc] = cg_coeff(a, two_ma, b, two_mb, c, two_mc)
                end
            end
        end
    end
    return C
end
