using LinearAlgebra
using Printf
using Random
using Test
using PoCSU2GPU
using SymmetriesGPU

const SG = SymmetriesGPU
const TOL = 1e-12
const TRUNC_TOL = 1e-11

# Track global test counts and maximum errors across categories
mutable struct AuditStats
    passed::Int
    failed::Int
    max_err_basic::Float64
    max_err_permute::Float64
    max_err_contract_cpu::Float64
    max_err_contract_gpu::Float64
    max_err_ptrace::Float64
    max_err_svd::Float64
    max_err_anyon::Float64
    sector_max_err::Dict{String, Float64}
    failures::Vector{String}
end

const STATS = AuditStats(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Dict{String, Float64}(), String[])

function record_err!(sec_name::String, category::Symbol, err::Float64)
    STATS.sector_max_err[sec_name] = max(get(STATS.sector_max_err, sec_name, 0.0), err)
    if category === :basic
        STATS.max_err_basic = max(STATS.max_err_basic, err)
    elseif category === :permute
        STATS.max_err_permute = max(STATS.max_err_permute, err)
    elseif category === :contract_cpu
        STATS.max_err_contract_cpu = max(STATS.max_err_contract_cpu, err)
    elseif category === :contract_gpu
        STATS.max_err_contract_gpu = max(STATS.max_err_contract_gpu, err)
    elseif category === :ptrace
        STATS.max_err_ptrace = max(STATS.max_err_ptrace, err)
    elseif category === :svd
        STATS.max_err_svd = max(STATS.max_err_svd, err)
    elseif category === :anyon
        STATS.max_err_anyon = max(STATS.max_err_anyon, err)
    end
end

function check_err!(sec_name::String, category::Symbol, label::String, err::Real, tol::Float64=TOL)
    e = Float64(err)
    record_err!(sec_name, category, e)
    ok = isfinite(e) && e < tol
    if ok
        STATS.passed += 1
    else
        STATS.failed += 1
        msg = @sprintf("FAIL [%s | %s | %s]: err=%.3e >= tol=%.1e", sec_name, string(category), label, e, tol)
        push!(STATS.failures, msg)
        println("\n  ", msg)
        flush(stdout)
    end
    @test ok
    return ok
end

function check_cond!(sec_name::String, label::String, cond::Bool)
    if cond
        STATS.passed += 1
    else
        STATS.failed += 1
        msg = "FAIL [$sec_name | $label]: condition evaluated to false"
        push!(STATS.failures, msg)
        println("\n  ", msg)
        flush(stdout)
    end
    @test cond
    return cond
end

function check_throws!(sec_name::String, label::String, ::Type{E}, f::Function) where {E<:Exception}
    threw = false
    try
        f()
    catch ex
        threw = ex isa E
        if !threw
            println("\n  FAIL [$sec_name | $label]: expected $E, got $(typeof(ex)): $ex")
        end
    end
    return check_cond!(sec_name, label, threw)
end

# ------------------------------------------------------------------------------
# Reference Dense Helpers & Alignment Verifier
# ------------------------------------------------------------------------------

function verify_tensor_alignment(sec_name::String, t::SG.SymTensor{S, T}) where {S, T}
    eff_align = PoCSU2GPU.effective_alignment(t.req_align, T)
    base = UInt(pointer(t.arena))
    all_ok = true
    for bm in t.blocks
        PoCSU2GPU.assert_physical_alignment(t.arena, bm.byte_offset, bm.nbytes)
        if bm.nbytes > 0
            phys = base + UInt(bm.byte_offset)
            all_ok &= (phys % UInt(eff_align) == 0) && (phys % UInt(128) == 0)
        end
    end
    check_cond!(sec_name, "128B physical alignment", all_ok)
    return all_ok
end

function sym_identity(::Type{T}, V::SG.SymSpace{S}) where {S<:SG.AbstractSector, T<:Number}
    id = SG.SymTensor{S, T}(SG.SymSpace{S}[V], SG.SymSpace{S}[V]; zero_init=true)
    for bm in id.blocks
        if bm.f_cod == bm.f_dom
            M = SG.sym_block_matrix(id, bm)
            for i in 1:min(size(M)...)
                M[i, i] = one(T)
            end
        end
    end
    return id
end

function sym_identity(::Type{T}, spaces::Vector{SG.SymSpace{S}}) where {S<:SG.AbstractSector, T<:Number}
    id = SG.SymTensor{S, T}(copy(spaces), copy(spaces); zero_init=true)
    for bm in id.blocks
        if bm.f_cod == bm.f_dom
            M = SG.sym_block_matrix(id, bm)
            for i in 1:min(size(M)...)
                M[i, i] = one(T)
            end
        end
    end
    return id
end

"""Dense reference for `sym_contract_general(A, B, legsA, legsB)` (exact for both Bosonic and Fermionic)."""
function dense_contract_general_ref(
    A::SG.SymTensor{S}, B::SG.SymTensor{S}, legsA::Vector{Int}, legsB::Vector{Int}
) where {S<:SG.AbstractSector}
    dA = SG.sym_to_dense(A)
    dB = SG.sym_to_dense(B)
    NA, NB = SG.sym_rank(A), SG.sym_rank(B)
    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]

    dA_ord = SG.sym_fermionic_permute_dense(dA, A.codomain, A.domain, openA, legsA)
    dB_ord = SG.sym_fermionic_permute_dense(dB, B.codomain, B.domain, legsB, openB)

    szA = size(dA_ord)
    szB = size(dB_ord)
    n_openA = length(openA)
    n_mid = length(legsA)

    d_openA = n_openA == 0 ? 1 : prod(szA[1:n_openA])
    d_midA = n_mid == 0 ? 1 : prod(szA[(n_openA + 1):end])
    d_midB = n_mid == 0 ? 1 : prod(szB[1:n_mid])
    d_openB = (NB - n_mid) == 0 ? 1 : prod(szB[(n_mid + 1):end])
    @assert d_midA == d_midB

    C_mat = reshape(dA_ord, d_openA, d_midA) * reshape(dB_ord, d_midB, d_openB)
    out_shape = (szA[1:n_openA]..., szB[(n_mid + 1):end]...)
    if isempty(out_shape)
        out0 = Array{eltype(C_mat), 0}(undef)
        out0[] = C_mat[1, 1]
        return out0
    end
    return reshape(C_mat, out_shape...)
end

"""Direct naive dense contraction (bosonic check without sym_fermionic_permute_dense)."""
function dense_contract_naive(dA::AbstractArray, dB::AbstractArray, legsA::Vector{Int}, legsB::Vector{Int})
    NA, NB = ndims(dA), ndims(dB)
    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]
    pA = permutedims(dA, vcat(openA, legsA))
    pB = permutedims(dB, vcat(legsB, openB))
    szA, szB = size(pA), size(pB)
    n_openA, n_mid = length(openA), length(legsA)
    d_openA = n_openA == 0 ? 1 : prod(szA[1:n_openA])
    d_mid = n_mid == 0 ? 1 : prod(szA[(n_openA + 1):end])
    d_openB = (NB - n_mid) == 0 ? 1 : prod(szB[(n_mid + 1):end])
    C_mat = reshape(pA, d_openA, d_mid) * reshape(pB, d_mid, d_openB)
    out_shape = (szA[1:n_openA]..., szB[(n_mid + 1):end]...)
    if isempty(out_shape)
        out0 = Array{eltype(C_mat), 0}(undef)
        out0[] = C_mat[1, 1]
        return out0
    end
    return reshape(C_mat, out_shape...)
end

"""Dense reference for `sym_partial_trace(t, cod_leg, dom_leg)` (exact for Bosonic and Fermionic)."""
function dense_partial_trace_ref(t::SG.SymTensor{S}, cod_leg::Int, dom_leg::Int) where {S<:SG.AbstractSector}
    N1, N2 = SG.sym_ncod(t), SG.sym_ndom(t)
    p_cod = vcat([k for k in 1:N1 if k != cod_leg], [cod_leg])
    p_dom = vcat([N1 + k for k in 1:N2 if k != dom_leg], [N1 + dom_leg])
    d_ord = SG.sym_fermionic_permute_dense(SG.sym_to_dense(t), t.codomain, t.domain, p_cod, p_dom)
    sz = size(d_ord)
    d_tr = sz[N1]
    @assert d_tr == sz[N1 + N2]
    d_cod_sub = N1 == 1 ? 1 : prod(sz[1:(N1 - 1)])
    d_dom_sub = N2 == 1 ? 1 : prod(sz[(N1 + 1):(N1 + N2 - 1)])
    arr4 = reshape(d_ord, d_cod_sub, d_tr, d_dom_sub, d_tr)
    res2 = zeros(eltype(d_ord), d_cod_sub, d_dom_sub)
    for i in 1:d_tr
        res2 .+= view(arr4, :, i, :, i)
    end
    out_shape = (sz[1:(N1 - 1)]..., sz[(N1 + 1):(N1 + N2 - 1)]...)
    if isempty(out_shape)
        out0 = Array{eltype(res2), 0}(undef)
        out0[] = res2[1, 1]
        return out0
    end
    return reshape(res2, out_shape...)
end

function has_any_nan(t::SG.SymTensor)
    for bm in t.blocks
        any(isnan, SG.sym_block_matrix(t, bm)) && return true
    end
    return false
end

# ------------------------------------------------------------------------------
# Symmetry Sector Fixtures (ALL 14 Symmetry Classes)
# ------------------------------------------------------------------------------

struct SectorFixture{S<:SG.AbstractSector}
    name::String
    V1::SG.SymSpace{S}      # non-dual
    V2::SG.SymSpace{S}      # dual (mixed isdual=true!)
    V3::SG.SymSpace{S}      # non-dual
    V4::SG.SymSpace{S}      # dual
    V_small::SG.SymSpace{S} # subset space to force zero_fill_blocks
end

function build_dense_fixtures()
    return Any[
        SectorFixture(
            "TrivialSector",
            SG.SymSpace([SG.TrivialSector() => 2]; isdual=false),
            SG.SymSpace([SG.TrivialSector() => 3]; isdual=true),
            SG.SymSpace([SG.TrivialSector() => 2]; isdual=false),
            SG.SymSpace([SG.TrivialSector() => 2]; isdual=true),
            SG.SymSpace([SG.TrivialSector() => 1]; isdual=false),
        ),
        SectorFixture(
            "Z2Sector",
            SG.SymSpace([SG.Z2Sector(0) => 2, SG.Z2Sector(1) => 2]; isdual=false),
            SG.SymSpace([SG.Z2Sector(0) => 1, SG.Z2Sector(1) => 2]; isdual=true),
            SG.SymSpace([SG.Z2Sector(0) => 2, SG.Z2Sector(1) => 1]; isdual=false),
            SG.SymSpace([SG.Z2Sector(0) => 1, SG.Z2Sector(1) => 2]; isdual=true),
            SG.SymSpace([SG.Z2Sector(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "Z3Sector",
            SG.SymSpace([SG.Z3Sector(0) => 1, SG.Z3Sector(1) => 2, SG.Z3Sector(2) => 1]; isdual=false),
            SG.SymSpace([SG.Z3Sector(0) => 1, SG.Z3Sector(1) => 1, SG.Z3Sector(2) => 2]; isdual=true),
            SG.SymSpace([SG.Z3Sector(0) => 2, SG.Z3Sector(1) => 1, SG.Z3Sector(2) => 1]; isdual=false),
            SG.SymSpace([SG.Z3Sector(0) => 1, SG.Z3Sector(1) => 2, SG.Z3Sector(2) => 1]; isdual=true),
            SG.SymSpace([SG.Z3Sector(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "U1Sector",
            SG.SymSpace([SG.U1Sector(-1) => 1, SG.U1Sector(0) => 2, SG.U1Sector(1) => 1]; isdual=false),
            SG.SymSpace([SG.U1Sector(-1) => 2, SG.U1Sector(0) => 1, SG.U1Sector(1) => 1]; isdual=true),
            SG.SymSpace([SG.U1Sector(0) => 1, SG.U1Sector(1) => 2, SG.U1Sector(2) => 1]; isdual=false),
            SG.SymSpace([SG.U1Sector(-1) => 1, SG.U1Sector(0) => 1, SG.U1Sector(1) => 2]; isdual=true),
            SG.SymSpace([SG.U1Sector(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "FermionParity",
            SG.SymSpace([SG.FermionParity(0) => 2, SG.FermionParity(1) => 2]; isdual=false),
            SG.SymSpace([SG.FermionParity(0) => 1, SG.FermionParity(1) => 2]; isdual=true),
            SG.SymSpace([SG.FermionParity(0) => 2, SG.FermionParity(1) => 1]; isdual=false),
            SG.SymSpace([SG.FermionParity(0) => 1, SG.FermionParity(1) => 2]; isdual=true),
            SG.SymSpace([SG.FermionParity(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "FermionNumber",
            SG.SymSpace([SG.FermionNumber(-1) => 1, SG.FermionNumber(0) => 1, SG.FermionNumber(1) => 2]; isdual=false),
            SG.SymSpace([SG.FermionNumber(-1) => 1, SG.FermionNumber(0) => 2, SG.FermionNumber(1) => 1]; isdual=true),
            SG.SymSpace([SG.FermionNumber(0) => 1, SG.FermionNumber(1) => 1, SG.FermionNumber(2) => 1]; isdual=false),
            SG.SymSpace([SG.FermionNumber(-1) => 1, SG.FermionNumber(0) => 1, SG.FermionNumber(1) => 2]; isdual=true),
            SG.SymSpace([SG.FermionNumber(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "HubbardSU2",
            SG.SymSpace([SG.HubbardSU2(0, 0) => 1, SG.HubbardSU2(1, 1) => 2, SG.HubbardSU2(2, 0) => 1]; isdual=false),
            SG.SymSpace([SG.HubbardSU2(0, 0) => 1, SG.HubbardSU2(1, 1) => 1, SG.HubbardSU2(-1, 1) => 1]; isdual=true),
            SG.SymSpace([SG.HubbardSU2(0, 0) => 1, SG.HubbardSU2(1, 1) => 1, SG.HubbardSU2(2, 0) => 1]; isdual=false),
            SG.SymSpace([SG.HubbardSU2(0, 0) => 1, SG.HubbardSU2(1, 1) => 1, SG.HubbardSU2(2, 0) => 1]; isdual=true),
            SG.SymSpace([SG.HubbardSU2(0, 0) => 1]; isdual=false),
        ),
        SectorFixture(
            "SU2Sector",
            SG.SymSpace([SG.SU2Sector(0) => 1, SG.SU2Sector(1) => 2, SG.SU2Sector(2) => 1]; isdual=false),
            SG.SymSpace([SG.SU2Sector(0) => 1, SG.SU2Sector(1) => 1, SG.SU2Sector(2) => 1]; isdual=true),
            SG.SymSpace([SG.SU2Sector(0) => 1, SG.SU2Sector(1) => 2]; isdual=false),
            SG.SymSpace([SG.SU2Sector(1) => 1, SG.SU2Sector(2) => 1]; isdual=true),
            SG.SymSpace([SG.SU2Sector(0) => 1]; isdual=false),
        ),
        SectorFixture(
            "O2Sector",
            SG.SymSpace([SG.O2Sector(0, 0) => 1, SG.O2Sector(0, 1) => 1, SG.O2Sector(2, 2) => 2]; isdual=false),
            SG.SymSpace([SG.O2Sector(0, 0) => 1, SG.O2Sector(0, 1) => 1, SG.O2Sector(2, 2) => 1]; isdual=true),
            SG.SymSpace([SG.O2Sector(0, 1) => 1, SG.O2Sector(2, 2) => 1, SG.O2Sector(4, 2) => 1]; isdual=false),
            SG.SymSpace([SG.O2Sector(0, 0) => 1, SG.O2Sector(2, 2) => 1]; isdual=true),
            SG.SymSpace([SG.O2Sector(0, 0) => 1]; isdual=false),
        ),
        SectorFixture(
            "D3Sector",
            SG.SymSpace([SG.D3Sector(0, false) => 1, SG.D3Sector(0, true) => 1, SG.D3Sector(1, false) => 2]; isdual=false),
            SG.SymSpace([SG.D3Sector(0, false) => 1, SG.D3Sector(0, true) => 1, SG.D3Sector(1, false) => 1]; isdual=true),
            SG.SymSpace([SG.D3Sector(0, false) => 1, SG.D3Sector(1, false) => 2]; isdual=false),
            SG.SymSpace([SG.D3Sector(0, true) => 1, SG.D3Sector(1, false) => 1]; isdual=true),
            SG.SymSpace([SG.D3Sector(0, false) => 1]; isdual=false),
        ),
        SectorFixture(
            "SO4Sector",
            SG.SymSpace([SG.SO4Sector(0, 0) => 1, SG.SO4Sector(1, 1) => 1, SG.SO4Sector(2, 0) => 1]; isdual=false),
            SG.SymSpace([SG.SO4Sector(0, 0) => 1, SG.SO4Sector(1, 1) => 1]; isdual=true),
            SG.SymSpace([SG.SO4Sector(0, 0) => 1, SG.SO4Sector(1, 1) => 1, SG.SO4Sector(0, 2) => 1]; isdual=false),
            SG.SymSpace([SG.SO4Sector(0, 0) => 1, SG.SO4Sector(1, 1) => 1]; isdual=true),
            SG.SymSpace([SG.SO4Sector(0, 0) => 1]; isdual=false),
        ),
        SectorFixture(
            "SU3Sector(3,3bar,8)",
            SG.SymSpace([SG.SU3Sector(0, 0) => 1, SG.SU3Sector(1, 0) => 1, SG.SU3Sector(0, 1) => 1]; isdual=false),
            SG.SymSpace([SG.SU3Sector(0, 0) => 1, SG.SU3Sector(1, 0) => 1, SG.SU3Sector(0, 1) => 1]; isdual=true),
            SG.SymSpace([SG.SU3Sector(0, 0) => 1, SG.SU3Sector(1, 0) => 1]; isdual=false),
            SG.SymSpace([SG.SU3Sector(0, 0) => 1, SG.SU3Sector(0, 1) => 1]; isdual=true),
            SG.SymSpace([SG.SU3Sector(0, 0) => 1]; isdual=false),
        ),
    ]
end

function build_anyon_fixtures()
    return Any[
        SectorFixture(
            "FibonacciAnyon",
            SG.SymSpace([SG.FibonacciAnyon(:I) => 2, SG.FibonacciAnyon(:τ) => 2]; isdual=false),
            SG.SymSpace([SG.FibonacciAnyon(:I) => 1, SG.FibonacciAnyon(:τ) => 2]; isdual=true),
            SG.SymSpace([SG.FibonacciAnyon(:I) => 2, SG.FibonacciAnyon(:τ) => 1]; isdual=false),
            SG.SymSpace([SG.FibonacciAnyon(:I) => 1, SG.FibonacciAnyon(:τ) => 2]; isdual=true),
            SG.SymSpace([SG.FibonacciAnyon(:I) => 1]; isdual=false),
        ),
        SectorFixture(
            "IsingAnyon",
            SG.SymSpace([SG.IsingAnyon(:I) => 1, SG.IsingAnyon(:σ) => 2, SG.IsingAnyon(:ψ) => 1]; isdual=false),
            SG.SymSpace([SG.IsingAnyon(:I) => 1, SG.IsingAnyon(:σ) => 1, SG.IsingAnyon(:ψ) => 1]; isdual=true),
            SG.SymSpace([SG.IsingAnyon(:I) => 1, SG.IsingAnyon(:σ) => 2, SG.IsingAnyon(:ψ) => 1]; isdual=false),
            SG.SymSpace([SG.IsingAnyon(:I) => 1, SG.IsingAnyon(:σ) => 1, SG.IsingAnyon(:ψ) => 1]; isdual=true),
            SG.SymSpace([SG.IsingAnyon(:I) => 1]; isdual=false),
        ),
    ]
end

# ------------------------------------------------------------------------------
# Test Suite A: All has_dense_cg Sectors (broken into compact helpers for fast JIT)
# ------------------------------------------------------------------------------

function _test_dense_basic(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3 = fix.V1, fix.V2, fix.V3
    A = SG.rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
    B = SG.rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
    verify_tensor_alignment(name, A)
    verify_tensor_alignment(name, B)
    check_cond!(name, "nblocks > 0 ($T)", SG.sym_nblocks(A) > 0)

    dA = SG.sym_to_dense(A)
    dB = SG.sym_to_dense(B)

    check_err!(name, :basic, "sym_norm ($T)", abs(SG.sym_norm(A) - norm(dA)))
    check_err!(name, :basic, "sym_dot(A,B) ($T)", abs(SG.sym_dot(A, B) - dot(dA, dB)))
    check_err!(name, :basic, "sym_dot(A,A) ($T)", abs(SG.sym_dot(A, A) - dot(dA, dA)))

    d_cod = SG.sym_int_dim(V1) * SG.sym_int_dim(V2)
    check_err!(name, :basic, "sym_tr ($T)", abs(SG.sym_tr(A) - tr(reshape(dA, d_cod, d_cod))))

    I1 = sym_identity(T, V1)
    I2 = sym_identity(T, V2)
    check_err!(name, :basic, "sym_tr(I1) ($T)", abs(SG.sym_tr(I1) - SG.sym_dim(V1)))
    check_err!(name, :basic, "sym_tr(I2) ($T)", abs(SG.sym_tr(I2) - SG.sym_dim(V2)))

    C_rect = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    dC = SG.sym_to_dense(C_rect)
    Cad = SG.sym_adjoint(C_rect)
    dCad = SG.sym_to_dense(Cad)
    check_err!(name, :basic, "sym_adjoint ($T)", norm(dCad - conj.(permutedims(dC, (3, 1, 2)))))

    alpha = T <: Complex ? T(1.3 - 0.7im) : T(1.3)
    lin = alpha * A - B
    check_err!(name, :basic, "linear comb ($T)", norm(SG.sym_to_dense(lin) - (alpha * dA - dB)))
    Y = copy(B)
    SG.sym_axpy!(alpha, A, Y)
    check_err!(name, :basic, "sym_axpy! ($T)", norm(SG.sym_to_dense(Y) - (dB + alpha * dA)))
end

function _test_dense_permute(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3, V4 = fix.V1, fix.V2, fix.V3, fix.V4

    # Rank-(2,1) mixed isdual
    T21 = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    d21 = SG.sym_to_dense(T21)
    perms_21 = [
        ([1, 2], [3]),
        ([1], [3, 2]),
        ([2, 1], [3]),
        ([3, 1], [2]),
        ([2], [1, 3]),
        ([1, 2, 3], Int[]),
        (Int[], [3, 2, 1]),
    ]
    fermion_sign_observed = false
    for (pc, pd) in perms_21
        Tp = SG.sym_permute_and_bend(T21, pc, pd)
        verify_tensor_alignment(name, Tp)
        dTp = SG.sym_to_dense(Tp)
        ref = SG.sym_fermionic_permute_dense(d21, T21.codomain, T21.domain, pc, pd)
        check_err!(name, :permute, "21 perm ($pc,$pd) ($T)", norm(dTp - ref))
        check_err!(name, :permute, "21 norm ($pc,$pd) ($T)", abs(SG.sym_norm(Tp) - SG.sym_norm(T21)))
        if SG.braiding_style(S) isa SG.Fermionic
            naive = permutedims(d21, vcat(pc, pd))
            if norm(ref - naive) > 1e-6
                fermion_sign_observed = true
            end
        end
    end
    if SG.braiding_style(S) isa SG.Fermionic
        check_cond!(name, "fermionic graded sign observed ($T)", fermion_sign_observed)
    end

    # Round-trip planar bend/unbend
    T21_b = SG.sym_permute_and_bend(T21, [1], [3, 2])
    T21_rt = SG.sym_permute_and_bend(T21_b, [1, 3], [2])
    check_err!(name, :permute, "21 round-trip ($T)", SG.sym_norm(T21_rt - T21))

    # Rank-(2,2) mixed isdual
    T22 = SG.rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
    d22 = SG.sym_to_dense(T22)
    perms_22 = [
        ([1, 2, 4], [3]),
        ([1], [3, 4, 2]),
        ([2, 1], [4, 3]),
        ([1, 3], [2, 4]),
        ([4, 2], [3, 1]),
    ]
    for (pc, pd) in perms_22
        Tp = SG.sym_permute_and_bend(T22, pc, pd)
        verify_tensor_alignment(name, Tp)
        dTp = SG.sym_to_dense(Tp)
        ref = SG.sym_fermionic_permute_dense(d22, T22.codomain, T22.domain, pc, pd)
        check_err!(name, :permute, "22 perm ($pc,$pd) ($T)", norm(dTp - ref))
        check_err!(name, :permute, "22 norm ($pc,$pd) ($T)", abs(SG.sym_norm(Tp) - SG.sym_norm(T22)))
    end
end

function _test_dense_contract(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3, V4, V_small = fix.V1, fix.V2, fix.V3, fix.V4, fix.V_small
    cpu = PoCSU2GPU.CPUBackend()
    gpu_split = PoCSU2GPU.MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = PoCSU2GPU.MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    backends = T <: Real ?
        Tuple{PoCSU2GPU.AbstractSU2Backend, Symbol, String}[
            (cpu, :contract_cpu, "CPU"),
            (gpu_split, :contract_gpu, "MockGPU")
        ] :
        Tuple{PoCSU2GPU.AbstractSU2Backend, Symbol, String}[
            (cpu, :contract_cpu, "CPU"),
            (gpu_split, :contract_gpu, "MockGPU(split)"),
            (gpu_bucket, :contract_gpu, "MockGPU(bucket)")
        ]

    # c1: 2-leg canonical (1,1)*(1,1)
    A11 = SG.rand_sym_tensor(rng, T, [V1], [V2])
    B11 = SG.rand_sym_tensor(rng, T, [V2], [V3])
    ref11 = SG.sym_to_dense(A11) * SG.sym_to_dense(B11)

    # c2: 3-leg multi-wave canonical (1,2)*(2,1)
    A12 = SG.rand_sym_tensor(rng, T, [V1], [V2, V3])
    B21 = SG.rand_sym_tensor(rng, T, [V2, V3], [V4])
    ref12 = reshape(SG.sym_to_dense(A12), SG.sym_int_dim(V1), :) * reshape(SG.sym_to_dense(B21), :, SG.sym_int_dim(V4))

    # c3: zero_fill_blocks canonical (V1 <- V_small) * (V_small <- V1)
    Azf = SG.rand_sym_tensor(rng, T, [V1], [V_small])
    Bzf = SG.rand_sym_tensor(rng, T, [V_small], [V1])
    refzf = SG.sym_to_dense(Azf) * SG.sym_to_dense(Bzf)

    # c4: 3-leg MPS-style general contraction
    Amps = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    Bmps = SG.rand_sym_tensor(rng, T, [V3, V4], [V1])
    ref_mps = dense_contract_general_ref(Amps, Bmps, [3], [1])

    # c5: 4-leg MPO/MPS-style general contraction (2 contracted legs, non-adjacent/reversed)
    Ampo = SG.rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
    Bmpo = SG.rand_sym_tensor(rng, T, [V4, SG.sym_dual(V2)], [V1, V3])
    ref_mpo = dense_contract_general_ref(Ampo, Bmpo, [2, 4], [2, 1])

    if SG.braiding_style(S) isa SG.Bosonic
        ref_mpo_naive = dense_contract_naive(SG.sym_to_dense(Ampo), SG.sym_to_dense(Bmpo), [2, 4], [2, 1])
        check_err!(name, :contract_cpu, "bosonic naive ref ($T)", norm(ref_mpo - ref_mpo_naive))
    end

    for (be, cat, bname) in backends
        for poison in (false, true)
            tag = "$bname poison=$poison $T"

            C11, p11 = SG.sym_contract_canonical(A11, B11; backend=be, poison_output=poison)
            check_cond!(name, "plan11 $tag", SG.sym_verify_plan_contracts(C11, A11, B11, p11) && !has_any_nan(C11))
            check_err!(name, cat, "canon 2-leg $tag", norm(SG.sym_to_dense(C11) - ref11))

            C12, p12 = SG.sym_contract_canonical(A12, B21; backend=be, poison_output=poison)
            check_cond!(name, "plan12 $tag", SG.sym_verify_plan_contracts(C12, A12, B21, p12) && !has_any_nan(C12))
            check_err!(name, cat, "canon 3-leg $tag", norm(SG.sym_to_dense(C12) - ref12))

            Czf, pzf = SG.sym_contract_canonical(Azf, Bzf; backend=be, poison_output=poison)
            check_cond!(name, "planzf $tag", SG.sym_verify_plan_contracts(Czf, Azf, Bzf, pzf) && !has_any_nan(Czf))
            check_err!(name, cat, "canon zero-fill $tag", norm(SG.sym_to_dense(Czf) - refzf))

            Cmps = SG.sym_contract_general(Amps, Bmps, [3], [1]; backend=be, poison_output=poison)
            check_cond!(name, "mps nan $tag", !has_any_nan(Cmps))
            check_err!(name, cat, "general 3-leg $tag", norm(SG.sym_to_dense(Cmps) - ref_mps))

            Cmpo = SG.sym_contract_general(Ampo, Bmpo, [2, 4], [2, 1]; backend=be, poison_output=poison)
            check_cond!(name, "mpo nan $tag", !has_any_nan(Cmpo))
            check_err!(name, cat, "general 4-leg $tag", norm(SG.sym_to_dense(Cmpo) - ref_mpo))
        end
    end
end

function _test_dense_ptrace(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3 = fix.V1, fix.V2, fix.V3
    Tptr = SG.rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
    for (cl, dl) in ((2, 2), (1, 1))
        pt = SG.sym_partial_trace(Tptr, cl, dl)
        verify_tensor_alignment(name, pt)
        ref = dense_partial_trace_ref(Tptr, cl, dl)
        check_err!(name, :ptrace, "ptrace ($cl,$dl) ($T)", norm(SG.sym_to_dense(pt) - ref))
    end

    Tptr2 = SG.rand_sym_tensor(rng, T, [V2, V1], [V3, V2])
    pt12 = SG.sym_partial_trace(Tptr2, 1, 2)
    verify_tensor_alignment(name, pt12)
    check_err!(name, :ptrace, "ptrace (1,2) ($T)", norm(SG.sym_to_dense(pt12) - dense_partial_trace_ref(Tptr2, 1, 2)))

    T11 = SG.rand_sym_tensor(rng, T, [V2], [V2])
    pt11 = SG.sym_partial_trace(T11, 1, 1)
    check_err!(name, :ptrace, "ptrace (1,1)==tr ($T)", abs(SG.sym_to_dense(pt11)[] - SG.sym_tr(T11)))
end

function _test_dense_svd(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3, V4 = fix.V1, fix.V2, fix.V3, fix.V4
    A_svd = SG.rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
    dA = SG.sym_to_dense(A_svd)
    d_cod = SG.sym_int_dim(V1) * SG.sym_int_dim(V2)
    d_dom = SG.sym_int_dim(V3) * SG.sym_int_dim(V4)
    d_svals = svdvals(reshape(dA, d_cod, d_dom))

    # Untruncated
    F = SG.sym_svd(A_svd)
    verify_tensor_alignment(name, F.U)
    verify_tensor_alignment(name, F.S_tensor)
    verify_tensor_alignment(name, F.Vt)

    rec = (F.U * F.S_tensor) * F.Vt
    check_err!(name, :svd, "SVD recon ($T)", SG.sym_norm(rec - A_svd))

    I_bond = sym_identity(T, F.S_tensor.codomain)
    check_err!(name, :svd, "SVD U'U ($T)", SG.sym_norm(F.U' * F.U - I_bond))
    check_err!(name, :svd, "SVD Vt*Vt' ($T)", SG.sym_norm(F.Vt * F.Vt' - I_bond))
    check_err!(name, :svd, "SVD discarded ($T)", F.discarded_weight)

    sym_svals_exp = Float64[]
    for (c, svec) in F.S_sectors
        dc = round(Int, SG.sector_dim(c))
        for σ in svec
            for _ in 1:dc
                push!(sym_svals_exp, Float64(σ))
            end
        end
    end
    sort!(sym_svals_exp; rev=true)
    if length(sym_svals_exp) < length(d_svals)
        append!(sym_svals_exp, zeros(length(d_svals) - length(sym_svals_exp)))
    end
    check_err!(name, :svd, "SVD dense svals ($T)", norm(sym_svals_exp[1:length(d_svals)] - d_svals))

    p_dense = (d_svals .^ 2) ./ sum(abs2, d_svals)
    S_ee_dense = -sum(p > 1e-30 ? p * log(p) : 0.0 for p in p_dense)
    check_err!(name, :svd, "SVD S_EE ($T)", abs(F.entanglement_entropy - S_ee_dense))

    # Truncated SVD via maxdim
    if F.kept_quantum_dim > 2.0
        target_maxdim = max(1.0, floor(F.kept_quantum_dim / 2.0))
        Ft = SG.sym_svd(A_svd; maxdim=target_maxdim, keep_at_least_one_multiplet=true)
        rec_t = (Ft.U * Ft.S_tensor) * Ft.Vt
        I_bt = sym_identity(T, Ft.S_tensor.codomain)
        check_err!(name, :svd, "trunc maxdim U'U ($T)", SG.sym_norm(Ft.U' * Ft.U - I_bt))
        check_err!(name, :svd, "trunc maxdim Vt*Vt' ($T)", SG.sym_norm(Ft.Vt * Ft.Vt' - I_bt))
        check_err!(name, :svd, "trunc maxdim disc ($T)", abs(SG.sym_norm(A_svd - rec_t)^2 - Ft.discarded_weight), TRUNC_TOL)
        check_cond!(name, "trunc maxdim bound ($T)", (Ft.kept_quantum_dim <= target_maxdim + 1e-12) || (Ft.kept_multiplet_dim == 1))
    end

    # Truncated SVD via cutoff
    Fc = SG.sym_svd(A_svd; cutoff=1e-2, keep_at_least_one_multiplet=true)
    rec_c = (Fc.U * Fc.S_tensor) * Fc.Vt
    I_bc = sym_identity(T, Fc.S_tensor.codomain)
    check_err!(name, :svd, "trunc cutoff U'U ($T)", SG.sym_norm(Fc.U' * Fc.U - I_bc))
    check_err!(name, :svd, "trunc cutoff Vt*Vt' ($T)", SG.sym_norm(Fc.Vt * Fc.Vt' - I_bc))
    check_err!(name, :svd, "trunc cutoff disc ($T)", abs(SG.sym_norm(A_svd - rec_c)^2 - Fc.discarded_weight), TRUNC_TOL)
end

function run_dense_sector_suite(fix::SectorFixture{S}, rng::AbstractRNG) where {S<:SG.AbstractSector}
    @testset "Dense Sector: $(fix.name)" begin
        check_cond!(fix.name, "has_dense_cg", SG.has_dense_cg(S))
        for T in (Float64, ComplexF64)
            _test_dense_basic(fix, T, rng)
            _test_dense_permute(fix, T, rng)
            _test_dense_contract(fix, T, rng)
            _test_dense_ptrace(fix, T, rng)
            _test_dense_svd(fix, T, rng)
        end
    end
end

# ------------------------------------------------------------------------------
# Dedicated SU(3) Outer-Multiplicity (8 ⊗ 8 -> 8, N^8_{88} = 2) Suite
# ------------------------------------------------------------------------------

function run_su3_outer_multiplicity_suite(rng::AbstractRNG)
    name = "SU3Sector(8x8->8,N=2)"
    S = SG.SU3Sector
    s3 = S(1, 0)
    s3b = S(0, 1)
    s8 = S(1, 1)

    V8 = SG.SymSpace([s8 => 1]; isdual=false)
    V8d = SG.SymSpace([s8 => 1]; isdual=true)
    Vmix = SG.SymSpace([s3 => 1, s3b => 1, s8 => 1]; isdual=false)
    Vmix_d = SG.SymSpace([s3 => 1, s3b => 1, s8 => 1]; isdual=true)

    cpu = PoCSU2GPU.CPUBackend()
    gpu_split = PoCSU2GPU.MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = PoCSU2GPU.MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    @testset "SU(3) Outer Multiplicity N^8_{88}=2 & Non-Self-Dual (3 vs 3̄)" begin
        check_cond!(name, "N^8_{88} == 2", SG.sector_Nsymbol(s8, s8, s8) == 2)
        check_cond!(name, "GenericFusion", SG.fusion_style(S) isa SG.GenericFusion)

        for T in (Float64, ComplexF64)
            T88_8 = SG.rand_sym_tensor(rng, T, [V8, V8], [V8])
            check_cond!(name, "2 outer-mult blocks ($T)", SG.sym_nblocks(T88_8) == 2)
            check_cond!(name, "vertices [1,2] ($T)", sort([bm.f_cod.vertices[1] for bm in T88_8.blocks]) == [1, 2])

            T88_8b = SG.rand_sym_tensor(rng, T, [V8, V8], [V8])
            d1 = SG.sym_to_dense(T88_8)
            d2 = SG.sym_to_dense(T88_8b)
            check_err!(name, :basic, "N=2 norm ($T)", abs(SG.sym_norm(T88_8) - norm(d1)))
            check_err!(name, :basic, "N=2 dot ($T)", abs(SG.sym_dot(T88_8, T88_8b) - dot(d1, d2)))

            # Rank-(2,1) with mixed isdual & N=2 vertex matrices
            T_n2 = SG.rand_sym_tensor(rng, T, [V8, V8d], [V8])
            d_n2 = SG.sym_to_dense(T_n2)
            for (pc, pd) in (([2, 1], [3]), ([1], [3, 2]), ([3, 1], [2]), ([2], [1, 3]))
                Tp = SG.sym_permute_and_bend(T_n2, pc, pd)
                check_err!(name, :permute, "N=2 21 perm ($pc,$pd) ($T)", norm(SG.sym_to_dense(Tp) - permutedims(d_n2, vcat(pc, pd))))
            end

            # Rank-(3,1) with [V3, V8, V8] <- [V3] so (8, 8) -> 8 (N=2) occurs at k=2 swap (F*R*F^†)!
            V3_only = SG.SymSpace([s3 => 1]; isdual=false)
            T31_n2 = SG.rand_sym_tensor(rng, T, [V3_only, V8, V8], [V3_only])
            d31_n2 = SG.sym_to_dense(T31_n2)
            for (pc, pd) in (([1, 3, 2], [4]), ([2, 1, 3], [4]), ([1, 2], [4, 3]), ([2, 3], [4, 1]))
                Tp = SG.sym_permute_and_bend(T31_n2, pc, pd)
                check_err!(name, :permute, "N=2 k=2 perm ($pc,$pd) ($T)", norm(SG.sym_to_dense(Tp) - permutedims(d31_n2, vcat(pc, pd))))
            end

            # Partial trace on [V8, V8] <- [V8, V8] (tests v1 == v2 outer-multiplicity vertex matching!)
            T88_88 = SG.rand_sym_tensor(rng, T, [V8, V8], [V8, V8])
            pt22 = SG.sym_partial_trace(T88_88, 2, 2)
            check_err!(name, :ptrace, "N=2 ptrace (2,2) ($T)", norm(SG.sym_to_dense(pt22) - dense_partial_trace_ref(T88_88, 2, 2)))

            # Canonical & general contractions with N=2 outer multiplicity on CPU and MockGPU
            A_n2 = SG.rand_sym_tensor(rng, T, [V8], [V8, V8])
            B_n2 = SG.rand_sym_tensor(rng, T, [V8, V8], [V8])
            ref_n2 = reshape(SG.sym_to_dense(A_n2), 8, 64) * reshape(SG.sym_to_dense(B_n2), 64, 8)
            backends = T <: Real ?
                [(cpu, :contract_cpu, "CPU"), (gpu_split, :contract_gpu, "MockGPU")] :
                [(cpu, :contract_cpu, "CPU"), (gpu_split, :contract_gpu, "MockGPU(split)"), (gpu_bucket, :contract_gpu, "MockGPU(bucket)")]
            for (be, cat, bname) in backends
                C_n2, plan_n2 = SG.sym_contract_canonical(A_n2, B_n2; backend=be, poison_output=true)
                check_cond!(name, "N=2 plan $bname $T", SG.sym_verify_plan_contracts(C_n2, A_n2, B_n2, plan_n2) && plan_n2.max_fan_in >= 2)
                check_err!(name, cat, "N=2 canon $bname $T", norm(SG.sym_to_dense(C_n2) - ref_n2))

                Cg = SG.sym_contract_general(T_n2, B_n2, [3], [1]; backend=be, poison_output=true)
                ref_g = dense_contract_naive(SG.sym_to_dense(T_n2), SG.sym_to_dense(B_n2), [3], [1])
                check_err!(name, cat, "N=2 general $bname $T", norm(SG.sym_to_dense(Cg) - ref_g))
            end

            # Non-self-dual 3 vs 3̄ + 8 mixed isdual permute
            An3 = SG.rand_sym_tensor(rng, T, [Vmix, Vmix_d], [Vmix])
            dAn3 = SG.sym_to_dense(An3)
            for (pc, pd) in (([1], [3, 2]), ([2, 1], [3]), ([3, 2], [1]))
                Tp = SG.sym_permute_and_bend(An3, pc, pd)
                check_err!(name, :permute, "3/3bar/8 perm ($pc,$pd) ($T)", norm(SG.sym_to_dense(Tp) - permutedims(dAn3, vcat(pc, pd))))
            end

            # SVD on N=2 tensor [V8, V8] <- [V8, V8]
            F = SG.sym_svd(T88_88)
            check_err!(name, :svd, "N=2 SVD recon ($T)", SG.sym_norm((F.U * F.S_tensor) * F.Vt - T88_88))
            I_b = sym_identity(T, F.S_tensor.codomain)
            check_err!(name, :svd, "N=2 SVD U'U ($T)", SG.sym_norm(F.U' * F.U - I_b))
            check_err!(name, :svd, "N=2 SVD Vt*Vt' ($T)", SG.sym_norm(F.Vt * F.Vt' - I_b))
        end
    end
end

# ------------------------------------------------------------------------------
# Test Suite B: Anyonic Sectors (FibonacciAnyon, IsingAnyon)
# ------------------------------------------------------------------------------

function _test_anyon_for_eltype(fix::SectorFixture{S}, ::Type{T}, rng::AbstractRNG) where {S, T}
    name = fix.name
    V1, V2, V3, V4, V_small = fix.V1, fix.V2, fix.V3, fix.V4, fix.V_small
    cpu = PoCSU2GPU.CPUBackend()
    gpu_split = PoCSU2GPU.MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = PoCSU2GPU.MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    # (a) sym_norm, sym_dot, sym_adjoint, sym_tr consistency
    A = SG.rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
    B = SG.rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
    verify_tensor_alignment(name, A)
    verify_tensor_alignment(name, B)

    dAA = SG.sym_dot(A, A)
    check_cond!(name, "dot(A,A) > 0 ($T)", real(dAA) > 0.0)
    check_err!(name, :anyon, "imag(dot(A,A)) ($T)", abs(imag(dAA)))
    check_err!(name, :anyon, "dot(A,A)==norm^2 ($T)", abs(real(dAA) - SG.sym_norm(A)^2))
    check_err!(name, :anyon, "conj sym dot ($T)", abs(SG.sym_dot(A, B) - conj(SG.sym_dot(B, A))))
    check_err!(name, :anyon, "(A')'==A ($T)", SG.sym_norm(SG.sym_adjoint(SG.sym_adjoint(A)) - A))
    check_err!(name, :anyon, "(AB)'==B'A' ($T)", SG.sym_norm(SG.sym_adjoint(A * B) - SG.sym_adjoint(B) * SG.sym_adjoint(A)))

    X = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    Y = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    check_err!(name, :anyon, "<AX,Y>==<X,A'Y> ($T)", abs(SG.sym_dot(A * X, Y) - SG.sym_dot(X, A' * Y)))

    I1 = sym_identity(T, V1)
    I2 = sym_identity(T, V2)
    I12 = sym_identity(T, [V1, V2])
    check_err!(name, :anyon, "tr(I1)==qdim ($T)", abs(SG.sym_tr(I1) - SG.sym_dim(V1)))
    check_err!(name, :anyon, "tr(I2)==qdim ($T)", abs(SG.sym_tr(I2) - SG.sym_dim(V2)))
    check_err!(name, :anyon, "tr(I12)==qdim ($T)", abs(SG.sym_tr(I12) - SG.sym_dim(V1) * SG.sym_dim(V2)))
    check_err!(name, :anyon, "tr(AB)==tr(BA) ($T)", abs(SG.sym_tr(A * B) - SG.sym_tr(B * A)))

    pt_id = SG.sym_partial_trace(I12, 2, 2)
    check_err!(name, :anyon, "ptrace(I12)==d2*I1 ($T)", SG.sym_norm(pt_id - SG.sym_dim(V2) * I1))

    # (b) sym_contract_canonical associativity (A*B)*C == A*(B*C) on CPU and MockGPU
    A3 = SG.rand_sym_tensor(rng, T, [V1], [V2, V3])
    B3 = SG.rand_sym_tensor(rng, T, [V2, V3], [V3, V4])
    C3 = SG.rand_sym_tensor(rng, T, [V3, V4], [V1])

    backends = T <: Real ?
        Tuple{PoCSU2GPU.AbstractSU2Backend, Symbol, String}[
            (cpu, :contract_cpu, "CPU"),
            (gpu_split, :contract_gpu, "MockGPU")
        ] :
        Tuple{PoCSU2GPU.AbstractSU2Backend, Symbol, String}[
            (cpu, :contract_cpu, "CPU"),
            (gpu_split, :contract_gpu, "MockGPU(split)"),
            (gpu_bucket, :contract_gpu, "MockGPU(bucket)")
        ]

    ref_lhs = nothing
    for (be, cat, bname) in backends
        for poison in (false, true)
            tag = "$bname poison=$poison $T"
            AB, pAB = SG.sym_contract_canonical(A3, B3; backend=be, poison_output=poison)
            LHS, pLHS = SG.sym_contract_canonical(AB, C3; backend=be, poison_output=poison)
            BC, pBC = SG.sym_contract_canonical(B3, C3; backend=be, poison_output=poison)
            RHS, pRHS = SG.sym_contract_canonical(A3, BC; backend=be, poison_output=poison)

            ok = SG.sym_verify_plan_contracts(AB, A3, B3, pAB) &&
                 SG.sym_verify_plan_contracts(LHS, AB, C3, pLHS) &&
                 SG.sym_verify_plan_contracts(BC, B3, C3, pBC) &&
                 SG.sym_verify_plan_contracts(RHS, A3, BC, pRHS) &&
                 !has_any_nan(LHS) && !has_any_nan(RHS)
            check_cond!(name, "assoc plans $tag", ok)
            check_err!(name, cat, "assoc (AB)C==A(BC) $tag", SG.sym_norm(LHS - RHS))
            if ref_lhs === nothing
                ref_lhs = LHS
            else
                check_err!(name, cat, "CPU==GPU $tag", SG.sym_norm(LHS - ref_lhs))
            end
        end
    end

    # Zero-fill blocks + poison_output=true
    Azf = SG.rand_sym_tensor(rng, T, [V1], [V_small])
    Bzf = SG.rand_sym_tensor(rng, T, [V_small], [V1])
    Czf_cpu, pzf = SG.sym_contract_canonical(Azf, Bzf; backend=cpu, poison_output=true)
    Czf_gpu, _ = SG.sym_contract_canonical(Azf, Bzf; backend=gpu_split, poison_output=true)
    check_cond!(name, "zero_fill non-empty ($T)", !isempty(pzf.zero_fill_blocks) && !has_any_nan(Czf_cpu) && !has_any_nan(Czf_gpu))
    check_err!(name, :anyon, "zero_fill CPU==GPU ($T)", SG.sym_norm(Czf_cpu - Czf_gpu))

    # (c) Zero-swap planar bends: ([1], [3,2]), ([1,3], [2]), ([1,2], [4,3]), ([1,2,4], [3])
    T21 = SG.rand_sym_tensor(rng, T, [V1, V2], [V3])
    T21_b = SG.sym_permute_and_bend(T21, [1], [3, 2])
    check_err!(name, :anyon, "bend ([1],[3,2]) norm ($T)", abs(SG.sym_norm(T21_b) - SG.sym_norm(T21)))
    T21_rt = SG.sym_permute_and_bend(T21_b, [1, 3], [2])
    check_err!(name, :anyon, "round-trip ([1,3],[2]) ($T)", SG.sym_norm(T21_rt - T21))

    T31 = SG.rand_sym_tensor(rng, T, [V1, V2, V3], [V4])
    T31_b = SG.sym_permute_and_bend(T31, [1, 2], [4, 3])
    check_err!(name, :anyon, "bend ([1,2],[4,3]) norm ($T)", abs(SG.sym_norm(T31_b) - SG.sym_norm(T31)))
    T31_rt = SG.sym_permute_and_bend(T31_b, [1, 2, 4], [3])
    check_err!(name, :anyon, "round-trip ([1,2,4],[3]) ($T)", SG.sym_norm(T31_rt - T31))

    # Non-involutive over-braid / inverse under-braid check
    T21_over = SG.sym_permute_and_bend(T21, [2, 1], [3]; inv_braid=false)
    check_err!(name, :anyon, "braid isometry ($T)", abs(SG.sym_norm(T21_over) - SG.sym_norm(T21)))
    T21_unbraid = SG.sym_permute_and_bend(T21_over, [2, 1], [3]; inv_braid=true)
    check_err!(name, :anyon, "braid*inv_braid==I ($T)", SG.sym_norm(T21_unbraid - T21))
    T21_over2 = SG.sym_permute_and_bend(T21_over, [2, 1], [3]; inv_braid=false)
    check_cond!(name, "anyonic R^2 != I ($T)", SG.sym_norm(T21_over2 - T21) > 1e-3)

    # (d) sym_svd reconstruction, isometry, and irrational-qdim truncation
    A_svd = SG.rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
    F = SG.sym_svd(A_svd)
    verify_tensor_alignment(name, F.U)
    verify_tensor_alignment(name, F.S_tensor)
    verify_tensor_alignment(name, F.Vt)

    rec = (F.U * F.S_tensor) * F.Vt
    check_err!(name, :anyon, "SVD recon ($T)", SG.sym_norm(rec - A_svd))

    I_bond = sym_identity(T, F.S_tensor.codomain)
    check_err!(name, :anyon, "SVD U'U ($T)", SG.sym_norm(F.U' * F.U - I_bond))
    check_err!(name, :anyon, "SVD Vt*Vt' ($T)", SG.sym_norm(F.Vt * F.Vt' - I_bond))
    check_err!(name, :anyon, "SVD disc==0 ($T)", F.discarded_weight)
    check_cond!(name, "SVD S_EE >= 0 ($T)", F.entanglement_entropy >= -1e-12)

    target_qdim = F.kept_quantum_dim / 2.0
    Ft = SG.sym_svd(A_svd; maxdim=target_qdim, keep_at_least_one_multiplet=true)
    rec_t = (Ft.U * Ft.S_tensor) * Ft.Vt
    I_bt = sym_identity(T, Ft.S_tensor.codomain)
    check_err!(name, :anyon, "trunc SVD U'U ($T)", SG.sym_norm(Ft.U' * Ft.U - I_bt))
    check_err!(name, :anyon, "trunc SVD Vt*Vt' ($T)", SG.sym_norm(Ft.Vt * Ft.Vt' - I_bt))
    check_err!(name, :anyon, "trunc SVD disc ($T)", abs(SG.sym_norm(A_svd - rec_t)^2 - Ft.discarded_weight), TRUNC_TOL)
    check_cond!(name, "trunc qdim bound ($T)", (Ft.kept_quantum_dim <= target_qdim + 1e-12) || (Ft.kept_multiplet_dim == 1))
end

function run_anyon_sector_suite(fix::SectorFixture{S}, rng::AbstractRNG) where {S<:SG.AbstractSector}
    @testset "Anyonic Sector: $(fix.name)" begin
        check_cond!(fix.name, "!has_dense_cg", !SG.has_dense_cg(S))
        check_cond!(fix.name, "Anyonic braiding", SG.braiding_style(S) isa SG.Anyonic)
        A_probe = SG.rand_sym_tensor(rng, Float64, [fix.V1], [fix.V1])
        check_throws!(fix.name, "sym_to_dense throws", ArgumentError, () -> SG.sym_to_dense(A_probe))
        for T in (Float64, ComplexF64)
            _test_anyon_for_eltype(fix, T, rng)
        end
    end
end

# ------------------------------------------------------------------------------
# Test Suite C: Plan Contracts, Alignment, Non-Aliasing & Weighted Plans
# ------------------------------------------------------------------------------

function run_contract_and_arena_guards_suite(rng::AbstractRNG)
    name = "PlanContracts&Guards"
    V = SG.SymSpace([SG.SU2Sector(0) => 2, SG.SU2Sector(1) => 2]; isdual=false)
    cpu = PoCSU2GPU.CPUBackend()
    gpu_split = PoCSU2GPU.MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = PoCSU2GPU.MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    @testset "Plan Contracts, 128B Alignment, Non-Aliasing & Weighted DAG Plans" begin
        A = SG.rand_sym_tensor(rng, Float64, [V], [V, V])
        B = SG.rand_sym_tensor(rng, Float64, [V, V], [V])
        C = SG.SymTensor{SG.SU2Sector, Float64}([V], [V]; zero_init=true)
        plan = SG.sym_plan_canonical_contraction(A, B, C)
        check_cond!(name, "valid multi-wave plan", SG.sym_verify_plan_contracts(C, A, B, plan) && plan.max_fan_in >= 2)

        # 1. Non-aliasing guards
        A_sq = SG.rand_sym_tensor(rng, Float64, [V], [V])
        B_sq = SG.rand_sym_tensor(rng, Float64, [V], [V])
        C_sq = SG.SymTensor{SG.SU2Sector, Float64}([V], [V]; zero_init=true)
        plan_sq = SG.sym_plan_canonical_contraction(A_sq, B_sq, C_sq)

        check_throws!(name, "alias C===A", ArgumentError, () -> SG.sym_assert_non_aliasing(A_sq, A_sq, B_sq))
        check_throws!(name, "alias C===B", ArgumentError, () -> SG.sym_assert_non_aliasing(B_sq, A_sq, B_sq))
        check_throws!(name, "verify_plan alias", ArgumentError, () -> SG.sym_verify_plan_contracts(A_sq, A_sq, B_sq, plan_sq))

        C_alias = SG.SymTensor{SG.SU2Sector, Float64}(
            copy(A_sq.codomain), copy(A_sq.domain), A_sq.blocks, A_sq.block_index, A_sq.arena, A_sq.req_align
        )
        check_throws!(name, "shared arena alias", ArgumentError, () -> SG.sym_assert_non_aliasing(C_alias, A_sq, B_sq))

        # 2. Physical 128B alignment & bounds checks
        verify_tensor_alignment(name, A)
        verify_tensor_alignment(name, B)
        verify_tensor_alignment(name, C)
        if !isempty(A.blocks) && A.blocks[1].nbytes > 0
            check_throws!(name, "misaligned offset +8", ArgumentError, () -> PoCSU2GPU.assert_physical_alignment(A.arena, 8, A.blocks[1].nbytes))
            check_throws!(name, "OOB offset", BoundsError, () -> PoCSU2GPU.assert_physical_alignment(A.arena, sizeof(A.arena), A.blocks[1].nbytes))
        end

        # 3. Corrupted ContractionPlan rejection tests
        op1 = plan.waves[1][1]
        bad_conflict = PoCSU2GPU.ContractionPlan{Float64}([[op1, op1]], plan.zero_fill_blocks, 2, 1)
        check_throws!(name, "wave write conflict", ErrorException, () -> SG.sym_verify_plan_contracts(C, A, B, bad_conflict))

        op_bad_b1 = PoCSU2GPU.WeightedBlockGemm{Float64}(
            op1.a_block_id, op1.b_block_id, op1.c_block_id,
            op1.a_byte_offset, op1.b_byte_offset, op1.c_byte_offset,
            op1.transA, op1.transB, op1.M, op1.N, op1.K, op1.lda, op1.ldb, op1.ldc,
            op1.alpha, 1.0
        )
        bad_beta1 = PoCSU2GPU.ContractionPlan{Float64}([[op_bad_b1]], plan.zero_fill_blocks, 1, 1)
        check_throws!(name, "bad beta=1 first write", ErrorException, () -> SG.sym_verify_plan_contracts(C, A, B, bad_beta1))

        op_bad_b0 = PoCSU2GPU.WeightedBlockGemm{Float64}(
            op1.a_block_id, op1.b_block_id, op1.c_block_id,
            op1.a_byte_offset, op1.b_byte_offset, op1.c_byte_offset,
            op1.transA, op1.transB, op1.M, op1.N, op1.K, op1.lda, op1.ldb, op1.ldc,
            op1.alpha, 0.0
        )
        bad_beta0 = PoCSU2GPU.ContractionPlan{Float64}([[op1], [op_bad_b0]], plan.zero_fill_blocks, 2, 2)
        check_throws!(name, "bad beta=0 second write", ErrorException, () -> SG.sym_verify_plan_contracts(C, A, B, bad_beta0))

        bad_edges = PoCSU2GPU.ContractionPlan{Float64}(plan.waves, plan.zero_fill_blocks, plan.raw_edge_count + 1, plan.max_fan_in)
        check_throws!(name, "edge conservation", ErrorException, () -> SG.sym_verify_plan_contracts(C, A, B, bad_edges))

        # 4. Weighted recoupled DAG contraction plans (with transA/transB and complex weights!)
        Ac = SG.rand_sym_tensor(rng, ComplexF64, [V], [V])
        Bc = SG.rand_sym_tensor(rng, ComplexF64, [V], [V])
        Cc_cpu = SG.SymTensor{SG.SU2Sector, ComplexF64}([V], [V]; zero_init=false)
        Cc_gpu = SG.SymTensor{SG.SU2Sector, ComplexF64}([V], [V]; zero_init=false)
        PoCSU2GPU.poison_nan!(Cc_cpu.arena)
        PoCSU2GPU.poison_nan!(Cc_gpu.arena)

        w_edges = Tuple{Int, Int, Int, Char, Char, ComplexF64}[]
        for i in 1:SG.sym_nblocks(Ac)
            push!(w_edges, (i, i, i, 'N', 'C', ComplexF64(0.7, 0.4)))
            push!(w_edges, (i, i, i, 'T', 'N', ComplexF64(-0.3, 0.9)))
        end
        wplan = SG.sym_plan_weighted_recoupled_contraction(Ac, Bc, Cc_cpu, w_edges)
        check_cond!(name, "weighted plan 2-wave", wplan.max_fan_in == 2 && SG.sym_verify_plan_contracts(Cc_cpu, Ac, Bc, wplan))

        check_throws!(name, "split_real rejects complex alpha", ArgumentError, () -> SG.sym_execute_plan!(gpu_split, Cc_gpu, Ac, Bc, wplan))

        SG.sym_execute_plan!(cpu, Cc_cpu, Ac, Bc, wplan)
        PoCSU2GPU.poison_nan!(Cc_gpu.arena)
        SG.sym_execute_plan!(gpu_bucket, Cc_gpu, Ac, Bc, wplan)
        check_cond!(name, "weighted no NaN", !has_any_nan(Cc_cpu) && !has_any_nan(Cc_gpu))
        check_err!(name, :contract_gpu, "weighted CPU==MockGPU(bucket)", SG.sym_norm(Cc_cpu - Cc_gpu))

        for i in 1:SG.sym_nblocks(Ac)
            MA = SG.sym_block_matrix(Ac, i)
            MB = SG.sym_block_matrix(Bc, i)
            ref_M = ComplexF64(0.7, 0.4) * (MA * adjoint(MB)) + ComplexF64(-0.3, 0.9) * (transpose(MA) * MB)
            check_err!(name, :contract_cpu, "weighted block $i", norm(SG.sym_block_matrix(Cc_cpu, i) - ref_M))
        end

        # 5. CUDABackend opt-in fallback vs hard error on CPU-only host
        cuda_be_strict = PoCSU2GPU.CUDABackend(allow_cpu_fallback=false)
        cuda_be_fb = PoCSU2GPU.CUDABackend(allow_cpu_fallback=true)
        C_fb, _ = SG.sym_contract_canonical(A, B; backend=cuda_be_fb, poison_output=true)
        C_ref, _ = SG.sym_contract_canonical(A, B; backend=cpu, poison_output=true)
        check_err!(name, :contract_cpu, "CUDABackend fallback", SG.sym_norm(C_fb - C_ref))
        if Base.get_extension(SG, :SymmetriesGPUCUDAExt) === nothing
            check_throws!(name, "CUDABackend strict error", ErrorException, () -> SG.sym_contract_canonical(A, B; backend=cuda_be_strict))
        end
    end
end

# ------------------------------------------------------------------------------
# Test Suite D: Edge Cases (Rank-0, Empty Arenas, Outer/Scalar, Mixed Eltypes, weight_map)
# ------------------------------------------------------------------------------

function run_edge_cases_suite(rng::AbstractRNG)
    name = "EdgeCases"
    cpu = PoCSU2GPU.CPUBackend()
    gpu_split = PoCSU2GPU.MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = PoCSU2GPU.MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    @testset "Edge Cases: Rank-0, Empty Arenas, Outer/Scalar, Mixed Eltypes, weight_map" begin
        # 1. Empty tensor (no common sectors) & empty contraction with poison_output=true
        V0 = SG.SymSpace([SG.Z2Sector(0) => 2]; isdual=false)
        V1 = SG.SymSpace([SG.Z2Sector(1) => 2]; isdual=false)
        V01 = SG.SymSpace([SG.Z2Sector(0) => 2, SG.Z2Sector(1) => 2]; isdual=false)
        T_empty = SG.rand_sym_tensor(rng, Float64, [V0], [V1])
        check_cond!(name, "empty nblocks==0", SG.sym_nblocks(T_empty) == 0 && SG.sym_norm(T_empty) == 0.0)
        check_err!(name, :basic, "empty dense norm", norm(SG.sym_to_dense(T_empty)))
        F_empty = SG.sym_svd(T_empty)
        check_cond!(name, "empty SVD 0 blocks", SG.sym_nblocks(F_empty.U) == 0 && F_empty.kept_quantum_dim == 0.0)

        T_ne = SG.rand_sym_tensor(rng, Float64, [V1], [V01])
        for (be, cat) in ((cpu, :contract_cpu), (gpu_split, :contract_gpu))
            Ce, pe = SG.sym_contract_canonical(T_empty, T_ne; backend=be, poison_output=true)
            check_cond!(name, "empty contract plan", SG.sym_verify_plan_contracts(Ce, T_empty, T_ne, pe) && !has_any_nan(Ce))
            check_err!(name, cat, "empty contract norm", norm(SG.sym_to_dense(Ce)))
        end

        # 2. Rank-0 scalar tensor
        T00 = SG.rand_sym_tensor(rng, ComplexF64, SG.SymSpace{SG.SU2Sector}[], SG.SymSpace{SG.SU2Sector}[])
        check_err!(name, :basic, "rank-0 tr==dense", abs(SG.sym_to_dense(T00)[] - SG.sym_tr(T00)))
        check_err!(name, :basic, "rank-0 norm", abs(SG.sym_norm(T00) - abs(SG.sym_to_dense(T00)[])))
        check_err!(name, :permute, "rank-0 permute", SG.sym_norm(SG.sym_permute_and_bend(T00, Int[], Int[]) - T00))

        # 3. 0-leg outer product & all-leg scalar contraction with mixed Float64/ComplexF64
        Va = SG.SymSpace([SG.SU2Sector(0) => 1, SG.SU2Sector(1) => 1]; isdual=false)
        Vb = SG.SymSpace([SG.SU2Sector(0) => 1, SG.SU2Sector(1) => 1]; isdual=true)
        A11 = SG.rand_sym_tensor(rng, Float64, [Va], [Vb])
        B11 = SG.rand_sym_tensor(rng, ComplexF64, [Va], [Vb])
        dA11, dB11 = SG.sym_to_dense(A11), SG.sym_to_dense(B11)
        ref_out = reshape(vec(dA11) * transpose(vec(dB11)), size(dA11)..., size(dB11)...)
        for (be, cat) in ((cpu, :contract_cpu), (gpu_split, :contract_gpu), (gpu_bucket, :contract_gpu))
            C_out = SG.sym_contract_general(A11, B11, Int[], Int[]; backend=be, poison_output=true)
            check_err!(name, cat, "outer product mixed eltype", norm(SG.sym_to_dense(C_out) - ref_out))
        end

        B11_t = SG.rand_sym_tensor(rng, ComplexF64, [Vb], [Va])
        dB11_t = SG.sym_to_dense(B11_t)
        ref_sc = sum(dA11[i, j] * dB11_t[j, i] for i in axes(dA11, 1), j in axes(dA11, 2))
        for (be, cat) in ((cpu, :contract_cpu), (gpu_split, :contract_gpu), (gpu_bucket, :contract_gpu))
            C_sc = SG.sym_contract_general(A11, B11_t, [1, 2], [2, 1]; backend=be, poison_output=true)
            check_err!(name, cat, "full scalar contraction", abs(SG.sym_to_dense(C_sc)[] - ref_sc))
        end

        # 4. All-zero tensor SVD
        T_zero = SG.SymTensor{SG.SU2Sector, Float64}([Va, Vb], [Va, Vb]; zero_init=true)
        Fz = SG.sym_svd(T_zero)
        check_err!(name, :svd, "all-zero SVD recon", SG.sym_norm((Fz.U * Fz.S_tensor) * Fz.Vt - T_zero))

        # 5. sym_bend_left_cod_to_dom_2leg unitarity on SU3 (8,8->8, N=2)
        s8 = SG.SU3Sector(1, 1)
        A_su3 = SG.sym_bend_left_cod_to_dom_2leg(s8, s8, s8, false)
        check_cond!(name, "Asymbol 2x2 size", size(A_su3) == (2, 2))
        check_err!(name, :permute, "Asymbol SU3 N=2 unitarity", norm(A_su3 * adjoint(A_su3) - I))

        # 6. sym_plan_canonical_contraction with weight_map + zeroed edge + poison_output
        A2 = SG.rand_sym_tensor(rng, Float64, [Va], [Va])
        B2 = SG.rand_sym_tensor(rng, Float64, [Va], [Va])
        C2 = SG.SymTensor{SG.SU2Sector, Float64}([Va], [Va]; zero_init=false)
        PoCSU2GPU.poison_nan!(C2.arena)
        wm = Dict((1, 1, 1) => 0.0, (2, 2, 2) => 2.5)
        p_wm = SG.sym_plan_canonical_contraction(A2, B2, C2; weight_map=wm)
        SG.sym_execute_plan!(gpu_split, C2, A2, B2, p_wm)
        check_cond!(name, "weight_map zero_fill no NaN", !has_any_nan(C2) && 1 in p_wm.zero_fill_blocks)
        check_err!(name, :contract_gpu, "weight_map zeroed block", norm(SG.sym_block_matrix(C2, 1)))
        check_err!(name, :contract_gpu, "weight_map scaled block", norm(SG.sym_block_matrix(C2, 2) - 2.5 * (SG.sym_block_matrix(A2, 2) * SG.sym_block_matrix(B2, 2))))

        # 7. Anyon general contraction (CPU vs MockGPU agreement)
        Vf = SG.SymSpace([SG.FibonacciAnyon(:I) => 1, SG.FibonacciAnyon(:τ) => 2]; isdual=false)
        Af = SG.rand_sym_tensor(rng, ComplexF64, [Vf, Vf], [Vf])
        Bf = SG.rand_sym_tensor(rng, ComplexF64, [Vf, Vf], [Vf])
        Cf_cpu = SG.sym_contract_general(Af, Bf, [3], [1]; backend=cpu, poison_output=true)
        Cf_gpu = SG.sym_contract_general(Af, Bf, [3], [1]; backend=gpu_bucket, poison_output=true)
        check_err!(name, :anyon, "anyon general CPU==MockGPU", SG.sym_norm(Cf_cpu - Cf_gpu))
    end
end

# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------

function main()
    rng = MersenneTwister(20261225)
    t_total = time()
    println("==========================================================================")
    println("SymmetriesGPU Multi-Symmetry Tensor & Contraction Verification Suite")
    println("==========================================================================")
    flush(stdout)

    @testset "SymmetriesGPU Tensor & Contraction Verification" begin
        for fix in build_dense_fixtures()
            t0 = time()
            print("  Running dense suite: $(fix.name) ... ")
            flush(stdout)
            run_dense_sector_suite(fix, rng)
            @printf("done (%.2fs, max_err=%.2e)\n", time() - t0, get(STATS.sector_max_err, fix.name, 0.0))
            flush(stdout)
        end
        t0 = time()
        print("  Running SU3 outer-multiplicity suite (N^8_{88}=2) ... ")
        flush(stdout)
        run_su3_outer_multiplicity_suite(rng)
        @printf("done (%.2fs, max_err=%.2e)\n", time() - t0, get(STATS.sector_max_err, "SU3Sector(8x8->8,N=2)", 0.0))
        flush(stdout)
        for fix in build_anyon_fixtures()
            t0 = time()
            print("  Running anyon suite: $(fix.name) ... ")
            flush(stdout)
            run_anyon_sector_suite(fix, rng)
            @printf("done (%.2fs, max_err=%.2e)\n", time() - t0, get(STATS.sector_max_err, fix.name, 0.0))
            flush(stdout)
        end
        t0 = time()
        print("  Running plan contracts & arena guards suite ... ")
        flush(stdout)
        run_contract_and_arena_guards_suite(rng)
        @printf("done (%.2fs, max_err=%.2e)\n", time() - t0, get(STATS.sector_max_err, "PlanContracts&Guards", 0.0))
        flush(stdout)
        t0 = time()
        print("  Running edge-cases suite ... ")
        flush(stdout)
        run_edge_cases_suite(rng)
        @printf("done (%.2fs, max_err=%.2e)\n", time() - t0, get(STATS.sector_max_err, "EdgeCases", 0.0))
        flush(stdout)
    end

    println("\n--------------------------------------------------------------------------")
    @printf("Verification Summary (elapsed %.2fs):\n", time() - t_total)
    @printf("  Total checks passed       : %d\n", STATS.passed)
    @printf("  Total checks failed       : %d\n", STATS.failed)
    @printf("  Max err (basic ops)       : %.3e\n", STATS.max_err_basic)
    @printf("  Max err (permute & bend)  : %.3e\n", STATS.max_err_permute)
    @printf("  Max err (contract CPU)    : %.3e\n", STATS.max_err_contract_cpu)
    @printf("  Max err (contract MockGPU): %.3e\n", STATS.max_err_contract_gpu)
    @printf("  Max err (partial trace)   : %.3e\n", STATS.max_err_ptrace)
    @printf("  Max err (SVD)             : %.3e\n", STATS.max_err_svd)
    @printf("  Max err (Anyonic suite)   : %.3e\n", STATS.max_err_anyon)
    println("\n  Per-sector max errors:")
    for k in sort!(collect(keys(STATS.sector_max_err)))
        @printf("    %-24s : %.3e\n", k, STATS.sector_max_err[k])
    end
    println("==========================================================================")
    if STATS.failed > 0
        println("FAILURES:")
        for f in STATS.failures
            println("  ", f)
        end
    end
end

main()
