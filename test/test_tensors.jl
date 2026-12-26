using Test
using LinearAlgebra
using Random
using SymmetryCUDA

const TENSOR_TOL = 1e-12
const TRUNC_TOL  = 1e-11
const TOL32      = 1e-5

# Non-macro assertion wrapper: records every individual @test while compiling
# Test try/catch machinery once for Bool rather than once per {S, T} specialization.
@noinline _expect(cond::Bool) = (@test cond)

# ==============================================================================
# Shared Dense Reference & Alignment Helpers
# ==============================================================================

function _verify_128B_alignment(t::SymTensor{S, T}) where {S, T}
    eff = effective_alignment(t.req_align, T)
    base = UInt(pointer(t.arena))
    for bm in t.blocks
        assert_physical_alignment(t.arena, bm.byte_offset, bm.nbytes)
        if bm.nbytes > 0
            phys = base + UInt(bm.byte_offset)
            (phys % UInt(eff) == 0 && phys % UInt(128) == 0) || return false
        end
    end
    return true
end

function _has_nan(t::SymTensor)
    any(bm -> any(isnan, sym_block_matrix(t, bm)), t.blocks)
end

function _sym_id(::Type{T}, spaces::Vector{SymSpace{S}}) where {S<:AbstractSector, T<:Number}
    id = SymTensor{S, T}(copy(spaces), copy(spaces); zero_init=true)
    for bm in id.blocks
        if bm.f_cod == bm.f_dom
            M = sym_block_matrix(id, bm)
            for i in 1:min(size(M)...)
                M[i, i] = one(T)
            end
        end
    end
    return id
end
_sym_id(::Type{T}, V::SymSpace{S}) where {S<:AbstractSector, T<:Number} = _sym_id(T, SymSpace{S}[V])

"""Single unified dense reference contraction (exact for both Bosonic and Fermionic sectors)."""
function dense_contract_ref(A::SymTensor{S}, B::SymTensor{S}, legsA::Vector{Int}, legsB::Vector{Int}) where {S}
    dA, dB = sym_to_dense(A), sym_to_dense(B)
    NA, NB = length(A.codomain) + length(A.domain), length(B.codomain) + length(B.domain)
    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]
    dAp = sym_fermionic_permute_dense(dA, A.codomain, A.domain, openA, legsA)
    dBp = sym_fermionic_permute_dense(dB, B.codomain, B.domain, legsB, openB)
    szA, szB = size(dAp), size(dBp)
    nA, nM = length(openA), length(legsA)
    d_oA = nA == 0 ? 1 : prod(szA[1:nA])
    d_m  = nM == 0 ? 1 : prod(szA[(nA + 1):end])
    d_oB = (NB - nM) == 0 ? 1 : prod(szB[(nM + 1):end])
    Cmat = reshape(dAp, d_oA, d_m) * reshape(dBp, d_m, d_oB)
    out_shape = (szA[1:nA]..., szB[(nM + 1):end]...)
    if isempty(out_shape)
        out0 = Array{eltype(Cmat), 0}(undef)
        out0[] = Cmat[1, 1]
        return out0
    end
    return reshape(Cmat, out_shape...)
end

function dense_ptrace_ref(t::SymTensor{S}, cod_leg::Int, dom_leg::Int) where {S}
    N1, N2 = length(t.codomain), length(t.domain)
    pc = vcat([k for k in 1:N1 if k != cod_leg], [cod_leg])
    pd = vcat([N1 + k for k in 1:N2 if k != dom_leg], [N1 + dom_leg])
    d_ord = sym_fermionic_permute_dense(sym_to_dense(t), t.codomain, t.domain, pc, pd)
    sz = size(d_ord)
    d_tr = sz[N1]
    d_c = N1 == 1 ? 1 : prod(sz[1:(N1 - 1)])
    d_d = N2 == 1 ? 1 : prod(sz[(N1 + 1):(N1 + N2 - 1)])
    arr4 = reshape(d_ord, d_c, d_tr, d_d, d_tr)
    res2 = zeros(eltype(d_ord), d_c, d_d)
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

struct TensorFixture{S<:AbstractSector}
    name::String
    V1::SymSpace{S}
    V2::SymSpace{S}
    V3::SymSpace{S}
    V4::SymSpace{S}
    V_small::SymSpace{S}
end

function _backends_for(::Type{T}) where {T}
    cpu = CPUBackend()
    gs  = MockGPUBackend(complex_mode=:split_real_grouped)
    gb  = MockGPUBackend(complex_mode=:bucketed_uniform_alpha)
    return T <: Real ? AbstractBackend[cpu, gs] : AbstractBackend[cpu, gs, gb]
end

# ==============================================================================
# Suite A: Full Dense Parity Across Trait-Complete Representatives
# ==============================================================================

function verify_dense_sector_full(fix::TensorFixture{S}, rng::AbstractRNG;
                                  eltypes=(Float64, ComplexF64)) where {S<:AbstractSector}
    V1, V2, V3, V4, Vs = fix.V1, fix.V2, fix.V3, fix.V4, fix.V_small
    @testset "Full Dense Parity: $(fix.name)" begin
        _expect(has_dense_cg(S))
        for T in eltypes
            tol = real(T) === Float32 ? TOL32 : TENSOR_TOL
            trunc_tol = real(T) === Float32 ? 1e-4 : TRUNC_TOL

            # 1. Basic ops: alignment, norm, dot, tr, adjoint, conj, copy, scale!, axpy!
            A = rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
            B = rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
            _expect(_verify_128B_alignment(A) && _verify_128B_alignment(B) && !isempty(A.blocks))
            dA, dB = sym_to_dense(A), sym_to_dense(B)
            _expect(abs(sym_norm(A) - norm(dA)) < tol)
            _expect(abs(sym_dot(A, B) - dot(dA, dB)) < tol)
            d_cod = sym_int_dim(V1) * sym_int_dim(V2)
            _expect(abs(sym_tr(A) - tr(reshape(dA, d_cod, d_cod))) < tol)
            _expect(abs(sym_tr(_sym_id(T, V1)) - sym_dim(V1)) < tol)

            Cr = rand_sym_tensor(rng, T, [V1, V2], [V3])
            dCr = sym_to_dense(Cr)
            _expect(norm(sym_to_dense(sym_adjoint(Cr)) - conj.(permutedims(dCr, (3, 1, 2)))) < tol)
            _expect(norm(sym_to_dense(sym_conj(Cr)) - conj.(dCr)) < tol)

            α = T <: Complex ? T(1.3 - 0.7im) : T(1.3)
            Ac = sym_copy(A)
            sym_scale!(Ac, α)
            _expect(norm(sym_to_dense(Ac) - α * dA) < tol)
            Y = sym_copy(B)
            sym_axpy!(α, A, Y)
            _expect(norm(sym_to_dense(Y) - (dB + α * dA)) < tol)

            # 2. Permute & bend (rank-(2,1) & rank-(2,2) mixed isdual, fermionic graded swaps)
            fermion_sign_seen = false
            for (pc, pd) in (([1], [3, 2]), ([2, 1], [3]), ([3, 1], [2]), ([1, 2, 3], Int[]))
                Tp = sym_permute_and_bend(Cr, pc, pd)
                _expect(_verify_128B_alignment(Tp))
                ref = sym_fermionic_permute_dense(dCr, Cr.codomain, Cr.domain, pc, pd)
                _expect(norm(sym_to_dense(Tp) - ref) < tol)
                _expect(abs(sym_norm(Tp) - sym_norm(Cr)) < tol)
                if braiding_style(S) isa Fermionic && norm(ref - permutedims(dCr, vcat(pc, pd))) > 1e-5
                    fermion_sign_seen = true
                end
            end
            braiding_style(S) isa Fermionic && _expect(fermion_sign_seen)
            T21_rt = sym_permute_and_bend(sym_permute_and_bend(Cr, [1], [3, 2]), [1, 3], [2])
            _expect(sym_norm(T21_rt - Cr) < tol)

            T22 = rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
            d22 = sym_to_dense(T22)
            for (pc, pd) in (([2, 1], [4, 3]), ([1, 3], [2, 4]), ([1], [3, 4, 2]))
                Tp = sym_permute_and_bend(T22, pc, pd)
                ref = sym_fermionic_permute_dense(d22, T22.codomain, T22.domain, pc, pd)
                _expect(norm(sym_to_dense(Tp) - ref) < tol)
            end

            # 3. Canonical (multi-wave + zero-fill) & general 2-leg contractions (poison_output=true)
            A12 = rand_sym_tensor(rng, T, [V1], [V2, V3])
            B21 = rand_sym_tensor(rng, T, [V2, V3], [V4])
            ref12 = reshape(sym_to_dense(A12), sym_int_dim(V1), :) * reshape(sym_to_dense(B21), :, sym_int_dim(V4))

            Azf = rand_sym_tensor(rng, T, [V1], [Vs])
            Bzf = rand_sym_tensor(rng, T, [Vs], [V1])
            refzf = sym_to_dense(Azf) * sym_to_dense(Bzf)

            Ampo = rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
            Bmpo = rand_sym_tensor(rng, T, [V4, sym_dual(V2)], [V1, V3])
            ref_mpo = dense_contract_ref(Ampo, Bmpo, [2, 4], [2, 1])

            for be in _backends_for(T)
                C12, p12 = sym_contract_canonical(A12, B21; backend=be, poison_output=true)
                _expect(sym_verify_plan_contracts(C12, A12, B21, p12) && !_has_nan(C12))
                _expect(norm(sym_to_dense(C12) - ref12) < tol)

                Czf, pzf = sym_contract_canonical(Azf, Bzf; backend=be, poison_output=true)
                _expect(sym_verify_plan_contracts(Czf, Azf, Bzf, pzf) && !_has_nan(Czf))
                _expect(norm(sym_to_dense(Czf) - refzf) < tol)

                Cmpo = sym_contract_general(Ampo, Bmpo, [2, 4], [2, 1]; backend=be, poison_output=true)
                _expect(!_has_nan(Cmpo) && norm(sym_to_dense(Cmpo) - ref_mpo) < tol)
            end

            # 4. Partial trace
            for (cl, dl) in ((2, 2), (1, 1))
                pt = sym_partial_trace(A, cl, dl)
                _expect(_verify_128B_alignment(pt))
                _expect(norm(sym_to_dense(pt) - dense_ptrace_ref(A, cl, dl)) < tol)
            end

            # 5. Untruncated & truncated SVD (dense singular values & S_EE)
            F = sym_svd(T22)
            _expect(_verify_128B_alignment(F.U) && _verify_128B_alignment(F.Vt))
            _expect(sym_norm((F.U * F.S_tensor) * F.Vt - T22) < tol)
            Ib = _sym_id(T, F.S_tensor.codomain)
            _expect(sym_norm(F.U' * F.U - Ib) < tol && sym_norm(F.Vt * F.Vt' - Ib) < tol)
            _expect(F.discarded_weight < tol)

            d_svals = svdvals(reshape(d22, sym_int_dim(V1) * sym_int_dim(V2), sym_int_dim(V3) * sym_int_dim(V4)))
            sym_svals = Float64[]
            for (c, svec) in F.S_sectors
                dc = round(Int, sector_dim(c))
                for σ in svec, _ in 1:dc
                    push!(sym_svals, Float64(σ))
                end
            end
            sort!(sym_svals; rev=true)
            length(sym_svals) < length(d_svals) && append!(sym_svals, zeros(length(d_svals) - length(sym_svals)))
            _expect(norm(sym_svals[1:length(d_svals)] - d_svals) < tol)

            p_d = (d_svals .^ 2) ./ sum(abs2, d_svals)
            S_ee_d = -sum(p > 1e-30 ? p * log(p) : 0.0 for p in p_d)
            _expect(abs(F.entanglement_entropy - S_ee_d) < tol)

            if F.kept_quantum_dim > 2.0
                target_d = max(1.0, floor(F.kept_quantum_dim / 2.0))
                Ft = sym_svd(T22; maxdim=target_d, keep_at_least_one_multiplet=true)
                _expect(abs(sym_norm(T22 - (Ft.U * Ft.S_tensor) * Ft.Vt)^2 - Ft.discarded_weight) < trunc_tol)
                _expect((Ft.kept_quantum_dim <= target_d + 1e-12) || (Ft.kept_multiplet_dim == 1))
            end
            Fc = sym_svd(T22; cutoff=1e-2, keep_at_least_one_multiplet=true)
            _expect(abs(sym_norm(T22 - (Fc.U * Fc.S_tensor) * Fc.Vt)^2 - Fc.discarded_weight) < trunc_tol)
        end
    end
end

function verify_dense_smoke(name::String, V1::SymSpace{S}, V2::SymSpace{S}, rng::AbstractRNG) where {S}
    @testset "Smoke Check: $name" begin
        A = rand_sym_tensor(rng, ComplexF64, [V1, V2], [V1, V2])
        B = rand_sym_tensor(rng, ComplexF64, [V2, sym_dual(V1)], [V1, V2])
        _expect(abs(sym_norm(A) - norm(sym_to_dense(A))) < TENSOR_TOL)
        Ap = sym_permute_and_bend(A, [2, 1], [4, 3])
        _expect(norm(sym_to_dense(Ap) - sym_fermionic_permute_dense(sym_to_dense(A), A.codomain, A.domain, [2, 1], [4, 3])) < TENSOR_TOL)
        ref = dense_contract_ref(A, B, [1, 4], [2, 1])
        for be in (CPUBackend(), MockGPUBackend(complex_mode=:split_real_grouped))
            C = sym_contract_general(A, B, [1, 4], [2, 1]; backend=be, poison_output=true)
            _expect(!_has_nan(C) && norm(sym_to_dense(C) - ref) < TENSOR_TOL)
        end
        F = sym_svd(A)
        _expect(sym_norm((F.U * F.S_tensor) * F.Vt - A) < TENSOR_TOL)
    end
end

# ==============================================================================
# Suite B: Dedicated SU(3) Outer Multiplicity (N^8_{88} = 2)
# ==============================================================================

function verify_su3_outer_multiplicity(rng::AbstractRNG)
    s3, s3b, s8 = SU3Sector(1, 0), SU3Sector(0, 1), SU3Sector(1, 1)
    V8  = SymSpace([s8 => 1]; isdual=false)
    V8d = SymSpace([s8 => 1]; isdual=true)
    V3  = SymSpace([s3 => 1]; isdual=false)

    @testset "SU(3) Outer Multiplicity N^8_{88}=2" begin
        _expect(sector_Nsymbol(s8, s8, s8) == 2 && fusion_style(SU3Sector) isa GenericFusion)
        A_su3 = sym_bend_left_cod_to_dom_2leg(s8, s8, s8, false)
        _expect(size(A_su3) == (2, 2) && norm(A_su3 * adjoint(A_su3) - I) < TENSOR_TOL)

        for T in (Float64, ComplexF64)
            T88 = rand_sym_tensor(rng, T, [V8, V8], [V8])
            _expect(length(T88.blocks) == 2 && sort([bm.f_cod.vertices[1] for bm in T88.blocks]) == [1, 2])
            _expect(abs(sym_norm(T88) - norm(sym_to_dense(T88))) < TENSOR_TOL)

            # k=2 swap (F*R*F^†) on [V3, V8, V8] <- [V3]
            T31 = rand_sym_tensor(rng, T, [V3, V8, V8], [V3])
            d31 = sym_to_dense(T31)
            for (pc, pd) in (([1, 3, 2], [4]), ([1, 2], [4, 3]))
                _expect(norm(sym_to_dense(sym_permute_and_bend(T31, pc, pd)) - permutedims(d31, vcat(pc, pd))) < TENSOR_TOL)
            end

            # Partial trace vertex matching + SVD on [V8, V8] <- [V8, V8]
            T8888 = rand_sym_tensor(rng, T, [V8, V8], [V8, V8])
            _expect(norm(sym_to_dense(sym_partial_trace(T8888, 2, 2)) - dense_ptrace_ref(T8888, 2, 2)) < TENSOR_TOL)
            F = sym_svd(T8888)
            _expect(sym_norm((F.U * F.S_tensor) * F.Vt - T8888) < TENSOR_TOL)

            # Multi-wave canonical & general contractions on CPU + MockGPU
            A_n2 = rand_sym_tensor(rng, T, [V8], [V8, V8])
            B_n2 = rand_sym_tensor(rng, T, [V8, V8], [V8])
            T_n2 = rand_sym_tensor(rng, T, [V8, V8d], [V8])
            ref_c = reshape(sym_to_dense(A_n2), 8, 64) * reshape(sym_to_dense(B_n2), 64, 8)
            ref_g = dense_contract_ref(T_n2, B_n2, [3], [1])
            for be in _backends_for(T)
                C_n2, p_n2 = sym_contract_canonical(A_n2, B_n2; backend=be, poison_output=true)
                _expect(sym_verify_plan_contracts(C_n2, A_n2, B_n2, p_n2) && p_n2.max_fan_in >= 2 && !_has_nan(C_n2))
                _expect(norm(sym_to_dense(C_n2) - ref_c) < TENSOR_TOL)
                Cg = sym_contract_general(T_n2, B_n2, [3], [1]; backend=be, poison_output=true)
                _expect(!_has_nan(Cg) && norm(sym_to_dense(Cg) - ref_g) < TENSOR_TOL)
            end
        end
    end
end

# ==============================================================================
# Suite C: Topological Anyons (Categorical Invariants Without Dense Embedding)
# ==============================================================================

function verify_anyon_sector(fix::TensorFixture{S}, rng::AbstractRNG;
                             eltypes=(Float64, ComplexF64)) where {S<:AbstractSector}
    V1, V2, V3, V4, Vs = fix.V1, fix.V2, fix.V3, fix.V4, fix.V_small
    @testset "Anyonic Categorical Invariants: $(fix.name)" begin
        _expect(!has_dense_cg(S) && braiding_style(S) isa Anyonic)
        @test_throws ArgumentError sym_to_dense(rand_sym_tensor(rng, Float64, [V1], [V1]))

        for T in eltypes
            A = rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
            B = rand_sym_tensor(rng, T, [V1, V2], [V1, V2])
            X = rand_sym_tensor(rng, T, [V1, V2], [V3])
            Y = rand_sym_tensor(rng, T, [V1, V2], [V3])
            _expect(_verify_128B_alignment(A))
            _expect(abs(real(sym_dot(A, A)) - sym_norm(A)^2) < TENSOR_TOL && abs(imag(sym_dot(A, A))) < TENSOR_TOL)
            _expect(abs(sym_dot(A, B) - conj(sym_dot(B, A))) < TENSOR_TOL)
            _expect(abs(sym_dot(A * X, Y) - sym_dot(X, A' * Y)) < TENSOR_TOL)
            _expect(sym_norm(sym_adjoint(A * B) - sym_adjoint(B) * sym_adjoint(A)) < TENSOR_TOL)
            _expect(abs(sym_tr(A * B) - sym_tr(B * A)) < TENSOR_TOL)

            # Irrational quantum-dimension trace & partial trace
            I1, I12 = _sym_id(T, V1), _sym_id(T, [V1, V2])
            _expect(abs(sym_tr(I1) - sym_dim(V1)) < TENSOR_TOL)
            _expect(abs(sym_tr(I12) - sym_dim(V1) * sym_dim(V2)) < TENSOR_TOL)
            _expect(sym_norm(sym_partial_trace(I12, 2, 2) - sym_dim(V2) * I1) < TENSOR_TOL)

            # Associativity (A*B)*C == A*(B*C) across CPU & MockGPU with poison_output=true
            A3 = rand_sym_tensor(rng, T, [V1], [V2, V3])
            B3 = rand_sym_tensor(rng, T, [V2, V3], [V3, V4])
            C3 = rand_sym_tensor(rng, T, [V3, V4], [V1])
            ref_lhs = nothing
            for be in _backends_for(T)
                AB, _  = sym_contract_canonical(A3, B3; backend=be, poison_output=true)
                LHS, _ = sym_contract_canonical(AB, C3; backend=be, poison_output=true)
                BC, _  = sym_contract_canonical(B3, C3; backend=be, poison_output=true)
                RHS, _ = sym_contract_canonical(A3, BC; backend=be, poison_output=true)
                _expect(!_has_nan(LHS) && sym_norm(LHS - RHS) < TENSOR_TOL)
                ref_lhs === nothing ? (ref_lhs = LHS) : _expect(sym_norm(LHS - ref_lhs) < TENSOR_TOL)
            end

            # Zero-swap planar bends + non-involutive anyonic braid (R^2 != I)
            T21 = rand_sym_tensor(rng, T, [V1, V2], [V3])
            T21_b = sym_permute_and_bend(T21, [1], [3, 2])
            _expect(abs(sym_norm(T21_b) - sym_norm(T21)) < TENSOR_TOL)
            _expect(sym_norm(sym_permute_and_bend(T21_b, [1, 3], [2]) - T21) < TENSOR_TOL)

            T21_over = sym_permute_and_bend(T21, [2, 1], [3]; inv_braid=false)
            _expect(sym_norm(sym_permute_and_bend(T21_over, [2, 1], [3]; inv_braid=true) - T21) < TENSOR_TOL)
            _expect(sym_norm(sym_permute_and_bend(T21_over, [2, 1], [3]; inv_braid=false) - T21) > 1e-3)

            # SVD reconstruction, isometry & irrational-qdim truncation
            A_svd = rand_sym_tensor(rng, T, [V1, V2], [V3, V4])
            F = sym_svd(A_svd)
            Ib = _sym_id(T, F.S_tensor.codomain)
            _expect(sym_norm((F.U * F.S_tensor) * F.Vt - A_svd) < TENSOR_TOL)
            _expect(sym_norm(F.U' * F.U - Ib) < TENSOR_TOL && sym_norm(F.Vt * F.Vt' - Ib) < TENSOR_TOL)
            Ft = sym_svd(A_svd; maxdim=F.kept_quantum_dim / 2.0, keep_at_least_one_multiplet=true)
            _expect(abs(sym_norm(A_svd - (Ft.U * Ft.S_tensor) * Ft.Vt)^2 - Ft.discarded_weight) < TRUNC_TOL)
        end
    end
end

# ==============================================================================
# Suite D: Arena Alignment, Plan Guards, Weighted DAG, Edge Cases & CUDABackend
# ==============================================================================

function verify_arena_plan_guards(rng::AbstractRNG)
    V = SymSpace([SU2Sector(0) => 2, SU2Sector(1) => 2]; isdual=false)
    cpu = CPUBackend()
    gpu_split = MockGPUBackend(complex_mode=:split_real_grouped)
    gpu_bucket = MockGPUBackend(complex_mode=:bucketed_uniform_alpha)

    @testset "Arena Alignment, Plan Contracts, Weighted DAG & CUDABackend Fail-Fast" begin
        # 1. Alignment arithmetic & physical alignment rejection
        @test effective_alignment(DEFAULT_GPU_ALIGNMENT, Float64) == 128
        @test effective_alignment(DEFAULT_GPU_ALIGNMENT, NTuple{3, Float64}) == 384
        @test align_up(1, 128) == 128 && align_up(256, 128) == 256

        A = rand_sym_tensor(rng, Float64, [V], [V, V])
        B = rand_sym_tensor(rng, Float64, [V, V], [V])
        C = SymTensor{SU2Sector, Float64}([V], [V]; zero_init=true)
        plan = sym_plan_canonical_contraction(A, B, C)
        @test sym_verify_plan_contracts(C, A, B, plan) && plan.max_fan_in >= 2
        @test _verify_128B_alignment(A) && _verify_128B_alignment(C)
        @test_throws ArgumentError assert_physical_alignment(A.arena, 8, A.blocks[1].nbytes)
        @test_throws BoundsError assert_physical_alignment(A.arena, sizeof(A.arena), A.blocks[1].nbytes)

        # 2. Aliasing & arena overlap rejection
        Asq = rand_sym_tensor(rng, Float64, [V], [V])
        Bsq = rand_sym_tensor(rng, Float64, [V], [V])
        @test arenas_overlap(Asq.arena, Asq.arena) && !arenas_overlap(Asq.arena, Bsq.arena)
        @test_throws ArgumentError sym_assert_non_aliasing(Asq, Asq, Bsq)
        @test_throws ArgumentError sym_assert_non_aliasing(Bsq, Asq, Bsq)

        # 3. Corrupted ContractionPlan rejection (write conflict, beta=0/1, edge count)
        op1 = plan.waves[1][1]
        @test_throws ErrorException sym_verify_plan_contracts(C, A, B, ContractionPlan{Float64}([[op1, op1]], plan.zero_fill_blocks, 2, 1))
        op_b1 = WeightedBlockGemm{Float64}(op1.a_block_id, op1.b_block_id, op1.c_block_id,
            op1.a_byte_offset, op1.b_byte_offset, op1.c_byte_offset,
            op1.transA, op1.transB, op1.M, op1.N, op1.K, op1.lda, op1.ldb, op1.ldc, op1.alpha, 1.0)
        @test_throws ErrorException sym_verify_plan_contracts(C, A, B, ContractionPlan{Float64}([[op_b1]], plan.zero_fill_blocks, 1, 1))
        op_b0 = WeightedBlockGemm{Float64}(op1.a_block_id, op1.b_block_id, op1.c_block_id,
            op1.a_byte_offset, op1.b_byte_offset, op1.c_byte_offset,
            op1.transA, op1.transB, op1.M, op1.N, op1.K, op1.lda, op1.ldb, op1.ldc, op1.alpha, 0.0)
        @test_throws ErrorException sym_verify_plan_contracts(C, A, B, ContractionPlan{Float64}([[op1], [op_b0]], plan.zero_fill_blocks, 2, 2))
        @test_throws ErrorException sym_verify_plan_contracts(C, A, B, ContractionPlan{Float64}(plan.waves, plan.zero_fill_blocks, plan.raw_edge_count + 1, plan.max_fan_in))

        # 4. Weighted recoupled DAG with transA/transB & complex weights on NaN-poisoned arena
        Ac = rand_sym_tensor(rng, ComplexF64, [V], [V])
        Bc = rand_sym_tensor(rng, ComplexF64, [V], [V])
        Cc_cpu = SymTensor{SU2Sector, ComplexF64}([V], [V]; zero_init=false)
        Cc_gpu = SymTensor{SU2Sector, ComplexF64}([V], [V]; zero_init=false)
        poison_nan!(Cc_cpu.arena); poison_nan!(Cc_gpu.arena)
        w_edges = [(i, i, i, 'N', 'C', ComplexF64(0.7, 0.4)) for i in 1:length(Ac.blocks)]
        append!(w_edges, [(i, i, i, 'T', 'N', ComplexF64(-0.3, 0.9)) for i in 1:length(Ac.blocks)])
        wplan = sym_plan_weighted_recoupled_contraction(Ac, Bc, Cc_cpu, w_edges)
        @test wplan.max_fan_in == 2 && sym_verify_plan_contracts(Cc_cpu, Ac, Bc, wplan)
        @test_throws ArgumentError sym_execute_plan!(gpu_split, Cc_gpu, Ac, Bc, wplan)
        sym_execute_plan!(cpu, Cc_cpu, Ac, Bc, wplan)
        poison_nan!(Cc_gpu.arena)
        sym_execute_plan!(gpu_bucket, Cc_gpu, Ac, Bc, wplan)
        @test !_has_nan(Cc_cpu) && !_has_nan(Cc_gpu) && sym_norm(Cc_cpu - Cc_gpu) < TENSOR_TOL
        for i in 1:length(Ac.blocks)
            ref_M = ComplexF64(0.7, 0.4) * (sym_block_matrix(Ac, i) * adjoint(sym_block_matrix(Bc, i))) +
                    ComplexF64(-0.3, 0.9) * (transpose(sym_block_matrix(Ac, i)) * sym_block_matrix(Bc, i))
            @test norm(sym_block_matrix(Cc_cpu, i) - ref_M) < TENSOR_TOL
        end

        # 5. CUDABackend fail-fast vs opt-in CPU fallback
        C_ref, _ = sym_contract_canonical(A, B; backend=cpu, poison_output=true)
        C_fb, _  = sym_contract_canonical(A, B; backend=CUDABackend(allow_cpu_fallback=true), poison_output=true)
        @test sym_norm(C_fb - C_ref) < TENSOR_TOL
        if !detect_gpu_stack().cuda_functional
            @test_throws ErrorException sym_contract_canonical(A, B; backend=CUDABackend(allow_cpu_fallback=false))
        end

        # 6. Empty tensor, rank-0 scalar, mixed-eltype outer/scalar contraction & weight_map zero-fill
        V0, V1 = SymSpace([Z2Sector(0) => 2]), SymSpace([Z2Sector(1) => 2])
        T_empty = rand_sym_tensor(rng, Float64, [V0], [V1])
        @test isempty(T_empty.blocks) && sym_norm(T_empty) == 0.0 && sym_svd(T_empty).kept_quantum_dim == 0.0
        T00 = rand_sym_tensor(rng, ComplexF64, SymSpace{SU2Sector}[], SymSpace{SU2Sector}[])
        @test abs(sym_to_dense(T00)[] - sym_tr(T00)) < TENSOR_TOL
        Am = rand_sym_tensor(rng, Float64, [V], [V])
        Bm = rand_sym_tensor(rng, ComplexF64, [V], [V])
        C_sc = sym_contract_general(Am, Bm, [1, 2], [2, 1]; backend=gpu_bucket, poison_output=true)
        dAm, dBm = sym_to_dense(Am), sym_to_dense(Bm)
        @test abs(sym_to_dense(C_sc)[] - sum(dAm[i, j] * dBm[j, i] for i in axes(dAm, 1), j in axes(dAm, 2))) < TENSOR_TOL
    end
end

# ==============================================================================
# Execute Tensor & Contraction Verification Suite
# ==============================================================================

let rng = MersenneTwister(20261225)
    dense_fixtures = Any[
        TensorFixture("Z3Sector",
            SymSpace([Z3Sector(0) => 1, Z3Sector(1) => 2, Z3Sector(2) => 1]; isdual=false),
            SymSpace([Z3Sector(0) => 1, Z3Sector(1) => 1, Z3Sector(2) => 2]; isdual=true),
            SymSpace([Z3Sector(0) => 2, Z3Sector(1) => 1, Z3Sector(2) => 1]; isdual=false),
            SymSpace([Z3Sector(0) => 1, Z3Sector(1) => 2, Z3Sector(2) => 1]; isdual=true),
            SymSpace([Z3Sector(0) => 1]; isdual=false)),
        TensorFixture("U1Sector",
            SymSpace([U1Sector(-1) => 1, U1Sector(0) => 2, U1Sector(1) => 1]; isdual=false),
            SymSpace([U1Sector(-1) => 2, U1Sector(0) => 1, U1Sector(1) => 1]; isdual=true),
            SymSpace([U1Sector(0) => 1, U1Sector(1) => 2, U1Sector(2) => 1]; isdual=false),
            SymSpace([U1Sector(-1) => 1, U1Sector(0) => 1, U1Sector(1) => 2]; isdual=true),
            SymSpace([U1Sector(0) => 1]; isdual=false)),
        TensorFixture("FermionNumber",
            SymSpace([FermionNumber(-1) => 1, FermionNumber(0) => 1, FermionNumber(1) => 2]; isdual=false),
            SymSpace([FermionNumber(-1) => 1, FermionNumber(0) => 2, FermionNumber(1) => 1]; isdual=true),
            SymSpace([FermionNumber(0) => 1, FermionNumber(1) => 1, FermionNumber(2) => 1]; isdual=false),
            SymSpace([FermionNumber(-1) => 1, FermionNumber(0) => 1, FermionNumber(1) => 2]; isdual=true),
            SymSpace([FermionNumber(0) => 1]; isdual=false)),
        TensorFixture("HubbardSU2",
            SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 2, HubbardSU2(2, 0) => 1]; isdual=false),
            SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 1, HubbardSU2(-1, 1) => 1]; isdual=true),
            SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 1, HubbardSU2(2, 0) => 1]; isdual=false),
            SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 1, HubbardSU2(2, 0) => 1]; isdual=true),
            SymSpace([HubbardSU2(0, 0) => 1]; isdual=false)),
        TensorFixture("O2Sector",
            SymSpace([O2Sector(0, 0) => 1, O2Sector(0, 1) => 1, O2Sector(2) => 2]; isdual=false),
            SymSpace([O2Sector(0, 0) => 1, O2Sector(0, 1) => 1, O2Sector(2) => 1]; isdual=true),
            SymSpace([O2Sector(0, 1) => 1, O2Sector(2) => 1, O2Sector(4) => 1]; isdual=false),
            SymSpace([O2Sector(0, 0) => 1, O2Sector(2) => 1]; isdual=true),
            SymSpace([O2Sector(0, 0) => 1]; isdual=false)),
        TensorFixture("D3Sector",
            SymSpace([D3Sector(0, false) => 1, D3Sector(0, true) => 1, D3Sector(1, false) => 2]; isdual=false),
            SymSpace([D3Sector(0, false) => 1, D3Sector(0, true) => 1, D3Sector(1, false) => 1]; isdual=true),
            SymSpace([D3Sector(0, false) => 1, D3Sector(1, false) => 2]; isdual=false),
            SymSpace([D3Sector(0, true) => 1, D3Sector(1, false) => 1]; isdual=true),
            SymSpace([D3Sector(0, false) => 1]; isdual=false)),
        TensorFixture("SU3Sector(3,3bar)",
            SymSpace([SU3Sector(0, 0) => 1, SU3Sector(1, 0) => 1, SU3Sector(0, 1) => 1]; isdual=false),
            SymSpace([SU3Sector(0, 0) => 1, SU3Sector(1, 0) => 1, SU3Sector(0, 1) => 1]; isdual=true),
            SymSpace([SU3Sector(0, 0) => 1, SU3Sector(1, 0) => 1]; isdual=false),
            SymSpace([SU3Sector(0, 0) => 1, SU3Sector(0, 1) => 1]; isdual=true),
            SymSpace([SU3Sector(0, 0) => 1]; isdual=false)),
    ]
    for fix in dense_fixtures
        verify_dense_sector_full(fix, rng; eltypes=(ComplexF64,))
    end

    # SU2Sector full suite (Float64 + ComplexF64) + Float32/ComplexF32 precision spot-check
    su2_fix = TensorFixture("SU2Sector",
        SymSpace([SU2Sector(0) => 1, SU2Sector(1) => 2, SU2Sector(2) => 1]; isdual=false),
        SymSpace([SU2Sector(0) => 1, SU2Sector(1) => 1, SU2Sector(2) => 1]; isdual=true),
        SymSpace([SU2Sector(0) => 1, SU2Sector(1) => 2]; isdual=false),
        SymSpace([SU2Sector(1) => 1, SU2Sector(2) => 1]; isdual=true),
        SymSpace([SU2Sector(0) => 1]; isdual=false))
    verify_dense_sector_full(su2_fix, rng; eltypes=(Float64, ComplexF64))

    @testset "Single Precision Spot-Check (Float32 / ComplexF32)" begin
        V32 = SymSpace([SU2Sector(0) => 1, SU2Sector(1) => 2]; isdual=false)
        for T in (Float32, ComplexF32)
            A32 = rand_sym_tensor(rng, T, [V32], [V32, V32])
            B32 = rand_sym_tensor(rng, T, [V32, V32], [V32])
            C32, p32 = sym_contract_canonical(A32, B32; backend=MockGPUBackend(), poison_output=true)
            @test sym_verify_plan_contracts(C32, A32, B32, p32) && !_has_nan(C32) && _verify_128B_alignment(C32)
            ref32 = reshape(sym_to_dense(A32), sym_int_dim(V32), :) * reshape(sym_to_dense(B32), :, sym_int_dim(V32))
            @test norm(sym_to_dense(C32) - ref32) < TOL32
            F32 = sym_svd(A32)
            @test sym_norm((F32.U * F32.S_tensor) * F32.Vt - A32) < TOL32
        end
    end

    # Compact smoke checks on Z2 and SO4 (Trivial & FermionParity covered in test_sectors & test_dmrg)
    verify_dense_smoke("Z2Sector",
        SymSpace([Z2Sector(0) => 2, Z2Sector(1) => 2]; isdual=false), SymSpace([Z2Sector(0) => 1, Z2Sector(1) => 2]; isdual=true), rng)
    verify_dense_smoke("SO4Sector",
        SymSpace([SO4Sector(0, 0) => 1, SO4Sector(1, 1) => 1]; isdual=false), SymSpace([SO4Sector(0, 0) => 1, SO4Sector(1, 1) => 1]; isdual=true), rng)

    verify_su3_outer_multiplicity(rng)

    verify_anyon_sector(TensorFixture("FibonacciAnyon",
        SymSpace([FibonacciAnyon(:I) => 2, FibonacciAnyon(:τ) => 2]; isdual=false),
        SymSpace([FibonacciAnyon(:I) => 1, FibonacciAnyon(:τ) => 2]; isdual=true),
        SymSpace([FibonacciAnyon(:I) => 2, FibonacciAnyon(:τ) => 1]; isdual=false),
        SymSpace([FibonacciAnyon(:I) => 1, FibonacciAnyon(:τ) => 2]; isdual=true),
        SymSpace([FibonacciAnyon(:I) => 1]; isdual=false)), rng; eltypes=(ComplexF64,))

    verify_anyon_sector(TensorFixture("IsingAnyon",
        SymSpace([IsingAnyon(:I) => 1, IsingAnyon(:σ) => 2, IsingAnyon(:ψ) => 1]; isdual=false),
        SymSpace([IsingAnyon(:I) => 1, IsingAnyon(:σ) => 1, IsingAnyon(:ψ) => 1]; isdual=true),
        SymSpace([IsingAnyon(:I) => 1, IsingAnyon(:σ) => 2, IsingAnyon(:ψ) => 1]; isdual=false),
        SymSpace([IsingAnyon(:I) => 1, IsingAnyon(:σ) => 1, IsingAnyon(:ψ) => 1]; isdual=true),
        SymSpace([IsingAnyon(:I) => 1]; isdual=false)), rng; eltypes=(ComplexF64,))

    verify_arena_plan_guards(rng)
end
