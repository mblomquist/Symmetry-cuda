#!/usr/bin/env julia
# End-to-end 16-gate verification & microbenchmark script for poc_su2_gpu/
# Implements every pass criterion G1-G16 from RFC_SU2_GPU_POC.md (v2).
#
# Usage:
#   julia --project=poc_su2_gpu poc_su2_gpu/scripts/verify_poc.jl [--backend=cpu|mockgpu|cuda] [--allow-cpu-fallback]

using LinearAlgebra
using Printf
using Random
using Test
using PoCSU2GPU

# Parse CLI flags
function parse_args(args)
    backend_name = "cpu"
    allow_fallback = false
    for a in args
        if startswith(a, "--backend=")
            backend_name = lowercase(split(a, "="; limit=2)[2])
        elseif a == "--allow-cpu-fallback"
            allow_fallback = true
        else
            throw(ArgumentError("Unknown CLI argument: $a"))
        end
    end
    return backend_name, allow_fallback
end

function make_backend(name::String, allow_fallback::Bool)
    name == "cpu" && return CPUBackend()
    name == "mockgpu" && return MockGPUBackend()
    name == "cuda" && return CUDABackend(; allow_cpu_fallback=allow_fallback)
    throw(ArgumentError("Unsupported --backend=$name (expected cpu, mockgpu, or cuda)"))
end

# Dense reference contraction over arbitrary legsA and legsB
function dense_contract(A::Array{TA}, B::Array{TB}, legsA::Vector{Int}, legsB::Vector{Int}) where {TA, TB}
    NA, NB = ndims(A), ndims(B)
    openA = [k for k in 1:NA if !(k in legsA)]
    openB = [k for k in 1:NB if !(k in legsB)]
    Ap = isempty(openA) && isempty(legsA) ? A : permutedims(A, vcat(openA, legsA))
    Bp = isempty(openB) && isempty(legsB) ? B : permutedims(B, vcat(legsB, openB))
    szA = size(Ap)
    szB = size(Bp)
    n_openA = length(openA)
    n_con = length(legsA)
    n_openB = length(openB)
    d_openA = n_openA == 0 ? 1 : prod(szA[1:n_openA])
    d_con = n_con == 0 ? 1 : prod(szA[(n_openA + 1):end])
    d_openB = n_openB == 0 ? 1 : prod(szB[(n_con + 1):end])
    Cmat = reshape(Ap, d_openA, d_con) * reshape(Bp, d_con, d_openB)
    out_dims = vcat([szA[k] for k in 1:n_openA], [szB[n_con + k] for k in 1:n_openB])
    if isempty(out_dims)
        out = Array{promote_type(TA, TB), 0}(undef)
        out[] = Cmat[1, 1]
        return out
    end
    return reshape(Cmat, Tuple(out_dims))
end

# Dense reference partial trace over modes (i, j)
function dense_partial_trace(A::Array{T}, leg1::Int, leg2::Int) where {T}
    N = ndims(A)
    keep = [k for k in 1:N if k != leg1 && k != leg2]
    Ap = permutedims(A, vcat(keep, [leg1, leg2]))
    sz = size(Ap)
    d_keep = isempty(keep) ? 1 : prod(sz[1:length(keep)])
    d_tr = sz[end]
    @assert sz[end - 1] == d_tr
    A3 = reshape(Ap, d_keep, d_tr, d_tr)
    out_vec = zeros(T, d_keep)
    for t in 1:d_tr
        out_vec .+= view(A3, :, t, t)
    end
    if isempty(keep)
        out = Array{T, 0}(undef)
        out[] = out_vec[1]
        return out
    end
    return reshape(out_vec, Tuple(sz[1:length(keep)]))
end

rel_err(A, B) = norm(A .- B) / max(norm(B), 1e-30)

function run_verification(backend_name::String, allow_fallback::Bool)
    backend = make_backend(backend_name, allow_fallback)
    gpu_info = detect_gpu_stack()
    println("======================================================================")
    println(" PoC SU(2) GPU Scoping Verification Suite (16-Gate RFC v2 Pass Criteria)")
    println("======================================================================")
    println("Julia version    : ", VERSION)
    println("Selected backend : ", typeof(backend))
    println("GPU stack probe  : ", gpu_info)
    println("----------------------------------------------------------------------")

    @testset "PoCSU2GPU 16-Gate Verification" begin

        # ------------------------------------------------------------------
        # G1: Direct Dense-CG Verification of F, R, A, B, Z + 24 6j symm +
        #     Biedenharn-Elliott Pentagon + Hexagon + j=10 + j=60 overflow
        # ------------------------------------------------------------------
        @testset "G1: Direct Dense-CG Verification of F, R, A, B, Z & Higher-Spin Safety" begin
            # 1a. CG orthogonality & completeness for j <= 3/2
            max_cg_orth = 0.0
            for ta in 0:3, tb in 0:3
                a, b = SU2Irrep(ta), SU2Irrep(tb)
                da, db = dim(a), dim(b)
                U = zeros(Float64, da * db, da * db)
                col = 0
                for c in fusion_product(a, b)
                    C = fusion_tensor(a, b, c)
                    for kc in 1:dim(c)
                        col += 1
                        U[:, col] = vec(C[:, :, kc])
                    end
                end
                @test col == da * db
                max_cg_orth = max(max_cg_orth, norm(U' * U - I), norm(U * U' - I))
            end
            @test max_cg_orth < 1e-13

            # 1b. Direct CG verification of F-symbol across a,b,c,d <= 2 including
            #     asymmetric (1/2, 1, 3/2, 2) and (-1)^(a+b+c+d) == -1 case (1/2, 1/2, 1, 1)
            max_F_cg_err = 0.0
            max_F_unit_err = 0.0
            test_quads = [
                (1, 1, 2, 2), (1, 2, 3, 4), (1, 1, 1, 1), (2, 2, 2, 2),
                (1, 3, 2, 4), (2, 3, 1, 2), (3, 3, 2, 2), (1, 2, 1, 2)
            ]
            for (ta, tb, tc, td) in test_quads
                a, b, c, d = SU2Irrep(ta), SU2Irrep(tb), SU2Irrep(tc), SU2Irrep(td)
                es = [e for e in fusion_product(a, b) if is_allowed(e, c, d)]
                fs = [f for f in fusion_product(b, c) if is_allowed(a, f, d)]
                Fmat = [fsymbol(a, b, c, d, e, f) for e in es, f in fs]
                if !isempty(Fmat)
                    max_F_unit_err = max(max_F_unit_err, norm(Fmat' * Fmat - I))
                end
                for ma in -ta:2:ta, mb in -tb:2:tb, mc in -tc:2:tc
                    md = ma + mb + mc
                    abs(md) <= td || continue
                    for e in es
                        lhs = cg_coeff(a, ma, b, mb, e, ma + mb) * cg_coeff(e, ma + mb, c, mc, d, md)
                        rhs = sum(fsymbol(a, b, c, d, e, f) * cg_coeff(b, mb, c, mc, f, mb + mc) *
                                  cg_coeff(a, ma, f, mb + mc, d, md) for f in fs; init=0.0)
                        max_F_cg_err = max(max_F_cg_err, abs(lhs - rhs))
                    end
                end
            end
            @test max_F_cg_err < 1e-13
            @test max_F_unit_err < 1e-13
            @test isapprox(fsymbol(SU2Irrep(1), SU2Irrep(1), SU2Irrep(2), SU2Irrep(2), SU2Irrep(0), SU2Irrep(1)), -1 / sqrt(3); atol=1e-14)
            @test isapprox(fsymbol(SU2Irrep(1), SU2Irrep(2), SU2Irrep(3), SU2Irrep(4), SU2Irrep(1), SU2Irrep(5)), 2 / sqrt(5); atol=1e-14)

            # 1c. Direct CG verification of R, A, B, Z
            max_R_err = 0.0
            max_A_err = 0.0
            max_B_err = 0.0
            for ta in 0:4, tb in 0:4
                a, b = SU2Irrep(ta), SU2Irrep(tb)
                Za, Zb = z_metric(a), z_metric(b)
                @test norm(Za * Za - fs_phase(a) * I) < 1e-14
                @test norm(transpose(Za) - fs_phase(a) * Za) < 1e-14
                for c in fusion_product(a, b)
                    C_ab = fusion_tensor(a, b, c)
                    C_ba = fusion_tensor(b, a, c)
                    max_R_err = max(max_R_err, norm(permutedims(C_ba, (2, 1, 3)) .- rsymbol(a, b, c) .* C_ab))
                    # Check A-symbol & B-symbol directly against CGs and Fsymbol-derived definitions
                    A_from_F = sqrt(dim(a) * dim(b) / dim(c)) * fs_phase(a) * fsymbol(a, a, b, b, unit(SU2Irrep), c)
                    B_from_F = sqrt(dim(a) * dim(b) / dim(c)) * fsymbol(a, b, b, a, c, unit(SU2Irrep))
                    @test abs(asymbol(a, b, c) - A_from_F) < 1e-13
                    @test abs(bsymbol(a, b, c) - B_from_F) < 1e-13
                    for ma in -ta:2:ta, mb in -tb:2:tb
                        mc = ma + mb
                        abs(mc) <= c.two_j || continue
                        z_a_val = iseven((ta - ma) ÷ 2) ? 1.0 : -1.0
                        z_b_val = iseven((tb - mb) ÷ 2) ? 1.0 : -1.0
                        lhsA = z_a_val * cg_coeff(a, ma, b, mb, c, mc)
                        rhsA = sqrt(dim(c) / dim(b)) * asymbol(a, b, c) * cg_coeff(a, -ma, c, mc, b, mb)
                        max_A_err = max(max_A_err, abs(lhsA - rhsA))

                        lhsB = z_b_val * cg_coeff(a, ma, b, mb, c, mc)
                        rhsB = sqrt(dim(c) / dim(a)) * bsymbol(a, b, c) * cg_coeff(c, mc, b, -mb, a, ma)
                        max_B_err = max(max_B_err, abs(lhsB - rhsB))
                    end
                end
            end
            @test max_R_err < 1e-14
            @test max_A_err < 1e-13
            @test max_B_err < 1e-13

            # 1d. All 24 classical tetrahedral symmetries of Wigner 6j
            a, b, e, c, d, f = SU2Irrep(2), SU2Irrep(3), SU2Irrep(3), SU2Irrep(4), SU2Irrep(3), SU2Irrep(5)
            ref6j = wigner6j(a, b, e, c, d, f)
            @test abs(ref6j) > 1e-3
            col_perms = [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]
            row_flips = [(false, false, false), (true, true, false), (true, false, true), (false, true, true)]
            top = (a, b, e); bot = (c, d, f)
            max_sym_err = 0.0
            for p in col_perms, fl in row_flips
                t1 = fl[1] ? bot[p[1]] : top[p[1]]; b1 = fl[1] ? top[p[1]] : bot[p[1]]
                t2 = fl[2] ? bot[p[2]] : top[p[2]]; b2 = fl[2] ? top[p[2]] : bot[p[2]]
                t3 = fl[3] ? bot[p[3]] : top[p[3]]; b3 = fl[3] ? top[p[3]] : bot[p[3]]
                max_sym_err = max(max_sym_err, abs(wigner6j(t1, t2, t3, b1, b2, b3) - ref6j))
            end
            @test max_sym_err < 1e-14

            # 1e. Biedenharn-Elliott Pentagon Identity (on F-symbols)
            # sum_y F^{a,b,c}_x[w,y] * F^{a,y,d}_f[x,z] * F^{b,c,d}_z[y,u] == F^{w,c,d}_f[x,u] * F^{a,b,u}_f[w,z]
            max_pent_err = 0.0
            for (ta, tb, tc, td, tf) in [(2, 1, 1, 2, 2), (1, 2, 1, 2, 2), (1, 1, 1, 1, 2), (2, 2, 2, 2, 2)]
                sa, sb, sc, sd, sf = SU2Irrep(ta), SU2Irrep(tb), SU2Irrep(tc), SU2Irrep(td), SU2Irrep(tf)
                for sw in fusion_product(sa, sb), sx in fusion_product(sw, sc)
                    is_allowed(sx, sd, sf) || continue
                    for su in fusion_product(sc, sd), sz in fusion_product(sb, su)
                        is_allowed(sa, sz, sf) || continue
                        lhs = sum(fsymbol(sa, sb, sc, sx, sw, sy) *
                                  fsymbol(sa, sy, sd, sf, sx, sz) *
                                  fsymbol(sb, sc, sd, sz, sy, su)
                                  for sy in fusion_product(sb, sc) if is_allowed(sa, sy, sx) && is_allowed(sy, sd, sz); init=0.0)
                        rhs = fsymbol(sw, sc, sd, sf, sx, su) * fsymbol(sa, sb, su, sf, sw, sz)
                        max_pent_err = max(max_pent_err, abs(lhs - rhs))
                    end
                end
            end
            @test max_pent_err < 1e-13

            # 1f. Hexagon Identity (coupling F and R)
            # R^{a,c}_e * [F^{a,c,b}_d]_{e,g} * R^{b,c}_g == sum_f [F^{c,a,b}_d]_{e,f} * R^{f,c}_d ...
            # Standard Yang-Baxter / Hexagon in TensorKit convention:
            # sum_f [F^{a,b,c}_d]_{e,f} * R^{b,c}_f * [F^{a,c,b}_d]_{g,f} ==
            #   (braid(2,3) composed with braid(1,2) composed with braid(2,3) == braid(1,2) braid(2,3) braid(1,2))
            max_hex_err = 0.0
            for (ta, tb, tc, td) in [(1, 1, 1, 1), (1, 2, 3, 2), (2, 2, 2, 2), (1, 2, 1, 2)]
                sa, sb, sc, sd = SU2Irrep(ta), SU2Irrep(tb), SU2Irrep(tc), SU2Irrep(td)
                for se in fusion_product(sa, sb)
                    is_allowed(se, sc, sd) || continue
                    # Hexagon: R^{a,b}_e * F^{b,a,c}_d[e,g] * ... => check:
                    # sum_f F^{a,b,c}_d[e,f] * R^{a,f}_d * F^{b,c,a}_d[f,g] == R^{a,b}_e * F^{b,a,c}_d[e,g] * R^{a,c}_g ...
                    # Let's check exact Hexagon via braiding a past (b,c):
                    # R^{a,b}_e (swaps a,b) -> F^{b,a,c}_d[e,h] -> R^{a,c}_h (swaps a,c) -> F^{-1} vs F^{a,b,c}_d[e,f] -> R^{a,f}_d (swaps a,(bc))
                    # In right-associated |b,(c,a)h; d⟩:
                    # Path 1: |(ab)e,c⟩ -F-> sum_f F^{abc}_d[e,f] |a,(bc)f⟩ -R^{a,f}_d-> sum_f F^{abc}_d[e,f] R^{a,f}_d |(bc)f,a⟩ -F^{bca}_d-> sum_{f,h} F^{abc}_d[e,f] R^{a,f}_d F^{bca}_d[f,h] |b,(ca)h⟩
                    # Path 2: |(ab)e,c⟩ -R^{a,b}_e-> R^{ab}_e |(ba)e,c⟩ -F^{bac}_d-> sum_h R^{ab}_e F^{bac}_d[e,h] |b,(ac)h⟩ -R^{a,c}_h-> sum_h R^{ab}_e F^{bac}_d[e,h] R^{a,c}_h |b,(ca)h⟩
                    for sh in fusion_product(sc, sa)
                        is_allowed(sb, sh, sd) || continue
                        p1 = sum(fsymbol(sa, sb, sc, sd, se, sf) * rsymbol(sa, sf, sd) * fsymbol(sb, sc, sa, sd, sf, sh)
                                 for sf in fusion_product(sb, sc) if is_allowed(sa, sf, sd); init=0.0)
                        p2 = rsymbol(sa, sb, se) * fsymbol(sb, sa, sc, sd, se, sh) * rsymbol(sa, sc, sh)
                        max_hex_err = max(max_hex_err, abs(p1 - p2))
                    end
                end
            end
            @test max_hex_err < 1e-13

            # 1g. Higher-spin j=10 orthogonality & j=60 overflow guard (172! > 1.8e308)
            j10 = SU2Irrep(20)
            es10 = [e for e in fusion_product(j10, SU2Irrep(2)) if is_allowed(e, SU2Irrep(2), j10)]
            fs10 = [f for f in fusion_product(SU2Irrep(2), SU2Irrep(2)) if is_allowed(j10, f, j10)]
            F10 = [fsymbol(j10, SU2Irrep(2), SU2Irrep(2), j10, e, f) for e in es10, f in fs10]
            @test norm(F10' * F10 - I) < 1e-13

            j60 = SU2Irrep(120) # j = 60 -> 3*60+1 = 181! >> Float64 max!
            w60 = wigner6j(j60, j60, SU2Irrep(2), j60, j60, SU2Irrep(2))
            @test isfinite(w60) && !isnan(w60) && abs(w60) > 0.0
            cg60 = cg_coeff(j60, 120, j60, -120, SU2Irrep(0), 0)
            @test isfinite(cg60) && isapprox(cg60, 1 / sqrt(121); atol=1e-14)
        end

        # ------------------------------------------------------------------
        # G2: TensorKit.jl v0.17 Convention Parity (exact hardcoded golden values)
        # ------------------------------------------------------------------
        @testset "G2: TensorKit.jl v0.17 Convention Parity" begin
            s0, s12, s1, s32, s2 = SU2Irrep(0), SU2Irrep(1), SU2Irrep(2), SU2Irrep(3), SU2Irrep(4)
            # Exact TensorKitSectors.jl (542d1eedb185) golden values
            @test isapprox(fsymbol(s12, s12, s12, s12, s0, s0), -0.5; atol=1e-14)
            @test isapprox(fsymbol(s12, s12, s12, s12, s0, s1), sqrt(3) / 2; atol=1e-14)
            @test isapprox(fsymbol(s12, s12, s12, s12, s1, s0), sqrt(3) / 2; atol=1e-14)
            @test isapprox(fsymbol(s12, s12, s12, s12, s1, s1), 0.5; atol=1e-14)
            @test rsymbol(s12, s12, s0) == -1.0
            @test rsymbol(s12, s12, s1) == 1.0
            @test asymbol(s12, s12, s0) == 1.0
            @test bsymbol(s12, s12, s0) == -1.0
            @test asymbol(s1, s1, s1) == -1.0
            @test bsymbol(s1, s1, s1) == -1.0
            @test fs_phase(s12) == -1.0 && fs_phase(s1) == 1.0 && fs_phase(s32) == -1.0
            @test twist(s12) == 1.0 && twist(s32) == 1.0
            # Descending m basis in fusion_tensor(1/2, 1/2, 0): (+1/2,-1/2)=+1/sqrt(2), (-1/2,+1/2)=-1/sqrt(2)
            C0 = fusion_tensor(s12, s12, s0)
            @test isapprox(C0[1, 2, 1], 1 / sqrt(2); atol=1e-14)
            @test isapprox(C0[2, 1, 1], -1 / sqrt(2); atol=1e-14)
        end

        # ------------------------------------------------------------------
        # G3: Empty, Zero-Dim & Disallowed Sectors
        # ------------------------------------------------------------------
        @testset "G3: Empty, Zero-Dim & Disallowed Sectors" begin
            @test !is_allowed(SU2Irrep(1), SU2Irrep(1), SU2Irrep(4))
            @test !is_allowed(SU2Irrep(1), SU2Irrep(1), SU2Irrep(1))
            @test_throws ArgumentError SU2Irrep(-1)

            V_empty = SU2Space()
            V_zero_m = SU2Space([SU2Irrep(0) => 0, SU2Irrep(1) => 0])
            @test V_empty == V_zero_m
            @test dim(V_empty) == 0

            V_int = SU2Space([SU2Irrep(0) => 2, SU2Irrep(2) => 3])
            V_half = SU2Space([SU2Irrep(1) => 2, SU2Irrep(3) => 1])
            # Zero overlap between integer and half-integer sectors
            T_disjoint = SU2Tensor{Float64}([V_int], [V_half])
            @test nblocks(T_disjoint) == 0
            @test sizeof(T_disjoint.arena) == 0
            @test norm(T_disjoint) == 0.0
            @test norm(to_dense(T_disjoint)) == 0.0

            # Contraction with zero shared sectors produces 0-byte arena & 0.0 norm (no NaN)
            A_int = rand_su2_tensor(MersenneTwister(11), Float64, [V_int], [V_int])
            B_half = rand_su2_tensor(MersenneTwister(12), Float64, [V_half], [V_half])
            V_both = SU2Space([SU2Irrep(0) => 2, SU2Irrep(2) => 3, SU2Irrep(1) => 2, SU2Irrep(3) => 1])
            A_sub = rand_su2_tensor(MersenneTwister(13), Float64, [V_int], [V_both])
            B_sub = rand_su2_tensor(MersenneTwister(14), Float64, [V_both], [V_half])
            C_zero, plan_z = contract_canonical(A_sub, B_sub; backend=backend)
            @test nblocks(C_zero) == 0 && sizeof(C_zero.arena) == 0 && norm(C_zero) == 0.0 && !isnan(norm(C_zero))
            @test isempty(plan_z.waves)
        end

        # ------------------------------------------------------------------
        # G4: Rectangular Prime Non-Unitary Fixtures & Dense Embedding (F64/F32/C64/C32)
        # ------------------------------------------------------------------
        @testset "G4: Rectangular Prime Non-Unitary Fixtures & Dense Embedding" begin
            V1 = SU2Space([SU2Irrep(0) => 7, SU2Irrep(1) => 3, SU2Irrep(2) => 5, SU2Irrep(3) => 2])
            V2 = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 5, SU2Irrep(2) => 3, SU2Irrep(3) => 4])
            for (T, tol) in ((Float64, 1e-12), (Float32, 1e-5), (ComplexF64, 1e-12), (ComplexF32, 1e-5))
                rng = MersenneTwister(42)
                A = rand_su2_tensor(rng, T, [V1], [V2])
                B = rand_su2_tensor(rng, T, [V1], [V2])
                Z0 = SU2Tensor{T}([V1], [V2]; zero_init=true)
                dA, dB = to_dense(A), to_dense(B)
                @test isapprox(norm(A), norm(dA); rtol=tol, atol=tol)
                @test norm(Z0) == 0.0 && norm(to_dense(Z0)) == 0.0
                @test isapprox(dot(A, B), dot(dA, dB); rtol=tol, atol=tol)
                @test isapprox(dot(A, B), conj(dot(B, A)); rtol=tol, atol=tol)
            end
        end

        # ------------------------------------------------------------------
        # G5: Standalone Rank-4 & Rank-5 Permutations & Non-Adjacent Braids
        # ------------------------------------------------------------------
        @testset "G5: Standalone Rank-4 & Rank-5 Permutations & Non-Adjacent Braids" begin
            rng = MersenneTwister(55)
            Va = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 1])
            Vb = SU2Space([SU2Irrep(1) => 3, SU2Irrep(0) => 1])
            Vc = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 2]; isdual=true)
            Vd = SU2Space([SU2Irrep(1) => 2, SU2Irrep(3) => 1])
            Ve = SU2Space([SU2Irrep(1) => 2])

            # Rank-4 with 2 internal fusion indices
            T4 = rand_su2_tensor(rng, ComplexF64, [Va, Vb, Vc], [Vd])
            dT4 = to_dense(T4)
            for (pc, pd) in (([3, 1], [4, 2]), ([2, 4, 1], [3]), ([4, 3, 2, 1], Int[]), (Int[], [2, 1, 4, 3]))
                T4p = permute_and_bend(T4, pc, pd)
                dT4p = permutedims(dT4, vcat(pc, pd))
                @test rel_err(to_dense(T4p), dT4p) < 1e-12
            end

            # Rank-5 (3 codomain + 2 domain -> non-adjacent braids across 2+ internal indices)
            T5 = rand_su2_tensor(rng, Float64, [Va, Vb, Ve], [Vd, Vc])
            dT5 = to_dense(T5)
            for (pc, pd) in (([5, 2, 4], [1, 3]), ([3, 5, 1, 2], [4]))
                T5p = permute_and_bend(T5, pc, pd)
                dT5p = permutedims(dT5, vcat(pc, pd))
                @test rel_err(to_dense(T5p), dT5p) < 1e-12
            end
        end

        # ------------------------------------------------------------------
        # G6: Dual-to-Dual, Frobenius-Schur Double-Bend vs Zigzag, Twist, Z^{(1)}
        # ------------------------------------------------------------------
        @testset "G6: Dual-to-Dual, FS Double-Bend = -1 vs Zigzag = +1, Twist = +1, Z^{(1)}" begin
            # Integer dual metric Z^{(1)} == antidiag(+1, -1, +1) != I_3
            Z1 = z_metric(SU2Irrep(2))
            @test Z1 == [0.0 0.0 1.0; 0.0 -1.0 0.0; 1.0 0.0 0.0]

            # Same-side double-bend == ν_j = -1 for j = 1/2, 3/2, 5/2 vs zigzag == +1
            for tj in (1, 3, 5)
                j = SU2Irrep(tj)
                Zj = z_metric(j)
                # Same-side double bend applies Z^2 = ν_j * I = -I
                @test norm(Zj * Zj - (-1.0) * I) < 1e-14
                # Opposite-side zigzag (snake) applies Z * Z^T = +I
                @test norm(Zj * transpose(Zj) - I) < 1e-14
                # Bosonic twist θ_j = ν_j * R^{j,j}_0 = +1
                @test fs_phase(j) * rsymbol(j, j, unit(SU2Irrep)) == 1.0
                # Direct algebraic A-bend check on splitting vertex (j, j) -> 0
                f_a = bend_left_cod_to_dom_2leg(j, j, unit(SU2Irrep), false)
                f_a_dual = bend_left_cod_to_dom_2leg(j, j, unit(SU2Irrep), true)
                @test isapprox(f_a / f_a_dual, fs_phase(j); atol=1e-14)
            end

            # Dual-to-dual contraction (both contracted legs have isdual=true) + dense check
            rng = MersenneTwister(66)
            V_left = SU2Space([SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            V_mid_dual = SU2Space([SU2Irrep(1) => 4, SU2Irrep(2) => 3, SU2Irrep(3) => 2]; isdual=true)
            V_right = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 3])
            A = rand_su2_tensor(rng, ComplexF64, [V_left], [V_mid_dual])
            B = rand_su2_tensor(rng, ComplexF64, [V_mid_dual], [V_right])
            C, _ = contract_canonical(A, B; backend=backend)
            @test rel_err(to_dense(C), dense_contract(to_dense(A), to_dense(B), [2], [1])) < 1e-12

            # Bend-based dual contraction: codomain non-dual with codomain dual
            A2 = rand_su2_tensor(rng, ComplexF64, [V_left, dual(V_mid_dual)], SU2Space[])
            B2 = rand_su2_tensor(rng, ComplexF64, [V_mid_dual, V_right], SU2Space[])
            C2 = contract_general(A2, B2, [2], [1]; backend=backend)
            @test rel_err(to_dense(C2), dense_contract(to_dense(A2), to_dense(B2), [2], [1])) < 1e-12
        end

        # ------------------------------------------------------------------
        # G7: ComplexF64 adjoint vs transpose vs conj
        # ------------------------------------------------------------------
        @testset "G7: ComplexF64 adjoint, transpose, conj & (A*B)' == B'*A'" begin
            rng = MersenneTwister(77)
            V1 = SU2Space([SU2Irrep(0) => 3, SU2Irrep(1) => 4, SU2Irrep(2) => 2])
            V2 = SU2Space([SU2Irrep(1) => 3, SU2Irrep(2) => 3]; isdual=true)
            V3 = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 2, SU2Irrep(2) => 4])
            A = rand_su2_tensor(rng, ComplexF64, [V1], [V2])
            B = rand_su2_tensor(rng, ComplexF64, [V2], [V3])
            dA, dB = to_dense(A), to_dense(B)

            @test rel_err(to_dense(adjoint(A)), Matrix(adjoint(dA))) < 1e-12
            @test rel_err(to_dense(transpose(A)), Matrix(transpose(dA))) < 1e-12
            @test rel_err(to_dense(conj(A)), conj(dA)) < 1e-12
            # Ensure genuinely complex (adjoint != transpose)
            @test rel_err(to_dense(adjoint(A)), to_dense(transpose(A))) > 0.1

            AB, _ = contract_canonical(A, B; backend=backend)
            BpAp, _ = contract_canonical(adjoint(B), adjoint(A); backend=backend)
            @test rel_err(to_dense(adjoint(AB)), to_dense(BpAp)) < 1e-12
        end

        # ------------------------------------------------------------------
        # G8: Canonical Block-Diagonal Contraction (F64, F32, C64, C32)
        # ------------------------------------------------------------------
        @testset "G8: Canonical Block-Diagonal Contraction" begin
            V1 = SU2Space([SU2Irrep(0) => 3, SU2Irrep(1) => 5, SU2Irrep(2) => 2])
            V2 = SU2Space([SU2Irrep(1) => 4, SU2Irrep(2) => 3])
            V3 = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 4])
            V4 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 2])
            for (T, tol) in ((Float64, 1e-12), (Float32, 1e-5), (ComplexF64, 1e-12), (ComplexF32, 1e-5))
                rng = MersenneTwister(88)
                A = rand_su2_tensor(rng, T, [V1, V2], [V3])
                B = rand_su2_tensor(rng, T, [V3], [V4])
                C, _ = contract_canonical(A, B; backend=backend)
                dC = dense_contract(to_dense(A), to_dense(B), [3], [1])
                @test rel_err(to_dense(C), dC) < tol
            end
        end

        # ------------------------------------------------------------------
        # G9: Non-Trivial F-Recoupled Rank-3x3->4 & Rank-4x4->4 Contractions
        # ------------------------------------------------------------------
        @testset "G9: F-Recoupled Rank-3x3->4 (multi-channel spin-1/2) & Rank-4x4->4" begin
            rng = MersenneTwister(99)
            Vh = SU2Space([SU2Irrep(1) => 3]) # pure spin-1/2 -> 4 legs have 2 internal channels j_int in {0, 1}
            Vmix = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2, SU2Irrep(3) => 1])

            # Rank-3 x Rank-3 -> Rank-4 (middle-leg contraction requiring F/R/B recoupling)
            A3 = rand_su2_tensor(rng, ComplexF64, [Vh, Vmix], [Vh])
            B3 = rand_su2_tensor(rng, ComplexF64, [Vh, Vh], [Vmix])
            # Contract leg 2 of A3 (Vmix codomain) with leg 3 of B3 (Vmix domain) -> wait, leg 2 codomain flips to dual(Vmix) in domain!
            # Use matching dual: A3 leg 3 (Vh domain) with B3 leg 2 (Vh codomain)!
            C4 = contract_general(A3, B3, [3], [2]; backend=backend)
            dC4 = dense_contract(to_dense(A3), to_dense(B3), [3], [2])
            @test rel_err(to_dense(C4), dC4) < 1e-12

            # Rank-4 x Rank-4 -> Rank-4 (contracting 2 legs simultaneously with multi-channel spin-1/2 + spin-1)
            Vs = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 2])
            A4 = rand_su2_tensor(rng, Float64, [Vs, Vs], [Vs, Vs])
            B4 = rand_su2_tensor(rng, Float64, [Vs, Vs], [Vs, Vs])
            C44 = contract_general(A4, B4, [3, 4], [1, 2]; backend=backend)
            dC44 = dense_contract(to_dense(A4), to_dense(B4), [3, 4], [1, 2])
            @test rel_err(to_dense(C44), dC44) < 1e-12
        end

        # ------------------------------------------------------------------
        # G10: Simultaneous 2+ Leg Non-Adjacent & Reversed-Order Contraction
        # ------------------------------------------------------------------
        @testset "G10: Simultaneous 2+ Leg Non-Adjacent & Reversed Contraction" begin
            rng = MersenneTwister(101)
            V1 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 1])
            V2 = SU2Space([SU2Irrep(1) => 3, SU2Irrep(0) => 2])
            V3 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 2])
            # A[i(1), c1(2,dom-compat), j(3), c2(4)] * B[c2(1), k(2), c1(3), l(4)]
            # Note: A has cod=[V1, V3], dom=[V2, V1] -> legs 3(V2), 4(V1) are domain;
            # Let's make legs non-adjacent: A cod=[V1, dual(V2), V3], dom=[V1]; B cod=[V1, V3, V2], dom=[V2]
            # Contract A legs [2 (cod dual(V2) -> dom V2), 4 (dom V1)] with B legs [3 (cod V2), 1 (cod V1)] — reversed & non-adjacent!
            A = rand_su2_tensor(rng, ComplexF64, [V1, dual(V2), V3], [V1])
            B = rand_su2_tensor(rng, ComplexF64, [V1, V3, V2], [V2])
            C = contract_general(A, B, [2, 4], [3, 1]; backend=backend)
            dC = dense_contract(to_dense(A), to_dense(B), [2, 4], [3, 1])
            @test rel_err(to_dense(C), dC) < 1e-12
        end

        # ------------------------------------------------------------------
        # G11: Full Scalar Rank-0 Contraction, Rank-1 Schur, Trace & Partial Trace
        # ------------------------------------------------------------------
        @testset "G11: Rank-0 Scalar, Rank-1 Schur, Full Trace & Partial Trace" begin
            rng = MersenneTwister(111)
            # Rank-1 Schur: only j=0 is nonzero; pure j>0 space has 0 blocks
            V_no0 = SU2Space([SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            T_r1_empty = SU2Tensor{Float64}([V_no0], SU2Space[])
            @test nblocks(T_r1_empty) == 0 && norm(to_dense(T_r1_empty)) == 0.0

            # Full trace & rank-0 contraction (verifies d_c = 2c+1 weight!)
            V = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            W = SU2Space([SU2Irrep(0) => 3, SU2Irrep(1) => 2, SU2Irrep(2) => 4])
            A = rand_su2_tensor(rng, ComplexF64, [V], [W])
            B = rand_su2_tensor(rng, ComplexF64, [W], [V])
            Msq = rand_su2_tensor(rng, ComplexF64, [V], [V])
            @test isapprox(tr(Msq), tr(to_dense(Msq)); rtol=1e-12)

            # Full rank-0 contraction A[1,2] * B[2,1]
            C0 = contract_general(A, B, [1, 2], [2, 1]; backend=backend)
            dC0 = dense_contract(to_dense(A), to_dense(B), [1, 2], [2, 1])
            @test isapprox(to_dense(C0)[], dC0[]; rtol=1e-12)

            # Partial trace over Vb (both non-dual and dual legs!) verifying d_c / d_a
            Va = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            Vb = SU2Space([SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            Vb_dual = dual(Vb)
            T_pt1 = rand_su2_tensor(rng, ComplexF64, [Va, Vb], [Va, Vb])
            PT1 = partial_trace(T_pt1, 2, 2)
            dPT1 = dense_partial_trace(to_dense(T_pt1), 2, 4)
            @test rel_err(to_dense(PT1), dPT1) < 1e-12

            T_pt2 = rand_su2_tensor(rng, ComplexF64, [Vb_dual, Va], [Va, Vb_dual])
            PT2 = partial_trace(T_pt2, 1, 2)
            dPT2 = dense_partial_trace(to_dense(T_pt2), 1, 4)
            @test rel_err(to_dense(PT2), dPT2) < 1e-12
        end

        # ------------------------------------------------------------------
        # G12: Contraction Associativity Paired with Dense Reference
        # ------------------------------------------------------------------
        @testset "G12: Contraction Associativity (Paired with Dense Reference)" begin
            rng = MersenneTwister(122)
            V1 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 2])
            V2 = SU2Space([SU2Irrep(1) => 3, SU2Irrep(0) => 2])
            V3 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(2) => 1])
            V4 = SU2Space([SU2Irrep(1) => 2, SU2Irrep(0) => 3])
            A = rand_su2_tensor(rng, ComplexF64, [V1, V2], [V3])
            B = rand_su2_tensor(rng, ComplexF64, [V3], [V2, V4])
            C = rand_su2_tensor(rng, ComplexF64, [V2, V4], [V1])

            AB, _ = contract_canonical(A, B; backend=backend)
            AB_C, _ = contract_canonical(AB, C; backend=backend)
            BC, _ = contract_canonical(B, C; backend=backend)
            A_BC, _ = contract_canonical(A, BC; backend=backend)

            d_ref = dense_contract(dense_contract(to_dense(A), to_dense(B), [3], [1]), to_dense(C), [3, 4], [1, 2])
            @test rel_err(to_dense(AB_C), to_dense(A_BC)) < 1e-12
            @test rel_err(to_dense(AB_C), d_ref) < 1e-12
        end

        # ------------------------------------------------------------------
        # G13: Runtime >= 3-Wave beta=0/1 on NaN-Poisoned Arena + Zero-Fill + Aliasing
        # ------------------------------------------------------------------
        @testset "G13: Runtime >=3-Wave beta=0/1 on NaN-Poisoned Arena & Aliasing Guard" begin
            rng = MersenneTwister(133)
            # Construct spaces so 4 distinct intermediate fusion trees f_mid hit the SAME output block
            # AND include an extra sector in C that has in-degree 0!
            Vmid = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            # For c = 1 (two_j=2), (Vmid, Vmid) has pairs: (0,1), (1,0), (1/2,1/2), (1,1) => 4 intermediate trees!
            V_out = SU2Space([SU2Irrep(2) => 3, SU2Irrep(4) => 2]) # SU2(2) has 4 incoming waves; SU2(4) (j=2) has >=1 or 0
            # Make an explicit in-degree-0 block in C by giving A/B only j=1 coupled while C also has j=3 (two_j=6)!
            V_ext = SU2Space([SU2Irrep(2) => 3, SU2Irrep(6) => 2])
            A = rand_su2_tensor(rng, ComplexF64, [V_ext], [Vmid, Vmid])
            B = rand_su2_tensor(rng, ComplexF64, [Vmid, Vmid], [V_ext])
            # Notice: (Vmid, Vmid) can only reach j <= 2 (two_j <= 4), NEVER j=3 (two_j=6)!
            # So C's (SU2(3), SU2(3)) output block is structurally allowed in C([V_ext], [V_ext]),
            # yet has IN-DEGREE 0 in A*B, while C's (SU2(1), SU2(1)) block has IN-DEGREE 4 (>= 3 waves)!
            C = SU2Tensor{ComplexF64}([V_ext], [V_ext]; zero_init=false)
            poison_nan!(C.arena) # Poison ENTIRE arena + padding with NaN!

            plan = plan_canonical_contraction(A, B, C)
            @test length(plan.waves) >= 3
            @test !isempty(plan.zero_fill_blocks)

            execute_plan!(backend, C, A, B, plan)
            for bm in C.blocks
                @test !any(isnan, block_matrix(C, bm))
            end
            # Check in-degree-0 block is exact zero
            for cid in plan.zero_fill_blocks
                @test norm(block_matrix(C, cid)) == 0.0
            end
            dC = dense_contract(to_dense(A), to_dense(B), [2, 3], [1, 2])
            @test rel_err(to_dense(C), dC) < 1e-12

            # Direct weighted multi-wave recoupled DAG with distinct F-like weights (-1/2, +sqrt(3)/2, -0.25, +0.75)
            # on NaN-poisoned arena (tests both Float64 and ComplexF64 heterogeneous per-edge alpha!)
            for T in (Float64, ComplexF64)
                Vsq = SU2Space([SU2Irrep(1) => 3, SU2Irrep(2) => 2])
                Aw = rand_su2_tensor(rng, T, [Vsq], [Vsq])
                Bw = rand_su2_tensor(rng, T, [Vsq], [Vsq])
                Cw = SU2Tensor{T}([Vsq], [Vsq]; zero_init=false)
                poison_nan!(Cw.arena)
                # 4 weighted edges targeting output block 1 (with transA/transB mix!) + output block 2 in-degree 0
                w_edges = [
                    (1, 1, 1, 'N', 'N', -0.5),
                    (1, 1, 1, 'T', 'N', sqrt(3) / 2),
                    (1, 1, 1, 'N', 'C', -0.25),
                    (1, 1, 1, 'C', 'T', 0.75),
                ]
                plan_w = plan_weighted_recoupled_contraction(Aw, Bw, Cw, w_edges)
                @test length(plan_w.waves) == 4
                @test plan_w.zero_fill_blocks == [2]
                execute_plan!(backend, Cw, Aw, Bw, plan_w)
                M1A = block_matrix(Aw, 1); M1B = block_matrix(Bw, 1)
                ref1 = T(-0.5) * (M1A * M1B) + T(sqrt(3) / 2) * (transpose(M1A) * M1B) +
                       T(-0.25) * (M1A * adjoint(M1B)) + T(0.75) * (adjoint(M1A) * transpose(M1B))
                @test rel_err(block_matrix(Cw, 1), ref1) < 1e-12
                @test norm(block_matrix(Cw, 2)) == 0.0
            end

            # Aliasing guard: C === A or C === B MUST throw
            Vsq = SU2Space([SU2Irrep(1) => 2])
            As = rand_su2_tensor(rng, Float64, [Vsq], [Vsq])
            Bs = rand_su2_tensor(rng, Float64, [Vsq], [Vsq])
            plan_s = plan_canonical_contraction(As, Bs, As)
            @test_throws ArgumentError execute_plan!(backend, As, As, Bs, plan_s)
            @test_throws ArgumentError execute_plan!(backend, Bs, As, Bs, plan_s)
        end

        # ------------------------------------------------------------------
        # G14: Physical Pointer Alignment, Bounds, SubArray Rejection & Edge Conservation
        # ------------------------------------------------------------------
        @testset "G14: Physical Pointer Alignment, Bounds & Edge Conservation" begin
            rng = MersenneTwister(144)
            V = SU2Space([SU2Irrep(0) => 3, SU2Irrep(1) => 5, SU2Irrep(2) => 4])
            T_al = rand_su2_tensor(rng, Float64, [V, V], [V])
            eff = effective_alignment(DEFAULT_GPU_ALIGNMENT, Float64)
            @test eff == 128
            # Non-divisor sizeof test: 24-byte struct -> lcm(128, 24) == 384
            @test effective_alignment(128, NTuple{3, Float64}) == 384

            prev_end = 0
            for bm in T_al.blocks
                phys = UInt(pointer(T_al.arena)) + UInt(bm.byte_offset)
                @test phys % UInt(eff) == 0
                @test bm.byte_offset >= prev_end
                @test bm.byte_offset + bm.nbytes <= sizeof(T_al.arena)
                prev_end = bm.byte_offset + bm.nbytes
            end

            # Misaligned SubArray view MUST be rejected by assert_physical_alignment
            raw_arena = AlignedArena{Float64}(512; req_align=128)
            bad_sub = view(raw_arena.bytes, 9:512) # shifted by 8 bytes -> NOT 128B physically aligned!
            @test_throws ArgumentError assert_physical_alignment(bad_sub, 0, 64, 128)
            @test_throws BoundsError assert_physical_alignment(raw_arena, 512, 64)

            # Exact edge-multiset conservation between DAG and flattened waves
            A = rand_su2_tensor(rng, Float64, [V], [V, V])
            B = rand_su2_tensor(rng, Float64, [V, V], [V])
            C = SU2Tensor{Float64}([V], [V])
            plan = plan_canonical_contraction(A, B, C)
            scheduled = [(op.a_block_id, op.b_block_id, op.c_block_id) for w in plan.waves for op in w]
            @test length(scheduled) == plan.raw_edge_count
            @test length(unique(scheduled)) == length(scheduled)
        end

        # ------------------------------------------------------------------
        # G15: (2c+1)-Weighted SVD, Degenerate Spectra & Entanglement Entropy
        # ------------------------------------------------------------------
        @testset "G15: (2c+1)-Weighted SVD, Degeneracies, Truncation & Entropy" begin
            rng = MersenneTwister(155)
            V1 = SU2Space([SU2Irrep(0) => 3, SU2Irrep(1) => 4, SU2Irrep(2) => 3])
            V2 = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            T_svd = rand_su2_tensor(rng, ComplexF64, [V1, V2], [V1, V2])
            dT = reshape(to_dense(T_svd), dim(V1) * dim(V2), dim(V1) * dim(V2))

            # Full untruncated SVD parity
            res_full = su2_svd(T_svd)
            # Reconstruct T ≈ U * S * Vt
            US, _ = contract_canonical(res_full.U, res_full.S_tensor; backend=backend)
            USVt, _ = contract_canonical(US, res_full.Vt; backend=backend)
            @test rel_err(to_dense(USVt), to_dense(T_svd)) < 1e-12
            # Orthonormality U'U == I and Vt * Vt' == I
            UtU, _ = contract_canonical(adjoint(res_full.U), res_full.U; backend=backend)
            VtV, _ = contract_canonical(res_full.Vt, adjoint(res_full.Vt); backend=backend)
            @test norm(to_dense(UtU) - I) < 1e-12
            @test norm(to_dense(VtV) - I) < 1e-12

            # Dense singular-value multiset parity: each σ_{c,k} repeated (2c+1) times!
            su2_svals = Float64[]
            for (c, svec) in res_full.S_sectors
                for σ in svec
                    append!(su2_svals, fill(σ, dim(c)))
                end
            end
            sort!(su2_svals; rev=true)
            dense_svals = svdvals(dT)
            dense_nonzero = dense_svals[1:length(su2_svals)]
            @test rel_err(su2_svals, dense_nonzero) < 1e-12
            if length(dense_svals) > length(su2_svals)
                @test maximum(dense_svals[(length(su2_svals) + 1):end]) < 1e-12
            end

            # Entanglement entropy parity: -sum d_c p_c ln(p_c) == dense -sum p_i ln(p_i)
            p_dense = (dense_nonzero .^ 2) ./ sum(abs2, dense_nonzero)
            S_dense = -sum(p * log(p) for p in p_dense if p > 0)
            @test isapprox(res_full.entanglement_entropy, S_dense; rtol=1e-12)

            # Truncated SVD: no multiplet splitting + discarded weight == ||T - T_trunc||_F^2
            res_trunc = su2_svd(T_svd; maxdim=14)
            @test res_trunc.kept_dense_dim <= 14
            US_t, _ = contract_canonical(res_trunc.U, res_trunc.S_tensor; backend=backend)
            T_rec, _ = contract_canonical(US_t, res_trunc.Vt; backend=backend)
            diff_sq = norm(to_dense(T_svd) .- to_dense(T_rec))^2
            @test isapprox(res_trunc.discarded_weight, diff_sq; rtol=1e-11, atol=1e-12)

            # Degenerate singular values (within-sector AND cross-sector) + maxdim < d_c policy
            V_deg = SU2Space([SU2Irrep(2) => 2, SU2Irrep(3) => 2]) # d_1 = 3, d_{3/2} = 4 (no j=0!)
            T_deg = SU2Tensor{Float64}([V_deg], [V_deg])
            block_matrix(T_deg, 1) .= [2.0 0.0; 0.0 2.0] # within-sector degeneracy σ=2,2 in j=1 (d=3)
            block_matrix(T_deg, 2) .= [2.0 0.0; 0.0 1.0] # cross-sector degeneracy σ=2 in j=3/2 (d=4)
            # maxdim = 2 < min(d_c) = 3:
            res_drop = su2_svd(T_deg; maxdim=2, keep_at_least_one_multiplet=false)
            @test res_drop.kept_dense_dim == 0
            res_keep1 = su2_svd(T_deg; maxdim=2, keep_at_least_one_multiplet=true)
            @test res_keep1.kept_dense_dim == 3 # deterministic tie-break picks j=1 (two_j=2 < 3)
        end

        # ------------------------------------------------------------------
        # G16: Backend Contract (`MockGPUBackend`) & Opt-In Fallback Gate
        # ------------------------------------------------------------------
        @testset "G16: MockGPUBackend Contract & Opt-In CUDA Fallback Gate" begin
            rng = MersenneTwister(166)
            V = SU2Space([SU2Irrep(0) => 2, SU2Irrep(1) => 3, SU2Irrep(2) => 2])
            for T in (Float64, ComplexF64), cmode in (:split_real_grouped, :bucketed_uniform_alpha)
                A = rand_su2_tensor(rng, T, [V], [V, V])
                B = rand_su2_tensor(rng, T, [V, V], [V])
                C_cpu, _ = contract_canonical(A, B; backend=CPUBackend(), poison_output=true)
                C_mock, _ = contract_canonical(A, B; backend=MockGPUBackend(; complex_mode=cmode), poison_output=true)
                @test rel_err(to_dense(C_mock), to_dense(C_cpu)) < 1e-12
            end

            # Verify --backend=cuda throws a HARD error when GPU/CUDA is absent,
            # and succeeds ONLY with explicit allow_cpu_fallback=true!
            if !gpu_info.cuda_functional
                V1 = SU2Space([SU2Irrep(1) => 2])
                A = rand_su2_tensor(rng, Float64, [V1], [V1])
                B = rand_su2_tensor(rng, Float64, [V1], [V1])
                @test_throws ErrorException contract_canonical(A, B; backend=CUDABackend(; allow_cpu_fallback=false))
                C_fb, _ = contract_canonical(A, B; backend=CUDABackend(; allow_cpu_fallback=true))
                @test rel_err(to_dense(C_fb), dense_contract(to_dense(A), to_dense(B), [2], [1])) < 1e-12
            end
        end

    end # @testset

    # ----------------------------------------------------------------------
    # Microbenchmark & Memory Accounting (Warmup + Min/Median; Logical vs Physical)
    # ----------------------------------------------------------------------
    println("\n----------------------------------------------------------------------")
    println(" Representative SU(2) Contraction Timing & Memory Report (CPU-only!)")
    println(" NOTE: CPU-only timings are NOT predictive of NVIDIA GPU roofline.")
    println("----------------------------------------------------------------------")
    rng = MersenneTwister(2026)
    # Realistic skewed SU(2) bond space (low-spin dominated, high-spin tail)
    V_bond = SU2Space([SU2Irrep(0) => 8, SU2Irrep(1) => 12, SU2Irrep(2) => 8, SU2Irrep(3) => 4, SU2Irrep(4) => 2])
    V_phys = SU2Space([SU2Irrep(1) => 1]) # spin-1/2 physical site
    A_mps = rand_su2_tensor(rng, Float64, [V_bond, V_phys], [V_bond])
    B_mps = rand_su2_tensor(rng, Float64, [V_bond], [V_phys, V_bond])
    C_mps = SU2Tensor{Float64}([V_bond, V_phys], [V_phys, V_bond])
    plan_mps = plan_canonical_contraction(A_mps, B_mps, C_mps)

    # Dense reference shapes & sizes
    dA = to_dense(A_mps); dB = to_dense(B_mps)
    dense_bytes_A = sizeof(dA)
    log_bytes_A = logical_bytes(A_mps)
    phys_bytes_A = physical_bytes(A_mps)

    # Warmup
    execute_plan!(backend, C_mps, A_mps, B_mps, plan_mps)
    dC_ref = dense_contract(dA, dB, [3], [1])
    err_mps = rel_err(to_dense(C_mps), dC_ref)

    # Timed steady-state samples (10 iterations after warmup)
    n_samples = 10
    su2_times_ms = Float64[]
    dense_times_ms = Float64[]
    for _ in 1:n_samples
        t0 = time_ns()
        execute_plan!(backend, C_mps, A_mps, B_mps, plan_mps)
        push!(su2_times_ms, (time_ns() - t0) / 1e6)

        t1 = time_ns()
        _ = dense_contract(dA, dB, [3], [1])
        push!(dense_times_ms, (time_ns() - t1) / 1e6)
    end
    sort!(su2_times_ms); sort!(dense_times_ms)

    @printf("MPS-like 2-site contraction: dense bond dim = %d, SU(2) blocks(A) = %d, waves = %d, edges = %d\n",
            dim(V_bond), nblocks(A_mps), length(plan_mps.waves), plan_mps.raw_edge_count)
    @printf("Relative Frobenius error vs dense : %.3e\n", err_mps)
    @printf("Memory A (dense)                  : %d bytes (%.2f KiB)\n", dense_bytes_A, dense_bytes_A / 1024)
    @printf("Memory A (SU(2) logical active)   : %d bytes (%.2f KiB) [%.2fx logical compression]\n",
            log_bytes_A, log_bytes_A / 1024, dense_bytes_A / max(1, log_bytes_A))
    @printf("Memory A (SU(2) physical 128B+md) : %d bytes (%.2f KiB) [%.2fx physical compression]\n",
            phys_bytes_A, phys_bytes_A / 1024, dense_bytes_A / max(1, phys_bytes_A))
    @printf("SU(2) grouped plan time (CPU)     : min = %.3f ms, median = %.3f ms (n=%d)\n",
            su2_times_ms[1], su2_times_ms[n_samples ÷ 2], n_samples)
    @printf("Dense reference time (CPU)        : min = %.3f ms, median = %.3f ms (n=%d)\n",
            dense_times_ms[1], dense_times_ms[n_samples ÷ 2], n_samples)
    println("======================================================================")
    println(" ALL 16 GATES PASSED SUCCESSFULLY!")
    println("======================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    bname, allow_fb = parse_args(ARGS)
    run_verification(bname, allow_fb)
end
