#!/usr/bin/env julia
# End-to-end verification suite for DMRGSU2GPU:
# 1. Exact SU(2) Heisenberg MPO vs dense ED (spin-1/2 & spin-1)
# 2. Serial 2-site SU(2) DMRG vs Exact Diagonalization (L=8 S=1/2, L=6 S=1 Haldane, ComplexF64)
# 3. Stoudenmire & White (PRB 87, 155137) Real-Space Parallel SU(2) DMRG across P=1, 2, 3, 4
#    ranks (via LocalMultiRankComm) on both CPUBackend and MockGPUBackend
# 4. Krylov contraction-plan caching & 3-tier symmetry-sector telemetry (DMRGExecutionContext)
# 5. CUDABackend fail-fast without GPU & opt-in --allow-cpu-fallback check

using LinearAlgebra
using Printf
using Random
using Test
using DMRGSU2GPU

function parse_args(args)
    backend_name = "cpu"
    allow_fb = false
    for a in args
        if startswith(a, "--backend=")
            backend_name = lowercase(split(a, "="; limit=2)[2])
        elseif a == "--allow-cpu-fallback"
            allow_fb = true
        else
            throw(ArgumentError("Unknown argument: $a"))
        end
    end
    return backend_name, allow_fb
end

function make_backend(name::String, allow_fb::Bool)
    name == "cpu" && return CPUBackend()
    name == "mockgpu" && return MockGPUBackend()
    name == "cuda" && return CUDABackend(; allow_cpu_fallback=allow_fb)
    throw(ArgumentError("Unknown backend: $name"))
end

function run_suite(backend_name::String, allow_fb::Bool)
    backend = make_backend(backend_name, allow_fb)
    println("==========================================================================")
    println(" DMRGSU2GPU End-to-End Verification Suite")
    println("==========================================================================")
    println("Julia version    : ", VERSION)
    println("Selected backend : ", typeof(backend))
    println("GPU stack probe  : ", detect_gpu_stack())
    println("--------------------------------------------------------------------------")

    @testset "DMRGSU2GPU End-to-End Suite" begin

        # 1. Exact MPO parity vs Dense ED
        @testset "1. SU(2) Heisenberg MPO vs Dense ED" begin
            for two_s in (1, 2), L in (2, 4)
                mpo = su2_heisenberg_mpo(Float64, L; two_s=two_s, J=1.0)
                H_ed = dense_heisenberg_hamiltonian(L; two_s=two_s, J=1.0)
                @test norm(mpo_to_dense(mpo) .- H_ed) < 1e-13
            end
        end

        # 2. Serial 2-site SU(2) DMRG vs ED (Spin-1/2 L=8) + Krylov Cache Telemetry
        @testset "2. Serial SU(2) DMRG vs ED (L=8, S=1/2) & Plan Cache" begin
            L = 8
            H_ed = dense_heisenberg_hamiltonian(L; two_s=1, J=1.0)
            E_exact = eigmin(Symmetric(H_ed))

            mpo = su2_heisenberg_mpo(Float64, L; two_s=1, J=1.0)
            mps = random_su2_mps(MersenneTwister(2026), Float64, L; two_s=1, target_two_j=0, maxdim=16)
            ctx = DMRGExecutionContext(backend)
            cfg = DMRGConfig(; nsweeps=4, maxdims=[16, 32, 32, 32], cutoffs=fill(1e-13, 4), verbose=false)

            stats = dmrg_serial!(mps, mpo, cfg; backend=backend, ctx=ctx)
            E_dmrg = stats[end].energy
            E_exp = mps_expectation(mps, mpo; backend=backend)

            @test abs(E_dmrg - E_exact) < 1e-11
            @test abs(E_exp - E_exact) < 1e-11
            @test ctx.stats.plan_cache_hits > 0
            hit_rate = ctx.stats.plan_cache_hits / max(1, ctx.stats.plan_cache_hits + ctx.stats.plan_cache_misses)
            @test hit_rate > 0.70

            @printf("L=8 S=1/2 Serial DMRG : E = %.12f (ED = %.12f, |err| = %.2e, cache hit = %.1f%%)\n",
                    E_dmrg, E_exact, abs(E_dmrg - E_exact), 100 * hit_rate)
        end

        # 3. Stoudenmire-White Real-Space Parallel SU(2) DMRG (P=1, 2, 3, 4) vs ED
        @testset "3. Stoudenmire-White Real-Space Parallel SU(2) DMRG (L=8, S=1/2, P=1..4)" begin
            L = 8
            H_ed = dense_heisenberg_hamiltonian(L; two_s=1, J=1.0)
            E_exact = eigmin(Symmetric(H_ed))
            mpo = su2_heisenberg_mpo(Float64, L; two_s=1, J=1.0)
            mps_init = random_su2_mps(MersenneTwister(303), Float64, L; two_s=1, target_two_j=0, maxdim=16)
            cfg = DMRGConfig(; nsweeps=5, maxdims=[16, 32, 32, 32, 32], cutoffs=fill(1e-13, 5), verbose=false)

            for P in (1, 2, 3, 4)
                results = run_local_multirank(P, comm -> begin
                    ctx = DMRGExecutionContext(backend)
                    part = init_realspace_partition(mps_init, mpo, comm; backend=backend, v_reg=cfg.v_reg)
                    st = dmrg_realspace_parallel!(part, cfg, comm; backend=backend, ctx=ctx)
                    g_mps = gather_mps(part, comm)
                    (stats=st, mps=g_mps, ctx_stats=ctx.stats)
                end)
                E_par = results[1].stats[end].energy
                E_g = mps_expectation(results[1].mps, mpo; backend=backend)
                total_comm = sum(s.comm_bytes for s in results[1].stats)

                @test abs(E_par - E_exact) < 1e-11
                @test abs(E_g - E_exact) < 1e-11
                @test (P == 1 ? total_comm == 0 : total_comm > 0)
                @printf("L=8 S=1/2 RSP-DMRG P=%d: E = %.12f (|err| = %.2e, gathered |err| = %.2e, wire = %d B)\n",
                        P, E_par, abs(E_par - E_exact), abs(E_g - E_exact), total_comm)
            end
        end

        # 4. Spin-1 Haldane Chain (two_s=2, L=6, P=2) vs Exact Diagonalization
        @testset "4. Spin-1 Haldane Chain RSP-DMRG (L=6, S=1, P=2) vs ED" begin
            L = 6
            H_ed = dense_heisenberg_hamiltonian(L; two_s=2, J=1.0)
            E_exact = eigmin(Symmetric(H_ed))
            mpo = su2_heisenberg_mpo(Float64, L; two_s=2, J=1.0)
            mps_init = random_su2_mps(MersenneTwister(404), Float64, L; two_s=2, target_two_j=0, maxdim=24)
            cfg = DMRGConfig(; nsweeps=5, maxdims=[24, 48, 64, 64, 64], cutoffs=fill(1e-13, 5), verbose=false)

            results = run_local_multirank(2, comm -> begin
                ctx = DMRGExecutionContext(backend)
                part = init_realspace_partition(mps_init, mpo, comm; backend=backend)
                st = dmrg_realspace_parallel!(part, cfg, comm; backend=backend, ctx=ctx)
                g_mps = gather_mps(part, comm)
                (stats=st, mps=g_mps)
            end)
            E_par = results[1].stats[end].energy
            E_g = mps_expectation(results[1].mps, mpo; backend=backend)
            @test abs(E_par - E_exact) < 1e-10
            @test abs(E_g - E_exact) < 1e-10
            @printf("L=6 S=1   RSP-DMRG P=2: E = %.12f (ED = %.12f, |err| = %.2e)\n",
                    E_par, E_exact, abs(E_par - E_exact))
        end

        # 5. ComplexF64 Real-Space Parallel DMRG via MockGPUBackend (verifies 4-real-split complex GPU path)
        @testset "5. ComplexF64 RSP-DMRG on MockGPUBackend (L=6, S=1/2, P=2)" begin
            L = 6
            H_ed = dense_heisenberg_hamiltonian(L; two_s=1, J=1.0)
            E_exact = eigmin(Symmetric(H_ed))
            mpo = su2_heisenberg_mpo(ComplexF64, L; two_s=1, J=1.0)
            mps_init = random_su2_mps(MersenneTwister(505), ComplexF64, L; two_s=1, target_two_j=0, maxdim=16)
            cfg = DMRGConfig(; nsweeps=4, maxdims=[16, 24, 24, 24], cutoffs=fill(1e-13, 4), verbose=false)
            mock = MockGPUBackend(; complex_mode=:split_real_grouped)

            results = run_local_multirank(2, comm -> begin
                ctx = DMRGExecutionContext(mock)
                part = init_realspace_partition(mps_init, mpo, comm; backend=mock)
                st = dmrg_realspace_parallel!(part, cfg, comm; backend=mock, ctx=ctx)
                g_mps = gather_mps(part, comm)
                (stats=st, mps=g_mps, ctx=ctx)
            end)
            E_par = results[1].stats[end].energy
            E_g = mps_expectation(results[1].mps, mpo; backend=mock)
            @test abs(E_par - E_exact) < 1e-11
            @test abs(E_g - E_exact) < 1e-11
            println("ComplexF64 MockGPU rank-0 stats:\n", format_stats(results[1].ctx))
        end

        # 6. CUDABackend fail-fast guard without GPU
        @testset "6. CUDABackend Fail-Fast & Opt-In Fallback Guard" begin
            if !detect_gpu_stack().cuda_functional
                mpo = su2_heisenberg_mpo(Float64, 4; two_s=1)
                mps = random_su2_mps(MersenneTwister(606), Float64, 4; two_s=1, maxdim=8)
                cfg = DMRGConfig(; nsweeps=1, maxdims=[8], cutoffs=[1e-10], verbose=false)
                @test_throws ErrorException dmrg_serial!(mps, mpo, cfg; backend=CUDABackend(; allow_cpu_fallback=false))
                st_fb = dmrg_serial!(mps, mpo, cfg; backend=CUDABackend(; allow_cpu_fallback=true))
                @test isfinite(st_fb[end].energy)
            end
        end

    end # @testset

    println("==========================================================================")
    println(" ALL DMRGSU2GPU VERIFICATION GATES PASSED!")
    println("==========================================================================")
end

if abspath(PROGRAM_FILE) == @__FILE__
    bname, allow_fb = parse_args(ARGS)
    run_suite(bname, allow_fb)
end
