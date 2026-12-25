#!/usr/bin/env julia
# Real Multi-Process MPI Stoudenmire & White (PRB 87, 155137) Real-Space Parallel SU(2) DMRG Driver.
#
# Runs across P MPI ranks (1 rank per GPU when CUDA.jl + NVIDIA GPUs are present,
# or 1 rank per CPU core on CPU-only clusters/workstations).
#
# Usage (CPU multi-rank MPI):
#   mpiexecjl --project=dmrg_su2_gpu/mpi_env -n 4 julia dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
#       --L=12 --two-s=1 --nsweeps=6 --maxdim=32 --backend=cpu --check-ed
#
# Usage (Target Multi-GPU NVIDIA Cluster):
#   mpiexec -n 4 julia --project=dmrg_su2_gpu/mpi_env dmrg_su2_gpu/scripts/run_mpi_dmrg.jl \
#       --L=64 --two-s=1 --nsweeps=10 --maxdim=256 --backend=cuda

using LinearAlgebra
using Printf
using Random
using MPI
using DMRGSU2GPU

function parse_cli(args)
    L = 8
    two_s = 1
    J = 1.0
    nsweeps = 5
    maxdim = 32
    cutoff = 1e-13
    backend_name = "cpu"
    allow_fb = false
    check_ed = false
    use_complex = false

    for a in args
        if startswith(a, "--L=")
            L = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--two-s=")
            two_s = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--J=")
            J = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--nsweeps=")
            nsweeps = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--maxdim=")
            maxdim = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--cutoff=")
            cutoff = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--backend=")
            backend_name = lowercase(split(a, "="; limit=2)[2])
        elseif a == "--allow-cpu-fallback"
            allow_fb = true
        elseif a == "--check-ed"
            check_ed = true
        elseif a == "--complex"
            use_complex = true
        else
            throw(ArgumentError("Unknown CLI argument: $a"))
        end
    end
    return (; L, two_s, J, nsweeps, maxdim, cutoff, backend_name, allow_fb, check_ed, use_complex)
end

function make_backend(name::String, allow_fb::Bool)
    name == "cpu" && return CPUBackend()
    name == "mockgpu" && return MockGPUBackend()
    name == "cuda" && return CUDABackend(; allow_cpu_fallback=allow_fb)
    throw(ArgumentError("Unsupported --backend=$name (expected cpu, mockgpu, or cuda)"))
end

function main()
    opts = parse_cli(ARGS)
    comm = make_mpi_comm(; bind_cuda_device=true)
    r = comm_rank(comm)
    P = comm_size(comm)

    backend = make_backend(opts.backend_name, opts.allow_fb)
    T = opts.use_complex ? ComplexF64 : Float64

    if r == 0
        println("==========================================================================")
        println(" MPI Stoudenmire-White Real-Space Parallel SU(2) DMRG")
        println("==========================================================================")
        @printf("MPI ranks (P)    : %d (local_rank=%d, cuda_aware=%s)\n", P, comm.local_rank, string(comm.cuda_aware))
        @printf("Model            : SU(2) Heisenberg L=%d, spin=%d/2, J=%.3f, eltype=%s\n",
                opts.L, opts.two_s, opts.J, string(T))
        @printf("DMRG schedule    : nsweeps=%d, maxdim=%d, cutoff=%.1e, backend=%s\n",
                opts.nsweeps, opts.maxdim, opts.cutoff, string(typeof(backend)))
        println("Partitions       : ", partition_chain(opts.L, P))
        println("--------------------------------------------------------------------------")
    end

    # Deterministic identical initial state & MPO across all MPI ranks
    mpo = su2_heisenberg_mpo(T, opts.L; two_s=opts.two_s, J=opts.J)
    mps_init = random_su2_mps(MersenneTwister(2026), T, opts.L; two_s=opts.two_s, target_two_j=0, maxdim=min(16, opts.maxdim))

    # Ramp bond dimension gently on sweep 1, then full maxdim
    maxdims = [s == 1 ? min(16, opts.maxdim) : opts.maxdim for s in 1:opts.nsweeps]
    cutoffs = fill(opts.cutoff, opts.nsweeps)
    cfg = DMRGConfig(; nsweeps=opts.nsweeps, maxdims=maxdims, cutoffs=cutoffs, verbose=false)

    ctx = DMRGExecutionContext(backend)
    part = init_realspace_partition(mps_init, mpo, comm; backend=backend, v_reg=cfg.v_reg)

    comm_barrier(comm)
    t_start = time_ns()
    sweep_stats = dmrg_realspace_parallel!(part, cfg, comm; backend=backend, ctx=ctx)
    comm_barrier(comm)
    total_sec = (time_ns() - t_start) / 1e9

    global_mps = gather_mps(part, comm)

    # Aggregate global contraction telemetry across ranks
    total_flops = comm_allreduce_sum(comm, Int(ctx.stats.total_flops))
    total_hits = comm_allreduce_sum(comm, ctx.stats.plan_cache_hits)
    total_misses = comm_allreduce_sum(comm, ctx.stats.plan_cache_misses)
    total_waves = comm_allreduce_sum(comm, ctx.stats.total_waves)

    if r == 0
        for s in sweep_stats
            @printf("  Sweep %2d | E = % .12f | max_trunc = %.2e | max_D = %4d | wire = %7d B | %.3f s\n",
                    s.sweep, s.energy, s.max_trunc_err, s.max_bond_dim, s.comm_bytes, s.elapsed_sec)
        end
        E_final = sweep_stats[end].energy
        E_exp = mps_expectation(global_mps, mpo; backend=backend)
        total_wire = sum(s.comm_bytes for s in sweep_stats)
        hit_pct = 100.0 * total_hits / max(1, total_hits + total_misses)

        println("--------------------------------------------------------------------------")
        @printf("Final RSP-DMRG Energy        : %.12f\n", E_final)
        @printf("Gathered MPS <ψ|H|ψ>/<ψ|ψ>   : %.12f (|diff| = %.2e)\n", E_exp, abs(E_exp - E_final))
        @printf("Total wall time              : %.3f s\n", total_sec)
        @printf("Total MPI wire transferred   : %d bytes (%.2f KiB)\n", total_wire, total_wire / 1024)
        @printf("Global Krylov cache hit rate : %.1f%% (%d hits / %d misses), waves = %d, FLOPs = %d\n",
                hit_pct, total_hits, total_misses, total_waves, total_flops)

        if opts.check_ed
            d_hilb = (opts.two_s + 1)^opts.L
            if d_hilb <= 4096
                H_ed = dense_heisenberg_hamiltonian(opts.L; two_s=opts.two_s, J=opts.J)
                E_exact = eigmin(Symmetric(H_ed))
                err_ed = abs(E_final - E_exact)
                err_exp = abs(E_exp - E_exact)
                @printf("Exact Diagonalization Energy : %.12f\n", E_exact)
                @printf("|E_RSP - E_ED|               : %.3e\n", err_ed)
                @printf("|E_gathered - E_ED|          : %.3e\n", err_exp)
                err_ed < 1e-10 || error("MPI RSP-DMRG energy error $err_ed exceeded 1e-10!")
                err_exp < 1e-10 || error("Gathered MPS energy error $err_exp exceeded 1e-10!")
                println("ED PARITY CHECK              : PASSED (< 1e-10)")
            else
                println("Skipping dense ED check (Hilbert dim $d_hilb > 4096); comparing against serial SU(2) DMRG...")
                mps_ser = random_su2_mps(MersenneTwister(2026), T, opts.L; two_s=opts.two_s, target_two_j=0, maxdim=min(16, opts.maxdim))
                st_ser = dmrg_serial!(mps_ser, mpo, cfg; backend=backend)
                E_ser = st_ser[end].energy
                diff_ser = abs(E_final - E_ser)
                @printf("Serial SU(2) DMRG Energy     : %.12f (|E_RSP - E_ser| = %.3e)\n", E_ser, diff_ser)
                diff_ser < 1e-8 || error("MPI RSP-DMRG vs Serial DMRG mismatch: $diff_ser")
                println("SERIAL DMRG PARITY CHECK     : PASSED (< 1e-8)")
            end
        end
        println("==========================================================================")
    end

    MPI.Finalize()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
