#!/usr/bin/env julia
# Multi-Process MPI Stoudenmire & White (PRB 87, 155137) Real-Space Parallel
# Multi-Symmetry DMRG Runner for SymmetryCUDA.
#
# Usage (CPU multi-rank MPI):
#   mpiexecjl --project=. -n 2 julia scripts/run_mpi_dmrg.jl \
#       --model=heisenberg_su2 --L=8 --chi=32 --sweeps=5 --backend=cpu --compare-ed
#
# Usage (Multi-GPU NVIDIA Cluster):
#   mpiexec -n 4 julia --project=. scripts/run_mpi_dmrg.jl \
#       --model=hubbard_su2 --L=32 --chi=128 --sweeps=8 --backend=cuda

using LinearAlgebra
using Printf
using Random
using MPI
using SymmetryCUDA

function parse_cli(args)
    model = "heisenberg_su2"
    L = 8
    chi = 32
    sweeps = 5
    cutoff = 1e-13
    backend_name = "cpu"
    allow_fb = false
    use_complex = false
    two_s = 1
    seed = 2026
    compare_ed = false

    supported = sort!(collect(keys(MODEL_REGISTRY)))
    for a in args
        if startswith(a, "--model=")
            model = lowercase(split(a, "="; limit=2)[2])
        elseif startswith(a, "--L=")
            L = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--chi=") || startswith(a, "--maxdim=")
            chi = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--sweeps=") || startswith(a, "--nsweeps=")
            sweeps = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--cutoff=")
            cutoff = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--backend=")
            backend_name = lowercase(split(a, "="; limit=2)[2])
        elseif a == "--allow-cpu-fallback"
            allow_fb = true
        elseif a == "--complex"
            use_complex = true
        elseif startswith(a, "--two-s=")
            two_s = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--seed=")
            seed = parse(Int, split(a, "="; limit=2)[2])
        elseif a == "--compare-ed" || a == "--check-ed"
            compare_ed = true
        elseif a == "--help" || a == "-h"
            println("Usage: run_mpi_dmrg.jl [options]")
            println("  --model=<$(join(supported, "|"))>")
            println("  --L=<int> --chi=<int> --sweeps=<int> --cutoff=<float> --two-s=<int> --seed=<int>")
            println("  --backend=<cpu|mockgpu|cuda> [--allow-cpu-fallback] [--complex] [--compare-ed]")
            exit(0)
        else
            throw(ArgumentError("Unknown CLI argument: $a"))
        end
    end

    haskey(MODEL_REGISTRY, model) ||
        throw(ArgumentError("Unsupported --model=$model (supported: $(join(supported, ", ")))"))

    return (; model, L, chi, sweeps, cutoff, backend_name, allow_fb, use_complex, two_s, seed, compare_ed)
end

function make_backend(name::String, allow_fb::Bool)
    name == "cpu" && return CPUBackend()
    name == "mockgpu" && return MockGPUBackend()
    name == "cuda" && return CUDABackend(; allow_cpu_fallback=allow_fb)
    throw(ArgumentError("Unsupported --backend=$name (expected cpu, mockgpu, or cuda)"))
end

function compute_ed_reference(model::String, meta, L::Int, target, two_s::Int)
    max_L = (model == "heisenberg_su2" && two_s > 1) ? floor(Int, log(two_s + 1, 4096)) : meta.ed_max_L
    L <= max_L || return nothing

    include(joinpath(@__DIR__, "..", "test", "ed_references.jl"))
    ed_fn = getfield(Main, meta.ed_symbol)

    if model == "tv_fermion"
        return Base.invokelatest(ed_fn, L, L ÷ 2)
    elseif model == "hubbard_su2"
        N_tot = L
        ts = isodd(N_tot) ? 1 : 0
        return Base.invokelatest(ed_fn, L, (N_tot + ts) ÷ 2, (N_tot - ts) ÷ 2)
    elseif model == "heisenberg_su2"
        return Base.invokelatest(ed_fn, L; two_s=two_s)
    elseif model == "fibonacci" || model == "ising"
        return Base.invokelatest(ed_fn, L, target)
    else
        return Base.invokelatest(ed_fn, L)
    end
end

function run_distributed(mpo::SymMPO{S, T}, target::S, meta, opts, comm::MPICommBackend, backend::AbstractBackend) where {S<:AbstractSector, T<:Number}
    r = comm_rank(comm)
    P = comm_size(comm)
    L = length(mpo.W)
    V_phys = mpo_phys_space(mpo)

    if r == 0
        println("==========================================================================")
        println(" MPI Stoudenmire-White Real-Space Parallel DMRG (SymmetryCUDA)")
        println("==========================================================================")
        @printf("MPI ranks (P)    : %d (local_rank=%d, cuda_aware=%s)\n", P, comm.local_rank, string(comm.cuda_aware))
        @printf("Model            : %s (L=%d%s)\n", meta.description, L, opts.model == "heisenberg_su2" ? ", two_s=$(opts.two_s)" : "")
        @printf("Symmetry sector  : %s (fusion=%s, braiding=%s, eltype=%s)\n",
                string(S), string(typeof(fusion_style(S))), string(typeof(braiding_style(S))), string(T))
        @printf("Target sector    : %s | local phys dim = %.4g\n", string(target), sym_dim(V_phys))
        @printf("DMRG schedule    : sweeps=%d, chi=%d, cutoff=%.1e, backend=%s\n",
                opts.sweeps, opts.chi, opts.cutoff, string(typeof(backend)))
        println("Partitions       : ", partition_chain(L, P))
        println("--------------------------------------------------------------------------")
    end

    init_dim = min(16, opts.chi)
    mps_init = sym_random_mps(MersenneTwister(opts.seed), T, L, V_phys, target; maxdim=init_dim)

    maxdims = [s == 1 ? min(16, opts.chi) : opts.chi for s in 1:opts.sweeps]
    cutoffs = fill(opts.cutoff, opts.sweeps)
    cfg = DMRGConfig(; nsweeps=opts.sweeps, maxdims=maxdims, cutoffs=cutoffs, verbose=false)

    part = sym_init_realspace_partition(mps_init, mpo, comm; backend=backend, v_reg=cfg.v_reg)

    comm_barrier(comm)
    t_start = time_ns()
    sweep_stats = sym_dmrg_realspace_parallel!(part, cfg, comm; backend=backend)
    comm_barrier(comm)
    total_sec = (time_ns() - t_start) / 1e9

    global_mps = sym_gather_mps(part, comm)

    if r == 0
        for s in sweep_stats
            @printf("  Sweep %2d | E = % .12f | max_trunc = %.2e | max_D = %4d | wire = %7d B | %.3f s\n",
                    s.sweep, s.energy, s.max_trunc_err, s.max_bond_dim, s.comm_bytes, s.elapsed_sec)
        end
        E_final = sweep_stats[end].energy
        E_exp = sym_mps_expectation(global_mps, mpo; backend=backend)
        total_wire = sum(s.comm_bytes for s in sweep_stats)

        println("--------------------------------------------------------------------------")
        @printf("Final RSP-DMRG Energy        : %.12f\n", E_final)
        @printf("Gathered MPS <ψ|H|ψ>/<ψ|ψ>   : %.12f (|diff| = %.2e)\n", E_exp, abs(E_exp - E_final))
        @printf("Total wall time              : %.3f s\n", total_sec)
        @printf("Total MPI wire transferred   : %d bytes (%.2f KiB)\n", total_wire, total_wire / 1024)

        if opts.compare_ed
            E_exact = compute_ed_reference(opts.model, meta, L, target, opts.two_s)
            if E_exact !== nothing
                err_ed = abs(E_final - E_exact)
                err_exp = abs(E_exp - E_exact)
                @printf("Exact Diagonalization Energy : %.12f\n", E_exact)
                @printf("|E_RSP - E_ED|               : %.3e\n", err_ed)
                @printf("|E_gathered - E_ED|          : %.3e\n", err_exp)
                err_ed < 1e-10 || error("MPI RSP-DMRG energy error $err_ed exceeded 1e-10!")
                err_exp < 1e-10 || error("Gathered MPS energy error $err_exp exceeded 1e-10!")
                println("ED PARITY CHECK              : PASSED (< 1e-10)")
            else
                println("Skipping dense ED check (L=$L exceeds dense ED cap); comparing against serial DMRG...")
                mps_ser = sym_random_mps(MersenneTwister(opts.seed), T, L, V_phys, target; maxdim=init_dim)
                st_ser = sym_dmrg_serial!(mps_ser, mpo, cfg; backend=backend)
                E_ser = st_ser[end].energy
                diff_ser = abs(E_final - E_ser)
                @printf("Serial SymDMRG Energy        : %.12f (|E_RSP - E_ser| = %.3e)\n", E_ser, diff_ser)
                diff_ser < 1e-8 || error("MPI RSP-DMRG vs Serial DMRG mismatch: $diff_ser")
                println("SERIAL DMRG PARITY CHECK     : PASSED (< 1e-8)")
            end
        end
        println("==========================================================================")
    end
    return nothing
end

function main()
    opts = parse_cli(ARGS)
    comm = make_mpi_comm(; bind_cuda_device=true)
    backend = make_backend(opts.backend_name, opts.allow_fb)
    meta = MODEL_REGISTRY[opts.model]
    T = (opts.use_complex || meta.default_eltype === ComplexF64) ? ComplexF64 : Float64

    mpo = meta.build(T, opts.L; two_s=opts.two_s)
    target = meta.target(opts.L; two_s=opts.two_s)
    run_distributed(mpo, target, meta, opts, comm, backend)

    MPI.Finalize()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
