#!/usr/bin/env julia
# Multi-Process MPI Stoudenmire & White (PRB 87, 155137) Real-Space Parallel
# Multi-Symmetry DMRG Driver for SymmetriesGPU.
#
# Runs across P MPI ranks (1 rank per GPU when CUDA.jl + NVIDIA GPUs are present,
# or 1 rank per CPU core on CPU-only clusters/workstations) for ANY supported symmetry class:
#   - Abelian (`UniqueFusion`, `Bosonic`):
#       tfim_trivial (Trivial), tfim_z2 (Z_2), potts_z3 (Z_3), xxz_u1 (U(1))
#   - Fermionic (`Fermionic` braiding, zero JW strings):
#       tv_fermion (fZ2 ⊠ U(1)), hubbard_abelian (fZ2 ⊠ U(1) ⊠ U(1)), hubbard_su2 (fZ2 ⊠ U(1) ⊠ SU(2))
#   - Non-Abelian Multiplicity-Free (`SimpleFusion`, `Bosonic`):
#       potts_d3 (D_3 ≅ S_3), xxz_o2 (O(2)/CU(1)), heisenberg_su2 (SU(2)), so4 (SO(4))
#   - Non-Abelian Outer-Multiplicity (`GenericFusion`, `Bosonic`):
#       su3 (SU(3) Lai-Sutherland)
#   - Topological / Non-Invertible (`SimpleFusion`, `Anyonic`):
#       fibonacci (FibonacciAnyon), ising (IsingAnyon)
#
# Usage (CPU multi-rank MPI):
#   mpiexecjl --project=symmetries_gpu/mpi_env -n 2 julia symmetries_gpu/scripts/run_mpi_symmetries.jl \
#       --model=heisenberg_su2 --L=8 --chi=32 --sweeps=5 --backend=cpu --compare-ed
#
# Usage (Multi-GPU NVIDIA Cluster):
#   mpiexec -n 4 julia --project=symmetries_gpu/mpi_env symmetries_gpu/scripts/run_mpi_symmetries.jl \
#       --model=hubbard_su2 --L=32 --chi=128 --sweeps=8 --backend=cuda

using LinearAlgebra
using Printf
using Random
using MPI
using PoCSU2GPU
using DMRGSU2GPU
using SymmetriesGPU

# Allow running both before and after SymmetriesGPU.jl includes physics_models.jl
if !isdefined(SymmetriesGPU, :build_tfim_z2_mpo)
    Base.include(SymmetriesGPU, joinpath(@__DIR__, "..", "src", "physics_models.jl"))
end

const SG = SymmetriesGPU

const SUPPORTED_MODELS = (
    "tfim_trivial",
    "tfim_z2",
    "potts_z3",
    "potts_d3",
    "xxz_u1",
    "xxz_o2",
    "tv_fermion",
    "hubbard_abelian",
    "hubbard_su2",
    "heisenberg_su2",
    "so4",
    "su3",
    "fibonacci",
    "ising",
)

function parse_cli(args)
    model = "heisenberg_su2"
    L = 8
    chi = 32
    sweeps = 5
    cutoff = 1e-13
    backend_name = "cpu"
    allow_fb = false
    compare_ed = false
    use_complex = false
    seed = 2026

    # Optional physics parameter overrides (NaN / nothing means model default)
    J = nothing
    h = nothing
    Jxy = nothing
    Delta = nothing
    t = nothing
    V = nothing
    U = nothing
    J1 = nothing
    J2 = nothing
    N_elec = nothing
    charge_sym = nothing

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
        elseif a == "--compare-ed" || a == "--check-ed"
            compare_ed = true
        elseif a == "--complex"
            use_complex = true
        elseif startswith(a, "--seed=")
            seed = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--J=")
            J = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--h=")
            h = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--Jxy=")
            Jxy = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--Delta=")
            Delta = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--t=")
            t = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--V=")
            V = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--U=")
            U = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--J1=")
            J1 = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--J2=")
            J2 = parse(Float64, split(a, "="; limit=2)[2])
        elseif startswith(a, "--N=")
            N_elec = parse(Int, split(a, "="; limit=2)[2])
        elseif startswith(a, "--charge=")
            charge_sym = Symbol(split(a, "="; limit=2)[2])
        elseif a == "--help" || a == "-h"
            println("Usage: run_mpi_symmetries.jl [options]")
            println("  --model=<$(join(SUPPORTED_MODELS, "|"))>")
            println("  --L=<int> --chi=<int> --sweeps=<int> --cutoff=<float>")
            println("  --backend=<cpu|mockgpu|cuda> [--allow-cpu-fallback] [--complex] [--compare-ed]")
            println("  Optional model params: --J= --h= --Jxy= --Delta= --t= --V= --U= --J1= --J2= --N= --charge=")
            exit(0)
        else
            throw(ArgumentError("Unknown CLI argument: $a"))
        end
    end

    model in SUPPORTED_MODELS ||
        throw(ArgumentError("Unsupported --model=$model (supported: $(join(SUPPORTED_MODELS, ", ")))"))

    return (;
        model, L, chi, sweeps, cutoff, backend_name, allow_fb, compare_ed, use_complex, seed,
        J, h, Jxy, Delta, t, V, U, J1, J2, N_elec, charge_sym
    )
end

function make_backend(name::String, allow_fb::Bool)
    name == "cpu" && return CPUBackend()
    name == "mockgpu" && return MockGPUBackend()
    name == "cuda" && return CUDABackend(; allow_cpu_fallback=allow_fb)
    throw(ArgumentError("Unsupported --backend=$name (expected cpu, mockgpu, or cuda)"))
end

"""
Construct `(mpo, target_sector, description, ed_fn_or_nothing)` for the chosen benchmark model.
`ed_fn` is a zero-arg closure returning exact ED ground energy when tractable, or `nothing`
if `L` exceeds safe dense ED limits (triggering serial-DMRG parity check instead).
"""
function build_benchmark_instance(opts)
    L = opts.L
    T_real = opts.use_complex ? ComplexF64 : Float64

    if opts.model == "tfim_trivial"
        J = something(opts.J, 1.0)
        h = something(opts.h, 0.7)
        mpo = SG.build_tfim_trivial_mpo(T_real, L; J=J, h=h)
        target = SG.tfim_trivial_target_sector(L)
        desc = @sprintf("TFIM (Trivial) L=%d, J=%.3f, h=%.3f", L, J, h)
        ed_fn = () -> SG.ed_tfim_ground_energy(L; J=J, h=h)
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "tfim_z2"
        J = something(opts.J, 1.0)
        h = something(opts.h, 0.7)
        mpo = SG.build_tfim_z2_mpo(T_real, L; J=J, h=h)
        target = SG.tfim_z2_target_sector(L)
        desc = @sprintf("TFIM (Z_2) L=%d, J=%.3f, h=%.3f", L, J, h)
        ed_fn = () -> SG.ed_tfim_ground_energy(L; J=J, h=h)
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "potts_z3"
        J = something(opts.J, 1.0)
        h = something(opts.h, 0.8)
        mpo = SG.build_potts_z3_mpo(T_real, L; J=J, h=h)
        target = SG.potts_z3_target_sector(L)
        desc = @sprintf("3-State Potts (Z_3) L=%d, J=%.3f, h=%.3f", L, J, h)
        ed_fn = L <= 8 ? (() -> SG.ed_potts3_ground_energy(L; J=J, h=h)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "potts_d3"
        J = something(opts.J, 1.0)
        h = something(opts.h, 0.8)
        mpo = SG.build_potts_d3_mpo(T_real, L; J=J, h=h)
        target = SG.potts_d3_target_sector(L)
        desc = @sprintf("3-State Potts (D_3 ≅ S_3) L=%d, J=%.3f, h=%.3f", L, J, h)
        ed_fn = L <= 8 ? (() -> SG.ed_potts3_ground_energy(L; J=J, h=h)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "xxz_u1"
        Jxy = something(opts.Jxy, 1.0)
        Delta = something(opts.Delta, 1.5)
        mpo = SG.build_xxz_u1_mpo(T_real, L; Jxy=Jxy, Delta=Delta)
        target = SG.xxz_u1_target_sector(L)
        desc = @sprintf("Spin-1/2 XXZ (U(1)) L=%d, Jxy=%.3f, Delta=%.3f", L, Jxy, Delta)
        ed_fn = L <= 12 ? (() -> SG.ed_xxz_ground_energy(L; Jxy=Jxy, Delta=Delta)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "xxz_o2"
        Jxy = something(opts.Jxy, 1.0)
        Delta = something(opts.Delta, 1.5)
        mpo = SG.build_xxz_o2_mpo(T_real, L; Jxy=Jxy, Delta=Delta)
        target = SG.xxz_o2_target_sector(L)
        desc = @sprintf("Spin-1/2 XXZ (O(2)/CU(1)) L=%d, Jxy=%.3f, Delta=%.3f", L, Jxy, Delta)
        ed_fn = L <= 12 ? (() -> SG.ed_xxz_ground_energy(L; Jxy=Jxy, Delta=Delta)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "tv_fermion"
        t = something(opts.t, 1.0)
        V = something(opts.V, 0.5)
        N_elec = something(opts.N_elec, L ÷ 2)
        mpo = SG.build_spinless_fermion_mpo(T_real, L; t=t, V=V)
        target = SG.spinless_fermion_target_sector(L, N_elec)
        desc = @sprintf("Spinless Fermion t-V (fZ2 ⊠ U(1)) L=%d, N=%d, t=%.3f, V=%.3f", L, N_elec, t, V)
        ed_fn = L <= 14 ? (() -> SG.ed_spinless_fermion_ground_energy(L, N_elec; t=t, V=V)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "hubbard_abelian"
        t = something(opts.t, 1.0)
        U = something(opts.U, 4.0)
        N_tot = something(opts.N_elec, L)
        N_up = N_tot ÷ 2
        N_dn = N_tot - N_up
        mpo = SG.build_hubbard_abelian_mpo(T_real, L; t=t, U=U)
        target = SG.hubbard_abelian_target_sector(L, N_up, N_dn)
        desc = @sprintf("1D Fermi-Hubbard (fZ2 ⊠ U(1) ⊠ U(1)) L=%d, N=(%d,%d), t=%.3f, U=%.3f", L, N_up, N_dn, t, U)
        ed_fn = L <= 8 ? (() -> SG.ed_hubbard_ground_energy(L, N_up, N_dn; t=t, U=U)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "hubbard_su2"
        t = something(opts.t, 1.0)
        U = something(opts.U, 4.0)
        N_tot = something(opts.N_elec, L)
        two_s = isodd(N_tot) ? 1 : 0
        N_up = (N_tot + two_s) ÷ 2
        N_dn = (N_tot - two_s) ÷ 2
        mpo = SG.build_hubbard_su2_mpo(T_real, L; t=t, U=U)
        target = SG.hubbard_su2_target_sector(L, N_tot, two_s)
        desc = @sprintf("1D Fermi-Hubbard (fZ2 ⊠ U(1) ⊠ SU(2)) L=%d, N=%d, 2S=%d, t=%.3f, U=%.3f", L, N_tot, two_s, t, U)
        ed_fn = L <= 8 ? (() -> SG.ed_hubbard_ground_energy(L, N_up, N_dn; t=t, U=U)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "heisenberg_su2"
        J = something(opts.J, 1.0)
        mpo = SG.build_heisenberg_su2_mpo(T_real, L; J=J)
        target = SG.heisenberg_su2_target_sector(L)
        desc = @sprintf("Spin-1/2 Heisenberg (SU(2)) L=%d, J=%.3f", L, J)
        ed_fn = L <= 12 ? (() -> SG.ed_heisenberg_su2_ground_energy(L; J=J)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "so4"
        J1 = something(opts.J1, 1.0)
        J2 = something(opts.J2, 0.7)
        mpo = SG.build_so4_chain_mpo(T_real, L; J1=J1, J2=J2)
        target = SG.so4_chain_target_sector(L)
        desc = @sprintf("SO(4) Spin-Orbital Chain L=%d, J1=%.3f, J2=%.3f", L, J1, J2)
        ed_fn = L <= 12 ? (() -> SG.ed_so4_chain_ground_energy(L; J1=J1, J2=J2)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "su3"
        J = something(opts.J, 1.0)
        mpo = SG.build_su3_lai_sutherland_mpo(T_real, L; J=J)
        target = SG.su3_lai_sutherland_target_sector(L)
        desc = @sprintf("SU(3) Lai-Sutherland Chain L=%d, J=%.3f", L, J)
        ed_fn = L <= 9 ? (() -> SG.ed_su3_lai_sutherland_ground_energy(L; J=J)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "fibonacci"
        J = something(opts.J, 1.0)
        mpo = SG.build_fibonacci_golden_chain_mpo(ComplexF64, L; J=J)
        target = opts.charge_sym === nothing ? SG.fibonacci_golden_chain_target_sector(L) : SG.FibonacciAnyon(opts.charge_sym)
        desc = @sprintf("Fibonacci Golden Chain (Anyonic) L=%d, J=%.3f", L, J)
        ed_fn = L <= 16 ? (() -> SG.ed_fibonacci_golden_chain_ground_energy(L, target; J=J)) : nothing
        return (mpo, target, desc, ed_fn)

    elseif opts.model == "ising"
        J = something(opts.J, 1.0)
        mpo = SG.build_ising_anyon_chain_mpo(ComplexF64, L; J=J)
        target = opts.charge_sym === nothing ? SG.ising_anyon_chain_target_sector(L) : SG.IsingAnyon(opts.charge_sym)
        desc = @sprintf("Ising Anyon Chain (Anyonic) L=%d, J=%.3f", L, J)
        ed_fn = L <= 16 ? (() -> SG.ed_ising_anyon_chain_ground_energy(L, target; J=J)) : nothing
        return (mpo, target, desc, ed_fn)
    end
    throw(ArgumentError("Unhandled model: $(opts.model)"))
end

function run_distributed(mpo::SG.SymMPO{S, T}, target::S, desc::String, ed_fn, opts, comm::MPICommBackend, backend) where {S<:SG.AbstractSector, T<:Number}
    r = comm_rank(comm)
    P = comm_size(comm)
    L = length(mpo.W)
    V_phys = SG.mpo_phys_space(mpo)

    if r == 0
        println("==========================================================================")
        println(" MPI Stoudenmire-White Real-Space Parallel Multi-Symmetry DMRG")
        println("==========================================================================")
        @printf("MPI ranks (P)    : %d (local_rank=%d, cuda_aware=%s)\n", P, comm.local_rank, string(comm.cuda_aware))
        @printf("Model            : %s\n", desc)
        @printf("Symmetry sector  : %s (fusion=%s, braiding=%s, eltype=%s)\n",
                string(S), string(typeof(SG.fusion_style(S))), string(typeof(SG.braiding_style(S))), string(T))
        @printf("Target sector    : %s | local phys dim = %.4g\n", string(target), SG.sym_dim(V_phys))
        @printf("DMRG schedule    : sweeps=%d, chi=%d, cutoff=%.1e, backend=%s\n",
                opts.sweeps, opts.chi, opts.cutoff, string(typeof(backend)))
        println("Partitions       : ", partition_chain(L, P))
        println("--------------------------------------------------------------------------")
    end

    # Deterministic identical initial MPS & MPO across all MPI ranks
    init_dim = min(16, opts.chi)
    mps_init = SG.sym_random_mps(MersenneTwister(opts.seed), T, L, V_phys, target; maxdim=init_dim)

    maxdims = [s == 1 ? min(16, opts.chi) : opts.chi for s in 1:opts.sweeps]
    cutoffs = fill(opts.cutoff, opts.sweeps)
    cfg = DMRGConfig(; nsweeps=opts.sweeps, maxdims=maxdims, cutoffs=cutoffs, verbose=false)

    part = SG.sym_init_realspace_partition(mps_init, mpo, comm; backend=backend, v_reg=cfg.v_reg)

    comm_barrier(comm)
    t_start = time_ns()
    sweep_stats = SG.sym_dmrg_realspace_parallel!(part, cfg, comm; backend=backend)
    comm_barrier(comm)
    total_sec = (time_ns() - t_start) / 1e9

    global_mps = SG.sym_gather_mps(part, comm)

    if r == 0
        for s in sweep_stats
            @printf("  Sweep %2d | E = % .12f | max_trunc = %.2e | max_D = %4d | wire = %7d B | %.3f s\n",
                    s.sweep, s.energy, s.max_trunc_err, s.max_bond_dim, s.comm_bytes, s.elapsed_sec)
        end
        E_final = sweep_stats[end].energy
        E_exp = SG.sym_mps_expectation(global_mps, mpo; backend=backend)
        total_wire = sum(s.comm_bytes for s in sweep_stats)

        println("--------------------------------------------------------------------------")
        @printf("Final RSP-DMRG Energy        : %.12f\n", E_final)
        @printf("Gathered MPS <ψ|H|ψ>/<ψ|ψ>   : %.12f (|diff| = %.2e)\n", E_exp, abs(E_exp - E_final))
        @printf("Total wall time              : %.3f s\n", total_sec)
        @printf("Total MPI wire transferred   : %d bytes (%.2f KiB)\n", total_wire, total_wire / 1024)

        if opts.compare_ed
            if ed_fn !== nothing
                E_exact = ed_fn()
                err_ed = abs(E_final - E_exact)
                err_exp = abs(E_exp - E_exact)
                @printf("Exact Diagonalization Energy : %.12f\n", E_exact)
                @printf("|E_RSP - E_ED|               : %.3e\n", err_ed)
                @printf("|E_gathered - E_ED|          : %.3e\n", err_exp)
                err_ed < 1e-10 || error("MPI RSP-DMRG energy error $err_ed exceeded 1e-10!")
                err_exp < 1e-10 || error("Gathered MPS energy error $err_exp exceeded 1e-10!")
                println("ED PARITY CHECK              : PASSED (< 1e-10)")
            else
                println("Skipping dense ED check (L=$L exceeds dense ED cap); comparing against serial SymDMRG...")
                mps_ser = SG.sym_random_mps(MersenneTwister(opts.seed), T, L, V_phys, target; maxdim=init_dim)
                st_ser = SG.sym_dmrg_serial!(mps_ser, mpo, cfg; backend=backend)
                E_ser = st_ser[end].energy
                diff_ser = abs(E_final - E_ser)
                @printf("Serial SymDMRG Energy        : %.12f (|E_RSP - E_ser| = %.3e)\n", E_ser, diff_ser)
                diff_ser < 1e-8 || error("MPI RSP-DMRG vs Serial SymDMRG mismatch: $diff_ser")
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

    mpo, target, desc, ed_fn = build_benchmark_instance(opts)
    run_distributed(mpo, target, desc, ed_fn, opts, comm, backend)

    MPI.Finalize()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
