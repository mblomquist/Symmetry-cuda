#!/usr/bin/env julia
# End-to-End Multi-Symmetry DMRG Verification Suite for SymmetriesGPU.
#
# Verifies across ALL standard symmetry classes (Abelian, Fermionic, Non-Abelian
# SimpleFusion, Non-Abelian GenericFusion with outer multiplicity, Composite Product
# sectors, and Topological Anyons):
#   1. Generic wire serialization round-trip (Float64 & ComplexF64)
#   2. Dense MPO Hermiticity & ED ground-state energy parity (`sym_mpo_to_dense`)
#   3. Serial 2-site DMRG (`sym_dmrg_serial!`) vs exact diagonalization (14 models)
#   4. ComplexF64 DMRG verification on representative Bosonic/Fermionic/SU(3)/Anyonic models
#   5. Stoudenmire-White real-space parallel DMRG (`LocalMultiRankComm`, P=2 and P=4) vs ED
#
# Usage:
#   julia --project=symmetries_gpu symmetries_gpu/scripts/verify_symmetries.jl --backend=cpu
#   julia --project=symmetries_gpu symmetries_gpu/scripts/verify_symmetries.jl --backend=mockgpu
#   julia --project=symmetries_gpu symmetries_gpu/scripts/verify_symmetries.jl --backend=cuda [--allow-cpu-fallback]

using LinearAlgebra
using Printf
using Random
using PoCSU2GPU
using DMRGSU2GPU
using SymmetriesGPU

function parse_args(args)
    backend_name = "cpu"
    allow_fb = false
    for a in args
        if startswith(a, "--backend=")
            backend_name = lowercase(split(a, "="; limit=2)[2])
        elseif a == "--allow-cpu-fallback"
            allow_fb = true
        else
            throw(ArgumentError("Unknown CLI argument: $a"))
        end
    end
    backend = if backend_name == "cpu"
        PoCSU2GPU.CPUBackend()
    elseif backend_name == "mockgpu"
        PoCSU2GPU.MockGPUBackend()
    elseif backend_name == "cuda"
        PoCSU2GPU.CUDABackend(; allow_cpu_fallback=allow_fb)
    else
        throw(ArgumentError("Unknown backend: $backend_name (expected cpu|mockgpu|cuda)"))
    end
    return backend_name, backend
end

mutable struct CheckTracker
    passed::Int
    failed::Int
end

function record!(tr::CheckTracker, ok::Bool, label::String, detail::String="")
    if ok
        tr.passed += 1
        @printf("  [PASS] %-44s %s\n", label, detail)
    else
        tr.failed += 1
        @printf("  [FAIL] %-44s %s\n", label, detail)
    end
    flush(stdout)
end

# Run Stoudenmire-White RSP-DMRG in-process over P LocalMultiRankComm tasks
function run_local_rsp(
    mpo::SymMPO{S, T},
    target::S,
    P::Int;
    maxdim::Int=32,
    nsweeps::Int=6,
    cutoff::Float64=1e-13,
    backend::AbstractSU2Backend=PoCSU2GPU.CPUBackend(),
    seed::Int=42
) where {S<:AbstractSector, T<:Number}
    hub = DMRGSU2GPU.LocalMultiRankHub(P)
    comms = [DMRGSU2GPU.LocalMultiRankComm(r - 1, P, hub) for r in 1:P]
    cfg = DMRGSU2GPU.DMRGConfig(;
        nsweeps=nsweeps,
        maxdims=fill(maxdim, nsweeps),
        cutoffs=fill(cutoff, nsweeps),
        krylov_dim=20,
        krylov_tol=1e-12,
        v_reg=1e-12,
        verbose=false,
    )
    phys = mpo_phys_spaces(mpo)
    init_mps = sym_random_mps(MersenneTwister(seed), T, phys, target; maxdim=min(maxdim, 16))

    stats_arr = Vector{Any}(undef, P)
    mps_out = Ref{Any}(nothing)
    @sync for r in 1:P
        @async begin
            part = sym_init_realspace_partition(
                init_mps, mpo, comms[r]; backend=backend
            )
            stats = sym_dmrg_realspace_parallel!(
                part, cfg, comms[r]; backend=backend
            )
            stats_arr[r] = stats
            g = sym_gather_mps(part, comms[r])
            if r == 1
                mps_out[] = g
            end
        end
    end
    E_rsp = stats_arr[1][end].energy
    E_exp = sym_mps_expectation(mps_out[], mpo; backend=backend)
    return E_rsp, E_exp
end

function main()
    t_start = time()
    backend_name, backend = parse_args(ARGS)
    tr = CheckTracker(0, 0)

    println("="^84)
    println("SymmetriesGPU End-to-End Multi-Symmetry Verification Suite")
    println("Backend: $backend_name ($(typeof(backend)))")
    println("="^84)

    # Probe backend fail-fast behavior if cuda without fallback
    if backend isa PoCSU2GPU.CUDABackend
        V0 = SymSpace([TrivialSector() => 2])
        A0 = rand_sym_tensor(MersenneTwister(1), Float64, [V0], [V0])
        B0 = rand_sym_tensor(MersenneTwister(2), Float64, [V0], [V0])
        sym_contract_canonical(A0, B0; backend=backend)
    end

    # ------------------------------------------------------------------
    # 1. Generic Wire Serialization Round-Trip (All Sector Types)
    # ------------------------------------------------------------------
    println("\n--- [1/5] Generic Wire Serialization Round-Trip ---")
    serial_cases = [
        ("Trivial",        SymSpace([TrivialSector() => 2])),
        ("Z2",             SymSpace([Z2Sector(0) => 2, Z2Sector(1) => 2])),
        ("Z3",             SymSpace([Z3Sector(0) => 1, Z3Sector(1) => 2, Z3Sector(2) => 1])),
        ("U1",             SymSpace([U1Sector(-1) => 2, U1Sector(0) => 2, U1Sector(1) => 2])),
        ("FermionParity",  SymSpace([FermionParity(0) => 2, FermionParity(1) => 2])),
        ("FermionNumber",  SymSpace([FermionNumber(0) => 2, FermionNumber(1) => 2])),
        ("HubbardAbelian", SymSpace([HubbardAbelian(0, 0) => 1, HubbardAbelian(1, 0) => 1, HubbardAbelian(0, 1) => 1, HubbardAbelian(1, 1) => 1])),
        ("HubbardSU2",     SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 1, HubbardSU2(2, 0) => 1])),
        ("HubbardSO4",     SymSpace([HubbardSO4(FermionParity(0), SO4Sector(0, 0)) => 1, HubbardSO4(FermionParity(1), SO4Sector(1, 1)) => 1])),
        ("SU2",            SymSpace([SU2Sector(0) => 1, SU2Sector(1) => 2, SU2Sector(2) => 1])),
        ("O2",             SymSpace([O2Sector(0, 0) => 1, O2Sector(0, 1) => 1, O2Sector(1) => 2])),
        ("D3",             SymSpace([D3Sector(0, false) => 1, D3Sector(0, true) => 1, D3Sector(1, false) => 2])),
        ("SO4",            SymSpace([SO4Sector(0, 0) => 1, SO4Sector(1, 1) => 2])),
        ("SU3",            SymSpace([SU3Sector(0, 0) => 1, SU3Sector(1, 0) => 1, SU3Sector(1, 1) => 1])),
        ("FibonacciAnyon", SymSpace([FibonacciAnyon(false) => 2, FibonacciAnyon(true) => 2])),
        ("IsingAnyon",     SymSpace([IsingAnyon(:I) => 1, IsingAnyon(:σ) => 2, IsingAnyon(:ψ) => 1])),
    ]
    for (name, V) in serial_cases
        S = typeof(V.sectors[1].first)
        for T in (Float64, ComplexF64)
            t1 = rand_sym_tensor(MersenneTwister(17), T, [V, V], [V])
            bytes = serialize_sym_tensor(t1)
            t2 = deserialize_sym_tensor(bytes, S, T)
            err = sym_norm(t1 - t2)
            record!(tr, err == 0.0 && length(t1.blocks) == length(t2.blocks),
                    "serialize[$name, $T]", @sprintf("err=%.2e (%d B)", err, length(bytes)))
        end
    end

    # ------------------------------------------------------------------
    # 2 & 3. Dense MPO Hermiticity + Serial 2-Site DMRG vs Exact Diag
    # ------------------------------------------------------------------
    println("\n--- [2/5 & 3/5] Dense MPO Parity + Serial DMRG vs ED (14 Models) ---")
    serial_models = [
        ("tfim_trivial (L=4)",      () -> build_tfim_trivial_mpo(4; J=1.0, h=0.7),        TrivialSector(),                     () -> ed_tfim_ground_energy(4; J=1.0, h=0.7),                 true,  24, 6),
        ("tfim_z2 (L=6)",           () -> build_tfim_z2_mpo(6; J=1.0, h=0.7),             Z2Sector(0),                         () -> ed_tfim_ground_energy(6; J=1.0, h=0.7),                 true,  24, 6),
        ("potts_z3 (L=4)",          () -> build_potts_z3_mpo(4; J=1.0, h=0.8),            Z3Sector(0),                         () -> ed_potts3_ground_energy(4; J=1.0, h=0.8),               true,  27, 6),
        ("potts_d3 (L=4)",          () -> build_potts_d3_mpo(4; J=1.0, h=0.8),            D3Sector(0, false),                  () -> ed_potts3_ground_energy(4; J=1.0, h=0.8),               true,  24, 6),
        ("xxz_u1 (L=6)",            () -> build_xxz_u1_mpo(6; Jxy=1.0, Delta=1.5),        U1Sector(0),                         () -> ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5),            true,  24, 6),
        ("xxz_o2 (L=6)",            () -> build_xxz_o2_mpo(6; Jxy=1.0, Delta=1.5),        xxz_o2_target_sector(6),             () -> ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5),            true,  24, 6),
        ("tv_fermion (L=6, N=3)",   () -> build_spinless_fermion_mpo(6; t=1.0, V=0.5),    FermionNumber(3),                    () -> ed_spinless_fermion_ground_energy(6, 3; t=1.0, V=0.5),  true,  24, 6),
        ("hubbard_abelian (L=4)",   () -> build_hubbard_abelian_mpo(4; t=1.0, U=4.0),     HubbardAbelian(2, 2),                () -> ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0),        true,  32, 6),
        ("hubbard_su2 (L=4)",       () -> build_hubbard_su2_mpo(4; t=1.0, U=4.0),         HubbardSU2(4, 0),                    () -> ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0),        true,  32, 6),
        ("heisenberg_su2 (L=6)",    () -> build_heisenberg_su2_mpo(6; J=1.0),             SU2Sector(0),                        () -> ed_heisenberg_su2_ground_energy(6; J=1.0),              true,  24, 6),
        ("so4_chain (L=4)",         () -> build_so4_chain_mpo(4; J1=1.0, J2=0.7),         SO4Sector(0, 0),                     () -> ed_so4_chain_ground_energy(4; J1=1.0, J2=0.7),          true,  32, 6),
        ("su3_lai_sutherland (L=6)",() -> build_su3_lai_sutherland_mpo(6; J=1.0),         su3_lai_sutherland_target_sector(6), () -> ed_su3_lai_sutherland_ground_energy(6; J=1.0),          false, 36, 8),
        ("fibonacci (L=6, I)",      () -> build_fibonacci_golden_chain_mpo(6; J=1.0),     FibonacciAnyon(:I),                  () -> ed_fibonacci_golden_chain_ground_energy(6, :I; J=1.0),  false, 24, 6),
        ("ising (L=6, I)",          () -> build_ising_anyon_chain_mpo(6; J=1.0),          IsingAnyon(:I),                      () -> ed_ising_anyon_chain_ground_energy(6, :I; J=1.0),       false, 24, 6),
    ]

    for (label, mpo_fn, target, ed_fn, check_dense_mpo, chi, sweeps) in serial_models
        mpo = mpo_fn()
        E_ed = ed_fn()
        if check_dense_mpo && length(mpo.W) <= 4
            H_dense = sym_mpo_to_dense(mpo)
            herm_err = norm(H_dense - H_dense')
            E_dense = eigvals(Hermitian(0.5 .* (H_dense .+ H_dense')))[1]
            is_sector_restricted = occursin("tv_fermion", label) || occursin("hubbard", label)
            ok_dense = is_sector_restricted ? (herm_err < 1e-12) : (herm_err < 1e-12 && abs(E_dense - E_ed) < 1e-12)
            record!(tr, ok_dense, "dense_mpo[$label]",
                    @sprintf("herm=%.2e E_dense=%.10f", herm_err, E_dense))
        end

        phys = mpo_phys_spaces(mpo)
        T_mpo = typeof(mpo).parameters[2]
        mps = sym_random_mps(MersenneTwister(101), T_mpo, phys, target; maxdim=min(chi, 16))
        cfg = DMRGSU2GPU.DMRGConfig(;
            nsweeps=sweeps,
            maxdims=fill(chi, sweeps),
            cutoffs=fill(1e-13, sweeps),
            krylov_dim=20,
            krylov_tol=1e-12,
            verbose=false,
        )
        stats = sym_dmrg_serial!(mps, mpo, cfg; backend=backend)
        E_dmrg = stats[end].energy
        E_exp = sym_mps_expectation(mps, mpo; backend=backend)
        err_dmrg = abs(E_dmrg - E_ed)
        err_exp = abs(E_exp - E_ed)
        record!(tr, err_dmrg < 1e-10 && err_exp < 1e-10,
                "serial_dmrg[$label]",
                @sprintf("E=%.10f ED=%.10f err=%.2e exp_err=%.2e", E_dmrg, E_ed, err_dmrg, err_exp))
    end

    # Extra dense SU(3) MPO check on L=4 (3^4 = 81 dim, very fast)
    let
        mpo4 = build_su3_lai_sutherland_mpo(4; J=1.0)
        H4 = sym_mpo_to_dense(mpo4)
        herm4 = norm(H4 - H4')
        E4_dense = eigvals(Hermitian(0.5 .* (H4 .+ H4')))[1]
        E4_ed = ed_su3_lai_sutherland_ground_energy(4; J=1.0)
        record!(tr, herm4 < 1e-12 && abs(E4_dense - E4_ed) < 1e-12,
                "dense_mpo[su3_lai_sutherland (L=4)]",
                @sprintf("herm=%.2e err=%.2e", herm4, abs(E4_dense - E4_ed)))
    end

    # ------------------------------------------------------------------
    # 4. ComplexF64 DMRG Verification
    # ------------------------------------------------------------------
    println("\n--- [4/5] ComplexF64 Serial DMRG Verification ---")
    complex_models = [
        ("heisenberg_su2_c64 (L=4)", build_heisenberg_su2_mpo(ComplexF64, 4; J=1.0),          SU2Sector(0),                        ed_heisenberg_su2_ground_energy(4; J=1.0)),
        ("tv_fermion_c64 (L=4,N=2)", build_spinless_fermion_mpo(ComplexF64, 4; t=1.0, V=0.5), FermionNumber(2),                    ed_spinless_fermion_ground_energy(4, 2; t=1.0, V=0.5)),
        ("su3_c64 (L=4)",            build_su3_lai_sutherland_mpo(ComplexF64, 4; J=1.0),      su3_lai_sutherland_target_sector(4), ed_su3_lai_sutherland_ground_energy(4; J=1.0)),
        ("fibonacci_c64 (L=6, tau)", build_fibonacci_golden_chain_mpo(ComplexF64, 6; J=1.0),  FibonacciAnyon(:τ),                  ed_fibonacci_golden_chain_ground_energy(6, :τ; J=1.0)),
    ]
    for (label, mpo, target, E_ed) in complex_models
        phys = mpo_phys_spaces(mpo)
        mps = sym_random_mps(MersenneTwister(202), ComplexF64, phys, target; maxdim=16)
        cfg = DMRGSU2GPU.DMRGConfig(;
            nsweeps=6,
            maxdims=fill(24, 6),
            cutoffs=fill(1e-13, 6),
            krylov_dim=20,
            krylov_tol=1e-12,
            verbose=false,
        )
        stats = sym_dmrg_serial!(mps, mpo, cfg; backend=backend)
        E_dmrg = stats[end].energy
        E_exp = sym_mps_expectation(mps, mpo; backend=backend)
        err_dmrg = abs(E_dmrg - E_ed)
        err_exp = abs(E_exp - E_ed)
        record!(tr, err_dmrg < 1e-10 && err_exp < 1e-10,
                "complex_dmrg[$label]",
                @sprintf("err=%.2e exp_err=%.2e", err_dmrg, err_exp))
    end

    # ------------------------------------------------------------------
    # 5. Stoudenmire-White Real-Space Parallel DMRG (LocalMultiRankComm)
    # ------------------------------------------------------------------
    println("\n--- [5/5] Stoudenmire-White RSP-DMRG (P=2 & P=4) vs ED ---")
    rsp_cases = [
        ("RSP P=2 tfim_z2 (L=6)",      build_tfim_z2_mpo(6; J=1.0, h=0.7),             Z2Sector(0),                         2, 24, 5, ed_tfim_ground_energy(6; J=1.0, h=0.7)),
        ("RSP P=2 potts_z3 (L=6)",     build_potts_z3_mpo(6; J=1.0, h=0.8),            Z3Sector(0),                         2, 27, 5, ed_potts3_ground_energy(6; J=1.0, h=0.8)),
        ("RSP P=2 potts_d3 (L=6)",     build_potts_d3_mpo(6; J=1.0, h=0.8),            D3Sector(0, false),                  2, 27, 6, ed_potts3_ground_energy(6; J=1.0, h=0.8)),
        ("RSP P=2 xxz_o2 (L=6)",       build_xxz_o2_mpo(6; Jxy=1.0, Delta=1.5),        xxz_o2_target_sector(6),             2, 24, 5, ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5)),
        ("RSP P=2 tv_fermion (L=6)",   build_spinless_fermion_mpo(6; t=1.0, V=0.5),    FermionNumber(3),                    2, 24, 5, ed_spinless_fermion_ground_energy(6, 3; t=1.0, V=0.5)),
        ("RSP P=2 hubbard_su2 (L=4)",  build_hubbard_su2_mpo(4; t=1.0, U=4.0),         HubbardSU2(4, 0),                    2, 32, 6, ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0)),
        ("RSP P=2 heisenberg (L=6)",   build_heisenberg_su2_mpo(6; J=1.0),             SU2Sector(0),                        2, 24, 5, ed_heisenberg_su2_ground_energy(6; J=1.0)),
        ("RSP P=2 so4_chain (L=4)",    build_so4_chain_mpo(4; J1=1.0, J2=0.7),         SO4Sector(0, 0),                     2, 32, 6, ed_so4_chain_ground_energy(4; J1=1.0, J2=0.7)),
        ("RSP P=2 su3 (L=6)",          build_su3_lai_sutherland_mpo(6; J=1.0),         su3_lai_sutherland_target_sector(6), 2, 36, 6, ed_su3_lai_sutherland_ground_energy(6; J=1.0)),
        ("RSP P=2 fibonacci (L=6)",    build_fibonacci_golden_chain_mpo(6; J=1.0),     FibonacciAnyon(:I),                  2, 24, 5, ed_fibonacci_golden_chain_ground_energy(6, :I; J=1.0)),
        ("RSP P=2 ising (L=6)",        build_ising_anyon_chain_mpo(6; J=1.0),          IsingAnyon(:I),                      2, 24, 5, ed_ising_anyon_chain_ground_energy(6, :I; J=1.0)),
        ("RSP P=4 tfim_z2 (L=8)",      build_tfim_z2_mpo(8; J=1.0, h=0.7),             Z2Sector(0),                         4, 24, 6, ed_tfim_ground_energy(8; J=1.0, h=0.7)),
        ("RSP P=4 xxz_o2 (L=8)",       build_xxz_o2_mpo(8; Jxy=1.0, Delta=1.5),        xxz_o2_target_sector(8),             4, 24, 6, ed_xxz_ground_energy(8; Jxy=1.0, Delta=1.5)),
        ("RSP P=4 tv_fermion (L=8)",   build_spinless_fermion_mpo(8; t=1.0, V=0.5),    FermionNumber(4),                    4, 24, 6, ed_spinless_fermion_ground_energy(8, 4; t=1.0, V=0.5)),
        ("RSP P=4 heisenberg (L=8)",   build_heisenberg_su2_mpo(8; J=1.0),             SU2Sector(0),                        4, 32, 6, ed_heisenberg_su2_ground_energy(8; J=1.0)),
        ("RSP P=4 fibonacci (L=8)",    build_fibonacci_golden_chain_mpo(8; J=1.0),     FibonacciAnyon(:I),                  4, 24, 6, ed_fibonacci_golden_chain_ground_energy(8, :I; J=1.0)),
    ]

    for (label, mpo, target, P, chi, sweeps, E_ed) in rsp_cases
        E_rsp, E_exp = run_local_rsp(
            mpo, target, P; maxdim=chi, nsweeps=sweeps, cutoff=1e-13, backend=backend, seed=303
        )
        err_rsp = abs(E_rsp - E_ed)
        err_exp = abs(E_exp - E_ed)
        record!(tr, err_rsp < 1e-10 && err_exp < 1e-10,
                label,
                @sprintf("E=%.10f ED=%.10f err=%.2e exp_err=%.2e", E_rsp, E_ed, err_rsp, err_exp))
    end

    elapsed = time() - t_start
    println("\n" * "="^84)
    @printf("Summary (%s): %d passed, %d failed (elapsed %.2fs)\n",
            backend_name, tr.passed, tr.failed, elapsed)
    println("="^84)
    tr.failed == 0 || exit(1)
end

main()
