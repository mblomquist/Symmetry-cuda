using Test
using LinearAlgebra
using Random
using SymmetryCUDA

if !@isdefined(ed_tfim_ground_energy)
    include(joinpath(@__DIR__, "ed_references.jl"))
end

const DMRG_TOL = 1e-10

function _run_serial_dmrg(
    mpo, target::S;
    maxdim::Int=24, nsweeps::Int=6, cutoff::Float64=1e-13,
    backend::AbstractBackend=CPUBackend(), seed::Int=101
) where {S<:AbstractSector}
    phys = mpo_phys_spaces(mpo)
    T = typeof(mpo).parameters[2]
    mps = sym_random_mps(MersenneTwister(seed), T, phys, target; maxdim=min(maxdim, 16))
    cfg = DMRGConfig(;
        nsweeps=nsweeps,
        maxdims=fill(maxdim, nsweeps),
        cutoffs=fill(cutoff, nsweeps),
        krylov_dim=20,
        krylov_tol=1e-12,
        verbose=false,
    )
    stats = sym_dmrg_serial!(mps, mpo, cfg; backend=backend)
    E_dmrg = stats[end].energy
    E_exp = sym_mps_expectation(mps, mpo; backend=backend)
    return E_dmrg, E_exp
end

function _run_local_rsp_dmrg(
    mpo, target::S, P::Int;
    maxdim::Int=24, nsweeps::Int=6, cutoff::Float64=1e-13,
    backend::AbstractBackend=CPUBackend(), seed::Int=303
) where {S<:AbstractSector}
    hub = LocalMultiRankHub(P)
    comms = [LocalMultiRankComm(r - 1, P, hub) for r in 1:P]
    cfg = DMRGConfig(;
        nsweeps=nsweeps,
        maxdims=fill(maxdim, nsweeps),
        cutoffs=fill(cutoff, nsweeps),
        krylov_dim=20,
        krylov_tol=1e-12,
        v_reg=1e-12,
        verbose=false,
    )
    phys = mpo_phys_spaces(mpo)
    T = typeof(mpo).parameters[2]
    init_mps = sym_random_mps(MersenneTwister(seed), T, phys, target; maxdim=min(maxdim, 16))

    stats_arr = Vector{Vector{SweepStats}}(undef, P)
    mps_out = Ref{Any}(nothing)
    @sync for r in 1:P
        @async begin
            part = sym_init_realspace_partition(init_mps, mpo, comms[r]; backend=backend)
            stats_arr[r] = sym_dmrg_realspace_parallel!(part, cfg, comms[r]; backend=backend)
            g = sym_gather_mps(part, comms[r])
            r == 1 && (mps_out[] = g)
        end
    end
    E_rsp = stats_arr[1][end].energy
    E_exp = sym_mps_expectation(mps_out[], mpo; backend=backend)
    return E_rsp, E_exp
end

# ==============================================================================
# 1. Compact Wire Serialization Round-Trip (5 Trait Representatives)
# ==============================================================================

@testset "Wire Serialization Round-Trip (Float64 & ComplexF64)" begin
    cases = [
        ("Z3Sector",       SymSpace([Z3Sector(0) => 1, Z3Sector(1) => 2, Z3Sector(2) => 1])),
        ("FermionNumber",  SymSpace([FermionNumber(0) => 2, FermionNumber(1) => 2])),
        ("HubbardSU2",     SymSpace([HubbardSU2(0, 0) => 1, HubbardSU2(1, 1) => 1, HubbardSU2(2, 0) => 1])),
        ("SU3Sector",      SymSpace([SU3Sector(0, 0) => 1, SU3Sector(1, 0) => 1, SU3Sector(1, 1) => 1])),
        ("FibonacciAnyon", SymSpace([FibonacciAnyon(:I) => 2, FibonacciAnyon(:τ) => 2])),
    ]
    for (name, V) in cases
        S = typeof(V.sectors[1].first)
        for T in (Float64, ComplexF64)
            t1 = rand_sym_tensor(MersenneTwister(17), T, [V, V], [V])
            bytes = serialize_sym_tensor(t1)
            t2 = deserialize_sym_tensor(bytes, S, T)
            @test length(t1.blocks) == length(t2.blocks)
            @test sym_norm(t1 - t2) == 0.0
        end
    end
end

# ==============================================================================
# 2. Dense MPO Hermiticity & ED Ground-State Parity (Small L=4 Chains)
# ==============================================================================

@testset "Dense MPO Hermiticity & ED Parity (L=4)" begin
    dense_cases = [
        ("tfim_trivial",       build_tfim_trivial_mpo(4; J=1.0, h=0.7),       ed_tfim_ground_energy(4; J=1.0, h=0.7),               true),
        ("tfim_z2",            build_tfim_z2_mpo(4; J=1.0, h=0.7),            ed_tfim_ground_energy(4; J=1.0, h=0.7),               true),
        ("potts_d3",           build_potts_d3_mpo(4; J=1.0, h=0.8),           ed_potts3_ground_energy(4; J=1.0, h=0.8),             true),
        ("xxz_u1",             build_xxz_u1_mpo(4; Jxy=1.0, Delta=1.5),       ed_xxz_ground_energy(4; Jxy=1.0, Delta=1.5),          true),
        ("xxz_o2",             build_xxz_o2_mpo(4; Jxy=1.0, Delta=1.5),       ed_xxz_ground_energy(4; Jxy=1.0, Delta=1.5),          true),
        ("tv_fermion",         build_spinless_fermion_mpo(4; t=1.0, V=0.5),   NaN,                                                  false),
        ("hubbard_su2",        build_hubbard_su2_mpo(4; t=1.0, U=4.0),        NaN,                                                  false),
        ("heisenberg_s12",     build_heisenberg_su2_mpo(4; J=1.0, two_s=1),   ed_heisenberg_su2_ground_energy(4; J=1.0, two_s=1),   true),
        ("heisenberg_s1",      build_heisenberg_su2_mpo(4; J=1.0, two_s=2),   ed_heisenberg_su2_ground_energy(4; J=1.0, two_s=2),   true),
        ("su3_lai_sutherland", build_su3_lai_sutherland_mpo(4; J=1.0),        ed_su3_lai_sutherland_ground_energy(4; J=1.0),        true),
    ]
    for (label, mpo, E_ed, check_energy) in dense_cases
        @testset "$label" begin
            H = sym_mpo_to_dense(mpo)
            @test norm(H - H') < 1e-12
            if check_energy
                E_dense = eigvals(Hermitian(0.5 .* (H .+ H')))[1]
                @test abs(E_dense - E_ed) < 1e-12
            end
        end
    end

    # Verify ed_energy_for_model dispatch helper & cap behavior
    @test isapprox(ed_energy_for_model("tfim_z2", 6), ed_tfim_ground_energy(6); atol=1e-14)
    @test isapprox(ed_energy_for_model("heisenberg_su2", 6; two_s=2), ed_heisenberg_su2_ground_energy(6; two_s=2); atol=1e-14)
    @test ed_energy_for_model("potts_d3", 20) === nothing
end

# ==============================================================================
# 3. Serial 2-Site DMRG vs ED Across All 11 Models (+ Spin-1 Haldane)
# ==============================================================================

@testset "Serial 2-Site DMRG vs ED (All 11 Models + Spin-1 Haldane)" begin
    serial_models = [
        ("tfim_trivial (L=4)",       build_tfim_trivial_mpo(4; J=1.0, h=0.7),              TrivialSector(),                     ed_tfim_ground_energy(4; J=1.0, h=0.7),                  24, 6),
        ("tfim_z2 (L=6)",            build_tfim_z2_mpo(6; J=1.0, h=0.7),                   Z2Sector(0),                         ed_tfim_ground_energy(6; J=1.0, h=0.7),                  24, 6),
        ("potts_d3 (L=4)",           build_potts_d3_mpo(4; J=1.0, h=0.8),                  D3Sector(0, false),                  ed_potts3_ground_energy(4; J=1.0, h=0.8),                24, 6),
        ("xxz_u1 (L=6)",             build_xxz_u1_mpo(6; Jxy=1.0, Delta=1.5),              U1Sector(0),                         ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5),             24, 6),
        ("xxz_o2 (L=6)",             build_xxz_o2_mpo(6; Jxy=1.0, Delta=1.5),              xxz_o2_target_sector(6),             ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5),             24, 6),
        ("tv_fermion (L=6, N=3)",    build_spinless_fermion_mpo(6; t=1.0, V=0.5),          FermionNumber(3),                    ed_spinless_fermion_ground_energy(6, 3; t=1.0, V=0.5),   24, 6),
        ("hubbard_su2 (L=4)",        build_hubbard_su2_mpo(4; t=1.0, U=4.0),               HubbardSU2(4, 0),                    ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0),         32, 6),
        ("heisenberg S=1/2 (L=6)",   build_heisenberg_su2_mpo(6; J=1.0, two_s=1),          SU2Sector(0),                        ed_heisenberg_su2_ground_energy(6; J=1.0, two_s=1),      24, 6),
        ("heisenberg S=1 Haldane (L=6)", build_heisenberg_su2_mpo(6; J=1.0, two_s=2),      SU2Sector(0),                        ed_heisenberg_su2_ground_energy(6; J=1.0, two_s=2),      36, 7),
        ("su3_lai_sutherland (L=6)", build_su3_lai_sutherland_mpo(6; J=1.0),               su3_lai_sutherland_target_sector(6), ed_su3_lai_sutherland_ground_energy(6; J=1.0),           36, 8),
        ("fibonacci (L=6, I)",       build_fibonacci_golden_chain_mpo(6; J=1.0),           FibonacciAnyon(:I),                  ed_fibonacci_golden_chain_ground_energy(6, :I; J=1.0),   24, 6),
        ("ising (L=6, I)",           build_ising_anyon_chain_mpo(6; J=1.0),                IsingAnyon(:I),                      ed_ising_anyon_chain_ground_energy(6, :I; J=1.0),        24, 6),
    ]
    for (label, mpo, target, E_ed, chi, sweeps) in serial_models
        @testset "$label" begin
            E_dmrg, E_exp = _run_serial_dmrg(mpo, target; maxdim=chi, nsweeps=sweeps, backend=CPUBackend())
            @test abs(E_dmrg - E_ed) < DMRG_TOL
            @test abs(E_exp - E_ed) < DMRG_TOL
        end
    end
end

# ==============================================================================
# 4. Representative MockGPUBackend & ComplexF64 Serial DMRG Checks
# ==============================================================================

@testset "MockGPUBackend & ComplexF64 Serial DMRG" begin
    gpu = MockGPUBackend()
    gpu_cases = [
        ("heisenberg_su2 Float64 (MockGPU)", build_heisenberg_su2_mpo(6; J=1.0),                SU2Sector(0),                        ed_heisenberg_su2_ground_energy(6; J=1.0),             24, 6, gpu),
        ("hubbard_su2 Float64 (MockGPU)",    build_hubbard_su2_mpo(4; t=1.0, U=4.0),            HubbardSU2(4, 0),                    ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0),       32, 6, gpu),
        ("su3 ComplexF64 (MockGPU)",         build_su3_lai_sutherland_mpo(ComplexF64, 4; J=1.0), su3_lai_sutherland_target_sector(4), ed_su3_lai_sutherland_ground_energy(4; J=1.0),         24, 6, gpu),
        ("heisenberg ComplexF64 (MockGPU)",  build_heisenberg_su2_mpo(ComplexF64, 4; J=1.0),    SU2Sector(0),                        ed_heisenberg_su2_ground_energy(4; J=1.0),             24, 6, gpu),
        ("tv_fermion ComplexF64 (CPU)",      build_spinless_fermion_mpo(ComplexF64, 4; t=1.0, V=0.5), FermionNumber(2),              ed_spinless_fermion_ground_energy(4, 2; t=1.0, V=0.5), 24, 6, CPUBackend()),
        ("fibonacci ComplexF64 (L=6, τ)",    build_fibonacci_golden_chain_mpo(ComplexF64, 6; J=1.0), FibonacciAnyon(:τ),             ed_fibonacci_golden_chain_ground_energy(6, :τ; J=1.0), 24, 6, gpu),
    ]
    for (label, mpo, target, E_ed, chi, sweeps, be) in gpu_cases
        @testset "$label" begin
            E_dmrg, E_exp = _run_serial_dmrg(mpo, target; maxdim=chi, nsweeps=sweeps, backend=be, seed=202)
            @test abs(E_dmrg - E_ed) < DMRG_TOL
            @test abs(E_exp - E_ed) < DMRG_TOL
        end
    end
end

# ==============================================================================
# 5. Stoudenmire-White Real-Space Parallel DMRG (LocalMultiRankComm, P=2 & P=4)
# ==============================================================================

@testset "Stoudenmire-White RSP-DMRG (P=2 & P=4) vs ED" begin
    cpu = CPUBackend()
    gpu = MockGPUBackend()
    rsp_cases = [
        ("P=2 tfim_z2 (L=6)",      build_tfim_z2_mpo(6; J=1.0, h=0.7),             Z2Sector(0),                         2, 24, 5, cpu, ed_tfim_ground_energy(6; J=1.0, h=0.7)),
        ("P=2 potts_d3 (L=6)",     build_potts_d3_mpo(6; J=1.0, h=0.8),            D3Sector(0, false),                  2, 27, 6, cpu, ed_potts3_ground_energy(6; J=1.0, h=0.8)),
        ("P=2 xxz_o2 (L=6)",       build_xxz_o2_mpo(6; Jxy=1.0, Delta=1.5),        xxz_o2_target_sector(6),             2, 24, 5, gpu, ed_xxz_ground_energy(6; Jxy=1.0, Delta=1.5)),
        ("P=2 hubbard_su2 (L=4)",  build_hubbard_su2_mpo(4; t=1.0, U=4.0),         HubbardSU2(4, 0),                    2, 32, 6, gpu, ed_hubbard_ground_energy(4, 2, 2; t=1.0, U=4.0)),
        ("P=2 su3 (L=6)",          build_su3_lai_sutherland_mpo(6; J=1.0),         su3_lai_sutherland_target_sector(6), 2, 36, 6, gpu, ed_su3_lai_sutherland_ground_energy(6; J=1.0)),
        ("P=2 fibonacci (L=6)",    build_fibonacci_golden_chain_mpo(6; J=1.0),     FibonacciAnyon(:I),                  2, 24, 5, gpu, ed_fibonacci_golden_chain_ground_energy(6, :I; J=1.0)),
        ("P=4 tv_fermion (L=8)",   build_spinless_fermion_mpo(8; t=1.0, V=0.5),    FermionNumber(4),                    4, 24, 6, cpu, ed_spinless_fermion_ground_energy(8, 4; t=1.0, V=0.5)),
        ("P=4 heisenberg (L=8)",   build_heisenberg_su2_mpo(8; J=1.0, two_s=1),    SU2Sector(0),                        4, 32, 6, gpu, ed_heisenberg_su2_ground_energy(8; J=1.0, two_s=1)),
        ("P=4 fibonacci (L=8)",    build_fibonacci_golden_chain_mpo(8; J=1.0),     FibonacciAnyon(:I),                  4, 24, 6, gpu, ed_fibonacci_golden_chain_ground_energy(8, :I; J=1.0)),
    ]
    for (label, mpo, target, P, chi, sweeps, be, E_ed) in rsp_cases
        @testset "$label" begin
            E_rsp, E_exp = _run_local_rsp_dmrg(mpo, target, P; maxdim=chi, nsweeps=sweeps, backend=be)
            @test abs(E_rsp - E_ed) < DMRG_TOL
            @test abs(E_exp - E_ed) < DMRG_TOL
        end
    end
end
