# symmetries_gpu — multi-symmetry layer (WORK IN PROGRESS, UNVERIFIED)

Status (honest):
- sector_interface.jl: generic sector interface (hand-written, loads).
- abelian_fermion_sectors.jl, nonabelian_sectors.jl, product_sector.jl, sym_tensor.jl,
  sym_contraction.jl, generic_dmrg.jl: drafted by build subagents; the package
  precompiles (`using SymmetriesGPU`) but NONE of it has been run against
  exact diagonalization, pentagon/hexagon, or CG-orthogonality checks yet.
- Missing: physics_models.jl (TFIM, Potts, XXZ, t-V, Hubbard, SU(3), Fibonacci),
  scripts/verify_symmetries.jl, MPI runner, GPU verification.
- Treat all symmetry classes beyond SU(2) (which is verified in ../dmrg_su2_gpu) as unvalidated.
See ../agent_reports/all_symmetries_audit.md for the upstream audit and plan.
