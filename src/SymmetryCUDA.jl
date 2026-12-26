module SymmetryCUDA

using LinearAlgebra
using Printf
using Random

include("arena.jl")
include("backends.jl")
include("sector_interface.jl")
include("sectors/abelian_fermion.jl")
include("sectors/su2_so4.jl")
include("sectors/nonabelian_anyons.jl")
include("sectors/product.jl")
include("tensor.jl")
include("contraction.jl")
include("comm.jl")
include("dmrg.jl")
include("dmrg_parallel.jl")
include("models.jl")

# --- Arena & Backends ---
export DEFAULT_GPU_ALIGNMENT, effective_alignment, align_up, AlignedArena
export assert_physical_alignment, block_array, zero_block!, poison_nan!, arenas_overlap
export AbstractBackend, CPUBackend, MockGPUBackend, CUDABackend, detect_gpu_stack
export WeightedBlockGemm, ContractionPlan, color_waves

# --- Sector Interface & Concrete Sectors ---
export AbstractSector, FusionStyle, UniqueFusion, SimpleFusion, GenericFusion
export BraidingStyle, Bosonic, Fermionic, Anyonic
export fusion_style, braiding_style, has_dense_cg, symbol_eltype, fermion_parity
export sector_unit, sector_dual, sector_dim, sector_Nsymbol, sector_fusion
export sector_Fsymbol, sector_Rsymbol, sector_fs_phase, sector_twist
export sector_Asymbol, sector_Bsymbol, sector_z_metric, sector_cg_tensor
export default_Asymbol, default_Bsymbol
export SymSpace, sym_dual, sym_dim, sym_int_dim, sym_mult
export TrivialSector, ZNSector, Z2, Z3, Z4, Z2Sector, Z3Sector, Z4Sector
export U1Sector, FermionParity
export SU2Sector, su2_wigner6j, O2Sector, CU1Sector, DihedralSector, D3Sector, S3Sector, D4Sector
export SO4Sector, SU3Sector, FibonacciAnyon, IsingAnyon
export ProductSector, ⊠, deligne_product
export FermionNumber, FermionSpin, HubbardAbelian, HubbardSU2, HubbardSO4, Z2SU2

# --- Generic Tensor & Contraction Engine ---
export GenericFusionTree, all_sym_trees, sym_reachable_sectors, sym_tree_cg
export sym_swap_adjacent, sym_bend_right_cod_to_dom, sym_unbend_right_dom_to_cod
export sym_bend_left_cod_to_dom_2leg, sym_recouple_tree_pair
export SymBlockMeta, SymTensor, rand_sym_tensor, sym_block_tensor, sym_block_matrix
export sym_to_dense, sym_fermionic_permute_dense
export sym_norm, sym_dot, sym_copy, sym_scale!, sym_axpy!, sym_conj, sym_adjoint, sym_tr
export sym_permute_and_bend, sym_partial_trace, SymSVDResult, sym_svd
export sym_assert_non_aliasing, sym_plan_canonical_contraction, sym_plan_weighted_recoupled_contraction
export sym_verify_plan_contracts, sym_execute_plan!, sym_contract_canonical, sym_contract_general

# --- Communication, DMRG & Physics Models ---
export AbstractCommBackend, DMRGConfig, SweepStats
export SerialComm, LocalMultiRankHub, LocalMultiRankComm, MPICommBackend, make_mpi_comm
export comm_rank, comm_size, comm_barrier, comm_allreduce_min, comm_allreduce_max, comm_allreduce_sum
export comm_send_bytes!, comm_recv_bytes, serialize_sym_tensor, deserialize_sym_tensor
export comm_send_tensor!, comm_recv_tensor, partition_chain
export SymMPS, SymMPO, SymHeff2Site, SymRealSpacePartition
export sym_left_boundary_env, sym_right_boundary_env
export sym_update_left_env, sym_update_right_env, sym_apply_heff
export sym_mps_expectation, sym_lanczos_ground_state, sym_orthogonalize!, sym_random_mps
export sym_mpo_to_dense, sym_mps_to_dense
export sym_dmrg_two_site_step!, sym_dmrg_serial!
export sym_invert_singular_values, sym_init_realspace_partition
export sym_dmrg_realspace_parallel!, sym_gather_mps
export mpo_phys_space, mpo_phys_spaces, MODEL_REGISTRY
export build_tfim_trivial_mpo, build_tfim_z2_mpo, build_potts_d3_mpo
export build_xxz_u1_mpo, build_xxz_o2_mpo, xxz_o2_target_sector
export build_spinless_fermion_mpo, build_hubbard_su2_mpo, build_heisenberg_su2_mpo
export build_su3_lai_sutherland_mpo, su3_lai_sutherland_target_sector
export build_fibonacci_golden_chain_mpo, build_ising_anyon_chain_mpo

end # module SymmetryCUDA
