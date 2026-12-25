module PoCSU2GPU

using LinearAlgebra
using Printf
using Random

export SU2Irrep, irrep_from_spin, dim, dual, unit, fs_phase, twist, is_allowed, fusion_product
export cg_coeff, wigner6j, fsymbol, rsymbol, asymbol, bsymbol, z_metric, fusion_tensor
export DEFAULT_GPU_ALIGNMENT, effective_alignment, align_up, AlignedArena
export assert_physical_alignment, block_array, zero_block!, poison_nan!, arenas_overlap
export SU2Space, multiplicity, sector_dense_range, FusionTree, all_fusion_trees, reachable_sectors
export tree_cg, swap_tree_adjacent, bend_right_cod_to_dom, unbend_right_dom_to_cod, bend_left_cod_to_dom_2leg
export recouple_tree_pair, BlockMeta, SU2Tensor, ncod, ndom, rank, nblocks
export rand_su2_tensor, block_matrix, block_tensor, logical_bytes, physical_bytes
export to_dense, permute_and_bend, partial_trace, SU2SVDResult, su2_svd
export AbstractSU2Backend, CPUBackend, MockGPUBackend, CUDABackend, detect_gpu_stack
export WeightedBlockGemm, ContractionPlan, color_waves, assert_non_aliasing
export plan_canonical_contraction, plan_weighted_recoupled_contraction
export contract_general, contract_canonical, verify_plan_contracts, execute_plan!

abstract type AbstractSU2Backend end

include("su2_algebra.jl")
include("arena.jl")
include("su2_tensor.jl")
include("contraction.jl")
include("backends.jl")

end # module PoCSU2GPU
