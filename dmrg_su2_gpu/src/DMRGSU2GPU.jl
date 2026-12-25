module DMRGSU2GPU

using LinearAlgebra
using Printf
using Random
using PoCSU2GPU

# Re-export core PoCSU2GPU types/backends needed by DMRG callers
export SU2Irrep, irrep_from_spin, dim, dual, unit, fs_phase, twist
export SU2Space, FusionTree, BlockMeta, SU2Tensor, ncod, ndom, nblocks
export to_dense, permute_and_bend, su2_svd
export AbstractSU2Backend, CPUBackend, MockGPUBackend, CUDABackend, detect_gpu_stack

# Shared DMRG types (types.jl)
export AbstractCommBackend, DMRGConfig, SweepStats, SU2MPS, SU2MPO, Heff2Site, RealSpacePartition

# SU(2) MPS/MPO & environments (mps_mpo.jl)
export su2_copy, su2_scale!, su2_axpy!
export su2_heisenberg_mpo, dense_heisenberg_hamiltonian, mpo_to_dense, mps_to_dense
export random_su2_mps, left_boundary_env, right_boundary_env
export update_left_env, update_right_env, mps_expectation, orthogonalize!

# Effective Hamiltonian & Lanczos eigensolver (eigensolver.jl)
export apply_heff, lanczos_ground_state

# Communication backends & compact SU(2) wire serialization (comm.jl + MPI/NCCL extensions)
export serialize_su2_metadata, deserialize_su2_metadata, serialize_su2_tensor, deserialize_su2_tensor
export comm_rank, comm_size, comm_send_tensor!, comm_recv_tensor, comm_sendrecv_tensor
export comm_allreduce_min, comm_allreduce_max, comm_allreduce_sum, comm_barrier, comm_broadcast_tensor
export make_mpi_comm, make_nccl_comm, destroy_comm!
export SerialComm, LocalMultiRankHub, LocalMultiRankComm, run_local_multirank
export MPICommBackend, NCCLCommBackend

# GPU execution context, Krylov plan caching & 3-tier dispatch (gpu_dmrg_engine.jl + CUDA extension)
export SectorDispatchStats, classify_gemm_tier, PermuteBlockAction, PermutePlan
export CachedContractionEntry, DMRGExecutionContext, dmrg_contract, dmrg_svd
export reset_stats!, clear_plan_cache!, format_stats
export AbstractDeviceSU2Tensor, to_gpu, to_cpu, cu_su2_norm, cu_su2_dot, cu_su2_axpy!, cu_su2_scale!

# Serial & Stoudenmire-White real-space parallel DMRG (dmrg_serial.jl, dmrg_realspace_parallel.jl)
export dmrg_two_site_step!, dmrg_serial!
export partition_chain, invert_singular_values, init_realspace_partition
export dmrg_realspace_parallel!, gather_mps

include("types.jl")
include("mps_mpo.jl")
include("eigensolver.jl")
include("comm.jl")
include("gpu_dmrg_engine.jl")
include("dmrg_serial.jl")
include("dmrg_realspace_parallel.jl")

end # module DMRGSU2GPU
