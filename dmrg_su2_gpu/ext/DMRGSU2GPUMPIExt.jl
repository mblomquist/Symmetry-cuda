module DMRGSU2GPUMPIExt

# MPI.jl package extension for DMRGSU2GPU.
#
# ==============================================================================
# RFC §4.5 CUDA-AWARE MPI STREAM-SAFETY CONTRACT (hpc_scaling_scout.md §2.4)
# ==============================================================================
# `MPI.jl`'s `CUDAExt` is completely stream-unaware: it passes raw `CuPtr{T}`
# directly to `MPI_Isend` / `MPI_Irecv` / `MPI_Allreduce` without synchronizing
# the producing CUDA stream. Therefore, EVERY MPI transfer involving device
# memory MUST strictly obey:
#   1. PRE-TRANSFER: Explicitly synchronize the producing CUDA stream / device
#      (`CUDA.synchronize(stream)` or `CUDA.synchronize()`) BEFORE any MPI send
#      or collective reads a `CuArray`.
#   2. REQUEST SAFETY: Always use `MPI.Request` (never `MPI.UnsafeRequest`) and
#      `GC.@preserve` send/recv buffers until completion so GC cannot collect or
#      `CUDA.unsafe_free!` cannot recycle in-flight buffers.
#   3. POST-TRANSFER: Always complete `MPI.Wait` / `MPI.Waitall` BEFORE any GPU
#      kernel consumes a received buffer or frees a sent buffer.

using DMRGSU2GPU
using MPI

const _SU2Tensor = DMRGSU2GPU.SU2Tensor
const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

function _loaded_cuda_module()
    return get(Base.loaded_modules, _CUDA_PKGID, nothing)
end

function _maybe_bind_cuda_device!(local_rank::Int)
    cuda_mod = _loaded_cuda_module()
    cuda_mod === nothing && return false
    if isdefined(cuda_mod, :functional) && Base.invokelatest(cuda_mod.functional)
        ndevs = Int(Base.invokelatest(cuda_mod.ndevices))
        if ndevs > 0
            Base.invokelatest(cuda_mod.device!, local_rank % ndevs)
            return true
        end
    end
    return false
end

function _maybe_sync_cuda!(stream=nothing)
    cuda_mod = _loaded_cuda_module()
    cuda_mod === nothing && return nothing
    if isdefined(cuda_mod, :functional) && Base.invokelatest(cuda_mod.functional)
        if stream === nothing
            Base.invokelatest(cuda_mod.synchronize)
        else
            Base.invokelatest(cuda_mod.synchronize, stream)
        end
    end
    return nothing
end

function _detect_mpi_cuda_aware()
    if isdefined(MPI, :has_cuda)
        try
            return Bool(MPI.has_cuda())
        catch
            return false
        end
    end
    return false
end

@inline function _validate_mpi_tag(tag::Int)
    tag >= 0 || throw(ArgumentError("MPI tag must be >= 0, got $tag"))
    return nothing
end

@inline _len_tag(tag::Int) = 2 * tag
@inline _pay_tag(tag::Int) = 2 * tag + 1

"""
    make_mpi_comm(; mpi_comm=MPI.COMM_WORLD, bind_cuda_device::Bool=true) -> MPICommBackend

Initialize MPI if needed, split a node-local shared-memory communicator via
`MPI.Comm_split_type(mpi_comm, MPI.COMM_TYPE_SHARED, rank)` to compute `local_rank`,
optionally bind 1-process-per-GPU via `CUDA.device!(local_rank % ndevs)` when `CUDA.jl`
is loaded and functional, and probe `MPI.has_cuda()` cleanly.
"""
function DMRGSU2GPU.make_mpi_comm(; mpi_comm=MPI.COMM_WORLD, bind_cuda_device::Bool=true)
    if !MPI.Initialized()
        MPI.Init()
    end
    rank = Int(MPI.Comm_rank(mpi_comm))
    nprocs = Int(MPI.Comm_size(mpi_comm))

    local_comm = MPI.Comm_split_type(mpi_comm, MPI.COMM_TYPE_SHARED, rank)
    local_rank = Int(MPI.Comm_rank(local_comm))
    MPI.free(local_comm)

    if bind_cuda_device
        _maybe_bind_cuda_device!(local_rank)
    end
    cuda_aware = _detect_mpi_cuda_aware()

    return DMRGSU2GPU.MPICommBackend(mpi_comm, rank, nprocs, local_rank, cuda_aware)
end

"""
    mpi_sendrecv_device_buffer!(comm::MPICommBackend, dest_rank::Int, send_tag::Int,
                                send_buf, src_rank::Int, recv_tag::Int, recv_buf;
                                stream=nothing)

Low-level CUDA-aware MPI point-to-point device buffer exchange enforcing the RFC §4.5
stream-safety contract:
1. Calls `CUDA.synchronize(stream)` (or `CUDA.synchronize()`) BEFORE `MPI.Isend`/`MPI.Irecv!`.
2. Uses `MPI.Request` + `GC.@preserve` across non-blocking transfers.
3. Completes `MPI.Waitall` BEFORE returning to GPU kernel consumption or buffer freeing.
"""
function mpi_sendrecv_device_buffer!(
    comm::DMRGSU2GPU.MPICommBackend,
    dest_rank::Int, send_tag::Int, send_buf,
    src_rank::Int, recv_tag::Int, recv_buf;
    stream=nothing
)
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")
    comm.cuda_aware || throw(ArgumentError("mpi_sendrecv_device_buffer! requires CUDA-aware MPI (comm.cuda_aware == true)"))

    # RFC §4.5 Step 1: Synchronize producing CUDA stream BEFORE passing device pointers to MPI.
    _maybe_sync_cuda!(stream)

    mpi_c = comm.comm_handle
    n_send = length(send_buf)
    n_recv = length(recv_buf)

    # RFC §4.5 Step 2 & 3: Use safe MPI.Request + GC.@preserve and Waitall before GPU reuse.
    GC.@preserve send_buf recv_buf begin
        reqs = MPI.Request[]
        if n_recv > 0
            push!(reqs, MPI.Irecv!(recv_buf, mpi_c; source=src_rank, tag=recv_tag))
        end
        if n_send > 0
            push!(reqs, MPI.Isend(send_buf, mpi_c; dest=dest_rank, tag=send_tag))
        end
        if !isempty(reqs)
            MPI.Waitall(reqs)
        end
    end
    return recv_buf
end

function DMRGSU2GPU.comm_send_tensor!(
    comm::DMRGSU2GPU.MPICommBackend, dest_rank::Int, tag::Int, t::_SU2Tensor{T}
) where {T<:Number}
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    _validate_mpi_tag(tag)
    if comm.cuda_aware
        # Enforce RFC §4.5 stream sync before host/device MPI send when CUDA is active.
        _maybe_sync_cuda!()
    end

    buf = DMRGSU2GPU.serialize_su2_tensor(t)
    nbytes = Int64(length(buf))
    len_ref = Ref{Int64}(nbytes)
    mpi_c = comm.comm_handle

    GC.@preserve len_ref buf begin
        MPI.Send(len_ref, mpi_c; dest=dest_rank, tag=_len_tag(tag))
        if nbytes > 0
            MPI.Send(buf, mpi_c; dest=dest_rank, tag=_pay_tag(tag))
        end
    end
    return Int(nbytes)
end

function DMRGSU2GPU.comm_recv_tensor(
    comm::DMRGSU2GPU.MPICommBackend, src_rank::Int, tag::Int, ::Type{T}
) where {T<:Number}
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")
    _validate_mpi_tag(tag)

    len_ref = Ref{Int64}(0)
    mpi_c = comm.comm_handle
    MPI.Recv!(len_ref, mpi_c; source=src_rank, tag=_len_tag(tag))
    nbytes = Int(len_ref[])
    nbytes >= 0 || throw(ArgumentError("Received negative SU2Tensor wire length $nbytes from rank $src_rank"))

    buf = Vector{UInt8}(undef, nbytes)
    if nbytes > 0
        GC.@preserve buf begin
            MPI.Recv!(buf, mpi_c; source=src_rank, tag=_pay_tag(tag))
        end
    end
    return DMRGSU2GPU.deserialize_su2_tensor(buf, T)
end

function DMRGSU2GPU.comm_sendrecv_tensor(
    comm::DMRGSU2GPU.MPICommBackend,
    dest_rank::Int, send_tag::Int, send_t::_SU2Tensor{T},
    src_rank::Int, recv_tag::Int
) where {T<:Number}
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")
    _validate_mpi_tag(send_tag)
    _validate_mpi_tag(recv_tag)

    if comm.cuda_aware
        # RFC §4.5: Synchronize CUDA before MPI transfer.
        _maybe_sync_cuda!()
    end

    send_buf = DMRGSU2GPU.serialize_su2_tensor(send_t)
    send_len = Ref{Int64}(Int64(length(send_buf)))
    recv_len = Ref{Int64}(0)
    mpi_c = comm.comm_handle

    # Phase 1: Deadlock-free simultaneous exchange of variable wire lengths.
    GC.@preserve send_len recv_len begin
        reqs1 = MPI.Request[
            MPI.Irecv!(recv_len, mpi_c; source=src_rank, tag=_len_tag(recv_tag)),
            MPI.Isend(send_len, mpi_c; dest=dest_rank, tag=_len_tag(send_tag)),
        ]
        MPI.Waitall(reqs1)
    end

    n_send = Int(send_len[])
    n_recv = Int(recv_len[])
    n_recv >= 0 || throw(ArgumentError("Received negative SU2Tensor wire length $n_recv from rank $src_rank"))

    # Phase 2: Deadlock-free simultaneous exchange of exact-length payload buffers.
    recv_buf = Vector{UInt8}(undef, n_recv)
    GC.@preserve send_buf recv_buf begin
        reqs2 = MPI.Request[]
        if n_recv > 0
            push!(reqs2, MPI.Irecv!(recv_buf, mpi_c; source=src_rank, tag=_pay_tag(recv_tag)))
        end
        if n_send > 0
            push!(reqs2, MPI.Isend(send_buf, mpi_c; dest=dest_rank, tag=_pay_tag(send_tag)))
        end
        if !isempty(reqs2)
            MPI.Waitall(reqs2)
        end
    end

    return (DMRGSU2GPU.deserialize_su2_tensor(recv_buf, T), n_send)
end

function DMRGSU2GPU.comm_allreduce_min(comm::DMRGSU2GPU.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, min, comm.comm_handle))
end

function DMRGSU2GPU.comm_allreduce_max(comm::DMRGSU2GPU.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, max, comm.comm_handle))
end

function DMRGSU2GPU.comm_allreduce_sum(comm::DMRGSU2GPU.MPICommBackend, val::Int)::Int
    return Int(MPI.Allreduce(val, +, comm.comm_handle))
end

function DMRGSU2GPU.comm_allreduce_sum(comm::DMRGSU2GPU.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, +, comm.comm_handle))
end

function DMRGSU2GPU.comm_barrier(comm::DMRGSU2GPU.MPICommBackend)
    if comm.cuda_aware
        _maybe_sync_cuda!()
    end
    MPI.Barrier(comm.comm_handle)
    return nothing
end

function DMRGSU2GPU.comm_broadcast_tensor(
    comm::DMRGSU2GPU.MPICommBackend, root::Int, t::Union{Nothing, _SU2Tensor{T}}, ::Type{T}
) where {T<:Number}
    DMRGSU2GPU._check_rank(comm, root, "root")
    if comm.cuda_aware
        _maybe_sync_cuda!()
    end

    mpi_c = comm.comm_handle
    len_ref = Ref{Int64}(0)
    buf = UInt8[]
    if comm.rank == root
        t === nothing && throw(ArgumentError("Root rank $root must supply a non-nothing SU2Tensor{$T} to comm_broadcast_tensor"))
        buf = DMRGSU2GPU.serialize_su2_tensor(t)
        len_ref[] = Int64(length(buf))
    end

    MPI.Bcast!(len_ref, mpi_c; root=root)
    nbytes = Int(len_ref[])
    nbytes >= 0 || throw(ArgumentError("Broadcast received negative SU2Tensor wire length $nbytes from root $root"))

    if comm.rank != root
        resize!(buf, nbytes)
    end
    if nbytes > 0
        GC.@preserve buf begin
            MPI.Bcast!(buf, mpi_c; root=root)
        end
    end
    return DMRGSU2GPU.deserialize_su2_tensor(buf, T)
end

end # module DMRGSU2GPUMPIExt
