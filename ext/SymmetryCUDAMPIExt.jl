module SymmetryCUDAMPIExt

# MPI.jl package extension for SymmetryCUDA.
# Implements byte-level point-to-point transport (2-message length + payload protocol)
# and scalar collectives on `SymmetryCUDA.MPICommBackend`.

using MPI
using SymmetryCUDA

const _CUDA_PKGID = Base.PkgId(Base.UUID("052768ef-5323-5732-b1bb-66c8b64840ba"), "CUDA")

function _maybe_bind_cuda_device!(local_rank::Int)
    cuda_mod = get(Base.loaded_modules, _CUDA_PKGID, nothing)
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

SymmetryCUDA._make_mpi_comm(::Nothing, bind_cuda_device::Bool) =
    SymmetryCUDA._make_mpi_comm(MPI.COMM_WORLD, bind_cuda_device)

function SymmetryCUDA._make_mpi_comm(mpi_comm::MPI.Comm, bind_cuda_device::Bool)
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

    return SymmetryCUDA.MPICommBackend(mpi_comm, rank, nprocs, local_rank, cuda_aware)
end

SymmetryCUDA.comm_rank(c::SymmetryCUDA.MPICommBackend) = c.rank
SymmetryCUDA.comm_size(c::SymmetryCUDA.MPICommBackend) = c.nprocs

function SymmetryCUDA.comm_barrier(comm::SymmetryCUDA.MPICommBackend)
    MPI.Barrier(comm.comm_handle)
    return nothing
end

function SymmetryCUDA.comm_allreduce_min(comm::SymmetryCUDA.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, min, comm.comm_handle))
end

function SymmetryCUDA.comm_allreduce_max(comm::SymmetryCUDA.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, max, comm.comm_handle))
end

function SymmetryCUDA.comm_allreduce_sum(comm::SymmetryCUDA.MPICommBackend, val::Int)::Int
    return Int(MPI.Allreduce(val, +, comm.comm_handle))
end

function SymmetryCUDA.comm_allreduce_sum(comm::SymmetryCUDA.MPICommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, +, comm.comm_handle))
end

function SymmetryCUDA.comm_send_bytes!(
    comm::SymmetryCUDA.MPICommBackend, dest_rank::Int, tag::Int, buf::Vector{UInt8}
)
    SymmetryCUDA._check_rank(comm, dest_rank, "dest_rank")
    _validate_mpi_tag(tag)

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

function SymmetryCUDA.comm_recv_bytes(
    comm::SymmetryCUDA.MPICommBackend, src_rank::Int, tag::Int
)
    SymmetryCUDA._check_rank(comm, src_rank, "src_rank")
    _validate_mpi_tag(tag)

    len_ref = Ref{Int64}(0)
    mpi_c = comm.comm_handle
    MPI.Recv!(len_ref, mpi_c; source=src_rank, tag=_len_tag(tag))
    nbytes = Int(len_ref[])
    nbytes >= 0 || throw(ArgumentError("Received negative wire byte length $nbytes from rank $src_rank"))

    buf = Vector{UInt8}(undef, nbytes)
    if nbytes > 0
        GC.@preserve buf begin
            MPI.Recv!(buf, mpi_c; source=src_rank, tag=_pay_tag(tag))
        end
    end
    return buf
end

end # module SymmetryCUDAMPIExt
