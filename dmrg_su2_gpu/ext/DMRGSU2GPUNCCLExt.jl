# IMPLEMENTED AS MULTI-GPU NVIDIA ADAPTER — UNVERIFIED ON MULTI-GPU HARDWARE
# (requires >=2 NVIDIA GPUs + NCCL_jll or system libnccl)
#
# Multi-GPU NVIDIA NCCL.jl + MPI.jl package extension for DMRGSU2GPU.
#
# Strictly obeys ALL FFI, memory-ownership, and stream-ordering guardrails from
# `agent_reports/hpc_scaling_scout.md` (§1.2, §1.4, §2.1, §2.2, §2.4):
# - 1-process-per-GPU via `MPI.Comm_split_type(..., MPI.COMM_TYPE_SHARED)` + `CUDA.device!(local_rank)`.
# - Every entry point explicitly binds `CUDA.device!(comm.local_rank)` (Julia tasks do not inherit device state).
# - Explicit dual `CUDA.CuStream()` objects (`s_comp`, `s_comm`) — NEVER `per_thread_stream()`.
# - `NCCL.UniqueID()` created ONLY on rank 0 (never on non-root ranks) and broadcast via `MPI.Bcast!`.
# - Device buffer assertions (`CUDA.device(buf) == CUDA.device()`) + `GC.@preserve` around NCCL calls.
# - Zero-byte transfers skipped cleanly; no yielding and NO `CUDA.unsafe_free!` inside `NCCL.group()`.
# - `CuEvent` GPU-side stream handoff (`ev = CUDA.CuEvent(); CUDA.record(ev, s_comm); CUDA.wait(ev, s_comp)`).
# - Temporary device buffers freed via `CUDA.unsafe_free!` ONLY AFTER `NCCL.group` exits AND `CUDA.synchronize(s_comm)`.
# - Explicit `destroy_comm!(comm)` calling `NCCL.destroy` (or `NCCL.abort` on error paths) because
#   `NCCL.Communicator` is NOT GC-finalized.

module DMRGSU2GPUNCCLExt

using DMRGSU2GPU
using CUDA
using MPI
using NCCL

const _SU2Tensor = DMRGSU2GPU.SU2Tensor

@inline function _validate_mpi_tag(tag::Int)
    tag >= 0 || throw(ArgumentError("Tag must be >= 0, got $tag"))
    return nothing
end

@inline _meta_len_tag(tag::Int) = 2 * tag
@inline _meta_pay_tag(tag::Int) = 2 * tag + 1

function _ensure_nccl_ready!(comm::DMRGSU2GPU.NCCLCommBackend)
    comm.nccl_comm === nothing &&
        throw(InvalidStateException("NCCLCommBackend has already been destroyed via destroy_comm!", :closed))
    # Tasks do not inherit parent CUDA.device! state; bind explicitly on every entry.
    CUDA.device!(comm.local_rank)
    if isdefined(CUDA, :per_thread_stream)
        pts = CUDA.per_thread_stream()
        (comm.s_comm !== pts && comm.s_comp !== pts) ||
            throw(ArgumentError("NCCLCommBackend must never use CUDA.per_thread_stream()"))
    end
    return nothing
end

@inline function _assert_device_buf(buf::CUDA.CuArray, label::AbstractString)
    CUDA.device(buf) == CUDA.device() ||
        throw(ArgumentError("Device mismatch for $label: buffer resides on $(CUDA.device(buf)), active device is $(CUDA.device())"))
    return nothing
end

function _bootstrap_nccl_comm(mpi_comm::MPI.Comm, nprocs::Int, rank::Int, local_rank::Int)
    # Create NCCL.UniqueID() ONLY on rank 0 (creating an ID spawns a bootstrap listener),
    # broadcast raw bytes via MPI.Bcast!, and initialize NCCL.Communicator on all ranks.
    uid_len_ref = Ref{Int64}(0)
    uid_bytes = UInt8[]
    if rank == 0
        uid0 = NCCL.UniqueID()
        uid_bytes = Vector{UInt8}(uid0)
        uid_len_ref[] = Int64(length(uid_bytes))
    end
    MPI.Bcast!(uid_len_ref, mpi_comm; root=0)
    uid_len = Int(uid_len_ref[])
    if rank != 0
        resize!(uid_bytes, uid_len)
    end
    MPI.Bcast!(uid_bytes, mpi_comm; root=0)
    uid = NCCL.UniqueID(uid_bytes)

    # Support NCCL.jl >= 0.3 positional `(nranks, rank, uid; device=...)` and legacy `unique_id=uid`.
    if hasmethod(NCCL.Communicator, Tuple{Int, Int, NCCL.UniqueID})
        return NCCL.Communicator(nprocs, rank, uid; device=local_rank)
    else
        return NCCL.Communicator(nprocs, rank; unique_id=uid)
    end
end

"""
    make_nccl_comm(; mpi_comm=MPI.COMM_WORLD) -> NCCLCommBackend

Construct a 1-process-per-GPU `NCCLCommBackend`:
1. Initializes MPI if needed and computes node-local rank via `MPI.Comm_split_type(..., MPI.COMM_TYPE_SHARED)`.
2. Binds `CUDA.device!(local_rank)` (requiring `local_rank < CUDA.ndevices()`).
3. Bootstraps `NCCL.UniqueID()` on rank 0, broadcasts via `MPI.Bcast!`, and creates `NCCL.Communicator`.
4. Allocates dedicated dual explicit streams `s_comp = CUDA.CuStream()` and `s_comm = CUDA.CuStream()`.

Caller MUST release the communicator via `destroy_comm!(comm)` when finished.
"""
function DMRGSU2GPU.make_nccl_comm(; mpi_comm=MPI.COMM_WORLD)
    if !MPI.Initialized()
        MPI.Init()
    end
    CUDA.functional() || error("make_nccl_comm requires a functional CUDA GPU stack")

    rank = Int(MPI.Comm_rank(mpi_comm))
    nprocs = Int(MPI.Comm_size(mpi_comm))

    local_comm = MPI.Comm_split_type(mpi_comm, MPI.COMM_TYPE_SHARED, rank)
    local_rank = Int(MPI.Comm_rank(local_comm))
    MPI.free(local_comm)

    ndevs = Int(CUDA.ndevices())
    local_rank < ndevs || throw(ArgumentError(
        "NCCL 1-process-per-GPU requires at least $(local_rank + 1) NVIDIA GPUs on this node, found $ndevs"
    ))
    CUDA.device!(local_rank)

    nccl_comm = _bootstrap_nccl_comm(mpi_comm, nprocs, rank, local_rank)

    # Explicit per-communicator streams (never per_thread_stream()).
    s_comp = CUDA.CuStream()
    s_comm = CUDA.CuStream()

    return DMRGSU2GPU.NCCLCommBackend(mpi_comm, nccl_comm, rank, nprocs, local_rank, s_comp, s_comm)
end

"""
    destroy_comm!(comm::NCCLCommBackend; abort::Bool=false)

Explicitly destroy (or abort on error paths) the underlying `NCCL.Communicator`.
Required because `NCCL.jl` communicators are NOT GC-finalized. Safe to call multiple times.
"""
function DMRGSU2GPU.destroy_comm!(comm::DMRGSU2GPU.NCCLCommBackend; abort::Bool=false)
    comm.nccl_comm === nothing && return nothing
    CUDA.device!(comm.local_rank)
    nc = comm.nccl_comm
    comm.nccl_comm = nothing
    if abort
        NCCL.abort(nc)
    else
        CUDA.synchronize(comm.s_comm)
        CUDA.synchronize(comm.s_comp)
        NCCL.destroy(nc)
    end
    return nothing
end

"""
    with_nccl_comm(fn; mpi_comm=MPI.COMM_WORLD)

Scoped constructor that guarantees `destroy_comm!(comm)` on normal exit and
`destroy_comm!(comm; abort=true)` if `fn` throws.
"""
function with_nccl_comm(fn; mpi_comm=MPI.COMM_WORLD)
    comm = DMRGSU2GPU.make_nccl_comm(; mpi_comm=mpi_comm)
    try
        return fn(comm)
    catch
        DMRGSU2GPU.destroy_comm!(comm; abort=true)
        rethrow()
    finally
        DMRGSU2GPU.destroy_comm!(comm; abort=false)
    end
end

"""
    nccl_sendrecv_device_arena!(comm::NCCLCommBackend,
                                dest_rank::Int, d_send::Union{Nothing, CUDA.CuVector{UInt8}},
                                src_rank::Int,  d_recv::Union{Nothing, CUDA.CuVector{UInt8}})

Zero-D2H device-resident arena exchange on `comm.s_comm` inside `NCCL.group() do ... end`
with GPU-side `CuEvent` stream handoff between `comm.s_comp` and `comm.s_comm`.
Skips zero-byte transfers cleanly and never calls `unsafe_free!` inside the group.
"""
function nccl_sendrecv_device_arena!(
    comm::DMRGSU2GPU.NCCLCommBackend,
    dest_rank::Int, d_send::Union{Nothing, CUDA.CuVector{UInt8}},
    src_rank::Int,  d_recv::Union{Nothing, CUDA.CuVector{UInt8}}
)
    _ensure_nccl_ready!(comm)
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")

    send_nbytes = d_send === nothing ? 0 : length(d_send)
    recv_nbytes = d_recv === nothing ? 0 : length(d_recv)
    (send_nbytes == 0 && recv_nbytes == 0) && return d_recv

    send_nbytes > 0 && _assert_device_buf(d_send, "d_send")
    recv_nbytes > 0 && _assert_device_buf(d_recv, "d_recv")

    # Order s_comm after prior s_comp work via GPU-side CuEvent (no host stall).
    ev_pre = CUDA.CuEvent()
    CUDA.record(ev_pre, comm.s_comp)
    CUDA.wait(ev_pre, comm.s_comm)

    GC.@preserve d_send d_recv begin
        NCCL.group() do
            if send_nbytes > 0
                NCCL.Send(d_send, comm.nccl_comm; dest=dest_rank, stream=comm.s_comm)
            end
            if recv_nbytes > 0
                NCCL.Recv!(d_recv, comm.nccl_comm; source=src_rank, stream=comm.s_comm)
            end
        end
    end

    # GPU-side CuEvent handoff so subsequent s_comp kernels observe completed recv.
    ev_post = CUDA.CuEvent()
    CUDA.record(ev_post, comm.s_comm)
    CUDA.wait(ev_post, comm.s_comp)

    return d_recv
end

function DMRGSU2GPU.comm_send_tensor!(
    comm::DMRGSU2GPU.NCCLCommBackend, dest_rank::Int, tag::Int, t::_SU2Tensor{T}
) where {T<:Number}
    _ensure_nccl_ready!(comm)
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    _validate_mpi_tag(tag)

    # Phase 1: Send compact SU(2) structural metadata over MPI control plane.
    meta = DMRGSU2GPU.serialize_su2_metadata(t)
    meta_len_ref = Ref{Int64}(Int64(length(meta)))
    mpi_c = comm.mpi_comm
    GC.@preserve meta_len_ref meta begin
        MPI.Send(meta_len_ref, mpi_c; dest=dest_rank, tag=_meta_len_tag(tag))
        MPI.Send(meta, mpi_c; dest=dest_rank, tag=_meta_pay_tag(tag))
    end

    # Phase 2: Send flat aligned arena bytes over NCCL on s_comm (skip if 0 bytes).
    send_nbytes = sizeof(t.arena)
    if send_nbytes > 0
        d_send = CUDA.CuVector{UInt8}(undef, send_nbytes)
        try
            _assert_device_buf(d_send, "d_send")
            copyto!(d_send, t.arena.bytes)
            ev_pre = CUDA.CuEvent()
            CUDA.record(ev_pre, comm.s_comp)
            CUDA.wait(ev_pre, comm.s_comm)

            GC.@preserve d_send begin
                NCCL.Send(d_send, comm.nccl_comm; dest=dest_rank, stream=comm.s_comm)
            end

            ev_post = CUDA.CuEvent()
            CUDA.record(ev_post, comm.s_comm)
            CUDA.wait(ev_post, comm.s_comp)
            CUDA.synchronize(comm.s_comm)
        finally
            # Only free AFTER s_comm synchronization completes.
            CUDA.unsafe_free!(d_send)
        end
    end

    return length(meta) + send_nbytes
end

function DMRGSU2GPU.comm_recv_tensor(
    comm::DMRGSU2GPU.NCCLCommBackend, src_rank::Int, tag::Int, ::Type{T}
) where {T<:Number}
    _ensure_nccl_ready!(comm)
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")
    _validate_mpi_tag(tag)

    # Phase 1: Receive compact SU(2) structural metadata over MPI control plane.
    meta_len_ref = Ref{Int64}(0)
    mpi_c = comm.mpi_comm
    MPI.Recv!(meta_len_ref, mpi_c; source=src_rank, tag=_meta_len_tag(tag))
    meta_len = Int(meta_len_ref[])
    meta_len > 0 || throw(ArgumentError("Invalid SU2 metadata length $meta_len from rank $src_rank"))
    meta = Vector{UInt8}(undef, meta_len)
    GC.@preserve meta begin
        MPI.Recv!(meta, mpi_c; source=src_rank, tag=_meta_pay_tag(tag))
    end

    cod, dom, req_align, recv_nbytes, _ = DMRGSU2GPU.deserialize_su2_metadata(meta, T)
    recv_t = _SU2Tensor{T}(cod, dom; req_align=req_align, zero_init=false)
    sizeof(recv_t.arena) == recv_nbytes ||
        throw(ArgumentError("Reconstructed SU2Tensor arena size ($(sizeof(recv_t.arena)) B) != metadata ($recv_nbytes B)"))

    # Phase 2: Receive flat aligned arena bytes over NCCL on s_comm (skip if 0 bytes).
    if recv_nbytes > 0
        d_recv = CUDA.CuVector{UInt8}(undef, recv_nbytes)
        try
            _assert_device_buf(d_recv, "d_recv")
            GC.@preserve d_recv begin
                NCCL.Recv!(d_recv, comm.nccl_comm; source=src_rank, stream=comm.s_comm)
            end
            ev_post = CUDA.CuEvent()
            CUDA.record(ev_post, comm.s_comm)
            CUDA.wait(ev_post, comm.s_comp)
            CUDA.synchronize(comm.s_comm)
            copyto!(recv_t.arena.bytes, d_recv)
        finally
            CUDA.unsafe_free!(d_recv)
        end
    end

    return recv_t
end

function DMRGSU2GPU.comm_sendrecv_tensor(
    comm::DMRGSU2GPU.NCCLCommBackend,
    dest_rank::Int, send_tag::Int, send_t::_SU2Tensor{T},
    src_rank::Int, recv_tag::Int
) where {T<:Number}
    _ensure_nccl_ready!(comm)
    DMRGSU2GPU._check_rank(comm, dest_rank, "dest_rank")
    DMRGSU2GPU._check_rank(comm, src_rank, "src_rank")
    _validate_mpi_tag(send_tag)
    _validate_mpi_tag(recv_tag)

    # Phase 1: Exchange compact SU(2) metadata over MPI (tiny control bytes, deadlock-free).
    send_meta = DMRGSU2GPU.serialize_su2_metadata(send_t)
    send_meta_len = Ref{Int64}(Int64(length(send_meta)))
    recv_meta_len = Ref{Int64}(0)
    mpi_c = comm.mpi_comm

    GC.@preserve send_meta_len recv_meta_len begin
        reqs1 = MPI.Request[
            MPI.Irecv!(recv_meta_len, mpi_c; source=src_rank, tag=_meta_len_tag(recv_tag)),
            MPI.Isend(send_meta_len, mpi_c; dest=dest_rank, tag=_meta_len_tag(send_tag)),
        ]
        MPI.Waitall(reqs1)
    end

    n_recv_meta = Int(recv_meta_len[])
    n_recv_meta > 0 || throw(ArgumentError("Invalid SU2 metadata length $n_recv_meta from rank $src_rank"))
    recv_meta = Vector{UInt8}(undef, n_recv_meta)

    GC.@preserve send_meta recv_meta begin
        reqs2 = MPI.Request[
            MPI.Irecv!(recv_meta, mpi_c; source=src_rank, tag=_meta_pay_tag(recv_tag)),
            MPI.Isend(send_meta, mpi_c; dest=dest_rank, tag=_meta_pay_tag(send_tag)),
        ]
        MPI.Waitall(reqs2)
    end

    cod, dom, req_align, recv_nbytes, _ = DMRGSU2GPU.deserialize_su2_metadata(recv_meta, T)
    recv_t = _SU2Tensor{T}(cod, dom; req_align=req_align, zero_init=false)
    sizeof(recv_t.arena) == recv_nbytes ||
        throw(ArgumentError("Reconstructed SU2Tensor arena size ($(sizeof(recv_t.arena)) B) != metadata ($recv_nbytes B)"))

    # Phase 2: Exchange GPU arena payloads inside NCCL.group() on s_comm with CuEvent handoff.
    send_nbytes = sizeof(send_t.arena)
    if send_nbytes > 0 || recv_nbytes > 0
        d_send = send_nbytes > 0 ? CUDA.CuVector{UInt8}(undef, send_nbytes) : nothing
        d_recv = recv_nbytes > 0 ? CUDA.CuVector{UInt8}(undef, recv_nbytes) : nothing
        try
            if d_send !== nothing
                _assert_device_buf(d_send, "d_send")
                copyto!(d_send, send_t.arena.bytes)
            end
            if d_recv !== nothing
                _assert_device_buf(d_recv, "d_recv")
            end

            # Deadlock-free grouped Send/Recv! + CuEvent handoff to s_comp.
            # NEVER frees buffers inside NCCL.group().
            nccl_sendrecv_device_arena!(comm, dest_rank, d_send, src_rank, d_recv)

            # Synchronize s_comm before D2H copy and before freeing temporary staging buffers.
            CUDA.synchronize(comm.s_comm)
            if d_recv !== nothing
                copyto!(recv_t.arena.bytes, d_recv)
            end
        finally
            # Safe post-group, post-sync release (never inside NCCL.group()).
            CUDA.synchronize(comm.s_comm)
            d_send !== nothing && CUDA.unsafe_free!(d_send)
            d_recv !== nothing && CUDA.unsafe_free!(d_recv)
        end
    end

    return (recv_t, length(send_meta) + send_nbytes)
end

function DMRGSU2GPU.comm_allreduce_min(comm::DMRGSU2GPU.NCCLCommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, min, comm.mpi_comm))
end

function DMRGSU2GPU.comm_allreduce_max(comm::DMRGSU2GPU.NCCLCommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, max, comm.mpi_comm))
end

function DMRGSU2GPU.comm_allreduce_sum(comm::DMRGSU2GPU.NCCLCommBackend, val::Int)::Int
    return Int(MPI.Allreduce(val, +, comm.mpi_comm))
end

function DMRGSU2GPU.comm_allreduce_sum(comm::DMRGSU2GPU.NCCLCommBackend, val::Float64)::Float64
    return Float64(MPI.Allreduce(val, +, comm.mpi_comm))
end

function DMRGSU2GPU.comm_barrier(comm::DMRGSU2GPU.NCCLCommBackend)
    _ensure_nccl_ready!(comm)
    CUDA.synchronize(comm.s_comm)
    CUDA.synchronize(comm.s_comp)
    MPI.Barrier(comm.mpi_comm)
    return nothing
end

function DMRGSU2GPU.comm_broadcast_tensor(
    comm::DMRGSU2GPU.NCCLCommBackend, root::Int, t::Union{Nothing, _SU2Tensor{T}}, ::Type{T}
) where {T<:Number}
    _ensure_nccl_ready!(comm)
    DMRGSU2GPU._check_rank(comm, root, "root")

    mpi_c = comm.mpi_comm
    meta_len_ref = Ref{Int64}(0)
    meta = UInt8[]
    if comm.rank == root
        t === nothing && throw(ArgumentError("Root rank $root must supply a non-nothing SU2Tensor{$T} to comm_broadcast_tensor"))
        meta = DMRGSU2GPU.serialize_su2_metadata(t)
        meta_len_ref[] = Int64(length(meta))
    end

    MPI.Bcast!(meta_len_ref, mpi_c; root=root)
    meta_len = Int(meta_len_ref[])
    meta_len > 0 || throw(ArgumentError("Broadcast received invalid SU2 metadata length $meta_len"))
    if comm.rank != root
        resize!(meta, meta_len)
    end
    GC.@preserve meta begin
        MPI.Bcast!(meta, mpi_c; root=root)
    end

    cod, dom, req_align, arena_nbytes, _ = DMRGSU2GPU.deserialize_su2_metadata(meta, T)
    out = _SU2Tensor{T}(cod, dom; req_align=req_align, zero_init=false)
    sizeof(out.arena) == arena_nbytes ||
        throw(ArgumentError("Reconstructed SU2Tensor arena size ($(sizeof(out.arena)) B) != metadata ($arena_nbytes B)"))

    if arena_nbytes > 0
        d_buf = CUDA.CuVector{UInt8}(undef, arena_nbytes)
        try
            _assert_device_buf(d_buf, "d_buf")
            if comm.rank == root
                copyto!(d_buf, t.arena.bytes)
            end
            ev_pre = CUDA.CuEvent()
            CUDA.record(ev_pre, comm.s_comp)
            CUDA.wait(ev_pre, comm.s_comm)

            GC.@preserve d_buf begin
                NCCL.Broadcast!(d_buf, comm.nccl_comm; root=root, stream=comm.s_comm)
            end

            ev_post = CUDA.CuEvent()
            CUDA.record(ev_post, comm.s_comm)
            CUDA.wait(ev_post, comm.s_comp)
            CUDA.synchronize(comm.s_comm)
            copyto!(out.arena.bytes, d_buf)
        finally
            CUDA.synchronize(comm.s_comm)
            CUDA.unsafe_free!(d_buf)
        end
    end

    return out
end

end # module DMRGSU2GPUNCCLExt
