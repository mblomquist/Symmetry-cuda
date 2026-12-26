# Communication abstraction, DMRG configuration/statistics, compact generic
# SymTensor wire serialization, serial fallback, deterministic in-process
# multi-rank communicator, and MPICommBackend declaration.

# ==============================================================================
# 1. DMRG Configuration & Sweep Statistics
# ==============================================================================

"""Configuration for serial and Stoudenmire-White real-space parallel 2-site DMRG."""
struct DMRGConfig
    nsweeps::Int
    maxdims::Vector{Int}
    cutoffs::Vector{Float64}
    krylov_dim::Int
    krylov_tol::Float64
    v_reg::Float64
    verbose::Bool

    function DMRGConfig(;
        nsweeps::Int=6,
        maxdims::Vector{Int}=fill(64, nsweeps),
        cutoffs::Vector{Float64}=fill(1e-12, nsweeps),
        krylov_dim::Int=20,
        krylov_tol::Float64=1e-11,
        v_reg::Float64=1e-12,
        verbose::Bool=true
    )
        nsweeps >= 1 || throw(ArgumentError("nsweeps must be >= 1, got $nsweeps"))
        length(maxdims) == nsweeps || throw(ArgumentError("length(maxdims) must equal nsweeps"))
        length(cutoffs) == nsweeps || throw(ArgumentError("length(cutoffs) must equal nsweeps"))
        return new(nsweeps, maxdims, cutoffs, krylov_dim, krylov_tol, v_reg, verbose)
    end
end

"""Per-sweep summary metrics returned by `sym_dmrg_serial!` and `sym_dmrg_realspace_parallel!`."""
struct SweepStats
    sweep::Int
    energy::Float64
    max_trunc_err::Float64
    max_bond_dim::Int
    elapsed_sec::Float64
    comm_bytes::Int
end

# ==============================================================================
# 2. Byte-Level Communication Backend Interface
# ==============================================================================

"""Abstract supertype for serial, in-process multi-rank, and MPI communicators."""
abstract type AbstractCommBackend end

"""Return 0-indexed rank (`0 .. comm_size(comm) - 1`)."""
function comm_rank end

"""Return total number of ranks in `comm`."""
function comm_size end

"""Global synchronization barrier across all ranks."""
function comm_barrier end

"""Global minimum of a `Float64` scalar across all ranks."""
function comm_allreduce_min end

"""Global maximum of a `Float64` scalar across all ranks."""
function comm_allreduce_max end

"""Global sum of an `Int` or `Float64` scalar across all ranks."""
function comm_allreduce_sum end

"""Send raw byte vector `buf` to `dest_rank` with message `tag`; returns bytes sent."""
function comm_send_bytes! end

"""Receive a raw byte vector from `src_rank` with message `tag`."""
function comm_recv_bytes end

# Internal dispatch target overridden cleanly (without method overwrite) by SymmetryCUDAMPIExt
function _make_mpi_comm(::Any, ::Bool)
    error("make_mpi_comm requires MPI.jl to be loaded (`using MPI`).")
end

"""
    make_mpi_comm(; mpi_comm=nothing, bind_cuda_device::Bool=true) -> MPICommBackend

Construct an `MPICommBackend` wrapping `mpi_comm` (defaults to `MPI.COMM_WORLD`).
Requires `MPI.jl` to be loaded (`using MPI`), which activates `SymmetryCUDAMPIExt`.
"""
make_mpi_comm(; mpi_comm=nothing, bind_cuda_device::Bool=true) =
    _make_mpi_comm(mpi_comm, bind_cuda_device)

@inline function _check_rank(comm::AbstractCommBackend, r::Int, label::AbstractString)
    np = comm_size(comm)
    (0 <= r < np) || throw(ArgumentError("$label=$r out of bounds 0:$(np - 1)"))
    return nothing
end

# ==============================================================================
# 3. SerialComm (Single-Rank Fallback)
# ==============================================================================

"""Single-rank (`rank = 0`, `size = 1`) fallback communicator."""
struct SerialComm <: AbstractCommBackend end

comm_rank(::SerialComm) = 0
comm_size(::SerialComm) = 1
comm_barrier(::SerialComm) = nothing
comm_allreduce_min(::SerialComm, val::Float64) = val
comm_allreduce_max(::SerialComm, val::Float64) = val
comm_allreduce_sum(::SerialComm, val::Int) = val
comm_allreduce_sum(::SerialComm, val::Float64) = val

function comm_send_bytes!(::SerialComm, dest_rank::Int, tag::Int, buf::Vector{UInt8})
    throw(ArgumentError("SerialComm (size=1) does not support point-to-point send to rank $dest_rank"))
end

function comm_recv_bytes(::SerialComm, src_rank::Int, tag::Int)
    throw(ArgumentError("SerialComm (size=1) does not support point-to-point recv from rank $src_rank"))
end

# ==============================================================================
# 4. LocalMultiRankComm (Deterministic In-Process Multi-Rank Test Backend)
# ==============================================================================

mutable struct _LocalBarrier
    nprocs::Int
    lock::ReentrantLock
    cond::Threads.Condition
    arrived::Int
    generation::Int
    function _LocalBarrier(nprocs::Int)
        lk = ReentrantLock()
        return new(nprocs, lk, Threads.Condition(lk), 0, 0)
    end
end

mutable struct _LocalCollective
    nprocs::Int
    lock::ReentrantLock
    cond::Threads.Condition
    arrived::Int
    generation::Int
    inputs::Vector{Any}
    results::Dict{Int, Any}
    readers_left::Dict{Int, Int}
    function _LocalCollective(nprocs::Int)
        lk = ReentrantLock()
        return new(
            nprocs, lk, Threads.Condition(lk), 0, 0,
            Vector{Any}(undef, nprocs), Dict{Int, Any}(), Dict{Int, Int}()
        )
    end
end

"""
Shared in-process communication hub connecting `nprocs` concurrent Julia `Task`s for
deterministic, deadlock-free multi-rank testing without `mpiexec`.
"""
mutable struct LocalMultiRankHub
    nprocs::Int
    mailbox_lock::ReentrantLock
    mailboxes::Dict{Tuple{Int, Int, Int}, Channel{Vector{UInt8}}}
    barrier::_LocalBarrier
    collective::_LocalCollective
    aborted::Bool
    abort_err::Any

    function LocalMultiRankHub(nprocs::Int)
        nprocs >= 1 || throw(ArgumentError("LocalMultiRankHub requires nprocs >= 1, got $nprocs"))
        return new(
            nprocs,
            ReentrantLock(),
            Dict{Tuple{Int, Int, Int}, Channel{Vector{UInt8}}}(),
            _LocalBarrier(nprocs),
            _LocalCollective(nprocs),
            false,
            nothing
        )
    end
end

function _abort_hub!(hub::LocalMultiRankHub, err)
    lock(hub.mailbox_lock) do
        hub.aborted = true
        if hub.abort_err === nothing
            hub.abort_err = err
        end
        for ch in values(hub.mailboxes)
            isopen(ch) && close(ch)
        end
    end
    lock(hub.barrier.lock) do
        notify(hub.barrier.cond)
    end
    lock(hub.collective.lock) do
        notify(hub.collective.cond)
    end
    return nothing
end

function _get_mailbox(hub::LocalMultiRankHub, src::Int, dest::Int, tag::Int)
    return lock(hub.mailbox_lock) do
        hub.aborted && throw(hub.abort_err)
        get!(hub.mailboxes, (src, dest, tag)) do
            Channel{Vector{UInt8}}(Inf)
        end
    end
end

function _barrier_wait!(hub::LocalMultiRankHub)
    b = hub.barrier
    b.nprocs <= 1 && return nothing
    lock(b.lock) do
        hub.aborted && throw(hub.abort_err)
        gen = b.generation
        b.arrived += 1
        if b.arrived == b.nprocs
            b.arrived = 0
            b.generation += 1
            notify(b.cond)
        else
            while b.generation == gen && !hub.aborted
                wait(b.cond)
            end
            hub.aborted && throw(hub.abort_err)
        end
    end
    return nothing
end

function _collective_run!(hub::LocalMultiRankHub, rank::Int, val, combine_fn)
    c = hub.collective
    c.nprocs == 1 && return combine_fn(Any[val])
    return lock(c.lock) do
        hub.aborted && throw(hub.abort_err)
        gen = c.generation
        c.inputs[rank + 1] = val
        c.arrived += 1
        if c.arrived == c.nprocs
            res = combine_fn(c.inputs)
            c.results[gen] = res
            c.readers_left[gen] = c.nprocs
            c.arrived = 0
            c.generation += 1
            notify(c.cond)
        else
            while !haskey(c.results, gen) && !hub.aborted
                wait(c.cond)
            end
            hub.aborted && throw(hub.abort_err)
        end
        out = c.results[gen]
        rem = c.readers_left[gen] - 1
        if rem == 0
            delete!(c.results, gen)
            delete!(c.readers_left, gen)
        else
            c.readers_left[gen] = rem
        end
        return out
    end
end

"""
    LocalMultiRankComm(rank::Int, nprocs::Int, hub::LocalMultiRankHub) <: AbstractCommBackend

In-process multi-rank communicator backed by unbounded `Channel{Vector{UInt8}}` mailboxes
and generation-counted collectives. Every tensor transfer goes through `serialize_sym_tensor`
and `deserialize_sym_tensor`, providing full wire-format and memory-isolation parity with MPI.
"""
struct LocalMultiRankComm <: AbstractCommBackend
    rank::Int
    nprocs::Int
    hub::LocalMultiRankHub

    function LocalMultiRankComm(rank::Int, nprocs::Int, hub::LocalMultiRankHub)
        (0 <= rank < nprocs) || throw(ArgumentError("rank=$rank out of bounds 0:$(nprocs - 1)"))
        hub.nprocs == nprocs || throw(ArgumentError("hub.nprocs=$(hub.nprocs) != nprocs=$nprocs"))
        return new(rank, nprocs, hub)
    end
end

comm_rank(c::LocalMultiRankComm) = c.rank
comm_size(c::LocalMultiRankComm) = c.nprocs
comm_barrier(c::LocalMultiRankComm) = _barrier_wait!(c.hub)

comm_allreduce_min(c::LocalMultiRankComm, val::Float64)::Float64 =
    _collective_run!(c.hub, c.rank, val, xs -> minimum(x::Float64 for x in xs))::Float64

comm_allreduce_max(c::LocalMultiRankComm, val::Float64)::Float64 =
    _collective_run!(c.hub, c.rank, val, xs -> maximum(x::Float64 for x in xs))::Float64

comm_allreduce_sum(c::LocalMultiRankComm, val::Int)::Int =
    _collective_run!(c.hub, c.rank, val, xs -> sum(x::Int for x in xs))::Int

comm_allreduce_sum(c::LocalMultiRankComm, val::Float64)::Float64 =
    _collective_run!(c.hub, c.rank, val, xs -> sum(x::Float64 for x in xs))::Float64

function comm_send_bytes!(c::LocalMultiRankComm, dest_rank::Int, tag::Int, buf::Vector{UInt8})
    _check_rank(c, dest_rank, "dest_rank")
    ch = _get_mailbox(c.hub, c.rank, dest_rank, tag)
    put!(ch, buf)
    return length(buf)
end

function comm_recv_bytes(c::LocalMultiRankComm, src_rank::Int, tag::Int)
    _check_rank(c, src_rank, "src_rank")
    ch = _get_mailbox(c.hub, src_rank, c.rank, tag)
    return try
        take!(ch)
    catch err
        c.hub.aborted && throw(c.hub.abort_err)
        rethrow(err)
    end
end

"""
    run_local_multirank(P::Int, fn; threaded::Bool=false) -> Vector{Any}

Spawn `P` concurrent Julia tasks, passing each rank `r ∈ 0:(P-1)` its own
`LocalMultiRankComm(r, P, hub)`, and return the vector of per-rank results ordered `1:P`.
If any rank throws, all peer mailboxes and collectives are aborted immediately.
"""
function run_local_multirank(P::Int, fn; threaded::Bool=false)
    P >= 1 || throw(ArgumentError("run_local_multirank requires P >= 1, got $P"))
    hub = LocalMultiRankHub(P)
    tasks = Vector{Task}(undef, P)
    for r in 0:(P - 1)
        comm = LocalMultiRankComm(r, P, hub)
        if threaded
            tasks[r + 1] = Threads.@spawn begin
                try
                    fn(comm)
                catch err
                    _abort_hub!(hub, err)
                    rethrow()
                end
            end
        else
            tasks[r + 1] = @async begin
                try
                    fn(comm)
                catch err
                    _abort_hub!(hub, err)
                    rethrow()
                end
            end
        end
    end
    return [fetch(t) for t in tasks]
end

# ==============================================================================
# 5. Distributed MPI Backend Struct (Implemented in ext/SymmetryCUDAMPIExt.jl)
# ==============================================================================

"""
    MPICommBackend <: AbstractCommBackend

MPI communicator wrapper implemented in package extension `SymmetryCUDAMPIExt` (`using MPI`).
Construct via `make_mpi_comm(; mpi_comm=MPI.COMM_WORLD, bind_cuda_device=true)`.
"""
struct MPICommBackend <: AbstractCommBackend
    comm_handle::Any
    rank::Int
    nprocs::Int
    local_rank::Int
    cuda_aware::Bool
end

# ==============================================================================
# 6. Compact Generic SymTensor Wire Serialization & Typed Helpers
# ==============================================================================
# Wire format (little-endian, works for any isbitstype AbstractSector including ProductSector):
#   [0..3]   4 bytes : magic `"SYM\x01"` (0x53, 0x59, 0x4d, 0x01)
#   [4]      1 byte  : eltype tag (0x01=F64, 0x02=F32, 0x03=C64, 0x04=C32)
#   [5..8]   4 bytes : req_align::Int32
#   [9..16]  8 bytes : arena_nbytes::Int64
#   [17..20] 4 bytes : sector_sizeof::UInt32
#   [21..24] 4 bytes : ncod::UInt32
#   [25..28] 4 bytes : ndom::UInt32
#   For each space V in (codomain..., domain...):
#     1 byte  : isdual::UInt8
#     4 bytes : nsectors::UInt32
#     For each (s, m) in V.sectors:
#       sector_sizeof bytes : raw isbits representation of s::S
#       4 bytes             : multiplicity::Int32
#   Payload:
#     arena_nbytes raw bytes copied directly from `t.arena.bytes`.

const _SYM_WIRE_MAGIC = (0x53, 0x59, 0x4d, 0x01)

@inline _sym_eltype_tag(::Type{Float64})    = 0x01
@inline _sym_eltype_tag(::Type{Float32})    = 0x02
@inline _sym_eltype_tag(::Type{ComplexF64}) = 0x03
@inline _sym_eltype_tag(::Type{ComplexF32}) = 0x04
@inline _sym_eltype_tag(::Type{T}) where {T} =
    throw(ArgumentError("Unsupported SymTensor wire element type: $T"))

function _sym_tag_to_eltype(tag::UInt8)
    tag == 0x01 && return Float64
    tag == 0x02 && return Float32
    tag == 0x03 && return ComplexF64
    tag == 0x04 && return ComplexF32
    throw(ArgumentError("Invalid SymTensor wire element type tag: 0x$(string(tag, base=16, pad=2))"))
end

@inline function _sym_write_le!(buf::Vector{UInt8}, pos::Int, x::UInt8)
    @inbounds buf[pos] = x
    return pos + 1
end

@inline function _sym_write_le!(buf::Vector{UInt8}, pos::Int, x::Union{Int32, UInt32, Int64, UInt64})
    v = htol(x)
    nb = sizeof(v)
    u = reinterpret(unsigned(typeof(v)), v)
    @inbounds for k in 0:(nb - 1)
        buf[pos + k] = UInt8((u >> (8 * k)) & 0xff)
    end
    return pos + nb
end

@inline function _sym_read_le(::Type{UInt8}, buf::AbstractVector{UInt8}, pos::Int)
    pos <= length(buf) || throw(ArgumentError("Truncated SymTensor wire buffer at byte $pos"))
    return (@inbounds buf[pos]), pos + 1
end

@inline function _sym_read_le(::Type{I}, buf::AbstractVector{UInt8}, pos::Int) where {I<:Union{Int32, UInt32, Int64, UInt64}}
    nb = sizeof(I)
    pos + nb - 1 <= length(buf) || throw(ArgumentError("Truncated SymTensor wire buffer reading $I at byte $pos"))
    U = unsigned(I)
    acc = zero(U)
    @inbounds for k in 0:(nb - 1)
        acc |= U(buf[pos + k]) << (8 * k)
    end
    return ltoh(reinterpret(I, acc)), pos + nb
end

function _sym_write_sector!(buf::Vector{UInt8}, pos::Int, s::S) where {S<:AbstractSector}
    nb = sizeof(S)
    nb == 0 && return pos
    ref = Ref{S}(s)
    GC.@preserve ref buf begin
        src = Ptr{UInt8}(Base.unsafe_convert(Ptr{S}, ref))
        dst = pointer(buf, pos)
        unsafe_copyto!(dst, src, nb)
    end
    return pos + nb
end

function _sym_read_sector(::Type{S}, buf::AbstractVector{UInt8}, pos::Int) where {S<:AbstractSector}
    nb = sizeof(S)
    nb == 0 && return (sector_unit(S), pos)
    pos + nb - 1 <= length(buf) || throw(ArgumentError("Truncated SymTensor wire buffer reading sector $S at byte $pos"))
    ref = Ref{S}()
    tmp = Vector{UInt8}(undef, nb)
    @inbounds for k in 1:nb
        tmp[k] = buf[pos + k - 1]
    end
    GC.@preserve ref tmp begin
        dst = Ptr{UInt8}(Base.unsafe_convert(Ptr{S}, ref))
        src = pointer(tmp, 1)
        unsafe_copyto!(dst, src, nb)
    end
    return (ref[], pos + nb)
end

"""
    serialize_sym_tensor(t::SymTensor{S, T}) -> Vector{UInt8}

Compact wire serializer for any `SymTensor{S, T}` (where `isbitstype(S)`):
encodes `(codomain, domain, req_align)` metadata followed directly by `t.arena.bytes`.
"""
function serialize_sym_tensor(t::SymTensor{S, T}) where {S<:AbstractSector, T<:Number}
    isbitstype(S) || throw(ArgumentError("serialize_sym_tensor requires isbitstype sector, got $S"))
    sec_sz = sizeof(S)
    meta_len = 29
    for V in t.codomain
        meta_len += 5 + (sec_sz + 4) * length(V.sectors)
    end
    for V in t.domain
        meta_len += 5 + (sec_sz + 4) * length(V.sectors)
    end
    arena_len = sizeof(t.arena)
    buf = Vector{UInt8}(undef, meta_len + arena_len)

    pos = 1
    for b in _SYM_WIRE_MAGIC
        pos = _sym_write_le!(buf, pos, b)
    end
    pos = _sym_write_le!(buf, pos, _sym_eltype_tag(T))
    pos = _sym_write_le!(buf, pos, Int32(t.req_align))
    pos = _sym_write_le!(buf, pos, Int64(arena_len))
    pos = _sym_write_le!(buf, pos, UInt32(sec_sz))
    pos = _sym_write_le!(buf, pos, UInt32(length(t.codomain)))
    pos = _sym_write_le!(buf, pos, UInt32(length(t.domain)))

    for spaces in (t.codomain, t.domain)
        for V in spaces
            pos = _sym_write_le!(buf, pos, V.isdual ? 0x01 : 0x00)
            pos = _sym_write_le!(buf, pos, UInt32(length(V.sectors)))
            for (s, m) in V.sectors
                pos = _sym_write_sector!(buf, pos, s)
                pos = _sym_write_le!(buf, pos, Int32(m))
            end
        end
    end

    pos - 1 == meta_len || error("Internal SymTensor wire serialization header length mismatch")
    if arena_len > 0
        copyto!(buf, meta_len + 1, t.arena.bytes, 1, arena_len)
    end
    return buf
end

"""
    deserialize_sym_tensor(buf::AbstractVector{UInt8}, ::Type{S}, ::Type{T}) -> SymTensor{S, T}

Reconstruct `SymTensor{S, T}` from compact wire bytes produced by `serialize_sym_tensor`.
"""
function deserialize_sym_tensor(
    buf::AbstractVector{UInt8}, ::Type{S}, ::Type{T}
) where {S<:AbstractSector, T<:Number}
    isbitstype(S) || throw(ArgumentError("deserialize_sym_tensor requires isbitstype sector, got $S"))
    length(buf) >= 29 || throw(ArgumentError("SymTensor wire buffer too short ($(length(buf)) bytes)"))

    pos = 1
    for (i, expected) in enumerate(_SYM_WIRE_MAGIC)
        b, pos = _sym_read_le(UInt8, buf, pos)
        b == expected || throw(ArgumentError("Invalid SymTensor wire magic byte #$i"))
    end
    tag, pos = _sym_read_le(UInt8, buf, pos)
    wire_T = _sym_tag_to_eltype(tag)
    wire_T === T || throw(ArgumentError("SymTensor wire eltype mismatch: buffer holds $wire_T, requested $T"))

    req_align32, pos = _sym_read_le(Int32, buf, pos)
    req_align = Int(req_align32)
    req_align >= 1 || throw(ArgumentError("Invalid req_align $req_align in SymTensor wire header"))

    arena_nbytes64, pos = _sym_read_le(Int64, buf, pos)
    arena_nbytes = Int(arena_nbytes64)
    arena_nbytes >= 0 || throw(ArgumentError("Invalid negative arena_nbytes $arena_nbytes"))

    sec_sz32, pos = _sym_read_le(UInt32, buf, pos)
    Int(sec_sz32) == sizeof(S) ||
        throw(ArgumentError("SymTensor wire sector size mismatch: buffer has $(Int(sec_sz32)) B, expected $(sizeof(S)) B for $S"))

    ncod_u, pos = _sym_read_le(UInt32, buf, pos)
    ndom_u, pos = _sym_read_le(UInt32, buf, pos)

    function _read_spaces(n::Int)
        out = Vector{SymSpace{S}}(undef, n)
        for k in 1:n
            dual_b, pos = _sym_read_le(UInt8, buf, pos)
            (dual_b == 0x00 || dual_b == 0x01) || throw(ArgumentError("Invalid isdual byte in wire header"))
            nsecs_u, pos = _sym_read_le(UInt32, buf, pos)
            nsecs = Int(nsecs_u)
            secs = Vector{Pair{S, Int}}(undef, nsecs)
            for idx in 1:nsecs
                s, pos = _sym_read_sector(S, buf, pos)
                m32, pos = _sym_read_le(Int32, buf, pos)
                secs[idx] = s => Int(m32)
            end
            out[k] = SymSpace{S}(secs; isdual=(dual_b == 0x01))
        end
        return out
    end

    codomain = _read_spaces(Int(ncod_u))
    domain   = _read_spaces(Int(ndom_u))
    header_bytes = pos - 1

    expected_total = header_bytes + arena_nbytes
    length(buf) == expected_total ||
        throw(ArgumentError("SymTensor wire payload mismatch: $(length(buf)) B vs expected $expected_total B"))

    t = SymTensor{S, T}(codomain, domain; req_align=req_align, zero_init=false)
    sizeof(t.arena) == arena_nbytes ||
        throw(ArgumentError("Reconstructed SymTensor arena size ($(sizeof(t.arena)) B) != wire header ($arena_nbytes B)"))
    if arena_nbytes > 0
        copyto!(t.arena.bytes, 1, buf, header_bytes + 1, arena_nbytes)
    end
    return t
end

"""
    comm_send_tensor!(comm::AbstractCommBackend, dest_rank::Int, tag::Int, t::SymTensor{S, T}) -> Int

Serialize and send `t` to `dest_rank` with message `tag`. Returns wire bytes sent.
"""
function comm_send_tensor!(
    comm::AbstractCommBackend, dest_rank::Int, tag::Int, t::SymTensor{S, T}
) where {S<:AbstractSector, T<:Number}
    buf = serialize_sym_tensor(t)
    return comm_send_bytes!(comm, dest_rank, tag, buf)
end

"""
    comm_recv_tensor(comm::AbstractCommBackend, src_rank::Int, tag::Int, ::Type{S}, ::Type{T}) -> SymTensor{S, T}

Receive and deserialize a `SymTensor{S, T}` from `src_rank` with message `tag`.
"""
function comm_recv_tensor(
    comm::AbstractCommBackend, src_rank::Int, tag::Int, ::Type{S}, ::Type{T}
) where {S<:AbstractSector, T<:Number}
    buf = comm_recv_bytes(comm, src_rank, tag)
    return deserialize_sym_tensor(buf, S, T)
end
