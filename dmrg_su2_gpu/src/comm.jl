# Communication abstraction, compact zero-bloat SU(2) tensor wire serialization,
# serial fallback, deterministic in-process multi-rank test backend, and backend
# struct declarations for MPI.jl and NCCL.jl package extensions.

# ==============================================================================
# 1. Compact Zero-Bloat SU(2) Tensor Wire Serialization
# ==============================================================================
#
# Wire format (little-endian):
#   [0..3]   4 bytes : magic/version header `0x53, 0x55, 0x32, 0x01` ("SU2\x01")
#   [4]      1 byte  : eltype tag (0x01=Float64, 0x02=Float32, 0x03=ComplexF64, 0x04=ComplexF32)
#   [5..8]   4 bytes : req_align::Int32
#   [9..16]  8 bytes : arena_nbytes::Int64 (exact sizeof(t.arena))
#   [17..20] 4 bytes : ncod::UInt32
#   [21..24] 4 bytes : ndom::UInt32
#   For each space V in (codomain..., domain...):
#     1 byte  : isdual::UInt8 (0x00 or 0x01)
#     4 bytes : nsectors::UInt32
#     For each (j, m) in V.sectors:
#       4 bytes : two_j::Int32
#       4 bytes : multiplicity::Int32
#   Payload:
#     arena_nbytes raw bytes directly copied from `t.arena.bytes`.
#
# Because `SU2Tensor{T}(cod, dom; req_align=req_align, zero_init=false)` deterministically
# reconstructs identical sorted sectors, `FusionTree` lists, `BlockMeta` entries, and
# aligned `byte_offset`s from `(codomain, domain, req_align)`, no `FusionTree` or
# `BlockMeta` structs ever need to be serialized over the wire.

const _SU2_WIRE_MAGIC = (0x53, 0x55, 0x32, 0x01)

const _ELTYPE_TAG_F64 = 0x01
const _ELTYPE_TAG_F32 = 0x02
const _ELTYPE_TAG_C64 = 0x03
const _ELTYPE_TAG_C32 = 0x04

@inline _eltype_tag(::Type{Float64})    = _ELTYPE_TAG_F64
@inline _eltype_tag(::Type{Float32})    = _ELTYPE_TAG_F32
@inline _eltype_tag(::Type{ComplexF64}) = _ELTYPE_TAG_C64
@inline _eltype_tag(::Type{ComplexF32}) = _ELTYPE_TAG_C32
@inline _eltype_tag(::Type{T}) where {T} =
    throw(ArgumentError("Unsupported SU2Tensor wire element type: $T (expected Float64, Float32, ComplexF64, or ComplexF32)"))

function _tag_to_eltype(tag::UInt8)
    tag == _ELTYPE_TAG_F64 && return Float64
    tag == _ELTYPE_TAG_F32 && return Float32
    tag == _ELTYPE_TAG_C64 && return ComplexF64
    tag == _ELTYPE_TAG_C32 && return ComplexF32
    throw(ArgumentError("Invalid SU2Tensor wire element type tag: 0x$(string(tag, base=16, pad=2))"))
end

@inline function _write_le!(buf::Vector{UInt8}, pos::Int, x::UInt8)
    buf[pos] = x
    return pos + 1
end

@inline function _write_le!(buf::Vector{UInt8}, pos::Int, x::Union{Int32, UInt32, Int64, UInt64})
    v = htol(x)
    nb = sizeof(v)
    @inbounds for k in 0:(nb - 1)
        buf[pos + k] = UInt8((reinterpret(unsigned(typeof(v)), v) >> (8 * k)) & 0xff)
    end
    return pos + nb
end

@inline function _read_le(::Type{UInt8}, buf::AbstractVector{UInt8}, pos::Int)
    pos <= length(buf) || throw(ArgumentError("Truncated SU2Tensor wire buffer at byte $pos"))
    return (@inbounds buf[pos]), pos + 1
end

@inline function _read_le(::Type{I}, buf::AbstractVector{UInt8}, pos::Int) where {I<:Union{Int32, UInt32, Int64, UInt64}}
    nb = sizeof(I)
    pos + nb - 1 <= length(buf) || throw(ArgumentError("Truncated SU2Tensor wire buffer reading $I at byte $pos"))
    U = unsigned(I)
    acc = zero(U)
    @inbounds for k in 0:(nb - 1)
        acc |= U(buf[pos + k]) << (8 * k)
    end
    return ltoh(reinterpret(I, acc)), pos + nb
end

function _su2_metadata_nbytes(codomain::Vector{SU2Space}, domain::Vector{SU2Space})
    # Fixed header: 4 (magic) + 1 (eltype) + 4 (req_align) + 8 (arena_nbytes) + 4 (ncod) + 4 (ndom) = 25 bytes
    n = 25
    for V in codomain
        n += 5 + 8 * length(V.sectors)
    end
    for V in domain
        n += 5 + 8 * length(V.sectors)
    end
    return n
end

function _encode_su2_metadata!(buf::Vector{UInt8}, t::SU2Tensor{T}) where {T<:Number}
    pos = 1
    for b in _SU2_WIRE_MAGIC
        pos = _write_le!(buf, pos, b)
    end
    pos = _write_le!(buf, pos, _eltype_tag(T))
    pos = _write_le!(buf, pos, Int32(t.req_align))
    pos = _write_le!(buf, pos, Int64(sizeof(t.arena)))
    pos = _write_le!(buf, pos, UInt32(length(t.codomain)))
    pos = _write_le!(buf, pos, UInt32(length(t.domain)))

    for spaces in (t.codomain, t.domain)
        for V in spaces
            pos = _write_le!(buf, pos, V.isdual ? 0x01 : 0x00)
            pos = _write_le!(buf, pos, UInt32(length(V.sectors)))
            for (j, m) in V.sectors
                pos = _write_le!(buf, pos, Int32(j.two_j))
                pos = _write_le!(buf, pos, Int32(m))
            end
        end
    end
    return pos - 1
end

"""
    serialize_su2_metadata(t::SU2Tensor{T}) -> Vector{UInt8}

Encode ONLY the compact SU(2) structural metadata (`eltype`, `req_align`, `arena_nbytes`,
`codomain`, `domain`) into a tight little-endian byte buffer (without arena data bytes).
Used directly by `DMRGSU2GPUNCCLExt` to exchange control metadata over MPI while keeping
bulk arena payloads device-resident over NCCL.
"""
function serialize_su2_metadata(t::SU2Tensor{T}) where {T<:Number}
    meta_len = _su2_metadata_nbytes(t.codomain, t.domain)
    buf = Vector{UInt8}(undef, meta_len)
    written = _encode_su2_metadata!(buf, t)
    written == meta_len || error("Internal serialization length mismatch: wrote $written vs expected $meta_len")
    return buf
end

"""
    deserialize_su2_metadata(buf::AbstractVector{UInt8}, ::Type{T})
        -> (codomain::Vector{SU2Space}, domain::Vector{SU2Space}, req_align::Int, arena_nbytes::Int, header_bytes::Int)

Decode and validate compact SU(2) metadata header from `buf`, verifying magic bytes and
element type compatibility with `T`.
"""
function deserialize_su2_metadata(buf::AbstractVector{UInt8}, ::Type{T}) where {T<:Number}
    length(buf) >= 25 || throw(ArgumentError("SU2Tensor wire buffer too short ($(length(buf)) bytes; minimum 25)"))
    pos = 1
    for (i, expected) in enumerate(_SU2_WIRE_MAGIC)
        b, pos = _read_le(UInt8, buf, pos)
        b == expected || throw(ArgumentError("Invalid SU2Tensor wire magic byte #$i: got 0x$(string(b, base=16, pad=2))"))
    end
    tag, pos = _read_le(UInt8, buf, pos)
    wire_T = _tag_to_eltype(tag)
    wire_T === T || throw(ArgumentError("SU2Tensor wire element type mismatch: buffer holds $wire_T, requested $T"))

    req_align32, pos = _read_le(Int32, buf, pos)
    req_align = Int(req_align32)
    req_align >= 1 || throw(ArgumentError("Invalid req_align $req_align in SU2Tensor wire header"))

    arena_nbytes64, pos = _read_le(Int64, buf, pos)
    arena_nbytes = Int(arena_nbytes64)
    arena_nbytes >= 0 || throw(ArgumentError("Invalid negative arena_nbytes $arena_nbytes in SU2Tensor wire header"))

    ncod_u, pos = _read_le(UInt32, buf, pos)
    ndom_u, pos = _read_le(UInt32, buf, pos)
    ncod_i = Int(ncod_u)
    ndom_i = Int(ndom_u)

    function _read_spaces(n::Int)
        out = Vector{SU2Space}(undef, n)
        for k in 1:n
            dual_b, pos = _read_le(UInt8, buf, pos)
            (dual_b == 0x00 || dual_b == 0x01) ||
                throw(ArgumentError("Invalid isdual byte 0x$(string(dual_b, base=16, pad=2)) in SU2Tensor wire header"))
            nsecs_u, pos = _read_le(UInt32, buf, pos)
            nsecs = Int(nsecs_u)
            secs = Vector{Pair{SU2Irrep, Int}}(undef, nsecs)
            for s in 1:nsecs
                two_j32, pos = _read_le(Int32, buf, pos)
                mult32, pos = _read_le(Int32, buf, pos)
                secs[s] = SU2Irrep(Int(two_j32)) => Int(mult32)
            end
            out[k] = SU2Space(secs; isdual=(dual_b == 0x01))
        end
        return out
    end

    codomain = _read_spaces(ncod_i)
    domain   = _read_spaces(ndom_i)
    header_bytes = pos - 1
    return (codomain, domain, req_align, arena_nbytes, header_bytes)
end

"""
    serialize_su2_tensor(t::SU2Tensor{T}) -> Vector{UInt8}

Zero-bloat wire serializer for `SU2Tensor{T}`: encodes only lightweight `(eltype, req_align,
codomain, domain)` metadata followed immediately by the raw aligned arena bytes `t.arena.bytes`.
"""
function serialize_su2_tensor(t::SU2Tensor{T}) where {T<:Number}
    meta_len = _su2_metadata_nbytes(t.codomain, t.domain)
    arena_len = sizeof(t.arena)
    buf = Vector{UInt8}(undef, meta_len + arena_len)
    written = _encode_su2_metadata!(buf, t)
    written == meta_len || error("Internal serialization length mismatch: wrote $written vs expected $meta_len")
    if arena_len > 0
        copyto!(buf, meta_len + 1, t.arena.bytes, 1, arena_len)
    end
    return buf
end

"""
    deserialize_su2_tensor(buf::AbstractVector{UInt8}, ::Type{T}) -> SU2Tensor{T}

Reconstruct `SU2Tensor{T}` directly from compact wire bytes produced by `serialize_su2_tensor`.
Deterministically rebuilds the block layout via `SU2Tensor{T}(cod, dom; req_align=req_align, zero_init=false)`,
verifies exact arena byte length equality, and copies payload bytes directly into `t.arena.bytes`.
"""
function deserialize_su2_tensor(buf::AbstractVector{UInt8}, ::Type{T}) where {T<:Number}
    codomain, domain, req_align, arena_nbytes, header_bytes = deserialize_su2_metadata(buf, T)
    expected_total = header_bytes + arena_nbytes
    length(buf) == expected_total ||
        throw(ArgumentError("SU2Tensor wire payload size mismatch: buffer has $(length(buf)) bytes, expected $expected_total ($header_bytes header + $arena_nbytes arena)"))

    t = SU2Tensor{T}(codomain, domain; req_align=req_align, zero_init=false)
    sizeof(t.arena) == arena_nbytes ||
        throw(ArgumentError("Reconstructed SU2Tensor arena size ($(sizeof(t.arena)) B) does not match wire header ($arena_nbytes B)"))
    if arena_nbytes > 0
        copyto!(t.arena.bytes, 1, buf, header_bytes + 1, arena_nbytes)
    end
    return t
end

function _copy_su2_tensor(t::SU2Tensor{T}) where {T<:Number}
    out = SU2Tensor{T}(copy(t.codomain), copy(t.domain); req_align=t.req_align, zero_init=false)
    nbytes = sizeof(t.arena)
    if nbytes > 0
        copyto!(out.arena.bytes, 1, t.arena.bytes, 1, nbytes)
    end
    return out
end

# ==============================================================================
# 2. Communication Backend Interface & Extension Entry Points
# ==============================================================================

"""Return 0-indexed rank (`0 .. comm_size(comm) - 1`) of this communicator."""
function comm_rank end

"""Return total number of ranks in this communicator."""
function comm_size end

"""
    comm_send_tensor!(comm::AbstractCommBackend, dest_rank::Int, tag::Int, t::SU2Tensor{T}) -> Int

Send `t` to `dest_rank` with message `tag`. Returns wire bytes sent.
"""
function comm_send_tensor! end

"""
    comm_recv_tensor(comm::AbstractCommBackend, src_rank::Int, tag::Int, ::Type{T}) -> SU2Tensor{T}

Receive an `SU2Tensor{T}` from `src_rank` with message `tag`.
"""
function comm_recv_tensor end

"""
    comm_sendrecv_tensor(comm::AbstractCommBackend, dest_rank::Int, send_tag::Int,
                         send_t::SU2Tensor{T}, src_rank::Int, recv_tag::Int) -> Tuple{SU2Tensor{T}, Int}

Deadlock-free simultaneous point-to-point tensor exchange. Returns `(recv_tensor, bytes_sent)`.
"""
function comm_sendrecv_tensor end

"""Global minimum of a `Float64` scalar across all ranks."""
function comm_allreduce_min end

"""Global maximum of a `Float64` scalar across all ranks."""
function comm_allreduce_max end

"""Global sum of an `Int` (or `Float64`) scalar across all ranks."""
function comm_allreduce_sum end

"""Global synchronization barrier across all ranks."""
function comm_barrier end

"""
    comm_broadcast_tensor(comm::AbstractCommBackend, root::Int,
                          t::Union{Nothing, SU2Tensor{T}}, ::Type{T}) -> SU2Tensor{T}

Broadcast an `SU2Tensor{T}` from `root` (where `t` must be non-`nothing`) to all ranks.
"""
function comm_broadcast_tensor end

"""Construct an `MPICommBackend` (implemented in package extension `DMRGSU2GPUMPIExt`)."""
function make_mpi_comm end

"""Construct an `NCCLCommBackend` (implemented in package extension `DMRGSU2GPUNCCLExt`)."""
function make_nccl_comm end

"""Explicitly release communicator resources (required for `NCCLCommBackend`; no-op otherwise)."""
destroy_comm!(::AbstractCommBackend) = nothing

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

function comm_send_tensor!(comm::SerialComm, dest_rank::Int, tag::Int, t::SU2Tensor{T}) where {T<:Number}
    throw(ArgumentError("SerialComm (size=1) does not support point-to-point comm_send_tensor! to rank $dest_rank"))
end

function comm_recv_tensor(comm::SerialComm, src_rank::Int, tag::Int, ::Type{T}) where {T<:Number}
    throw(ArgumentError("SerialComm (size=1) does not support point-to-point comm_recv_tensor from rank $src_rank"))
end

function comm_sendrecv_tensor(
    comm::SerialComm, dest_rank::Int, send_tag::Int, send_t::SU2Tensor{T},
    src_rank::Int, recv_tag::Int
) where {T<:Number}
    (dest_rank == 0 && src_rank == 0) ||
        throw(ArgumentError("SerialComm (size=1) only supports self sendrecv (0 -> 0), got dest=$dest_rank, src=$src_rank"))
    buf = serialize_su2_tensor(send_t)
    return (deserialize_su2_tensor(buf, T), length(buf))
end

comm_allreduce_min(::SerialComm, val::Float64) = val
comm_allreduce_max(::SerialComm, val::Float64) = val
comm_allreduce_sum(::SerialComm, val::Int) = val
comm_allreduce_sum(::SerialComm, val::Float64) = val
comm_barrier(::SerialComm) = nothing

function comm_broadcast_tensor(
    ::SerialComm, root::Int, t::Union{Nothing, SU2Tensor{T}}, ::Type{T}
) where {T<:Number}
    root == 0 || throw(ArgumentError("SerialComm broadcast requires root == 0, got $root"))
    t === nothing && throw(ArgumentError("Root rank 0 must supply a non-nothing SU2Tensor{$T} to comm_broadcast_tensor"))
    return _copy_su2_tensor(t)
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
    if c.nprocs == 1
        return combine_fn(Any[val])
    end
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

Deterministic in-process multi-rank communicator backed by unbounded `Channel{Vector{UInt8}}`
mailboxes and generation-counted `ReentrantLock` / `Threads.Condition` collectives.
Every tensor transfer exercises `serialize_su2_tensor` / `deserialize_su2_tensor`, providing
zero-shared-memory isolation between ranks identical to distributed MPI runs.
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

function comm_send_tensor!(
    comm::LocalMultiRankComm, dest_rank::Int, tag::Int, t::SU2Tensor{T}
) where {T<:Number}
    _check_rank(comm, dest_rank, "dest_rank")
    buf = serialize_su2_tensor(t)
    ch = _get_mailbox(comm.hub, comm.rank, dest_rank, tag)
    put!(ch, buf)
    return length(buf)
end

function comm_recv_tensor(
    comm::LocalMultiRankComm, src_rank::Int, tag::Int, ::Type{T}
) where {T<:Number}
    _check_rank(comm, src_rank, "src_rank")
    ch = _get_mailbox(comm.hub, src_rank, comm.rank, tag)
    buf = try
        take!(ch)
    catch err
        comm.hub.aborted && throw(comm.hub.abort_err)
        rethrow(err)
    end
    return deserialize_su2_tensor(buf, T)
end

function comm_sendrecv_tensor(
    comm::LocalMultiRankComm, dest_rank::Int, send_tag::Int, send_t::SU2Tensor{T},
    src_rank::Int, recv_tag::Int
) where {T<:Number}
    _check_rank(comm, dest_rank, "dest_rank")
    _check_rank(comm, src_rank, "src_rank")
    # Post send first into unbounded mailbox (never blocks), then receive:
    # strictly deadlock-free for simultaneous pairwise, ring, or self exchanges.
    send_buf = serialize_su2_tensor(send_t)
    send_ch = _get_mailbox(comm.hub, comm.rank, dest_rank, send_tag)
    put!(send_ch, send_buf)

    recv_ch = _get_mailbox(comm.hub, src_rank, comm.rank, recv_tag)
    recv_buf = try
        take!(recv_ch)
    catch err
        comm.hub.aborted && throw(comm.hub.abort_err)
        rethrow(err)
    end
    return (deserialize_su2_tensor(recv_buf, T), length(send_buf))
end

function comm_allreduce_min(comm::LocalMultiRankComm, val::Float64)::Float64
    return _collective_run!(comm.hub, comm.rank, val, xs -> minimum(x::Float64 for x in xs))::Float64
end

function comm_allreduce_max(comm::LocalMultiRankComm, val::Float64)::Float64
    return _collective_run!(comm.hub, comm.rank, val, xs -> maximum(x::Float64 for x in xs))::Float64
end

function comm_allreduce_sum(comm::LocalMultiRankComm, val::Int)::Int
    return _collective_run!(comm.hub, comm.rank, val, xs -> sum(x::Int for x in xs))::Int
end

function comm_allreduce_sum(comm::LocalMultiRankComm, val::Float64)::Float64
    return _collective_run!(comm.hub, comm.rank, val, xs -> sum(x::Float64 for x in xs))::Float64
end

comm_barrier(comm::LocalMultiRankComm) = _barrier_wait!(comm.hub)

function comm_broadcast_tensor(
    comm::LocalMultiRankComm, root::Int, t::Union{Nothing, SU2Tensor{T}}, ::Type{T}
) where {T<:Number}
    _check_rank(comm, root, "root")
    payload = if comm.rank == root
        t === nothing && throw(ArgumentError("Root rank $root must supply a non-nothing SU2Tensor{$T} to comm_broadcast_tensor"))
        serialize_su2_tensor(t)
    else
        nothing
    end
    buf = _collective_run!(comm.hub, comm.rank, payload, xs -> xs[root + 1]::Vector{UInt8})::Vector{UInt8}
    return deserialize_su2_tensor(buf, T)
end

"""
    run_local_multirank(P::Int, fn; threaded::Bool=false) -> Vector{Any}

Spawn `P` concurrent Julia tasks, passing each rank `r ∈ 0:(P-1)` its own
`LocalMultiRankComm(r, P, hub)`, and return the vector of per-rank results ordered `1:P`.

Defaults to cooperative `@async` tasks (`threaded=false`) for deterministic execution and
safety with `PoCSU2GPU`'s non-synchronized global Clebsch-Gordan / Wigner-6j caches even
when Julia runs with `JULIA_NUM_THREADS > 1`. If any rank throws an exception, all peer
mailboxes and collectives are aborted immediately to prevent deadlocks.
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
# 5. Distributed Backend Struct Declarations (Implemented in Package Extensions)
# ==============================================================================

"""
    MPICommBackend <: AbstractCommBackend

MPI communicator wrapper implemented in package extension `DMRGSU2GPUMPIExt` (`using MPI`).
Construct via `make_mpi_comm(; mpi_comm=MPI.COMM_WORLD, bind_cuda_device=true)`.
"""
struct MPICommBackend <: AbstractCommBackend
    comm_handle::Any
    rank::Int
    nprocs::Int
    local_rank::Int
    cuda_aware::Bool
end

comm_rank(c::MPICommBackend) = c.rank
comm_size(c::MPICommBackend) = c.nprocs

"""
    NCCLCommBackend <: AbstractCommBackend

NVIDIA multi-GPU communicator combining MPI control-plane metadata exchange with
device-resident NCCL data-plane arena transfers on dual CUDA streams `(s_comp, s_comm)`.
Implemented in package extension `DMRGSU2GPUNCCLExt` (`using CUDA, MPI, NCCL`).
Construct via `make_nccl_comm(; mpi_comm=MPI.COMM_WORLD)` and release explicitly via
`destroy_comm!(comm)`.
"""
mutable struct NCCLCommBackend <: AbstractCommBackend
    mpi_comm::Any
    nccl_comm::Any
    rank::Int
    nprocs::Int
    local_rank::Int
    s_comp::Any
    s_comm::Any
end

comm_rank(c::NCCLCommBackend) = c.rank
comm_size(c::NCCLCommBackend) = c.nprocs
