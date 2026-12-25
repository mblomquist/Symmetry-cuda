# Physically aligned byte-backed arena for SU(2) multiplicity blocks.
#
# Resolves [BLOCKER-3]:
# - Enforces physical pointer alignment `(UInt(pointer(arena)) + byte_offset) % align == 0`
#   where `align = lcm(req_align, sizeof(T))` (not merely relative offset alignment).
# - On CPU, allocates physically aligned memory via `posix_memalign` (freed cleanly via
#   `Libc.free` in the finalizer) so even base pointer alignment matches GPU cuMemAlloc guarantees.
# - Provides explicit bounds checks, NaN poisoning for runtime wave-beta tests, and
#   non-aliasing assertions.

const DEFAULT_GPU_ALIGNMENT = 128

"""
    effective_alignment(req_align::Int, ::Type{T}) -> Int

Return `lcm(req_align, sizeof(T))`, guaranteeing every aligned byte offset is both
physically aligned to `req_align` and an exact element boundary for `T`.
"""
function effective_alignment(req_align::Int, ::Type{T}) where {T}
    req_align >= 1 || throw(ArgumentError("req_align must be >= 1, got $req_align"))
    return lcm(req_align, sizeof(T))
end

@inline function align_up(nbytes::Int, align::Int)
    rem_b = nbytes % align
    return rem_b == 0 ? nbytes : nbytes + (align - rem_b)
end

"""
    AlignedArena{T}

Physically aligned flat byte arena owning a `Vector{UInt8}` view backed by `posix_memalign`
(when `nbytes > 0`) or an empty `Vector{UInt8}` (when `nbytes == 0`).
"""
mutable struct AlignedArena{T}
    raw_ptr::Ptr{UInt8}
    bytes::Vector{UInt8}
    nbytes::Int
    align_bytes::Int
    owns_raw::Bool

    function AlignedArena{T}(nbytes::Int; req_align::Int=DEFAULT_GPU_ALIGNMENT, zero_init::Bool=true) where {T}
        nbytes >= 0 || throw(ArgumentError("nbytes must be >= 0"))
        eff_align = effective_alignment(req_align, T)
        if nbytes == 0
            return new{T}(Ptr{UInt8}(C_NULL), UInt8[], 0, eff_align, false)
        end
        # posix_memalign requires alignment to be a power of 2 and multiple of sizeof(Ptr{Cvoid}).
        # If eff_align is not a power of 2 (e.g. 384 for 24-byte Dual), allocate with over-alignment
        # or power-of-2 base >= 128 and verify physical alignment.
        pow2_align = nextpow(2, max(eff_align, sizeof(Ptr{Cvoid})))
        ptr_ref = Ref{Ptr{Cvoid}}(C_NULL)
        rc = ccall(:posix_memalign, Cint, (Ref{Ptr{Cvoid}}, Csize_t, Csize_t), ptr_ref, Csize_t(pow2_align), Csize_t(nbytes))
        rc == 0 || throw(OutOfMemoryError())
        raw = Ptr{UInt8}(ptr_ref[])
        # Wrap without Julia GC freeing raw; we own raw via explicit finalizer calling Libc.free.
        vec = unsafe_wrap(Vector{UInt8}, raw, nbytes; own=false)
        if zero_init
            fill!(vec, 0x00)
        end
        arena = new{T}(raw, vec, nbytes, eff_align, true)
        finalizer(arena) do a
            if a.owns_raw && a.raw_ptr != C_NULL
                Libc.free(a.raw_ptr)
                a.raw_ptr = Ptr{UInt8}(C_NULL)
                a.owns_raw = false
            end
        end
        return arena
    end
end

Base.sizeof(a::AlignedArena) = a.nbytes
Base.pointer(a::AlignedArena) = a.nbytes == 0 ? Ptr{UInt8}(C_NULL) : pointer(a.bytes)

"""
    assert_physical_alignment(buf::AbstractVector{UInt8}, byte_offset::Int, block_bytes::Int, align::Int)

Validate physical pointer alignment `(UInt(pointer(buf)) + byte_offset) % align == 0`
and strict arena bounds `0 <= byte_offset` and `byte_offset + block_bytes <= length(buf)`.
Rejects misaligned `SubArray` views cleanly.
"""
function assert_physical_alignment(buf::AbstractVector{UInt8}, byte_offset::Int, block_bytes::Int, align::Int)
    byte_offset >= 0 || throw(BoundsError("Negative byte_offset $byte_offset"))
    block_bytes >= 0 || throw(ArgumentError("Negative block_bytes $block_bytes"))
    byte_offset + block_bytes <= length(buf) ||
        throw(BoundsError("Block [$byte_offset, $(byte_offset + block_bytes)) exceeds arena length $(length(buf))"))
    if block_bytes == 0
        return true
    end
    phys_addr = UInt(pointer(buf)) + UInt(byte_offset)
    phys_addr % UInt(align) == 0 ||
        throw(ArgumentError("Physical alignment violation: addr=0x$(string(phys_addr, base=16)) not divisible by $align bytes"))
    return true
end

function assert_physical_alignment(a::AlignedArena, byte_offset::Int, block_bytes::Int)
    return assert_physical_alignment(a.bytes, byte_offset, block_bytes, a.align_bytes)
end

"""
    block_array(a::AlignedArena{T}, byte_offset::Int, dims::Tuple{Vararg{Int}}) -> Array{T}

Return a zero-copy reshaped view (backed by `a.bytes`) of type `T` at `byte_offset`.
Always asserts physical alignment and arena bounds first.
"""
function block_array(a::AlignedArena{T}, byte_offset::Int, dims::Tuple{Vararg{Int}}) where {T}
    nelems = prod(dims)
    nbytes = nelems * sizeof(T)
    assert_physical_alignment(a, byte_offset, nbytes)
    if nelems == 0
        return Array{T}(undef, dims...)
    end
    byte_slice = view(a.bytes, (byte_offset + 1):(byte_offset + nbytes))
    typed_vec = reinterpret(T, byte_slice)
    return reshape(typed_vec, dims)
end

"""Zero-fill a specific block `[byte_offset, byte_offset + nbytes)` in `a`."""
function zero_block!(a::AlignedArena{T}, byte_offset::Int, nelems::Int) where {T}
    nbytes = nelems * sizeof(T)
    assert_physical_alignment(a, byte_offset, nbytes)
    nbytes == 0 && return a
    fill!(view(a.bytes, (byte_offset + 1):(byte_offset + nbytes)), 0x00)
    return a
end

"""Poison the entire arena (including all padding bytes) with `NaN` (or `NaN + NaN*im`) to catch stale reads or beta=1 bugs."""
function poison_nan!(a::AlignedArena{T}) where {T<:AbstractFloat}
    a.nbytes == 0 && return a
    n_elems = a.nbytes ÷ sizeof(T)
    v = reinterpret(T, view(a.bytes, 1:(n_elems * sizeof(T))))
    fill!(v, T(NaN))
    return a
end

function poison_nan!(a::AlignedArena{Complex{R}}) where {R<:AbstractFloat}
    a.nbytes == 0 && return a
    n_elems = a.nbytes ÷ sizeof(Complex{R})
    v = reinterpret(Complex{R}, view(a.bytes, 1:(n_elems * sizeof(Complex{R}))))
    fill!(v, Complex{R}(NaN, NaN))
    return a
end

"""Check that two arenas do not share or overlap physical memory spans."""
function arenas_overlap(a::AlignedArena, b::AlignedArena)
    (a.nbytes == 0 || b.nbytes == 0) && return false
    a_lo = UInt(pointer(a))
    a_hi = a_lo + UInt(a.nbytes)
    b_lo = UInt(pointer(b))
    b_hi = b_lo + UInt(b.nbytes)
    return (a_lo < b_hi) && (b_lo < a_hi)
end
