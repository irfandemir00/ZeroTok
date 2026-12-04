# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""SIMD byte search/comparison, ASCII detection, hashing, and bit-level helpers."""

from std.bit import count_trailing_zeros
from std.memory import pack_bits
from std.sys import simd_width_of

comptime SIMD_U8_WIDTH = simd_width_of[DType.uint8]()


@always_inline
def first_true_lane(mask: SIMD[DType.bool, SIMD_U8_WIDTH]) -> Int:
    """Return the lowest active lane index in a boolean SIMD mask.

    Args:
        mask: Boolean SIMD vector of width `SIMD_U8_WIDTH`.

    Returns:
        Zero-based index of the first `True` lane, or `SIMD_U8_WIDTH` if none are set.
    """
    comptime if SIMD_U8_WIDTH == 16:
        return Int(count_trailing_zeros(pack_bits[DType.uint16](mask)))
    elif SIMD_U8_WIDTH == 32:
        return Int(count_trailing_zeros(pack_bits[DType.uint32](mask)))
    elif SIMD_U8_WIDTH == 64:
        return Int(count_trailing_zeros(pack_bits[DType.uint64](mask)))
    else:
        for lane in range(SIMD_U8_WIDTH):
            if mask[lane]:
                return lane
        return SIMD_U8_WIDTH


def find_byte_simd(data: Span[UInt8, _], start: Int, target: UInt8) -> Int:
    """Find the first occurrence of `target` in `data` at or after `start`.

    Uses `SIMD_U8_WIDTH` vector comparisons followed by a scalar tail. Runs in O(n)
    time with zero heap allocations.

    Args:
        data: Input byte span to scan.
        start: Non-negative starting byte offset; values `>= len(data)` return -1.
        target: Byte value to locate.

    Returns:
        Byte index `>= start` of the first match, or -1 if absent.
    """
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()
    var target_vec = SIMD[DType.uint8, SIMD_U8_WIDTH](target)

    while i + SIMD_U8_WIDTH <= n:
        var chunk = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var matches = chunk.eq(target_vec)
        if matches.reduce_or():
            return i + first_true_lane(matches)
        i += SIMD_U8_WIDTH

    while i < n:
        if data[i] == target:
            return i
        i += 1
    return -1


def is_ascii_simd(data: Span[UInt8, _]) -> Bool:
    """Return True if every byte in `data` is 7-bit ASCII (`< 0x80`).

    Uses SIMD bitwise OR accumulation across `SIMD_U8_WIDTH`-byte chunks with a
    scalar tail check. Empty spans return True. Runs in O(n) time and O(1) space.

    Args:
        data: Byte span to inspect.

    Returns:
        True when no byte has its high bit (`0x80`) set; False otherwise.
    """
    var n = len(data)
    var ptr = data.unsafe_ptr()
    var acc = SIMD[DType.uint8, SIMD_U8_WIDTH](0)
    var i = 0
    while i + SIMD_U8_WIDTH <= n:
        acc |= ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        i += SIMD_U8_WIDTH
    if (acc.reduce_or() & 0x80) != 0:
        return False
    while i < n:
        if ptr.unsafe_offset(i)[] >= 0x80:
            return False
        i += 1
    return True


@always_inline
def pack_short_bytes(data: Span[UInt8, _]) -> UInt64:
    """Pack `1 <= len(data) <= 8` bytes into a little-endian `UInt64` without OOB reads.

    Uses exact-size overlapping-free loads (1/2/4/8-byte) to avoid reading past
    the end of `data`. Lengths `0` or `> 8` return `0`.
    """
    var n = len(data)
    var p = data.unsafe_ptr()
    if n == 8:
        return p.unsafe_bitcast[UInt64]().unsafe_load()
    if n >= 4:
        var lo = UInt64(p.unsafe_bitcast[UInt32]().unsafe_load())
        if n == 4:
            return lo
        if n == 5:
            return lo | (UInt64(p.unsafe_offset(4)[]) << 32)
        if n == 6:
            return lo | (UInt64(p.unsafe_offset(4).unsafe_bitcast[UInt16]().unsafe_load()) << 32)
        return (
            lo
            | (UInt64(p.unsafe_offset(4).unsafe_bitcast[UInt16]().unsafe_load()) << 32)
            | (UInt64(p.unsafe_offset(6)[]) << 48)
        )
    if n == 3:
        return (
            UInt64(p.unsafe_bitcast[UInt16]().unsafe_load())
            | (UInt64(p.unsafe_offset(2)[]) << 16)
        )
    if n == 2:
        return UInt64(p.unsafe_bitcast[UInt16]().unsafe_load())
    if n == 1:
        return UInt64(p[])
    return UInt64(0)


def bytes_equal_simd(
    a: Span[mut=False, UInt8, _], b: Span[mut=False, UInt8, _]
) -> Bool:
    """Compare two byte spans for exact equality using packed word and SIMD loads.

    Handles short spans (`<= 8` bytes) via single-word comparison and longer spans
    via `SIMD_U8_WIDTH` vector loads without out-of-bounds reads.

    Args:
        a: First immutable byte span.
        b: Second immutable byte span.

    Returns:
        True if both spans have identical length and byte contents.
    """
    var n = len(a)
    if n != len(b):
        return False
    if n == 0:
        return True
    if n <= 8:
        return pack_short_bytes(a) == pack_short_bytes(b)

    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    if n < SIMD_U8_WIDTH:
        var i = 0
        while i + 8 <= n:
            if (
                pa.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
                != pb.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
            ):
                return False
            i += 8
        return (
            pa.unsafe_offset(n - 8).unsafe_bitcast[UInt64]().unsafe_load()
            == pb.unsafe_offset(n - 8).unsafe_bitcast[UInt64]().unsafe_load()
        )

    var i = 0
    while i + SIMD_U8_WIDTH <= n:
        var va = pa.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var vb = pb.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        if va.ne(vb).reduce_or():
            return False
        i += SIMD_U8_WIDTH

    while i + 8 <= n:
        if (
            pa.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
            != pb.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
        ):
            return False
        i += 8

    while i < n:
        if a[i] != b[i]:
            return False
        i += 1
    return True


@always_inline
def hash_short_packed(packed: UInt64, length: Int) -> UInt64:
    """Compute a 64-bit SplitMix64 avalanche hash for a packed short byte key.

    Mixes `length` into `packed` prior to finalization so keys sharing trailing
    zero bytes remain distinct. Intended for `1 <= length <= 8`.
    """
    var h = packed ^ (UInt64(length) * UInt64(0x9E3779B97F4A7C15))
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def hash_bytes(data: Span[UInt8, _]) -> UInt64:
    """Compute a 64-bit word-at-a-time hash with SplitMix64 avalanche finalization.

    Uses `hash_short_packed` for spans `<= 8` bytes and 8-byte unaligned loads
    for longer spans (never reads out of bounds). Suitable for power-of-two masked
    open-addressed hash tables.
    """
    var n = len(data)
    if n == 0:
        return UInt64(0x9E3779B97F4A7C15)
    if n <= 8:
        return hash_short_packed(pack_short_bytes(data), n)

    var ptr = data.unsafe_ptr()
    var h = UInt64(n) * UInt64(0x9E3779B97F4A7C15)
    var i = 0
    while i + 8 <= n:
        var w = ptr.unsafe_offset(i).unsafe_bitcast[UInt64]().unsafe_load()
        h = (h ^ w) * UInt64(0x9E3779B97F4A7C15)
        h ^= h >> 32
        i += 8
    if i < n:
        var tail = ptr.unsafe_offset(n - 8).unsafe_bitcast[UInt64]().unsafe_load()
        h = (h ^ tail) * UInt64(0x9E3779B97F4A7C15)
    # SplitMix64 finalizer for strong low-bit mixing on power-of-two table masks.
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def next_power_of_two(n: Int) -> Int:
    """Return the smallest power of two greater than or equal to `n` (minimum 16).

    Non-positive inputs clamp cleanly to `16`.
    """
    var cap = 16
    while cap < n:
        cap <<= 1
    return cap


def hash_pair(key: UInt64) -> UInt64:
    """Compute a 64-bit SplitMix64 hash for a packed `(left_id, right_id)` pair key.

    Provides uniform low-bit distribution for power-of-two merge lookup tables.
    """
    var h = key + UInt64(0x9E3779B97F4A7C15)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def pack_pair(left_id: Int, right_id: Int) -> UInt64:
    """Pack two 32-bit token IDs into a single 64-bit merge lookup key.

    Truncates each ID to `UInt32`; callers must pass non-negative 32-bit token IDs.
    """
    return (UInt64(UInt32(left_id)) << 32) | UInt64(UInt32(right_id))
