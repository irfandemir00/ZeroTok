"""SIMD byte search/comparison, hashing, and bit-level helpers."""

from std.sys import simd_width_of

comptime SIMD_U8_WIDTH = simd_width_of[DType.uint8]()


def find_byte_simd(data: Span[UInt8, _], start: Int, target: UInt8) -> Int:
    """Find the first index >= `start` where `data[idx] == target`, or -1 if not found."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()
    var target_vec = SIMD[DType.uint8, SIMD_U8_WIDTH](target)

    while i + SIMD_U8_WIDTH <= n:
        var chunk = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var matches = chunk.eq(target_vec)
        if matches.reduce_or():
            for lane in range(SIMD_U8_WIDTH):
                if data[i + lane] == target:
                    return i + lane
        i += SIMD_U8_WIDTH

    while i < n:
        if data[i] == target:
            return i
        i += 1
    return -1


def bytes_equal_simd(
    a: Span[mut=False, UInt8, _], b: Span[mut=False, UInt8, _]
) -> Bool:
    """SIMD-accelerated equality check between two byte spans."""
    var n = len(a)
    if n != len(b):
        return False
    if n == 0:
        return True

    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var i = 0
    while i + SIMD_U8_WIDTH <= n:
        var va = pa.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var vb = pb.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        if va.ne(vb).reduce_or():
            return False
        i += SIMD_U8_WIDTH

    while i < n:
        if a[i] != b[i]:
            return False
        i += 1
    return True


def hash_bytes(data: Span[UInt8, _]) -> UInt64:
    """64-bit FNV-1a hash with splitmix64 avalanche finalizer for short BPE tokens."""
    var h = UInt64(0xCBF29CE484222325)
    var n = len(data)
    for i in range(n):
        h ^= UInt64(data[i])
        h *= UInt64(0x100000001B3)
    # SplitMix64 finalizer for strong low-bit mixing on power-of-two table masks.
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def next_power_of_two(n: Int) -> Int:
    """Return the smallest power of two >= `n` (minimum 16)."""
    var cap = 16
    while cap < n:
        cap <<= 1
    return cap


def hash_pair(key: UInt64) -> UInt64:
    """SplitMix64 hash for packed `(left_id, right_id)` pair keys."""
    var h = key + UInt64(0x9E3779B97F4A7C15)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def pack_pair(left_id: Int, right_id: Int) -> UInt64:
    """Pack two 32-bit token IDs into a single 64-bit merge lookup key."""
    return (UInt64(UInt32(left_id)) << 32) | UInt64(UInt32(right_id))
