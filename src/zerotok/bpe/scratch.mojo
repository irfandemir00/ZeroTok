# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Reusable working memory and direct-mapped chunk cache for BPE encoding."""

from std.collections import List

from ..common.bytes import bytes_equal_simd

comptime HYBRID_THRESHOLD = 64
comptime MAX_RANK = 1 << 60
comptime MAX_RANK_32: Int32 = 0x7FFFFFFF
comptime CHUNK_CACHE_SIZE = 4096
comptime CHUNK_CACHE_MASK = CHUNK_CACHE_SIZE - 1
comptime CHUNK_CACHE_MAX_BYTES = 128
comptime CHUNK_CACHE_MAX_TOKENS = 65536


@fieldwise_init
struct CacheSlot(Copyable, ImplicitlyCopyable, Movable):
    """Compact 32-byte direct-mapped chunk cache entry stored in AoS layout.

    Validity requires `entry.gen == scratch.cache_generation` and an exact
    byte comparison against `data[src_start : src_start + src_len]`.
    """

    var hash: UInt64
    var gen: Int32
    var src_start: Int32
    var src_len: Int32
    var tok_off: Int32
    var tok_len: Int32


struct BpeScratch(Movable):
    """Reusable per-thread scratchpad and direct-mapped chunk cache for BPE encoding.

    Pre-allocates short-chunk arrays, doubly-linked list / binary min-heap buffers
    for long chunks, and a generation-stamped chunk cache so repeated `encode*` calls
    avoid heap reallocations. Not thread-safe across concurrent callers; give each
    thread its own `BpeScratch` or `EncodeContext`.
    """

    # Short-chunk boundary arrays (fallback for chunks > 120 bytes)
    var parts_pos: List[Int]
    var parts_rank: List[Int]
    var exp_tok_ids: List[Int]
    var exp_pair_results: List[Int]

    # Long-chunk doubly linked list + binary min-heap arrays
    var node_start: List[Int]
    var node_end: List[Int]
    var node_prev: List[Int]
    var node_next: List[Int]
    var node_alive: List[Bool]
    var node_tok_id: List[Int]

    var heap_rank: List[Int]
    var heap_left: List[Int]
    var heap_right: List[Int]
    var heap_end: List[Int]
    var heap_result_id: List[Int]

    # Per-call direct-mapped cache for multi-token chunks (O(1) reset via generation)
    var cache_slots: List[CacheSlot]
    var cache_tokens: List[Int]
    var cache_generation: Int32

    def __init__(out self):
        """Pre-allocate short-chunk, linked-list, min-heap, and chunk-cache buffers.

        Reserves initial capacities for short-chunk (`HYBRID_THRESHOLD + 4`) and
        long-chunk (`256`) worklists, allocates `CHUNK_CACHE_SIZE` zero-stamped
        `CacheSlot` entries, and initializes `cache_generation` to `1`.
        """
        self.parts_pos = List[Int](capacity=HYBRID_THRESHOLD + 4)
        self.parts_rank = List[Int](capacity=HYBRID_THRESHOLD + 4)
        self.exp_tok_ids = List[Int](capacity=HYBRID_THRESHOLD + 4)
        self.exp_pair_results = List[Int](capacity=HYBRID_THRESHOLD + 4)

        self.node_start = List[Int](capacity=256)
        self.node_end = List[Int](capacity=256)
        self.node_prev = List[Int](capacity=256)
        self.node_next = List[Int](capacity=256)
        self.node_alive = List[Bool](capacity=256)
        self.node_tok_id = List[Int](capacity=256)

        self.heap_rank = List[Int](capacity=256)
        self.heap_left = List[Int](capacity=256)
        self.heap_right = List[Int](capacity=256)
        self.heap_end = List[Int](capacity=256)
        self.heap_result_id = List[Int](capacity=256)

        self.cache_slots = List[CacheSlot](
            length=CHUNK_CACHE_SIZE,
            fill=CacheSlot(UInt64(0), 0, 0, 0, 0, 0),
        )
        self.cache_tokens = List[Int](capacity=4096)
        self.cache_generation = 1

    def reset_chunk_cache(mut self):
        """Invalidate all cached multi-token chunks in O(1) amortized time.

        Increments `cache_generation` without zeroing `cache_slots`. When
        `cache_generation` reaches `Int32` max (`0x7FFFFFFF`), clears all slot
        generations and resets `cache_generation` to `1` to prevent wraparound collisions.
        """
        if self.cache_generation == 0x7FFFFFFF:
            for i in range(CHUNK_CACHE_SIZE):
                self.cache_slots[i].gen = 0
            self.cache_generation = 1
        else:
            self.cache_generation += 1
        self.cache_tokens.clear()


@always_inline
def lookup_chunk_cache(
    scratch: BpeScratch,
    data: Span[mut=False, UInt8, _],
    chunk: Span[mut=False, UInt8, _],
    h: UInt64,
    slot: Int,
) -> Tuple[Bool, Int, Int]:
    """Probe the direct-mapped chunk cache at `slot` for `chunk`.

    Verifies generation tag, 64-bit hash, length, and exact SIMD byte equality
    against `data` to eliminate hash-collision false positives.

    Args:
        scratch: Per-thread BPE scratchpad owning the cache table.
        data: Full input buffer containing previously cached chunk bytes.
        chunk: Candidate pre-tokenized chunk slice.
        h: Precomputed 64-bit hash of `chunk`.
        slot: Direct-mapped index (`Int(h) & CHUNK_CACHE_MASK`).

    Returns:
        Tuple `(hit, tok_off, tok_len)` where `tok_off` and `tok_len` index into
        `scratch.cache_tokens` when `hit` is True.
    """
    var entry = scratch.cache_slots[slot]
    var chunk_len = len(chunk)
    if (
        entry.gen == scratch.cache_generation
        and entry.hash == h
        and Int(entry.src_len) == chunk_len
    ):
        var s_start = Int(entry.src_start)
        if bytes_equal_simd(data[s_start : s_start + chunk_len], chunk):
            return (True, Int(entry.tok_off), Int(entry.tok_len))
    return (False, 0, 0)


@always_inline
def store_chunk_cache(
    mut scratch: BpeScratch,
    slot: Int,
    h: UInt64,
    src_start: Int,
    src_len: Int,
    tokens: Span[Int, _],
):
    """Store encoded token IDs for a chunk into the direct-mapped chunk cache.

    No-ops safely if appending `tokens` would exceed `CHUNK_CACHE_MAX_TOKENS`
    to bound per-call scratch memory growth.

    Args:
        scratch: Per-thread BPE scratchpad to update.
        slot: Direct-mapped slot index (`Int(h) & CHUNK_CACHE_MASK`).
        h: Precomputed 64-bit hash of the source chunk.
        src_start: Byte offset of the chunk within the current input buffer.
        src_len: Byte length of the chunk (`<= CHUNK_CACHE_MAX_BYTES`).
        tokens: Encoded token IDs produced for this chunk.
    """
    var produced = len(tokens)
    var t_off = len(scratch.cache_tokens)
    if t_off + produced > CHUNK_CACHE_MAX_TOKENS:
        return
    for k in range(produced):
        scratch.cache_tokens.append(tokens[k])
    scratch.cache_slots[slot] = CacheSlot(
        h,
        scratch.cache_generation,
        Int32(src_start),
        Int32(src_len),
        Int32(t_off),
        Int32(produced),
    )
