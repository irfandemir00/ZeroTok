"""Reusable working memory and direct-mapped chunk cache for BPE encoding."""

from std.collections import List

from ..common.bytes import bytes_equal_simd

comptime HYBRID_THRESHOLD = 64
comptime MAX_RANK = 1 << 60
comptime CHUNK_CACHE_SIZE = 1024
comptime CHUNK_CACHE_MASK = CHUNK_CACHE_SIZE - 1
comptime CHUNK_CACHE_MAX_BYTES = 128


struct BpeScratch(Movable):
    """Reusable working memory and direct-mapped chunk cache for BPE encoding."""

    # Short-chunk boundary arrays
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
    var cache_gen: List[Int]
    var cache_hash: List[UInt64]
    var cache_src_start: List[Int]
    var cache_src_len: List[Int]
    var cache_tok_off: List[Int]
    var cache_tok_len: List[Int]
    var cache_tokens: List[Int]
    var cache_generation: Int

    def __init__(out self):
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

        self.cache_gen = List[Int](length=CHUNK_CACHE_SIZE, fill=0)
        self.cache_hash = List[UInt64](length=CHUNK_CACHE_SIZE, fill=UInt64(0))
        self.cache_src_start = List[Int](length=CHUNK_CACHE_SIZE, fill=0)
        self.cache_src_len = List[Int](length=CHUNK_CACHE_SIZE, fill=0)
        self.cache_tok_off = List[Int](length=CHUNK_CACHE_SIZE, fill=0)
        self.cache_tok_len = List[Int](length=CHUNK_CACHE_SIZE, fill=0)
        self.cache_tokens = List[Int](capacity=2048)
        self.cache_generation = 1

    def reset_chunk_cache(mut self):
        """Invalidate all cached multi-token chunks in O(1) without touching table slots."""
        self.cache_generation += 1
        self.cache_tokens.clear()


def lookup_chunk_cache(
    scratch: BpeScratch,
    data: Span[mut=False, UInt8, _],
    chunk: Span[mut=False, UInt8, _],
    h: UInt64,
    slot: Int,
) -> Tuple[Bool, Int, Int]:
    """Check direct-mapped chunk cache; returns `(hit, tok_off, tok_len)`."""
    var chunk_len = len(chunk)
    if (
        scratch.cache_gen[slot] == scratch.cache_generation
        and scratch.cache_hash[slot] == h
        and scratch.cache_src_len[slot] == chunk_len
    ):
        var s_start = scratch.cache_src_start[slot]
        if bytes_equal_simd(data[s_start : s_start + chunk_len], chunk):
            return (True, scratch.cache_tok_off[slot], scratch.cache_tok_len[slot])
    return (False, 0, 0)


def store_chunk_cache(
    mut scratch: BpeScratch,
    slot: Int,
    h: UInt64,
    src_start: Int,
    src_len: Int,
    tokens: Span[Int, _],
):
    """Store encoded token slice for a chunk in the direct-mapped chunk cache."""
    var produced = len(tokens)
    var t_off = len(scratch.cache_tokens)
    for k in range(produced):
        scratch.cache_tokens.append(tokens[k])
    scratch.cache_gen[slot] = scratch.cache_generation
    scratch.cache_hash[slot] = h
    scratch.cache_src_start[slot] = src_start
    scratch.cache_src_len[slot] = src_len
    scratch.cache_tok_off[slot] = t_off
    scratch.cache_tok_len[slot] = produced
