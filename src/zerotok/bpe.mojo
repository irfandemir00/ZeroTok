"""Hybrid BPE merge engine: O(1) whole-chunk fast path, in-place short scan, and min-heap long path."""

from std.collections import List

from .vocab import Vocab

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


def _pair_rank(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    start: Int,
    end: Int,
) -> Int:
    var r = vocab.lookup(chunk[start:end])
    if r >= 0:
        return r
    return MAX_RANK


def bpe_encode_short(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """In-place tiktoken-style linear BPE merge for short chunks."""
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.lookup(chunk)
        if tid >= 0:
            out_tokens.append(tid)
        return

    scratch.parts_pos.clear()
    scratch.parts_rank.clear()

    for i in range(n + 1):
        scratch.parts_pos.append(i)
        scratch.parts_rank.append(MAX_RANK)

    for i in range(n - 1):
        scratch.parts_rank[i] = _pair_rank(vocab, chunk, i, i + 2)

    var num_parts = n  # Number of active token parts (parts_pos has num_parts + 1 entries)
    while num_parts > 1:
        var min_rank = MAX_RANK
        var min_idx = -1
        for i in range(num_parts - 1):
            var r = scratch.parts_rank[i]
            if r < min_rank:
                min_rank = r
                min_idx = i

        if min_rank == MAX_RANK or min_idx < 0:
            break

        # Merge part `min_idx` with `min_idx + 1` by removing boundary at `min_idx + 1`.
        var remove_at = min_idx + 1
        for k in range(remove_at, num_parts):
            scratch.parts_pos[k] = scratch.parts_pos[k + 1]
            scratch.parts_rank[k] = scratch.parts_rank[k + 1]
        num_parts -= 1

        # Recompute merge ranks for affected neighbors.
        if min_idx > 0:
            scratch.parts_rank[min_idx - 1] = _pair_rank(
                vocab,
                chunk,
                scratch.parts_pos[min_idx - 1],
                scratch.parts_pos[min_idx + 1],
            )
        if min_idx + 1 < num_parts:
            scratch.parts_rank[min_idx] = _pair_rank(
                vocab,
                chunk,
                scratch.parts_pos[min_idx],
                scratch.parts_pos[min_idx + 2],
            )
        else:
            scratch.parts_rank[min_idx] = MAX_RANK

    for i in range(num_parts):
        var tid = vocab.lookup(
            chunk[scratch.parts_pos[i] : scratch.parts_pos[i + 1]]
        )
        if tid >= 0:
            out_tokens.append(tid)


def _heap_less(scratch: BpeScratch, a: Int, b: Int) -> Bool:
    """Compare heap entries by `(rank, left_start_offset)` for deterministic left-to-right ties."""
    var ra = scratch.heap_rank[a]
    var rb = scratch.heap_rank[b]
    if ra != rb:
        return ra < rb
    return scratch.node_start[scratch.heap_left[a]] < scratch.node_start[
        scratch.heap_left[b]
    ]


def _heap_swap(mut scratch: BpeScratch, a: Int, b: Int):
    var tr = scratch.heap_rank[a]
    scratch.heap_rank[a] = scratch.heap_rank[b]
    scratch.heap_rank[b] = tr

    var tl = scratch.heap_left[a]
    scratch.heap_left[a] = scratch.heap_left[b]
    scratch.heap_left[b] = tl

    var tri = scratch.heap_right[a]
    scratch.heap_right[a] = scratch.heap_right[b]
    scratch.heap_right[b] = tri

    var te = scratch.heap_end[a]
    scratch.heap_end[a] = scratch.heap_end[b]
    scratch.heap_end[b] = te


def _heap_push(
    mut scratch: BpeScratch, rank: Int, left: Int, right: Int, end_pos: Int
):
    var idx = len(scratch.heap_rank)
    scratch.heap_rank.append(rank)
    scratch.heap_left.append(left)
    scratch.heap_right.append(right)
    scratch.heap_end.append(end_pos)

    while idx > 0:
        var parent = (idx - 1) >> 1
        if _heap_less(scratch, idx, parent):
            _heap_swap(scratch, idx, parent)
            idx = parent
        else:
            break


def _heap_pop(mut scratch: BpeScratch) -> Tuple[Int, Int, Int, Int]:
    var rank = scratch.heap_rank[0]
    var left = scratch.heap_left[0]
    var right = scratch.heap_right[0]
    var end_pos = scratch.heap_end[0]

    var last = len(scratch.heap_rank) - 1
    if last > 0:
        scratch.heap_rank[0] = scratch.heap_rank[last]
        scratch.heap_left[0] = scratch.heap_left[last]
        scratch.heap_right[0] = scratch.heap_right[last]
        scratch.heap_end[0] = scratch.heap_end[last]

    _ = scratch.heap_rank.pop()
    _ = scratch.heap_left.pop()
    _ = scratch.heap_right.pop()
    _ = scratch.heap_end.pop()

    var heap_len = len(scratch.heap_rank)
    var idx = 0
    while True:
        var lchild = (idx << 1) + 1
        if lchild >= heap_len:
            break
        var smallest = lchild
        var rchild = lchild + 1
        if rchild < heap_len and _heap_less(scratch, rchild, lchild):
            smallest = rchild
        if _heap_less(scratch, smallest, idx):
            _heap_swap(scratch, idx, smallest)
            idx = smallest
        else:
            break

    return (rank, left, right, end_pos)


def bpe_encode_long_heap(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """O(n log n) BPE merge using array-backed doubly linked list + binary min-heap."""
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.lookup(chunk)
        if tid >= 0:
            out_tokens.append(tid)
        return

    scratch.node_start.clear()
    scratch.node_end.clear()
    scratch.node_prev.clear()
    scratch.node_next.clear()
    scratch.node_alive.clear()
    scratch.heap_rank.clear()
    scratch.heap_left.clear()
    scratch.heap_right.clear()
    scratch.heap_end.clear()

    scratch.node_start.reserve(n)
    scratch.node_end.reserve(n)
    scratch.node_prev.reserve(n)
    scratch.node_next.reserve(n)
    scratch.node_alive.reserve(n)

    for i in range(n):
        scratch.node_start.append(i)
        scratch.node_end.append(i + 1)
        scratch.node_prev.append(i - 1)
        scratch.node_next.append(i + 1 if i + 1 < n else -1)
        scratch.node_alive.append(True)

    for i in range(n - 1):
        var r = vocab.lookup(chunk[i : i + 2])
        if r >= 0:
            _heap_push(scratch, r, i, i + 1, i + 2)

    while len(scratch.heap_rank) > 0:
        var top = _heap_pop(scratch)
        var left = top[1]
        var right = top[2]
        var expected_end = top[3]

        # Lazy invalidation check: ensure pair is still alive, adjacent, and unmerged.
        if (
            not scratch.node_alive[left]
            or scratch.node_next[left] != right
            or right < 0
            or not scratch.node_alive[right]
            or scratch.node_end[right] != expected_end
        ):
            continue

        # Merge `right` into `left`.
        var next_after = scratch.node_next[right]
        scratch.node_end[left] = expected_end
        scratch.node_alive[right] = False
        scratch.node_next[left] = next_after
        if next_after != -1:
            scratch.node_prev[next_after] = left

        # Push updated neighbor pairs.
        var prev_node = scratch.node_prev[left]
        if prev_node != -1 and scratch.node_alive[prev_node]:
            var r_prev = vocab.lookup(
                chunk[scratch.node_start[prev_node] : expected_end]
            )
            if r_prev >= 0:
                _heap_push(scratch, r_prev, prev_node, left, expected_end)

        if next_after != -1 and scratch.node_alive[next_after]:
            var new_end = scratch.node_end[next_after]
            var r_next = vocab.lookup(chunk[scratch.node_start[left] : new_end])
            if r_next >= 0:
                _heap_push(scratch, r_next, left, next_after, new_end)

    var cur = 0
    while cur != -1:
        var tid = vocab.lookup(
            chunk[scratch.node_start[cur] : scratch.node_end[cur]]
        )
        if tid >= 0:
            out_tokens.append(tid)
        cur = scratch.node_next[cur]


def bpe_encode_explicit_short(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """In-place BPE merge using explicit `(left_id, right_id) -> (rank, result_id)` rules."""
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return

    scratch.exp_tok_ids.clear()
    scratch.parts_rank.clear()
    scratch.exp_pair_results.clear()

    for i in range(n):
        scratch.exp_tok_ids.append(vocab.byte_to_id[Int(chunk[i])])
        scratch.parts_rank.append(MAX_RANK)
        scratch.exp_pair_results.append(-1)

    for i in range(n - 1):
        var m = vocab.lookup_merge(
            scratch.exp_tok_ids[i], scratch.exp_tok_ids[i + 1]
        )
        if m[0] >= 0:
            scratch.parts_rank[i] = m[0]
            scratch.exp_pair_results[i] = m[1]

    var num_parts = n
    while num_parts > 1:
        var min_rank = MAX_RANK
        var min_idx = -1
        for i in range(num_parts - 1):
            var r = scratch.parts_rank[i]
            if r < min_rank:
                min_rank = r
                min_idx = i

        if min_rank == MAX_RANK or min_idx < 0:
            break

        scratch.exp_tok_ids[min_idx] = scratch.exp_pair_results[min_idx]
        var remove_at = min_idx + 1
        for k in range(remove_at, num_parts - 1):
            scratch.exp_tok_ids[k] = scratch.exp_tok_ids[k + 1]
            scratch.parts_rank[k] = scratch.parts_rank[k + 1]
            scratch.exp_pair_results[k] = scratch.exp_pair_results[k + 1]
        num_parts -= 1

        if min_idx > 0:
            var ml = vocab.lookup_merge(
                scratch.exp_tok_ids[min_idx - 1], scratch.exp_tok_ids[min_idx]
            )
            if ml[0] >= 0:
                scratch.parts_rank[min_idx - 1] = ml[0]
                scratch.exp_pair_results[min_idx - 1] = ml[1]
            else:
                scratch.parts_rank[min_idx - 1] = MAX_RANK
                scratch.exp_pair_results[min_idx - 1] = -1

        if min_idx + 1 < num_parts:
            var mr = vocab.lookup_merge(
                scratch.exp_tok_ids[min_idx], scratch.exp_tok_ids[min_idx + 1]
            )
            if mr[0] >= 0:
                scratch.parts_rank[min_idx] = mr[0]
                scratch.exp_pair_results[min_idx] = mr[1]
            else:
                scratch.parts_rank[min_idx] = MAX_RANK
                scratch.exp_pair_results[min_idx] = -1
        else:
            scratch.parts_rank[min_idx] = MAX_RANK
            scratch.exp_pair_results[min_idx] = -1

    for i in range(num_parts):
        var tid = scratch.exp_tok_ids[i]
        if tid >= 0:
            out_tokens.append(tid)


def _exp_heap_swap(mut scratch: BpeScratch, a: Int, b: Int):
    _heap_swap(scratch, a, b)
    var tres = scratch.heap_result_id[a]
    scratch.heap_result_id[a] = scratch.heap_result_id[b]
    scratch.heap_result_id[b] = tres


def _exp_heap_push(
    mut scratch: BpeScratch,
    rank: Int,
    left: Int,
    right: Int,
    end_pos: Int,
    result_id: Int,
):
    var idx = len(scratch.heap_rank)
    scratch.heap_rank.append(rank)
    scratch.heap_left.append(left)
    scratch.heap_right.append(right)
    scratch.heap_end.append(end_pos)
    scratch.heap_result_id.append(result_id)

    while idx > 0:
        var parent = (idx - 1) >> 1
        if _heap_less(scratch, idx, parent):
            _exp_heap_swap(scratch, idx, parent)
            idx = parent
        else:
            break


def _exp_heap_pop(mut scratch: BpeScratch) -> Tuple[Int, Int, Int, Int, Int]:
    var rank = scratch.heap_rank[0]
    var left = scratch.heap_left[0]
    var right = scratch.heap_right[0]
    var end_pos = scratch.heap_end[0]
    var result_id = scratch.heap_result_id[0]

    var last = len(scratch.heap_rank) - 1
    if last > 0:
        scratch.heap_rank[0] = scratch.heap_rank[last]
        scratch.heap_left[0] = scratch.heap_left[last]
        scratch.heap_right[0] = scratch.heap_right[last]
        scratch.heap_end[0] = scratch.heap_end[last]
        scratch.heap_result_id[0] = scratch.heap_result_id[last]

    _ = scratch.heap_rank.pop()
    _ = scratch.heap_left.pop()
    _ = scratch.heap_right.pop()
    _ = scratch.heap_end.pop()
    _ = scratch.heap_result_id.pop()

    var heap_len = len(scratch.heap_rank)
    var idx = 0
    while True:
        var lchild = (idx << 1) + 1
        if lchild >= heap_len:
            break
        var smallest = lchild
        var rchild = lchild + 1
        if rchild < heap_len and _heap_less(scratch, rchild, lchild):
            smallest = rchild
        if _heap_less(scratch, smallest, idx):
            _exp_heap_swap(scratch, idx, smallest)
            idx = smallest
        else:
            break

    return (rank, left, right, end_pos, result_id)


def bpe_encode_explicit_long_heap(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """O(n log n) explicit-merge BPE using doubly linked list + binary min-heap."""
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return

    scratch.node_start.clear()
    scratch.node_end.clear()
    scratch.node_prev.clear()
    scratch.node_next.clear()
    scratch.node_alive.clear()
    scratch.node_tok_id.clear()
    scratch.heap_rank.clear()
    scratch.heap_left.clear()
    scratch.heap_right.clear()
    scratch.heap_end.clear()
    scratch.heap_result_id.clear()

    scratch.node_start.reserve(n)
    scratch.node_end.reserve(n)
    scratch.node_prev.reserve(n)
    scratch.node_next.reserve(n)
    scratch.node_alive.reserve(n)
    scratch.node_tok_id.reserve(n)

    for i in range(n):
        scratch.node_start.append(i)
        scratch.node_end.append(i + 1)
        scratch.node_prev.append(i - 1)
        scratch.node_next.append(i + 1 if i + 1 < n else -1)
        scratch.node_alive.append(True)
        scratch.node_tok_id.append(vocab.byte_to_id[Int(chunk[i])])

    for i in range(n - 1):
        var m = vocab.lookup_merge(
            scratch.node_tok_id[i], scratch.node_tok_id[i + 1]
        )
        if m[0] >= 0:
            _exp_heap_push(scratch, m[0], i, i + 1, i + 2, m[1])

    while len(scratch.heap_rank) > 0:
        var top = _exp_heap_pop(scratch)
        var left = top[1]
        var right = top[2]
        var expected_end = top[3]
        var result_id = top[4]

        if (
            not scratch.node_alive[left]
            or scratch.node_next[left] != right
            or right < 0
            or not scratch.node_alive[right]
            or scratch.node_end[right] != expected_end
        ):
            continue

        var next_after = scratch.node_next[right]
        scratch.node_end[left] = expected_end
        scratch.node_tok_id[left] = result_id
        scratch.node_alive[right] = False
        scratch.node_next[left] = next_after
        if next_after != -1:
            scratch.node_prev[next_after] = left

        var prev_node = scratch.node_prev[left]
        if prev_node != -1 and scratch.node_alive[prev_node]:
            var mp = vocab.lookup_merge(
                scratch.node_tok_id[prev_node], scratch.node_tok_id[left]
            )
            if mp[0] >= 0:
                _exp_heap_push(
                    scratch, mp[0], prev_node, left, expected_end, mp[1]
                )

        if next_after != -1 and scratch.node_alive[next_after]:
            var new_end = scratch.node_end[next_after]
            var mn = vocab.lookup_merge(
                scratch.node_tok_id[left], scratch.node_tok_id[next_after]
            )
            if mn[0] >= 0:
                _exp_heap_push(
                    scratch, mn[0], left, next_after, new_end, mn[1]
                )

    var cur = 0
    while cur != -1:
        var tid = scratch.node_tok_id[cur]
        if tid >= 0:
            out_tokens.append(tid)
        cur = scratch.node_next[cur]


def bpe_encode_chunk_no_direct(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """Run hybrid BPE merge on `chunk` assuming whole-chunk vocab lookup already missed."""
    var n = len(chunk)
    if n == 0:
        return
    if vocab.has_explicit_merges:
        if n <= HYBRID_THRESHOLD:
            bpe_encode_explicit_short(vocab, chunk, out_tokens, scratch)
        else:
            bpe_encode_explicit_long_heap(vocab, chunk, out_tokens, scratch)
        return
    if n <= HYBRID_THRESHOLD:
        bpe_encode_short(vocab, chunk, out_tokens, scratch)
    else:
        bpe_encode_long_heap(vocab, chunk, out_tokens, scratch)


def bpe_encode_chunk(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """Encode a single pre-tokenized byte chunk using O(1) lookup or hybrid BPE."""
    var n = len(chunk)
    if n == 0:
        return

    if not vocab.has_explicit_merges:
        # Fast path: entire chunk is already a single vocabulary token (zero merges needed).
        var direct = vocab.lookup(chunk)
        if direct >= 0:
            out_tokens.append(direct)
            return

    bpe_encode_chunk_no_direct(vocab, chunk, out_tokens, scratch)
