# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Hybrid BPE merge algorithms (short linear scan & long min-heap) and dispatch."""

from std.collections import List

from ..vocab import Vocab
from .heap import exp_heap_pop, exp_heap_push, heap_pop, heap_push
from .scratch import HYBRID_THRESHOLD, MAX_RANK, MAX_RANK_32, BpeScratch

comptime STACK_SHORT_CAP = 120


@always_inline
def _pair_rank(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    start: Int,
    end: Int,
) -> Int:
    if end - start == 2:
        var b0 = chunk[start]
        var b1 = chunk[start + 1]
        if (b0 | b1) < 128:
            var r2 = vocab.lookup_pair2(b0, b1)
            return r2 if r2 >= 0 else MAX_RANK
    var r = vocab.lookup(chunk[start:end])
    if r >= 0:
        return r
    return MAX_RANK


@always_inline
def _pair_rank32(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    start: Int,
    end: Int,
) -> Int32:
    if end - start == 2:
        var b0 = chunk[start]
        var b1 = chunk[start + 1]
        if (b0 | b1) < 128:
            var r2 = vocab.lookup_pair2(b0, b1)
            return Int32(r2) if r2 >= 0 else MAX_RANK_32
    var r = vocab.lookup(chunk[start:end])
    if r >= 0:
        return Int32(r)
    return MAX_RANK_32


def _init_long_nodes(mut scratch: BpeScratch, n: Int):
    """Reset and populate doubly-linked list node arrays for `n` initial bytes."""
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


@always_inline
def _is_valid_merge_pair(
    scratch: BpeScratch, left: Int, right: Int, expected_end: Int
) -> Bool:
    """Lazy invalidation check: ensure pair is still alive, adjacent, and unmerged."""
    return (
        scratch.node_alive[left]
        and scratch.node_next[left] == right
        and right >= 0
        and scratch.node_alive[right]
        and scratch.node_end[right] == expected_end
    )


def _bpe_encode_short_stack(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
):
    """Stack-allocated in-place BPE merge for chunks `<= STACK_SHORT_CAP` bytes."""
    var n = len(chunk)
    var parts_pos = Array[Int32, STACK_SHORT_CAP + 2](fill=0)
    var parts_rank = Array[Int32, STACK_SHORT_CAP + 2](fill=MAX_RANK_32)
    var parts_id = Array[Int32, STACK_SHORT_CAP + 2](fill=-1)

    for i in range(n):
        parts_pos[i] = Int32(i)
        parts_id[i] = Int32(vocab.byte_to_id[Int(chunk[i])])
    parts_pos[n] = Int32(n)

    for i in range(n - 1):
        var b0 = chunk[i]
        var b1 = chunk[i + 1]
        var r = (
            vocab.lookup_pair2(b0, b1)
            if (b0 | b1) < 128
            else vocab.lookup(chunk[i : i + 2])
        )
        parts_rank[i] = Int32(r) if r >= 0 else MAX_RANK_32

    var num_parts = n
    while num_parts > 1:
        var min_rank = MAX_RANK_32
        var min_idx = -1
        for i in range(num_parts - 1):
            var r = parts_rank[i]
            if r < min_rank:
                min_rank = r
                min_idx = i

        if min_rank == MAX_RANK_32 or min_idx < 0:
            break

        # For rank==id vocabs, the winning merge rank IS the merged token's ID.
        parts_id[min_idx] = min_rank
        var remove_at = min_idx + 1
        for k in range(remove_at, num_parts):
            parts_pos[k] = parts_pos[k + 1]
            parts_rank[k] = parts_rank[k + 1]
            parts_id[k] = parts_id[k + 1]
        num_parts -= 1

        if min_idx > 0:
            parts_rank[min_idx - 1] = _pair_rank32(
                vocab,
                chunk,
                Int(parts_pos[min_idx - 1]),
                Int(parts_pos[min_idx + 1]),
            )
        if min_idx + 1 < num_parts:
            parts_rank[min_idx] = _pair_rank32(
                vocab,
                chunk,
                Int(parts_pos[min_idx]),
                Int(parts_pos[min_idx + 2]),
            )
        else:
            parts_rank[min_idx] = MAX_RANK_32

    for i in range(num_parts):
        var tid = Int(parts_id[i])
        if tid >= 0:
            out_tokens.append(tid)


def bpe_encode_short(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """In-place linear-scan BPE merge for short byte chunks.

    Uses zero-heap stack arrays when `len(chunk) <= STACK_SHORT_CAP` and falls back
    to `scratch` buffers otherwise. Assumes rank == token ID (`not vocab.has_explicit_merges`).

    Args:
        vocab: BPE vocabulary table.
        chunk: Pre-tokenized byte slice to merge.
        out_tokens: Destination token ID list (appended in-place).
        scratch: Reusable per-thread scratchpad for chunks exceeding `STACK_SHORT_CAP`.
    """
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return
    if n <= STACK_SHORT_CAP:
        _bpe_encode_short_stack(vocab, chunk, out_tokens)
        return

    scratch.parts_pos.clear()
    scratch.parts_rank.clear()
    scratch.exp_tok_ids.clear()

    for i in range(n):
        scratch.parts_pos.append(i)
        scratch.parts_rank.append(MAX_RANK)
        scratch.exp_tok_ids.append(vocab.byte_to_id[Int(chunk[i])])
    scratch.parts_pos.append(n)
    scratch.parts_rank.append(MAX_RANK)
    scratch.exp_tok_ids.append(-1)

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
        scratch.exp_tok_ids[min_idx] = min_rank
        var remove_at = min_idx + 1
        for k in range(remove_at, num_parts):
            scratch.parts_pos[k] = scratch.parts_pos[k + 1]
            scratch.parts_rank[k] = scratch.parts_rank[k + 1]
            scratch.exp_tok_ids[k] = scratch.exp_tok_ids[k + 1]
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
        var tid = scratch.exp_tok_ids[i]
        if tid >= 0:
            out_tokens.append(tid)


def bpe_encode_long_heap(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """O(n log n) BPE merge using an array-backed doubly-linked list and binary min-heap.

    Intended for chunks larger than `HYBRID_THRESHOLD` with rank == token ID
    vocabularies. Uses lazy heap invalidation via `_is_valid_merge_pair`.

    Args:
        vocab: BPE vocabulary table.
        chunk: Pre-tokenized byte slice to merge.
        out_tokens: Destination token ID list (appended in-place).
        scratch: Reusable per-thread scratchpad holding node and heap arrays.
    """
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return

    _init_long_nodes(scratch, n)
    scratch.node_tok_id.clear()
    scratch.node_tok_id.reserve(n)
    for i in range(n):
        scratch.node_tok_id.append(vocab.byte_to_id[Int(chunk[i])])

    for i in range(n - 1):
        var b0 = chunk[i]
        var b1 = chunk[i + 1]
        var r = (
            vocab.lookup_pair2(b0, b1)
            if (b0 | b1) < 128
            else vocab.lookup(chunk[i : i + 2])
        )
        if r >= 0:
            heap_push(scratch, r, i, i + 1, i + 2)

    while len(scratch.heap_rank) > 0:
        var top = heap_pop(scratch)
        var rank = top[0]
        var left = top[1]
        var right = top[2]
        var expected_end = top[3]

        if not _is_valid_merge_pair(scratch, left, right, expected_end):
            continue

        # Merge `right` into `left` (rank == token ID for .tiktoken vocabs).
        var next_after = scratch.node_next[right]
        scratch.node_end[left] = expected_end
        scratch.node_tok_id[left] = rank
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
                heap_push(scratch, r_prev, prev_node, left, expected_end)

        if next_after != -1 and scratch.node_alive[next_after]:
            var new_end = scratch.node_end[next_after]
            var r_next = vocab.lookup(chunk[scratch.node_start[left] : new_end])
            if r_next >= 0:
                heap_push(scratch, r_next, left, next_after, new_end)

    var cur = 0
    while cur != -1:
        var tid = scratch.node_tok_id[cur]
        if tid >= 0:
            out_tokens.append(tid)
        cur = scratch.node_next[cur]


@always_inline
def _set_exp_slot(
    vocab: Vocab,
    mut scratch: BpeScratch,
    slot: Int,
    left_id: Int,
    right_id: Int,
):
    var m = vocab.lookup_merge(left_id, right_id)
    if m[0] >= 0:
        scratch.parts_rank[slot] = m[0]
        scratch.exp_pair_results[slot] = m[1]
    else:
        scratch.parts_rank[slot] = MAX_RANK
        scratch.exp_pair_results[slot] = -1


def _bpe_encode_explicit_short_stack(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
):
    """Stack-allocated explicit-merge BPE for chunks `<= STACK_SHORT_CAP` bytes."""
    var n = len(chunk)
    var tok_ids = Array[Int32, STACK_SHORT_CAP + 2](fill=-1)
    var parts_rank = Array[Int32, STACK_SHORT_CAP + 2](fill=MAX_RANK_32)
    var pair_results = Array[Int32, STACK_SHORT_CAP + 2](fill=-1)

    for i in range(n):
        tok_ids[i] = Int32(vocab.byte_to_id[Int(chunk[i])])

    for i in range(n - 1):
        var m = vocab.lookup_merge(Int(tok_ids[i]), Int(tok_ids[i + 1]))
        if m[0] >= 0:
            parts_rank[i] = Int32(m[0])
            pair_results[i] = Int32(m[1])

    var num_parts = n
    while num_parts > 1:
        var min_rank = MAX_RANK_32
        var min_idx = -1
        for i in range(num_parts - 1):
            var r = parts_rank[i]
            if r < min_rank:
                min_rank = r
                min_idx = i

        if min_rank == MAX_RANK_32 or min_idx < 0:
            break

        tok_ids[min_idx] = pair_results[min_idx]
        var remove_at = min_idx + 1
        for k in range(remove_at, num_parts - 1):
            tok_ids[k] = tok_ids[k + 1]
            parts_rank[k] = parts_rank[k + 1]
            pair_results[k] = pair_results[k + 1]
        num_parts -= 1

        if min_idx > 0:
            var mp = vocab.lookup_merge(
                Int(tok_ids[min_idx - 1]), Int(tok_ids[min_idx])
            )
            if mp[0] >= 0:
                parts_rank[min_idx - 1] = Int32(mp[0])
                pair_results[min_idx - 1] = Int32(mp[1])
            else:
                parts_rank[min_idx - 1] = MAX_RANK_32
                pair_results[min_idx - 1] = -1

        if min_idx + 1 < num_parts:
            var mn = vocab.lookup_merge(
                Int(tok_ids[min_idx]), Int(tok_ids[min_idx + 1])
            )
            if mn[0] >= 0:
                parts_rank[min_idx] = Int32(mn[0])
                pair_results[min_idx] = Int32(mn[1])
            else:
                parts_rank[min_idx] = MAX_RANK_32
                pair_results[min_idx] = -1
        else:
            parts_rank[min_idx] = MAX_RANK_32
            pair_results[min_idx] = -1

    for i in range(num_parts):
        var tid = Int(tok_ids[i])
        if tid >= 0:
            out_tokens.append(tid)


def bpe_encode_explicit_short(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """In-place linear-scan BPE merge using explicit `(left_id, right_id) -> (rank, result_id)` rules.

    Used for vocabularies where merge rank and resulting token ID differ (e.g.
    HuggingFace ByteLevel BPE). Uses stack arrays for `len(chunk) <= STACK_SHORT_CAP`.

    Args:
        vocab: Vocabulary containing explicit merge rules.
        chunk: Pre-tokenized byte slice to merge.
        out_tokens: Destination token ID list (appended in-place).
        scratch: Reusable per-thread scratchpad.
    """
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return
    if n <= STACK_SHORT_CAP:
        _bpe_encode_explicit_short_stack(vocab, chunk, out_tokens)
        return

    scratch.exp_tok_ids.clear()
    scratch.parts_rank.clear()
    scratch.exp_pair_results.clear()

    for i in range(n):
        scratch.exp_tok_ids.append(vocab.byte_to_id[Int(chunk[i])])
        scratch.parts_rank.append(MAX_RANK)
        scratch.exp_pair_results.append(-1)

    for i in range(n - 1):
        _set_exp_slot(
            vocab, scratch, i, scratch.exp_tok_ids[i], scratch.exp_tok_ids[i + 1]
        )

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
            _set_exp_slot(
                vocab,
                scratch,
                min_idx - 1,
                scratch.exp_tok_ids[min_idx - 1],
                scratch.exp_tok_ids[min_idx],
            )

        if min_idx + 1 < num_parts:
            _set_exp_slot(
                vocab,
                scratch,
                min_idx,
                scratch.exp_tok_ids[min_idx],
                scratch.exp_tok_ids[min_idx + 1],
            )
        else:
            scratch.parts_rank[min_idx] = MAX_RANK
            scratch.exp_pair_results[min_idx] = -1

    for i in range(num_parts):
        var tid = scratch.exp_tok_ids[i]
        if tid >= 0:
            out_tokens.append(tid)


def bpe_encode_explicit_long_heap(
    vocab: Vocab,
    chunk: Span[UInt8, _],
    mut out_tokens: List[Int],
    mut scratch: BpeScratch,
):
    """O(n log n) explicit-merge BPE using a doubly-linked list and binary min-heap.

    Args:
        vocab: Vocabulary containing explicit merge rules.
        chunk: Pre-tokenized byte slice to merge.
        out_tokens: Destination token ID list (appended in-place).
        scratch: Reusable per-thread scratchpad holding node and heap arrays.
    """
    var n = len(chunk)
    if n == 0:
        return
    if n == 1:
        var tid = vocab.byte_to_id[Int(chunk[0])]
        if tid >= 0:
            out_tokens.append(tid)
        return

    _init_long_nodes(scratch, n)
    scratch.node_tok_id.clear()
    scratch.heap_result_id.clear()
    scratch.node_tok_id.reserve(n)

    for i in range(n):
        scratch.node_tok_id.append(vocab.byte_to_id[Int(chunk[i])])

    for i in range(n - 1):
        var m = vocab.lookup_merge(
            scratch.node_tok_id[i], scratch.node_tok_id[i + 1]
        )
        if m[0] >= 0:
            exp_heap_push(scratch, m[0], i, i + 1, i + 2, m[1])

    while len(scratch.heap_rank) > 0:
        var top = exp_heap_pop(scratch)
        var left = top[1]
        var right = top[2]
        var expected_end = top[3]
        var result_id = top[4]

        if not _is_valid_merge_pair(scratch, left, right, expected_end):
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
                exp_heap_push(
                    scratch, mp[0], prev_node, left, expected_end, mp[1]
                )

        if next_after != -1 and scratch.node_alive[next_after]:
            var new_end = scratch.node_end[next_after]
            var mn = vocab.lookup_merge(
                scratch.node_tok_id[left], scratch.node_tok_id[next_after]
            )
            if mn[0] >= 0:
                exp_heap_push(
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
    """Run hybrid BPE merge on `chunk` assuming whole-chunk vocab lookup already missed.

    Dispatches between short linear scan (`<= HYBRID_THRESHOLD`) and min-heap
    (`> HYBRID_THRESHOLD`), and between implicit-rank and explicit-merge tables.
    """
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
    """Encode a single pre-tokenized byte chunk using O(1) lookup or hybrid BPE.

    Checks for an O(1) whole-chunk vocabulary match first when `not vocab.has_explicit_merges`,
    then delegates multi-token merges to `bpe_encode_chunk_no_direct`. Empty chunks are no-ops.
    """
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
