# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Shared binary min-heap operations for O(n log n) BPE merging."""

from .scratch import BpeScratch


def _heap_less(scratch: BpeScratch, a: Int, b: Int) -> Bool:
    """Compare heap entries by `(rank, left_start_offset)` for deterministic left-to-right ties."""
    var ra = scratch.heap_rank[a]
    var rb = scratch.heap_rank[b]
    if ra != rb:
        return ra < rb
    return scratch.node_start[scratch.heap_left[a]] < scratch.node_start[
        scratch.heap_left[b]
    ]


def _heap_swap[with_result: Bool](mut scratch: BpeScratch, a: Int, b: Int):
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

    if with_result:
        var tres = scratch.heap_result_id[a]
        scratch.heap_result_id[a] = scratch.heap_result_id[b]
        scratch.heap_result_id[b] = tres


def _heap_sift_up[with_result: Bool](mut scratch: BpeScratch, start_idx: Int):
    var idx = start_idx
    while idx > 0:
        var parent = (idx - 1) >> 1
        if _heap_less(scratch, idx, parent):
            _heap_swap[with_result](scratch, idx, parent)
            idx = parent
        else:
            break


def _heap_sift_down[with_result: Bool](mut scratch: BpeScratch):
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
            _heap_swap[with_result](scratch, idx, smallest)
            idx = smallest
        else:
            break


def heap_push(
    mut scratch: BpeScratch, rank: Int, left: Int, right: Int, end_pos: Int
):
    """Push a rank-keyed candidate BPE merge onto `scratch`'s min-heap.

    Mutates `heap_rank`, `heap_left`, `heap_right`, and `heap_end` in parallel
    and restores the min-heap invariant ordered by `(rank, node_start[left])`.

    Args:
        scratch: Per-thread BPE scratchpad owning the heap arrays.
        rank: Merge priority rank (smaller values merge first).
        left: Doubly-linked-list index of the left token node.
        right: Doubly-linked-list index of the right token node.
        end_pos: Exclusive byte end offset produced by merging `left` and `right`.
    """
    var idx = len(scratch.heap_rank)
    scratch.heap_rank.append(rank)
    scratch.heap_left.append(left)
    scratch.heap_right.append(right)
    scratch.heap_end.append(end_pos)
    _heap_sift_up[False](scratch, idx)


def heap_pop(mut scratch: BpeScratch) -> Tuple[Int, Int, Int, Int]:
    """Pop and return the highest-priority merge `(rank, left, right, end_pos)`.

    Precondition: `scratch.heap_rank` must be non-empty. Removes the root entry
    from the four rank-mode heap arrays and sifts down to preserve heap order.
    """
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

    _heap_sift_down[False](scratch)
    return (rank, left, right, end_pos)


def exp_heap_push(
    mut scratch: BpeScratch,
    rank: Int,
    left: Int,
    right: Int,
    end_pos: Int,
    result_id: Int,
):
    """Push an explicit-merge candidate onto `scratch`'s min-heap.

    Used when explicit merge rules map `(left_id, right_id)` directly to
    `result_id`, maintaining `heap_result_id` alongside the four base heap arrays.

    Args:
        scratch: Per-thread BPE scratchpad owning the heap arrays.
        rank: Merge priority rank (smaller values merge first).
        left: Doubly-linked-list index of the left token node.
        right: Doubly-linked-list index of the right token node.
        end_pos: Exclusive byte end offset produced by merging `left` and `right`.
        result_id: Pre-resolved vocabulary token ID produced by this merge.
    """
    var idx = len(scratch.heap_rank)
    scratch.heap_rank.append(rank)
    scratch.heap_left.append(left)
    scratch.heap_right.append(right)
    scratch.heap_end.append(end_pos)
    scratch.heap_result_id.append(result_id)
    _heap_sift_up[True](scratch, idx)


def exp_heap_pop(mut scratch: BpeScratch) -> Tuple[Int, Int, Int, Int, Int]:
    """Pop and return `(rank, left, right, end_pos, result_id)` from the explicit-merge heap.

    Precondition: `scratch.heap_rank` and `scratch.heap_result_id` must be non-empty.
    Restores the min-heap invariant across all five parallel heap arrays.
    """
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

    _heap_sift_down[True](scratch)
    return (rank, left, right, end_pos, result_id)
