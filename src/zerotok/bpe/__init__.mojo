# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Hybrid BPE merge engine: O(1) whole-chunk fast path, in-place short scan, and min-heap long path."""

from .engine import (
    bpe_encode_chunk,
    bpe_encode_chunk_no_direct,
    bpe_encode_explicit_long_heap,
    bpe_encode_explicit_short,
    bpe_encode_long_heap,
    bpe_encode_short,
)
from .scratch import (
    CHUNK_CACHE_MASK,
    CHUNK_CACHE_MAX_BYTES,
    CHUNK_CACHE_SIZE,
    HYBRID_THRESHOLD,
    MAX_RANK,
    BpeScratch,
    lookup_chunk_cache,
    store_chunk_cache,
)
