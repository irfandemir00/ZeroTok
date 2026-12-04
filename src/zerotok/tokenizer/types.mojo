# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Core data types for high-level tokenization and offset tracking."""

from std.collections import List

from ..bpe import BpeScratch
from ..pretokenizer import ChunkSpan


@fieldwise_init
struct SpecialTokenEntry(Copyable, Movable):
    """Registered special token string and its assigned token ID."""

    var text: String
    var id: Int


@fieldwise_init
struct TokenOffset(Copyable, ImplicitlyCopyable, Movable):
    """Token ID with its UTF-8 byte span `[start, end)` in the original input."""

    var id: Int
    var start: Int
    var end: Int


struct EncodeContext(Movable):
    """Reusable per-thread buffers (`chunks`, `BpeScratch`, temp tokens) for zero-alloc encoding."""

    var chunks: List[ChunkSpan]
    var scratch: BpeScratch
    var tmp_tokens: List[Int]

    def __init__(out self, chunk_capacity: Int = 256):
        self.chunks = List[ChunkSpan](capacity=chunk_capacity)
        self.scratch = BpeScratch()
        self.tmp_tokens = List[Int](capacity=64)
