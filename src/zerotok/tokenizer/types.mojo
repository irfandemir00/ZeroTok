# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Core data types for high-level tokenization and offset tracking."""

from std.collections import List

from ..bpe import BpeScratch
from ..pretokenizer import ChunkSpan


@fieldwise_init
struct SpecialTokenEntry(Copyable, Movable):
    """Registered special token UTF-8 string and its unique non-negative token ID."""

    var text: String
    var id: Int


@fieldwise_init
struct TokenOffset(Copyable, ImplicitlyCopyable, Movable):
    """Token ID paired with its half-open UTF-8 byte span `[start, end)` in the input."""

    var id: Int
    var start: Int
    var end: Int


struct EncodeContext(Movable):
    """Reusable per-thread scratch buffers (`chunks`, `BpeScratch`, `tmp_tokens`) for zero-alloc encoding.

    Not thread-safe across concurrent calls; each thread must pass its own `EncodeContext`.
    """

    var chunks: List[ChunkSpan]
    var scratch: BpeScratch
    var tmp_tokens: List[Int]

    def __init__(out self, chunk_capacity: Int = 256):
        """Initialize an `EncodeContext` pre-reserving `chunk_capacity` chunk slots."""
        self.chunks = List[ChunkSpan](capacity=chunk_capacity)
        self.scratch = BpeScratch()
        self.tmp_tokens = List[Int](capacity=64)
