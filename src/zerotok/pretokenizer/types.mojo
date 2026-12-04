# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Pre-tokenizer mode constants and zero-copy ChunkSpan bounds."""


struct PreTokenizerMode(Copyable, Movable):
    """Supported pre-tokenization modes."""

    comptime CL100K = 0
    comptime LLAMA3 = 0
    comptime NONE = 1
    comptime O200K = 2
    comptime GPT2 = 3
    comptime QWEN2 = 4


@fieldwise_init
struct ChunkSpan(Copyable, ImplicitlyCopyable, Movable):
    """Zero-copy byte offset range `[start, end)` within the input buffer."""

    var start: Int
    var end: Int
