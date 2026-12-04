# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Pre-tokenizer mode constants and zero-copy ChunkSpan bounds."""


struct PreTokenizerMode(Copyable, Movable):
    """Supported pre-tokenization rule sets matching OpenAI and HuggingFace regexes.

    Constants:
        CL100K / LLAMA3 (`0`): `cl100k_base` / Llama 3 splitting rules.
        NONE (`1`): Bypass pre-tokenization (encode entire input as one chunk).
        O200K (`2`): `o200k_base` case-split and punctuation/slash rules.
        GPT2 (`3`): Classic GPT-2 / `r50k_base` / `p50k_base` rules.
        QWEN2 (`4`): Qwen2 single-digit numeric splitting rules.
    """

    comptime CL100K = 0
    comptime LLAMA3 = 0
    comptime NONE = 1
    comptime O200K = 2
    comptime GPT2 = 3
    comptime QWEN2 = 4


@fieldwise_init
struct ChunkSpan(Copyable, ImplicitlyCopyable, Movable):
    """Zero-copy half-open byte offset range `[start, end)` within an input buffer.

    Invariant: `0 <= start <= end <= len(data)` for the source byte span `data`.
    """

    var start: Int
    var end: Int
