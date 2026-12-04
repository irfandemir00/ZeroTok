# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""OpenAI `.tiktoken` vocabulary file parser and loader."""

from std.collections import List

from ..base64 import decode_base64_into
from ..common.bytes import find_byte_simd
from .table import Vocab


def _parse_ascii_uint(span: Span[UInt8, _]) raises -> Int:
    """Parse a non-negative ASCII base-10 integer from a byte span."""
    var n = len(span)
    if n == 0:
        raise Error("Empty rank integer in .tiktoken line")
    var val = 0
    for i in range(n):
        var b = span[i]
        if b < 48 or b > 57:
            raise Error("Invalid digit in .tiktoken rank")
        val = val * 10 + (Int(b) - 48)
    return val


def load_tiktoken_bytes(data: Span[UInt8, _]) raises -> Vocab:
    """Parse a `.tiktoken` file buffer (`<base64_token> <rank>\\n`) into a `Vocab`.

    Supports both LF and CRLF line endings and skips blank lines.

    Raises:
        Error: On malformed lines missing the space separator, invalid Base64
            tokens, non-integer/negative ranks, or duplicate token IDs/sequences.
    """
    var n = len(data)
    # Rough estimate: average .tiktoken line is ~16 bytes.
    var est_entries = n // 16 + 256
    var vocab = Vocab(initial_capacity=est_entries)
    var scratch = List[UInt8](capacity=64)

    var pos = 0
    var line_no = 0
    while pos < n:
        var nl = find_byte_simd(data, pos, UInt8(10))  # '\n'
        var line_end = nl if nl != -1 else n
        var next_pos = nl + 1 if nl != -1 else n
        line_no += 1

        # Trim optional trailing '\r' (CRLF support).
        if line_end > pos and data[line_end - 1] == UInt8(13):
            line_end -= 1

        # Skip blank lines.
        if line_end == pos:
            pos = next_pos
            continue

        var line_span = data[pos:line_end]
        var sp = find_byte_simd(line_span, 0, UInt8(32))  # ' '
        if sp <= 0 or sp + 1 >= len(line_span):
            raise Error(
                "Malformed .tiktoken entry at line " + String(line_no)
            )

        var b64_span = line_span[0:sp]
        var rank_span = line_span[sp + 1 : len(line_span)]

        decode_base64_into(b64_span, scratch)
        var rank = _parse_ascii_uint(rank_span)
        vocab.insert(scratch[:], rank)

        pos = next_pos

    return vocab^


def load_tiktoken_file(path: StringSpan) raises -> Vocab:
    """Read and parse a `.tiktoken` vocabulary file from `path` into a `Vocab`.

    Raises:
        Error: On file open/read failure or malformed `.tiktoken` entries.
    """
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return load_tiktoken_bytes(raw[:])
