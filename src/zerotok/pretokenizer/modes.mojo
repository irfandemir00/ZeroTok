# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Mode-specific pre-tokenizer implementations and top-level dispatch."""

from std.collections import List

from ..common.utf8 import decode_utf8_codepoint
from .scanners import (
    consume_punct_chunk,
    consume_whitespace_chunk,
    match_contraction,
    scan_ascii_lower_simd,
    scan_letters,
    scan_numbers,
    scan_numbers_capped,
)
from .types import ChunkSpan, PreTokenizerMode
from .unicode import (
    is_ascii_digit,
    is_ascii_letter,
    is_o200k_l,
    is_o200k_u,
    is_unicode_letter,
    is_unicode_number,
    is_unicode_other_letter_or_mark,
    is_unicode_whitespace,
)


@always_inline
def _finish_o200k_lower(data: Span[UInt8, _], start: Int) -> Int:
    var n = len(data)
    var l_end = scan_ascii_lower_simd(data, start)
    while l_end < n:
        if data[l_end] < 0x80:
            if data[l_end] >= 97 and data[l_end] <= 122:
                l_end = scan_ascii_lower_simd(data, l_end)
            else:
                break
        else:
            var dl = decode_utf8_codepoint(data, l_end)
            if is_o200k_l(dl[0]):
                l_end += dl[1]
            else:
                break
    if l_end < n and data[l_end] == 39:
        return l_end + match_contraction(data, l_end)
    return l_end


@always_inline
def _find_o200k_word_start(
    data: Span[UInt8, _], pos: Int, cp0: UInt32, len0: Int
) -> Int:
    """Return start offset of an o200k word branch at `pos`, or -1 if none."""
    var n = len(data)
    if is_o200k_u(cp0) or is_o200k_l(cp0):
        return pos
    if (
        cp0 != 13
        and cp0 != 10
        and not is_unicode_letter(cp0)
        and not is_unicode_number(cp0)
        and pos + len0 < n
    ):
        var next_pos = pos + len0
        if data[next_pos] < 0x80:
            if is_ascii_letter(data[next_pos]):
                return next_pos
        else:
            var d1 = decode_utf8_codepoint(data, next_pos)
            if is_o200k_u(d1[0]) or is_o200k_l(d1[0]):
                return next_pos
    return -1


@always_inline
def _scan_o200k_word_end(data: Span[UInt8, _], word_start: Int) -> Int:
    """Scan `(U*L+ | U+L*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?` starting at `word_start`."""
    var n = len(data)
    var u_end = word_start
    var last_ul_end = -1
    while u_end < n:
        if data[u_end] < 0x80:
            if data[u_end] >= 65 and data[u_end] <= 90:
                u_end += 1
            else:
                break
        else:
            var du = decode_utf8_codepoint(data, u_end)
            if is_o200k_u(du[0]):
                u_end += du[1]
                if is_unicode_other_letter_or_mark(du[0]):
                    last_ul_end = u_end
            else:
                break

    var l_end = u_end
    while l_end < n:
        if data[l_end] < 0x80:
            if data[l_end] >= 97 and data[l_end] <= 122:
                l_end = scan_ascii_lower_simd(data, l_end)
            else:
                break
        else:
            var dl = decode_utf8_codepoint(data, l_end)
            if is_o200k_l(dl[0]):
                l_end += dl[1]
            else:
                break

    var word_end = u_end
    if l_end > u_end:
        word_end = l_end
    elif last_ul_end != -1:
        word_end = last_ul_end

    var c_len = (
        match_contraction(data, word_end)
        if (word_end < n and data[word_end] == 39)
        else 0
    )
    return word_end + c_len


def _pretokenize_o200k_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan]
):
    """Match OpenAI `o200k_base` regex rules deterministically without backtracking."""
    var n = len(data)
    var pos = 0
    while pos < n:
        var b0 = data[pos]
        if b0 < 0x80:
            # Fast path 1: lowercase ASCII word [a-z]+
            if b0 >= 97 and b0 <= 122:
                var end = _finish_o200k_lower(data, pos + 1)
                out_chunks.append(ChunkSpan(pos, end))
                pos = end
                continue
            # Fast path 2: space + lowercase ASCII word " [a-z]+"
            if b0 == 32 and pos + 1 < n:
                var b1 = data[pos + 1]
                if b1 >= 97 and b1 <= 122:
                    var end = _finish_o200k_lower(data, pos + 2)
                    out_chunks.append(ChunkSpan(pos, end))
                    pos = end
                    continue

        var cp0: UInt32
        var len0: Int
        if b0 < 0x80:
            cp0 = UInt32(b0)
            len0 = 1
        else:
            var d0 = decode_utf8_codepoint(data, pos)
            cp0 = d0[0]
            len0 = d0[1]

        # Branches 1 & 2: [^\r\n\p{L}\p{N}]?(U*L+ | U+L*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        var word_start = _find_o200k_word_start(data, pos, cp0, len0)
        if word_start != -1:
            var end = _scan_o200k_word_end(data, word_start)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Branch 3: \p{N}{1,3}
        if is_unicode_number(cp0):
            var end = scan_numbers_capped(data, pos + len0, 3)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Branch 4: ?[^\s\p{L}\p{N}]+[\r\n/]*
        var punct_end = consume_punct_chunk(data, pos, cp0, len0, True)
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # Branches 5, 6, 7: Whitespace
        if is_unicode_whitespace(cp0):
            var end = consume_whitespace_chunk(data, pos)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


def _pretokenize_gpt2_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan]
):
    """Match GPT-2 / `r50k_base` / `p50k_base` regex rules deterministically."""
    var n = len(data)
    var pos = 0
    while pos < n:
        var b0 = data[pos]
        # 1. Lowercase contractions: 's|'t|'re|'ve|'m|'ll|'d
        if b0 == 39:
            var c_len = match_contraction(data, pos, case_insensitive=False)
            if c_len > 0:
                out_chunks.append(ChunkSpan(pos, pos + c_len))
                pos += c_len
                continue

        var cp0: UInt32
        var len0: Int
        if b0 < 0x80:
            cp0 = UInt32(b0)
            len0 = 1
        else:
            var d0 = decode_utf8_codepoint(data, pos)
            cp0 = d0[0]
            len0 = d0[1]

        # 2. ?\p{L}+
        if is_unicode_letter(cp0):
            var end = scan_letters(data, pos + len0)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue
        if cp0 == 32 and pos + 1 < n:
            if data[pos + 1] < 0x80:
                var b1 = data[pos + 1]
                if is_ascii_letter(b1):
                    var end = scan_letters(data, pos + 2)
                    out_chunks.append(ChunkSpan(pos, end))
                    pos = end
                    continue
                if is_ascii_digit(b1):
                    var end = scan_numbers(data, pos + 2)
                    out_chunks.append(ChunkSpan(pos, end))
                    pos = end
                    continue
            else:
                var d1 = decode_utf8_codepoint(data, pos + 1)
                if is_unicode_letter(d1[0]):
                    var end = scan_letters(data, pos + 1 + d1[1])
                    out_chunks.append(ChunkSpan(pos, end))
                    pos = end
                    continue
                if is_unicode_number(d1[0]):
                    var end = scan_numbers(data, pos + 1 + d1[1])
                    out_chunks.append(ChunkSpan(pos, end))
                    pos = end
                    continue

        # 3. \p{N}+ (no 3-digit cap in GPT-2)
        if is_unicode_number(cp0):
            var end = scan_numbers(data, pos + len0)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # 4. ?[^\s\p{L}\p{N}]+
        var punct_end = consume_punct_chunk(
            data, pos, cp0, len0, allow_slash_tail=False, allow_nl_tail=False
        )
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # 5, 6. \s+(?!\S) | \s+
        if is_unicode_whitespace(cp0):
            var end = consume_whitespace_chunk(data, pos, split_newlines=False)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


@always_inline
def _step_cl100k_ascii(
    data: Span[UInt8, _],
    pos: Int,
    b0: UInt8,
    max_digits: Int,
    mut out_chunks: List[ChunkSpan],
) -> Int:
    """Emit one `ChunkSpan` starting at ASCII byte `b0` (`b0 < 0x80`) and return next offset."""
    var n = len(data)
    # 2a. Fast ASCII \p{L}+
    if is_ascii_letter(b0):
        var end = scan_letters(data, pos + 1)
        out_chunks.append(ChunkSpan(pos, end))
        return end

    # 2b. Fast ASCII [^\r\n\p{L}\p{N}]\p{L}+ (covers " word", ".com", "(foo", etc.)
    if (
        b0 != 13
        and b0 != 10
        and not is_ascii_digit(b0)
        and pos + 1 < n
    ):
        var b1 = data[pos + 1]
        if b1 < 0x80:
            if is_ascii_letter(b1):
                var end = scan_letters(data, pos + 2)
                out_chunks.append(ChunkSpan(pos, end))
                return end
        else:
            var d1 = decode_utf8_codepoint(data, pos + 1)
            if is_unicode_letter(d1[0]):
                var end = scan_letters(data, pos + 1 + d1[1])
                out_chunks.append(ChunkSpan(pos, end))
                return end

    # 3. Fast ASCII \p{N}{1,max_digits}
    if is_ascii_digit(b0):
        var end = scan_numbers_capped(data, pos + 1, max_digits)
        out_chunks.append(ChunkSpan(pos, end))
        return end

    var cp0 = UInt32(b0)
    var punct_end = consume_punct_chunk(data, pos, cp0, 1, False)
    if punct_end != -1:
        out_chunks.append(ChunkSpan(pos, punct_end))
        return punct_end

    if is_unicode_whitespace(cp0):
        var end = consume_whitespace_chunk(data, pos)
        out_chunks.append(ChunkSpan(pos, end))
        return end

    out_chunks.append(ChunkSpan(pos, pos + 1))
    return pos + 1


def _pretokenize_cl100k_like_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan], max_digits: Int
):
    """Match `cl100k_base` / `llama3` (`max_digits=3`) or `qwen2` (`max_digits=1`) rules."""
    var n = len(data)
    var pos = 0
    while pos < n:
        var b0 = data[pos]
        # 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if b0 == 39:
            var c_len = match_contraction(data, pos)
            if c_len > 0:
                out_chunks.append(ChunkSpan(pos, pos + c_len))
                pos += c_len
                continue

        if b0 < 0x80:
            pos = _step_cl100k_ascii(data, pos, b0, max_digits, out_chunks)
            continue

        var d0 = decode_utf8_codepoint(data, pos)
        var cp0 = d0[0]
        var len0 = d0[1]

        # 2a. \p{L}+
        if is_unicode_letter(cp0):
            var end = scan_letters(data, pos + len0)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # 2b. [^\r\n\p{L}\p{N}]\p{L}+
        if (
            cp0 != 13
            and cp0 != 10
            and not is_unicode_number(cp0)
            and pos + len0 < n
        ):
            var d1 = decode_utf8_codepoint(data, pos + len0)
            if is_unicode_letter(d1[0]):
                var end = scan_letters(data, pos + len0 + d1[1])
                out_chunks.append(ChunkSpan(pos, end))
                pos = end
                continue

        # 3. \p{N}{1,max_digits}
        if is_unicode_number(cp0):
            var end = scan_numbers_capped(data, pos + len0, max_digits)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # 4. ?[^\s\p{L}\p{N}]+[\r\n]*
        var punct_end = consume_punct_chunk(data, pos, cp0, len0, False)
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # 5, 6, 7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_unicode_whitespace(cp0):
            var end = consume_whitespace_chunk(data, pos)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Fallback: single unknown byte/codepoint
        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


def pretokenize_into(
    data: Span[UInt8, _], mode: Int, mut out_chunks: List[ChunkSpan]
):
    """Split a UTF-8 byte span into deterministic, zero-copy `ChunkSpan` ranges.

    Clears `out_chunks` before populating so callers can reuse buffers across calls.
    Supports `CL100K` (`LLAMA3`), `O200K`, `GPT2`, `QWEN2`, and `NONE` modes.

    Args:
        data: Input UTF-8 byte span.
        mode: `PreTokenizerMode` constant controlling chunk segmentation rules.
        out_chunks: Reusable output list receiving contiguous `[start, end)` byte ranges.
    """
    out_chunks.clear()
    var n = len(data)
    if n == 0:
        return

    if mode == PreTokenizerMode.NONE:
        out_chunks.append(ChunkSpan(0, n))
        return

    if mode == PreTokenizerMode.O200K:
        _pretokenize_o200k_into(data, out_chunks)
        return

    if mode == PreTokenizerMode.GPT2:
        _pretokenize_gpt2_into(data, out_chunks)
        return

    if mode == PreTokenizerMode.QWEN2:
        _pretokenize_cl100k_like_into(data, out_chunks, 1)
        return

    _pretokenize_cl100k_like_into(data, out_chunks, 3)
