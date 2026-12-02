"""SIMD ASCII scanners and shared chunk consumers for pre-tokenization."""

from ..common.bytes import SIMD_U8_WIDTH
from ..common.utf8 import decode_utf8_codepoint
from .unicode import (
    ascii_lower,
    is_ascii_digit,
    is_ascii_letter,
    is_ascii_ws,
    is_unicode_letter,
    is_unicode_number,
    is_unicode_whitespace,
)


def scan_ascii_lower_simd(data: Span[UInt8, _], start: Int) -> Int:
    """Advance across contiguous ASCII lowercase letters [a-z] using SIMD."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()

    while i + SIMD_U8_WIDTH <= n:
        var v = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var is_low = v.ge(97) & v.le(122)
        if is_low.reduce_and():
            i += SIMD_U8_WIDTH
        else:
            for lane in range(SIMD_U8_WIDTH):
                var b = data[i + lane]
                if b < 97 or b > 122:
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n and data[i] >= 97 and data[i] <= 122:
        i += 1
    return i


def scan_ascii_letters_simd(data: Span[UInt8, _], start: Int) -> Int:
    """Advance across contiguous ASCII letters [A-Za-z] using SIMD."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()

    while i + SIMD_U8_WIDTH <= n:
        var v = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var is_alpha = (v.ge(65) & v.le(90)) | (v.ge(97) & v.le(122))
        if is_alpha.reduce_and():
            i += SIMD_U8_WIDTH
        else:
            for lane in range(SIMD_U8_WIDTH):
                if not is_ascii_letter(data[i + lane]):
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n and is_ascii_letter(data[i]):
        i += 1
    return i


def scan_ascii_spaces_simd(data: Span[UInt8, _], start: Int) -> Int:
    """Advance across contiguous ASCII space bytes (' ' == 0x20) using SIMD."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()
    var space_vec = SIMD[DType.uint8, SIMD_U8_WIDTH](32)

    while i + SIMD_U8_WIDTH <= n:
        var v = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        if v.eq(space_vec).reduce_and():
            i += SIMD_U8_WIDTH
        else:
            for lane in range(SIMD_U8_WIDTH):
                if data[i + lane] != 32:
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n and data[i] == 32:
        i += 1
    return i


def scan_ascii_punct_simd(data: Span[UInt8, _], start: Int) -> Int:
    """Advance across contiguous ASCII non-whitespace, non-alphanumeric bytes using SIMD."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()

    while i + SIMD_U8_WIDTH <= n:
        var v = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var is_ascii = v.lt(128)
        var is_ws = (v.ge(9) & v.le(13)) | v.eq(32)
        var is_alpha = (v.ge(65) & v.le(90)) | (v.ge(97) & v.le(122))
        var is_digit = v.ge(48) & v.le(57)
        var is_punct = is_ascii & (~is_ws) & (~is_alpha) & (~is_digit)
        if is_punct.reduce_and():
            i += SIMD_U8_WIDTH
        else:
            for lane in range(SIMD_U8_WIDTH):
                var b = data[i + lane]
                if (
                    b >= 128
                    or is_ascii_ws(b)
                    or is_ascii_letter(b)
                    or is_ascii_digit(b)
                ):
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n:
        var b = data[i]
        if (
            b >= 128
            or is_ascii_ws(b)
            or is_ascii_letter(b)
            or is_ascii_digit(b)
        ):
            break
        i += 1
    return i


def scan_letters(data: Span[UInt8, _], start: Int) -> Int:
    """Consume `\\p{L}+` starting at `start` (uses SIMD for ASCII runs)."""
    var n = len(data)
    var pos = start
    while pos < n:
        if data[pos] < 0x80:
            if is_ascii_letter(data[pos]):
                pos = scan_ascii_letters_simd(data, pos)
            else:
                break
        else:
            var decoded = decode_utf8_codepoint(data, pos)
            if is_unicode_letter(decoded[0]):
                pos += decoded[1]
            else:
                break
    return pos


def scan_numbers(data: Span[UInt8, _], start: Int) -> Int:
    """Consume `\\p{N}+` starting at `start`."""
    var n = len(data)
    var pos = start
    while pos < n:
        if data[pos] < 0x80:
            if is_ascii_digit(data[pos]):
                pos += 1
            else:
                break
        else:
            var dn = decode_utf8_codepoint(data, pos)
            if is_unicode_number(dn[0]):
                pos += dn[1]
            else:
                break
    return pos


def scan_numbers_capped(
    data: Span[UInt8, _], start: Int, max_digits: Int
) -> Int:
    """Consume up to `max_digits` total numeric codepoints (with 1 already matched before `start`)."""
    var n = len(data)
    var end = start
    var digits = 1
    while digits < max_digits and end < n:
        var dn = decode_utf8_codepoint(data, end)
        if is_unicode_number(dn[0]):
            end += dn[1]
            digits += 1
        else:
            break
    return end


def match_contraction(
    data: Span[UInt8, _], pos: Int, case_insensitive: Bool = True
) -> Int:
    """Match `'s|'t|'re|'ve|'m|'ll|'d` at `pos` (optionally case-insensitive), returning byte length or 0."""
    var n = len(data)
    if pos >= n or data[pos] != 39:  # '\''
        return 0
    if pos + 2 < n:
        var b1 = ascii_lower(data[pos + 1]) if case_insensitive else data[pos + 1]
        var b2 = ascii_lower(data[pos + 2]) if case_insensitive else data[pos + 2]
        if (
            (b1 == 114 and b2 == 101)  # 're
            or (b1 == 118 and b2 == 101)  # 've
            or (b1 == 108 and b2 == 108)  # 'll
        ):
            return 3
    if pos + 1 < n:
        var b1 = ascii_lower(data[pos + 1]) if case_insensitive else data[pos + 1]
        if (
            b1 == 115  # 's
            or b1 == 116  # 't
            or b1 == 109  # 'm
            or b1 == 100  # 'd
        ):
            return 2
    return 0


def consume_punct_chunk(
    data: Span[UInt8, _],
    pos: Int,
    cp0: UInt32,
    len0: Int,
    allow_slash_tail: Bool,
    allow_nl_tail: Bool = True,
) -> Int:
    """Match ` ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*` (or `[\\r\\n/]*` for o200k) at `pos`, returning end or -1."""
    var n = len(data)
    var is_punct_start = (
        not is_unicode_whitespace(cp0)
        and not is_unicode_letter(cp0)
        and not is_unicode_number(cp0)
    )
    var has_leading_space_punct = False
    var punct_scan_start = pos
    if is_punct_start:
        punct_scan_start = pos + len0
    elif cp0 == 32 and pos + 1 < n:
        var d1 = decode_utf8_codepoint(data, pos + 1)
        if (
            not is_unicode_whitespace(d1[0])
            and not is_unicode_letter(d1[0])
            and not is_unicode_number(d1[0])
        ):
            has_leading_space_punct = True
            punct_scan_start = pos + 1 + d1[1]

    if not is_punct_start and not has_leading_space_punct:
        return -1

    var end = punct_scan_start
    while end < n:
        if data[end] < 0x80:
            if (
                not is_ascii_ws(data[end])
                and not is_ascii_letter(data[end])
                and not is_ascii_digit(data[end])
            ):
                end = scan_ascii_punct_simd(data, end)
            else:
                break
        else:
            var dn = decode_utf8_codepoint(data, end)
            if (
                not is_unicode_whitespace(dn[0])
                and not is_unicode_letter(dn[0])
                and not is_unicode_number(dn[0])
            ):
                end += dn[1]
            else:
                break

    if allow_nl_tail or allow_slash_tail:
        while end < n and (
            (allow_nl_tail and (data[end] == 13 or data[end] == 10))
            or (allow_slash_tail and data[end] == 47)
        ):
            end += 1
    return end


def consume_whitespace_chunk(
    data: Span[UInt8, _], pos: Int, split_newlines: Bool = True
) -> Int:
    """Match `\\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+` (or `\\s+(?!\\S) | \\s+` if `split_newlines=False`)."""
    var n = len(data)
    var ws_end = pos
    var last_nl_end = -1
    var last_ws_start = pos
    while ws_end < n:
        if data[ws_end] == 32:
            var sp_end = scan_ascii_spaces_simd(data, ws_end)
            last_ws_start = sp_end - 1
            ws_end = sp_end
        elif data[ws_end] < 0x80:
            var b = data[ws_end]
            if is_ascii_ws(b):
                last_ws_start = ws_end
                ws_end += 1
                if split_newlines and (b == 10 or b == 13):
                    last_nl_end = ws_end
            else:
                break
        else:
            var dn = decode_utf8_codepoint(data, ws_end)
            if is_unicode_whitespace(dn[0]):
                last_ws_start = ws_end
                ws_end += dn[1]
            else:
                break

    if split_newlines and last_nl_end != -1:
        return last_nl_end
    if ws_end < n and last_ws_start > pos:
        return last_ws_start
    return ws_end
