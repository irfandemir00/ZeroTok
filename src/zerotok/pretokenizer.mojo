"""Pure Mojo cl100k_base-compatible pre-tokenizer with SIMD ASCII fast-paths and zero-copy ChunkSpan bounds."""

from std.collections import List
from std.sys import simd_width_of

comptime SIMD_U8_WIDTH = simd_width_of[DType.uint8]()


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


def _ascii_lower(b: UInt8) -> UInt8:
    if b >= 65 and b <= 90:
        return b + 32
    return b


def _is_ascii_letter(b: UInt8) -> Bool:
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122)


def _is_ascii_digit(b: UInt8) -> Bool:
    return b >= 48 and b <= 57


def _is_ascii_ws(b: UInt8) -> Bool:
    # ASCII whitespace: \t (9), \n (10), \v (11), \f (12), \r (13), ' ' (32)
    return (b >= 9 and b <= 13) or b == 32


def decode_utf8_codepoint(data: Span[UInt8, _], pos: Int) -> Tuple[UInt32, Int]:
    """Decode one UTF-8 codepoint at `pos`, returning `(codepoint, byte_len)`.

    Invalid or truncated UTF-8 sequences gracefully fall back to `(UInt32(data[pos]), 1)`.
    """
    var n = len(data)
    var b0 = data[pos]
    if b0 < 0x80:
        return (UInt32(b0), 1)

    if (b0 & 0xE0) == 0xC0:
        if pos + 1 < n:
            var b1 = data[pos + 1]
            if (b1 & 0xC0) == 0x80:
                var cp = (UInt32(b0 & 0x1F) << 6) | UInt32(b1 & 0x3F)
                if cp >= 0x80:
                    return (cp, 2)
        return (UInt32(b0), 1)

    if (b0 & 0xF0) == 0xE0:
        if pos + 2 < n:
            var b1 = data[pos + 1]
            var b2 = data[pos + 2]
            if (b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80:
                var cp = (
                    (UInt32(b0 & 0x0F) << 12)
                    | (UInt32(b1 & 0x3F) << 6)
                    | UInt32(b2 & 0x3F)
                )
                if cp >= 0x800 and not (cp >= 0xD800 and cp <= 0xDFFF):
                    return (cp, 3)
        return (UInt32(b0), 1)

    if (b0 & 0xF8) == 0xF0:
        if pos + 3 < n:
            var b1 = data[pos + 1]
            var b2 = data[pos + 2]
            var b3 = data[pos + 3]
            if (
                (b1 & 0xC0) == 0x80
                and (b2 & 0xC0) == 0x80
                and (b3 & 0xC0) == 0x80
            ):
                var cp = (
                    (UInt32(b0 & 0x07) << 18)
                    | (UInt32(b1 & 0x3F) << 12)
                    | (UInt32(b2 & 0x3F) << 6)
                    | UInt32(b3 & 0x3F)
                )
                if cp >= 0x10000 and cp <= 0x10FFFF:
                    return (cp, 4)
        return (UInt32(b0), 1)

    return (UInt32(b0), 1)


def is_unicode_letter(cp: UInt32) -> Bool:
    """Classify Unicode letter ranges (`\\p{L}`): fast ASCII + Latin/Greek/Cyrillic/CJK/etc."""
    if cp < 0x80:
        return (cp >= 65 and cp <= 90) or (cp >= 97 and cp <= 122)

    # Latin-1 Supplement letters (excluding × 0xD7 and ÷ 0xF7)
    if cp >= 0x00C0 and cp <= 0x00FF:
        return cp != 0x00D7 and cp != 0x00F7
    # Latin Extended-A, Latin Extended-B, IPA, Spacing Modifiers
    if cp >= 0x0100 and cp <= 0x02AF:
        return True
    # Greek and Coptic
    if cp >= 0x0370 and cp <= 0x03FF:
        return cp != 0x037E and cp != 0x0387
    # Cyrillic
    if cp >= 0x0400 and cp <= 0x052F:
        return True
    # Armenian & Hebrew & Arabic letters
    if cp >= 0x0531 and cp <= 0x0587:
        return True
    if cp >= 0x05D0 and cp <= 0x05EA:
        return True
    if cp >= 0x0620 and cp <= 0x064A:
        return True
    if cp >= 0x066E and cp <= 0x06D3:
        return True
    # Latin Extended Additional & Greek Extended
    if cp >= 0x1E00 and cp <= 0x1FFF:
        return True
    # Hiragana, Katakana, Bopomofo, Hangul Compatibility Jamo
    if cp >= 0x3041 and cp <= 0x30FF:
        return cp != 0x30FB
    if cp >= 0x3105 and cp <= 0x318E:
        return True
    # CJK Unified Ideographs (Extension A & main block) & Hangul Syllables
    if cp >= 0x3400 and cp <= 0x4DBF:
        return True
    if cp >= 0x4E00 and cp <= 0x9FFF:
        return True
    if cp >= 0xAC00 and cp <= 0xD7AF:
        return True
    return False


def is_unicode_upper(cp: UInt32) -> Bool:
    """Classify uppercase/titlecase letters (`\\p{Lu}|\\p{Lt}`)."""
    if cp < 0x80:
        return cp >= 65 and cp <= 90
    if cp >= 0x00C0 and cp <= 0x00DE:
        return cp != 0x00D7
    if cp >= 0x0100 and cp <= 0x0137:
        return (cp & 1) == 0
    if cp >= 0x0139 and cp <= 0x0148:
        return (cp & 1) == 1
    if cp >= 0x014A and cp <= 0x0177:
        return (cp & 1) == 0
    if cp == 0x0178:
        return True
    if cp >= 0x0179 and cp <= 0x017E:
        return (cp & 1) == 1
    if cp >= 0x0391 and cp <= 0x03AB:
        return cp != 0x03A2
    if cp >= 0x0400 and cp <= 0x042F:
        return True
    if cp >= 0x0460 and cp <= 0x04FF:
        return (cp & 1) == 0
    return False


def is_unicode_lower(cp: UInt32) -> Bool:
    """Classify lowercase letters (`\\p{Ll}`)."""
    if cp < 0x80:
        return cp >= 97 and cp <= 122
    if cp >= 0x00DF and cp <= 0x00FF:
        return cp != 0x00F7
    if cp >= 0x0100 and cp <= 0x0137:
        return (cp & 1) == 1
    if cp == 0x0138 or cp == 0x0149 or cp == 0x017F:
        return True
    if cp >= 0x0139 and cp <= 0x0148:
        return (cp & 1) == 0
    if cp >= 0x014A and cp <= 0x0177:
        return (cp & 1) == 1
    if cp >= 0x0179 and cp <= 0x017E:
        return (cp & 1) == 0
    if cp >= 0x03AC and cp <= 0x03CE:
        return True
    if cp >= 0x0430 and cp <= 0x045F:
        return True
    if cp >= 0x0460 and cp <= 0x04FF:
        return (cp & 1) == 1
    return False


def is_unicode_other_letter_or_mark(cp: UInt32) -> Bool:
    """Classify caseless/modifier letters and combining marks (`\\p{Lm}|\\p{Lo}|\\p{M}`)."""
    if cp < 0x80:
        return False
    # Modifier letters & combining marks
    if cp >= 0x02B0 and cp <= 0x036F:
        return True
    # Hebrew & Arabic
    if cp >= 0x05D0 and cp <= 0x05EA:
        return True
    if cp >= 0x0620 and cp <= 0x064A:
        return True
    if cp >= 0x066E and cp <= 0x06D3:
        return True
    # Hiragana, Katakana, Bopomofo, Hangul, CJK
    if cp >= 0x3041 and cp <= 0x30FF:
        return cp != 0x30FB
    if cp >= 0x3105 and cp <= 0x318E:
        return True
    if cp >= 0x3400 and cp <= 0x4DBF:
        return True
    if cp >= 0x4E00 and cp <= 0x9FFF:
        return True
    if cp >= 0xAC00 and cp <= 0xD7AF:
        return True
    return False


def is_o200k_u(cp: UInt32) -> Bool:
    """True if codepoint is in `[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]`."""
    return is_unicode_upper(cp) or is_unicode_other_letter_or_mark(cp)


def is_o200k_l(cp: UInt32) -> Bool:
    """True if codepoint is in `[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]`."""
    return is_unicode_lower(cp) or is_unicode_other_letter_or_mark(cp)


def _scan_ascii_lower_simd(data: Span[UInt8, _], start: Int) -> Int:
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


def is_unicode_number(cp: UInt32) -> Bool:
    """Classify Unicode numeric characters (`\\p{N}`)."""
    if cp < 0x80:
        return cp >= 48 and cp <= 57
    # Superscripts ², ³, ¹ and vulgar fractions ¼ ½ ¾
    if cp == 0x00B2 or cp == 0x00B3 or cp == 0x00B9:
        return True
    if cp >= 0x00BC and cp <= 0x00BE:
        return True
    # Arabic-Indic digits
    if cp >= 0x0660 and cp <= 0x0669:
        return True
    if cp >= 0x06F0 and cp <= 0x06F9:
        return True
    # Fullwidth digits
    if cp >= 0xFF10 and cp <= 0xFF19:
        return True
    return False


def is_unicode_whitespace(cp: UInt32) -> Bool:
    """Classify Unicode whitespace (`\\s`)."""
    if cp < 0x80:
        return (cp >= 9 and cp <= 13) or cp == 32
    if cp == 0x0085 or cp == 0x00A0 or cp == 0x1680:
        return True
    if cp >= 0x2000 and cp <= 0x200A:
        return True
    if cp == 0x2028 or cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000:
        return True
    return False


def _scan_ascii_letters_simd(data: Span[UInt8, _], start: Int) -> Int:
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
                if not _is_ascii_letter(data[i + lane]):
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n and _is_ascii_letter(data[i]):
        i += 1
    return i


def _scan_ascii_spaces_simd(data: Span[UInt8, _], start: Int) -> Int:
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


def _scan_letters(data: Span[UInt8, _], start: Int) -> Int:
    """Consume `\\p{L}+` starting at `start` (uses SIMD for ASCII runs)."""
    var n = len(data)
    var pos = start
    while pos < n:
        if data[pos] < 0x80:
            if _is_ascii_letter(data[pos]):
                pos = _scan_ascii_letters_simd(data, pos)
            else:
                break
        else:
            var decoded = decode_utf8_codepoint(data, pos)
            if is_unicode_letter(decoded[0]):
                pos += decoded[1]
            else:
                break
    return pos


def _scan_ascii_punct_simd(data: Span[UInt8, _], start: Int) -> Int:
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
                    or _is_ascii_ws(b)
                    or _is_ascii_letter(b)
                    or _is_ascii_digit(b)
                ):
                    return i + lane
            return i + SIMD_U8_WIDTH

    while i < n:
        var b = data[i]
        if (
            b >= 128
            or _is_ascii_ws(b)
            or _is_ascii_letter(b)
            or _is_ascii_digit(b)
        ):
            break
        i += 1
    return i


def _match_contraction(
    data: Span[UInt8, _], pos: Int, case_insensitive: Bool = True
) -> Int:
    """Match `'s|'t|'re|'ve|'m|'ll|'d` at `pos` (optionally case-insensitive), returning byte length or 0."""
    var n = len(data)
    if pos >= n or data[pos] != 39:  # '\''
        return 0
    if pos + 2 < n:
        var b1 = _ascii_lower(data[pos + 1]) if case_insensitive else data[pos + 1]
        var b2 = _ascii_lower(data[pos + 2]) if case_insensitive else data[pos + 2]
        if (
            (b1 == 114 and b2 == 101)  # 're
            or (b1 == 118 and b2 == 101)  # 've
            or (b1 == 108 and b2 == 108)  # 'll
        ):
            return 3
    if pos + 1 < n:
        var b1 = _ascii_lower(data[pos + 1]) if case_insensitive else data[pos + 1]
        if (
            b1 == 115  # 's
            or b1 == 116  # 't
            or b1 == 109  # 'm
            or b1 == 100  # 'd
        ):
            return 2
    return 0


def _consume_punct_chunk(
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
                not _is_ascii_ws(data[end])
                and not _is_ascii_letter(data[end])
                and not _is_ascii_digit(data[end])
            ):
                end = _scan_ascii_punct_simd(data, end)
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


def _consume_whitespace_chunk(
    data: Span[UInt8, _], pos: Int, split_newlines: Bool = True
) -> Int:
    """Match `\\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+` (or `\\s+(?!\\S) | \\s+` if `split_newlines=False`)."""
    var n = len(data)
    var ws_end = pos
    var last_nl_end = -1
    var last_ws_start = pos
    while ws_end < n:
        if data[ws_end] == 32:
            var sp_end = _scan_ascii_spaces_simd(data, ws_end)
            last_ws_start = sp_end - 1
            ws_end = sp_end
        elif data[ws_end] < 0x80:
            var b = data[ws_end]
            if _is_ascii_ws(b):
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


def _pretokenize_o200k_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan]
):
    """Match OpenAI `o200k_base` regex rules deterministically without backtracking."""
    var n = len(data)
    var pos = 0
    while pos < n:
        var d0 = decode_utf8_codepoint(data, pos)
        var cp0 = d0[0]
        var len0 = d0[1]

        # Branches 1 & 2: [^\r\n\p{L}\p{N}]?(U*L+ | U+L*)(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        var word_start = -1
        if is_o200k_u(cp0) or is_o200k_l(cp0):
            word_start = pos
        elif (
            cp0 != 13
            and cp0 != 10
            and not is_unicode_letter(cp0)
            and not is_unicode_number(cp0)
            and pos + len0 < n
        ):
            var d1 = decode_utf8_codepoint(data, pos + len0)
            if is_o200k_u(d1[0]) or is_o200k_l(d1[0]):
                word_start = pos + len0

        if word_start != -1:
            # Scan U* and remember the furthest position ending with a (U ∩ L) char.
            var u_end = word_start
            var last_ul_end = -1
            while u_end < n:
                var du = decode_utf8_codepoint(data, u_end)
                if is_o200k_u(du[0]):
                    u_end += du[1]
                    if is_unicode_other_letter_or_mark(du[0]):
                        last_ul_end = u_end
                else:
                    break

            # Scan L+ starting from u_end.
            var l_end = u_end
            while l_end < n:
                if data[l_end] < 0x80:
                    if data[l_end] >= 97 and data[l_end] <= 122:
                        l_end = _scan_ascii_lower_simd(data, l_end)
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

            var c_len = _match_contraction(data, word_end)
            var end = word_end + c_len
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Branch 3: \p{N}{1,3}
        if is_unicode_number(cp0):
            var end = pos + len0
            var digits = 1
            while digits < 3 and end < n:
                var dn = decode_utf8_codepoint(data, end)
                if is_unicode_number(dn[0]):
                    end += dn[1]
                    digits += 1
                else:
                    break
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Branch 4: ?[^\s\p{L}\p{N}]+[\r\n/]*
        var punct_end = _consume_punct_chunk(data, pos, cp0, len0, True)
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # Branches 5, 6, 7: Whitespace
        if is_unicode_whitespace(cp0):
            var end = _consume_whitespace_chunk(data, pos)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


def _scan_numbers(data: Span[UInt8, _], start: Int) -> Int:
    """Consume `\\p{N}+` starting at `start`."""
    var n = len(data)
    var pos = start
    while pos < n:
        if data[pos] < 0x80:
            if _is_ascii_digit(data[pos]):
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


def _pretokenize_gpt2_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan]
):
    """Match GPT-2 / `r50k_base` / `p50k_base` regex rules deterministically."""
    var n = len(data)
    var pos = 0
    while pos < n:
        # 1. Lowercase contractions: 's|'t|'re|'ve|'m|'ll|'d
        var c_len = _match_contraction(data, pos, case_insensitive=False)
        if c_len > 0:
            out_chunks.append(ChunkSpan(pos, pos + c_len))
            pos += c_len
            continue

        var d0 = decode_utf8_codepoint(data, pos)
        var cp0 = d0[0]
        var len0 = d0[1]

        # 2. ?\p{L}+
        if is_unicode_letter(cp0):
            var end = _scan_letters(data, pos + len0)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue
        if cp0 == 32 and pos + 1 < n:
            var d1 = decode_utf8_codepoint(data, pos + 1)
            if is_unicode_letter(d1[0]):
                var end = _scan_letters(data, pos + 1 + d1[1])
                out_chunks.append(ChunkSpan(pos, end))
                pos = end
                continue
            if is_unicode_number(d1[0]):
                var end = _scan_numbers(data, pos + 1 + d1[1])
                out_chunks.append(ChunkSpan(pos, end))
                pos = end
                continue

        # 3. \p{N}+ (no 3-digit cap in GPT-2)
        if is_unicode_number(cp0):
            var end = _scan_numbers(data, pos + len0)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # 4. ?[^\s\p{L}\p{N}]+
        var punct_end = _consume_punct_chunk(
            data, pos, cp0, len0, allow_slash_tail=False, allow_nl_tail=False
        )
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # 5, 6. \s+(?!\S) | \s+
        if is_unicode_whitespace(cp0):
            var end = _consume_whitespace_chunk(data, pos, split_newlines=False)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


def _pretokenize_cl100k_like_into(
    data: Span[UInt8, _], mut out_chunks: List[ChunkSpan], max_digits: Int
):
    """Match `cl100k_base` / `llama3` (`max_digits=3`) or `qwen2` (`max_digits=1`) rules."""
    var n = len(data)
    var pos = 0
    while pos < n:
        # 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        var c_len = _match_contraction(data, pos)
        if c_len > 0:
            out_chunks.append(ChunkSpan(pos, pos + c_len))
            pos += c_len
            continue

        var d0 = decode_utf8_codepoint(data, pos)
        var cp0 = d0[0]
        var len0 = d0[1]

        # 2a. \p{L}+
        if is_unicode_letter(cp0):
            var end = _scan_letters(data, pos + len0)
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
                var end = _scan_letters(data, pos + len0 + d1[1])
                out_chunks.append(ChunkSpan(pos, end))
                pos = end
                continue

        # 3. \p{N}{1,max_digits}
        if is_unicode_number(cp0):
            var end = pos + len0
            var digits = 1
            while digits < max_digits and end < n:
                var dn = decode_utf8_codepoint(data, end)
                if is_unicode_number(dn[0]):
                    end += dn[1]
                    digits += 1
                else:
                    break
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # 4. ?[^\s\p{L}\p{N}]+[\r\n]*
        var punct_end = _consume_punct_chunk(data, pos, cp0, len0, False)
        if punct_end != -1:
            out_chunks.append(ChunkSpan(pos, punct_end))
            pos = punct_end
            continue

        # 5, 6, 7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_unicode_whitespace(cp0):
            var end = _consume_whitespace_chunk(data, pos)
            out_chunks.append(ChunkSpan(pos, end))
            pos = end
            continue

        # Fallback: single unknown byte/codepoint
        out_chunks.append(ChunkSpan(pos, pos + len0))
        pos += len0


def pretokenize_into(
    data: Span[UInt8, _], mode: Int, mut out_chunks: List[ChunkSpan]
):
    """Split input UTF-8 byte span into zero-copy `ChunkSpan` ranges inside `out_chunks`.

    Clears `out_chunks` before populating.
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
