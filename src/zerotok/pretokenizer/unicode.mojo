# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""ASCII and Unicode character-class predicates for regex-equivalent pre-tokenization."""


def ascii_lower(b: UInt8) -> UInt8:
    """Convert an uppercase ASCII letter (`'A'..'Z'`) to lowercase; return other bytes unchanged."""
    if b >= 65 and b <= 90:
        return b + 32
    return b


def is_ascii_letter(b: UInt8) -> Bool:
    """Return True if `b` is an ASCII letter (`'A'..'Z'` or `'a'..'z'`)."""
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122)


def is_ascii_digit(b: UInt8) -> Bool:
    """Return True if `b` is an ASCII decimal digit (`'0'..'9'`)."""
    return b >= 48 and b <= 57


def is_ascii_ws(b: UInt8) -> Bool:
    """Return True if `b` is ASCII whitespace (`\\t`, `\\n`, `\\v`, `\\f`, `\\r`, or `' '`)."""
    # ASCII whitespace: \t (9), \n (10), \v (11), \f (12), \r (13), ' ' (32)
    return (b >= 9 and b <= 13) or b == 32


def is_unicode_letter(cp: UInt32) -> Bool:
    """Classify Unicode letter ranges (`\\p{L}`) for regex-equivalent pre-tokenization.

    Uses an ASCII fast path and covers Latin-1/Extended, Greek, Cyrillic, Armenian,
    Hebrew, Arabic, Japanese Kana/Bopomofo, CJK Unified Ideographs, and Hangul.
    """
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
    """Classify Unicode uppercase and titlecase letters (`\\p{Lu}|\\p{Lt}`) for `o200k` runs.

    Covers ASCII, Latin-1/Extended, Greek, and Cyrillic uppercase codepoints.
    """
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
    """Classify Unicode lowercase letters (`\\p{Ll}`) for `o200k` case-splitting.

    Covers ASCII, Latin-1/Extended (excluding `÷`), Greek, and Cyrillic lowercase ranges.
    """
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
    """Classify modifier/caseless letters and combining marks (`\\p{Lm}|\\p{Lo}|\\p{M}`).

    Covers combining diacritics, Hebrew, Arabic, Kana, Bopomofo, CJK, and Hangul blocks.
    """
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
    """Return True if `cp` matches the `o200k` upper/other/mark class (`[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]`)."""
    return is_unicode_upper(cp) or is_unicode_other_letter_or_mark(cp)


def is_o200k_l(cp: UInt32) -> Bool:
    """Return True if `cp` matches the `o200k` lower/other/mark class (`[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]`)."""
    return is_unicode_lower(cp) or is_unicode_other_letter_or_mark(cp)


def is_unicode_number(cp: UInt32) -> Bool:
    """Classify Unicode numeric characters (`\\p{N}`) including ASCII, superscripts, fractions, and Indic/fullwidth digits."""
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
    """Classify Unicode whitespace (`\\s`) including ASCII, NEL/NBSP, Unicode spaces (`U+2000..U+200A`), and ideographic space."""
    if cp < 0x80:
        return (cp >= 9 and cp <= 13) or cp == 32
    if cp == 0x0085 or cp == 0x00A0 or cp == 0x1680:
        return True
    if cp >= 0x2000 and cp <= 0x200A:
        return True
    if cp == 0x2028 or cp == 0x2029 or cp == 0x202F or cp == 0x205F or cp == 0x3000:
        return True
    return False
