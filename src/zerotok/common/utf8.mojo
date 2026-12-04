# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""UTF-8 codepoint encoding and decoding helpers."""

from std.collections import List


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


def append_utf8_codepoint(cp: UInt32, mut out: List[UInt8]):
    """Encode Unicode scalar value `cp` as 1..4 UTF-8 bytes and append to `out`.

    Precondition: `cp <= 0x10FFFF` (and outside surrogate range `0xD800..0xDFFF`
    for valid UTF-8 output).
    """
    if cp < 0x80:
        out.append(UInt8(cp))
    elif cp < 0x800:
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
