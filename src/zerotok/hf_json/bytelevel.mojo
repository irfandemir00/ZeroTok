# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""GPT-2 ByteLevel Unicode <-> raw byte mapping."""

from std.collections import List

from ..common.utf8 import decode_utf8_codepoint


def _gpt2_codepoint_to_byte(cp: UInt32) -> Int:
    """Map a GPT-2 ByteLevel Unicode codepoint back to its original byte (0..255), or -1."""
    if (
        (cp >= 33 and cp <= 126)
        or (cp >= 161 and cp <= 172)
        or (cp >= 174 and cp <= 255)
    ):
        return Int(cp)
    if cp >= 256 and cp <= 288:
        return Int(cp) - 256
    if cp >= 289 and cp <= 322:
        return Int(cp) - 289 + 127
    if cp == 323:
        return 173
    return -1


def decode_gpt2_bytelevel(utf8_bytes: Span[UInt8, _], mut out: List[UInt8]):
    """Decode a HuggingFace ByteLevel BPE token string into raw token bytes.

    Clears `out`, maps GPT-2 ByteLevel Unicode codepoints back to their original
    `0..255` byte values, and copies any unmapped UTF-8 bytes verbatim.
    """
    out.clear()
    var n = len(utf8_bytes)
    var pos = 0
    while pos < n:
        var d = decode_utf8_codepoint(utf8_bytes, pos)
        var cp = d[0]
        var clen = d[1]
        var b = _gpt2_codepoint_to_byte(cp)
        if b >= 0:
            out.append(UInt8(b))
        else:
            for k in range(clen):
                out.append(utf8_bytes[pos + k])
        pos += clen
