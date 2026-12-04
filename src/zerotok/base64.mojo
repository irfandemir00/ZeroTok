# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Pure Mojo Base64 decoder with SIMD ASCII validation and zero-copy Span input."""

from std.collections import List

from .common.bytes import SIMD_U8_WIDTH


def _decode_b64_char(b: UInt8) -> Int:
    """Decode a single ASCII Base64 byte.

    Returns:
        0..63 for valid Base64 alphabet characters,
        -2 for '=' padding,
        -1 for invalid bytes.
    """
    if b >= 65 and b <= 90:  # 'A'..'Z'
        return Int(b) - 65
    if b >= 97 and b <= 122:  # 'a'..'z'
        return Int(b) - 71
    if b >= 48 and b <= 57:  # '0'..'9'
        return Int(b) + 4
    if b == 43:  # '+'
        return 62
    if b == 47:  # '/'
        return 63
    if b == 61:  # '='
        return -2
    return -1


def _is_valid_b64_data_simd[
    width: Int
](v: SIMD[DType.uint8, width]) -> SIMD[DType.bool, width]:
    """Vectorized check that every lane is in [A-Za-z0-9+/] (excludes '=')."""
    var is_upper = v.ge(65) & v.le(90)
    var is_lower = v.ge(97) & v.le(122)
    var is_digit = v.ge(48) & v.le(57)
    var is_sym = v.eq(43) | v.eq(47)
    return is_upper | is_lower | is_digit | is_sym


def decode_base64_into(src: Span[UInt8, _], mut dst: List[UInt8]) raises:
    """Decode standard Base64 bytes from `src` into `dst` (clearing `dst` first).

    Uses SIMD validation over full non-padding blocks before scalar decoding.
    Raises an Error on malformed length, invalid alphabet characters, or bad padding.
    """
    dst.clear()
    var n = len(src)
    if n == 0:
        return
    if (n & 3) != 0:
        raise Error(
            "Invalid Base64 length: expected multiple of 4, got " + String(n)
        )

    var out_est = (n >> 2) * 3
    dst.reserve(out_est)

    # SIMD fast-path validation on all bytes preceding the final 4-byte quantum.
    var body_limit = n - 4
    var ptr = src.unsafe_ptr()
    var vpos = 0
    while vpos + SIMD_U8_WIDTH <= body_limit:
        var chunk = ptr.unsafe_offset(vpos).unsafe_load[width=SIMD_U8_WIDTH]()
        if not _is_valid_b64_data_simd(chunk).reduce_and():
            raise Error(
                "Invalid Base64 character or premature padding near offset "
                + String(vpos)
            )
        vpos += SIMD_U8_WIDTH

    # Decode all full non-final 4-byte quanta (no '=' allowed here).
    var i = 0
    while i < body_limit:
        var v0 = _decode_b64_char(src[i])
        var v1 = _decode_b64_char(src[i + 1])
        var v2 = _decode_b64_char(src[i + 2])
        var v3 = _decode_b64_char(src[i + 3])
        if v0 < 0 or v1 < 0 or v2 < 0 or v3 < 0:
            raise Error(
                "Invalid Base64 character or premature padding at offset "
                + String(i)
            )
        dst.append(UInt8((v0 << 2) | (v1 >> 4)))
        dst.append(UInt8(((v1 & 0x0F) << 4) | (v2 >> 2)))
        dst.append(UInt8(((v2 & 0x03) << 6) | v3))
        i += 4

    # Decode final 4-byte quantum (may contain 0, 1, or 2 '=' padding bytes).
    var f0 = _decode_b64_char(src[body_limit])
    var f1 = _decode_b64_char(src[body_limit + 1])
    var f2 = _decode_b64_char(src[body_limit + 2])
    var f3 = _decode_b64_char(src[body_limit + 3])

    if f0 < 0 or f1 < 0:
        raise Error("Invalid Base64 character in final quantum")

    if f2 == -2 and f3 == -2:
        dst.append(UInt8((f0 << 2) | (f1 >> 4)))
    elif f2 >= 0 and f3 == -2:
        dst.append(UInt8((f0 << 2) | (f1 >> 4)))
        dst.append(UInt8(((f1 & 0x0F) << 4) | (f2 >> 2)))
    elif f2 >= 0 and f3 >= 0:
        dst.append(UInt8((f0 << 2) | (f1 >> 4)))
        dst.append(UInt8(((f1 & 0x0F) << 4) | (f2 >> 2)))
        dst.append(UInt8(((f2 & 0x03) << 6) | f3))
    else:
        raise Error("Invalid Base64 padding in final quantum")


def decode_base64(src: Span[UInt8, _]) raises -> List[UInt8]:
    """Decode standard Base64 bytes from `src` into a newly allocated `List[UInt8]`.

    Delegates to `decode_base64_into`. Raises an `Error` if `len(src)` is not a
    multiple of 4, contains invalid Base64 characters, or has malformed `=` padding.
    """
    var out = List[UInt8]()
    decode_base64_into(src, out)
    return out^
