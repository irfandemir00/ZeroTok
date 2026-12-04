# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Unit tests for pure Mojo Base64 decoder (SIMD & scalar paths)."""

from std.collections import List
from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from zerotok.base64 import decode_base64, decode_base64_into


def test_decode_empty() raises:
    var empty = String("")
    var out = decode_base64(empty.as_bytes())
    assert_equal(len(out), 0)


def test_decode_padding_variants() raises:
    # "M" -> "TQ==" (2 padding chars)
    var s1 = String("TQ==")
    var d1 = decode_base64(s1.as_bytes())
    assert_equal(len(d1), 1)
    assert_equal(d1[0], UInt8(77))  # 'M'

    # "Ma" -> "TWE=" (1 padding char)
    var s2 = String("TWE=")
    var d2 = decode_base64(s2.as_bytes())
    assert_equal(len(d2), 2)
    assert_equal(d2[0], UInt8(77))
    assert_equal(d2[1], UInt8(97))

    # "Man" -> "TWFu" (0 padding chars)
    var s3 = String("TWFu")
    var d3 = decode_base64(s3.as_bytes())
    assert_equal(len(d3), 3)
    assert_equal(d3[0], UInt8(77))
    assert_equal(d3[1], UInt8(97))
    assert_equal(d3[2], UInt8(110))


def test_decode_binary_bytes() raises:
    # 0x00 -> "AA==", 0xFF -> "/w==", 0xF0 0x9F 0x9A 0x80 -> "8J+agA=="
    var b0 = decode_base64(String("AA==").as_bytes())
    assert_equal(len(b0), 1)
    assert_equal(b0[0], UInt8(0))

    var b255 = decode_base64(String("/w==").as_bytes())
    assert_equal(len(b255), 1)
    assert_equal(b255[0], UInt8(255))

    var rocket = decode_base64(String("8J+agA==").as_bytes())
    assert_equal(len(rocket), 4)
    assert_equal(rocket[0], UInt8(0xF0))
    assert_equal(rocket[1], UInt8(0x9F))
    assert_equal(rocket[2], UInt8(0x9A))
    assert_equal(rocket[3], UInt8(0x80))


def test_decode_long_simd_path() raises:
    # 64 chars of Base64 -> 48 bytes ("ZeroTok!" repeated 6 times: "WmVyb1RvayE=" is 8 bytes,
    # so 6 * "ZeroTok!" = 48 bytes -> 64 Base64 chars, exercising SIMD validation loop).
    var b64 = String(
        "WmVyb1RvayFaZXJvVG9rIVplcm9Ub2shWmVyb1RvayFaZXJvVG9rIVplcm9Ub2sh"
    )
    var decoded = decode_base64(b64.as_bytes())
    assert_equal(len(decoded), 48)
    var text = String(from_utf8_lossy=decoded[:])
    assert_equal(
        text, "ZeroTok!ZeroTok!ZeroTok!ZeroTok!ZeroTok!ZeroTok!"
    )


def test_decode_reuse_buffer() raises:
    var dst = List[UInt8]()
    decode_base64_into(String("TWFu").as_bytes(), dst)
    assert_equal(len(dst), 3)
    decode_base64_into(String("TQ==").as_bytes(), dst)
    assert_equal(len(dst), 1)
    assert_equal(dst[0], UInt8(77))


def test_decode_invalid_inputs_raise() raises:
    with assert_raises():
        _ = decode_base64(String("ABC").as_bytes())  # Not multiple of 4

    with assert_raises():
        _ = decode_base64(String("AB$=").as_bytes())  # Invalid character

    with assert_raises():
        _ = decode_base64(String("A=AA").as_bytes())  # Premature '='

    with assert_raises():
        _ = decode_base64(String("AA=A").as_bytes())  # Invalid trailing '='

    with assert_raises():
        _ = decode_base64(String("====").as_bytes())  # Padding in first two slots

    # Long SIMD path invalid char near offset 20
    with assert_raises():
        _ = decode_base64(
            String(
                "WmVyb1RvayFaZXJvVG9r!Vplcm9Ub2shWmVyb1RvayFaZXJvVG9rIVplcm9Ub2sh"
            ).as_bytes()
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
