# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Unit tests for UTF-8 boundary-safe StreamingDecoder."""

from std.collections import List
from std.testing import assert_equal, assert_false, assert_raises, assert_true, TestSuite

from zerotok.streaming import StreamingDecoder
from zerotok.tokenizer import Tokenizer


def test_streaming_split_emoji_and_multibyte() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    var dec = StreamingDecoder()

    # 🚀 is F0 9F 9A 80:
    # Token 304 is [0xF0, 0x9F] (first 2 bytes), followed by single bytes 0x9A (154) and 0x80 (128).
    var s1 = dec.push(tok, 260)  # "hello"
    assert_equal(s1, "hello")
    assert_false(dec.has_pending())

    var s2 = dec.push(tok, 32)  # " "
    assert_equal(s2, " ")

    var s3 = dec.push(tok, 304)  # incomplete [0xF0, 0x9F]
    assert_equal(s3, "")
    assert_true(dec.has_pending())

    var s4 = dec.push(tok, 0x9A)  # still incomplete [0xF0, 0x9F, 0x9A]
    assert_equal(s4, "")
    assert_true(dec.has_pending())

    var s5 = dec.push(tok, 0x80)  # completes 🚀!
    assert_equal(s5, "🚀")
    assert_false(dec.has_pending())

    assert_equal(dec.flush(), "")


def test_streaming_2byte_3byte_and_invalid_utf8() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    var dec = StreamingDecoder()

    # 2-byte UTF-8 'é' = 0xC3 0xA9
    assert_equal(dec.push(tok, 0xC3), "")
    assert_true(dec.has_pending())
    assert_equal(dec.push(tok, 0xA9), "é")
    assert_false(dec.has_pending())

    # 3-byte UTF-8 '€' = 0xE2 0x82 0xAC
    assert_equal(dec.push(tok, 0xE2), "")
    assert_equal(dec.push(tok, 0x82), "")
    assert_equal(dec.push(tok, 0xAC), "€")
    assert_false(dec.has_pending())

    # Invalid byte followed by ASCII must not stall: 0xFF + 'A' -> U+FFFD + 'A'
    var bad = dec.push(tok, 0xFF)
    assert_equal(bad, "\uFFFD")
    assert_false(dec.has_pending())
    assert_equal(dec.push(tok, 65), "A")

    # Truncated sequence at EOF flushes with U+FFFD
    assert_equal(dec.push(tok, 0xC3), "")
    assert_true(dec.has_pending())
    assert_equal(dec.flush(), "\uFFFD")
    assert_false(dec.has_pending())


def test_streaming_push_many_special_and_errors() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    tok.add_cl100k_special_tokens()
    var dec = StreamingDecoder()

    var batch = List[Int]()
    batch.append(260)     # "hello"
    batch.append(100257)  # "<|endoftext|>"
    batch.append(304)     # [0xF0, 0x9F]
    var out = dec.push_many(tok, batch[:])
    assert_equal(out, "hello<|endoftext|>")
    assert_true(dec.has_pending())

    dec.reset()
    assert_false(dec.has_pending())

    with assert_raises():
        _ = dec.push(tok, 999999)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
