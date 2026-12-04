# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Unit tests for the pure Mojo cl100k_base pre-tokenizer."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from zerotok.pretokenizer import ChunkSpan, PreTokenizerMode, pretokenize_into


def _collect_chunks(text: String, mode: Int = PreTokenizerMode.CL100K) -> List[String]:
    var data = text.as_bytes()
    var spans = List[ChunkSpan]()
    pretokenize_into(data, mode, spans)
    var out = List[String](capacity=len(spans))
    for i in range(len(spans)):
        var s = spans[i]
        out.append(String(from_utf8_lossy=data[s.start : s.end]))
    return out^


def test_contractions() raises:
    var chunks = _collect_chunks("I'm don't we're they've I'll he'd DON'T")
    assert_equal(len(chunks), 14)
    assert_equal(chunks[0], "I")
    assert_equal(chunks[1], "'m")
    assert_equal(chunks[2], " don")
    assert_equal(chunks[3], "'t")
    assert_equal(chunks[4], " we")
    assert_equal(chunks[5], "'re")
    assert_equal(chunks[6], " they")
    assert_equal(chunks[7], "'ve")
    assert_equal(chunks[8], " I")
    assert_equal(chunks[9], "'ll")
    assert_equal(chunks[10], " he")
    assert_equal(chunks[11], "'d")
    assert_equal(chunks[12], " DON")
    assert_equal(chunks[13], "'T")


def test_words_numbers_and_punct() raises:
    var chunks = _collect_chunks("hello world 1234567!!!")
    assert_equal(len(chunks), 7)
    assert_equal(chunks[0], "hello")
    assert_equal(chunks[1], " world")
    assert_equal(chunks[2], " ")
    assert_equal(chunks[3], "123")
    assert_equal(chunks[4], "456")
    assert_equal(chunks[5], "7")
    assert_equal(chunks[6], "!!!")

    var c2 = _collect_chunks("1234567!!!")
    assert_equal(len(c2), 4)
    assert_equal(c2[0], "123")
    assert_equal(c2[1], "456")
    assert_equal(c2[2], "7")
    assert_equal(c2[3], "!!!")


def test_whitespace_and_newlines() raises:
    # "foo   bar" -> "foo", "  ", " bar" (trailing space before non-ws attaches to word)
    var c1 = _collect_chunks("foo   bar")
    assert_equal(len(c1), 3)
    assert_equal(c1[0], "foo")
    assert_equal(c1[1], "  ")
    assert_equal(c1[2], " bar")

    # Newlines consume preceding whitespace: "foo  \n  bar" -> "foo", "  \n", " ", " bar"
    var c2 = _collect_chunks("foo  \n  bar")
    assert_equal(len(c2), 4)
    assert_equal(c2[0], "foo")
    assert_equal(c2[1], "  \n")
    assert_equal(c2[2], " ")
    assert_equal(c2[3], " bar")

    # Trailing whitespace at EOF stays together
    var c3 = _collect_chunks("hi   ")
    assert_equal(len(c3), 2)
    assert_equal(c3[0], "hi")
    assert_equal(c3[1], "   ")


def test_unicode_utf8_and_emoji() raises:
    var chunks = _collect_chunks("Café résumé! Über naïve 2026 🚀")
    assert_equal(len(chunks), 9)
    assert_equal(chunks[0], "Café")
    assert_equal(chunks[1], " résumé")
    assert_equal(chunks[2], "!")
    assert_equal(chunks[3], " Über")
    assert_equal(chunks[4], " naïve")
    assert_equal(chunks[5], " ")
    assert_equal(chunks[6], "202")
    assert_equal(chunks[7], "6")
    assert_equal(chunks[8], " 🚀")


def test_long_ascii_simd_runs() raises:
    var word = String("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123")
    var c = _collect_chunks(word)
    assert_equal(len(c), 3)
    assert_equal(c[0], "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert_equal(c[1], "012")
    assert_equal(c[2], "3")


def test_mode_none() raises:
    var c = _collect_chunks("hello world 123!", PreTokenizerMode.NONE)
    assert_equal(len(c), 1)
    assert_equal(c[0], "hello world 123!")


def test_o200k_contractions_and_camelcase() raises:
    # Contractions stay attached to words in o200k_base
    var c1 = _collect_chunks("I'm don't we're", PreTokenizerMode.O200K)
    assert_equal(len(c1), 3)
    assert_equal(c1[0], "I'm")
    assert_equal(c1[1], " don't")
    assert_equal(c1[2], " we're")

    # CamelCase splits before uppercase transitions
    var c2 = _collect_chunks("HelloWorld camelCase", PreTokenizerMode.O200K)
    assert_equal(len(c2), 4)
    assert_equal(c2[0], "Hello")
    assert_equal(c2[1], "World")
    assert_equal(c2[2], " camel")
    assert_equal(c2[3], "Case")


def test_o200k_punct_slash_digits_and_unicode() raises:
    var c1 = _collect_chunks("https://example.com 12345", PreTokenizerMode.O200K)
    assert_equal(len(c1), 7)
    assert_equal(c1[0], "https")
    assert_equal(c1[1], "://")
    assert_equal(c1[2], "example")
    assert_equal(c1[3], ".com")
    assert_equal(c1[4], " ")
    assert_equal(c1[5], "123")
    assert_equal(c1[6], "45")

    var c_uni = _collect_chunks("Café Résumé! ÜBER über naïve", PreTokenizerMode.O200K)
    assert_equal(len(c_uni), 6)
    assert_equal(c_uni[0], "Café")
    assert_equal(c_uni[1], " Résumé")
    assert_equal(c_uni[2], "!")
    assert_equal(c_uni[3], " ÜBER")
    assert_equal(c_uni[4], " über")
    assert_equal(c_uni[5], " naïve")


def test_gpt2_and_qwen2_and_llama3() raises:
    # GPT2: lowercase contractions only, unlimited digits, no newline attachment on punct
    var g1 = _collect_chunks("I'm DON'T 123456!\n\n  foo", PreTokenizerMode.GPT2)
    assert_equal(len(g1), 9)
    assert_equal(g1[0], "I")
    assert_equal(g1[1], "'m")
    assert_equal(g1[2], " DON")
    assert_equal(g1[3], "'")
    assert_equal(g1[4], "T")
    assert_equal(g1[5], " 123456")
    assert_equal(g1[6], "!")
    assert_equal(g1[7], "\n\n ")
    assert_equal(g1[8], " foo")

    # QWEN2: 1-digit chunks
    var q1 = _collect_chunks("abc 1234", PreTokenizerMode.QWEN2)
    assert_equal(len(q1), 6)
    assert_equal(q1[0], "abc")
    assert_equal(q1[1], " ")
    assert_equal(q1[2], "1")
    assert_equal(q1[3], "2")
    assert_equal(q1[4], "3")
    assert_equal(q1[5], "4")

    # LLAMA3 aliases CL100K
    var l1 = _collect_chunks("I'm 12345", PreTokenizerMode.LLAMA3)
    assert_equal(len(l1), 5)
    assert_equal(l1[0], "I")
    assert_equal(l1[1], "'m")
    assert_equal(l1[2], " ")
    assert_equal(l1[3], "123")
    assert_equal(l1[4], "45")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
