# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Unit tests for Vocab arena, open-addressed hash table, SIMD helpers, and .tiktoken loader."""

from std.collections import List
from std.testing import assert_equal, assert_false, assert_raises, assert_true, TestSuite

from zerotok.bpe import (
    BpeScratch,
    bpe_encode_explicit_long_heap,
    bpe_encode_explicit_short,
)
from zerotok.vocab import Vocab, bytes_equal_simd, load_tiktoken_bytes, load_tiktoken_file


def test_load_mini_fixture() raises:
    var vocab = load_tiktoken_file("tests/fixtures/mini.tiktoken")
    assert_equal(len(vocab), 312)
    assert_true(vocab.has_id(0))
    assert_true(vocab.has_id(255))
    assert_true(vocab.has_id(311))
    assert_false(vocab.has_id(312))
    assert_false(vocab.has_id(-1))

    assert_equal(vocab.lookup(String("hello").as_bytes()), 260)
    assert_equal(vocab.lookup(String(" world").as_bytes()), 266)
    assert_equal(vocab.lookup(String("ZeroTok").as_bytes()), 291)
    assert_equal(vocab.lookup(String("Café").as_bytes()), 303)
    assert_equal(vocab.lookup(String("🚀").as_bytes()), 306)
    assert_equal(vocab.lookup(String("nonexistent_token").as_bytes()), -1)

    var tok_bytes = vocab.token_bytes(291)
    assert_true(bytes_equal_simd(tok_bytes, String("ZeroTok").as_bytes()))


def test_simd_bytes_equal_long() raises:
    var a = String("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    var b = String("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    var c = String("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYY")
    assert_true(bytes_equal_simd(a.as_bytes(), b.as_bytes()))
    assert_false(bytes_equal_simd(a.as_bytes(), c.as_bytes()))
    assert_false(bytes_equal_simd(a.as_bytes(), String("short").as_bytes()))


def test_vocab_growth_and_rehash() raises:
    var vocab = Vocab(initial_capacity=8)
    for i in range(1200):
        var key = String("tok_") + String(i)
        vocab.insert(key.as_bytes(), i)

    assert_equal(len(vocab), 1200)
    for i in range(1200):
        var key = String("tok_") + String(i)
        assert_equal(vocab.lookup(key.as_bytes()), i)
        assert_true(bytes_equal_simd(vocab.token_bytes(i), key.as_bytes()))


def test_load_crlf_and_errors() raises:
    var valid_crlf = String("YQ== 0\r\nYg== 1\r\n\r\nYWI= 2\r\n")
    var v = load_tiktoken_bytes(valid_crlf.as_bytes())
    assert_equal(len(v), 3)
    assert_equal(v.lookup(String("a").as_bytes()), 0)
    assert_equal(v.lookup(String("b").as_bytes()), 1)
    assert_equal(v.lookup(String("ab").as_bytes()), 2)

    with assert_raises():
        _ = load_tiktoken_bytes(String("YQ==\n").as_bytes())  # Missing rank

    with assert_raises():
        _ = load_tiktoken_bytes(String("YQ== abc\n").as_bytes())  # Non-numeric rank

    with assert_raises():
        _ = load_tiktoken_bytes(String("YQ== 0\nYQ== 1\n").as_bytes())  # Duplicate bytes

    with assert_raises():
        _ = load_tiktoken_bytes(String("YQ== 0\nYg== 0\n").as_bytes())  # Duplicate ID


def test_explicit_merge_table_and_bpe() raises:
    var v = Vocab(initial_capacity=16)
    v.insert(String("a").as_bytes(), 10)
    v.insert(String("b").as_bytes(), 11)
    v.insert(String("c").as_bytes(), 12)
    v.insert(String("ab").as_bytes(), 999)  # High ID, low merge rank (1)
    v.insert(String("bc").as_bytes(), 100)  # Lower ID, higher merge rank (5)
    v.insert(String("abc").as_bytes(), 500)

    v.reserve_merges(8)
    v.add_merge(10, 11, 999, 1)  # "ab" merges FIRST despite ID 999 > 100
    v.add_merge(11, 12, 100, 5)
    v.add_merge(999, 12, 500, 2)

    assert_true(v.has_explicit_merges)
    var m = v.lookup_merge(10, 11)
    assert_equal(m[0], 1)
    assert_equal(m[1], 999)
    var miss = v.lookup_merge(12, 10)
    assert_equal(miss[0], -1)

    var scratch = BpeScratch()
    var out_short = List[Int]()
    var out_heap = List[Int]()
    var sample = String("abcabcbc")
    bpe_encode_explicit_short(v, sample.as_bytes(), out_short, scratch)
    bpe_encode_explicit_long_heap(v, sample.as_bytes(), out_heap, scratch)

    # "abc" -> 500, "ab" -> 999, "c" -> 12, "bc" -> 100  => [500, 999, 12, 100]?
    # Wait: in "abcbc", "ab" (rank 1) -> [999, c, b, c]; then "bc" (rank 5) -> [999, c, 100] -> wait: "999"+"c" (rank 2) -> [500, 100]!
    assert_equal(len(out_short), 3)
    assert_equal(out_short[0], 500)
    assert_equal(out_short[1], 500)
    assert_equal(out_short[2], 100)
    assert_equal(len(out_heap), len(out_short))
    for i in range(len(out_short)):
        assert_equal(out_heap[i], out_short[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
