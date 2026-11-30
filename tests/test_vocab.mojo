"""Unit tests for Vocab arena, open-addressed hash table, SIMD helpers, and .tiktoken loader."""

from std.collections import List
from std.testing import assert_equal, assert_false, assert_raises, assert_true, TestSuite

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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
