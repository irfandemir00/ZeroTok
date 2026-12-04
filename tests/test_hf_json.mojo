# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Unit tests for HuggingFace tokenizer.json loader, ByteLevel BPE merges, and pretrained registry."""

from std.collections import List
from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from zerotok import (
    PreTokenizerMode,
    Tokenizer,
    decode_gpt2_bytelevel,
    encoding_name_for_model,
)


def test_gpt2_bytelevel_decode() raises:
    var out = List[UInt8]()
    # "ĠhelloĊ" -> " hello\n"
    decode_gpt2_bytelevel(String("ĠhelloĊ").as_bytes(), out)
    assert_equal(String(from_utf8_lossy=out[:]), " hello\n")


def test_load_mini_hf_json_and_roundtrip() raises:
    var tok = Tokenizer.from_hf_json("tests/fixtures/mini_hf_tokenizer.json")
    assert_equal(tok.pretokenizer_mode, PreTokenizerMode.GPT2)
    assert_true(tok.vocab.has_explicit_merges)

    # "hello world" -> ["hello"=403, " world"=304]
    var hw = tok.encode("hello world")
    assert_equal(len(hw), 2)
    assert_equal(hw[0], 403)
    assert_equal(hw[1], 304)
    assert_equal(tok.decode(hw[:]), "hello world")

    # Special tokens from added_tokens
    var sp = tok.encode("<|begin_of_text|>ZeroTok<|endoftext|>", allow_special=True)
    assert_equal(len(sp), 3)
    assert_equal(sp[0], 601)
    assert_equal(sp[1], 505)
    assert_equal(sp[2], 600)
    assert_equal(tok.decode(sp[:]), "<|begin_of_text|>ZeroTok<|endoftext|>")

    with assert_raises(contains="Disallowed special token"):
        _ = tok.encode("hello<|endoftext|>", allow_special=False)

    # Roundtrip Unicode, emoji, newlines
    var txt = String("Café ZeroTok\n\nhello world 🚀🔥")
    var ids = tok.encode(txt)
    assert_equal(tok.decode(ids[:]), txt)


def test_hf_json_array_merges_and_surrogate_escapes() raises:
    # Modern HF format with array merges [["a", "b"], ...] and \uD83D\uDE80 emoji escape in added_tokens
    var json_doc = String(
        '{"added_tokens": [{"id": 10, "content": "<|rocket|>", "special": true}],'
        ' "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?i:\'s)|\\\\p{N}{1,3}"}},'
        ' "model": {"type": "BPE", "merges": [["a", "b"], ["ab", "c"], ["\\u0120", "a"]],'
        ' "vocab": {"a": 0, "b": 1, "c": 2, "\\u0120": 3, "ab": 4, "abc": 5, "\\u0120a": 6, "<|rocket|>": 10}}}'
    )
    var tok = Tokenizer.from_hf_json_bytes(json_doc.as_bytes())
    assert_equal(tok.pretokenizer_mode, PreTokenizerMode.CL100K)
    assert_equal(tok.vocab_size(), 8)

    var ids = tok.encode("abc a<|rocket|>", allow_special=True)
    assert_equal(len(ids), 3)
    assert_equal(ids[0], 5)   # "abc"
    assert_equal(ids[1], 6)   # " a"
    assert_equal(ids[2], 10)  # "<|rocket|>"


def test_model_to_encoding_mapping() raises:
    assert_equal(encoding_name_for_model("gpt-4o"), "o200k_base")
    assert_equal(encoding_name_for_model("gpt-4.1-mini"), "o200k_base")
    assert_equal(encoding_name_for_model("o3-mini"), "o200k_base")
    assert_equal(encoding_name_for_model("gpt-4-turbo"), "cl100k_base")
    assert_equal(encoding_name_for_model("gpt-3.5-turbo"), "cl100k_base")
    assert_equal(encoding_name_for_model("text-davinci-003"), "p50k_base")
    assert_equal(encoding_name_for_model("gpt2"), "r50k_base")

    with assert_raises():
        _ = encoding_name_for_model("unknown-model-xyz")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
