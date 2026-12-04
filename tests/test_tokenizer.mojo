# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""End-to-end tests for Tokenizer, BPE merge priority, hybrid short/heap equivalence, special tokens, and batch encode."""

from std.collections import List
from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from zerotok.bpe import (
    CHUNK_CACHE_MASK,
    BpeScratch,
    bpe_encode_long_heap,
    bpe_encode_short,
    lookup_chunk_cache,
    store_chunk_cache,
)
from zerotok.common.bytes import hash_bytes
from zerotok.pretokenizer import PreTokenizerMode
from zerotok.tokenizer import EncodeContext, Tokenizer
from zerotok.vocab import Vocab


def test_bpe_exact_merge_priority() raises:
    # Build minimal vocab where 'bc' (rank 256) MUST merge before 'ab' (rank 257).
    var v = Vocab(initial_capacity=32)
    v.insert(String("a").as_bytes(), 97)
    v.insert(String("b").as_bytes(), 98)
    v.insert(String("c").as_bytes(), 99)
    v.insert(String("d").as_bytes(), 100)
    v.insert(String("bc").as_bytes(), 256)
    v.insert(String("ab").as_bytes(), 257)
    v.insert(String("bcd").as_bytes(), 258)
    v.insert(String("abd").as_bytes(), 259)

    var tok = Tokenizer(v^, PreTokenizerMode.NONE)
    var ids = tok.encode_ordinary("abcd")
    # "bc" (256) wins over "ab" (257) -> [a, bc, d] -> [a, bcd] = [97, 258]
    assert_equal(len(ids), 2)
    assert_equal(ids[0], 97)
    assert_equal(ids[1], 258)


def test_roundtrip_mini_vocab() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")

    var samples = List[String]()
    samples.append("")
    samples.append("hello world")
    samples.append("Hello, ZeroTok in Mojo 2026!")
    samples.append("Café résumé! Über, naïve, Straße.")
    samples.append("def main():\n    var x = 123456\n    print('hello')\n")
    samples.append("Rocket launch 🚀🚀🚀   with   tabs\t\nand newlines\r\n")

    for i in range(len(samples)):
        var ids = tok.encode_ordinary(samples[i])
        var decoded = tok.decode(ids[:])
        assert_equal(decoded, samples[i])

    # Verify known merged IDs from mini.tiktoken
    var hw = tok.encode_ordinary("hello world")
    assert_equal(len(hw), 2)
    assert_equal(hw[0], 260)  # "hello"
    assert_equal(hw[1], 266)  # " world"

    var zt = tok.encode_ordinary("ZeroTok")
    assert_equal(len(zt), 1)
    assert_equal(zt[0], 291)  # "ZeroTok"

    var cafe = tok.encode_ordinary("Café")
    assert_equal(len(cafe), 1)
    assert_equal(cafe[0], 303)  # "Café"


def test_short_vs_long_heap_equivalence() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    var scratch = BpeScratch()

    var inputs = List[String]()
    inputs.append("hello world! hello ZeroTok Mojo Café aaaaaaaa abcabcab 🚀🚀")
    inputs.append(
        "The quick brown fox hello world the var def 1234567890 aaaaabbbbcccc"
        " Café ZeroTok Mojo hello world!"
    )
    inputs.append("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")

    for i in range(len(inputs)):
        var bytes = inputs[i].as_bytes()
        var out_short = List[Int]()
        var out_heap = List[Int]()
        bpe_encode_short(tok.vocab, bytes, out_short, scratch)
        bpe_encode_long_heap(tok.vocab, bytes, out_heap, scratch)

        assert_equal(len(out_short), len(out_heap))
        for j in range(len(out_short)):
            assert_equal(out_short[j], out_heap[j])


def test_special_tokens_handling() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    tok.add_cl100k_special_tokens()

    # allow_special=True encodes special tokens as single IDs
    var ids = tok.encode("hello<|endoftext|> world<|endofprompt|>", allow_special=True)
    assert_equal(len(ids), 4)
    assert_equal(ids[0], 260)     # "hello"
    assert_equal(ids[1], 100257)  # "<|endoftext|>"
    assert_equal(ids[2], 266)     # " world"
    assert_equal(ids[3], 100276)  # "<|endofprompt|>"
    assert_equal(tok.decode(ids[:]), "hello<|endoftext|> world<|endofprompt|>")

    # allow_special=False raises
    with assert_raises(contains="Disallowed special token"):
        _ = tok.encode("hello<|endoftext|>", allow_special=False)

    # encode_ordinary ignores special token semantics and encodes raw text
    var ord_ids = tok.encode_ordinary("hello<|endoftext|>")
    assert_true(len(ord_ids) > 2)
    assert_equal(tok.decode(ord_ids[:]), "hello<|endoftext|>")


def test_decode_partial_utf8_and_invalid_ids() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")

    # Token 304 is [0xF0, 0x9F] (incomplete UTF-8 prefix of 🚀)
    var partial_ids = List[Int]()
    partial_ids.append(260)  # "hello"
    partial_ids.append(304)  # 0xF0 0x9F

    var raw = tok.decode_bytes(partial_ids[:])
    assert_equal(len(raw), 7)
    assert_equal(raw[5], UInt8(0xF0))
    assert_equal(raw[6], UInt8(0x9F))

    # Lossy UTF-8 decode replaces invalid tail with U+FFFD (\xEF\xBF\xBD)
    var lossy = tok.decode(partial_ids[:])
    var lossy_bytes = lossy.as_bytes()
    assert_equal(len(lossy_bytes), 8)  # "hello" (5) + U+FFFD (3)
    assert_equal(lossy_bytes[5], UInt8(0xEF))
    assert_equal(lossy_bytes[6], UInt8(0xBF))
    assert_equal(lossy_bytes[7], UInt8(0xBD))

    # Invalid token IDs must raise
    var bad_neg = List[Int]()
    bad_neg.append(-1)
    with assert_raises():
        _ = tok.decode(bad_neg[:])

    var bad_oob = List[Int]()
    bad_oob.append(999999)
    with assert_raises():
        _ = tok.decode_bytes(bad_oob[:])


def test_encode_into_and_batch_parallel() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    tok.add_cl100k_special_tokens()

    var buf = List[Int]()
    tok.encode_into("hello", buf)
    tok.encode_into(" world", buf)
    assert_equal(len(buf), 2)
    assert_equal(buf[0], 260)
    assert_equal(buf[1], 266)

    var batch = List[String]()
    batch.append("hello world")
    batch.append("Café ZeroTok 🚀<|endoftext|>")
    batch.append("def var 123456")
    batch.append("")
    batch.append("I'm testing parallel batch encoding!")

    var batch_ids = tok.encode_batch(batch[:], allow_special=True)
    assert_equal(len(batch_ids), len(batch))
    for i in range(len(batch)):
        var seq_ids = tok.encode(batch[i], allow_special=True)
        assert_equal(len(batch_ids[i]), len(seq_ids))
        for j in range(len(seq_ids)):
            assert_equal(batch_ids[i][j], seq_ids[j])
        assert_equal(tok.decode(batch_ids[i][:]), batch[i])


def test_chunk_cache_repeated_multitoken_chunks() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    # "foobar" is NOT in mini.tiktoken as a single token -> multi-token BPE chunk.
    # Repeating it exercises direct-mapped ChunkCache hits and verifies exact identity.
    var single = tok.encode_ordinary("foobar")
    assert_true(len(single) > 1)

    var repeated = String("foobar foobar foobar tokenization tokenization")
    var rep_ids = tok.encode_ordinary(repeated)
    assert_equal(tok.decode(rep_ids[:]), repeated)

    # Empty decode_bytes returns empty list cleanly
    var empty_ids = List[Int]()
    var empty_bytes = tok.decode_bytes(empty_ids[:])
    assert_equal(len(empty_bytes), 0)
    assert_equal(tok.decode(empty_ids[:]), "")


def test_o200k_mode_and_specials() raises:
    var tok = Tokenizer.from_tiktoken_file(
        "tests/fixtures/mini.tiktoken", PreTokenizerMode.O200K
    )
    tok.add_o200k_special_tokens()

    var ids = tok.encode("helloWorld<|endoftext|>ZeroTok", allow_special=True)
    var found_eos = False
    for idx in range(len(ids)):
        if ids[idx] == 199999:
            found_eos = True
    assert_true(found_eos)
    assert_equal(tok.decode(ids[:]), "helloWorld<|endoftext|>ZeroTok")


def test_encode_context_count_offsets_and_decode_batch() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    tok.add_cl100k_special_tokens()
    var ctx = EncodeContext()

    var sample = String("hello world<|endoftext|> Café 🚀")
    var expected = tok.encode(sample, allow_special=True)

    # EncodeContext reuse across multiple calls
    var reused = List[Int]()
    tok.encode_into(sample, reused, ctx, allow_special=True)
    assert_equal(len(reused), len(expected))
    for i in range(len(expected)):
        assert_equal(reused[i], expected[i])

    # count_tokens matches len(encode) with and without special tokens
    assert_equal(tok.count_tokens(sample, allow_special=True), len(expected))
    assert_equal(tok.count_tokens(sample, ctx, allow_special=True), len(expected))
    var ord_ids = tok.encode_ordinary(sample)
    assert_equal(tok.count_tokens_ordinary(sample), len(ord_ids))
    assert_equal(tok.count_tokens_ordinary(sample, ctx), len(ord_ids))
    with assert_raises(contains="Disallowed special token"):
        _ = tok.count_tokens(sample, allow_special=False)

    # encode_with_offsets reconstructs exact byte slices
    var offs = tok.encode_with_offsets(sample, ctx, allow_special=True)
    assert_equal(len(offs), len(expected))
    var sample_bytes = sample.as_bytes()
    assert_equal(offs[0].start, 0)
    assert_equal(offs[len(offs) - 1].end, len(sample_bytes))
    for i in range(len(offs)):
        assert_equal(offs[i].id, expected[i])
        if i > 0:
            assert_equal(offs[i].start, offs[i - 1].end)
        var single = List[Int]()
        single.append(offs[i].id)
        var tok_raw = tok.decode_bytes(single[:])
        assert_equal(len(tok_raw), offs[i].end - offs[i].start)
        for j in range(len(tok_raw)):
            assert_equal(tok_raw[j], sample_bytes[offs[i].start + j])

    # decode_batch round-trips parallel encode_batch
    var texts = List[String]()
    texts.append("hello world")
    texts.append("Café ZeroTok 🚀<|endoftext|>")
    texts.append("")
    var batches = tok.encode_batch(texts[:], allow_special=True)
    var decoded = tok.decode_batch(batches[:])
    assert_equal(len(decoded), len(texts))
    for i in range(len(texts)):
        assert_equal(decoded[i], texts[i])


def test_gpt2_and_llama3_special_tokens() raises:
    var tok_g = Tokenizer.from_tiktoken_file(
        "tests/fixtures/mini.tiktoken", PreTokenizerMode.GPT2
    )
    tok_g.add_gpt2_special_tokens()
    var g_ids = tok_g.encode("hello<|endoftext|>", allow_special=True)
    assert_equal(g_ids[1], 50256)

    var tok_l = Tokenizer.from_tiktoken_file(
        "tests/fixtures/mini.tiktoken", PreTokenizerMode.LLAMA3
    )
    tok_l.add_llama3_special_tokens()
    var l_ids = tok_l.encode("<|begin_of_text|>hello<|eot_id|>", allow_special=True)
    assert_equal(l_ids[0], 128000)
    assert_equal(l_ids[2], 128009)


def test_encode_ordinary_batch_and_edge_cases() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    tok.add_cl100k_special_tokens()

    var empty_batch = List[String]()
    var empty_res = tok.encode_ordinary_batch(empty_batch[:])
    assert_equal(len(empty_res), 0)

    var docs = List[String]()
    docs.append("")
    docs.append("hello world")
    docs.append("hello<|endoftext|> world")
    docs.append("Café 🚀 ZeroTok")

    var batch_ids = tok.encode_ordinary_batch(docs[:])
    assert_equal(len(batch_ids), len(docs))
    for i in range(len(docs)):
        var expected = tok.encode_ordinary(docs[i])
        assert_equal(len(batch_ids[i]), len(expected))
        for j in range(len(expected)):
            assert_equal(batch_ids[i][j], expected[j])
        assert_equal(tok.decode(batch_ids[i][:]), docs[i])


def test_short_stack_and_long_bpe_boundaries() raises:
    var tok = Tokenizer.from_tiktoken_file("tests/fixtures/mini.tiktoken")
    var scratch = BpeScratch()

    var inputs = List[String]()
    inputs.append("a")
    inputs.append("he")
    inputs.append("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")  # 64 bytes
    inputs.append(
        "hello world hello world hello world hello world hello world hello world 12345678"
    )  # 80 bytes (<= STACK_SHORT_CAP)
    inputs.append(
        "hello world hello world hello world hello world hello world hello world "
        "hello world hello world hello world hello world hello world 1234567890"
    )  # 142 bytes (> STACK_SHORT_CAP)

    for i in range(len(inputs)):
        var bytes = inputs[i].as_bytes()
        var out_short = List[Int]()
        var out_heap = List[Int]()
        bpe_encode_short(tok.vocab, bytes, out_short, scratch)
        bpe_encode_long_heap(tok.vocab, bytes, out_heap, scratch)
        assert_equal(len(out_short), len(out_heap))
        for j in range(len(out_short)):
            assert_equal(out_short[j], out_heap[j])


def test_chunk_cache_generation_wraparound() raises:
    var scratch = BpeScratch()
    scratch.cache_generation = 0x7FFFFFFF

    var sample = String("foobar")
    var data = sample.as_bytes()
    var h = hash_bytes(data)
    var slot = Int(h) & CHUNK_CACHE_MASK
    var toks = List[Int]()
    toks.append(10)
    toks.append(20)
    store_chunk_cache(scratch, slot, h, 0, len(data), toks[:])

    var hit_before = lookup_chunk_cache(scratch, data, data, h, slot)
    assert_true(hit_before[0])
    assert_equal(hit_before[2], 2)

    scratch.reset_chunk_cache()
    assert_equal(Int(scratch.cache_generation), 1)
    var hit_after = lookup_chunk_cache(scratch, data, data, h, slot)
    assert_true(not hit_after[0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
