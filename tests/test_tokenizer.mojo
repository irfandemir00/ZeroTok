"""End-to-end tests for Tokenizer, BPE merge priority, hybrid short/heap equivalence, special tokens, and batch encode."""

from std.collections import List
from std.testing import assert_equal, assert_raises, assert_true, TestSuite

from zerotok.bpe import BpeScratch, bpe_encode_long_heap, bpe_encode_short
from zerotok.pretokenizer import PreTokenizerMode
from zerotok.tokenizer import Tokenizer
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
