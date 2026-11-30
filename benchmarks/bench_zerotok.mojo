"""ZeroTok throughput benchmark: vocab load, encode_ordinary, encode_ordinary_into, encode_batch, and decode."""

from std.collections import List
from std.sys import argv
from std.time import perf_counter_ns

from zerotok.pretokenizer import PreTokenizerMode
from zerotok.tokenizer import Tokenizer


def _build_benchmark_corpus(target_bytes: Int) -> String:
    var block = String(
        "ZeroTok is a pure-Mojo, zero-copy BPE tokenizer built with Span, "
        "SIMD ASCII scanning, and a flat arena vocabulary.\n"
        "def tokenize_sample(text: String) -> Int:\n"
        "    var count = 123456\n"
        "    return count + 42\n"
        "Café résumé! Über naïve Straße benchmark text 🚀 — "
        "{\"model\": \"cl100k_base\", \"tokens\": [1, 2, 3, 4, 5]}\n\n"
    )
    var block_len = len(block.as_bytes())
    var repeats = (target_bytes // block_len) + 1
    var corpus = String(capacity_bytes=repeats * block_len)
    for _ in range(repeats):
        corpus += block
    return corpus^


def _format_f64(val: Float64) -> String:
    # Simple fixed 2-decimal formatter without external dependencies.
    var scaled = Int(val * 100.0 + 0.5)
    var whole = scaled // 100
    var frac = scaled % 100
    if frac < 10:
        return String(whole) + ".0" + String(frac)
    return String(whole) + "." + String(frac)


def main() raises:
    var args = argv()
    var tiktoken_path = String("tests/fixtures/mini.tiktoken")
    if len(args) > 1:
        tiktoken_path = String(args[1])

    var mode = PreTokenizerMode.CL100K
    var mode_name = String("cl100k")
    if len(args) > 2:
        mode_name = String(args[2])
        if mode_name == "o200k":
            mode = PreTokenizerMode.O200K
        elif mode_name == "none":
            mode = PreTokenizerMode.NONE
    elif tiktoken_path.find("o200k") != -1:
        mode = PreTokenizerMode.O200K
        mode_name = String("o200k")

    print("=== ZeroTok v0.2 Benchmark ===")
    print("Vocab file:", tiktoken_path, "| Mode:", mode_name)

    var t0 = perf_counter_ns()
    var tok = Tokenizer.from_tiktoken_file(tiktoken_path, mode)
    var t1 = perf_counter_ns()
    var load_ms = Float64(t1 - t0) / 1_000_000.0
    print("Vocab size:", tok.vocab_size(), "| Load time:", _format_f64(load_ms), "ms")

    # ~1 MB corpus
    var corpus = _build_benchmark_corpus(1_000_000)
    var corpus_bytes = len(corpus.as_bytes())
    var corpus_mb = Float64(corpus_bytes) / (1024.0 * 1024.0)

    # Warmup
    var warmup_tokens = tok.encode_ordinary(corpus)
    var token_count = len(warmup_tokens)
    print(
        "Corpus size:",
        corpus_bytes,
        "bytes (",
        _format_f64(corpus_mb),
        "MB ) ->",
        token_count,
        "tokens",
    )

    var iters = 10

    # 1. encode_ordinary (single-thread, fresh List)
    var enc_start = perf_counter_ns()
    var checksum = 0
    for _ in range(iters):
        var ids = tok.encode_ordinary(corpus)
        checksum += len(ids)
    var enc_end = perf_counter_ns()
    var enc_sec = Float64(enc_end - enc_start) / 1_000_000_000.0
    var enc_mb_s = (corpus_mb * Float64(iters)) / enc_sec
    var enc_mtok_s = (Float64(token_count * iters) / 1_000_000.0) / enc_sec
    print(
        "[encode_ordinary]      ",
        _format_f64(enc_mb_s),
        "MB/s |",
        _format_f64(enc_mtok_s),
        "M tok/s",
    )

    # 2. encode_ordinary_into (single-thread, reused buffer)
    var reuse_buf = List[Int](capacity=token_count + 16)
    var enc_into_start = perf_counter_ns()
    for _ in range(iters):
        reuse_buf.clear()
        tok.encode_ordinary_into(corpus, reuse_buf)
        checksum += len(reuse_buf)
    var enc_into_end = perf_counter_ns()
    var enc_into_sec = Float64(enc_into_end - enc_into_start) / 1_000_000_000.0
    var enc_into_mb_s = (corpus_mb * Float64(iters)) / enc_into_sec
    var enc_into_mtok_s = (Float64(token_count * iters) / 1_000_000.0) / enc_into_sec
    print(
        "[encode_ordinary_into] ",
        _format_f64(enc_into_mb_s),
        "MB/s |",
        _format_f64(enc_into_mtok_s),
        "M tok/s",
    )

    # 3. encode_batch (multi-core via parallelize across 16 documents)
    var batch = List[String](capacity=16)
    var doc = _build_benchmark_corpus(65_536)
    var doc_bytes = len(doc.as_bytes())
    var batch_total_bytes = doc_bytes * 16
    var batch_mb = Float64(batch_total_bytes) / (1024.0 * 1024.0)
    for _ in range(16):
        batch.append(doc)
    var batch_warmup = tok.encode_batch(batch[:])
    var batch_tokens = 0
    for i in range(len(batch_warmup)):
        batch_tokens += len(batch_warmup[i])

    var batch_start = perf_counter_ns()
    for _ in range(iters):
        var b_out = tok.encode_batch(batch[:])
        checksum += len(b_out)
    var batch_end = perf_counter_ns()
    var batch_sec = Float64(batch_end - batch_start) / 1_000_000_000.0
    var batch_mb_s = (batch_mb * Float64(iters)) / batch_sec
    var batch_mtok_s = (Float64(batch_tokens * iters) / 1_000_000.0) / batch_sec
    print(
        "[encode_batch (16 docs)]",
        _format_f64(batch_mb_s),
        "MB/s |",
        _format_f64(batch_mtok_s),
        "M tok/s",
    )

    # 4. decode_bytes (raw unsafe_memcpy)
    var decb_start = perf_counter_ns()
    for _ in range(iters):
        var raw = tok.decode_bytes(warmup_tokens[:])
        checksum += len(raw)
    var decb_end = perf_counter_ns()
    var decb_sec = Float64(decb_end - decb_start) / 1_000_000_000.0
    var decb_mb_s = (corpus_mb * Float64(iters)) / decb_sec
    var decb_mtok_s = (Float64(token_count * iters) / 1_000_000.0) / decb_sec
    print(
        "[decode_bytes]         ",
        _format_f64(decb_mb_s),
        "MB/s |",
        _format_f64(decb_mtok_s),
        "M tok/s",
    )

    # 5. decode (unsafe_memcpy + UTF-8 String)
    var dec_start = perf_counter_ns()
    for _ in range(iters):
        var text = tok.decode(warmup_tokens[:])
        checksum += len(text.as_bytes())
    var dec_end = perf_counter_ns()
    var dec_sec = Float64(dec_end - dec_start) / 1_000_000_000.0
    var dec_mb_s = (corpus_mb * Float64(iters)) / dec_sec
    var dec_mtok_s = (Float64(token_count * iters) / 1_000_000.0) / dec_sec
    print(
        "[decode]               ",
        _format_f64(dec_mb_s),
        "MB/s |",
        _format_f64(dec_mtok_s),
        "M tok/s",
    )

    if checksum == 0:
        print("Unexpected zero checksum")
