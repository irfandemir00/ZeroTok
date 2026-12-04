# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""ZeroTok throughput benchmark: vocab load, encode, EncodeContext reuse, count_tokens, batch, and decode."""

from std.collections import List
from std.pathlib import Path
from std.sys import argv
from std.time import perf_counter_ns

from zerotok.pretokenizer import PreTokenizerMode
from zerotok.tokenizer import EncodeContext, Tokenizer


def _read_if_exists(path: String) -> String:
    if not Path(path).exists():
        return String("")
    try:
        with open(path, "r") as f:
            return f.read()
    except e:
        print("Warning: failed to read", path, ":", e)
        return String("")


def _build_synthetic_corpus(target_bytes: Int) -> String:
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


def _build_real_corpus(target_bytes: Int) -> String:
    """Build a non-repeating real-world corpus from repository source/docs plus varied multi-domain text."""
    var sources = List[String]()
    sources.append("README.md")
    sources.append("src/zerotok/tokenizer/core.mojo")
    sources.append("src/zerotok/pretokenizer/modes.mojo")
    sources.append("src/zerotok/vocab/table.mojo")
    sources.append("src/zerotok/bpe/engine.mojo")
    sources.append("src/zerotok/hf_json/loader.mojo")
    sources.append("src/zerotok/streaming.mojo")
    sources.append("src/zerotok/registry.mojo")
    sources.append("src/zerotok_py.mojo")
    sources.append("tests/test_tokenizer.mojo")
    sources.append("tests/test_hf_json.mojo")
    sources.append("scripts/compare_tiktoken.py")

    var corpus = String(capacity_bytes=target_bytes + 65536)
    for i in range(len(sources)):
        var content = _read_if_exists(sources[i])
        if len(content.as_bytes()) > 0:
            corpus += "### FILE: " + sources[i] + "\n"
            corpus += content
            corpus += "\n\n"

    # Pad up to target_bytes with deterministically unique multi-domain entries (never identical repeats).
    var topics = List[String]()
    topics.append("distributed consensus")
    topics.append("SIMD vectorization")
    topics.append("neural scaling laws")
    topics.append("stream processing")
    topics.append("memory arena allocation")
    topics.append("Unicode normalization")
    topics.append("compiler optimization")
    topics.append("parallel batch inference")

    var cities = List[String]()
    cities.append("İstanbul")
    cities.append("Zürich")
    cities.append("München")
    cities.append("São Paulo")
    cities.append("Montréal")
    cities.append("Kraków")
    cities.append("Reykjavík")
    cities.append("Tokyo 東京")

    var idx = 0
    while len(corpus.as_bytes()) < target_bytes:
        var topic = topics[idx % len(topics)]
        var city = cities[(idx * 3 + 1) % len(cities)]
        var lat = String(40 + (idx % 19)) + "." + String(1000 + (idx * 37) % 8999)
        var lon = String(10 + (idx % 47)) + "." + String(1000 + (idx * 73) % 8999)
        var req_id = String(100000 + idx * 7919)
        var score = String((idx * 17) % 100) + "." + String((idx * 29) % 99)

        corpus += (
            "Record #"
            + String(idx)
            + " ["
            + city
            + "]: Evaluating "
            + topic
            + " on node-"
            + req_id
            + " (coords="
            + lat
            + ","
            + lon
            + "). Throughput improved by "
            + score
            + "% across 16 workers; café & naïve edge-cases verified 🚀.\n"
            + "{\"id\":"
            + req_id
            + ",\"city\":\""
            + city
            + "\",\"topic\":\""
            + topic
            + "\",\"delta\":"
            + score
            + ",\"ok\":true}\n"
        )
        idx += 1

    return corpus^


def _format_f64(val: Float64) -> String:
    var scaled = Int(val * 100.0 + 0.5)
    var whole = scaled // 100
    var frac = scaled % 100
    if frac < 10:
        return String(whole) + ".0" + String(frac)
    return String(whole) + "." + String(frac)


def main() raises:
    """Run ZeroTok Mojo throughput benchmarks for load, encode, count, batch, and decode paths."""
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
        elif mode_name == "gpt2":
            mode = PreTokenizerMode.GPT2
        elif mode_name == "qwen2":
            mode = PreTokenizerMode.QWEN2
        elif mode_name == "none":
            mode = PreTokenizerMode.NONE
    elif tiktoken_path.find("o200k") != -1:
        mode = PreTokenizerMode.O200K
        mode_name = String("o200k")

    var workload = String("real")
    if len(args) > 3:
        workload = String(args[3])

    var corpus_file = String("")
    if len(args) > 4:
        corpus_file = String(args[4])

    print("=== ZeroTok v0.4.2 Benchmark ===")
    print("Vocab file:", tiktoken_path, "| Mode:", mode_name, "| Workload:", workload)

    var t0 = perf_counter_ns()
    var tok = Tokenizer.from_tiktoken_file(tiktoken_path, mode)
    var t1 = perf_counter_ns()
    var load_ms = Float64(t1 - t0) / 1_000_000.0
    print("Vocab size:", tok.vocab_size(), "| Load time:", _format_f64(load_ms), "ms")

    var corpus: String
    if len(corpus_file.as_bytes()) > 0:
        corpus = _read_if_exists(corpus_file)
        if len(corpus.as_bytes()) == 0:
            raise Error("Failed to read corpus file: " + corpus_file)
    elif workload == "synthetic":
        corpus = _build_synthetic_corpus(1_000_000)
    else:
        corpus = _build_real_corpus(1_000_000)

    var corpus_bytes = len(corpus.as_bytes())
    var corpus_mb = Float64(corpus_bytes) / (1024.0 * 1024.0)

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
    var checksum = 0

    # 1. encode_ordinary (single-thread, fresh List)
    var enc_start = perf_counter_ns()
    for _ in range(iters):
        var ids = tok.encode_ordinary(corpus)
        checksum += len(ids)
    var enc_end = perf_counter_ns()
    var enc_sec = Float64(enc_end - enc_start) / 1_000_000_000.0
    print(
        "[encode_ordinary]      ",
        _format_f64((corpus_mb * Float64(iters)) / enc_sec),
        "MB/s |",
        _format_f64((Float64(token_count * iters) / 1_000_000.0) / enc_sec),
        "M tok/s",
    )

    # 2. encode_ordinary_into (reused List + EncodeContext)
    var reuse_buf = List[Int](capacity=token_count + 16)
    var ctx = EncodeContext()
    var enc_into_start = perf_counter_ns()
    for _ in range(iters):
        reuse_buf.clear()
        tok.encode_ordinary_into(corpus, reuse_buf, ctx)
        checksum += len(reuse_buf)
    var enc_into_end = perf_counter_ns()
    var enc_into_sec = Float64(enc_into_end - enc_into_start) / 1_000_000_000.0
    print(
        "[encode_ordinary_into] ",
        _format_f64((corpus_mb * Float64(iters)) / enc_into_sec),
        "MB/s |",
        _format_f64((Float64(token_count * iters) / 1_000_000.0) / enc_into_sec),
        "M tok/s",
    )

    # 3. count_tokens_ordinary (zero output allocation, reused EncodeContext)
    var cnt_start = perf_counter_ns()
    for _ in range(iters):
        var c = tok.count_tokens_ordinary(corpus, ctx)
        checksum += c
    var cnt_end = perf_counter_ns()
    var cnt_sec = Float64(cnt_end - cnt_start) / 1_000_000_000.0
    print(
        "[count_tokens]         ",
        _format_f64((corpus_mb * Float64(iters)) / cnt_sec),
        "MB/s |",
        _format_f64((Float64(token_count * iters) / 1_000_000.0) / cnt_sec),
        "M tok/s",
    )

    # 4. encode_batch (16 distinct slices across CPU cores)
    var batch = List[String](capacity=16)
    var raw_bytes = corpus.as_bytes()
    var slice_len = corpus_bytes // 16
    var batch_total_bytes = slice_len * 16
    var batch_mb = Float64(batch_total_bytes) / (1024.0 * 1024.0)
    for i in range(16):
        var s = i * slice_len
        var e = s + slice_len
        batch.append(String(from_utf8_lossy=raw_bytes[s:e]))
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
    print(
        "[encode_batch (16 docs)]",
        _format_f64((batch_mb * Float64(iters)) / batch_sec),
        "MB/s |",
        _format_f64((Float64(batch_tokens * iters) / 1_000_000.0) / batch_sec),
        "M tok/s",
    )

    # 5. decode_bytes
    var decb_start = perf_counter_ns()
    for _ in range(iters):
        var raw = tok.decode_bytes(warmup_tokens[:])
        checksum += len(raw)
    var decb_end = perf_counter_ns()
    var decb_sec = Float64(decb_end - decb_start) / 1_000_000_000.0
    print(
        "[decode_bytes]         ",
        _format_f64((corpus_mb * Float64(iters)) / decb_sec),
        "MB/s |",
        _format_f64((Float64(token_count * iters) / 1_000_000.0) / decb_sec),
        "M tok/s",
    )

    # 6. decode
    var dec_start = perf_counter_ns()
    for _ in range(iters):
        var text = tok.decode(warmup_tokens[:])
        checksum += len(text.as_bytes())
    var dec_end = perf_counter_ns()
    var dec_sec = Float64(dec_end - dec_start) / 1_000_000_000.0
    print(
        "[decode]               ",
        _format_f64((corpus_mb * Float64(iters)) / dec_sec),
        "MB/s |",
        _format_f64((Float64(token_count * iters) / 1_000_000.0) / dec_sec),
        "M tok/s",
    )

    if checksum == 0:
        print("Unexpected zero checksum")
