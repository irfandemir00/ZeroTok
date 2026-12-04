# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Head-to-head real-world benchmark & exact-match verification:
ZeroTok (Pure Mojo) vs ZeroTok (Python) vs OpenAI tiktoken vs HuggingFace tokenizers.

Uses a non-repeating ~1 MB multi-domain corpus (repository source files + unique
structured records + multilingual UTF-8 + JSON) so chunk-cache hit rates reflect
realistic production workloads.

Run inside WSL2:
    pixi run python3 benchmarks/bench_compare.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


def build_real_corpus(target_bytes: int = 1_000_000) -> str:
    """Assemble a non-repeating multi-domain benchmark corpus of at least `target_bytes` UTF-8 bytes."""
    sources = [
        "README.md",
        "src/zerotok/tokenizer/core.mojo",
        "src/zerotok/pretokenizer/modes.mojo",
        "src/zerotok/vocab/table.mojo",
        "src/zerotok/bpe/engine.mojo",
        "src/zerotok/hf_json/loader.mojo",
        "src/zerotok/streaming.mojo",
        "src/zerotok/registry.mojo",
        "src/zerotok_py.mojo",
        "tests/test_tokenizer.mojo",
        "tests/test_hf_json.mojo",
        "scripts/compare_tiktoken.py",
    ]
    parts: list[str] = []
    for rel in sources:
        p = ROOT / rel
        if p.exists():
            parts.append(f"### FILE: {rel}\n{p.read_text(encoding='utf-8')}\n\n")

    topics = [
        "distributed consensus",
        "SIMD vectorization",
        "neural scaling laws",
        "stream processing",
        "memory arena allocation",
        "Unicode normalization",
        "compiler optimization",
        "parallel batch inference",
    ]
    cities = [
        "İstanbul",
        "Zürich",
        "München",
        "São Paulo",
        "Montréal",
        "Kraków",
        "Reykjavík",
        "Tokyo 東京",
    ]
    total_len = sum(len(x.encode("utf-8")) for x in parts)
    idx = 0
    while total_len < target_bytes:
        topic = topics[idx % len(topics)]
        city = cities[(idx * 3 + 1) % len(cities)]
        lat = f"{40 + (idx % 19)}.{1000 + (idx * 37) % 8999}"
        lon = f"{10 + (idx % 47)}.{1000 + (idx * 73) % 8999}"
        req_id = f"{100000 + idx * 7919}"
        score = f"{(idx * 17) % 100}.{(idx * 29) % 99}"
        rec = (
            f"Record #{idx} [{city}]: Evaluating {topic} on node-{req_id} "
            f"(coords={lat},{lon}). Throughput improved by {score}% across 16 workers; "
            f"café & naïve edge-cases verified 🚀.\n"
            f'{{"id":{req_id},"city":"{city}","topic":"{topic}","delta":{score},"ok":true}}\n'
        )
        parts.append(rec)
        total_len += len(rec.encode("utf-8"))
        idx += 1
    return "".join(parts)


def run_mojo_bench(vocab_path: Path, mode: str, corpus_path: Path) -> dict[str, float]:
    """Run `benchmarks/bench_zerotok.mojo` via Pixi and parse throughput and load metrics."""
    proc = subprocess.run(
        [
            "pixi",
            "run",
            "mojo",
            "run",
            "-I",
            "src",
            "benchmarks/bench_zerotok.mojo",
            str(vocab_path),
            mode,
            "real",
            str(corpus_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    metrics: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"^\[(.+?)\]\s+([\d.]+)\s+MB/s\s+\|\s+([\d.]+)\s+M tok/s", line.strip())
        if m:
            label = m.group(1).strip()
            metrics[label] = float(m.group(2))
            metrics[f"{label}__mtok"] = float(m.group(3))
        lm = re.search(r"Load time:\s+([\d.]+)\s+ms", line)
        if lm:
            metrics["load_ms"] = float(lm.group(1))
    return metrics


def run_python_zerotok_bench(vocab_path: Path, mode: str, corpus: str, iters: int = 10) -> tuple[dict[str, float], list[int]]:
    """Benchmark ZeroTok Python bindings and return `(metrics_dict, reference_token_ids)`."""
    import zerotok

    t0 = time.perf_counter()
    enc = zerotok.from_tiktoken_file(str(vocab_path), mode=mode)
    load_ms = (time.perf_counter() - t0) * 1000.0

    raw = corpus.encode("utf-8")
    corpus_mb = len(raw) / (1024.0 * 1024.0)
    warmup = enc.encode_ordinary(corpus)
    tok_count = len(warmup)

    t_enc = time.perf_counter()
    for _ in range(iters):
        _ = enc.encode_ordinary(corpus)
    enc_sec = time.perf_counter() - t_enc

    t_cnt = time.perf_counter()
    for _ in range(iters):
        _ = enc.count_tokens_ordinary(corpus)
    cnt_sec = time.perf_counter() - t_cnt

    # 16 distinct slices
    slice_len = len(raw) // 16
    batch = [
        raw[i * slice_len : (i + 1) * slice_len].decode("utf-8", errors="replace")
        for i in range(16)
    ]
    batch_mb = (sum(len(b.encode("utf-8")) for b in batch)) / (1024.0 * 1024.0)
    _ = enc.encode_ordinary_batch(batch)
    t_bat = time.perf_counter()
    for _ in range(iters):
        _ = enc.encode_ordinary_batch(batch)
    bat_sec = time.perf_counter() - t_bat

    t_dec = time.perf_counter()
    for _ in range(iters):
        _ = enc.decode(warmup)
    dec_sec = time.perf_counter() - t_dec

    t_decb = time.perf_counter()
    for _ in range(iters):
        _ = enc.decode_bytes(warmup)
    decb_sec = time.perf_counter() - t_decb

    return {
        "load_ms": round(load_ms, 2),
        "encode_ordinary": round((corpus_mb * iters) / enc_sec, 2),
        "count_tokens": round((corpus_mb * iters) / cnt_sec, 2),
        "encode_batch (16 docs)": round((batch_mb * iters) / bat_sec, 2),
        "decode": round((corpus_mb * iters) / dec_sec, 2),
        "decode_bytes": round((corpus_mb * iters) / decb_sec, 2),
        "tokens": tok_count,
    }, warmup


def run_tiktoken_bench_and_verify(
    encoding_name: str, corpus_path: Path, expected_ids: list[int], iters: int = 10
) -> dict[str, float | bool]:
    """Benchmark `tiktoken` in an isolated `uv` environment and verify exact token ID parity."""
    script = """
import json, sys, time
from pathlib import Path
import tiktoken

enc_name = sys.argv[1]
corpus_path = Path(sys.argv[2])
expected_path = Path(sys.argv[3])
iters = int(sys.argv[4])

corpus = corpus_path.read_text(encoding="utf-8")
raw = corpus.encode("utf-8")
corpus_mb = len(raw) / (1024.0 * 1024.0)

t0 = time.perf_counter()
enc = tiktoken.get_encoding(enc_name)
# Force lazy initialization on load timing
_ = enc.encode_ordinary("warmup")
load_ms = (time.perf_counter() - t0) * 1000.0

ids = enc.encode_ordinary(corpus)
expected = json.loads(expected_path.read_text(encoding="utf-8"))
exact_match = (ids == expected)

t_enc = time.perf_counter()
for _ in range(iters):
    _ = enc.encode_ordinary(corpus)
enc_sec = time.perf_counter() - t_enc

slice_len = len(raw) // 16
batch = [raw[i * slice_len : (i + 1) * slice_len].decode("utf-8", errors="replace") for i in range(16)]
batch_mb = sum(len(b.encode("utf-8")) for b in batch) / (1024.0 * 1024.0)
_ = enc.encode_ordinary_batch(batch, num_threads=16)
t_bat = time.perf_counter()
for _ in range(iters):
    _ = enc.encode_ordinary_batch(batch, num_threads=16)
bat_sec = time.perf_counter() - t_bat

t_dec = time.perf_counter()
for _ in range(iters):
    _ = enc.decode(ids)
dec_sec = time.perf_counter() - t_dec

print(json.dumps({
    "exact_match": exact_match,
    "tokens": len(ids),
    "load_ms": round(load_ms, 2),
    "encode_ordinary": round((corpus_mb * iters) / enc_sec, 2),
    "encode_batch (16 docs)": round((batch_mb * iters) / bat_sec, 2),
    "decode": round((corpus_mb * iters) / dec_sec, 2),
}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(expected_ids, tf)
        exp_path = tf.name
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "CONDA")) and k != "VIRTUAL_ENV"
    }
    try:
        proc = subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "tiktoken",
                "python",
                "-c",
                script,
                encoding_name,
                str(corpus_path),
                exp_path,
                str(iters),
            ],
            cwd=ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        if os.path.exists(exp_path):
            os.remove(exp_path)


def verify_hf_tokenizers_match() -> dict[str, object]:
    """Verify `zerotok.from_hf_json` against HuggingFace `tokenizers` on the mini fixture."""
    import zerotok

    fixture = ROOT / "tests" / "fixtures" / "mini_hf_tokenizer.json"
    enc = zerotok.from_hf_json(str(fixture))
    samples = [
        "",
        "hello world",
        "ZeroTok",
        "Café ZeroTok\n\nhello world 🚀🔥",
        "I'm don't 123456!?\n\n  spaced",
        "hello<|endoftext|>ZeroTok<|begin_of_text|>",
    ]
    zt_out = [enc.encode(s, allow_special=True) for s in samples]

    hf_script = """
import json, sys
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
samples = json.loads(sys.argv[2])
print(json.dumps([tok.encode(s, add_special_tokens=True).ids for s in samples]))
"""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "CONDA")) and k != "VIRTUAL_ENV"
    }
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "tokenizers",
            "python",
            "-c",
            hf_script,
            str(fixture),
            json.dumps(samples),
        ],
        cwd=ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"HF tokenizers failed:\n{proc.stderr}\n{proc.stdout}")
    hf_out = json.loads(proc.stdout.strip().splitlines()[-1])
    mismatches = [
        {"sample": s, "zerotok": z, "hf": h}
        for s, z, h in zip(samples, zt_out, hf_out)
        if z != h
    ]
    return {"checked": len(samples), "mismatches": mismatches}


def main() -> int:
    """Run HF parity checks and head-to-head `cl100k_base`/`o200k_base` benchmarks, printing JSON."""
    cl_path = ROOT / "data" / "cl100k_base.tiktoken"
    o2_path = ROOT / "data" / "o200k_base.tiktoken"
    if not cl_path.exists() or not o2_path.exists():
        print("Run `pixi run fetch-cl100k && pixi run fetch-o200k` first.", file=sys.stderr)
        return 1

    corpus = build_real_corpus(1_000_000)
    corpus_bytes = len(corpus.encode("utf-8"))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(corpus)
        corpus_path = Path(tf.name)

    try:
        report: dict[str, object] = {
            "corpus_bytes": corpus_bytes,
            "corpus_mb": round(corpus_bytes / (1024.0 * 1024.0), 3),
            "hf_tokenizers_verify": verify_hf_tokenizers_match(),
            "results": {},
        }

        for enc_name, vocab_path, mode in (
            ("cl100k_base", cl_path, "cl100k"),
            ("o200k_base", o2_path, "o200k"),
        ):
            mojo_m = run_mojo_bench(vocab_path, mode, corpus_path)
            py_m, py_ids = run_python_zerotok_bench(vocab_path, mode, corpus)
            tik_m = run_tiktoken_bench_and_verify(enc_name, corpus_path, py_ids)
            if not tik_m["exact_match"]:
                raise AssertionError(f"Token mismatch on {enc_name} real corpus!")
            report["results"][enc_name] = {
                "mojo": mojo_m,
                "python": py_m,
                "tiktoken": tik_m,
            }

        print(json.dumps(report, indent=2))
        return 0
    finally:
        if corpus_path.exists():
            corpus_path.unlink()


if __name__ == "__main__":
    sys.exit(main())
