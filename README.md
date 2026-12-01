# ZeroTok

[![ZeroTok CI](https://github.com/irfandemir00/ZeroTok/actions/workflows/ci.yml/badge.svg)](https://github.com/irfandemir00/ZeroTok/actions/workflows/ci.yml)
[![Mojo 1.2+](https://img.shields.io/badge/Mojo-1.2%2B-orange.svg)](https://docs.modular.com/mojo/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**ZeroTok** is a **100% pure Mojo** (zero Python runtime dependency in core), zero-copy (`Span` / `StringSpan`), `SIMD`-accelerated Byte-Pair Encoding (BPE) tokenizer library — now with **drop-in native Python bindings (`_zerotok.so`)**, **HuggingFace `tokenizer.json` (ByteLevel BPE)** support, **`StreamingDecoder`**, **`count_tokens`**, **`encode_with_offsets`**, and **one-line pretrained caching**.

It produces **100% exact token-ID matches** with OpenAI's `cl100k_base` / `o200k_base` (`tiktoken`) and HuggingFace `tokenizers` while running **3.5×–8.7× faster** in pure Mojo (and **2.6×–7.4× faster** from Python) on a **non-repeating 1 MB multi-domain real-world corpus**.

<p align="center">
  <img src="docs/assets/benchmark_chart.svg" alt="ZeroTok v0.4 vs OpenAI tiktoken Real-World Benchmark Chart" width="100%" />
</p>

---

## Why ZeroTok?

- **Zero Python / C / Rust Dependencies in Core:** Pure Mojo (`std.*` + `max.algorithm`) from `.tiktoken` Base64 decoding and `tokenizer.json` parsing to BPE merging and UTF-8 decoding.
- **Native Python C-Extension (`_zerotok.so`):** Drop-in `tiktoken`-compatible Python API (`get_encoding`, `encoding_for_model`, `from_hf_json`, `count_tokens`, `StreamingDecoder`) compiled straight from Mojo via `PythonModuleBuilder`.
- **OpenAI + Open-Weight Coverage:** Supports `cl100k_base`, `o200k_base`, `r50k_base` / `p50k_base` / `p50k_edit` (`.tiktoken`), plus HuggingFace `tokenizer.json` ByteLevel BPE (`GPT-2`, `Llama 3`, `Qwen2`, `DeepSeek` explicit merge tables).
- **Production LLM Utilities:**
  - `count_tokens` / `count_tokens_ordinary` (counts tokens without allocating a token ID list)
  - `StreamingDecoder` (UTF-8 boundary-safe token-by-token streaming so multi-byte emojis/accents never tear)
  - `encode_with_offsets` (exact UTF-8 `(id, byte_start, byte_end)` spans for highlighting / PII redaction)
  - `EncodeContext` buffer reuse + `encode_batch` / `decode_batch` multi-core parallelism
  - `Tokenizer.from_pretrained("o200k_base")` & `Tokenizer.for_model("gpt-4o")` with `~/.cache/zerotok` auto-caching

---

## Real-World Benchmarks (`ZeroTok v0.4` vs `tiktoken`)

Measured on WSL2 x86_64 across a **non-repeating 1,000,053-byte (`0.954 MB`) multi-domain corpus** (ZeroTok's Mojo/Python source files, unique structured records, JSON payloads, multilingual UTF-8, and emojis — verified for 100% token-ID equality: `302,653` tokens on `cl100k_base`, `297,624` tokens on `o200k_base`):

| Vocabulary | Operation | **ZeroTok Pure Mojo** | **ZeroTok Python (`.so`)** | **tiktoken (Rust/Py)** | Mojo Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`cl100k_base`** | Cold load | **41.7 ms** | **29.8 ms** | 3200.6 ms | **76.8×** |
| **`cl100k_base`** | `encode_ordinary` | **62.59 MB/s** (`19.86 M tok/s`) | **47.54 MB/s** | 10.70 MB/s | **5.8×** (Py: **4.4×**) |
| **`cl100k_base`** | `encode_ordinary_into` | **70.66 MB/s** (`22.42 M tok/s`) | — | — | **6.6×** |
| **`cl100k_base`** | `count_tokens` | **71.38 MB/s** (`22.65 M tok/s`) | **79.34 MB/s** | — | **7.4×** (Py vs `encode`) |
| **`cl100k_base`** | `encode_batch (16 docs)` | **271.06 MB/s** (`86.02 M tok/s`) | **88.31 MB/s** | 31.28 MB/s | **8.7×** (Py: **2.8×**) |
| **`cl100k_base`** | `decode` / `decode_bytes` | **480.24** / **614.10 MB/s** | 45.39 MB/s | 97.56 MB/s | **4.9×** / **6.3×** |
| **`o200k_base`** | Cold load | **170.9 ms** | **64.1 ms** | 3122.0 ms | **18.3×** |
| **`o200k_base`** | `encode_ordinary` | **55.81 MB/s** (`17.41 M tok/s`) | **41.04 MB/s** | 15.81 MB/s | **3.5×** (Py: **2.6×**) |
| **`o200k_base`** | `count_tokens` | **58.66 MB/s** (`18.31 M tok/s`) | **64.86 MB/s** | — | **4.1×** (Py vs `encode`) |
| **`o200k_base`** | `encode_batch (16 docs)` | **237.83 MB/s** (`74.22 M tok/s`) | **80.05 MB/s** | 48.14 MB/s | **4.9×** (Py: **1.7×**) |
| **`o200k_base`** | `decode` / `decode_bytes` | **451.26** / **559.57 MB/s** | 47.49 MB/s | 137.69 MB/s | **3.3×** / **4.1×** |

Reproduce directly on your machine:
```bash
pixi run fetch-cl100k && pixi run fetch-o200k
pixi run build-py
pixi run python3 benchmarks/bench_compare.py
```

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="ZeroTok v0.4 Architecture Pipeline" width="100%" />
</p>

- **Flat Byte Arena + Open-Addressed Hash Tables (`Vocab`)**: Contiguous `List[UInt8]` arena, `FNV-1a + SplitMix64` open-addressed token lookup, `256`-entry single-byte LUT, and open-addressed `(left_id, right_id) -> (rank, result_id)` merge table for HuggingFace `tokenizer.json`.
- **Deterministic Regex-Free SIMD Pre-Tokenizers**: `CL100K` / `LLAMA3`, `O200K`, `GPT2` (`r50k_base` / `p50k_base`), and `QWEN2` modes emitting zero-copy `ChunkSpan(start, end)` bounds.
- **Hybrid BPE + Direct-Mapped `ChunkCache`**: O(1) vocab fast-path, generation-resettable direct-mapped chunk cache, in-place linear scan for `<= 64` bytes, and doubly linked list + binary min-heap (`O(n log n)`) for `> 64` bytes.
- **UTF-8 Boundary-Safe `StreamingDecoder`**: Buffers trailing 1–3 incomplete UTF-8 continuation bytes across token boundaries and emits replacement `U+FFFD` immediately on invalid bytes without stalling.

---

## Setup (Linux, macOS, and Windows WSL2)

> **Note (Windows):** The Mojo toolchain targets Linux (`linux-64`, `linux-aarch64`) and macOS (`osx-arm64`). On Windows, run inside **WSL2 (Ubuntu)** with Pixi.

```bash
curl -fsSL https://pixi.sh/install.sh | bash
cd ZeroTok
pixi install
pixi run mojo --version
```

---

## Quick Start (Mojo)

```mojo
from zerotok import (
    EncodeContext,
    PreTokenizerMode,
    StreamingDecoder,
    Tokenizer,
)

def main() raises:
    # 1. One-line pretrained OpenAI encoding (auto-caches to ~/.cache/zerotok)
    var tok = Tokenizer.for_model("gpt-4o")

    var ids = tok.encode("Hello ZeroTok! <|endoftext|>", allow_special=True)
    print("Tokens:", len(ids), "Decoded:", tok.decode(ids[:]))

    # 2. Zero-alloc buffer reuse & token counting
    var ctx = EncodeContext()
    var reusable = List[Int]()
    tok.encode_ordinary_into("Reuse me across requests", reusable, ctx)
    var n_tok = tok.count_tokens("Count without allocating a token list", ctx)

    # 3. Byte offsets & UTF-8 boundary-safe streaming decode
    var offs = tok.encode_with_offsets("Café 🚀", ctx)
    var stream = StreamingDecoder()
    for i in range(len(ids)):
        _ = stream.push(tok, ids[i])
    _ = stream.flush()

    # 4. Load HuggingFace tokenizer.json (Llama 3 / GPT-2 / Qwen2 ByteLevel BPE)
    var hf = Tokenizer.from_hf_json("tests/fixtures/mini_hf_tokenizer.json")
    _ = hf.encode("hello world")
```

## Quick Start (Python)

Install a self-contained wheel (no Mojo or Pixi installation required):

```bash
# From PyPI (once published)
pip install zerotok

# Or install a prebuilt wheel directly from GitHub Releases
pip install https://github.com/irfandemir00/ZeroTok/releases/download/v0.4.0/zerotok-0.4.0-py3-none-manylinux_2_35_x86_64.whl

# Or build a self-contained wheel locally with Pixi + Mojo
pixi run build-wheel && pip install dist/zerotok-*.whl
```

Use it as a drop-in `tiktoken` replacement or load HuggingFace `tokenizer.json` directly:

```python
import zerotok

# Drop-in tiktoken-compatible API
enc = zerotok.encoding_for_model("gpt-4o")  # or zerotok.get_encoding("cl100k_base")
ids = enc.encode("Hello ZeroTok! <|endoftext|>", allowed_special="all")
assert enc.decode(ids) == "Hello ZeroTok! <|endoftext|>"

# Fast token counting (no Python list[int] built) & byte offsets
n = enc.count_tokens("Prompt budget check without list allocation")
offsets = enc.encode_with_offsets("Café 🚀")

# Multi-core parallel batch encode & decode
batches = enc.encode_batch(["doc one", "doc two", "doc three"])
texts = enc.decode_batch(batches)

# UTF-8 boundary-safe LLM streaming decoder
stream = enc.streaming_decoder()
text_chunk = "".join(stream.push(tid) for tid in ids) + stream.flush()

# HuggingFace tokenizer.json (ByteLevel BPE)
hf_enc = zerotok.from_hf_json("tests/fixtures/mini_hf_tokenizer.json")
```

---

## Project Structure

```text
ZeroTok/
├── pixi.toml                              # Pixi workspace, c-compiler, and tasks
├── pyproject.toml                         # Python package metadata (v0.4.0)
├── setup.py                               # Binary py3-none-<platform> wheel shim
├── .github/workflows/
│   ├── ci.yml                             # Linux & macOS CI (Mojo + Python tests, bench, pkg)
│   └── release-wheels.yml                 # Automated Linux x86_64/ARM64 & macOS wheel builds + PyPI
├── docs/assets/
│   ├── benchmark_chart.svg                # Real-world 1 MB throughput chart
│   └── architecture.svg                   # Pure Mojo zero-copy pipeline diagram
├── src/
│   ├── zerotok_py.mojo                    # Native Python C-API extension (_zerotok.so)
│   └── zerotok/
│       ├── __init__.mojo                  # Public Mojo API re-exports
│       ├── base64.mojo                    # SIMD-validated pure Mojo Base64 decoder
│       ├── vocab.mojo                     # Flat byte arena, open-addressed vocab & explicit merge tables
│       ├── pretokenizer.mojo              # SIMD CL100K/LLAMA3, O200K, GPT2, QWEN2 pre-tokenizers
│       ├── bpe.mojo                       # Hybrid BPE engine + ChunkCache + explicit HF merges
│       ├── streaming.mojo                 # UTF-8 boundary-safe StreamingDecoder
│       ├── registry.mojo                  # Pretrained encoding registry & ~/.cache/zerotok auto-cache
│       ├── hf_json.mojo                   # Pure Mojo HuggingFace tokenizer.json (ByteLevel BPE) loader
│       └── tokenizer.mojo                 # Tokenizer, EncodeContext, TokenOffset, parallel batch APIs
├── python/zerotok/__init__.py             # Pythonic tiktoken-compatible wrapper
├── tests/
│   ├── fixtures/
│   │   ├── mini.tiktoken                  # Offline .tiktoken test fixture
│   │   └── mini_hf_tokenizer.json         # Offline HuggingFace tokenizer.json fixture
│   ├── test_base64.mojo
│   ├── test_vocab.mojo
│   ├── test_pretokenizer.mojo
│   ├── test_tokenizer.mojo
│   ├── test_streaming.mojo
│   ├── test_hf_json.mojo
│   └── test_python_bindings.py
├── benchmarks/
│   ├── bench_zerotok.mojo                 # Real non-repeating & synthetic Mojo benchmark
│   └── bench_compare.py                   # Head-to-head ZeroTok (Mojo+Py) vs tiktoken & HF tokenizers
└── scripts/
    ├── build_wheel.py                     # Self-contained wheel builder (auditwheel / delocate)
    ├── dump_tokens.mojo                   # Mojo token dumper for verification
    └── compare_tiktoken.py                # Exact token-ID & streaming/offset check vs OpenAI tiktoken
```

---

## Tests, Benchmarks & Verification

```bash
# Run all 6 pure Mojo unit test suites (offline)
pixi run test

# Build native Mojo Python extension and run Python tests (offline)
pixi run test-py

# Run real-world non-repeating 1 MB comparison vs tiktoken & HuggingFace tokenizers
pixi run fetch-cl100k && pixi run fetch-o200k
pixi run python3 benchmarks/bench_compare.py

# Verify exact token-ID, offset, and streaming parity against OpenAI tiktoken
uv run --no-project --with tiktoken python3 scripts/compare_tiktoken.py

# Precompile Mojo package (.mojoc)
pixi run build-pkg
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
