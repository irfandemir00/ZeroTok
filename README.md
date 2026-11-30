# ZeroTok

[![ZeroTok CI](https://github.com/irfandemir00/ZeroTok/actions/workflows/ci.yml/badge.svg)](https://github.com/irfandemir00/ZeroTok/actions/workflows/ci.yml)
[![Mojo 1.2+](https://img.shields.io/badge/Mojo-1.2%2B-orange.svg)](https://docs.modular.com/mojo/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**ZeroTok** is a **100% pure Mojo** (zero Python runtime dependency), zero-copy (`Span` / `StringSpan`), `SIMD`-accelerated Byte-Pair Encoding (BPE) tokenizer library.

It produces **exact token-for-token matches** with OpenAI's `cl100k_base` and `o200k_base` vocabularies while running **6.8×–10.4× faster** than official `tiktoken` on the same hardware.

---

## Why ZeroTok?

- **Zero Python / C / Rust Dependencies:** Pure Mojo (`std.*` + `max.algorithm`) from `.tiktoken` Base64 decoding to BPE merging and UTF-8 decoding.
- **Fast Cold Start:** Loads 100K tokens (`cl100k_base`) in **~33 ms** and 200K tokens (`o200k_base`) in **~58 ms** into a flat contiguous byte arena.
- **Exact Token Compatibility:** Deterministic, regex-free pure Mojo `cl100k_base` and `o200k_base` pre-tokenizers verified for 100% token-ID equivalence against OpenAI `tiktoken`.
- **Multi-Core & Zero-Alloc Ready:** Reuse buffers with `encode_into`, scale across cores with `encode_batch`, and decode raw bytes via two-pass `unsafe_memcpy`.

---

## Benchmarks (`ZeroTok v0.2` vs official `tiktoken` on the same machine)

Measured on the same WSL2 x86_64 machine across a ~1 MB (`1,000,132`-byte) mixed corpus (English prose, Mojo/Python code, UTF-8 accents, JSON, and emojis), averaged over 10 iterations (both engines produce the exact same `344,766` tokens on `cl100k_base` and `326,130` tokens on `o200k_base`):

| Vocabulary | Operation | **ZeroTok v0.2 (Mojo)** | **tiktoken (Rust/Python)** | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **`cl100k_base`** | `encode_ordinary` | **67.73 MB/s** (`24.48 M tok/s`) | 9.90 MB/s (`3.58 M tok/s`) | **6.8x** |
| **`cl100k_base`** | `encode_ordinary_into` | **80.83 MB/s** (`29.22 M tok/s`) | — | **8.2x** |
| **`cl100k_base`** | `encode_batch (16 docs)` | **345.34 MB/s** (`124.83 M tok/s`) | 33.31 MB/s (`12.03 M tok/s`) | **10.4x** |
| **`cl100k_base`** | `decode` / `decode_bytes` | **487.12** / **667.73 MB/s** (`176.1` / `241.4 M tok/s`) | 119.01 MB/s (`43.02 M tok/s`) | **4.1x** / **5.6x** |
| **`o200k_base`** | `encode_ordinary` | **62.27 MB/s** (`21.29 M tok/s`) | 17.28 MB/s (`5.91 M tok/s`) | **3.6x** |
| **`o200k_base`** | `encode_batch (16 docs)` | **264.47 MB/s** (`90.43 M tok/s`) | 49.04 MB/s (`16.76 M tok/s`) | **5.4x** |
| **`o200k_base`** | `decode` / `decode_bytes` | **458.82** / **716.38 MB/s** (`156.9` / `245.0 M tok/s`) | 179.52 MB/s (`61.38 M tok/s`) | **2.6x** / **4.0x** |

---

## Architecture Highlights

- **Flat Byte Arena + Open-Addressed Hash Table (`Vocab`)**:
  - Stores all token byte sequences contiguously in a single `List[UInt8]` arena.
  - Power-of-two, linear-probing hash table (`FNV-1a + SplitMix64`) with zero heap allocations per `Span[UInt8] -> Int` lookup.
  - Vectorized byte comparisons (`bytes_equal_simd`) and newline/space scanning (`find_byte_simd`) via `simd_width_of[DType.uint8]()`.
- **Pure Mojo `cl100k_base` & `o200k_base` Pre-Tokenizers**:
  - SIMD fast-paths for contiguous ASCII letter, lowercase, space, and punctuation runs, emitting zero-copy `ChunkSpan(start, end)` bounds.
- **Hybrid BPE Engine + Direct-Mapped `ChunkCache`**:
  - **Fast Path 1**: O(1) whole-chunk lookup in `Vocab`.
  - **Fast Path 2 (`ChunkCache`)**: Generation-resettable O(1) direct-mapped cache for repeated multi-token chunks.
  - **Short / Long BPE**: Cache-friendly in-place scan for chunks `<= 64` bytes; doubly linked list + binary min-heap ($O(n \log n)$) for chunks `> 64` bytes.
- **Two-Pass `unsafe_memcpy` Decode**:
  - `decode_bytes` computes exact byte length in pass 1 and copies directly with `unsafe_memcpy` into a single allocation; `decode` uses `String(from_utf8_lossy=...)` to safely replace invalid UTF-8 sequences with `U+FFFD`.

---

## Project Structure

```text
ZeroTok/
├── pixi.toml                        # Pixi workspace, dependencies, and tasks
├── LICENSE                          # Apache License 2.0
├── .gitignore
├── .github/workflows/ci.yml         # Linux & macOS CI (test, bench, package)
├── README.md
├── src/
│   └── zerotok/
│       ├── __init__.mojo            # Public API re-exports
│       ├── base64.mojo              # SIMD-validated pure Mojo Base64 decoder
│       ├── vocab.mojo               # Flat byte arena, open-addressed hash table, .tiktoken loader
│       ├── pretokenizer.mojo        # SIMD ASCII + UTF-8 cl100k_base & o200k_base pre-tokenizers
│       ├── bpe.mojo                 # Hybrid BPE engine + ChunkCache
│       └── tokenizer.mojo           # Tokenizer API (encode, encode_into, encode_batch, unsafe_memcpy decode)
├── tests/
│   ├── fixtures/
│   │   └── mini.tiktoken            # 312-entry offline test & benchmark vocabulary (0..255 + merges)
│   ├── test_base64.mojo
│   ├── test_vocab.mojo
│   ├── test_pretokenizer.mojo
│   └── test_tokenizer.mojo
├── benchmarks/
│   └── bench_zerotok.mojo           # Load, encode, encode_into, encode_batch, decode_bytes, decode benchmark
└── scripts/
    ├── dump_tokens.mojo             # Mojo token dumper for exact-match verification
    └── compare_tiktoken.py          # Optional exact-match verification against OpenAI tiktoken
```

---

## Setup (Linux, macOS, and Windows WSL2)

> **Note (Windows):** The Mojo toolchain targets Linux (`linux-64`, `linux-aarch64`) and macOS (`osx-arm64`). On Windows, run inside **WSL2 (Ubuntu)** with Pixi.

```bash
# 1. Install Pixi (if not installed)
curl -fsSL https://pixi.sh/install.sh | bash

# 2. Install Mojo environment and verify version
cd ZeroTok
pixi install
pixi run mojo --version
```

---

## Quick Start

```mojo
from zerotok import PreTokenizerMode, Tokenizer

def main() raises:
    # Load cl100k_base (GPT-4) or o200k_base (GPT-4o)
    var tok = Tokenizer.from_tiktoken_file(
        "data/o200k_base.tiktoken", PreTokenizerMode.O200K
    )
    tok.add_o200k_special_tokens()

    var ids = tok.encode("Hello ZeroTok! <|endoftext|>", allow_special=True)
    var text = tok.decode(ids[:])
    print("Tokens:", len(ids), "Decoded:", text)

    # Zero-allocation buffer reuse
    var reusable = List[Int]()
    tok.encode_ordinary_into("hello world", reusable)
```

---

## Tests, Benchmarks & Verification

```bash
# Run all unit tests (26/26 offline with mini.tiktoken)
pixi run test

# Run offline benchmark (~1 MB corpus with mini.tiktoken)
pixi run bench

# Fetch real OpenAI cl100k_base / o200k_base vocabularies and benchmark
pixi run fetch-cl100k && pixi run bench-cl100k
pixi run fetch-o200k && pixi run bench-o200k

# Optional: verify 100% token-ID match against official OpenAI tiktoken
uv run --with tiktoken python3 scripts/compare_tiktoken.py

# Precompile Mojo package (.mojoc)
pixi run build-pkg
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
