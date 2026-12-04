# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Factory functions for loading pretrained, `.tiktoken`, and HuggingFace encodings."""

from __future__ import annotations

from . import _zerotok
from .encoding import Encoding


def encoding_name_for_model(model_name: str) -> str:
    """Resolve a model name (e.g. `'gpt-4o'`) to its canonical encoding name.

    Raises:
        RuntimeError: If `model_name` cannot be mapped to a supported encoding.
    """
    return _zerotok.encoding_name_for_model(model_name)


def get_encoding(
    encoding_name: str,
    *,
    cache_dir: str = "",
    auto_download: bool = True,
) -> Encoding:
    """Load a pretrained encoding (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`).

    Args:
        encoding_name: Canonical encoding identifier.
        cache_dir: Optional directory containing or receiving `.tiktoken` cache files.
        auto_download: Download missing vocabulary files when True.

    Returns:
        Configured `Encoding` instance with standard special tokens registered.
    """
    inner = _zerotok.PyTokenizer("pretrained", encoding_name, cache_dir, bool(auto_download))
    return Encoding(inner, name=encoding_name)


def encoding_for_model(
    model_name: str,
    *,
    cache_dir: str = "",
    auto_download: bool = True,
) -> Encoding:
    """Load the `Encoding` associated with `model_name` (e.g. `'gpt-4o'`, `'gpt-4'`).

    Args:
        model_name: Model name or prefix supported by `encoding_name_for_model`.
        cache_dir: Optional cache directory override.
        auto_download: Download missing vocabulary files when True.
    """
    enc_name = encoding_name_for_model(model_name)
    inner = _zerotok.PyTokenizer("for_model", model_name, cache_dir, bool(auto_download))
    return Encoding(inner, name=enc_name)


def from_tiktoken_file(path: str, mode: str = "cl100k") -> Encoding:
    """Load a `.tiktoken` vocabulary file from disk with pre-tokenizer `mode`.

    Args:
        path: Filesystem path to the `.tiktoken` vocabulary file.
        mode: Pre-tokenizer mode (`cl100k`, `o200k`, `gpt2`, `llama3`, `qwen2`, `none`).
    """
    inner = _zerotok.PyTokenizer("tiktoken_file", path, mode)
    return Encoding(inner, name=f"tiktoken:{mode}")


def from_hf_json(path: str, mode: str = "auto") -> Encoding:
    """Load a HuggingFace `tokenizer.json` (ByteLevel BPE) file from disk.

    Args:
        path: Filesystem path to `tokenizer.json`.
        mode: Pre-tokenizer override or `"auto"` to infer from `pre_tokenizer` metadata.
    """
    inner = _zerotok.PyTokenizer("hf_json", path, mode)
    return Encoding(inner, name=f"hf:{mode}")
