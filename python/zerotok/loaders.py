"""Factory functions for loading pretrained, `.tiktoken`, and HuggingFace encodings."""

from __future__ import annotations

from . import _zerotok
from .encoding import Encoding


def encoding_name_for_model(model_name: str) -> str:
    """Resolve a model name (e.g. `'gpt-4o'`) to its encoding name."""
    return _zerotok.encoding_name_for_model(model_name)


def get_encoding(
    encoding_name: str,
    *,
    cache_dir: str = "",
    auto_download: bool = True,
) -> Encoding:
    """Load a pretrained OpenAI encoding (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`)."""
    inner = _zerotok.PyTokenizer("pretrained", encoding_name, cache_dir, bool(auto_download))
    return Encoding(inner, name=encoding_name)


def encoding_for_model(
    model_name: str,
    *,
    cache_dir: str = "",
    auto_download: bool = True,
) -> Encoding:
    """Load the encoding corresponding to `model_name` (e.g. `'gpt-4o'`, `'gpt-4'`)."""
    enc_name = encoding_name_for_model(model_name)
    inner = _zerotok.PyTokenizer("for_model", model_name, cache_dir, bool(auto_download))
    return Encoding(inner, name=enc_name)


def from_tiktoken_file(path: str, mode: str = "cl100k") -> Encoding:
    """Load a `.tiktoken` vocabulary file with pre-tokenizer `mode` (`cl100k`, `o200k`, `gpt2`, `llama3`, `qwen2`, `none`)."""
    inner = _zerotok.PyTokenizer("tiktoken_file", path, mode)
    return Encoding(inner, name=f"tiktoken:{mode}")


def from_hf_json(path: str, mode: str = "auto") -> Encoding:
    """Load a HuggingFace `tokenizer.json` (ByteLevel BPE) file."""
    inner = _zerotok.PyTokenizer("hf_json", path, mode)
    return Encoding(inner, name=f"hf:{mode}")
