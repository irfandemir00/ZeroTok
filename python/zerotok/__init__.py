"""ZeroTok — 100% pure Mojo, SIMD-accelerated BPE tokenizer with native Python bindings."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal

from . import _zerotok

__version__ = "0.4.0"

__all__ = [
    "Encoding",
    "StreamingDecoder",
    "encoding_for_model",
    "encoding_name_for_model",
    "from_hf_json",
    "from_tiktoken_file",
    "get_encoding",
]


class StreamingDecoder:
    """UTF-8 boundary-safe streaming decoder for token-by-token LLM output."""

    def __init__(self, encoding: Encoding) -> None:
        self._tok = encoding._inner
        self._dec = _zerotok.PyStreamingDecoder()

    def push(self, token_id: int) -> str:
        """Append a single token ID and return any newly completed UTF-8 text."""
        return self._dec.push_token(self._tok, int(token_id))

    def push_many(self, token_ids: Sequence[int]) -> str:
        """Append multiple token IDs and return any newly completed UTF-8 text."""
        return self._dec.push_many(self._tok, token_ids)

    def flush(self) -> str:
        """Flush remaining buffered bytes at end-of-stream (lossy on truncated UTF-8)."""
        return self._dec.flush()

    def reset(self) -> None:
        """Clear any buffered incomplete UTF-8 bytes."""
        self._dec.reset()

    @property
    def has_pending(self) -> bool:
        """Whether incomplete trailing UTF-8 bytes are currently buffered."""
        return bool(self._dec.has_pending())


class Encoding:
    """Drop-in `tiktoken`-compatible wrapper backed by compiled native Mojo code."""

    def __init__(self, inner: _zerotok.PyTokenizer, name: str = "custom") -> None:
        self._inner = inner
        self.name = name

    @property
    def n_vocab(self) -> int:
        return int(self._inner.vocab_size())

    @property
    def vocab_size(self) -> int:
        return int(self._inner.vocab_size())

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode `text` ignoring all special tokens."""
        return self._inner.encode_ordinary(text)

    def encode(
        self,
        text: str,
        *,
        allow_special: bool | None = None,
        allowed_special: Collection[str] | Literal["all"] = (),
        disallowed_special: Collection[str] | Literal["all"] = "all",
    ) -> list[int]:
        """Encode `text` into token IDs.

        Supports both ZeroTok-style `allow_special=True/False` and `tiktoken`-style
        `allowed_special="all"` / `disallowed_special=()`.
        """
        if allow_special is not None:
            try:
                return self._inner.encode(text, bool(allow_special))
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc

        if allowed_special == "all":
            return self._inner.encode(text, True)
        if disallowed_special == () or disallowed_special == set():
            return self._inner.encode_ordinary(text)
        try:
            return self._inner.encode(text, False)
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        allow_special: bool = True,
    ) -> list[list[int]]:
        """Encode a batch of strings in parallel across CPU cores."""
        try:
            return self._inner.encode_batch(list(texts), bool(allow_special))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode a batch of strings ignoring special tokens (`tiktoken`-compatible alias)."""
        return self._inner.encode_batch(list(texts), True)

    def count_tokens_ordinary(self, text: str) -> int:
        """Count tokens in `text` (ignoring special tokens) without building a Python list."""
        return int(self._inner.count_tokens_ordinary(text))

    def count_tokens(self, text: str, *, allow_special: bool = True) -> int:
        """Count tokens in `text` without allocating an output token list."""
        try:
            return int(self._inner.count_tokens(text, bool(allow_special)))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def encode_with_offsets(
        self, text: str, *, allow_special: bool = True
    ) -> list[tuple[int, int, int]]:
        """Encode `text` into `(token_id, utf8_byte_start, utf8_byte_end)` tuples."""
        try:
            return self._inner.encode_with_offsets(text, bool(allow_special))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def decode(self, tokens: Sequence[int]) -> str:
        """Decode token IDs into a UTF-8 string (lossy on invalid byte sequences)."""
        return self._inner.decode(tokens)

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        """Decode token IDs into raw bytes."""
        return self._inner.decode_bytes(tokens)

    def decode_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        """Decode a batch of token ID sequences in parallel across CPU cores."""
        return self._inner.decode_batch(token_batches)

    def streaming_decoder(self) -> StreamingDecoder:
        """Create a new UTF-8 boundary-safe `StreamingDecoder` bound to this encoding."""
        return StreamingDecoder(self)

    def add_special_token(self, token: str, token_id: int) -> None:
        self._inner.add_special_token(token, int(token_id))

    def add_cl100k_special_tokens(self) -> None:
        self._inner.add_cl100k_special_tokens()

    def add_o200k_special_tokens(self) -> None:
        self._inner.add_o200k_special_tokens()

    def add_gpt2_special_tokens(self) -> None:
        self._inner.add_gpt2_special_tokens()

    def add_llama3_special_tokens(self) -> None:
        self._inner.add_llama3_special_tokens()

    def __repr__(self) -> str:
        return f"<zerotok.Encoding {self.name!r} n_vocab={self.n_vocab}>"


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
