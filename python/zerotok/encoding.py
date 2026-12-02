"""Drop-in `tiktoken`-compatible Encoding wrapper backed by compiled Mojo code."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal

from . import _zerotok
from .streaming import StreamingDecoder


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
