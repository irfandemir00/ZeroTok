# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Encoding wrapper backed by compiled Mojo BPE code."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal

from . import _zerotok
from .streaming import StreamingDecoder


class Encoding:
    """Thread-safe BPE encoding wrapper backed by compiled native Mojo code.

    All encoding and decoding methods release the Python GIL during native BPE
    execution and fall back to thread-local buffers when called concurrently from
    multiple Python threads.
    """

    def __init__(self, inner: _zerotok.PyTokenizer, name: str = "custom") -> None:
        """Initialize an `Encoding` wrapping a compiled `_zerotok.PyTokenizer` instance.

        Args:
            inner: Native Mojo-backed `_zerotok.PyTokenizer` handle.
            name: Human-readable encoding label stored on `self.name`.
        """
        self._inner = inner
        self.name = name

    @property
    def n_vocab(self) -> int:
        """Return total vocabulary size (base tokens plus registered special tokens)."""
        return int(self._inner.vocab_size())

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size (base tokens plus registered special tokens); alias for `n_vocab`."""
        return int(self._inner.vocab_size())

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode `text` into token IDs while ignoring all special token definitions.

        Args:
            text: Input UTF-8 string to tokenize.

        Returns:
            List of integer token IDs.
        """
        return self._inner.encode_ordinary(text)

    def encode(
        self,
        text: str,
        *,
        allow_special: bool | None = None,
        allowed_special: Collection[str] | Literal["all"] = (),
        disallowed_special: Collection[str] | Literal["all"] = "all",
    ) -> list[int]:
        """Encode `text` into token IDs with configurable special-token handling.

        Supports both `allow_special=True/False` and `allowed_special="all"` /
        `disallowed_special=()`.

        Args:
            text: Input string to encode.
            allow_special: Explicit override enabling or forbidding special tokens.
            allowed_special: Pass `"all"` to allow all registered special tokens.
            disallowed_special: Pass `()` or `set()` to encode special tokens as ordinary text.

        Returns:
            List of integer token IDs.

        Raises:
            ValueError: If a disallowed special token is encountered in `text`.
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
        """Encode a sequence of strings in parallel across physical CPU cores.

        Args:
            texts: Sequence of input strings to tokenize.
            allow_special: Whether registered special tokens are permitted.

        Returns:
            List of token ID lists corresponding positionally to `texts`.

        Raises:
            ValueError: If `allow_special` is False and any item contains a special token.
        """
        try:
            text_list = texts if isinstance(texts, list) else list(texts)
            return self._inner.encode_batch(text_list, bool(allow_special))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode a sequence of strings in parallel, ignoring all special tokens.

        Args:
            texts: Sequence of input strings to tokenize.

        Returns:
            List of token ID lists corresponding positionally to `texts`.
        """
        text_list = texts if isinstance(texts, list) else list(texts)
        return self._inner.encode_ordinary_batch(text_list)

    def count_tokens_ordinary(self, text: str) -> int:
        """Count tokens in `text` (ignoring special tokens) without allocating a token list.

        Args:
            text: Input string to measure.

        Returns:
            Exact integer token count.
        """
        return int(self._inner.count_tokens_ordinary(text))

    def count_tokens(self, text: str, *, allow_special: bool = True) -> int:
        """Count tokens in `text` without allocating an output Python list.

        Args:
            text: Input string to measure.
            allow_special: Whether registered special tokens are permitted.

        Returns:
            Exact integer token count.

        Raises:
            ValueError: If `allow_special` is False and a registered special token appears.
        """
        try:
            return int(self._inner.count_tokens(text, bool(allow_special)))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def encode_with_offsets(
        self, text: str, *, allow_special: bool = True
    ) -> list[tuple[int, int, int]]:
        """Encode `text` into `(token_id, utf8_byte_start, utf8_byte_end)` offset tuples.

        Args:
            text: Input UTF-8 string.
            allow_special: Whether registered special tokens are permitted.

        Returns:
            List of `(token_id, byte_start, byte_end)` tuples covering `text.encode("utf-8")`.

        Raises:
            ValueError: If `allow_special` is False and a registered special token appears.
        """
        try:
            return self._inner.encode_with_offsets(text, bool(allow_special))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc

    def decode(self, tokens: Sequence[int]) -> str:
        """Decode token IDs into a UTF-8 string (replacing invalid sequences with U+FFFD).

        Raises:
            RuntimeError: If any token ID is negative, non-integer, or unknown.
        """
        return self._inner.decode(tokens)

    def decode_bytes(self, tokens: Sequence[int]) -> bytes:
        """Decode token IDs into raw concatenated token bytes without UTF-8 validation.

        Raises:
            RuntimeError: If any token ID is negative, non-integer, or unknown.
        """
        return self._inner.decode_bytes(tokens)

    def decode_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        """Decode a sequence of token ID lists into strings in parallel across CPU cores.

        Raises:
            RuntimeError: If any sequence contains an unknown or invalid token ID.
        """
        return self._inner.decode_batch(token_batches)

    def streaming_decoder(self) -> StreamingDecoder:
        """Create an independent UTF-8 boundary-safe `StreamingDecoder` bound to this encoding."""
        return StreamingDecoder(self)

    def add_special_token(self, token: str, token_id: int) -> None:
        """Register a custom special token string and unique non-negative token ID.

        Raises:
            RuntimeError: If `token` is empty, `token_id` is invalid/duplicate, or
                concurrent encoding/decoding is active on this instance.
        """
        self._inner.add_special_token(token, int(token_id))

    def add_cl100k_special_tokens(self) -> None:
        """Register standard `cl100k_base` special tokens (`<|endoftext|>`, FIM, `<|endofprompt|>`).

        Raises:
            RuntimeError: If any special token conflicts or concurrent encoding is active.
        """
        self._inner.add_cl100k_special_tokens()

    def add_o200k_special_tokens(self) -> None:
        """Register standard `o200k_base` special tokens (`<|endoftext|>`, `<|endofprompt|>`).

        Raises:
            RuntimeError: If any special token conflicts or concurrent encoding is active.
        """
        self._inner.add_o200k_special_tokens()

    def add_gpt2_special_tokens(self) -> None:
        """Register standard GPT-2 (`r50k_base`/`p50k_base`) `<|endoftext|>` special token.

        Raises:
            RuntimeError: If the token conflicts or concurrent encoding is active.
        """
        self._inner.add_gpt2_special_tokens()

    def add_llama3_special_tokens(self) -> None:
        """Register standard Llama 3 special tokens (`<|begin_of_text|>`, headers, `<|eot_id|>`).

        Raises:
            RuntimeError: If any special token conflicts or concurrent encoding is active.
        """
        self._inner.add_llama3_special_tokens()

    def __repr__(self) -> str:
        """Return a diagnostic representation (`<zerotok.Encoding name n_vocab=...>`)."""
        return f"<zerotok.Encoding {self.name!r} n_vocab={self.n_vocab}>"
