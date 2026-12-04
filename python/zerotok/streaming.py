# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""UTF-8 boundary-safe streaming decoder wrapper for ZeroTok."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import _zerotok

if TYPE_CHECKING:
    from .encoding import Encoding


class StreamingDecoder:
    """UTF-8 boundary-safe streaming decoder for incremental token-by-token output.

    Buffers incomplete trailing UTF-8 byte sequences across `push` calls and emits
    only complete UTF-8 codepoints until `flush()` is called.
    """

    def __init__(self, encoding: Encoding) -> None:
        """Bind a new UTF-8 streaming decoder buffer to `encoding` (`Encoding`)."""
        self._tok = encoding._inner
        self._dec = _zerotok.PyStreamingDecoder()

    def push(self, token_id: int) -> str:
        """Append a single token ID and return any newly completed UTF-8 text.

        Raises:
            RuntimeError: If `token_id` is unknown or negative.
        """
        return self._dec.push_token(self._tok, int(token_id))

    def push_many(self, token_ids: Sequence[int]) -> str:
        """Append a sequence of token IDs and return any newly completed UTF-8 text.

        Raises:
            RuntimeError: If any token ID in `token_ids` is unknown or negative.
        """
        return self._dec.push_many(self._tok, token_ids)

    def flush(self) -> str:
        """Flush and clear remaining buffered bytes at end-of-stream (truncated UTF-8 becomes U+FFFD)."""
        return self._dec.flush()

    def reset(self) -> None:
        """Discard any buffered incomplete UTF-8 bytes without emitting text."""
        self._dec.reset()

    @property
    def has_pending(self) -> bool:
        """Return True when incomplete trailing UTF-8 bytes remain buffered across `push` calls."""
        return bool(self._dec.has_pending())
