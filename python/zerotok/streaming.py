"""UTF-8 boundary-safe streaming decoder wrapper for ZeroTok."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import _zerotok

if TYPE_CHECKING:
    from .encoding import Encoding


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
