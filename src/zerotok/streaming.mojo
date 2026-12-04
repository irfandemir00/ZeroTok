# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""UTF-8 boundary-safe streaming token decoder for LLM token-by-token output."""

from std.collections import List

from .tokenizer import Tokenizer


struct StreamingDecoder(Movable):
    """Incrementally decodes token IDs into UTF-8 strings without splitting multi-byte codepoints.

    Incomplete trailing multi-byte sequences remain buffered in `pending` until subsequent
    bytes complete them or `flush()` is called. Invalid byte sequences are emitted
    immediately with lossy `U+FFFD` replacement.
    """

    var pending: List[UInt8]

    def __init__(out self):
        """Initialize an empty streaming decoder with a 32-byte `pending` buffer."""
        self.pending = List[UInt8](capacity=32)

    def reset(mut self):
        """Discard any buffered incomplete UTF-8 bytes without emitting replacement output."""
        self.pending.clear()

    def has_pending(self) -> Bool:
        """Return True if incomplete trailing UTF-8 bytes are currently buffered in `pending`."""
        return len(self.pending) > 0

    def _compute_emit_len(self) -> Int:
        var n = len(self.pending)
        var pos = 0
        while pos < n:
            var b0 = self.pending[pos]
            if b0 < 0x80:
                pos += 1
                continue
            if b0 >= 0xC2 and b0 <= 0xDF:
                if pos + 1 >= n:
                    break
                if (self.pending[pos + 1] & 0xC0) == 0x80:
                    pos += 2
                else:
                    pos += 1
                continue
            if b0 >= 0xE0 and b0 <= 0xEF:
                if pos + 1 >= n:
                    break
                var b1 = self.pending[pos + 1]
                var valid_b1 = (
                    (b0 == 0xE0 and b1 >= 0xA0 and b1 <= 0xBF)
                    or (b0 == 0xED and b1 >= 0x80 and b1 <= 0x9F)
                    or (b0 != 0xE0 and b0 != 0xED and (b1 & 0xC0) == 0x80)
                )
                if not valid_b1:
                    pos += 1
                    continue
                if pos + 2 >= n:
                    break
                if (self.pending[pos + 2] & 0xC0) == 0x80:
                    pos += 3
                else:
                    pos += 1
                continue
            if b0 >= 0xF0 and b0 <= 0xF4:
                if pos + 1 >= n:
                    break
                var b1 = self.pending[pos + 1]
                var valid_b1 = (
                    (b0 == 0xF0 and b1 >= 0x90 and b1 <= 0xBF)
                    or (b0 == 0xF4 and b1 >= 0x80 and b1 <= 0x8F)
                    or (b0 >= 0xF1 and b0 <= 0xF3 and (b1 & 0xC0) == 0x80)
                )
                if not valid_b1:
                    pos += 1
                    continue
                if pos + 2 >= n:
                    break
                if (self.pending[pos + 2] & 0xC0) != 0x80:
                    pos += 1
                    continue
                if pos + 3 >= n:
                    break
                if (self.pending[pos + 3] & 0xC0) == 0x80:
                    pos += 4
                else:
                    pos += 1
                continue
            # Invalid leading byte or lone continuation byte: emit immediately as U+FFFD.
            pos += 1
        return pos

    def _emit_ready(mut self) -> String:
        var emit_len = self._compute_emit_len()
        if emit_len == 0:
            return String("")
        var out = String(from_utf8_lossy=self.pending[0:emit_len])
        var rem = len(self.pending) - emit_len
        for i in range(rem):
            self.pending[i] = self.pending[emit_len + i]
        for _ in range(emit_len):
            _ = self.pending.pop()
        return out^

    def push_bytes(mut self, data: Span[UInt8, _]) -> String:
        """Append raw token bytes to `pending` and return all newly completed UTF-8 text.

        Incomplete multi-byte UTF-8 sequences at the end of `pending` are retained
        across calls; malformed bytes are emitted as `U+FFFD`.
        """
        for i in range(len(data)):
            self.pending.append(data[i])
        return self._emit_ready()

    def push(mut self, tok: Tokenizer, token_id: Int) raises -> String:
        """Append one base or special `token_id` and return all newly completed UTF-8 text.

        Raises:
            Error: If `token_id` is negative or absent from `tok`'s vocabulary and special tokens.
        """
        if tok.vocab.has_id(token_id):
            var bs = tok.vocab.token_bytes(token_id)
            return self.push_bytes(bs)
        if token_id in tok.special_id_to_idx:
            var s_idx = tok.special_id_to_idx[token_id]
            return self.push_bytes(tok.special_tokens[s_idx].text.as_bytes())
        raise Error("Unknown token ID during streaming decode: " + String(token_id))

    def push_many(mut self, tok: Tokenizer, tokens: Span[Int, _]) raises -> String:
        """Append a span of `tokens` and return all complete UTF-8 text emitted once at the end.

        Raises:
            Error: If any token ID in `tokens` is negative or unknown.
        """
        for i in range(len(tokens)):
            var tid = tokens[i]
            if tok.vocab.has_id(tid):
                var bs = tok.vocab.token_bytes(tid)
                for j in range(len(bs)):
                    self.pending.append(bs[j])
            elif tid in tok.special_id_to_idx:
                var s_idx = tok.special_id_to_idx[tid]
                var bs = tok.special_tokens[s_idx].text.as_bytes()
                for j in range(len(bs)):
                    self.pending.append(bs[j])
            else:
                raise Error(
                    "Unknown token ID during streaming decode: " + String(tid)
                )
        return self._emit_ready()

    def flush(mut self) -> String:
        """Flush any remaining buffered bytes at end-of-stream and clear `pending`.

        Any truncated trailing UTF-8 sequence is decoded lossily using `U+FFFD`.
        """
        if len(self.pending) == 0:
            return String("")
        var out = String(from_utf8_lossy=self.pending[:])
        self.pending.clear()
        return out^
