# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Two-pass token-to-byte and UTF-8 string decoding helpers."""

from std.collections import Dict, List
from std.memory import unsafe_memcpy

from ..common.bytes import is_ascii_simd
from ..vocab import TokenSlice, Vocab
from .types import SpecialTokenEntry


@always_inline
def _copy_vocab_slice(
    mut out: List[UInt8],
    offset: Int,
    total_bytes: Int,
    arena: Span[UInt8, _],
    sl: TokenSlice,
) -> Int:
    """Copy one vocabulary token slice into `out` at `offset` and return the next offset."""
    var dst = out.unsafe_ptr()
    var arena_ptr = arena.unsafe_ptr()
    var arena_len = len(arena)
    var slen = Int(sl.length)
    var sl_off = Int(sl.offset)
    if slen <= 8 and sl_off + 8 <= arena_len and offset + 8 <= total_bytes:
        dst.unsafe_offset(offset).unsafe_bitcast[UInt64]().unsafe_store(
            arena_ptr.unsafe_offset(sl_off).unsafe_bitcast[UInt64]().unsafe_load()
        )
    elif slen > 0:
        unsafe_memcpy(
            dest=dst.unsafe_offset(offset),
            src=arena_ptr.unsafe_offset(sl_off),
            count=slen,
        )
    return offset + slen


def decode_tokens_to_bytes(
    vocab: Vocab,
    special_tokens: List[SpecialTokenEntry],
    special_id_to_idx: Dict[Int, Int],
    tokens: Span[Int, _],
) raises -> List[UInt8]:
    """Decode a span of token IDs into raw UTF-8/binary bytes via two-pass allocation.

    Pass 1 validates every token ID and sums exact output byte length so Pass 2
    performs a single uninitialized allocation followed by 8-byte word copies or
    `unsafe_memcpy`.

    Args:
        vocab: Base BPE vocabulary table.
        special_tokens: Registered special token entries.
        special_id_to_idx: Map from special token ID to index in `special_tokens`.
        tokens: Sequence of token IDs to decode.

    Returns:
        Contiguous byte buffer containing the concatenated token bytes.

    Raises:
        Error: If any token ID is negative or absent from both `vocab` and `special_id_to_idx`.
    """
    var n_tokens = len(tokens)
    if n_tokens == 0:
        return List[UInt8]()

    # Pass 1: validate every token ID and compute exact output byte count.
    var total_bytes = 0
    var has_special = False
    for i in range(n_tokens):
        var tid = tokens[i]
        if vocab.has_id(tid):
            total_bytes += Int(vocab.id_to_slice[tid].length)
        elif tid in special_id_to_idx:
            has_special = True
            var s_idx = special_id_to_idx[tid]
            total_bytes += len(special_tokens[s_idx].text.as_bytes())
        else:
            raise Error("Unknown token ID during decode: " + String(tid))

    if total_bytes == 0:
        return List[UInt8]()

    # Pass 2: single uninitialized allocation + direct 8-byte word copy / unsafe_memcpy.
    var out = List[UInt8](unsafe_uninit_length=total_bytes)
    var slice_ptr = vocab.id_to_slice.unsafe_ptr()
    var arena_span = vocab.arena[:]
    var offset = 0

    if not has_special:
        for i in range(n_tokens):
            var tid = tokens[i]
            var sl = slice_ptr.unsafe_offset(tid)[]
            offset = _copy_vocab_slice(out, offset, total_bytes, arena_span, sl)
        return out^

    var dst = out.unsafe_ptr()
    for i in range(n_tokens):
        var tid = tokens[i]
        if vocab.has_id(tid):
            var sl = slice_ptr.unsafe_offset(tid)[]
            offset = _copy_vocab_slice(out, offset, total_bytes, arena_span, sl)
        else:
            var s_idx = special_id_to_idx[tid]
            var bs = special_tokens[s_idx].text.as_bytes()
            var slen = len(bs)
            if slen > 0:
                unsafe_memcpy(
                    dest=dst.unsafe_offset(offset),
                    src=bs.unsafe_ptr(),
                    count=slen,
                )
                offset += slen

    return out^


def decode_tokens_to_string(
    vocab: Vocab,
    special_tokens: List[SpecialTokenEntry],
    special_id_to_idx: Dict[Int, Int],
    tokens: Span[Int, _],
) raises -> String:
    """Decode a span of token IDs into a UTF-8 `String` (lossy on invalid sequences).

    Uses `is_ascii_simd` to take a zero-validation UTF-8 construction path when all
    decoded bytes are 7-bit ASCII, falling back to lossy UTF-8 replacement (`U+FFFD`)
    otherwise.

    Raises:
        Error: If any token ID is unknown or negative.
    """
    var raw = decode_tokens_to_bytes(vocab, special_tokens, special_id_to_idx, tokens)
    if len(raw) == 0:
        return String("")
    if is_ascii_simd(raw[:]):
        return String(unsafe_from_utf8=raw[:])
    return String(from_utf8_lossy=raw[:])
