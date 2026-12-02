"""Special token indexing, SIMD matching, and standard model presets."""

from std.collections import Dict, List

from ..common.bytes import bytes_equal_simd, find_byte_simd
from ..vocab import Vocab
from .types import SpecialTokenEntry


def rebuild_special_index(
    mut special_tokens: List[SpecialTokenEntry],
    mut special_id_to_idx: Dict[Int, Int],
) -> Int:
    """Sort special tokens longest-first, rebuild ID map, and return common first byte or -1."""
    var n = len(special_tokens)
    for i in range(1, n):
        var key = special_tokens[i].copy()
        var key_len = len(key.text.as_bytes())
        var j = i - 1
        while j >= 0 and len(special_tokens[j].text.as_bytes()) < key_len:
            special_tokens[j + 1] = special_tokens[j].copy()
            j -= 1
        special_tokens[j + 1] = key^

    special_id_to_idx.clear()
    if n == 0:
        return -1

    var common = Int(special_tokens[0].text.as_bytes()[0])
    for i in range(n):
        special_id_to_idx[special_tokens[i].id] = i
        if Int(special_tokens[i].text.as_bytes()[0]) != common:
            common = -1
    return common


def register_special_token(
    vocab: Vocab,
    mut special_tokens: List[SpecialTokenEntry],
    mut special_id_to_idx: Dict[Int, Int],
    token: StringSpan,
    token_id: Int,
) raises -> Int:
    """Validate and register a special token, returning updated `_common_special_first_byte`."""
    if len(token.as_bytes()) == 0:
        raise Error("Special token cannot be empty")
    if token_id < 0:
        raise Error(
            "Special token ID must be non-negative, got " + String(token_id)
        )
    if vocab.has_id(token_id) or token_id in special_id_to_idx:
        raise Error("Duplicate token ID for special token: " + String(token_id))

    var tok_str = String(token)
    for i in range(len(special_tokens)):
        if special_tokens[i].text == tok_str:
            raise Error("Duplicate special token text: " + tok_str)

    special_tokens.append(SpecialTokenEntry(tok_str^, token_id))
    return rebuild_special_index(special_tokens, special_id_to_idx)


def find_next_special(
    special_tokens: List[SpecialTokenEntry],
    common_first_byte: Int,
    data: Span[UInt8, _],
    start: Int,
) -> Tuple[Int, Int]:
    """Return `(match_pos, special_idx)` for earliest special token >= `start`, or `(-1, -1)`."""
    var n = len(data)
    var num_specials = len(special_tokens)
    if num_specials == 0 or start >= n:
        return (-1, -1)

    # Fast SIMD first-byte jump when all special tokens share the same leading byte (e.g. '<').
    if common_first_byte >= 0:
        var target = UInt8(common_first_byte)
        var pos = start
        while pos < n:
            var hit = find_byte_simd(data, pos, target)
            if hit < 0:
                return (-1, -1)
            for s_idx in range(num_specials):
                var s_bytes = special_tokens[s_idx].text.as_bytes()
                var slen = len(s_bytes)
                if hit + slen <= n and bytes_equal_simd(
                    data[hit : hit + slen], s_bytes
                ):
                    return (hit, s_idx)
            pos = hit + 1
        return (-1, -1)

    # General scan for arbitrary leading bytes.
    var pos = start
    while pos < n:
        var b = data[pos]
        for s_idx in range(num_specials):
            var s_bytes = special_tokens[s_idx].text.as_bytes()
            if s_bytes[0] == b:
                var slen = len(s_bytes)
                if pos + slen <= n and bytes_equal_simd(
                    data[pos : pos + slen], s_bytes
                ):
                    return (pos, s_idx)
        pos += 1
    return (-1, -1)
