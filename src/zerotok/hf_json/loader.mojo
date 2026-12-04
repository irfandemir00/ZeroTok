# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""HuggingFace `tokenizer.json` schema parser and vocabulary loader."""

from std.collections import Dict, List

from ..pretokenizer import PreTokenizerMode
from ..vocab import Vocab
from .bytelevel import decode_gpt2_bytelevel
from .json_scanner import JsonScanner


@fieldwise_init
struct HfAddedToken(Copyable, Movable):
    """Entry parsed from the HuggingFace `tokenizer.json` `added_tokens` array.

    Attributes:
        text: Unescaped UTF-8 token string.
        id: Assigned non-negative vocabulary ID.
        special: Whether the entry is marked as a special token in `tokenizer.json`.
    """

    var text: String
    var id: Int
    var special: Bool


struct HfTokenizerData(Movable):
    """Owned components parsed from HuggingFace `tokenizer.json` to build a `Tokenizer`.

    Holds the populated `Vocab` (with explicit merge rules enabled), resolved
    `PreTokenizerMode` constant, and extracted `added_tokens` list.
    """

    var vocab: Vocab
    var pretokenizer_mode: Int
    var added_tokens: List[HfAddedToken]

    def __init__(
        out self,
        var vocab: Vocab,
        pretokenizer_mode: Int,
        var added_tokens: List[HfAddedToken],
    ):
        """Construct `HfTokenizerData` by taking ownership of `vocab` and `added_tokens`."""
        self.vocab = vocab^
        self.pretokenizer_mode = pretokenizer_mode
        self.added_tokens = added_tokens^


def _span_contains(haystack: Span[UInt8, _], needle: StringSpan) -> Bool:
    var nb = needle.as_bytes()
    var hlen = len(haystack)
    var nlen = len(nb)
    if nlen == 0:
        return True
    if nlen > hlen:
        return False
    var limit = hlen - nlen + 1
    for i in range(limit):
        var ok = True
        for j in range(nlen):
            if haystack[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _detect_pretokenizer_mode(slice_bytes: Span[UInt8, _]) -> Int:
    """Infer ZeroTok PreTokenizerMode from HuggingFace `pre_tokenizer` JSON slice."""
    if _span_contains(slice_bytes, "[\\r\\n/]*") or _span_contains(
        slice_bytes, "\\\\p{Lu}"
    ):
        return PreTokenizerMode.O200K
    if _span_contains(slice_bytes, "|\\p{N}|") or _span_contains(
        slice_bytes, "|\\\\p{N}|"
    ):
        return PreTokenizerMode.QWEN2
    if _span_contains(slice_bytes, "\\p{N}{1,3}") or _span_contains(
        slice_bytes, "\\\\p{N}{1,3}"
    ) or _span_contains(slice_bytes, "(?i:'s"):
        return PreTokenizerMode.CL100K
    return PreTokenizerMode.GPT2


def _parse_added_tokens(
    mut sc: JsonScanner,
    data: Span[UInt8, _],
    mut added: List[HfAddedToken],
    mut special_ids: Dict[Int, Bool],
) raises:
    sc.skip_ws(data)
    if sc.pos + 4 <= len(data) and data[sc.pos] == 110:  # null
        sc.skip_value(data)
        return
    sc.expect_byte(data, UInt8(91))  # '['
    sc.skip_ws(data)
    var key_buf = List[UInt8](capacity=32)
    var content_buf = List[UInt8](capacity=64)

    while sc.pos < len(data) and data[sc.pos] != 93:  # ']'
        sc.expect_byte(data, UInt8(123))  # '{'
        sc.skip_ws(data)
        var tid = -1
        var is_special = False
        var has_content = False
        var content_str = String("")

        while sc.pos < len(data) and data[sc.pos] != 125:  # '}'
            sc.parse_string_bytes(data, key_buf)
            var key = String(from_utf8_lossy=key_buf[:])
            sc.expect_byte(data, UInt8(58))  # ':'
            if key == "id":
                tid = sc.parse_int(data)
            elif key == "content":
                sc.parse_string_bytes(data, content_buf)
                content_str = String(from_utf8_lossy=content_buf[:])
                has_content = True
            elif key == "special":
                is_special = sc.parse_bool(data)
            else:
                sc.skip_value(data)
            sc.skip_ws(data)
            if sc.pos < len(data) and data[sc.pos] == 44:  # ','
                sc.pos += 1
                sc.skip_ws(data)

        sc.expect_byte(data, UInt8(125))  # '}'
        if tid >= 0 and has_content:
            added.append(HfAddedToken(content_str^, tid, is_special))
            if is_special:
                special_ids[tid] = True

        sc.skip_ws(data)
        if sc.pos < len(data) and data[sc.pos] == 44:  # ','
            sc.pos += 1
            sc.skip_ws(data)

    sc.expect_byte(data, UInt8(93))  # ']'


def _parse_vocab_object(
    mut sc: JsonScanner,
    data: Span[UInt8, _],
    special_ids: Dict[Int, Bool],
    mut vocab: Vocab,
) raises:
    sc.expect_byte(data, UInt8(123))  # '{'
    sc.skip_ws(data)
    var key_utf8 = List[UInt8](capacity=64)
    var tok_raw = List[UInt8](capacity=64)

    while sc.pos < len(data) and data[sc.pos] != 125:  # '}'
        sc.parse_string_bytes(data, key_utf8)
        sc.expect_byte(data, UInt8(58))  # ':'
        var tid = sc.parse_int(data)

        if tid not in special_ids:
            decode_gpt2_bytelevel(key_utf8[:], tok_raw)
            if not vocab.has_id(tid) and vocab.lookup(tok_raw[:]) < 0:
                vocab.insert(tok_raw[:], tid)

        sc.skip_ws(data)
        if sc.pos < len(data) and data[sc.pos] == 44:  # ','
            sc.pos += 1
            sc.skip_ws(data)

    sc.expect_byte(data, UInt8(125))  # '}'


def _parse_merges_array(
    mut sc: JsonScanner, data: Span[UInt8, _], mut vocab: Vocab
) raises:
    sc.expect_byte(data, UInt8(91))  # '['
    sc.skip_ws(data)
    var entry_buf = List[UInt8](capacity=64)
    var left_utf8 = List[UInt8](capacity=64)
    var right_utf8 = List[UInt8](capacity=64)
    var left_raw = List[UInt8](capacity=64)
    var right_raw = List[UInt8](capacity=64)
    var merged_raw = List[UInt8](capacity=128)

    vocab.reserve_merges(max(len(vocab), 1024))
    var rank = 0

    while sc.pos < len(data) and data[sc.pos] != 93:  # ']'
        sc.skip_ws(data)
        var has_pair = False
        if sc.pos < len(data) and data[sc.pos] == 34:  # String merge: "left right"
            sc.parse_string_bytes(data, entry_buf)
            var sp = -1
            for i in range(len(entry_buf)):
                if entry_buf[i] == 32:
                    sp = i
                    break
            if sp > 0 and sp + 1 < len(entry_buf):
                decode_gpt2_bytelevel(entry_buf[0:sp], left_raw)
                decode_gpt2_bytelevel(entry_buf[sp + 1 : len(entry_buf)], right_raw)
                has_pair = True
        elif sc.pos < len(data) and data[sc.pos] == 91:  # Array merge: ["left", "right"]
            sc.pos += 1
            sc.parse_string_bytes(data, left_utf8)
            sc.expect_byte(data, UInt8(44))  # ','
            sc.parse_string_bytes(data, right_utf8)
            sc.expect_byte(data, UInt8(93))  # ']'
            decode_gpt2_bytelevel(left_utf8[:], left_raw)
            decode_gpt2_bytelevel(right_utf8[:], right_raw)
            has_pair = True
        else:
            sc.skip_value(data)

        if has_pair:
            var left_id = vocab.lookup(left_raw[:])
            var right_id = vocab.lookup(right_raw[:])
            if left_id >= 0 and right_id >= 0:
                merged_raw.clear()
                for i in range(len(left_raw)):
                    merged_raw.append(left_raw[i])
                for i in range(len(right_raw)):
                    merged_raw.append(right_raw[i])
                var result_id = vocab.lookup(merged_raw[:])
                if result_id >= 0:
                    vocab.add_merge(left_id, right_id, result_id, rank)

        rank += 1
        sc.skip_ws(data)
        if sc.pos < len(data) and data[sc.pos] == 44:  # ','
            sc.pos += 1
            sc.skip_ws(data)

    sc.expect_byte(data, UInt8(93))  # ']'


def parse_hf_tokenizer_parts(
    data: Span[UInt8, _],
    mut out_added: List[HfAddedToken],
    mut out_mode: Int,
    pretokenizer_mode: Int = -1,
) raises -> Vocab:
    """Parse a HuggingFace `tokenizer.json` buffer into `Vocab`, `out_added`, and `out_mode`.

    Performs a two-pass zero-copy scan: extracts `added_tokens`, infers `out_mode`
    from `pre_tokenizer` when `pretokenizer_mode < 0`, decodes ByteLevel vocab entries
    (excluding special-token IDs), and populates explicit BPE merges. Clears `out_added`
    on entry and sets `vocab.has_explicit_merges = True`.

    Raises:
        Error: On malformed JSON, missing `model` or `model.vocab`, unsupported model
            types other than `"BPE"`, or duplicate vocabulary IDs/sequences.
    """
    out_added.clear()
    var special_ids = Dict[Int, Bool]()
    var detected_mode = PreTokenizerMode.GPT2
    var model_start = -1

    # Pass 1: parse added_tokens and pre_tokenizer, and locate `"model"` value.
    var sc = JsonScanner(0)
    sc.expect_byte(data, UInt8(123))  # '{'
    sc.skip_ws(data)
    var key_buf = List[UInt8](capacity=32)

    while sc.pos < len(data) and data[sc.pos] != 125:  # '}'
        sc.parse_string_bytes(data, key_buf)
        var key = String(from_utf8_lossy=key_buf[:])
        sc.expect_byte(data, UInt8(58))  # ':'
        if key == "added_tokens":
            _parse_added_tokens(sc, data, out_added, special_ids)
        elif key == "pre_tokenizer":
            var pt_start = sc.pos
            sc.skip_value(data)
            if pretokenizer_mode < 0:
                detected_mode = _detect_pretokenizer_mode(data[pt_start : sc.pos])
        elif key == "model":
            sc.skip_ws(data)
            model_start = sc.pos
            sc.skip_value(data)
        else:
            sc.skip_value(data)

        sc.skip_ws(data)
        if sc.pos < len(data) and data[sc.pos] == 44:  # ','
            sc.pos += 1
            sc.skip_ws(data)

    if model_start < 0:
        raise Error("Missing 'model' section in HuggingFace tokenizer.json")

    out_mode = detected_mode if pretokenizer_mode < 0 else pretokenizer_mode

    # Pass 2: scan `"model"` for `type`, `vocab` offset, and `merges` offset.
    var msc = JsonScanner(model_start)
    msc.expect_byte(data, UInt8(123))  # '{'
    msc.skip_ws(data)
    var vocab_start = -1
    var merges_start = -1
    var type_buf = List[UInt8](capacity=16)

    while msc.pos < len(data) and data[msc.pos] != 125:  # '}'
        msc.parse_string_bytes(data, key_buf)
        var key = String(from_utf8_lossy=key_buf[:])
        msc.expect_byte(data, UInt8(58))  # ':'
        if key == "type":
            msc.parse_string_bytes(data, type_buf)
            var mtype = String(from_utf8_lossy=type_buf[:])
            if mtype != "BPE":
                raise Error(
                    "Unsupported HuggingFace model type '"
                    + mtype
                    + "' (only BPE is supported)"
                )
        elif key == "vocab":
            msc.skip_ws(data)
            vocab_start = msc.pos
            msc.skip_value(data)
        elif key == "merges":
            msc.skip_ws(data)
            merges_start = msc.pos
            msc.skip_value(data)
        else:
            msc.skip_value(data)

        msc.skip_ws(data)
        if msc.pos < len(data) and data[msc.pos] == 44:
            msc.pos += 1
            msc.skip_ws(data)

    if vocab_start < 0:
        raise Error("Missing 'model.vocab' in HuggingFace tokenizer.json")

    var vocab = Vocab(initial_capacity=max(len(data) // 32, 1024))
    var vsc = JsonScanner(vocab_start)
    _parse_vocab_object(vsc, data, special_ids, vocab)

    if merges_start >= 0:
        var mgsc = JsonScanner(merges_start)
        _parse_merges_array(mgsc, data, vocab)

    # Ensure ByteLevel vocab has has_explicit_merges=True even if merges is empty
    vocab.has_explicit_merges = True
    return vocab^


def parse_hf_tokenizer_bytes(
    data: Span[UInt8, _], pretokenizer_mode: Int = -1
) raises -> HfTokenizerData:
    """Parse a HuggingFace `tokenizer.json` UTF-8 buffer into `HfTokenizerData`.

    When `pretokenizer_mode < 0`, infers the pre-tokenizer mode from JSON metadata.
    Raises an `Error` on malformed JSON or unsupported tokenizer schemas.
    """
    var added = List[HfAddedToken]()
    var mode = PreTokenizerMode.GPT2
    var vocab = parse_hf_tokenizer_parts(data, added, mode, pretokenizer_mode)
    return HfTokenizerData(vocab^, mode, added^)


def parse_hf_tokenizer_file(
    path: StringSpan, pretokenizer_mode: Int = -1
) raises -> HfTokenizerData:
    """Read and parse a HuggingFace `tokenizer.json` file from disk into `HfTokenizerData`.

    Raises:
        Error: If opening/reading `path` fails or the JSON payload is invalid.
    """
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return parse_hf_tokenizer_bytes(raw[:], pretokenizer_mode)


def parse_hf_tokenizer_file_parts(
    path: StringSpan,
    mut out_added: List[HfAddedToken],
    mut out_mode: Int,
    pretokenizer_mode: Int = -1,
) raises -> Vocab:
    """Read and parse `tokenizer.json` from `path` into `Vocab`, `out_added`, and `out_mode`.

    Clears `out_added` before populating it. Raises an `Error` on file I/O failure,
    malformed JSON, or unsupported model configuration.
    """
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return parse_hf_tokenizer_parts(
            raw[:], out_added, out_mode, pretokenizer_mode
        )
