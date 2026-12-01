"""Pure Mojo HuggingFace `tokenizer.json` (ByteLevel BPE) parser and vocabulary loader."""

from std.collections import Dict, List

from .pretokenizer import PreTokenizerMode, decode_utf8_codepoint
from .vocab import Vocab


@fieldwise_init
struct HfAddedToken(Copyable, Movable):
    """Entry parsed from HuggingFace `tokenizer.json` `added_tokens` array."""

    var text: String
    var id: Int
    var special: Bool


struct HfTokenizerData(Movable):
    """Parsed components needed to construct a `Tokenizer` from `tokenizer.json`."""

    var vocab: Vocab
    var pretokenizer_mode: Int
    var added_tokens: List[HfAddedToken]

    def __init__(
        out self,
        var vocab: Vocab,
        pretokenizer_mode: Int,
        var added_tokens: List[HfAddedToken],
    ):
        self.vocab = vocab^
        self.pretokenizer_mode = pretokenizer_mode
        self.added_tokens = added_tokens^


def _append_utf8_cp(cp: UInt32, mut out: List[UInt8]):
    if cp < 0x80:
        out.append(UInt8(cp))
    elif cp < 0x800:
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))


def _gpt2_codepoint_to_byte(cp: UInt32) -> Int:
    """Map a GPT-2 ByteLevel Unicode codepoint back to its original byte (0..255), or -1."""
    if (
        (cp >= 33 and cp <= 126)
        or (cp >= 161 and cp <= 172)
        or (cp >= 174 and cp <= 255)
    ):
        return Int(cp)
    if cp >= 256 and cp <= 288:
        return Int(cp) - 256
    if cp >= 289 and cp <= 322:
        return Int(cp) - 289 + 127
    if cp == 323:
        return 173
    return -1


def decode_gpt2_bytelevel(utf8_bytes: Span[UInt8, _], mut out: List[UInt8]):
    """Decode a HuggingFace ByteLevel BPE token string into raw token bytes."""
    out.clear()
    var n = len(utf8_bytes)
    var pos = 0
    while pos < n:
        var d = decode_utf8_codepoint(utf8_bytes, pos)
        var cp = d[0]
        var clen = d[1]
        var b = _gpt2_codepoint_to_byte(cp)
        if b >= 0:
            out.append(UInt8(b))
        else:
            for k in range(clen):
                out.append(utf8_bytes[pos + k])
        pos += clen


def _hex_val(b: UInt8) raises -> UInt32:
    if b >= 48 and b <= 57:
        return UInt32(b - 48)
    if b >= 65 and b <= 70:
        return UInt32(b - 55)
    if b >= 97 and b <= 102:
        return UInt32(b - 87)
    raise Error("Invalid hex escape in JSON string")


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


struct _JsonScanner:
    """Zero-copy cursor over a UTF-8 JSON byte buffer."""

    var pos: Int

    def __init__(out self, pos: Int = 0):
        self.pos = pos

    def skip_ws(mut self, data: Span[UInt8, _]):
        var n = len(data)
        while self.pos < n:
            var b = data[self.pos]
            if b == 32 or b == 9 or b == 10 or b == 13:
                self.pos += 1
            else:
                break

    def expect_byte(mut self, data: Span[UInt8, _], expected: UInt8) raises:
        self.skip_ws(data)
        if self.pos >= len(data) or data[self.pos] != expected:
            raise Error(
                "Malformed JSON at byte offset " + String(self.pos)
            )
        self.pos += 1

    def parse_string_bytes(
        mut self, data: Span[UInt8, _], mut out: List[UInt8]
    ) raises:
        out.clear()
        self.expect_byte(data, UInt8(34))  # '"'
        var n = len(data)
        while self.pos < n:
            var b = data[self.pos]
            self.pos += 1
            if b == 34:  # '"'
                return
            if b != 92:  # '\\'
                out.append(b)
                continue

            if self.pos >= n:
                raise Error("Unterminated JSON string escape")
            var esc = data[self.pos]
            self.pos += 1
            if esc == 34 or esc == 92 or esc == 47:  # ", \, /
                out.append(esc)
            elif esc == 98:  # \b
                out.append(UInt8(8))
            elif esc == 102:  # \f
                out.append(UInt8(12))
            elif esc == 110:  # \n
                out.append(UInt8(10))
            elif esc == 114:  # \r
                out.append(UInt8(13))
            elif esc == 116:  # \t
                out.append(UInt8(9))
            elif esc == 117:  # \uXXXX
                if self.pos + 4 > n:
                    raise Error("Truncated \\uXXXX escape in JSON string")
                var cp = (
                    (_hex_val(data[self.pos]) << 12)
                    | (_hex_val(data[self.pos + 1]) << 8)
                    | (_hex_val(data[self.pos + 2]) << 4)
                    | _hex_val(data[self.pos + 3])
                )
                self.pos += 4
                # Handle UTF-16 surrogate pairs (\uD800..\uDBFF followed by \uDC00..\uDFFF).
                if cp >= 0xD800 and cp <= 0xDBFF:
                    if (
                        self.pos + 6 <= n
                        and data[self.pos] == 92
                        and data[self.pos + 1] == 117
                    ):
                        var lo = (
                            (_hex_val(data[self.pos + 2]) << 12)
                            | (_hex_val(data[self.pos + 3]) << 8)
                            | (_hex_val(data[self.pos + 4]) << 4)
                            | _hex_val(data[self.pos + 5])
                        )
                        if lo >= 0xDC00 and lo <= 0xDFFF:
                            self.pos += 6
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                _append_utf8_cp(cp, out)
            else:
                raise Error("Unsupported JSON string escape")

        raise Error("Unterminated JSON string")

    def parse_int(mut self, data: Span[UInt8, _]) raises -> Int:
        self.skip_ws(data)
        var n = len(data)
        if self.pos >= n:
            raise Error("Unexpected EOF parsing JSON integer")
        var neg = False
        if data[self.pos] == 45:  # '-'
            neg = True
            self.pos += 1
        var start = self.pos
        var val = 0
        while self.pos < n:
            var b = data[self.pos]
            if b >= 48 and b <= 57:
                val = val * 10 + Int(b - 48)
                self.pos += 1
            else:
                break
        if self.pos == start:
            raise Error("Expected integer at byte offset " + String(self.pos))
        return -val if neg else val

    def parse_bool(mut self, data: Span[UInt8, _]) raises -> Bool:
        self.skip_ws(data)
        var n = len(data)
        if (
            self.pos + 4 <= n
            and data[self.pos] == 116
            and data[self.pos + 1] == 114
            and data[self.pos + 2] == 117
            and data[self.pos + 3] == 101
        ):
            self.pos += 4
            return True
        if (
            self.pos + 5 <= n
            and data[self.pos] == 102
            and data[self.pos + 1] == 97
            and data[self.pos + 2] == 108
            and data[self.pos + 3] == 115
            and data[self.pos + 4] == 101
        ):
            self.pos += 5
            return False
        raise Error("Expected boolean at byte offset " + String(self.pos))

    def skip_string(mut self, data: Span[UInt8, _]) raises:
        self.expect_byte(data, UInt8(34))
        var n = len(data)
        while self.pos < n:
            var b = data[self.pos]
            self.pos += 1
            if b == 34:
                return
            if b == 92:
                if self.pos >= n:
                    raise Error("Unterminated escape in skipped JSON string")
                self.pos += 1
        raise Error("Unterminated skipped JSON string")

    def skip_value(mut self, data: Span[UInt8, _]) raises:
        self.skip_ws(data)
        var n = len(data)
        if self.pos >= n:
            raise Error("Unexpected EOF in JSON")
        var b = data[self.pos]
        if b == 34:  # '"'
            self.skip_string(data)
            return
        if b == 123 or b == 91:  # '{' or '['
            var depth = 0
            while self.pos < n:
                var c = data[self.pos]
                if c == 34:
                    self.skip_string(data)
                    continue
                if c == 123 or c == 91:
                    depth += 1
                elif c == 125 or c == 93:
                    depth -= 1
                    if depth == 0:
                        self.pos += 1
                        return
                self.pos += 1
            raise Error("Unterminated JSON container")
        while self.pos < n:
            var c = data[self.pos]
            if (
                c == 44  # ','
                or c == 125  # '}'
                or c == 93  # ']'
                or c == 32
                or c == 9
                or c == 10
                or c == 13
            ):
                return
            self.pos += 1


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
    mut sc: _JsonScanner,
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
    mut sc: _JsonScanner,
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
    mut sc: _JsonScanner, data: Span[UInt8, _], mut vocab: Vocab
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
    """Parse a HuggingFace `tokenizer.json` buffer into `Vocab`, `out_added`, and `out_mode`."""
    out_added.clear()
    var special_ids = Dict[Int, Bool]()
    var detected_mode = PreTokenizerMode.GPT2
    var model_start = -1

    # Pass 1: parse added_tokens and pre_tokenizer, and locate `"model"` value.
    var sc = _JsonScanner(0)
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
    var msc = _JsonScanner(model_start)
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
    var vsc = _JsonScanner(vocab_start)
    _parse_vocab_object(vsc, data, special_ids, vocab)

    if merges_start >= 0:
        var mgsc = _JsonScanner(merges_start)
        _parse_merges_array(mgsc, data, vocab)

    # Ensure ByteLevel vocab has has_explicit_merges=True even if merges is empty
    vocab.has_explicit_merges = True
    return vocab^


def parse_hf_tokenizer_bytes(
    data: Span[UInt8, _], pretokenizer_mode: Int = -1
) raises -> HfTokenizerData:
    """Parse a HuggingFace `tokenizer.json` UTF-8 buffer into `HfTokenizerData`."""
    var added = List[HfAddedToken]()
    var mode = PreTokenizerMode.GPT2
    var vocab = parse_hf_tokenizer_parts(data, added, mode, pretokenizer_mode)
    return HfTokenizerData(vocab^, mode, added^)


def parse_hf_tokenizer_file(
    path: StringSpan, pretokenizer_mode: Int = -1
) raises -> HfTokenizerData:
    """Read and parse a HuggingFace `tokenizer.json` file from disk."""
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return parse_hf_tokenizer_bytes(raw[:], pretokenizer_mode)


def parse_hf_tokenizer_file_parts(
    path: StringSpan,
    mut out_added: List[HfAddedToken],
    mut out_mode: Int,
    pretokenizer_mode: Int = -1,
) raises -> Vocab:
    """Read and parse a HuggingFace `tokenizer.json` file into `Vocab`, `out_added`, `out_mode`."""
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return parse_hf_tokenizer_parts(
            raw[:], out_added, out_mode, pretokenizer_mode
        )
