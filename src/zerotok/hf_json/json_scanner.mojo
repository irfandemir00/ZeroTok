# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Zero-copy cursor over a UTF-8 JSON byte buffer for HuggingFace tokenizer parsing."""

from std.collections import List

from ..common.utf8 import append_utf8_codepoint


def _hex_val(b: UInt8) raises -> UInt32:
    if b >= 48 and b <= 57:
        return UInt32(b - 48)
    if b >= 65 and b <= 70:
        return UInt32(b - 55)
    if b >= 97 and b <= 102:
        return UInt32(b - 87)
    raise Error("Invalid hex escape in JSON string")


struct JsonScanner:
    """Zero-copy byte cursor over a UTF-8 JSON buffer.

    Maintains `pos` as a monotonic byte index (`0 <= pos <= len(data)`), advancing
    past ASCII whitespace, escape sequences (including UTF-16 surrogate pairs),
    signed integers, booleans, and nested JSON values without heap-allocating a DOM.
    """

    var pos: Int

    def __init__(out self, pos: Int = 0):
        """Initialize a scanner positioned at byte offset `pos` (default `0`)."""
        self.pos = pos

    def skip_ws(mut self, data: Span[UInt8, _]):
        """Advance `self.pos` past contiguous JSON whitespace (` `, `\\t`, `\\n`, `\\r`)."""
        var n = len(data)
        while self.pos < n:
            var b = data[self.pos]
            if b == 32 or b == 9 or b == 10 or b == 13:
                self.pos += 1
            else:
                break

    def expect_byte(mut self, data: Span[UInt8, _], expected: UInt8) raises:
        """Skip whitespace and consume `expected`, or raise an `Error` on mismatch/EOF."""
        self.skip_ws(data)
        if self.pos >= len(data) or data[self.pos] != expected:
            raise Error(
                "Malformed JSON at byte offset " + String(self.pos)
            )
        self.pos += 1

    def parse_string_bytes(
        mut self, data: Span[UInt8, _], mut out: List[UInt8]
    ) raises:
        """Decode a JSON string literal into `out` as UTF-8 bytes, clearing `out` first.

        Handles standard escapes (`\\"`, `\\\\`, `\\/`, `\\b`, `\\f`, `\\n`, `\\r`, `\\t`) and
        `\\uXXXX` escapes including UTF-16 surrogate pairs combined via `append_utf8_codepoint`.

        Raises:
            Error: If the opening/closing quote is missing, an escape is truncated or
                unsupported, or a `\\uXXXX` sequence contains invalid hex digits.
        """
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
                append_utf8_codepoint(cp, out)
            else:
                raise Error("Unsupported JSON string escape")

        raise Error("Unterminated JSON string")

    def parse_int(mut self, data: Span[UInt8, _]) raises -> Int:
        """Skip leading whitespace and parse an optionally signed base-10 JSON integer.

        Raises:
            Error: On unexpected EOF or when no ASCII digits follow optional `-`.
        """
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
        """Skip leading whitespace and parse a JSON `true` or `false` literal.

        Raises:
            Error: If the bytes at `self.pos` do not match `true` or `false`.
        """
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
        """Advance past a JSON string literal without allocating or decoding escapes.

        Raises:
            Error: If the string or a trailing backslash escape is unterminated.
        """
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
        """Skip one arbitrary JSON value (string, nested object/array, or primitive).

        Raises:
            Error: On unexpected EOF, malformed nested strings, or unterminated containers.
        """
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
