# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Helper used by scripts/compare_tiktoken.py to dump ZeroTok token IDs for exact-match verification."""

from std.collections import List
from std.sys import argv

from zerotok.pretokenizer import PreTokenizerMode
from zerotok.tokenizer import Tokenizer


def _print_ids(label: String, ids: List[Int]):
    var s = String(label) + ":"
    for i in range(len(ids)):
        s += " " + String(ids[i])
    print(s)


def main() raises:
    """CLI entrypoint dumping `CL_*` and `O2_*` token IDs for `compare_tiktoken.py`."""
    var args = argv()
    if len(args) < 3:
        raise Error("Usage: mojo run -I src scripts/dump_tokens.mojo <cl100k_path> <o200k_path>")

    var samples = List[String]()
    samples.append("")
    samples.append("hello world")
    samples.append("HelloWorld camelCase HTTPServer")
    samples.append("I'm don't we're they've I'll he'd DON'T")
    samples.append("1234567 2026-11-30 v0.4.0")
    samples.append("https://example.com/api/v1?x=1&y=2")
    samples.append("foo   bar\n  baz\r\n\r\nqux   ")
    samples.append("Café résumé! Über, naïve, Straße.")
    samples.append("def main():\n    var x = 42\n    return x\n")
    samples.append("Rocket 🚀🔥✨ emojis & punctuation!!!")
    samples.append('{"model": "gpt-4o", "tokens": [1, 2, 3]}')
    samples.append("日本語テスト 한국어테스트 العربية")

    var tok_cl = Tokenizer.from_tiktoken_file(args[1], PreTokenizerMode.CL100K)
    var tok_o2 = Tokenizer.from_tiktoken_file(args[2], PreTokenizerMode.O200K)

    for i in range(len(samples)):
        _print_ids("CL_" + String(i), tok_cl.encode_ordinary(samples[i]))
        _print_ids("O2_" + String(i), tok_o2.encode_ordinary(samples[i]))
