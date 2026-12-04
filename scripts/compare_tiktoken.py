# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Verification script: compares ZeroTok (Mojo + Python bindings) against OpenAI's official tiktoken."""

import subprocess
import sys
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent

SAMPLES = [
    "",
    "hello world",
    "HelloWorld camelCase HTTPServer",
    "I'm don't we're they've I'll he'd DON'T",
    "1234567 2026-11-30 v0.4.0",
    "https://example.com/api/v1?x=1&y=2",
    "foo   bar\n  baz\r\n\r\nqux   ",
    "Café résumé! Über, naïve, Straße.",
    "def main():\n    var x = 42\n    return x\n",
    "Rocket 🚀🔥✨ emojis & punctuation!!!",
    '{"model": "gpt-4o", "tokens": [1, 2, 3]}',
    "日本語テスト 한국어테스트 العربية",
]


def verify_mojo_cli(cl_path: Path, o2_path: Path, enc_cl, enc_o2) -> int:
    """Run `scripts/dump_tokens.mojo` and compare `cl100k`/`o200k` outputs against `tiktoken`.

    Returns the count of mismatched sample strings.
    """
    proc = subprocess.run(
        [
            "pixi",
            "run",
            "mojo",
            "run",
            "-I",
            "src",
            "scripts/dump_tokens.mojo",
            str(cl_path),
            str(o2_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    got: dict[str, list[int]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, rest = line.partition(":")
        got[key] = [int(x) for x in rest.split()] if rest.strip() else []

    mismatches = 0
    for i, text in enumerate(SAMPLES):
        for prefix, enc in (("CL", enc_cl), ("O2", enc_o2)):
            key = f"{prefix}_{i}"
            ref = enc.encode_ordinary(text)
            actual = got.get(key)
            if actual != ref:
                mismatches += 1
                print(f"MOJO MISMATCH {key} ({text!r}):\n  ref={ref}\n  got={actual}")
            else:
                print(f"MOJO MATCH {key} ({len(ref)} tokens)")
    return mismatches


def verify_python_binding(cl_path: Path, o2_path: Path, enc_cl, enc_o2) -> int:
    """Compare Python `zerotok` encode, count, offsets, and streaming outputs against `tiktoken`.

    Skips gracefully returning `0` if the compiled `_zerotok` extension is unavailable.
    """
    sys.path.insert(0, str(ROOT / "python"))
    try:
        import zerotok
    except ImportError as exc:
        print(f"Skipping Python binding check (_zerotok not built): {exc}")
        return 0

    mismatches = 0
    for name, path, mode, ref_enc in (
        ("cl100k_base", cl_path, "cl100k", enc_cl),
        ("o200k_base", o2_path, "o200k", enc_o2),
    ):
        zt = zerotok.from_tiktoken_file(str(path), mode=mode)
        for i, text in enumerate(SAMPLES):
            ref = ref_enc.encode_ordinary(text)
            ids = zt.encode_ordinary(text)
            cnt = zt.count_tokens_ordinary(text)
            offs = zt.encode_with_offsets(text, allow_special=True)
            stream = zt.streaming_decoder()
            streamed = "".join(stream.push(tid) for tid in ids) + stream.flush()
            if ids != ref or cnt != len(ref) or [o[0] for o in offs] != ref or streamed != text:
                mismatches += 1
                print(f"PYTHON MISMATCH {name}[{i}] ({text!r})")
            else:
                print(f"PYTHON MATCH {name}[{i}] ({len(ref)} tokens, offsets+stream OK)")
    return mismatches


def main() -> int:
    """Execute Mojo CLI and Python binding verification against `tiktoken`, returning exit code."""
    cl_path = ROOT / "data" / "cl100k_base.tiktoken"
    o2_path = ROOT / "data" / "o200k_base.tiktoken"
    if not cl_path.exists() or not o2_path.exists():
        print("Missing vocab files. Run: pixi run fetch-cl100k && pixi run fetch-o200k")
        return 1

    enc_cl = tiktoken.get_encoding("cl100k_base")
    enc_o2 = tiktoken.get_encoding("o200k_base")

    mismatches = 0
    mismatches += verify_mojo_cli(cl_path, o2_path, enc_cl, enc_o2)
    mismatches += verify_python_binding(cl_path, o2_path, enc_cl, enc_o2)

    print(f"\nVerification complete: {mismatches} mismatches")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
