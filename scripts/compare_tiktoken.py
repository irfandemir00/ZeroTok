"""Optional verification script: compares ZeroTok token IDs against OpenAI's official tiktoken."""

import subprocess
import sys
from pathlib import Path

import tiktoken

SAMPLES = [
    "",
    "hello world",
    "HelloWorld camelCase HTTPServer",
    "I'm don't we're they've I'll he'd DON'T",
    "1234567 2026-11-30 v0.2.0",
    "https://example.com/api/v1?x=1&y=2",
    "foo   bar\n  baz\r\n\r\nqux   ",
    "Café résumé! Über, naïve, Straße.",
    "def main():\n    var x = 42\n    return x\n",
    "Rocket 🚀🔥✨ emojis & punctuation!!!",
    '{"model": "gpt-4o", "tokens": [1, 2, 3]}',
    "日本語テスト 한국어테스트 العربية",
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    cl_path = root / "data" / "cl100k_base.tiktoken"
    o2_path = root / "data" / "o200k_base.tiktoken"
    if not cl_path.exists() or not o2_path.exists():
        print("Missing vocab files. Run: pixi run fetch-cl100k && pixi run fetch-o200k")
        return 1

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
        cwd=root,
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

    enc_cl = tiktoken.get_encoding("cl100k_base")
    enc_o2 = tiktoken.get_encoding("o200k_base")

    mismatches = 0
    for i, text in enumerate(SAMPLES):
        for prefix, enc in (("CL", enc_cl), ("O2", enc_o2)):
            key = f"{prefix}_{i}"
            ref = enc.encode_ordinary(text)
            actual = got.get(key)
            if actual != ref:
                mismatches += 1
                print(f"MISMATCH {key} ({text!r}):\n  ref={ref}\n  got={actual}")
            else:
                print(f"MATCH {key} ({len(ref)} tokens)")

    total = len(SAMPLES) * 2
    print(f"\nResult: {total - mismatches}/{total} exact matches, {mismatches} mismatches")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
