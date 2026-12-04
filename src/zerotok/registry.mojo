# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Pretrained encoding registry, model-to-encoding resolution, and local disk auto-cache."""

from std.os import getenv
from std.pathlib import Path
from std.subprocess import run

from .pretokenizer import PreTokenizerMode


def _resolve_encoding_spec(
    name: StringSpan,
) raises -> Tuple[String, String, Int]:
    """Return `(filename, url, pretokenizer_mode)` for a known encoding name."""
    var n = String(name)
    if n == "cl100k_base":
        return (
            String("cl100k_base.tiktoken"),
            String(
                "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
            ),
            PreTokenizerMode.CL100K,
        )
    if n == "o200k_base":
        return (
            String("o200k_base.tiktoken"),
            String(
                "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
            ),
            PreTokenizerMode.O200K,
        )
    if n == "r50k_base":
        return (
            String("r50k_base.tiktoken"),
            String(
                "https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken"
            ),
            PreTokenizerMode.GPT2,
        )
    if n == "p50k_base" or n == "p50k_edit":
        return (
            String("p50k_base.tiktoken"),
            String(
                "https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken"
            ),
            PreTokenizerMode.GPT2,
        )
    raise Error(
        "Unknown encoding '"
        + n
        + "'. Supported encodings: cl100k_base, o200k_base, r50k_base, p50k_base, p50k_edit"
    )


def encoding_name_for_model(model: StringSpan) raises -> String:
    """Map a known model name or prefix to its canonical encoding name.

    Args:
        model: Model identifier string (e.g. `"gpt-4o"`, `"gpt-4"`, `"o3-mini"`).

    Returns:
        Canonical encoding name (`o200k_base`, `cl100k_base`, `p50k_base`, or `r50k_base`).

    Raises:
        Error: If `model` does not match any supported model prefix or exact name.
    """
    var m = String(model)
    if (
        m.startswith("gpt-4o")
        or m.startswith("gpt-4.1")
        or m.startswith("gpt-4.5")
        or m.startswith("gpt-5")
        or m.startswith("o1")
        or m.startswith("o3")
        or m.startswith("o4")
        or m.startswith("chatgpt-4o")
    ):
        return String("o200k_base")
    if (
        m.startswith("gpt-4")
        or m.startswith("gpt-3.5")
        or m.startswith("gpt-35")
        or m.startswith("text-embedding-3")
        or m.startswith("text-embedding-ada")
    ):
        return String("cl100k_base")
    if (
        m.startswith("code-davinci")
        or m.startswith("code-cushman")
        or m == "text-davinci-002"
        or m == "text-davinci-003"
    ):
        return String("p50k_base")
    if (
        m.startswith("gpt-2")
        or m.startswith("gpt2")
        or m == "davinci"
        or m == "curie"
        or m == "babbage"
        or m == "ada"
        or m.startswith("text-davinci-001")
    ):
        return String("r50k_base")
    raise Error("Could not automatically map model to encoding: " + m)


def _default_cache_dir() -> String:
    var env_dir = getenv("ZEROTOK_CACHE_DIR")
    if len(env_dir.as_bytes()) > 0:
        return env_dir
    var home = getenv("HOME")
    if len(home.as_bytes()) > 0:
        return home + "/.cache/zerotok"
    return ".cache/zerotok"


def _join_path(dir_path: String, filename: String) -> String:
    if len(dir_path.as_bytes()) == 0:
        return filename
    if dir_path.endswith("/"):
        return dir_path + filename
    return dir_path + "/" + filename


def _ensure_safe_path(path: String) raises:
    # Guard against shell metacharacters, backslashes, and NUL bytes since curl runs via std.subprocess.run.
    var bs = path.as_bytes()
    for i in range(len(bs)):
        var b = bs[i]
        if (
            b == 0    # '\0'
            or b == 34   # '"'
            or b == 39  # '\''
            or b == 36  # '$'
            or b == 92  # '\\'
            or b == 96  # '`'
            or b == 59  # ';'
            or b == 38  # '&'
            or b == 124 # '|'
            or b == 10  # '\n'
            or b == 13  # '\r'
        ):
            raise Error("Unsafe character in cache path: " + path)


def resolve_encoding_path(
    name: StringSpan,
    cache_dir: StringSpan = "",
    auto_download: Bool = True,
) raises -> Tuple[String, Int]:
    """Resolve (and download if needed) a `.tiktoken` file path and `PreTokenizerMode`.

    Prefers `data/<filename>` when `cache_dir` is empty and the local file exists;
    otherwise checks `cache_dir` (or `$ZEROTOK_CACHE_DIR` / `$HOME/.cache/zerotok`).

    Raises:
        Error: If `name` is unknown, `cache_dir` contains unsafe shell characters,
            the file is missing with `auto_download=False`, or download fails.
    """
    var spec = _resolve_encoding_spec(name)
    var filename = spec[0]
    var url = spec[1]
    var mode = spec[2]

    # Prefer local project `data/<filename>` if present and no custom cache_dir was requested.
    var local_data = _join_path("data", filename)
    var dir_str = String(cache_dir) if len(cache_dir.as_bytes()) > 0 else _default_cache_dir()
    var cached_path = _join_path(dir_str, filename)

    var target_path = cached_path
    if len(cache_dir.as_bytes()) == 0 and Path(local_data).exists():
        target_path = local_data
    elif not Path(cached_path).exists():
        if not auto_download:
            raise Error(
                "Cached vocabulary not found at '"
                + cached_path
                + "' and auto_download=False"
            )
        _ensure_safe_path(dir_str)
        _ensure_safe_path(cached_path)
        if not Path(dir_str).exists():
            _ = run("mkdir -p \"" + dir_str + "\"")
        var tmp_path = cached_path + ".tmp"
        var cmd = (
            "curl -fsSL \""
            + url
            + "\" -o \""
            + tmp_path
            + "\" && mv \""
            + tmp_path
            + "\" \""
            + cached_path
            + "\""
        )
        _ = run(cmd)
        if not Path(cached_path).exists():
            raise Error("Failed to download vocabulary from " + url)

    return (target_path^, mode)
