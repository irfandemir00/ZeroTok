# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Build a self-contained `py3-none-<platform>` wheel for ZeroTok.

Compiles `src/zerotok_py.mojo` into `python/zerotok/_zerotok.so`, builds a raw
platform wheel, and bundles Modular's Mojo runtime shared libraries via
`auditwheel` (Linux) or `delocate` (macOS) so `pip install zerotok` works on
systems with no Mojo/Pixi installation.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _clean_uv_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "CONDA")) and k != "VIRTUAL_ENV"
    }
    if extra:
        env.update(extra)
    return env


def _find_pixi_lib_dir() -> Path:
    candidates: list[Path] = []
    if conda_prefix := os.environ.get("CONDA_PREFIX"):
        candidates.append(Path(conda_prefix) / "lib")
    candidates.append(ROOT / ".pixi" / "envs" / "default" / "lib")
    for c in candidates:
        if c.is_dir():
            return c
    raise RuntimeError(
        "Could not locate Pixi/Conda `lib/` directory containing Mojo runtime shared libraries."
    )


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> int:
    """Compile `_zerotok`, build a raw wheel, and repair it into a self-contained wheel.

    Supports `--skip-compile`, `--outdir`, and `--target-cpu` CLI flags and repairs
    Mojo runtime shared libraries via `auditwheel` (Linux) or `delocate` (macOS).
    """
    parser = argparse.ArgumentParser(description="Build self-contained ZeroTok wheel.")
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Reuse existing python/zerotok/_zerotok.so instead of compiling with mojo.",
    )
    parser.add_argument(
        "--outdir",
        default="dist",
        help="Output directory for the repaired wheel (default: dist).",
    )
    parser.add_argument(
        "--target-cpu",
        default="",
        help="Mojo --target-cpu override (defaults to portable baseline: x86-64-v3 / generic / apple-m1).",
    )
    args = parser.parse_args()

    system = platform.system()
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x86_64"
        default_cpu = "x86-64-v3"
    elif machine in ("aarch64", "arm64"):
        arch = "aarch64" if system == "Linux" else "arm64"
        default_cpu = "apple-m1" if system == "Darwin" else "generic"
    else:
        raise RuntimeError(f"Unsupported architecture: {system} / {machine}")

    target_cpu = args.target_cpu or default_cpu
    build_env = os.environ.copy()
    if system == "Darwin":
        build_env.setdefault("MACOSX_DEPLOYMENT_TARGET", "14.0")

    so_path = ROOT / "python" / "zerotok" / "_zerotok.so"
    so_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_compile:
        _run(
            [
                "mojo",
                "build",
                "-O3",
                "--target-cpu",
                target_cpu,
                "--emit",
                "shared-lib",
                "-I",
                "src",
                "src/zerotok_py.mojo",
                "-o",
                str(so_path),
            ],
            env=build_env,
        )
    elif not so_path.exists():
        raise FileNotFoundError(f"--skip-compile passed but {so_path} does not exist.")

    raw_dir = ROOT / "build" / "raw_wheels"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dist_dir = ROOT / args.outdir
    dist_dir.mkdir(parents=True, exist_ok=True)
    for old in dist_dir.glob("zerotok-*.whl"):
        old.unlink()

    _run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "setuptools>=77.0",
            "--with",
            "wheel",
            "--with",
            "build",
            "python",
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(raw_dir),
            ".",
        ],
        env=_clean_uv_env(
            {"MACOSX_DEPLOYMENT_TARGET": build_env["MACOSX_DEPLOYMENT_TARGET"]}
            if system == "Darwin"
            else None
        ),
    )

    raw_wheels = list(raw_dir.glob("*.whl"))
    if len(raw_wheels) != 1:
        raise RuntimeError(f"Expected 1 raw wheel in {raw_dir}, found: {raw_wheels}")
    raw_whl = raw_wheels[0]

    pixi_lib = _find_pixi_lib_dir()
    if system == "Linux":
        plat_tag = f"manylinux_2_35_{arch}"
        old_ld = os.environ.get("LD_LIBRARY_PATH", "")
        ld_path = f"{pixi_lib}:{old_ld}" if old_ld else str(pixi_lib)
        _run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "auditwheel",
                "--with",
                "patchelf",
                "auditwheel",
                "repair",
                "--plat",
                plat_tag,
                "-w",
                str(dist_dir),
                str(raw_whl),
            ],
            env=_clean_uv_env({"LD_LIBRARY_PATH": ld_path}),
        )
    elif system == "Darwin":
        old_dyld = os.environ.get("DYLD_LIBRARY_PATH", "")
        dyld_path = f"{pixi_lib}:{old_dyld}" if old_dyld else str(pixi_lib)
        _run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "delocate",
                "delocate-wheel",
                "-w",
                str(dist_dir),
                "-v",
                str(raw_whl),
            ],
            env=_clean_uv_env({"DYLD_LIBRARY_PATH": dyld_path}),
        )
    else:
        raise RuntimeError(f"Unsupported OS for wheel bundling: {system}")

    final_wheels = list(dist_dir.glob("zerotok-*.whl"))
    if not final_wheels:
        raise RuntimeError(f"No repaired wheel found in {dist_dir}")

    for whl in final_wheels:
        size_mb = whl.stat().st_size / (1024.0 * 1024.0)
        with zipfile.ZipFile(whl) as zf:
            shared = [
                n for n in zf.namelist() if n.endswith(".so") or ".so." in n or n.endswith(".dylib")
            ]
        print(f"\nBuilt self-contained wheel: {whl} ({size_mb:.2f} MB)")
        print("Bundled native libraries:")
        for lib in shared:
            print(f"  - {lib}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
