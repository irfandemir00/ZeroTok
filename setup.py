# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Setuptools shim ensuring ZeroTok builds a `py3-none-<platform>` binary wheel."""

from setuptools import Distribution, setup
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    """Force setuptools to treat the precompiled `_zerotok` shared library as an ext module."""

    def has_ext_modules(self) -> bool:
        """Report True so setuptools classifies the wheel as platform-specific."""
        return True


class Py3NoneBdistWheel(_bdist_wheel):
    """Emit a Python-version-agnostic `py3-none-<plat>` wheel (zero `libpython` linkage)."""

    def finalize_options(self) -> None:
        """Mark the distribution non-pure before setuptools finalizes wheel metadata."""
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        """Override wheel tags to `py3-none-<platform>` while retaining platform tag."""
        _, _, plat = super().get_tag()
        return ("py3", "none", plat)


setup(
    distclass=BinaryDistribution,
    cmdclass={"bdist_wheel": Py3NoneBdistWheel},
)
