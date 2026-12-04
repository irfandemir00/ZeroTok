# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Shared package-level imports for ZeroTok."""

from .bytes import (
    SIMD_U8_WIDTH,
    bytes_equal_simd,
    find_byte_simd,
    first_true_lane,
    hash_bytes,
    hash_pair,
    hash_short_packed,
    is_ascii_simd,
    next_power_of_two,
    pack_pair,
    pack_short_bytes,
)
from .utf8 import append_utf8_codepoint, decode_utf8_codepoint
