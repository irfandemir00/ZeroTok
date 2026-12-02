"""Shared package-level imports for ZeroTok."""

from .bytes import (
    SIMD_U8_WIDTH,
    bytes_equal_simd,
    find_byte_simd,
    hash_bytes,
    hash_pair,
    next_power_of_two,
    pack_pair,
)
from .utf8 import append_utf8_codepoint, decode_utf8_codepoint
