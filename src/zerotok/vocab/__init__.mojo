# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Vocabulary storage, merge lookup tables, and .tiktoken file loader."""

from ..common.bytes import bytes_equal_simd, find_byte_simd, hash_bytes
from .table import TokenSlice, Vocab
from .tiktoken import load_tiktoken_bytes, load_tiktoken_file
