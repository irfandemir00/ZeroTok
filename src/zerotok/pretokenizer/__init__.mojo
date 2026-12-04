# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Pure Mojo pre-tokenizer with SIMD ASCII fast-paths and zero-copy ChunkSpan bounds."""

from ..common.utf8 import decode_utf8_codepoint
from .modes import pretokenize_into
from .types import ChunkSpan, PreTokenizerMode
