# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""ZeroTok — Pure Mojo, zero-copy, SIMD-accelerated BPE Tokenizer library."""

from .base64 import decode_base64, decode_base64_into
from .bpe import BpeScratch, bpe_encode_chunk
from .hf_json import (
    HfAddedToken,
    HfTokenizerData,
    decode_gpt2_bytelevel,
    parse_hf_tokenizer_bytes,
    parse_hf_tokenizer_file,
)
from .pretokenizer import ChunkSpan, PreTokenizerMode, pretokenize_into
from .registry import encoding_name_for_model, resolve_encoding_path
from .streaming import StreamingDecoder
from .tokenizer import (
    EncodeContext,
    SpecialTokenEntry,
    TokenOffset,
    Tokenizer,
    encoding_for_model,
    get_encoding,
)
from .vocab import Vocab, load_tiktoken_bytes, load_tiktoken_file
