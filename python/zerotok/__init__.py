"""ZeroTok — 100% pure Mojo, SIMD-accelerated BPE tokenizer with native Python bindings."""

from __future__ import annotations

from .encoding import Encoding
from .loaders import (
    encoding_for_model,
    encoding_name_for_model,
    from_hf_json,
    from_tiktoken_file,
    get_encoding,
)
from .streaming import StreamingDecoder

__version__ = "0.4.1"

__all__ = [
    "Encoding",
    "StreamingDecoder",
    "encoding_for_model",
    "encoding_name_for_model",
    "from_hf_json",
    "from_tiktoken_file",
    "get_encoding",
]
