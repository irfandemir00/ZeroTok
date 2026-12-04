# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Native Mojo-backed CPython extension module (`_zerotok`) entrypoint."""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from zerotok import encoding_name_for_model
from zerotok_py_streaming import PyStreamingDecoder
from zerotok_py_tokenizer import PyTokenizer


def py_encoding_name_for_model(model_obj: PythonObject) raises -> PythonObject:
    """Resolve a Python model name string to its canonical encoding name.

    Raises:
        Error: If `model_obj` cannot be converted to `str` or does not map to a supported encoding.
    """
    var model = String(py=model_obj)
    return PythonObject(encoding_name_for_model(model))


@export
def PyInit__zerotok() abi("C") -> PythonObject:
    """CPython module entrypoint initializing `_zerotok` types and module functions.

    Registers `PyTokenizer`, `PyStreamingDecoder`, and `encoding_name_for_model` via
    `PythonModuleBuilder`. Aborts the process if module registration fails.
    """
    try:
        var m = PythonModuleBuilder("_zerotok")
        _ = (
            m.add_type[PyTokenizer]("PyTokenizer")
            .def_py_init[PyTokenizer.py_init]()
            .def_method[PyTokenizer.vocab_size]("vocab_size")
            .def_method[PyTokenizer.add_special_token]("add_special_token")
            .def_method[PyTokenizer.add_cl100k_special_tokens](
                "add_cl100k_special_tokens"
            )
            .def_method[PyTokenizer.add_o200k_special_tokens](
                "add_o200k_special_tokens"
            )
            .def_method[PyTokenizer.add_gpt2_special_tokens](
                "add_gpt2_special_tokens"
            )
            .def_method[PyTokenizer.add_llama3_special_tokens](
                "add_llama3_special_tokens"
            )
            .def_method[PyTokenizer.encode_ordinary]("encode_ordinary")
            .def_method[PyTokenizer.encode]("encode")
            .def_method[PyTokenizer.count_tokens_ordinary](
                "count_tokens_ordinary"
            )
            .def_method[PyTokenizer.count_tokens]("count_tokens")
            .def_method[PyTokenizer.encode_with_offsets]("encode_with_offsets")
            .def_method[PyTokenizer.encode_ordinary_batch](
                "encode_ordinary_batch"
            )
            .def_method[PyTokenizer.encode_batch]("encode_batch")
            .def_method[PyTokenizer.decode]("decode")
            .def_method[PyTokenizer.decode_bytes]("decode_bytes")
            .def_method[PyTokenizer.decode_batch]("decode_batch")
            .def_method[PyTokenizer.token_bytes]("token_bytes")
        )
        _ = (
            m.add_type[PyStreamingDecoder]("PyStreamingDecoder")
            .def_py_init[PyStreamingDecoder.py_init]()
            .def_method[PyStreamingDecoder.push_token]("push_token")
            .def_method[PyStreamingDecoder.push_many]("push_many")
            .def_method[PyStreamingDecoder.flush]("flush")
            .def_method[PyStreamingDecoder.reset]("reset")
            .def_method[PyStreamingDecoder.has_pending]("has_pending")
        )
        m.def_function[py_encoding_name_for_model]("encoding_name_for_model")
        return m.finalize()
    except e:
        abort(String("Failed to initialize _zerotok module: ", e))
