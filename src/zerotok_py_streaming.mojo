# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Python-exposed `PyStreamingDecoder` wrapper around Mojo `StreamingDecoder`."""

from std.memory import Pointer
from std.python import Python, PythonObject

from zerotok import StreamingDecoder
from zerotok_py_ffi import py_seq_to_ids_fast, str_to_py_str
from zerotok_py_tokenizer import PyTokenizer


struct PyStreamingDecoder(Movable, Writable):
    """Python-exposed wrapper around Mojo `StreamingDecoder` for UTF-8 boundary-safe decoding.

    Caches `builtins.list`/`builtins.tuple` type objects and a reusable `ids_buf` to
    avoid repeated allocations across `push_many` calls.
    """

    var dec: StreamingDecoder
    var ids_buf: List[Int]
    var list_type: PythonObject
    var tuple_type: PythonObject

    def __init__(out self) raises:
        """Construct an empty `PyStreamingDecoder` with a 64-entry ID scratch buffer."""
        self.dec = StreamingDecoder()
        self.ids_buf = List[Int](capacity=64)
        var builtins = Python.import_module("builtins")
        self.list_type = builtins.list
        self.tuple_type = builtins.tuple

    def write_to(self, mut writer: Some[Writer]):
        """Format a concise summary (`<zerotok.PyStreamingDecoder pending=N>`) into `writer`."""
        writer.write("<zerotok.PyStreamingDecoder pending=", len(self.dec.pending), ">")

    def write_repr_to(self, mut writer: Some[Writer]):
        """Format Python `repr()` output by delegating to `write_to`."""
        self.write_to(writer)

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        """CPython `__init__` adapter constructing an empty `PyStreamingDecoder`."""
        self = Self()

    @staticmethod
    def push_token(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        tok_obj: PythonObject,
        id_obj: PythonObject,
    ) raises -> PythonObject:
        """Append one token ID using `tok_obj` (`PyTokenizer`) and return completed UTF-8 `str`.

        Raises:
            Error: If `tok_obj` is not a `PyTokenizer`, `id_obj` is not an `int`, or
                the token ID is negative or unknown.
        """
        var tok_ptr = tok_obj.downcast_value_ptr[PyTokenizer]()
        var tid = Int(py=id_obj)
        return str_to_py_str(self_ptr[].dec.push(tok_ptr[].tok, tid))

    @staticmethod
    def push_many(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        tok_obj: PythonObject,
        ids_obj: PythonObject,
    ) raises -> PythonObject:
        """Append a Python sequence of token IDs and return newly completed UTF-8 `str`.

        Raises:
            Error: If `tok_obj` is not a `PyTokenizer` or `ids_obj` contains invalid/unknown IDs.
        """
        var tok_ptr = tok_obj.downcast_value_ptr[PyTokenizer]()
        py_seq_to_ids_fast(
            ids_obj,
            self_ptr[].list_type,
            self_ptr[].tuple_type,
            self_ptr[].ids_buf,
        )
        return str_to_py_str(
            self_ptr[].dec.push_many(tok_ptr[].tok, self_ptr[].ids_buf[:])
        )

    @staticmethod
    def flush(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Flush buffered incomplete UTF-8 bytes as `str` (replacing truncated bytes with `U+FFFD`)."""
        return str_to_py_str(self_ptr[].dec.flush())

    @staticmethod
    def reset(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Discard any buffered incomplete UTF-8 bytes and return `None`."""
        self_ptr[].dec.reset()
        return Python.none()

    @staticmethod
    def has_pending(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Return Python `True` if incomplete UTF-8 bytes are buffered, else `False`."""
        return PythonObject(self_ptr[].dec.has_pending())
