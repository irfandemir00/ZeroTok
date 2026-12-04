# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Python-exposed `PyTokenizer` wrapper and GIL-safe dispatch methods."""

from std.memory import Pointer
from std.python import Python, PythonObject

from zerotok import EncodeContext, Tokenizer, TokenOffset
from zerotok_py_ffi import (
    PYLONG_CACHE_SIZE,
    batches_to_py_lists,
    bytes_to_py_bytes,
    ids_to_py_list_cached,
    offsets_to_py_list,
    parse_pretokenizer_mode,
    py_batches_to_mojo_lists,
    py_seq_to_ids_fast,
    py_strs_to_mojo_list,
    str_to_py_str,
    strings_to_py_list,
)


struct PyTokenizer(Movable, Writable):
    """Python-exposed wrapper around Mojo `Tokenizer` with reusable buffers and `PyLong` cache.

    Uses an `in_use` guard under the GIL so uncontended calls reuse pre-allocated
    buffers (`ctx`, `out_buf`, `ids_buf`) with zero allocations while concurrent
    threads automatically fall back to thread-local buffers during GIL-released work.
    """

    var tok: Tokenizer
    var ctx: EncodeContext
    var out_buf: List[Int]
    var ids_buf: List[Int]
    var in_use: Bool
    var pylong_cache: PythonObject
    var list_type: PythonObject
    var tuple_type: PythonObject

    def __init__(out self, var tok: Tokenizer) raises:
        """Initialize `PyTokenizer` from `tok`, pre-populating the `PYLONG_CACHE_SIZE` `PyLong` cache."""
        self.tok = tok^
        self.ctx = EncodeContext()
        self.out_buf = List[Int](capacity=256)
        self.ids_buf = List[Int](capacity=256)
        self.in_use = False

        var py = Python()
        ref cpy = py.cpython()
        var cache_lst = cpy.PyList_New(PYLONG_CACHE_SIZE)
        if Int(cache_lst) == 0:
            raise Error("Failed to allocate PyLong cache list")
        for i in range(PYLONG_CACHE_SIZE):
            var num_obj = cpy.PyLong_FromSsize_t(i)
            if Int(num_obj) == 0:
                cpy.Py_DecRef(cache_lst)
                raise Error("Failed to populate PyLong cache")
            _ = cpy.PyList_SetItem(cache_lst, i, num_obj)
        self.pylong_cache = PythonObject(from_owned=cache_lst)
        var builtins = Python.import_module("builtins")
        self.list_type = builtins.list
        self.tuple_type = builtins.tuple

    def write_to(self, mut writer: Some[Writer]):
        """Format `<zerotok.PyTokenizer vocab_size=N>` into `writer` for `str()` and debugging."""
        writer.write("<zerotok.PyTokenizer vocab_size=", self.tok.vocab_size(), ">")

    def write_repr_to(self, mut writer: Some[Writer]):
        """Format Python `repr()` output by delegating to `write_to`."""
        self.write_to(writer)

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        """Construct `PyTokenizer` from tagged args (`tiktoken_file`, `hf_json`, `pretrained`, `for_model`); raises on bad args."""
        var argc = len(args)
        if argc < 1:
            raise Error("PyTokenizer requires a constructor kind argument")
        var kind = String(py=args[0])
        if kind == "tiktoken_file":
            if argc < 3:
                raise Error("PyTokenizer('tiktoken_file', path, mode) requires 3 arguments")
            var path = String(py=args[1])
            var mode = parse_pretokenizer_mode(String(py=args[2]))
            self = Self(Tokenizer.from_tiktoken_file(path, mode))
        elif kind == "hf_json":
            if argc < 3:
                raise Error("PyTokenizer('hf_json', path, mode) requires 3 arguments")
            var path = String(py=args[1])
            var mode = parse_pretokenizer_mode(String(py=args[2]))
            self = Self(Tokenizer.from_hf_json(path, mode))
        elif kind == "pretrained":
            if argc < 4:
                raise Error("PyTokenizer('pretrained', name, cache_dir, auto_download) requires 4 arguments")
            var name = String(py=args[1])
            var cache_dir = String(py=args[2])
            var auto_dl = Bool(py=args[3])
            self = Self(Tokenizer.from_pretrained(name, cache_dir, auto_dl))
        elif kind == "for_model":
            if argc < 4:
                raise Error("PyTokenizer('for_model', model, cache_dir, auto_download) requires 4 arguments")
            var model = String(py=args[1])
            var cache_dir = String(py=args[2])
            var auto_dl = Bool(py=args[3])
            self = Self(Tokenizer.for_model(model, cache_dir, auto_dl))
        else:
            raise Error("Unknown PyTokenizer constructor kind: " + kind)

    @staticmethod
    def vocab_size(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Return total vocabulary size (base tokens plus registered special tokens) as Python `int`."""
        return PythonObject(self_ptr[].tok.vocab_size())

    @staticmethod
    def _ensure_not_in_use(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises:
        if self_ptr[].in_use:
            raise Error(
                "Cannot modify special tokens while encoding or decoding is active"
            )

    @staticmethod
    def add_special_token(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        id_obj: PythonObject,
    ) raises -> PythonObject:
        """Register a custom special token string and ID; raises `Error` if `in_use` is True or on invalid/duplicate IDs."""
        Self._ensure_not_in_use(self_ptr)
        var text = String(py=text_obj)
        var tid = Int(py=id_obj)
        self_ptr[].tok.add_special_token(text, tid)
        return Python.none()

    @staticmethod
    def add_cl100k_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Register standard `cl100k_base` special tokens; raises `Error` if active or on token conflicts."""
        Self._ensure_not_in_use(self_ptr)
        self_ptr[].tok.add_cl100k_special_tokens()
        return Python.none()

    @staticmethod
    def add_o200k_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Register standard `o200k_base` special tokens; raises `Error` if active or on token conflicts."""
        Self._ensure_not_in_use(self_ptr)
        self_ptr[].tok.add_o200k_special_tokens()
        return Python.none()

    @staticmethod
    def add_gpt2_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Register standard GPT-2 special tokens; raises `Error` if active or on token conflicts."""
        Self._ensure_not_in_use(self_ptr)
        self_ptr[].tok.add_gpt2_special_tokens()
        return Python.none()

    @staticmethod
    def add_llama3_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        """Register standard Llama 3 special tokens; raises `Error` if active or on token conflicts."""
        Self._ensure_not_in_use(self_ptr)
        self_ptr[].tok.add_llama3_special_tokens()
        return Python.none()

    @staticmethod
    def _encode_ordinary_span(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], span: Span[UInt8, _]
    ) raises -> PythonObject:
        """Encode `span` ignoring special tokens using shared or local buffers."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")
        var est = len(span) // 3 + 4
        var use_shared = not self_ptr[].in_use

        if use_shared:
            self_ptr[].in_use = True
            self_ptr[].out_buf.clear()
            self_ptr[].out_buf.reserve(est)
            var gil = fn_save()
            self_ptr[].tok.encode_ordinary_bytes_into(
                span, self_ptr[].out_buf, self_ptr[].ctx
            )
            fn_restore(gil)
            try:
                var res = ids_to_py_list_cached(
                    self_ptr[].out_buf[:], self_ptr[].pylong_cache
                )
                self_ptr[].in_use = False
                return res^
            except e:
                self_ptr[].in_use = False
                raise e^

        var local_out = List[Int](capacity=est)
        var local_ctx = EncodeContext()
        var gil = fn_save()
        self_ptr[].tok.encode_ordinary_bytes_into(span, local_out, local_ctx)
        fn_restore(gil)
        return ids_to_py_list_cached(local_out[:], self_ptr[].pylong_cache)

    @staticmethod
    def encode_ordinary(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], text_obj: PythonObject
    ) raises -> PythonObject:
        """Encode `text_obj` ignoring special tokens, releasing the GIL during BPE and returning Python `list[int]`."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
            "PyUnicode_AsUTF8AndSize"
        )
        var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
        var slen = 0
        var uptr = fn_utf8(text_obj._obj_ptr, Pointer(to=slen))
        if Int(uptr) != 0:
            var span = Span[UInt8, ImmUnsafeAnyOrigin](unsafe_ptr=uptr, length=slen)
            return Self._encode_ordinary_span(self_ptr, span)
        fn_err_clr()
        var text = String(py=text_obj)
        return Self._encode_ordinary_span(self_ptr, text.as_bytes())

    @staticmethod
    def _encode_span(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        span: Span[UInt8, _],
        allow_special: Bool,
    ) raises -> PythonObject:
        """Encode `span` with special-token handling using shared or local buffers."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")
        var est = len(span) // 3 + 4
        var use_shared = not self_ptr[].in_use
        var failed = False
        var err_msg = String("")

        if use_shared:
            self_ptr[].in_use = True
            self_ptr[].out_buf.clear()
            self_ptr[].out_buf.reserve(est)
            var gil = fn_save()
            try:
                self_ptr[].tok.encode_bytes_into(
                    span, self_ptr[].out_buf, self_ptr[].ctx, allow_special
                )
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)
            if failed:
                self_ptr[].in_use = False
                raise Error(err_msg)
            try:
                var res = ids_to_py_list_cached(
                    self_ptr[].out_buf[:], self_ptr[].pylong_cache
                )
                self_ptr[].in_use = False
                return res^
            except e:
                self_ptr[].in_use = False
                raise e^

        var local_out = List[Int](capacity=est)
        var local_ctx = EncodeContext()
        var gil = fn_save()
        try:
            self_ptr[].tok.encode_bytes_into(
                span, local_out, local_ctx, allow_special
            )
        except e:
            failed = True
            err_msg = String(e)
        fn_restore(gil)
        if failed:
            raise Error(err_msg)
        return ids_to_py_list_cached(local_out[:], self_ptr[].pylong_cache)

    @staticmethod
    def encode(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        """Encode `text_obj` with special-token control (`allow_special_obj`), releasing the GIL; raises on disallowed specials."""
        var allow_special = Bool(py=allow_special_obj)
        var py = Python()
        ref cpy = py.cpython()
        var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
            "PyUnicode_AsUTF8AndSize"
        )
        var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
        var slen = 0
        var uptr = fn_utf8(text_obj._obj_ptr, Pointer(to=slen))
        if Int(uptr) != 0:
            var span = Span[UInt8, ImmUnsafeAnyOrigin](unsafe_ptr=uptr, length=slen)
            return Self._encode_span(self_ptr, span, allow_special)
        fn_err_clr()
        var text = String(py=text_obj)
        return Self._encode_span(self_ptr, text.as_bytes(), allow_special)

    @staticmethod
    def _count_ordinary_span(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], span: Span[UInt8, _]
    ) raises -> PythonObject:
        """Count tokens in `span` ignoring special tokens using shared or local context."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")
        if not self_ptr[].in_use:
            self_ptr[].in_use = True
            var gil = fn_save()
            var cnt = self_ptr[].tok.count_tokens_ordinary_bytes(
                span, self_ptr[].ctx
            )
            fn_restore(gil)
            self_ptr[].in_use = False
            return PythonObject(cnt)

        var local_ctx = EncodeContext()
        var gil = fn_save()
        var cnt = self_ptr[].tok.count_tokens_ordinary_bytes(span, local_ctx)
        fn_restore(gil)
        return PythonObject(cnt)

    @staticmethod
    def count_tokens_ordinary(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], text_obj: PythonObject
    ) raises -> PythonObject:
        """Count tokens in `text_obj` (ignoring special tokens) with the GIL released and no output list allocation."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
            "PyUnicode_AsUTF8AndSize"
        )
        var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
        var slen = 0
        var uptr = fn_utf8(text_obj._obj_ptr, Pointer(to=slen))
        if Int(uptr) != 0:
            var span = Span[UInt8, ImmUnsafeAnyOrigin](unsafe_ptr=uptr, length=slen)
            return Self._count_ordinary_span(self_ptr, span)
        fn_err_clr()
        var text = String(py=text_obj)
        return Self._count_ordinary_span(self_ptr, text.as_bytes())

    @staticmethod
    def _count_span(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        span: Span[UInt8, _],
        allow_special: Bool,
    ) raises -> PythonObject:
        """Count tokens in `span` with special-token checking using shared or local context."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")
        var cnt = 0
        var failed = False
        var err_msg = String("")

        if not self_ptr[].in_use:
            self_ptr[].in_use = True
            var gil = fn_save()
            try:
                cnt = self_ptr[].tok.count_tokens_bytes(
                    span, self_ptr[].ctx, allow_special
                )
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)
            self_ptr[].in_use = False
        else:
            var local_ctx = EncodeContext()
            var gil = fn_save()
            try:
                cnt = self_ptr[].tok.count_tokens_bytes(
                    span, local_ctx, allow_special
                )
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)

        if failed:
            raise Error(err_msg)
        return PythonObject(cnt)

    @staticmethod
    def count_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        """Count tokens in `text_obj` with special-token checking and GIL release; raises on disallowed specials."""
        var allow_special = Bool(py=allow_special_obj)
        var py = Python()
        ref cpy = py.cpython()
        var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
            "PyUnicode_AsUTF8AndSize"
        )
        var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
        var slen = 0
        var uptr = fn_utf8(text_obj._obj_ptr, Pointer(to=slen))
        if Int(uptr) != 0:
            var span = Span[UInt8, ImmUnsafeAnyOrigin](unsafe_ptr=uptr, length=slen)
            return Self._count_span(self_ptr, span, allow_special)
        fn_err_clr()
        var text = String(py=text_obj)
        return Self._count_span(self_ptr, text.as_bytes(), allow_special)

    @staticmethod
    def _offsets_span(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        span: Span[UInt8, _],
        allow_special: Bool,
    ) raises -> PythonObject:
        """Encode `span` with UTF-8 byte offsets using shared or local context."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")
        var offs = List[TokenOffset]()
        var failed = False
        var err_msg = String("")

        if not self_ptr[].in_use:
            self_ptr[].in_use = True
            var gil = fn_save()
            try:
                offs = self_ptr[].tok.encode_bytes_with_offsets(
                    span, self_ptr[].ctx, allow_special
                )
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)
            self_ptr[].in_use = False
        else:
            var local_ctx = EncodeContext()
            var gil = fn_save()
            try:
                offs = self_ptr[].tok.encode_bytes_with_offsets(
                    span, local_ctx, allow_special
                )
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)

        if failed:
            raise Error(err_msg)
        return offsets_to_py_list(offs, self_ptr[].pylong_cache)

    @staticmethod
    def encode_with_offsets(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        """Encode `text_obj` into `(token_id, utf8_byte_start, utf8_byte_end)` tuples with GIL release; raises on disallowed specials."""
        var allow_special = Bool(py=allow_special_obj)
        var py = Python()
        ref cpy = py.cpython()
        var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
            "PyUnicode_AsUTF8AndSize"
        )
        var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
        var slen = 0
        var uptr = fn_utf8(text_obj._obj_ptr, Pointer(to=slen))
        if Int(uptr) != 0:
            var span = Span[UInt8, ImmUnsafeAnyOrigin](unsafe_ptr=uptr, length=slen)
            return Self._offsets_span(self_ptr, span, allow_special)
        fn_err_clr()
        var text = String(py=text_obj)
        return Self._offsets_span(self_ptr, text.as_bytes(), allow_special)

    @staticmethod
    def encode_ordinary_batch(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        texts_obj: PythonObject,
    ) raises -> PythonObject:
        """Encode a sequence of Python strings in parallel with GIL release, ignoring special tokens."""
        var texts = py_strs_to_mojo_list(texts_obj, self_ptr[].list_type)
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")

        var gil = fn_save()
        var batches = self_ptr[].tok.encode_ordinary_batch(texts[:])
        fn_restore(gil)
        return batches_to_py_lists(batches, self_ptr[].pylong_cache)

    @staticmethod
    def encode_batch(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        texts_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        """Encode a sequence of Python strings in parallel with special-token checking and GIL release; raises on disallowed specials."""
        var allow_special = Bool(py=allow_special_obj)
        var texts = py_strs_to_mojo_list(texts_obj, self_ptr[].list_type)
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")

        var batches = List[List[Int]]()
        var failed = False
        var err_msg = String("")
        var gil = fn_save()
        try:
            batches = self_ptr[].tok.encode_batch(texts[:], allow_special)
        except e:
            failed = True
            err_msg = String(e)
        fn_restore(gil)
        if failed:
            raise Error(err_msg)
        return batches_to_py_lists(batches, self_ptr[].pylong_cache)

    @staticmethod
    def decode(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], tokens_obj: PythonObject
    ) raises -> PythonObject:
        """Decode a Python sequence of token IDs into a UTF-8 Python `str` (lossy on invalid UTF-8); raises on unknown IDs."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")

        var use_shared = not self_ptr[].in_use
        var text = String("")
        var failed = False
        var err_msg = String("")

        if use_shared:
            self_ptr[].in_use = True
            try:
                py_seq_to_ids_fast(
                    tokens_obj,
                    self_ptr[].list_type,
                    self_ptr[].tuple_type,
                    self_ptr[].ids_buf,
                )
            except e:
                self_ptr[].in_use = False
                raise e^
            var gil = fn_save()
            try:
                text = self_ptr[].tok.decode(self_ptr[].ids_buf[:])
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)
            self_ptr[].in_use = False
        else:
            var local_ids = List[Int]()
            py_seq_to_ids_fast(
                tokens_obj, self_ptr[].list_type, self_ptr[].tuple_type, local_ids
            )
            var gil = fn_save()
            try:
                text = self_ptr[].tok.decode(local_ids[:])
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)

        if failed:
            raise Error(err_msg)
        return str_to_py_str(text)

    @staticmethod
    def decode_bytes(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], tokens_obj: PythonObject
    ) raises -> PythonObject:
        """Decode a Python sequence of token IDs into raw Python `bytes` without UTF-8 validation; raises on unknown IDs."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")

        var use_shared = not self_ptr[].in_use
        var raw = List[UInt8]()
        var failed = False
        var err_msg = String("")

        if use_shared:
            self_ptr[].in_use = True
            try:
                py_seq_to_ids_fast(
                    tokens_obj,
                    self_ptr[].list_type,
                    self_ptr[].tuple_type,
                    self_ptr[].ids_buf,
                )
            except e:
                self_ptr[].in_use = False
                raise e^
            var gil = fn_save()
            try:
                raw = self_ptr[].tok.decode_bytes(self_ptr[].ids_buf[:])
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)
            self_ptr[].in_use = False
        else:
            var local_ids = List[Int]()
            py_seq_to_ids_fast(
                tokens_obj, self_ptr[].list_type, self_ptr[].tuple_type, local_ids
            )
            var gil = fn_save()
            try:
                raw = self_ptr[].tok.decode_bytes(local_ids[:])
            except e:
                failed = True
                err_msg = String(e)
            fn_restore(gil)

        if failed:
            raise Error(err_msg)
        return bytes_to_py_bytes(raw[:])

    @staticmethod
    def decode_batch(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], batches_obj: PythonObject
    ) raises -> PythonObject:
        """Decode a sequence of token ID sequences in parallel across CPU cores with GIL release; raises on unknown IDs."""
        var py = Python()
        ref cpy = py.cpython()
        var fn_save = cpy.lib.get_function[Pointer[NoneType, MutUnsafeAnyOrigin]](
            "PyEval_SaveThread"
        )
        var fn_restore = cpy.lib.get_function[NoneType]("PyEval_RestoreThread")

        var batches = py_batches_to_mojo_lists(
            batches_obj, self_ptr[].list_type, self_ptr[].tuple_type
        )
        var texts = List[String]()
        var failed = False
        var err_msg = String("")
        var gil = fn_save()
        try:
            texts = self_ptr[].tok.decode_batch(batches[:])
        except e:
            failed = True
            err_msg = String(e)
        fn_restore(gil)
        if failed:
            raise Error(err_msg)
        return strings_to_py_list(texts)

    @staticmethod
    def token_bytes(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], id_obj: PythonObject
    ) raises -> PythonObject:
        """Return raw `bytes` for a single base or special token ID (`id_obj`); raises `Error` if negative or unknown."""
        var tid = Int(py=id_obj)
        if self_ptr[].tok.vocab.has_id(tid):
            return bytes_to_py_bytes(self_ptr[].tok.vocab.token_bytes(tid))
        if tid in self_ptr[].tok.special_id_to_idx:
            var s_idx = self_ptr[].tok.special_id_to_idx[tid]
            return bytes_to_py_bytes(
                self_ptr[].tok.special_tokens[s_idx].text.as_bytes()
            )
        raise Error("Unknown token ID: " + String(tid))
