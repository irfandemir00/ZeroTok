# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""CPython FFI marshaling helpers for the `_zerotok` Python extension module."""

from std.memory import Pointer
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr

from zerotok import PreTokenizerMode, TokenOffset

comptime PYLONG_CACHE_SIZE = 8192


def parse_pretokenizer_mode(mode_str: String) raises -> Int:
    """Parse a Python pre-tokenizer mode name into a `PreTokenizerMode` constant.

    Args:
        mode_str: Mode name (`cl100k`, `cl100k_base`, `llama3`, `o200k`, `o200k_base`,
            `gpt2`, `r50k_base`, `p50k_base`, `qwen2`, `none`, or `auto`).

    Returns:
        `PreTokenizerMode` integer constant, or `-1` for `"auto"`.

    Raises:
        Error: If `mode_str` is not a recognized mode identifier.
    """
    if mode_str == "cl100k" or mode_str == "cl100k_base" or mode_str == "llama3":
        return PreTokenizerMode.CL100K
    if mode_str == "o200k" or mode_str == "o200k_base":
        return PreTokenizerMode.O200K
    if mode_str == "gpt2" or mode_str == "r50k_base" or mode_str == "p50k_base":
        return PreTokenizerMode.GPT2
    if mode_str == "qwen2":
        return PreTokenizerMode.QWEN2
    if mode_str == "none":
        return PreTokenizerMode.NONE
    if mode_str == "auto":
        return -1
    raise Error("Unknown pretokenizer mode: " + mode_str)


@always_inline
def _pylong_from_id(
    tid: Int, cache_ptr: PyObjectPtr
) raises -> PyObjectPtr:
    """Return a new owned `PyLong` reference for `tid`, using `cache_ptr` when in range."""
    var py = Python()
    ref cpy = py.cpython()
    if tid >= 0 and tid < PYLONG_CACHE_SIZE:
        var item = cpy.PyList_GetItem(cache_ptr, tid)
        cpy.Py_IncRef(item)
        return item
    var obj = cpy.PyLong_FromSsize_t(tid)
    if Int(obj) == 0:
        raise Error("Failed to allocate Python int object")
    return obj


@always_inline
def ids_to_py_list_cached(
    ids: Span[Int, _], pylong_cache: PythonObject
) raises -> PythonObject:
    """Convert a Mojo token ID span into a Python `list[int]` using cached small `PyLong`s.

    Cleans up partially constructed Python list references on allocation failure.
    """
    var py = Python()
    ref cpy = py.cpython()
    var n = len(ids)
    var lst = cpy.PyList_New(n)
    if Int(lst) == 0:
        raise Error("Failed to allocate Python list")
    var cache_ptr = pylong_cache._obj_ptr
    for i in range(n):
        try:
            var item = _pylong_from_id(ids[i], cache_ptr)
            _ = cpy.PyList_SetItem(lst, i, item)
        except e:
            cpy.Py_DecRef(lst)
            raise e^
    return PythonObject(from_owned=lst)


def batches_to_py_lists(
    batches: List[List[Int]], pylong_cache: PythonObject
) raises -> PythonObject:
    """Convert a batch of Mojo token ID lists into a Python `list[list[int]]`.

    Uses `pylong_cache` for small token IDs and decrements partially built Python
    list references before re-raising on allocation failure.
    """
    var py = Python()
    ref cpy = py.cpython()
    var n = len(batches)
    var out_list = cpy.PyList_New(n)
    if Int(out_list) == 0:
        raise Error("Failed to allocate Python outer batch list")
    var cache_ptr = pylong_cache._obj_ptr
    for i in range(n):
        var sub_len = len(batches[i])
        var sub = cpy.PyList_New(sub_len)
        if Int(sub) == 0:
            cpy.Py_DecRef(out_list)
            raise Error("Failed to allocate Python inner batch list")
        for j in range(sub_len):
            try:
                var item = _pylong_from_id(batches[i][j], cache_ptr)
                _ = cpy.PyList_SetItem(sub, j, item)
            except e:
                cpy.Py_DecRef(sub)
                cpy.Py_DecRef(out_list)
                raise e^
        _ = cpy.PyList_SetItem(out_list, i, sub)
    return PythonObject(from_owned=out_list)


def offsets_to_py_list(
    offs: List[TokenOffset], pylong_cache: PythonObject
) raises -> PythonObject:
    """Convert Mojo `TokenOffset` items into a Python `list[tuple[int, int, int]]`.

    Uses `pylong_cache` for token IDs and cleans up partially constructed tuple and
    list references if any CPython allocation fails.
    """
    var py = Python()
    ref cpy = py.cpython()
    var n = len(offs)
    var lst = cpy.PyList_New(n)
    if Int(lst) == 0:
        raise Error("Failed to allocate Python offsets list")
    var cache_ptr = pylong_cache._obj_ptr
    for i in range(n):
        var o = offs[i]
        var tup = cpy.PyTuple_New(3)
        if Int(tup) == 0:
            cpy.Py_DecRef(lst)
            raise Error("Failed to allocate Python offset tuple")
        try:
            var id_obj = _pylong_from_id(o.id, cache_ptr)
            _ = cpy.PyTuple_SetItem(tup, 0, id_obj)
            var start_obj = cpy.PyLong_FromSsize_t(o.start)
            if Int(start_obj) == 0:
                raise Error("Failed to allocate Python int for offset start")
            _ = cpy.PyTuple_SetItem(tup, 1, start_obj)
            var end_obj = cpy.PyLong_FromSsize_t(o.end)
            if Int(end_obj) == 0:
                raise Error("Failed to allocate Python int for offset end")
            _ = cpy.PyTuple_SetItem(tup, 2, end_obj)
        except e:
            cpy.Py_DecRef(tup)
            cpy.Py_DecRef(lst)
            raise e^
        _ = cpy.PyList_SetItem(lst, i, tup)
    return PythonObject(from_owned=lst)


def strings_to_py_list(texts: List[String]) raises -> PythonObject:
    """Convert a list of Mojo UTF-8 strings into an owned Python `list[str]`.

    Decrements the outer list and raises an `Error` if any Python `str` or list
    allocation fails.
    """
    var py = Python()
    ref cpy = py.cpython()
    var n = len(texts)
    var out_list = cpy.PyList_New(n)
    if Int(out_list) == 0:
        raise Error("Failed to allocate Python string list")
    var fn_str = cpy.lib.get_function[PyObjectPtr]("PyUnicode_FromStringAndSize")
    for i in range(n):
        var bs = texts[i].as_bytes()
        var py_s = fn_str(bs.unsafe_ptr(), len(bs))
        if Int(py_s) == 0:
            cpy.Py_DecRef(out_list)
            raise Error("Failed to allocate Python str object in batch")
        _ = cpy.PyList_SetItem(out_list, i, py_s)
    return PythonObject(from_owned=out_list)


@always_inline
def bytes_to_py_bytes(data: Span[UInt8, _]) raises -> PythonObject:
    """Create an owned Python `bytes` object directly from a Mojo byte span, or raise on OOM."""
    var py = Python()
    ref cpy = py.cpython()
    var fn_bytes = cpy.lib.get_function[PyObjectPtr]("PyBytes_FromStringAndSize")
    var obj = fn_bytes(data.unsafe_ptr(), len(data))
    if Int(obj) == 0:
        raise Error("Failed to allocate Python bytes object")
    return PythonObject(from_owned=obj)


@always_inline
def str_to_py_str(text: String) raises -> PythonObject:
    """Create an owned Python `str` object from a valid UTF-8 Mojo `String`, or raise on OOM."""
    var py = Python()
    ref cpy = py.cpython()
    var bs = text.as_bytes()
    var fn_str = cpy.lib.get_function[PyObjectPtr]("PyUnicode_FromStringAndSize")
    var obj = fn_str(bs.unsafe_ptr(), len(bs))
    if Int(obj) == 0:
        raise Error("Failed to allocate Python str object")
    return PythonObject(from_owned=obj)


def py_seq_to_ids_ptr(
    seq_ptr: PyObjectPtr,
    list_type: PythonObject,
    tuple_type: PythonObject,
    mut out: List[Int],
) raises:
    """Populate `out` with integer token IDs from a borrowed CPython sequence pointer.

    Uses direct CPython list/tuple item access when `seq_ptr` is an exact `list` or
    `tuple`, falling back to generic `PythonObject` indexing otherwise.

    Raises:
        Error: If sequence length cannot be queried or any element is not an integer.
    """
    out.clear()
    var py = Python()
    ref cpy = py.cpython()
    var fn_isinstance = cpy.lib.get_function[Int32]("PyObject_IsInstance")
    var fn_err_occ = cpy.lib.get_function[PyObjectPtr]("PyErr_Occurred")
    var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")

    if fn_isinstance(seq_ptr, list_type._obj_ptr) == 1:
        var n = cpy.PyObject_Length(seq_ptr)
        if n < 0:
            fn_err_clr()
            raise Error("Failed to read Python list length")
        out.reserve(n)
        for i in range(n):
            var item = cpy.PyList_GetItem(seq_ptr, i)
            var v = cpy.PyLong_AsSsize_t(item)
            if v == -1 and Int(fn_err_occ()) != 0:
                fn_err_clr()
                raise Error("Expected integer token ID in list")
            out.append(v)
        return

    if fn_isinstance(seq_ptr, tuple_type._obj_ptr) == 1:
        var fn_tup_get = cpy.lib.get_function[PyObjectPtr]("PyTuple_GetItem")
        var n = cpy.PyObject_Length(seq_ptr)
        if n < 0:
            fn_err_clr()
            raise Error("Failed to read Python tuple length")
        out.reserve(n)
        for i in range(n):
            var item = fn_tup_get(seq_ptr, i)
            var v = cpy.PyLong_AsSsize_t(item)
            if v == -1 and Int(fn_err_occ()) != 0:
                fn_err_clr()
                raise Error("Expected integer token ID in tuple")
            out.append(v)
        return

    cpy.Py_IncRef(seq_ptr)
    var obj = PythonObject(from_owned=seq_ptr)
    var n = len(obj)
    out.reserve(n)
    for i in range(n):
        out.append(Int(py=obj[i]))


def py_seq_to_ids_fast(
    seq_obj: PythonObject,
    list_type: PythonObject,
    tuple_type: PythonObject,
    mut out: List[Int],
) raises:
    """Populate `out` with integer token IDs from `seq_obj` (clearing `out` first).

    Delegates to `py_seq_to_ids_ptr` using direct CPython indexing for `list`/`tuple`.
    Raises an `Error` if length query fails or any item is not an integer.
    """
    py_seq_to_ids_ptr(seq_obj._obj_ptr, list_type, tuple_type, out)


def py_strs_to_mojo_list(
    texts_obj: PythonObject, list_type: PythonObject
) raises -> List[String]:
    """Convert a Python sequence of `str` objects into an owned `List[String]`.

    Uses `PyUnicode_AsUTF8AndSize` fast paths when `texts_obj` is an exact `list`,
    falling back to `String(py=...)` otherwise. Raises an `Error` on non-string items.
    """
    var py = Python()
    ref cpy = py.cpython()
    var fn_isinstance = cpy.lib.get_function[Int32]("PyObject_IsInstance")
    var fn_utf8 = cpy.lib.get_function[Pointer[UInt8, ImmUnsafeAnyOrigin]](
        "PyUnicode_AsUTF8AndSize"
    )
    var fn_err_clr = cpy.lib.get_function[NoneType]("PyErr_Clear")
    var n = len(texts_obj)
    var texts = List[String](capacity=n)

    if fn_isinstance(texts_obj._obj_ptr, list_type._obj_ptr) == 1:
        var lst_ptr = texts_obj._obj_ptr
        for i in range(n):
            var item_ptr = cpy.PyList_GetItem(lst_ptr, i)
            var slen = 0
            var uptr = fn_utf8(item_ptr, Pointer(to=slen))
            if Int(uptr) != 0:
                texts.append(
                    String(
                        unsafe_from_utf8=Span[UInt8, ImmUnsafeAnyOrigin](
                            unsafe_ptr=uptr, length=slen
                        )
                    )
                )
            else:
                fn_err_clr()
                texts.append(String(py=texts_obj[i]))
        return texts^

    for i in range(n):
        texts.append(String(py=texts_obj[i]))
    return texts^


def py_batches_to_mojo_lists(
    batches_obj: PythonObject,
    list_type: PythonObject,
    tuple_type: PythonObject,
) raises -> List[List[Int]]:
    """Convert a Python sequence of integer sequences into `List[List[Int]]`.

    Uses fast CPython `list`/`tuple` extraction when possible and raises an `Error`
    if any nested sequence or element has an invalid type.
    """
    var py = Python()
    ref cpy = py.cpython()
    var fn_isinstance = cpy.lib.get_function[Int32]("PyObject_IsInstance")
    var n = len(batches_obj)
    var batches = List[List[Int]](capacity=n)
    if fn_isinstance(batches_obj._obj_ptr, list_type._obj_ptr) == 1:
        var lst_ptr = batches_obj._obj_ptr
        for i in range(n):
            var sub = List[Int]()
            py_seq_to_ids_ptr(
                cpy.PyList_GetItem(lst_ptr, i),
                list_type,
                tuple_type,
                sub,
            )
            batches.append(sub^)
    else:
        for i in range(n):
            var sub = List[Int]()
            py_seq_to_ids_fast(
                batches_obj[i],
                list_type,
                tuple_type,
                sub,
            )
            batches.append(sub^)
    return batches^
