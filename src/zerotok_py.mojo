"""Native Mojo-backed CPython extension module (`_zerotok`) for ZeroTok."""

from std.memory import Pointer
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from zerotok import (
    EncodeContext,
    PreTokenizerMode,
    StreamingDecoder,
    Tokenizer,
    encoding_name_for_model,
)


def _parse_pretokenizer_mode(mode_str: String) raises -> Int:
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


def _ids_to_py_list(ids: Span[Int, _]) raises -> PythonObject:
    var py = Python()
    ref cpy = py.cpython()
    var n = len(ids)
    var lst = cpy.PyList_New(n)
    for i in range(n):
        var item = cpy.PyLong_FromSsize_t(ids[i])
        _ = cpy.PyList_SetItem(lst, i, item)
    return PythonObject(from_owned=lst)


def _py_seq_to_ids(seq_obj: PythonObject, mut out: List[Int]) raises:
    out.clear()
    var n = len(seq_obj)
    out.reserve(n)
    for i in range(n):
        out.append(Int(py=seq_obj[i]))


def _bytes_to_py_bytes(data: Span[UInt8, _]) raises -> PythonObject:
    var py = Python()
    ref cpy = py.cpython()
    var n = len(data)
    var lst = cpy.PyList_New(n)
    for i in range(n):
        _ = cpy.PyList_SetItem(lst, i, cpy.PyLong_FromSsize_t(Int(data[i])))
    var list_obj = PythonObject(from_owned=lst)
    var builtins = Python.import_module("builtins")
    return builtins.bytes(list_obj)


struct PyTokenizer(Movable, Writable):
    """Python-exposed wrapper around Mojo `Tokenizer` + reusable `EncodeContext`."""

    var tok: Tokenizer
    var ctx: EncodeContext

    def __init__(out self, var tok: Tokenizer):
        self.tok = tok^
        self.ctx = EncodeContext()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("<zerotok.PyTokenizer vocab_size=", self.tok.vocab_size(), ">")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        var kind = String(py=args[0])
        if kind == "tiktoken_file":
            var path = String(py=args[1])
            var mode = _parse_pretokenizer_mode(String(py=args[2]))
            self = Self(Tokenizer.from_tiktoken_file(path, mode))
        elif kind == "hf_json":
            var path = String(py=args[1])
            var mode = _parse_pretokenizer_mode(String(py=args[2]))
            self = Self(Tokenizer.from_hf_json(path, mode))
        elif kind == "pretrained":
            var name = String(py=args[1])
            var cache_dir = String(py=args[2])
            var auto_dl = Bool(py=args[3])
            self = Self(Tokenizer.from_pretrained(name, cache_dir, auto_dl))
        elif kind == "for_model":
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
        return PythonObject(self_ptr[].tok.vocab_size())

    @staticmethod
    def add_special_token(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        id_obj: PythonObject,
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        var tid = Int(py=id_obj)
        self_ptr[].tok.add_special_token(text, tid)
        return Python.none()

    @staticmethod
    def add_cl100k_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        self_ptr[].tok.add_cl100k_special_tokens()
        return Python.none()

    @staticmethod
    def add_o200k_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        self_ptr[].tok.add_o200k_special_tokens()
        return Python.none()

    @staticmethod
    def add_gpt2_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        self_ptr[].tok.add_gpt2_special_tokens()
        return Python.none()

    @staticmethod
    def add_llama3_special_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        self_ptr[].tok.add_llama3_special_tokens()
        return Python.none()

    @staticmethod
    def encode_ordinary(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], text_obj: PythonObject
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self_ptr[].tok.encode_ordinary_into(text, out, self_ptr[].ctx)
        return _ids_to_py_list(out[:])

    @staticmethod
    def encode(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        var allow_special = Bool(py=allow_special_obj)
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self_ptr[].tok.encode_into(
            text, out, self_ptr[].ctx, allow_special
        )
        return _ids_to_py_list(out[:])

    @staticmethod
    def count_tokens_ordinary(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], text_obj: PythonObject
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        return PythonObject(
            self_ptr[].tok.count_tokens_ordinary(text, self_ptr[].ctx)
        )

    @staticmethod
    def count_tokens(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        var allow_special = Bool(py=allow_special_obj)
        return PythonObject(
            self_ptr[].tok.count_tokens(
                text, self_ptr[].ctx, allow_special
            )
        )

    @staticmethod
    def encode_with_offsets(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        text_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        var text = String(py=text_obj)
        var allow_special = Bool(py=allow_special_obj)
        var offs = self_ptr[].tok.encode_with_offsets(
            text, self_ptr[].ctx, allow_special
        )
        var py = Python()
        ref cpy = py.cpython()
        var n = len(offs)
        var lst = cpy.PyList_New(n)
        for i in range(n):
            var o = offs[i]
            var tup = cpy.PyTuple_New(3)
            _ = cpy.PyTuple_SetItem(tup, 0, cpy.PyLong_FromSsize_t(o.id))
            _ = cpy.PyTuple_SetItem(tup, 1, cpy.PyLong_FromSsize_t(o.start))
            _ = cpy.PyTuple_SetItem(tup, 2, cpy.PyLong_FromSsize_t(o.end))
            _ = cpy.PyList_SetItem(lst, i, tup)
        return PythonObject(from_owned=lst)

    @staticmethod
    def encode_batch(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        texts_obj: PythonObject,
        allow_special_obj: PythonObject,
    ) raises -> PythonObject:
        var allow_special = Bool(py=allow_special_obj)
        var n = len(texts_obj)
        var texts = List[String](capacity=n)
        for i in range(n):
            texts.append(String(py=texts_obj[i]))
        var batches = self_ptr[].tok.encode_batch(texts[:], allow_special)
        var py = Python()
        ref cpy = py.cpython()
        var out_list = cpy.PyList_New(n)
        for i in range(n):
            var sub_len = len(batches[i])
            var sub = cpy.PyList_New(sub_len)
            for j in range(sub_len):
                _ = cpy.PyList_SetItem(
                    sub, j, cpy.PyLong_FromSsize_t(batches[i][j])
                )
            _ = cpy.PyList_SetItem(out_list, i, sub)
        return PythonObject(from_owned=out_list)

    @staticmethod
    def decode(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], tokens_obj: PythonObject
    ) raises -> PythonObject:
        var ids = List[Int]()
        _py_seq_to_ids(tokens_obj, ids)
        var text = self_ptr[].tok.decode(ids[:])
        return PythonObject(text)

    @staticmethod
    def decode_bytes(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], tokens_obj: PythonObject
    ) raises -> PythonObject:
        var ids = List[Int]()
        _py_seq_to_ids(tokens_obj, ids)
        var raw = self_ptr[].tok.decode_bytes(ids[:])
        return _bytes_to_py_bytes(raw[:])

    @staticmethod
    def decode_batch(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], batches_obj: PythonObject
    ) raises -> PythonObject:
        var n = len(batches_obj)
        var batches = List[List[Int]](capacity=n)
        for i in range(n):
            var sub = List[Int]()
            _py_seq_to_ids(batches_obj[i], sub)
            batches.append(sub^)
        var texts = self_ptr[].tok.decode_batch(batches[:])
        var out_list = Python.list()
        for i in range(n):
            out_list.append(PythonObject(texts[i]))
        return out_list^

    @staticmethod
    def token_bytes(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin], id_obj: PythonObject
    ) raises -> PythonObject:
        var tid = Int(py=id_obj)
        if self_ptr[].tok.vocab.has_id(tid):
            return _bytes_to_py_bytes(self_ptr[].tok.vocab.token_bytes(tid))
        if tid in self_ptr[].tok.special_id_to_idx:
            var s_idx = self_ptr[].tok.special_id_to_idx[tid]
            return _bytes_to_py_bytes(
                self_ptr[].tok.special_tokens[s_idx].text.as_bytes()
            )
        raise Error("Unknown token ID: " + String(tid))


struct PyStreamingDecoder(Movable, Writable):
    """Python-exposed wrapper around Mojo `StreamingDecoder`."""

    var dec: StreamingDecoder

    def __init__(out self):
        self.dec = StreamingDecoder()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("<zerotok.PyStreamingDecoder pending=", len(self.dec.pending), ">")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    @staticmethod
    def py_init(
        out self: Self, args: PythonObject, kwargs: PythonObject
    ) raises:
        self = Self()

    @staticmethod
    def push_token(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        tok_obj: PythonObject,
        id_obj: PythonObject,
    ) raises -> PythonObject:
        var tok_ptr = tok_obj.downcast_value_ptr[PyTokenizer]()
        var tid = Int(py=id_obj)
        return PythonObject(self_ptr[].dec.push(tok_ptr[].tok, tid))

    @staticmethod
    def push_many(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin],
        tok_obj: PythonObject,
        ids_obj: PythonObject,
    ) raises -> PythonObject:
        var tok_ptr = tok_obj.downcast_value_ptr[PyTokenizer]()
        var ids = List[Int]()
        _py_seq_to_ids(ids_obj, ids)
        return PythonObject(self_ptr[].dec.push_many(tok_ptr[].tok, ids[:]))

    @staticmethod
    def flush(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        return PythonObject(self_ptr[].dec.flush())

    @staticmethod
    def reset(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        self_ptr[].dec.reset()
        return Python.none()

    @staticmethod
    def has_pending(
        self_ptr: Pointer[Self, MutUnsafeAnyOrigin]
    ) raises -> PythonObject:
        return PythonObject(self_ptr[].dec.has_pending())


def py_encoding_name_for_model(model_obj: PythonObject) raises -> PythonObject:
    var model = String(py=model_obj)
    return PythonObject(encoding_name_for_model(model))


@export
def PyInit__zerotok() abi("C") -> PythonObject:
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
