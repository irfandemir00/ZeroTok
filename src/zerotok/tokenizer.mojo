"""High-level pure Mojo BPE Tokenizer with special tokens, buffer reuse, and multi-core batch encoding."""

from max.algorithm import parallelize
from std.collections import Dict, List
from std.memory import unsafe_memcpy

from .bpe import (
    CHUNK_CACHE_MASK,
    CHUNK_CACHE_MAX_BYTES,
    BpeScratch,
    bpe_encode_chunk_no_direct,
)
from .hf_json import (
    HfAddedToken,
    parse_hf_tokenizer_file_parts,
    parse_hf_tokenizer_parts,
)
from .pretokenizer import ChunkSpan, PreTokenizerMode, pretokenize_into
from .registry import encoding_name_for_model, resolve_encoding_path
from .vocab import (
    Vocab,
    bytes_equal_simd,
    find_byte_simd,
    hash_bytes,
    load_tiktoken_bytes,
    load_tiktoken_file,
)


@fieldwise_init
struct SpecialTokenEntry(Copyable, Movable):
    """Registered special token string and its assigned token ID."""

    var text: String
    var id: Int


@fieldwise_init
struct TokenOffset(Copyable, ImplicitlyCopyable, Movable):
    """Token ID with its UTF-8 byte span `[start, end)` in the original input."""

    var id: Int
    var start: Int
    var end: Int


struct EncodeContext(Movable):
    """Reusable per-thread buffers (`chunks`, `BpeScratch`, temp tokens) for zero-alloc encoding."""

    var chunks: List[ChunkSpan]
    var scratch: BpeScratch
    var tmp_tokens: List[Int]

    def __init__(out self, chunk_capacity: Int = 256):
        self.chunks = List[ChunkSpan](capacity=chunk_capacity)
        self.scratch = BpeScratch()
        self.tmp_tokens = List[Int](capacity=64)


struct Tokenizer(Movable):
    """Zero-copy, pure Mojo BPE tokenizer compatible with `.tiktoken` vocabularies."""

    var vocab: Vocab
    var special_tokens: List[SpecialTokenEntry]
    var special_id_to_idx: Dict[Int, Int]
    var pretokenizer_mode: Int
    var _common_special_first_byte: Int

    def __init__(
        out self,
        var vocab: Vocab,
        pretokenizer_mode: Int = PreTokenizerMode.CL100K,
    ):
        self.vocab = vocab^
        self.special_tokens = List[SpecialTokenEntry]()
        self.special_id_to_idx = Dict[Int, Int]()
        self.pretokenizer_mode = pretokenizer_mode
        self._common_special_first_byte = -1

    @staticmethod
    def from_tiktoken_file(
        path: StringSpan,
        pretokenizer_mode: Int = PreTokenizerMode.CL100K,
    ) raises -> Tokenizer:
        """Load a `.tiktoken` file from disk and construct a Tokenizer."""
        var v = load_tiktoken_file(path)
        return Tokenizer(v^, pretokenizer_mode)

    @staticmethod
    def from_tiktoken_bytes(
        data: Span[UInt8, _],
        pretokenizer_mode: Int = PreTokenizerMode.CL100K,
    ) raises -> Tokenizer:
        """Parse an in-memory `.tiktoken` byte span and construct a Tokenizer."""
        var v = load_tiktoken_bytes(data)
        return Tokenizer(v^, pretokenizer_mode)

    @staticmethod
    def _build_from_hf_parts(
        var vocab: Vocab,
        mode: Int,
        added: List[HfAddedToken],
    ) raises -> Tokenizer:
        var tok = Tokenizer(vocab^, mode)
        for i in range(len(added)):
            var entry = added[i].copy()
            if (
                not tok.vocab.has_id(entry.id)
                and entry.id not in tok.special_id_to_idx
            ):
                tok.add_special_token(entry.text, entry.id)
        return tok^

    @staticmethod
    def from_hf_json_bytes(
        data: Span[UInt8, _], pretokenizer_mode: Int = -1
    ) raises -> Tokenizer:
        """Load a HuggingFace `tokenizer.json` UTF-8 buffer into a Tokenizer."""
        var added = List[HfAddedToken]()
        var mode = PreTokenizerMode.GPT2
        var vocab = parse_hf_tokenizer_parts(
            data, added, mode, pretokenizer_mode
        )
        return Tokenizer._build_from_hf_parts(vocab^, mode, added)

    @staticmethod
    def from_hf_json(
        path: StringSpan, pretokenizer_mode: Int = -1
    ) raises -> Tokenizer:
        """Load a HuggingFace `tokenizer.json` file from disk into a Tokenizer."""
        var added = List[HfAddedToken]()
        var mode = PreTokenizerMode.GPT2
        var vocab = parse_hf_tokenizer_file_parts(
            path, added, mode, pretokenizer_mode
        )
        return Tokenizer._build_from_hf_parts(vocab^, mode, added)

    @staticmethod
    def from_pretrained(
        name: StringSpan,
        cache_dir: StringSpan = "",
        auto_download: Bool = True,
    ) raises -> Tokenizer:
        """Load a pretrained OpenAI encoding (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`)."""
        var resolved = resolve_encoding_path(name, cache_dir, auto_download)
        var tok = Tokenizer.from_tiktoken_file(resolved[0], resolved[1])
        var n = String(name)
        if n == "cl100k_base":
            tok.add_cl100k_special_tokens()
        elif n == "o200k_base":
            tok.add_o200k_special_tokens()
        elif n == "r50k_base" or n == "p50k_base":
            tok.add_gpt2_special_tokens()
        elif n == "p50k_edit":
            tok.add_p50k_edit_special_tokens()
        return tok^

    @staticmethod
    def for_model(
        model: StringSpan,
        cache_dir: StringSpan = "",
        auto_download: Bool = True,
    ) raises -> Tokenizer:
        """Resolve `model` (e.g. `gpt-4o`, `gpt-4`) to its encoding and load a Tokenizer."""
        var enc_name = encoding_name_for_model(model)
        return Tokenizer.from_pretrained(enc_name, cache_dir, auto_download)

    def vocab_size(self) -> Int:
        """Total number of base + special tokens."""
        return len(self.vocab) + len(self.special_tokens)

    def _rebuild_special_index(mut self):
        # Insertion sort descending by UTF-8 byte length for longest-first matching.
        var n = len(self.special_tokens)
        for i in range(1, n):
            var key = self.special_tokens[i].copy()
            var key_len = len(key.text.as_bytes())
            var j = i - 1
            while j >= 0 and len(self.special_tokens[j].text.as_bytes()) < key_len:
                self.special_tokens[j + 1] = self.special_tokens[j].copy()
                j -= 1
            self.special_tokens[j + 1] = key^

        self.special_id_to_idx.clear()
        if n == 0:
            self._common_special_first_byte = -1
            return

        var common = Int(self.special_tokens[0].text.as_bytes()[0])
        for i in range(n):
            self.special_id_to_idx[self.special_tokens[i].id] = i
            if Int(self.special_tokens[i].text.as_bytes()[0]) != common:
                common = -1
        self._common_special_first_byte = common

    def add_special_token(
        mut self, token: StringSpan, token_id: Int
    ) raises:
        """Register a special token string and its unique token ID."""
        if len(token.as_bytes()) == 0:
            raise Error("Special token cannot be empty")
        if token_id < 0:
            raise Error(
                "Special token ID must be non-negative, got "
                + String(token_id)
            )
        if self.vocab.has_id(token_id) or token_id in self.special_id_to_idx:
            raise Error("Duplicate token ID for special token: " + String(token_id))

        var tok_str = String(token)
        for i in range(len(self.special_tokens)):
            if self.special_tokens[i].text == tok_str:
                raise Error("Duplicate special token text: " + tok_str)

        self.special_tokens.append(SpecialTokenEntry(tok_str^, token_id))
        self._rebuild_special_index()

    def add_cl100k_special_tokens(mut self) raises:
        """Register standard OpenAI `cl100k_base` special tokens."""
        self.add_special_token("<|endoftext|>", 100257)
        self.add_special_token("<|fim_prefix|>", 100258)
        self.add_special_token("<|fim_middle|>", 100259)
        self.add_special_token("<|fim_suffix|>", 100260)
        self.add_special_token("<|endofprompt|>", 100276)

    def add_o200k_special_tokens(mut self) raises:
        """Register standard OpenAI `o200k_base` special tokens."""
        self.add_special_token("<|endoftext|>", 199999)
        self.add_special_token("<|endofprompt|>", 200018)

    def add_gpt2_special_tokens(mut self) raises:
        """Register standard GPT-2 / `r50k_base` / `p50k_base` special tokens."""
        self.add_special_token("<|endoftext|>", 50256)

    def add_p50k_edit_special_tokens(mut self) raises:
        """Register standard OpenAI `p50k_edit` special tokens."""
        self.add_special_token("<|endoftext|>", 50256)
        self.add_special_token("<|fim_prefix|>", 50281)
        self.add_special_token("<|fim_middle|>", 50282)
        self.add_special_token("<|fim_suffix|>", 50283)

    def add_llama3_special_tokens(mut self) raises:
        """Register standard Meta Llama 3 special tokens."""
        self.add_special_token("<|begin_of_text|>", 128000)
        self.add_special_token("<|end_of_text|>", 128001)
        self.add_special_token("<|finetune_right_pad_id|>", 128004)
        self.add_special_token("<|start_header_id|>", 128006)
        self.add_special_token("<|end_header_id|>", 128007)
        self.add_special_token("<|eom_id|>", 128008)
        self.add_special_token("<|eot_id|>", 128009)
        self.add_special_token("<|python_tag|>", 128010)

    def _encode_ordinary_bytes_into(
        self,
        data: Span[UInt8, _],
        mut out: List[Int],
        mut chunks: List[ChunkSpan],
        mut scratch: BpeScratch,
    ):
        if len(data) == 0:
            return
        pretokenize_into(data, self.pretokenizer_mode, chunks)
        scratch.reset_chunk_cache()
        var gen = scratch.cache_generation

        for i in range(len(chunks)):
            var c = chunks[i]
            var chunk = data[c.start : c.end]
            var chunk_len = c.end - c.start

            # 1. Fast path: single-token chunk in vocab (for rank==id vocabs)
            if not self.vocab.has_explicit_merges:
                var direct = self.vocab.lookup(chunk)
                if direct >= 0:
                    out.append(direct)
                    continue

            # 2. Direct-mapped multi-token chunk cache (avoids repeated BPE merges)
            if chunk_len <= CHUNK_CACHE_MAX_BYTES:
                var h = hash_bytes(chunk)
                var slot = Int(h) & CHUNK_CACHE_MASK
                if (
                    scratch.cache_gen[slot] == gen
                    and scratch.cache_hash[slot] == h
                    and scratch.cache_src_len[slot] == chunk_len
                ):
                    var s_start = scratch.cache_src_start[slot]
                    if bytes_equal_simd(
                        data[s_start : s_start + chunk_len], chunk
                    ):
                        var t_off = scratch.cache_tok_off[slot]
                        var t_len = scratch.cache_tok_len[slot]
                        for k in range(t_len):
                            out.append(scratch.cache_tokens[t_off + k])
                        continue

                var out_before = len(out)
                bpe_encode_chunk_no_direct(self.vocab, chunk, out, scratch)
                var produced = len(out) - out_before
                var t_off = len(scratch.cache_tokens)
                for k in range(produced):
                    scratch.cache_tokens.append(out[out_before + k])
                scratch.cache_gen[slot] = gen
                scratch.cache_hash[slot] = h
                scratch.cache_src_start[slot] = c.start
                scratch.cache_src_len[slot] = chunk_len
                scratch.cache_tok_off[slot] = t_off
                scratch.cache_tok_len[slot] = produced
            else:
                bpe_encode_chunk_no_direct(self.vocab, chunk, out, scratch)

    def _count_ordinary_bytes(
        self,
        data: Span[UInt8, _],
        mut ctx: EncodeContext,
    ) -> Int:
        if len(data) == 0:
            return 0
        pretokenize_into(data, self.pretokenizer_mode, ctx.chunks)
        ctx.scratch.reset_chunk_cache()
        var gen = ctx.scratch.cache_generation
        var total = 0

        for i in range(len(ctx.chunks)):
            var c = ctx.chunks[i]
            var chunk = data[c.start : c.end]
            var chunk_len = c.end - c.start

            if not self.vocab.has_explicit_merges:
                var direct = self.vocab.lookup(chunk)
                if direct >= 0:
                    total += 1
                    continue

            if chunk_len <= CHUNK_CACHE_MAX_BYTES:
                var h = hash_bytes(chunk)
                var slot = Int(h) & CHUNK_CACHE_MASK
                if (
                    ctx.scratch.cache_gen[slot] == gen
                    and ctx.scratch.cache_hash[slot] == h
                    and ctx.scratch.cache_src_len[slot] == chunk_len
                ):
                    var s_start = ctx.scratch.cache_src_start[slot]
                    if bytes_equal_simd(
                        data[s_start : s_start + chunk_len], chunk
                    ):
                        total += ctx.scratch.cache_tok_len[slot]
                        continue

                ctx.tmp_tokens.clear()
                bpe_encode_chunk_no_direct(
                    self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
                )
                var produced = len(ctx.tmp_tokens)
                var t_off = len(ctx.scratch.cache_tokens)
                for k in range(produced):
                    ctx.scratch.cache_tokens.append(ctx.tmp_tokens[k])
                ctx.scratch.cache_gen[slot] = gen
                ctx.scratch.cache_hash[slot] = h
                ctx.scratch.cache_src_start[slot] = c.start
                ctx.scratch.cache_src_len[slot] = chunk_len
                ctx.scratch.cache_tok_off[slot] = t_off
                ctx.scratch.cache_tok_len[slot] = produced
                total += produced
            else:
                ctx.tmp_tokens.clear()
                bpe_encode_chunk_no_direct(
                    self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
                )
                total += len(ctx.tmp_tokens)

        return total

    def _encode_ordinary_offsets_bytes(
        self,
        data: Span[UInt8, _],
        base_offset: Int,
        mut out: List[TokenOffset],
        mut ctx: EncodeContext,
    ) raises:
        if len(data) == 0:
            return
        pretokenize_into(data, self.pretokenizer_mode, ctx.chunks)
        ctx.scratch.reset_chunk_cache()
        var gen = ctx.scratch.cache_generation

        for i in range(len(ctx.chunks)):
            var c = ctx.chunks[i]
            var chunk = data[c.start : c.end]
            var chunk_len = c.end - c.start
            var byte_pos = base_offset + c.start

            if not self.vocab.has_explicit_merges:
                var direct = self.vocab.lookup(chunk)
                if direct >= 0:
                    out.append(TokenOffset(direct, byte_pos, byte_pos + chunk_len))
                    continue

            ctx.tmp_tokens.clear()
            if chunk_len <= CHUNK_CACHE_MAX_BYTES:
                var h = hash_bytes(chunk)
                var slot = Int(h) & CHUNK_CACHE_MASK
                var hit = False
                if (
                    ctx.scratch.cache_gen[slot] == gen
                    and ctx.scratch.cache_hash[slot] == h
                    and ctx.scratch.cache_src_len[slot] == chunk_len
                ):
                    var s_start = ctx.scratch.cache_src_start[slot]
                    if bytes_equal_simd(
                        data[s_start : s_start + chunk_len], chunk
                    ):
                        var t_off = ctx.scratch.cache_tok_off[slot]
                        var t_len = ctx.scratch.cache_tok_len[slot]
                        for k in range(t_len):
                            ctx.tmp_tokens.append(
                                ctx.scratch.cache_tokens[t_off + k]
                            )
                        hit = True

                if not hit:
                    bpe_encode_chunk_no_direct(
                        self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
                    )
                    var produced = len(ctx.tmp_tokens)
                    var t_off = len(ctx.scratch.cache_tokens)
                    for k in range(produced):
                        ctx.scratch.cache_tokens.append(ctx.tmp_tokens[k])
                    ctx.scratch.cache_gen[slot] = gen
                    ctx.scratch.cache_hash[slot] = h
                    ctx.scratch.cache_src_start[slot] = c.start
                    ctx.scratch.cache_src_len[slot] = chunk_len
                    ctx.scratch.cache_tok_off[slot] = t_off
                    ctx.scratch.cache_tok_len[slot] = produced
            else:
                bpe_encode_chunk_no_direct(
                    self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
                )

            for k in range(len(ctx.tmp_tokens)):
                var tid = ctx.tmp_tokens[k]
                var tlen = self.vocab.id_to_slice[tid].length
                out.append(TokenOffset(tid, byte_pos, byte_pos + tlen))
                byte_pos += tlen

    def encode_ordinary_into(
        self, text: StringSpan, mut out: List[Int], mut ctx: EncodeContext
    ):
        """Encode `text` ignoring special tokens into `out`, reusing `ctx` buffers."""
        var data = text.as_bytes()
        if len(data) == 0:
            return
        self._encode_ordinary_bytes_into(data, out, ctx.chunks, ctx.scratch)

    def encode_ordinary_into(self, text: StringSpan, mut out: List[Int]):
        """Encode `text` ignoring special tokens, appending token IDs into `out`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return
        var ctx = EncodeContext(len(data) // 4 + 8)
        self._encode_ordinary_bytes_into(data, out, ctx.chunks, ctx.scratch)

    def encode_ordinary(self, text: StringSpan) -> List[Int]:
        """Encode `text` ignoring special tokens into a new `List[Int]`."""
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self.encode_ordinary_into(text, out)
        return out^

    def _find_next_special(
        self, data: Span[UInt8, _], start: Int
    ) -> Tuple[Int, Int]:
        """Return `(match_pos, special_idx)` for earliest special token >= `start`, or `(-1, -1)`."""
        var n = len(data)
        var num_specials = len(self.special_tokens)
        if num_specials == 0 or start >= n:
            return (-1, -1)

        # Fast SIMD first-byte jump when all special tokens share the same leading byte (e.g. '<').
        if self._common_special_first_byte >= 0:
            var target = UInt8(self._common_special_first_byte)
            var pos = start
            while pos < n:
                var hit = find_byte_simd(data, pos, target)
                if hit < 0:
                    return (-1, -1)
                for s_idx in range(num_specials):
                    var s_bytes = self.special_tokens[s_idx].text.as_bytes()
                    var slen = len(s_bytes)
                    if hit + slen <= n and bytes_equal_simd(
                        data[hit : hit + slen], s_bytes
                    ):
                        return (hit, s_idx)
                pos = hit + 1
            return (-1, -1)

        # General scan for arbitrary leading bytes.
        var pos = start
        while pos < n:
            var b = data[pos]
            for s_idx in range(num_specials):
                var s_bytes = self.special_tokens[s_idx].text.as_bytes()
                if s_bytes[0] == b:
                    var slen = len(s_bytes)
                    if pos + slen <= n and bytes_equal_simd(
                        data[pos : pos + slen], s_bytes
                    ):
                        return (pos, s_idx)
            pos += 1
        return (-1, -1)

    def encode_into(
        self,
        text: StringSpan,
        mut out: List[Int],
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises:
        """Encode `text` into `out`, handling registered special tokens and reusing `ctx`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return

        if len(self.special_tokens) == 0:
            self._encode_ordinary_bytes_into(
                data, out, ctx.chunks, ctx.scratch
            )
            return

        var cursor = 0
        var n = len(data)
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                self._encode_ordinary_bytes_into(
                    data[cursor:n], out, ctx.chunks, ctx.scratch
                )
                break

            if not allow_special:
                raise Error(
                    "Disallowed special token encountered: "
                    + self.special_tokens[s_idx].text
                )

            if match_pos > cursor:
                self._encode_ordinary_bytes_into(
                    data[cursor:match_pos], out, ctx.chunks, ctx.scratch
                )

            out.append(self.special_tokens[s_idx].id)
            cursor = match_pos + len(self.special_tokens[s_idx].text.as_bytes())

    def encode_into(
        self,
        text: StringSpan,
        mut out: List[Int],
        allow_special: Bool = True,
    ) raises:
        """Encode `text` into `out`, handling registered special tokens.

        When `allow_special` is False, encountering any registered special token raises an Error.
        """
        var data = text.as_bytes()
        if len(data) == 0:
            return
        var ctx = EncodeContext(len(data) // 4 + 8)
        self.encode_into(text, out, ctx, allow_special)

    def encode(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> List[Int]:
        """Encode `text` into a newly allocated `List[Int]`."""
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self.encode_into(text, out, allow_special)
        return out^

    def count_tokens_ordinary(
        self, text: StringSpan, mut ctx: EncodeContext
    ) -> Int:
        """Count tokens in `text` (ignoring special tokens) without allocating an output `List[Int]`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0
        return self._count_ordinary_bytes(data, ctx)

    def count_tokens_ordinary(self, text: StringSpan) -> Int:
        """Count tokens in `text` (ignoring special tokens) without allocating an output `List[Int]`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0
        var ctx = EncodeContext(len(data) // 4 + 8)
        return self._count_ordinary_bytes(data, ctx)

    def count_tokens(
        self,
        text: StringSpan,
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> Int:
        """Count tokens in `text`, handling special tokens, reusing `ctx` without output list allocation."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0

        if len(self.special_tokens) == 0:
            return self._count_ordinary_bytes(data, ctx)

        var total = 0
        var cursor = 0
        var n = len(data)
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                total += self._count_ordinary_bytes(data[cursor:n], ctx)
                break

            if not allow_special:
                raise Error(
                    "Disallowed special token encountered: "
                    + self.special_tokens[s_idx].text
                )

            if match_pos > cursor:
                total += self._count_ordinary_bytes(data[cursor:match_pos], ctx)

            total += 1
            cursor = match_pos + len(self.special_tokens[s_idx].text.as_bytes())

        return total

    def count_tokens(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> Int:
        """Count tokens in `text`, handling special tokens, without allocating an output token list."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0
        var ctx = EncodeContext(len(data) // 4 + 8)
        return self.count_tokens(text, ctx, allow_special)

    def encode_with_offsets(
        self,
        text: StringSpan,
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> List[TokenOffset]:
        """Encode `text` into `TokenOffset(id, byte_start, byte_end)` entries, reusing `ctx`."""
        var out = List[TokenOffset](capacity=len(text.as_bytes()) // 3 + 4)
        var data = text.as_bytes()
        if len(data) == 0:
            return out^

        if len(self.special_tokens) == 0:
            self._encode_ordinary_offsets_bytes(data, 0, out, ctx)
            return out^

        var cursor = 0
        var n = len(data)
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                self._encode_ordinary_offsets_bytes(
                    data[cursor:n], cursor, out, ctx
                )
                break

            if not allow_special:
                raise Error(
                    "Disallowed special token encountered: "
                    + self.special_tokens[s_idx].text
                )

            if match_pos > cursor:
                self._encode_ordinary_offsets_bytes(
                    data[cursor:match_pos], cursor, out, ctx
                )

            var slen = len(self.special_tokens[s_idx].text.as_bytes())
            out.append(
                TokenOffset(
                    self.special_tokens[s_idx].id,
                    match_pos,
                    match_pos + slen,
                )
            )
            cursor = match_pos + slen

        return out^

    def encode_with_offsets(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> List[TokenOffset]:
        """Encode `text` into `TokenOffset(id, byte_start, byte_end)` entries."""
        var ctx = EncodeContext(len(text.as_bytes()) // 4 + 8)
        return self.encode_with_offsets(text, ctx, allow_special)

    def encode_batch(
        self, texts: Span[String, _], allow_special: Bool = True
    ) raises -> List[List[Int]]:
        """Encode a batch of strings in parallel across CPU cores using `parallelize`."""
        var n = len(texts)
        var results = List[List[Int]](capacity=n)
        var has_error = List[Bool](capacity=n)
        var error_msgs = List[String](capacity=n)
        for _ in range(n):
            results.append(List[Int]())
            has_error.append(False)
            error_msgs.append("")

        if n == 0:
            return results^

        def worker(
            i: Int,
        ) {
            imm self,
            imm texts,
            imm allow_special,
            mut results,
            mut has_error,
            mut error_msgs,
        }:
            try:
                self.encode_into(texts[i], results[i], allow_special)
            except e:
                has_error[i] = True
                error_msgs[i] = String(e)

        parallelize(worker, n)

        for i in range(n):
            if has_error[i]:
                raise Error(
                    "encode_batch failed at item "
                    + String(i)
                    + ": "
                    + error_msgs[i]
                )

        return results^

    def decode_batch(
        self, token_batches: Span[List[Int], _]
    ) raises -> List[String]:
        """Decode a batch of token ID lists in parallel across CPU cores using `parallelize`."""
        var n = len(token_batches)
        var results = List[String](capacity=n)
        var has_error = List[Bool](capacity=n)
        var error_msgs = List[String](capacity=n)
        for _ in range(n):
            results.append("")
            has_error.append(False)
            error_msgs.append("")

        if n == 0:
            return results^

        def worker(
            i: Int,
        ) {
            imm self,
            imm token_batches,
            mut results,
            mut has_error,
            mut error_msgs,
        }:
            try:
                results[i] = self.decode(token_batches[i][:])
            except e:
                has_error[i] = True
                error_msgs[i] = String(e)

        parallelize(worker, n)

        for i in range(n):
            if has_error[i]:
                raise Error(
                    "decode_batch failed at item "
                    + String(i)
                    + ": "
                    + error_msgs[i]
                )

        return results^

    def decode_bytes(self, tokens: Span[Int, _]) raises -> List[UInt8]:
        """Decode a span of token IDs into raw UTF-8/binary bytes using two-pass `unsafe_memcpy`.

        Raises an Error if any token ID is unknown or negative.
        """
        var n_tokens = len(tokens)
        if n_tokens == 0:
            return List[UInt8]()

        # Pass 1: validate every token ID and compute exact output byte count.
        var total_bytes = 0
        for i in range(n_tokens):
            var tid = tokens[i]
            if self.vocab.has_id(tid):
                total_bytes += self.vocab.id_to_slice[tid].length
            elif tid in self.special_id_to_idx:
                var s_idx = self.special_id_to_idx[tid]
                total_bytes += len(self.special_tokens[s_idx].text.as_bytes())
            else:
                raise Error("Unknown token ID during decode: " + String(tid))

        if total_bytes == 0:
            return List[UInt8]()

        # Pass 2: single uninitialized allocation + direct unsafe_memcpy into target buffer.
        var out = List[UInt8](unsafe_uninit_length=total_bytes)
        var dst = out.unsafe_ptr()
        var arena_ptr = self.vocab.arena.unsafe_ptr()
        var offset = 0

        for i in range(n_tokens):
            var tid = tokens[i]
            if self.vocab.has_id(tid):
                var sl = self.vocab.id_to_slice[tid]
                if sl.length > 0:
                    unsafe_memcpy(
                        dest=dst.unsafe_offset(offset),
                        src=arena_ptr.unsafe_offset(sl.offset),
                        count=sl.length,
                    )
                    offset += sl.length
            else:
                var s_idx = self.special_id_to_idx[tid]
                var bs = self.special_tokens[s_idx].text.as_bytes()
                var slen = len(bs)
                if slen > 0:
                    unsafe_memcpy(
                        dest=dst.unsafe_offset(offset),
                        src=bs.unsafe_ptr(),
                        count=slen,
                    )
                    offset += slen

        return out^

    def decode(self, tokens: Span[Int, _]) raises -> String:
        """Decode a span of token IDs into a UTF-8 String (lossy on invalid byte sequences)."""
        var raw = self.decode_bytes(tokens)
        return String(from_utf8_lossy=raw[:])


def get_encoding(
    name: StringSpan,
    cache_dir: StringSpan = "",
    auto_download: Bool = True,
) raises -> Tokenizer:
    """Convenience wrapper for `Tokenizer.from_pretrained`."""
    return Tokenizer.from_pretrained(name, cache_dir, auto_download)


def encoding_for_model(
    model: StringSpan,
    cache_dir: StringSpan = "",
    auto_download: Bool = True,
) raises -> Tokenizer:
    """Convenience wrapper for `Tokenizer.for_model`."""
    return Tokenizer.for_model(model, cache_dir, auto_download)
