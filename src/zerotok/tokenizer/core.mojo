# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""High-level pure Mojo BPE Tokenizer with special tokens, buffer reuse, and multi-core batch encoding."""

from max.algorithm import parallelize
from std.collections import Dict, List
from std.sys.info import num_physical_cores

from ..bpe import (
    CHUNK_CACHE_MASK,
    CHUNK_CACHE_MAX_BYTES,
    BpeScratch,
    bpe_encode_chunk_no_direct,
    lookup_chunk_cache,
    store_chunk_cache,
)
from ..common.bytes import hash_bytes
from ..hf_json import (
    HfAddedToken,
    parse_hf_tokenizer_file_parts,
    parse_hf_tokenizer_parts,
)
from ..pretokenizer import ChunkSpan, PreTokenizerMode, pretokenize_into
from ..registry import encoding_name_for_model, resolve_encoding_path
from ..vocab import Vocab, load_tiktoken_bytes, load_tiktoken_file
from .decode import decode_tokens_to_bytes, decode_tokens_to_string
from .special import (
    find_next_special,
    register_cl100k_special_tokens,
    register_gpt2_special_tokens,
    register_llama3_special_tokens,
    register_o200k_special_tokens,
    register_p50k_edit_special_tokens,
    register_special_token,
)
from .types import EncodeContext, SpecialTokenEntry, TokenOffset


struct Tokenizer(Movable):
    """Zero-copy, pure Mojo BPE tokenizer compatible with `.tiktoken` and HuggingFace vocabularies.

    Encoding and decoding methods are read-only with respect to `Tokenizer` state and safe
    for concurrent execution across threads provided each caller supplies its own `EncodeContext`.
    """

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
        """Initialize a `Tokenizer` from an owned `Vocab`, empty special-token map, and `pretokenizer_mode`."""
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
        """Load a `.tiktoken` vocabulary file from `path` with `pretokenizer_mode`; raises `Error` on I/O or format errors."""
        var v = load_tiktoken_file(path)
        return Tokenizer(v^, pretokenizer_mode)

    @staticmethod
    def from_tiktoken_bytes(
        data: Span[UInt8, _],
        pretokenizer_mode: Int = PreTokenizerMode.CL100K,
    ) raises -> Tokenizer:
        """Parse an in-memory `.tiktoken` byte span with `pretokenizer_mode`; raises `Error` on malformed lines or duplicates."""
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
        """Load a HuggingFace `tokenizer.json` UTF-8 buffer, registering `added_tokens`; infers mode when `pretokenizer_mode < 0`."""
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
        """Load a HuggingFace `tokenizer.json` file from `path`, registering `added_tokens`; infers mode when `pretokenizer_mode < 0`."""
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
        """Load a pretrained OpenAI encoding (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`).

        Resolves local `data/` or cached files and downloads if `auto_download` is True.
        """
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
        """Resolve `model` (e.g. `gpt-4o`, `gpt-4`) via `encoding_name_for_model` and load its pretrained `Tokenizer`."""
        var enc_name = encoding_name_for_model(model)
        return Tokenizer.from_pretrained(enc_name, cache_dir, auto_download)

    def vocab_size(self) -> Int:
        """Return total vocabulary size (base tokens plus registered special tokens)."""
        return len(self.vocab) + len(self.special_tokens)

    def add_special_token(
        mut self, token: StringSpan, token_id: Int
    ) raises:
        """Register a non-empty special `token` and unique non-negative `token_id`; raises `Error` on collision or empty text."""
        self._common_special_first_byte = register_special_token(
            self.vocab,
            self.special_tokens,
            self.special_id_to_idx,
            token,
            token_id,
        )

    def add_cl100k_special_tokens(mut self) raises:
        """Register standard `cl100k_base` special tokens (`100257..100260`, `100276`); raises `Error` on conflict."""
        self._common_special_first_byte = register_cl100k_special_tokens(
            self.vocab, self.special_tokens, self.special_id_to_idx
        )

    def add_o200k_special_tokens(mut self) raises:
        """Register standard `o200k_base` special tokens (`199999`, `200018`); raises `Error` on conflict."""
        self._common_special_first_byte = register_o200k_special_tokens(
            self.vocab, self.special_tokens, self.special_id_to_idx
        )

    def add_gpt2_special_tokens(mut self) raises:
        """Register standard GPT-2 / `r50k_base` / `p50k_base` `<|endoftext|>` (`50256`); raises `Error` on conflict."""
        self._common_special_first_byte = register_gpt2_special_tokens(
            self.vocab, self.special_tokens, self.special_id_to_idx
        )

    def add_p50k_edit_special_tokens(mut self) raises:
        """Register standard `p50k_edit` special tokens (`50256`, `50281..50283`); raises `Error` on conflict."""
        self._common_special_first_byte = register_p50k_edit_special_tokens(
            self.vocab, self.special_tokens, self.special_id_to_idx
        )

    def add_llama3_special_tokens(mut self) raises:
        """Register standard Llama 3 special tokens (`128000..128010`); raises `Error` on conflict."""
        self._common_special_first_byte = register_llama3_special_tokens(
            self.vocab, self.special_tokens, self.special_id_to_idx
        )

    def _encode_chunk_to_tmp(
        self,
        data: Span[UInt8, _],
        c: ChunkSpan,
        mut ctx: EncodeContext,
    ) -> Int:
        """Encode one pre-tokenized chunk, returning direct token ID or -1 (tokens in `ctx.tmp_tokens`)."""
        var chunk = data[c.start : c.end]
        var chunk_len = c.end - c.start

        if chunk_len == 1 and not self.vocab.has_explicit_merges:
            var b_id = self.vocab.byte_to_id[Int(data[c.start])]
            if b_id >= 0:
                return b_id

        var h = hash_bytes(chunk)
        if not self.vocab.has_explicit_merges:
            var direct = self.vocab.lookup_with_hash(chunk, h)
            if direct >= 0:
                return direct

        ctx.tmp_tokens.clear()
        if chunk_len <= CHUNK_CACHE_MAX_BYTES:
            var slot = Int(h) & CHUNK_CACHE_MASK
            var hit = lookup_chunk_cache(ctx.scratch, data, chunk, h, slot)
            if hit[0]:
                var t_off = hit[1]
                var t_len = hit[2]
                for k in range(t_len):
                    ctx.tmp_tokens.append(ctx.scratch.cache_tokens[t_off + k])
                return -1

            bpe_encode_chunk_no_direct(
                self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
            )
            store_chunk_cache(
                ctx.scratch, slot, h, c.start, chunk_len, ctx.tmp_tokens[:]
            )
        else:
            bpe_encode_chunk_no_direct(
                self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
            )
        return -1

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
        var has_explicit = self.vocab.has_explicit_merges

        for i in range(len(chunks)):
            var c = chunks[i]
            var chunk_len = c.end - c.start

            # 0. O(1) 1-byte fast path
            if chunk_len == 1 and not has_explicit:
                var b_id = self.vocab.byte_to_id[Int(data[c.start])]
                if b_id >= 0:
                    out.append(b_id)
                    continue

            var chunk = data[c.start : c.end]
            var need_hash = (not has_explicit) or (chunk_len <= CHUNK_CACHE_MAX_BYTES)
            var h = hash_bytes(chunk) if need_hash else UInt64(0)

            # 1. Fast path: single-token chunk in vocab (for rank==id vocabs)
            if not has_explicit:
                var direct = self.vocab.lookup_with_hash(chunk, h)
                if direct >= 0:
                    out.append(direct)
                    continue

            # 2. Direct-mapped multi-token chunk cache (avoids repeated BPE merges)
            if chunk_len <= CHUNK_CACHE_MAX_BYTES:
                var slot = Int(h) & CHUNK_CACHE_MASK
                var hit = lookup_chunk_cache(scratch, data, chunk, h, slot)
                if hit[0]:
                    var t_off = hit[1]
                    var t_len = hit[2]
                    for k in range(t_len):
                        out.append(scratch.cache_tokens[t_off + k])
                    continue

                var out_before = len(out)
                bpe_encode_chunk_no_direct(self.vocab, chunk, out, scratch)
                store_chunk_cache(
                    scratch,
                    slot,
                    h,
                    c.start,
                    chunk_len,
                    out[out_before : len(out)],
                )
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
        var total = 0
        var has_explicit = self.vocab.has_explicit_merges

        for i in range(len(ctx.chunks)):
            var c = ctx.chunks[i]
            var chunk_len = c.end - c.start
            if chunk_len == 1 and not has_explicit:
                if self.vocab.byte_to_id[Int(data[c.start])] >= 0:
                    total += 1
                    continue

            var chunk = data[c.start : c.end]
            var need_hash = (not has_explicit) or (chunk_len <= CHUNK_CACHE_MAX_BYTES)
            var h = hash_bytes(chunk) if need_hash else UInt64(0)

            if not has_explicit:
                if self.vocab.lookup_with_hash(chunk, h) >= 0:
                    total += 1
                    continue

            if chunk_len <= CHUNK_CACHE_MAX_BYTES:
                var slot = Int(h) & CHUNK_CACHE_MASK
                var hit = lookup_chunk_cache(ctx.scratch, data, chunk, h, slot)
                if hit[0]:
                    total += hit[2]
                    continue

                ctx.tmp_tokens.clear()
                bpe_encode_chunk_no_direct(
                    self.vocab, chunk, ctx.tmp_tokens, ctx.scratch
                )
                store_chunk_cache(
                    ctx.scratch, slot, h, c.start, chunk_len, ctx.tmp_tokens[:]
                )
                total += len(ctx.tmp_tokens)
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

        for i in range(len(ctx.chunks)):
            var c = ctx.chunks[i]
            var byte_pos = base_offset + c.start
            var direct = self._encode_chunk_to_tmp(data, c, ctx)
            if direct >= 0:
                out.append(
                    TokenOffset(direct, byte_pos, base_offset + c.end)
                )
                continue

            for k in range(len(ctx.tmp_tokens)):
                var tid = ctx.tmp_tokens[k]
                var tlen = Int(self.vocab.id_to_slice[tid].length)
                out.append(TokenOffset(tid, byte_pos, byte_pos + tlen))
                byte_pos += tlen

    def encode_ordinary_bytes_into(
        self, data: Span[UInt8, _], mut out: List[Int], mut ctx: EncodeContext
    ):
        """Append token IDs for raw UTF-8 `data` (ignoring special tokens) into `out`, reusing `ctx` without resetting `out`."""
        if len(data) == 0:
            return
        self._encode_ordinary_bytes_into(data, out, ctx.chunks, ctx.scratch)

    def encode_ordinary_into(
        self, text: StringSpan, mut out: List[Int], mut ctx: EncodeContext
    ):
        """Append token IDs for `text` (ignoring special tokens) into `out`, reusing `ctx` buffers."""
        self.encode_ordinary_bytes_into(text.as_bytes(), out, ctx)

    def encode_ordinary_into(self, text: StringSpan, mut out: List[Int]):
        """Append token IDs for `text` (ignoring special tokens) into `out` using a temporary `EncodeContext`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return
        var ctx = EncodeContext(len(data) // 4 + 8)
        self._encode_ordinary_bytes_into(data, out, ctx.chunks, ctx.scratch)

    def encode_ordinary(self, text: StringSpan) -> List[Int]:
        """Encode `text` ignoring special tokens into a newly allocated `List[Int]`."""
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self.encode_ordinary_into(text, out)
        return out^

    def _find_next_special(
        self, data: Span[UInt8, _], start: Int
    ) -> Tuple[Int, Int]:
        return find_next_special(
            self.special_tokens, self._common_special_first_byte, data, start
        )

    @always_inline
    def _require_allowed_special(self, allow_special: Bool, s_idx: Int) raises:
        if not allow_special:
            raise Error(
                "Disallowed special token encountered: "
                + self.special_tokens[s_idx].text
            )

    def encode_bytes_into(
        self,
        data: Span[UInt8, _],
        mut out: List[Int],
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises:
        """Encode raw UTF-8 `data` into `out`, handling special tokens and reusing `ctx`.

        Raises:
            Error: If `allow_special` is False and a registered special token appears.
        """
        var n = len(data)
        if n == 0:
            return

        if len(self.special_tokens) == 0:
            self._encode_ordinary_bytes_into(data, out, ctx.chunks, ctx.scratch)
            return

        var cursor = 0
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                self._encode_ordinary_bytes_into(data[cursor:n], out, ctx.chunks, ctx.scratch)
                break

            self._require_allowed_special(allow_special, s_idx)

            if match_pos > cursor:
                self._encode_ordinary_bytes_into(data[cursor:match_pos], out, ctx.chunks, ctx.scratch)

            out.append(self.special_tokens[s_idx].id)
            cursor = match_pos + len(self.special_tokens[s_idx].text.as_bytes())

    def encode_into(
        self,
        text: StringSpan,
        mut out: List[Int],
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises:
        """Encode `text` into `out`, handling special tokens and reusing `ctx`; raises `Error` if `allow_special` is False on match."""
        self.encode_bytes_into(text.as_bytes(), out, ctx, allow_special)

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
        self.encode_bytes_into(data, out, ctx, allow_special)

    def encode(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> List[Int]:
        """Encode `text` into a newly allocated `List[Int]`; raises `Error` if `allow_special` is False and a special token appears."""
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self.encode_into(text, out, allow_special)
        return out^

    def count_tokens_ordinary_bytes(
        self, data: Span[UInt8, _], mut ctx: EncodeContext
    ) -> Int:
        """Count tokens in raw UTF-8 `data` (ignoring special tokens) reusing `ctx`, with zero output list allocation."""
        if len(data) == 0:
            return 0
        return self._count_ordinary_bytes(data, ctx)

    def count_tokens_ordinary(
        self, text: StringSpan, mut ctx: EncodeContext
    ) -> Int:
        """Count tokens in `text` (ignoring special tokens) reusing `ctx`, without allocating an output `List[Int]`."""
        return self.count_tokens_ordinary_bytes(text.as_bytes(), ctx)

    def count_tokens_ordinary(self, text: StringSpan) -> Int:
        """Count tokens in `text` (ignoring special tokens) using a temporary `EncodeContext` with no token list allocation."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0
        var ctx = EncodeContext(len(data) // 4 + 8)
        return self._count_ordinary_bytes(data, ctx)

    def count_tokens_bytes(
        self,
        data: Span[UInt8, _],
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> Int:
        """Count tokens in raw UTF-8 `data` with special-token handling, reusing `ctx`; raises `Error` on disallowed special tokens."""
        var n = len(data)
        if n == 0:
            return 0

        if len(self.special_tokens) == 0:
            return self._count_ordinary_bytes(data, ctx)

        var total = 0
        var cursor = 0
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                total += self._count_ordinary_bytes(data[cursor:n], ctx)
                break

            self._require_allowed_special(allow_special, s_idx)

            if match_pos > cursor:
                total += self._count_ordinary_bytes(data[cursor:match_pos], ctx)

            total += 1
            cursor = match_pos + len(self.special_tokens[s_idx].text.as_bytes())

        return total

    def count_tokens(
        self,
        text: StringSpan,
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> Int:
        """Count tokens in `text` with special-token handling, reusing `ctx`; raises `Error` on disallowed special tokens."""
        return self.count_tokens_bytes(text.as_bytes(), ctx, allow_special)

    def count_tokens(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> Int:
        """Count tokens in `text` with special-token handling and no output list allocation; raises `Error` on disallowed specials."""
        var data = text.as_bytes()
        if len(data) == 0:
            return 0
        var ctx = EncodeContext(len(data) // 4 + 8)
        return self.count_tokens_bytes(data, ctx, allow_special)

    def encode_bytes_with_offsets(
        self,
        data: Span[UInt8, _],
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> List[TokenOffset]:
        """Encode raw UTF-8 `data` into `TokenOffset(id, start, end)` byte-span entries; raises `Error` on disallowed specials."""
        var n = len(data)
        var out = List[TokenOffset](capacity=n // 3 + 4)
        if n == 0:
            return out^

        if len(self.special_tokens) == 0:
            self._encode_ordinary_offsets_bytes(data, 0, out, ctx)
            return out^

        var cursor = 0
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                self._encode_ordinary_offsets_bytes(data[cursor:n], cursor, out, ctx)
                break

            self._require_allowed_special(allow_special, s_idx)

            if match_pos > cursor:
                self._encode_ordinary_offsets_bytes(data[cursor:match_pos], cursor, out, ctx)

            var slen = len(self.special_tokens[s_idx].text.as_bytes())
            out.append(
                TokenOffset(self.special_tokens[s_idx].id, match_pos, match_pos + slen)
            )
            cursor = match_pos + slen

        return out^

    def encode_with_offsets(
        self,
        text: StringSpan,
        mut ctx: EncodeContext,
        allow_special: Bool = True,
    ) raises -> List[TokenOffset]:
        """Encode `text` into `TokenOffset(id, start, end)` byte-span entries reusing `ctx`; raises `Error` on disallowed specials."""
        return self.encode_bytes_with_offsets(text.as_bytes(), ctx, allow_special)

    def encode_with_offsets(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> List[TokenOffset]:
        """Encode `text` into `TokenOffset(id, start, end)` byte-span entries; raises `Error` on disallowed special tokens."""
        var data = text.as_bytes()
        var ctx = EncodeContext(len(data) // 4 + 8)
        return self.encode_bytes_with_offsets(data, ctx, allow_special)

    def encode_ordinary_batch(
        self, texts: Span[String, _]
    ) -> List[List[Int]]:
        """Encode `texts` in parallel across physical CPU cores using per-worker `EncodeContext`s, ignoring special tokens."""
        var n = len(texts)
        var results = List[List[Int]](capacity=n)
        for i in range(n):
            results.append(List[Int](capacity=len(texts[i].as_bytes()) // 3 + 4))

        if n == 0:
            return results^

        var num_workers = min(n, max(1, num_physical_cores()))

        def worker(w: Int) {imm self, imm texts, imm n, imm num_workers, mut results}:
            var start = (w * n) // num_workers
            var end = ((w + 1) * n) // num_workers
            var ctx = EncodeContext(256)
            for idx in range(start, end):
                self.encode_ordinary_into(texts[idx], results[idx], ctx)

        parallelize(worker, num_workers)
        return results^

    def encode_batch(
        self, texts: Span[String, _], allow_special: Bool = True
    ) raises -> List[List[Int]]:
        """Encode a batch of strings in parallel across CPU cores using `parallelize`.

        Raises:
            Error: If `allow_special` is False and any item contains a special token.
        """
        var n = len(texts)
        var results = List[List[Int]](capacity=n)
        var has_error = List[Bool](capacity=n)
        var error_msgs = List[String](capacity=n)
        for i in range(n):
            results.append(List[Int](capacity=len(texts[i].as_bytes()) // 3 + 4))
            has_error.append(False)
            error_msgs.append("")

        if n == 0:
            return results^

        var num_workers = min(n, max(1, num_physical_cores()))

        def worker(
            w: Int,
        ) {
            imm self, imm texts, imm n, imm num_workers, imm allow_special,
            mut results, mut has_error, mut error_msgs,
        }:
            var start = (w * n) // num_workers
            var end = ((w + 1) * n) // num_workers
            var ctx = EncodeContext(256)
            for idx in range(start, end):
                try:
                    self.encode_into(texts[idx], results[idx], ctx, allow_special)
                except e:
                    has_error[idx] = True
                    error_msgs[idx] = String(e)

        parallelize(worker, num_workers)

        for i in range(n):
            if has_error[i]:
                raise Error(
                    "encode_batch failed at item " + String(i) + ": " + error_msgs[i]
                )

        return results^

    def decode_batch(
        self, token_batches: Span[List[Int], _]
    ) raises -> List[String]:
        """Decode a batch of token ID lists in parallel across CPU cores using `parallelize`.

        Raises:
            Error: If any batch contains an unknown or negative token ID.
        """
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

        def worker(i: Int) {imm self, imm token_batches, mut results, mut has_error, mut error_msgs}:
            try:
                results[i] = self.decode(token_batches[i][:])
            except e:
                has_error[i] = True
                error_msgs[i] = String(e)

        parallelize(worker, n)

        for i in range(n):
            if has_error[i]:
                raise Error(
                    "decode_batch failed at item " + String(i) + ": " + error_msgs[i]
                )

        return results^

    def decode_bytes(self, tokens: Span[Int, _]) raises -> List[UInt8]:
        """Decode a span of token IDs into raw UTF-8/binary bytes.

        Delegates to `decode_tokens_to_bytes`. Raises an `Error` if any token ID
        is negative or missing from both the base vocabulary and special token map.
        """
        return decode_tokens_to_bytes(
            self.vocab, self.special_tokens, self.special_id_to_idx, tokens
        )

    def decode(self, tokens: Span[Int, _]) raises -> String:
        """Decode a span of token IDs into a UTF-8 `String` (lossy on invalid sequences).

        Delegates to `decode_tokens_to_string`. Raises an `Error` if any token ID
        is unknown or negative.
        """
        return decode_tokens_to_string(
            self.vocab, self.special_tokens, self.special_id_to_idx, tokens
        )


def get_encoding(
    name: StringSpan,
    cache_dir: StringSpan = "",
    auto_download: Bool = True,
) raises -> Tokenizer:
    """Load a pretrained `Tokenizer` by canonical encoding name (`cl100k_base`, `o200k_base`, `r50k_base`, `p50k_base`, `p50k_edit`)."""
    return Tokenizer.from_pretrained(name, cache_dir, auto_download)


def encoding_for_model(
    model: StringSpan,
    cache_dir: StringSpan = "",
    auto_download: Bool = True,
) raises -> Tokenizer:
    """Resolve `model` to its canonical encoding and load a pretrained `Tokenizer`; raises `Error` if unmapped."""
    return Tokenizer.for_model(model, cache_dir, auto_download)
