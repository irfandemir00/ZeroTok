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
from .pretokenizer import ChunkSpan, PreTokenizerMode, pretokenize_into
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

            # 1. Fast path: single-token chunk in vocab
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

    def encode_ordinary_into(self, text: StringSpan, mut out: List[Int]):
        """Encode `text` ignoring special tokens, appending token IDs into `out`."""
        var data = text.as_bytes()
        if len(data) == 0:
            return
        var chunks = List[ChunkSpan](capacity=len(data) // 4 + 8)
        var scratch = BpeScratch()
        self._encode_ordinary_bytes_into(data, out, chunks, scratch)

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
        allow_special: Bool = True,
    ) raises:
        """Encode `text` into `out`, handling registered special tokens.

        When `allow_special` is False, encountering any registered special token raises an Error.
        """
        var data = text.as_bytes()
        if len(data) == 0:
            return

        if len(self.special_tokens) == 0:
            var chunks = List[ChunkSpan](capacity=len(data) // 4 + 8)
            var scratch = BpeScratch()
            self._encode_ordinary_bytes_into(data, out, chunks, scratch)
            return

        var chunks = List[ChunkSpan](capacity=len(data) // 4 + 8)
        var scratch = BpeScratch()
        var cursor = 0
        var n = len(data)
        while cursor < n:
            var found = self._find_next_special(data, cursor)
            var match_pos = found[0]
            var s_idx = found[1]
            if match_pos < 0:
                self._encode_ordinary_bytes_into(
                    data[cursor:n], out, chunks, scratch
                )
                break

            if not allow_special:
                raise Error(
                    "Disallowed special token encountered: "
                    + self.special_tokens[s_idx].text
                )

            if match_pos > cursor:
                self._encode_ordinary_bytes_into(
                    data[cursor:match_pos], out, chunks, scratch
                )

            out.append(self.special_tokens[s_idx].id)
            cursor = match_pos + len(self.special_tokens[s_idx].text.as_bytes())

    def encode(
        self, text: StringSpan, allow_special: Bool = True
    ) raises -> List[Int]:
        """Encode `text` into a newly allocated `List[Int]`."""
        var out = List[Int](capacity=len(text.as_bytes()) // 3 + 4)
        self.encode_into(text, out, allow_special)
        return out^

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
