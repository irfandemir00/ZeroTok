# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Offline unit tests for ZeroTok's native Mojo-backed Python bindings."""

from concurrent.futures import ThreadPoolExecutor
import unittest

import zerotok
from zerotok import _zerotok


class TestZeroTokPythonBindings(unittest.TestCase):
    def test_tiktoken_roundtrip_and_counts(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        enc.add_cl100k_special_tokens()
        self.assertEqual(enc.n_vocab, 317)

        text = "hello world! Café ZeroTok 🚀"
        ids = enc.encode_ordinary(text)
        self.assertEqual(enc.decode(ids), text)
        self.assertEqual(enc.decode_bytes(ids), text.encode("utf-8"))
        self.assertEqual(enc.count_tokens_ordinary(text), len(ids))
        self.assertEqual(enc.count_tokens(text, allow_special=True), len(ids))

    def test_special_tokens_and_tiktoken_compat(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        enc.add_cl100k_special_tokens()

        s = "hello<|endoftext|> world"
        ids_allowed = enc.encode(s, allowed_special="all")
        self.assertEqual(ids_allowed, [260, 100257, 266])
        self.assertEqual(enc.encode(s, allow_special=True), ids_allowed)
        self.assertEqual(enc.count_tokens(s, allow_special=True), 3)
        self.assertEqual(enc.decode(ids_allowed), s)

        with self.assertRaises(Exception):
            enc.encode(s)  # default disallowed_special="all"
        with self.assertRaises(Exception):
            enc.encode(s, allow_special=False)
        with self.assertRaises(Exception):
            enc.count_tokens(s, allow_special=False)

        # disallowed_special=() behaves like encode_ordinary
        ord_ids = enc.encode(s, disallowed_special=())
        self.assertEqual(ord_ids, enc.encode_ordinary(s))

    def test_offsets_and_batches(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        enc.add_cl100k_special_tokens()

        text = "hello<|endoftext|> Café 🚀"
        raw = text.encode("utf-8")
        offs = enc.encode_with_offsets(text, allow_special=True)
        self.assertEqual([o[0] for o in offs], enc.encode(text, allow_special=True))
        self.assertEqual(offs[0][1], 0)
        self.assertEqual(offs[-1][2], len(raw))
        for tid, start, end in offs:
            self.assertEqual(enc.decode_bytes([tid]), raw[start:end])

        docs = ["hello world", "ZeroTok 🚀<|endoftext|>", "Café résumé", ""]
        batches = enc.encode_batch(docs, allow_special=True)
        self.assertEqual(len(batches), len(docs))
        decoded = enc.decode_batch(batches)
        self.assertEqual(decoded, docs)

    def test_streaming_decoder_split_emoji(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        stream = enc.streaming_decoder()
        self.assertEqual(stream.push(260), "hello")
        self.assertEqual(stream.push(32), " ")
        self.assertEqual(stream.push(304), "")  # [0xF0, 0x9F]
        self.assertTrue(stream.has_pending)
        self.assertEqual(stream.push(0x9A), "")
        self.assertEqual(stream.push(0x80), "🚀")
        self.assertFalse(stream.has_pending)
        self.assertEqual(stream.flush(), "")

    def test_hf_json_loading(self) -> None:
        enc = zerotok.from_hf_json("tests/fixtures/mini_hf_tokenizer.json")
        self.assertEqual(enc.encode_ordinary("hello world"), [403, 304])
        ids = enc.encode("<|begin_of_text|>ZeroTok<|endoftext|>", allow_special=True)
        self.assertEqual(ids, [601, 505, 600])
        self.assertEqual(enc.decode(ids), "<|begin_of_text|>ZeroTok<|endoftext|>")

        txt = "Café ZeroTok\n\nhello world 🚀🔥"
        self.assertEqual(enc.decode(enc.encode_ordinary(txt)), txt)

    def test_encoding_name_for_model(self) -> None:
        self.assertEqual(zerotok.encoding_name_for_model("gpt-4o"), "o200k_base")
        self.assertEqual(zerotok.encoding_name_for_model("gpt-4"), "cl100k_base")

    def test_encode_ordinary_batch(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        enc.add_cl100k_special_tokens()

        self.assertEqual(enc.encode_ordinary_batch([]), [])
        docs = ["", "hello world", "hello<|endoftext|> world", "Café 🚀"]
        expected = [enc.encode_ordinary(doc) for doc in docs]
        self.assertEqual(enc.encode_ordinary_batch(docs), expected)
        self.assertEqual(enc.encode_ordinary_batch(tuple(docs)), expected)

    def test_concurrent_multithreaded_encoding(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        enc.add_cl100k_special_tokens()

        samples = [
            "hello world! Café ZeroTok 🚀",
            "hello<|endoftext|> world<|endofprompt|>",
            "def main():\n    var x = 123456\n",
            "",
        ]
        expected_ord = [enc.encode_ordinary(s) for s in samples]
        expected_spec = [enc.encode(s, allow_special=True) for s in samples]
        expected_cnt = [enc.count_tokens(s, allow_special=True) for s in samples]
        expected_offs = [enc.encode_with_offsets(s, allow_special=True) for s in samples]

        def worker(worker_id: int) -> None:
            for it in range(50):
                idx = (worker_id + it) % len(samples)
                s = samples[idx]
                ids_ord = enc.encode_ordinary(s)
                self.assertEqual(ids_ord, expected_ord[idx])
                ids_spec = enc.encode(s, allow_special=True)
                self.assertEqual(ids_spec, expected_spec[idx])
                self.assertEqual(enc.count_tokens(s, allow_special=True), expected_cnt[idx])
                self.assertEqual(
                    enc.encode_with_offsets(s, allow_special=True), expected_offs[idx]
                )
                self.assertEqual(enc.decode(ids_spec), s)
                self.assertEqual(enc.decode_bytes(ids_spec), s.encode("utf-8"))

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, wid) for wid in range(4)]
            for fut in futures:
                fut.result()

    def test_error_paths(self) -> None:
        enc = zerotok.from_tiktoken_file("tests/fixtures/mini.tiktoken", mode="cl100k")
        with self.assertRaises(Exception):
            getattr(enc, "decode")(["not_an_int"])
        with self.assertRaises(Exception):
            enc.decode([-1])
        with self.assertRaises(Exception):
            enc.decode([999999])
        with self.assertRaises(Exception):
            _zerotok.PyTokenizer("tiktoken_file")


if __name__ == "__main__":
    unittest.main()
