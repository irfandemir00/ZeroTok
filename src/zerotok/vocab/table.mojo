# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 irfandemir / ZeroTok. All rights reserved.
"""Flat byte-arena vocabulary and compact open-addressed hash/merge tables."""

from std.collections import List

from ..common.bytes import (
    bytes_equal_simd,
    hash_bytes,
    hash_pair,
    hash_short_packed,
    next_power_of_two,
    pack_pair,
    pack_short_bytes,
)


@fieldwise_init
struct TokenSlice(Copyable, ImplicitlyCopyable, Movable):
    """Offset and byte length into `Vocab`'s flat byte arena.

    Sentinel `length == -1` (and `offset == -1`) indicates an unoccupied token ID slot.
    """

    var offset: Int32
    var length: Int32


@fieldwise_init
struct VocabSlot(Copyable, ImplicitlyCopyable, Movable):
    """Compact 16-byte open-addressed hash slot (4 slots per 64-byte cache line).

    Stores packed little-endian bytes in `key_or_hash` when `tok_len <= 8` or the
    64-bit hash otherwise; `id == -1` marks an unoccupied slot.
    """

    var key_or_hash: UInt64  # Packed bytes if tok_len <= 8, else 64-bit hash
    var id: Int32            # -1 means unoccupied
    var tok_len: UInt32      # Byte length of token


struct Vocab(Movable, Sized):
    """Cache-friendly BPE vocabulary backed by a flat byte arena and compact hash table.

    - Forward lookup (`Span[UInt8] -> Int`): O(1) average, 1-cache-line probe for `<= 8` bytes.
    - Reverse lookup (`Int -> Span[UInt8]`): O(1) direct table indexing into `arena`.
    """

    var arena: List[UInt8]
    var id_to_slice: List[TokenSlice]
    var ht_slots: List[VocabSlot]
    var count: Int
    var max_token_id: Int
    var max_token_len: Int
    var byte_to_id: List[Int]
    var ascii_pair_id: List[Int32]
    var has_explicit_merges: Bool
    var merge_keys: List[UInt64]
    var merge_ranks: List[Int32]
    var merge_results: List[Int32]
    var merge_count: Int

    def __init__(out self, initial_capacity: Int = 1024):
        """Construct an empty `Vocab` pre-sized for `initial_capacity` tokens.

        Clamps non-positive or tiny capacities to at least `16` so hash table and
        arena pre-allocations remain valid.
        """
        var cap = max(initial_capacity, 16)
        var table_cap = next_power_of_two((cap * 10) // 7 + 16)
        self.arena = List[UInt8](capacity=cap * 6)
        self.id_to_slice = List[TokenSlice](capacity=cap)
        self.ht_slots = List[VocabSlot](
            length=table_cap, fill=VocabSlot(UInt64(0), -1, UInt32(0))
        )
        self.count = 0
        self.max_token_id = -1
        self.max_token_len = 0
        self.byte_to_id = List[Int](length=256, fill=-1)
        self.ascii_pair_id = List[Int32](length=16384, fill=-1)
        self.has_explicit_merges = False
        self.merge_keys = List[UInt64]()
        self.merge_ranks = List[Int32]()
        self.merge_results = List[Int32]()
        self.merge_count = 0

    def __len__(self) -> Int:
        """Return the number of base vocabulary entries stored (excludes special tokens)."""
        return self.count

    @always_inline
    def has_id(self, token_id: Int) -> Bool:
        """Return True if `token_id` is registered in the base vocabulary in O(1) time.

        Returns False for negative or out-of-range IDs as well as sparse gaps.
        """
        if token_id < 0 or token_id >= len(self.id_to_slice):
            return False
        return self.id_to_slice[token_id].length >= 0

    @always_inline
    def lookup_pair2(self, b0: UInt8, b1: UInt8) -> Int:
        """O(1) 64 KB LUT lookup for 2-byte ASCII pairs.

        Precondition: both `b0 < 128` and `b1 < 128`. Returns -1 if absent.
        """
        return Int(self.ascii_pair_id[(Int(b0) << 7) | Int(b1)])

    def _grow_table(mut self):
        var old_cap = len(self.ht_slots)
        var new_cap = old_cap * 2
        var new_slots = List[VocabSlot](
            length=new_cap, fill=VocabSlot(UInt64(0), -1, UInt32(0))
        )

        var mask = new_cap - 1
        for i in range(old_cap):
            var entry = self.ht_slots[i]
            if entry.id != -1:
                var h: UInt64
                if entry.tok_len <= 8:
                    if entry.tok_len == 0:
                        h = UInt64(0x9E3779B97F4A7C15)
                    else:
                        h = hash_short_packed(
                            entry.key_or_hash, Int(entry.tok_len)
                        )
                else:
                    h = entry.key_or_hash
                var slot = Int(h) & mask
                while new_slots[slot].id != -1:
                    slot = (slot + 1) & mask
                new_slots[slot] = entry

        self.ht_slots = new_slots^

    def insert(mut self, token_bytes: Span[UInt8, _], token_id: Int) raises:
        """Insert `(token_bytes, token_id)` into the vocabulary arena and lookup tables.

        Maintains hash load factor `<= 0.70`, populates the 1-byte and 2-byte ASCII
        fast-path tables, and supports sparse non-negative `token_id` values.

        Raises:
            Error: If `token_id < 0`, `token_id` already exists, or `token_bytes`
                is already mapped to another ID.
        """
        if token_id < 0:
            raise Error("Token ID must be non-negative, got " + String(token_id))

        # Ensure load factor <= 0.70 before inserting.
        if (self.count + 1) * 10 >= len(self.ht_slots) * 7:
            self._grow_table()

        # Grow direct ID table if needed (supports sparse token IDs).
        if token_id >= len(self.id_to_slice):
            var needed = token_id - len(self.id_to_slice) + 1
            for _ in range(needed):
                self.id_to_slice.append(TokenSlice(-1, -1))

        if self.id_to_slice[token_id].length >= 0:
            raise Error("Duplicate token ID in vocabulary: " + String(token_id))

        var tok_len = len(token_bytes)
        var mask = len(self.ht_slots) - 1
        var slot: Int
        var key_or_hash: UInt64

        if tok_len <= 8:
            var packed = pack_short_bytes(token_bytes)
            var h = (
                UInt64(0x9E3779B97F4A7C15)
                if tok_len == 0
                else hash_short_packed(packed, tok_len)
            )
            slot = Int(h) & mask
            var tlen32 = UInt32(tok_len)
            while self.ht_slots[slot].id != -1:
                var existing = self.ht_slots[slot]
                if existing.tok_len == tlen32 and existing.key_or_hash == packed:
                    raise Error(
                        "Duplicate token byte sequence in vocabulary for ID "
                        + String(token_id)
                    )
                slot = (slot + 1) & mask
            key_or_hash = packed
        else:
            var h = hash_bytes(token_bytes)
            slot = Int(h) & mask
            var tlen32 = UInt32(tok_len)
            while self.ht_slots[slot].id != -1:
                var existing = self.ht_slots[slot]
                if existing.tok_len == tlen32 and existing.key_or_hash == h:
                    var existing_sl = self.id_to_slice[Int(existing.id)]
                    var existing_span = self.arena[
                        Int(existing_sl.offset) : Int(existing_sl.offset)
                        + Int(existing_sl.length)
                    ]
                    if bytes_equal_simd(existing_span, token_bytes):
                        raise Error(
                            "Duplicate token byte sequence in vocabulary for ID "
                            + String(token_id)
                        )
                slot = (slot + 1) & mask
            key_or_hash = h

        var offset = len(self.arena)
        for i in range(tok_len):
            self.arena.append(token_bytes[i])

        self.id_to_slice[token_id] = TokenSlice(Int32(offset), Int32(tok_len))
        self.ht_slots[slot] = VocabSlot(
            key_or_hash, Int32(token_id), UInt32(tok_len)
        )
        self.count += 1
        if tok_len == 1:
            self.byte_to_id[Int(token_bytes[0])] = token_id
        elif tok_len == 2 and token_bytes[0] < 128 and token_bytes[1] < 128:
            self.ascii_pair_id[
                (Int(token_bytes[0]) << 7) | Int(token_bytes[1])
            ] = Int32(token_id)
        if token_id > self.max_token_id:
            self.max_token_id = token_id
        if tok_len > self.max_token_len:
            self.max_token_len = tok_len

    def _init_or_grow_merges(mut self, target_entries: Int = 1024):
        var new_cap = next_power_of_two((target_entries * 10) // 7 + 16)
        if len(self.merge_ranks) >= new_cap:
            new_cap = len(self.merge_ranks) * 2
        var new_keys = List[UInt64](length=new_cap, fill=UInt64(0))
        var new_ranks = List[Int32](length=new_cap, fill=-1)
        var new_results = List[Int32](length=new_cap, fill=-1)

        var mask = new_cap - 1
        var old_cap = len(self.merge_ranks)
        for i in range(old_cap):
            var r = self.merge_ranks[i]
            if r >= 0:
                var k = self.merge_keys[i]
                var slot = Int(hash_pair(k)) & mask
                while new_ranks[slot] >= 0:
                    slot = (slot + 1) & mask
                new_keys[slot] = k
                new_ranks[slot] = r
                new_results[slot] = self.merge_results[i]

        self.merge_keys = new_keys^
        self.merge_ranks = new_ranks^
        self.merge_results = new_results^

    def reserve_merges(mut self, expected_merges: Int):
        """Pre-allocate the open-addressed explicit merge table for `expected_merges` rules.

        No-ops if the merge table has already been allocated.
        """
        if len(self.merge_ranks) == 0:
            self._init_or_grow_merges(expected_merges)

    def add_merge(
        mut self, left_id: Int, right_id: Int, result_id: Int, rank: Int
    ):
        """Register an explicit `(left_id, right_id) -> (result_id, rank)` BPE merge rule.

        Sets `has_explicit_merges = True`. Duplicate pairs retain the lower (higher-priority)
        `rank` and its associated `result_id`.
        """
        self.has_explicit_merges = True
        if len(self.merge_ranks) == 0:
            self._init_or_grow_merges(1024)
        elif (self.merge_count + 1) * 10 >= len(self.merge_ranks) * 7:
            self._init_or_grow_merges(self.merge_count + 1)

        var key = pack_pair(left_id, right_id)
        var mask = len(self.merge_ranks) - 1
        var slot = Int(hash_pair(key)) & mask
        var r32 = Int32(rank)
        var res32 = Int32(result_id)
        while self.merge_ranks[slot] >= 0:
            if self.merge_keys[slot] == key:
                if r32 < self.merge_ranks[slot]:
                    self.merge_ranks[slot] = r32
                    self.merge_results[slot] = res32
                return
            slot = (slot + 1) & mask

        self.merge_keys[slot] = key
        self.merge_ranks[slot] = r32
        self.merge_results[slot] = res32
        self.merge_count += 1

    def lookup_merge(self, left_id: Int, right_id: Int) -> Tuple[Int, Int]:
        """Look up explicit merge priority and result ID for `(left_id, right_id)`.

        Returns:
            `(rank, result_id)` if a merge rule exists, or `(-1, -1)` otherwise.
        """
        if len(self.merge_ranks) == 0:
            return (-1, -1)
        var key = pack_pair(left_id, right_id)
        var mask = len(self.merge_ranks) - 1
        var slot = Int(hash_pair(key)) & mask
        while True:
            var r = self.merge_ranks[slot]
            if r < 0:
                return (-1, -1)
            if self.merge_keys[slot] == key:
                return (Int(r), Int(self.merge_results[slot]))
            slot = (slot + 1) & mask

    def lookup_with_hash(self, token_bytes: Span[UInt8, _], h: UInt64) -> Int:
        """Look up `token_bytes` in O(1) average time using a precomputed `hash_bytes` value.

        Uses single-byte direct LUT for length 1, packed 64-bit comparison for length
        `<= 8`, and hash + SIMD byte comparison against `arena` for longer tokens.

        Returns:
            Non-negative token ID if found, or -1 if absent.
        """
        var tok_len = len(token_bytes)
        if tok_len == 1:
            return self.byte_to_id[Int(token_bytes[0])]
        if tok_len > self.max_token_len or self.count == 0:
            return -1

        var mask = len(self.ht_slots) - 1
        var slot = Int(h) & mask
        var ptr = self.ht_slots.unsafe_ptr()
        var tlen32 = UInt32(tok_len)

        if tok_len <= 8:
            var packed = pack_short_bytes(token_bytes)
            while True:
                var s = ptr.unsafe_offset(slot)[]
                if s.id == -1:
                    return -1
                if s.tok_len == tlen32 and s.key_or_hash == packed:
                    return Int(s.id)
                slot = (slot + 1) & mask
        else:
            while True:
                var s = ptr.unsafe_offset(slot)[]
                if s.id == -1:
                    return -1
                if s.tok_len == tlen32 and s.key_or_hash == h:
                    var sl = self.id_to_slice[Int(s.id)]
                    var arena_span = self.arena[
                        Int(sl.offset) : Int(sl.offset) + Int(sl.length)
                    ]
                    if bytes_equal_simd(arena_span, token_bytes):
                        return Int(s.id)
                slot = (slot + 1) & mask

    def lookup(self, token_bytes: Span[UInt8, _]) -> Int:
        """Look up `token_bytes` and return its non-negative token ID (rank), or `-1` if absent.

        Uses a direct 1-byte table for single bytes, rejects lengths exceeding
        `max_token_len`, and hashes longer slices before delegating to `lookup_with_hash`.
        """
        var tok_len = len(token_bytes)
        if tok_len == 1:
            return self.byte_to_id[Int(token_bytes[0])]
        if tok_len > self.max_token_len or self.count == 0:
            return -1
        return self.lookup_with_hash(token_bytes, hash_bytes(token_bytes))

    def token_bytes(
        self, token_id: Int
    ) raises -> Span[UInt8, origin_of(self.arena)]:
        """Return a zero-copy byte `Span` referencing `token_id` inside `arena`.

        Raises:
            Error: If `token_id` is negative, out of bounds, or unoccupied.
        """
        if token_id < 0 or token_id >= len(self.id_to_slice):
            raise Error("Token ID out of range: " + String(token_id))
        var sl = self.id_to_slice[token_id]
        if sl.length < 0:
            raise Error("Token ID not found in vocabulary: " + String(token_id))
        return Span(self.arena)[Int(sl.offset) : Int(sl.offset) + Int(sl.length)]
