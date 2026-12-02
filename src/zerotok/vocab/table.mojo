"""Flat byte-arena vocabulary and open-addressed hash/merge tables."""

from std.collections import List

from ..common.bytes import (
    bytes_equal_simd,
    hash_bytes,
    hash_pair,
    next_power_of_two,
    pack_pair,
)


@fieldwise_init
struct TokenSlice(Copyable, ImplicitlyCopyable, Movable):
    """Offset and byte length into Vocab's flat byte arena (`length == -1` means unoccupied)."""

    var offset: Int
    var length: Int


struct Vocab(Movable, Sized):
    """Cache-friendly BPE vocabulary backed by a flat byte arena and open-addressed hash table.

    - Forward lookup (`Span[UInt8] -> Int`): O(1) average, zero heap allocations.
    - Reverse lookup (`Int -> Span[UInt8]`): O(1) direct table indexing into `arena`.
    """

    var arena: List[UInt8]
    var id_to_slice: List[TokenSlice]
    var ht_hashes: List[UInt64]
    var ht_ids: List[Int]
    var count: Int
    var max_token_id: Int
    var max_token_len: Int
    var byte_to_id: List[Int]
    var has_explicit_merges: Bool
    var merge_keys: List[UInt64]
    var merge_ranks: List[Int]
    var merge_results: List[Int]
    var merge_count: Int

    def __init__(out self, initial_capacity: Int = 1024):
        var table_cap = next_power_of_two((initial_capacity * 10) // 7 + 16)
        self.arena = List[UInt8](capacity=initial_capacity * 6)
        self.id_to_slice = List[TokenSlice](capacity=initial_capacity)
        self.ht_hashes = List[UInt64](capacity=table_cap)
        self.ht_ids = List[Int](capacity=table_cap)
        for _ in range(table_cap):
            self.ht_hashes.append(UInt64(0))
            self.ht_ids.append(-1)
        self.count = 0
        self.max_token_id = -1
        self.max_token_len = 0
        self.byte_to_id = List[Int](length=256, fill=-1)
        self.has_explicit_merges = False
        self.merge_keys = List[UInt64]()
        self.merge_ranks = List[Int]()
        self.merge_results = List[Int]()
        self.merge_count = 0

    def __len__(self) -> Int:
        return self.count

    def has_id(self, token_id: Int) -> Bool:
        if token_id < 0 or token_id >= len(self.id_to_slice):
            return False
        return self.id_to_slice[token_id].length >= 0

    def _grow_table(mut self):
        var new_cap = len(self.ht_ids) * 2
        var new_hashes = List[UInt64](capacity=new_cap)
        var new_ids = List[Int](capacity=new_cap)
        for _ in range(new_cap):
            new_hashes.append(UInt64(0))
            new_ids.append(-1)

        var mask = new_cap - 1
        var old_cap = len(self.ht_ids)
        for i in range(old_cap):
            var tid = self.ht_ids[i]
            if tid != -1:
                var h = self.ht_hashes[i]
                var slot = Int(h) & mask
                while new_ids[slot] != -1:
                    slot = (slot + 1) & mask
                new_hashes[slot] = h
                new_ids[slot] = tid

        self.ht_hashes = new_hashes^
        self.ht_ids = new_ids^

    def insert(mut self, token_bytes: Span[UInt8, _], token_id: Int) raises:
        """Insert `(token_bytes, token_id)` into the vocabulary."""
        if token_id < 0:
            raise Error("Token ID must be non-negative, got " + String(token_id))

        # Ensure load factor <= 0.70 before inserting.
        if (self.count + 1) * 10 >= len(self.ht_ids) * 7:
            self._grow_table()

        # Grow direct ID table if needed (supports sparse token IDs).
        if token_id >= len(self.id_to_slice):
            var needed = token_id - len(self.id_to_slice) + 1
            for _ in range(needed):
                self.id_to_slice.append(TokenSlice(-1, -1))

        if self.id_to_slice[token_id].length >= 0:
            raise Error("Duplicate token ID in vocabulary: " + String(token_id))

        var h = hash_bytes(token_bytes)
        var mask = len(self.ht_ids) - 1
        var slot = Int(h) & mask
        while self.ht_ids[slot] != -1:
            if self.ht_hashes[slot] == h:
                var existing_id = self.ht_ids[slot]
                var existing_sl = self.id_to_slice[existing_id]
                if existing_sl.length == len(token_bytes):
                    var existing_span = self.arena[
                        existing_sl.offset : existing_sl.offset + existing_sl.length
                    ]
                    if bytes_equal_simd(existing_span, token_bytes):
                        raise Error(
                            "Duplicate token byte sequence in vocabulary for ID "
                            + String(token_id)
                        )
            slot = (slot + 1) & mask

        var offset = len(self.arena)
        var tok_len = len(token_bytes)
        for i in range(tok_len):
            self.arena.append(token_bytes[i])

        self.id_to_slice[token_id] = TokenSlice(offset, tok_len)
        self.ht_hashes[slot] = h
        self.ht_ids[slot] = token_id
        self.count += 1
        if tok_len == 1:
            self.byte_to_id[Int(token_bytes[0])] = token_id
        if token_id > self.max_token_id:
            self.max_token_id = token_id
        if tok_len > self.max_token_len:
            self.max_token_len = tok_len

    def _init_or_grow_merges(mut self, target_entries: Int = 1024):
        var new_cap = next_power_of_two((target_entries * 10) // 7 + 16)
        if len(self.merge_ranks) >= new_cap:
            new_cap = len(self.merge_ranks) * 2
        var new_keys = List[UInt64](length=new_cap, fill=UInt64(0))
        var new_ranks = List[Int](length=new_cap, fill=-1)
        var new_results = List[Int](length=new_cap, fill=-1)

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
        """Pre-allocate open-addressed merge hash table for `expected_merges` entries."""
        if len(self.merge_ranks) == 0:
            self._init_or_grow_merges(expected_merges)

    def add_merge(
        mut self, left_id: Int, right_id: Int, result_id: Int, rank: Int
    ):
        """Register an explicit `(left_id, right_id) -> (result_id, rank)` BPE merge rule."""
        self.has_explicit_merges = True
        if len(self.merge_ranks) == 0:
            self._init_or_grow_merges(1024)
        elif (self.merge_count + 1) * 10 >= len(self.merge_ranks) * 7:
            self._init_or_grow_merges(self.merge_count + 1)

        var key = pack_pair(left_id, right_id)
        var mask = len(self.merge_ranks) - 1
        var slot = Int(hash_pair(key)) & mask
        while self.merge_ranks[slot] >= 0:
            if self.merge_keys[slot] == key:
                if rank < self.merge_ranks[slot]:
                    self.merge_ranks[slot] = rank
                    self.merge_results[slot] = result_id
                return
            slot = (slot + 1) & mask

        self.merge_keys[slot] = key
        self.merge_ranks[slot] = rank
        self.merge_results[slot] = result_id
        self.merge_count += 1

    def lookup_merge(self, left_id: Int, right_id: Int) -> Tuple[Int, Int]:
        """Return `(rank, result_id)` for `(left_id, right_id)`, or `(-1, -1)` if absent."""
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
                return (r, self.merge_results[slot])
            slot = (slot + 1) & mask

    def lookup(self, token_bytes: Span[UInt8, _]) -> Int:
        """Look up `token_bytes` and return its token ID (rank), or -1 if absent."""
        var tok_len = len(token_bytes)
        if tok_len > self.max_token_len or self.count == 0:
            return -1

        var h = hash_bytes(token_bytes)
        var mask = len(self.ht_ids) - 1
        var slot = Int(h) & mask

        while True:
            var tid = self.ht_ids[slot]
            if tid == -1:
                return -1
            if self.ht_hashes[slot] == h:
                var sl = self.id_to_slice[tid]
                if sl.length == tok_len:
                    var arena_span = self.arena[sl.offset : sl.offset + sl.length]
                    if bytes_equal_simd(arena_span, token_bytes):
                        return tid
            slot = (slot + 1) & mask

    def token_bytes(
        self, token_id: Int
    ) raises -> Span[UInt8, origin_of(self.arena)]:
        """Return a zero-copy byte Span for `token_id`, or raise if invalid."""
        if token_id < 0 or token_id >= len(self.id_to_slice):
            raise Error("Token ID out of range: " + String(token_id))
        var sl = self.id_to_slice[token_id]
        if sl.length < 0:
            raise Error("Token ID not found in vocabulary: " + String(token_id))
        return Span(self.arena)[sl.offset : sl.offset + sl.length]
