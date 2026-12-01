"""Flat byte-arena vocabulary, SIMD byte utilities, open-addressed hash table, and .tiktoken loader."""

from std.collections import List
from std.sys import simd_width_of

from .base64 import decode_base64_into

comptime SIMD_U8_WIDTH = simd_width_of[DType.uint8]()


def find_byte_simd(data: Span[UInt8, _], start: Int, target: UInt8) -> Int:
    """Find the first index >= `start` where `data[idx] == target`, or -1 if not found."""
    var n = len(data)
    var i = start
    var ptr = data.unsafe_ptr()
    var target_vec = SIMD[DType.uint8, SIMD_U8_WIDTH](target)

    while i + SIMD_U8_WIDTH <= n:
        var chunk = ptr.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var matches = chunk.eq(target_vec)
        if matches.reduce_or():
            for lane in range(SIMD_U8_WIDTH):
                if data[i + lane] == target:
                    return i + lane
        i += SIMD_U8_WIDTH

    while i < n:
        if data[i] == target:
            return i
        i += 1
    return -1


def bytes_equal_simd(
    a: Span[mut=False, UInt8, _], b: Span[mut=False, UInt8, _]
) -> Bool:
    """SIMD-accelerated equality check between two byte spans."""
    var n = len(a)
    if n != len(b):
        return False
    if n == 0:
        return True

    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var i = 0
    while i + SIMD_U8_WIDTH <= n:
        var va = pa.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        var vb = pb.unsafe_offset(i).unsafe_load[width=SIMD_U8_WIDTH]()
        if va.ne(vb).reduce_or():
            return False
        i += SIMD_U8_WIDTH

    while i < n:
        if a[i] != b[i]:
            return False
        i += 1
    return True


def hash_bytes(data: Span[UInt8, _]) -> UInt64:
    """64-bit FNV-1a hash with splitmix64 avalanche finalizer for short BPE tokens."""
    var h = UInt64(0xCBF29CE484222325)
    var n = len(data)
    for i in range(n):
        h ^= UInt64(data[i])
        h *= UInt64(0x100000001B3)
    # SplitMix64 finalizer for strong low-bit mixing on power-of-two table masks.
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def _next_power_of_two(n: Int) -> Int:
    var cap = 16
    while cap < n:
        cap <<= 1
    return cap


def _hash_pair(key: UInt64) -> UInt64:
    """SplitMix64 hash for packed `(left_id, right_id)` pair keys."""
    var h = key + UInt64(0x9E3779B97F4A7C15)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h


def _pack_pair(left_id: Int, right_id: Int) -> UInt64:
    return (UInt64(UInt32(left_id)) << 32) | UInt64(UInt32(right_id))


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
        var table_cap = _next_power_of_two((initial_capacity * 10) // 7 + 16)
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
        var new_cap = _next_power_of_two((target_entries * 10) // 7 + 16)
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
                var slot = Int(_hash_pair(k)) & mask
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

        var key = _pack_pair(left_id, right_id)
        var mask = len(self.merge_ranks) - 1
        var slot = Int(_hash_pair(key)) & mask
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
        var key = _pack_pair(left_id, right_id)
        var mask = len(self.merge_ranks) - 1
        var slot = Int(_hash_pair(key)) & mask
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


def _parse_ascii_uint(span: Span[UInt8, _]) raises -> Int:
    """Parse a non-negative ASCII base-10 integer from a byte span."""
    var n = len(span)
    if n == 0:
        raise Error("Empty rank integer in .tiktoken line")
    var val = 0
    for i in range(n):
        var b = span[i]
        if b < 48 or b > 57:
            raise Error("Invalid digit in .tiktoken rank")
        val = val * 10 + (Int(b) - 48)
    return val


def load_tiktoken_bytes(data: Span[UInt8, _]) raises -> Vocab:
    """Parse a `.tiktoken` file buffer (`<base64_token> <rank>\\n`) into a Vocab."""
    var n = len(data)
    # Rough estimate: average .tiktoken line is ~16 bytes.
    var est_entries = n // 16 + 256
    var vocab = Vocab(initial_capacity=est_entries)
    var scratch = List[UInt8](capacity=64)

    var pos = 0
    var line_no = 0
    while pos < n:
        var nl = find_byte_simd(data, pos, UInt8(10))  # '\n'
        var line_end = nl if nl != -1 else n
        var next_pos = nl + 1 if nl != -1 else n
        line_no += 1

        # Trim optional trailing '\r' (CRLF support).
        if line_end > pos and data[line_end - 1] == UInt8(13):
            line_end -= 1

        # Skip blank lines.
        if line_end == pos:
            pos = next_pos
            continue

        var line_span = data[pos:line_end]
        var sp = find_byte_simd(line_span, 0, UInt8(32))  # ' '
        if sp <= 0 or sp + 1 >= len(line_span):
            raise Error(
                "Malformed .tiktoken entry at line " + String(line_no)
            )

        var b64_span = line_span[0:sp]
        var rank_span = line_span[sp + 1 : len(line_span)]

        decode_base64_into(b64_span, scratch)
        var rank = _parse_ascii_uint(rank_span)
        vocab.insert(scratch[:], rank)

        pos = next_pos

    return vocab^


def load_tiktoken_file(path: StringSpan) raises -> Vocab:
    """Read and parse a `.tiktoken` vocabulary file from disk."""
    with open(path, "r") as f:
        var raw = f.read_bytes()
        return load_tiktoken_bytes(raw[:])
