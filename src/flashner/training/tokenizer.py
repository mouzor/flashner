"""Bit-exact streaming UTF-8 tokenizer, 12-bit orthography, 12-slot char n-grams, and PtrHash MPHF."""

from __future__ import annotations

import hashlib
import math
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

NGRAM_MODULO = 32767
NGRAM_VOCAB_SIZE = 32768
ORTHO_VOCAB_SIZE = 4096
NUM_NGRAMS = 12

FNV32_OFFSET = 0x811C9DC5
FNV32_PRIME = 0x01000193
FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x00000100000001B3
GOLDEN64 = 0x9E3779B97F4A7C15
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF

_EN_SINGLE_CLITICS = frozenset(("s", "S", "d", "D", "m", "M", "t", "T"))
_DECIMAL_DIGITS = frozenset("0123456789")

_PUNCT_SUBCLASS: dict[int, int] = {
    0x00AB: 1, 0x201C: 1, 0x201E: 1, 0x0022: 1, 0x0027: 1, 0x0060: 1,
    0x00BB: 2, 0x201D: 2, 0x2019: 2,
    0x28: 3, 0x5B: 3, 0x7B: 3, 0x3C: 3,
    0x29: 4, 0x5D: 4, 0x7D: 4, 0x3E: 4,
    0x2E: 5,
    0x2C: 6, 0x3B: 6, 0x3A: 6, 0x21: 6, 0x3F: 6,
}

_CHAR_PROPS_CACHE: dict[str, tuple[bool, bool, bool, bool, int]] = {}


def _is_whitespace_char(ch: str) -> bool:
    return ch == " " or ch in ("\t", "\n", "\r", "\x0b", "\x0c", "\x85", "\xa0", "\u1680", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000") or ("\u2000" <= ch <= "\u200a")


def _char_props(ch: str) -> tuple[bool, bool, bool, bool, int]:
    """Return (is_alpha, is_digit, is_upper, is_lower, script_id) with memoization."""
    cached = _CHAR_PROPS_CACHE.get(ch)
    if cached is not None:
        return cached
    cp = ord(ch)
    if cp < 0x80:
        is_al = ch.isalpha()
        is_dg = "0" <= ch <= "9"
        is_up = "A" <= ch <= "Z"
        is_lo = "a" <= ch <= "z"
        sc = 2 if is_al else (3 if is_dg else 5)
    else:
        cat = unicodedata.category(ch)
        is_al = cat.startswith("L")
        is_dg = False
        is_up = cat == "Lu"
        is_lo = cat == "Ll"
        if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F) or (0x1C80 <= cp <= 0x1C8F):
            sc = 1
        elif (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            sc = 2
        elif is_al:
            sc = 5
        else:
            sc = 5
    res = (is_al, is_dg, is_up, is_lo, sc)
    if len(_CHAR_PROPS_CACHE) < 8192:
        _CHAR_PROPS_CACHE[ch] = res
    return res


def lowercase_context_free(token: str) -> str:
    """Context-free Unicode lowercase matching Rust char::to_lowercase."""
    return "".join(ch.lower() for ch in token)


def hash_key64_utf8(data: bytes) -> int:
    """64-bit FNV-1a + SplitMix64 finalizer on UTF-8 bytes."""
    h = FNV64_OFFSET
    for b in data:
        h = ((h ^ b) * FNV64_PRIME) & MASK64
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & MASK64
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & MASK64
    return (h ^ (h >> 31)) & MASK64


def fnv1a_ngram32(tag: int, data: bytes) -> int:
    """Tagged 32-bit FNV-1a mapped to 1..NGRAM_MODULO (0 reserved for padding)."""
    h = ((FNV32_OFFSET ^ (tag & 0xFF)) * FNV32_PRIME) & MASK32
    for b in data:
        h = ((h ^ b) * FNV32_PRIME) & MASK32
    return (h % NGRAM_MODULO) + 1


def _compute_ngrams12(low: str) -> tuple[int, ...]:
    m = len(low)
    if m == 0:
        return (0,) * NUM_NGRAMS
    offs = [0]
    raw_parts: list[bytes] = []
    acc = 0
    for ch in low:
        b = ch.encode("utf-8")
        raw_parts.append(b)
        acc += len(b)
        offs.append(acc)
    raw = b"".join(raw_parts)
    if m < 2:
        g_tok = fnv1a_ngram32(7, raw)
        return (0, 0, 0, 0, 0, g_tok, 0, 0, 0, 0, 0, 0)
    g0 = fnv1a_ngram32(1, raw[offs[0]:offs[2]])
    g2 = fnv1a_ngram32(3, raw[offs[m - 2]:offs[m]])
    if m < 3:
        g_tok = fnv1a_ngram32(7, raw)
        return (g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, 0)
    g1 = fnv1a_ngram32(2, raw[offs[0]:offs[3]])
    g3 = fnv1a_ngram32(4, raw[offs[m - 3]:offs[m]])
    g4 = fnv1a_ngram32(5, raw[offs[m - 4]:offs[m]]) if m >= 4 else 0
    out = [g0, g1, g2, g3, g4, 0, 0, 0, 0, 0, 0, 0]
    n_tri = m - 2
    if n_tri <= 7:
        for j in range(n_tri):
            out[5 + j] = fnv1a_ngram32(6, raw[offs[j]:offs[j + 3]])
    else:
        span = n_tri - 1
        for j in range(7):
            k = (j * span) // 6
            out[5 + j] = fnv1a_ngram32(6, raw[offs[k]:offs[k + 3]])
    return tuple(out)


def hash_token_features(token: str) -> tuple[int, tuple[int, ...]]:
    """Return (hash_key64_utf8(lowercase_context_free(token)), 12 ngram IDs)."""
    low = lowercase_context_free(token)
    return hash_key64_utf8(low.encode("utf-8")), _compute_ngrams12(low)


def compute_ortho12(
    token: str,
    has_internal_conn: bool = False,
    preceded_by_nl_or_colon: bool = False,
    is_punct: bool = False,
) -> int:
    """Compute the 12-bit orthography feature ID (0..4095) matching the native engine."""
    if is_punct or (len(token) == 1 and not (_char_props(token)[0] or _char_props(token)[1])):
        cp = ord(token[0]) if token else 0
        psub = _PUNCT_SUBCLASS.get(cp, 7)
        return (psub << 6) | ((1 if preceded_by_nl_or_colon else 0) << 11)

    n_cyr = n_lat = n_other_alpha = n_digit = n_upper = n_lower = 0
    first_alpha_seen = False
    first_alpha_upper = False
    upper_after_non_conn = False
    prev_was_conn = False

    for ch in token:
        cp = ord(ch)
        if 0x0300 <= cp <= 0x036F:
            continue
        is_al, is_dg, is_up, is_lo, sc = _char_props(ch)
        if is_al:
            if sc == 1:
                n_cyr += 1
            elif sc == 2:
                n_lat += 1
            else:
                n_other_alpha += 1
            if is_up:
                n_upper += 1
            elif is_lo:
                n_lower += 1
            if not first_alpha_seen:
                first_alpha_seen = True
                first_alpha_upper = is_up
            elif is_up and not prev_was_conn:
                upper_after_non_conn = True
            prev_was_conn = False
        elif is_dg:
            n_digit += 1
            prev_was_conn = False
        else:
            prev_was_conn = ch in ("-", "'", "\u2011", "\u2019", "\u02bc")

    total_alpha = n_cyr + n_lat + n_other_alpha
    if total_alpha == 0:
        script = 3 if n_digit > 0 else 5
    elif n_digit > 0:
        script = 4
    elif n_cyr == total_alpha:
        script = 1
    elif n_lat == total_alpha:
        script = 2
    elif n_other_alpha == total_alpha:
        script = 5
    else:
        script = 4

    if total_alpha == 0:
        casing = 0
    elif total_alpha == 1 and n_upper == 1:
        casing = 5
    elif n_upper == 0:
        casing = 1
    elif n_lower == 0 and n_upper >= 2:
        casing = 3
    elif first_alpha_upper and not upper_after_non_conn:
        casing = 2
    else:
        casing = 4

    len_ge5 = 1 if len(token) >= 5 else 0
    conn_bit = 1 if has_internal_conn else 0
    nl_bit = 1 if preceded_by_nl_or_colon else 0
    return casing | (script << 3) | (conn_bit << 9) | (len_ge5 << 10) | (nl_bit << 11)


@dataclass
class PtrHashTable:
    """Deterministic collision-free minimal perfect hash table with 32-bit fingerprints."""

    num_buckets: int
    num_slots: int
    pilots: np.ndarray        # [num_buckets] uint16
    slot_fps: np.ndarray      # [num_slots] int32 (u32 bit patterns)
    slot_vocab_idx: np.ndarray  # [num_slots] int32 (-1 for empty slots)

    def __post_init__(self) -> None:
        if self.num_buckets <= 0 or (self.num_buckets & (self.num_buckets - 1)) != 0:
            raise ValueError(f"num_buckets must be power of two, got {self.num_buckets}")
        self._bucket_shift = 64 - int(math.log2(self.num_buckets))
        self._bucket_mask = self.num_buckets - 1

    def lookup_hash(self, h64: int) -> tuple[int, bool]:
        """Return (slot_index, is_vocab_hit) for a 64-bit hash key."""
        b = (h64 >> self._bucket_shift) & self._bucket_mask
        p = int(self.pilots[b])
        mix_const = ((p + 1) * GOLDEN64) & MASK64
        mixed = (h64 ^ mix_const) & MASK32
        slot = (mixed * self.num_slots) >> 32
        fp = np.int32(np.uint32(((h64 >> 18) & MASK32) | 1))
        if int(self.slot_fps[slot]) == int(fp):
            return int(slot), True
        return 0, False

    def lookup(self, token: str) -> tuple[int, bool]:
        """Lookup lowercase UTF-8 token in the MPHF table."""
        h64 = hash_key64_utf8(lowercase_context_free(token).encode("utf-8"))
        return self.lookup_hash(h64)

    def fingerprint_sha1(self) -> str:
        """Short SHA-1 digest identifying table contents."""
        return hashlib.sha1(self.pilots.tobytes() + self.slot_fps[:512].tobytes()).hexdigest()[:12]

    @classmethod
    def build(
        cls,
        words: Sequence[str],
        num_buckets: int = 16384,
        num_slots: int = 82944,
    ) -> PtrHashTable:
        """Build a collision-free PtrHash table for a vocabulary of unique lowercase tokens."""
        if num_buckets <= 0 or (num_buckets & (num_buckets - 1)) != 0:
            raise ValueError(f"num_buckets must be power of two, got {num_buckets}")
        b_shift = 64 - int(math.log2(num_buckets))
        b_mask = num_buckets - 1

        seen_hashes: set[int] = set()
        buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(num_buckets)]
        for idx, raw_w in enumerate(words):
            low_w = lowercase_context_free(raw_w)
            h64 = hash_key64_utf8(low_w.encode("utf-8"))
            if h64 in seen_hashes:
                continue
            seen_hashes.add(h64)
            fp_u32 = ((h64 >> 18) & MASK32) | 1
            b = (h64 >> b_shift) & b_mask
            buckets[b].append((h64, idx, fp_u32))

        pilots = np.zeros((num_buckets,), dtype=np.uint16)
        slot_fps_u32 = np.zeros((num_slots,), dtype=np.uint32)
        slot_vocab = np.full((num_slots,), -1, dtype=np.int32)
        occupied = bytearray(num_slots)

        order = sorted(range(num_buckets), key=lambda bi: len(buckets[bi]), reverse=True)
        for bi in order:
            items = buckets[bi]
            if not items:
                continue
            placed = False
            for p in range(65536):
                mix_const = ((p + 1) * GOLDEN64) & MASK64
                cand_slots: list[int] = []
                cand_set: set[int] = set()
                ok = True
                for h64, _, _ in items:
                    slot = (((h64 ^ mix_const) & MASK32) * num_slots) >> 32
                    if occupied[slot] or slot in cand_set:
                        ok = False
                        break
                    cand_set.add(slot)
                    cand_slots.append(slot)
                if ok:
                    pilots[bi] = p
                    for (_, v_idx, fp_u32), sl in zip(items, cand_slots):
                        occupied[sl] = 1
                        slot_fps_u32[sl] = fp_u32
                        slot_vocab[sl] = v_idx
                    placed = True
                    break
            if not placed:
                raise RuntimeError(f"PtrHash placement failed for bucket {bi} (size={len(items)}, slots={num_slots})")

        return cls(
            num_buckets=num_buckets,
            num_slots=num_slots,
            pilots=pilots,
            slot_fps=slot_fps_u32.view(np.int32),
            slot_vocab_idx=slot_vocab,
        )


def _is_word_base(ch: str) -> bool:
    is_al, is_dg, _, _, _ = _char_props(ch)
    return is_al or is_dg


def _is_word_cont(ch: str) -> bool:
    cp = ord(ch)
    if 0x0300 <= cp <= 0x036F:
        return True
    is_al, is_dg, _, _, _ = _char_props(ch)
    return is_al or is_dg


def scan_tokens(text: str) -> list[tuple[int, int, int, tuple[int, ...], int]]:
    """Tokenize text into (char_start, char_end, hash64, ngrams12, ortho12) matching native Rust."""
    n = len(text)
    out: list[tuple[int, int, int, tuple[int, ...], int]] = []
    i = 0
    prev_was_colon = False
    at_doc_start = True

    while i < n:
        saw_nl = False
        while i < n and _is_whitespace_char(text[i]):
            if text[i] in ("\n", "\r", "\x85", "\u2028", "\u2029"):
                saw_nl = True
            i += 1
        if i >= n:
            break

        tok_start = i
        preceded_by_nl_or_colon = at_doc_start or saw_nl or prev_was_colon
        at_doc_start = False

        ch0 = text[i]
        if not _is_word_base(ch0):
            tok_end = i + 1
            seg = text[tok_start:tok_end]
            h64, ngs = hash_token_features(seg)
            oid = compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=True)
            out.append((tok_start, tok_end, h64, ngs, oid))
            prev_was_colon = ch0 == ":"
            i = tok_end
            continue

        i += 1
        while i < n and _is_word_cont(text[i]):
            i += 1

        has_conn = False
        while i < n:
            c_ch = text[i]
            if c_ch in ("-", "\u2011"):
                if i + 1 < n and _is_word_base(text[i + 1]):
                    has_conn = True
                    i += 2
                    while i < n and _is_word_cont(text[i]):
                        i += 1
                    continue
                break
            if c_ch in ("'", "\u2019", "\u02bc"):
                if i + 1 < n and _char_props(text[i + 1])[0]:
                    j = i + 2
                    while j < n and _is_word_cont(text[j]):
                        j += 1
                    if (j - (i + 1)) == 1 and text[i + 1] in _EN_SINGLE_CLITICS:
                        break
                    has_conn = True
                    i = j
                    continue
                break
            if c_ch == "." and text[i - 1] in _DECIMAL_DIGITS and i + 1 < n and text[i + 1] in _DECIMAL_DIGITS:
                i += 2
                while i < n and _is_word_cont(text[i]):
                    i += 1
                continue
            break

        seg = text[tok_start:i]
        h64, ngs = hash_token_features(seg)
        oid = compute_ortho12(seg, has_conn, preceded_by_nl_or_colon, is_punct=False)
        out.append((tok_start, i, h64, ngs, oid))
        prev_was_colon = False

    return out


def tokenize_spans(text: str) -> list[tuple[int, int]]:
    """Return [(char_start, char_end), ...] token character spans."""
    return [(s, e) for s, e, _, _, _ in scan_tokens(text)]


def encode_text_with_mphf(
    text: str,
    mphf: PtrHashTable,
    max_words: int = 192,
    stride: int = 160,
) -> dict[str, Any]:
    """Encode arbitrary UTF-8 document into strided model windows ready for FlashDeltaSemiCRF."""
    toks = scan_tokens(text)
    if not toks:
        return {
            "num_chunks": 0,
            "char_starts": np.zeros((0, 0), dtype=np.int32),
            "char_ends": np.zeros((0, 0), dtype=np.int32),
            "lex_slots": np.zeros((0, 0), dtype=np.int32),
            "in_vocab": np.zeros((0, 0), dtype=np.uint8),
            "ngram_ids": np.zeros((0, 0, NUM_NGRAMS), dtype=np.uint16),
            "ortho_ids": np.zeros((0, 0), dtype=np.uint16),
            "valid_lens": np.zeros((0,), dtype=np.int32),
            "global_starts": np.zeros((0,), dtype=np.int32),
        }

    n_tok = len(toks)
    starts_all = np.fromiter((t[0] for t in toks), dtype=np.int32, count=n_tok)
    ends_all = np.fromiter((t[1] for t in toks), dtype=np.int32, count=n_tok)
    ortho_all = np.fromiter((t[4] for t in toks), dtype=np.uint16, count=n_tok)
    ng_all = np.array([t[3] for t in toks], dtype=np.uint16)

    lex_all = np.zeros((n_tok,), dtype=np.int32)
    inv_all = np.zeros((n_tok,), dtype=np.uint8)
    for ti, t in enumerate(toks):
        sl, hit = mphf.lookup_hash(t[2])
        lex_all[ti] = sl
        inv_all[ti] = 1 if hit else 0

    win_starts: list[int] = []
    pos = 0
    while True:
        win_starts.append(pos)
        if pos + max_words >= n_tok:
            break
        pos += stride

    num_c = len(win_starts)
    win_len = min(max_words, max((min(n_tok - ws, max_words) for ws in win_starts), default=0))
    c_starts = np.zeros((num_c, win_len), dtype=np.int32)
    c_ends = np.zeros((num_c, win_len), dtype=np.int32)
    lex_b = np.zeros((num_c, win_len), dtype=np.int32)
    inv_b = np.zeros((num_c, win_len), dtype=np.uint8)
    ng_b = np.zeros((num_c, win_len, NUM_NGRAMS), dtype=np.uint16)
    or_b = np.zeros((num_c, win_len), dtype=np.uint16)
    v_lens = np.zeros((num_c,), dtype=np.int32)
    g_starts = np.array(win_starts, dtype=np.int32)

    for ci, ws in enumerate(win_starts):
        we = min(n_tok, ws + max_words)
        ln = we - ws
        v_lens[ci] = ln
        c_starts[ci, :ln] = starts_all[ws:we]
        c_ends[ci, :ln] = ends_all[ws:we]
        lex_b[ci, :ln] = lex_all[ws:we]
        inv_b[ci, :ln] = inv_all[ws:we]
        ng_b[ci, :ln] = ng_all[ws:we]
        or_b[ci, :ln] = ortho_all[ws:we]

    return {
        "num_chunks": num_c,
        "char_starts": c_starts,
        "char_ends": c_ends,
        "lex_slots": lex_b,
        "in_vocab": inv_b,
        "ngram_ids": ng_b,
        "ortho_ids": or_b,
        "valid_lens": v_lens,
        "global_starts": g_starts,
    }
