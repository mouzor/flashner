"""Dual-mode (`v1` & `u2`) streaming UTF-8 pre-tokenizer, 12-bit orthography, 12-grams, and PtrHash MPHF.

- `stem_mode == "v1"`: exact FlashNER v0.1.0 baseline (`S0` + raw lowercase UTF-8 byte n-grams + 3-script `ortho12`).
- `stem_mode == "u2"`: `S3_universal_grapheme` (zero word/suffix lists, zero `re`) + 4-Axiom `U2-Stem v2` + universal `ortho12`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .u2_stem import (
    U2AuxTables,
    _is_cjk_hanzi_cp,
    lowercase_context_free as u2_lowercase_context_free,
    u2_compute_ngrams12,
    u2_compute_ortho12,
)
from .u2_unicode_data import (
    is_alpha_cp,
    is_lower_cp,
    is_mc_cp,
    is_mn_cp,
    is_nd_cp,
    is_upper_cp,
)

NGRAM_MODULO = 32767
NGRAM_VOCAB_SIZE = 32768
U2_NGRAM_MODULO = 65535
U2_NGRAM_VOCAB_SIZE = 65536
ORTHO_VOCAB_SIZE = 4096
NUM_NGRAMS = 12

FNV32_OFFSET = 0x811C9DC5
FNV32_PRIME = 0x01000193
FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x00000100000001B3
GOLDEN64 = 0x9E3779B97F4A7C15
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF

# Legacy v1-only single-letter English clitic set (NOT used in S3/u2!)
_V1_EN_SINGLE_CLITICS = frozenset(("s", "S", "d", "D", "m", "M", "t", "T"))
_DECIMAL_DIGITS = frozenset("0123456789")

_V1_PUNCT_SUBCLASS: dict[int, int] = {
    0x00AB: 1, 0x201C: 1, 0x201E: 1, 0x0022: 1, 0x0027: 1, 0x0060: 1,
    0x00BB: 2, 0x201D: 2, 0x2019: 2,
    0x28: 3, 0x5B: 3, 0x7B: 3, 0x3C: 3,
    0x29: 4, 0x5D: 4, 0x7D: 4, 0x3E: 4,
    0x2E: 5,
    0x2C: 6, 0x3B: 6, 0x3A: 6, 0x21: 6, 0x3F: 6,
}

# Coarse script classes for S3_universal_grapheme script-transition boundaries
SC_SPACED = 0
SC_HAN = 1
SC_HIRA = 2
SC_KATA = 3
SC_KANA_PROL = 4
SC_HANGUL = 5
SC_SE_ASIAN = 6
SC_OTHER = 7

_DEFAULT_U2_AUX: U2AuxTables | None = None
_V1_CHAR_PROPS_CACHE: dict[str, tuple[bool, bool, bool, bool, int]] = {}
_S3_CP_PROPS_CACHE: dict[int, tuple[bool, bool, bool, bool, bool, int]] = {}


def default_u2_aux_tables(tables_dir: Path | None = None) -> U2AuxTables:
    """Load and cache the 58,786-byte U2-Stem v2 auxiliary tables."""
    global _DEFAULT_U2_AUX
    if tables_dir is not None:
        return U2AuxTables.load_dir(Path(tables_dir))
    if _DEFAULT_U2_AUX is None:
        _DEFAULT_U2_AUX = U2AuxTables.load_dir(Path(__file__).resolve().parent / "tables")
    return _DEFAULT_U2_AUX


def _is_whitespace_cp(cp: int) -> bool:
    if cp <= 0x20:
        return cp == 0x20 or (0x09 <= cp <= 0x0D)
    if cp < 0x1680:
        return cp == 0x85 or cp == 0xA0
    if 0x2000 <= cp <= 0x200A:
        return True
    return cp in (0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)


def _is_newline_cp(cp: int) -> bool:
    return cp in (0x0A, 0x0D, 0x85, 0x2028, 0x2029)


def _is_bidi_format_cp(cp: int) -> bool:
    return (
        cp in (0x061C, 0x200E, 0x200F, 0xFEFF)
        or (0x202A <= cp <= 0x202E)
        or (0x2066 <= cp <= 0x2069)
    )


def _is_joiner_cp(cp: int) -> bool:
    return cp == 0x200C or cp == 0x200D


def _is_me_cp(cp: int) -> bool:
    """Exact Unicode 15.0 General_Category=Me (Enclosing_Mark) predicate."""
    return (
        (0x0488 <= cp <= 0x0489)
        or cp == 0x1ABE
        or (0x20DD <= cp <= 0x20E0)
        or (0x20E2 <= cp <= 0x20E4)
        or (0xA670 <= cp <= 0xA672)
    )


def _is_lt_cp(cp: int) -> bool:
    """Exact Unicode 15.0 General_Category=Lt (Titlecase_Letter) predicate."""
    return (
        cp in (0x01C5, 0x01C8, 0x01CB, 0x01F2, 0x1FBC, 0x1FCC, 0x1FFC)
        or (0x1F88 <= cp <= 0x1F8F)
        or (0x1F98 <= cp <= 0x1F9F)
        or (0x1FA8 <= cp <= 0x1FAF)
    )


def _is_han_cp(cp: int) -> bool:
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x323AF)
        or (0x2E80 <= cp <= 0x2FDF)
        or cp in (0x3005, 0x3006, 0x3007)
    )


def _is_hiragana_cp(cp: int) -> bool:
    return 0x3040 <= cp <= 0x309F


def _is_katakana_cp(cp: int) -> bool:
    return (0x30A0 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF66 <= cp <= 0xFF9F)


def _is_hangul_cp(cp: int) -> bool:
    return (
        (0xAC00 <= cp <= 0xD7A3)
        or (0x1100 <= cp <= 0x11FF)
        or (0x3130 <= cp <= 0x318F)
        or (0xA960 <= cp <= 0xA97F)
        or (0xD7B0 <= cp <= 0xD7FF)
    )


def _is_se_asian_continua_cp(cp: int) -> bool:
    return (
        (0x0E00 <= cp <= 0x0E7F)
        or (0x0E80 <= cp <= 0x0EFF)
        or (0x1000 <= cp <= 0x109F)
        or (0x1780 <= cp <= 0x17FF)
        or (0x19E0 <= cp <= 0x19FF)
    )


def _s3_cp_props(cp: int) -> tuple[bool, bool, bool, bool, bool, int]:
    """Return `(is_word_base, is_comb, is_mn, is_lower, is_upper_or_lt, script_class)`."""
    cached = _S3_CP_PROPS_CACHE.get(cp)
    if cached is not None:
        return cached
    if cp < 0x80:
        is_lo = 0x61 <= cp <= 0x7A
        is_up = 0x41 <= cp <= 0x5A
        is_wb = is_lo or is_up or (0x30 <= cp <= 0x39)
        res = (is_wb, False, False, is_lo, is_up, SC_SPACED if is_wb else SC_OTHER)
    else:
        mn = is_mn_cp(cp)
        comb = mn or is_mc_cp(cp) or _is_me_cp(cp)
        al = is_alpha_cp(cp)
        wb = al or is_nd_cp(cp)
        lo = is_lower_cp(cp)
        up_lt = is_upper_cp(cp) or _is_lt_cp(cp)
        if cp == 0x30FC:
            sc = SC_KANA_PROL
        elif _is_han_cp(cp) and (al or cp == 0x3007):
            sc = SC_HAN
        elif _is_hiragana_cp(cp) and al:
            sc = SC_HIRA
        elif _is_katakana_cp(cp) and al:
            sc = SC_KATA
        elif _is_hangul_cp(cp) and al:
            sc = SC_HANGUL
        elif _is_se_asian_continua_cp(cp) and al:
            sc = SC_SE_ASIAN
        elif wb:
            sc = SC_SPACED
        else:
            sc = SC_OTHER
        res = (wb, comb, mn, lo, up_lt, sc)
    if len(_S3_CP_PROPS_CACHE) < 32768:
        _S3_CP_PROPS_CACHE[cp] = res
    return res


def _is_s3_atomic_sc(sc: int) -> bool:
    return sc in (SC_HAN, SC_HANGUL, SC_SE_ASIAN)


def _compatible_s3_script(cur_sc: int, next_sc: int) -> bool:
    if cur_sc == next_sc:
        return True
    if cur_sc in (SC_HIRA, SC_KATA) and next_sc == SC_KANA_PROL:
        return True
    if cur_sc == SC_KANA_PROL and next_sc in (SC_HIRA, SC_KATA):
        return True
    return False


# ---------------------------------------------------------------------------
# Baseline v1 Helpers (100% untouched for v0.1.0 backward compatibility)
# ---------------------------------------------------------------------------


def _v1_char_props(ch: str) -> tuple[bool, bool, bool, bool, int]:
    cached = _V1_CHAR_PROPS_CACHE.get(ch)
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
        is_al = is_alpha_cp(cp)
        is_dg = False
        is_up = is_upper_cp(cp)
        is_lo = is_lower_cp(cp)
        if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F) or (0x1C80 <= cp <= 0x1C8F):
            sc = 1
        elif (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            sc = 2
        else:
            sc = 5
    res = (is_al, is_dg, is_up, is_lo, sc)
    if len(_V1_CHAR_PROPS_CACHE) < 8192:
        _V1_CHAR_PROPS_CACHE[ch] = res
    return res


def lowercase_context_free(token: str, stem_mode: str = "v1") -> str:
    """Context-free Unicode lowercasing matching native Rust (`v1` or `u2`)."""
    if stem_mode == "u2":
        return u2_lowercase_context_free(token)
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


def fnv1a_ngram32(tag: int, data: bytes, ngram_modulo: int = NGRAM_MODULO) -> int:
    """Tagged 32-bit FNV-1a mapped to 1..ngram_modulo (0 reserved for padding)."""
    h = ((FNV32_OFFSET ^ (tag & 0xFF)) * FNV32_PRIME) & MASK32
    for b in data:
        h = ((h ^ b) * FNV32_PRIME) & MASK32
    return (h % ngram_modulo) + 1


def _compute_ngrams12_v1(low: str, ngram_modulo: int = NGRAM_MODULO) -> tuple[int, ...]:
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
        g_tok = fnv1a_ngram32(7, raw, ngram_modulo)
        return (0, 0, 0, 0, 0, g_tok, 0, 0, 0, 0, 0, 0)
    g0 = fnv1a_ngram32(1, raw[offs[0] : offs[2]], ngram_modulo)
    g2 = fnv1a_ngram32(3, raw[offs[m - 2] : offs[m]], ngram_modulo)
    if m < 3:
        g_tok = fnv1a_ngram32(7, raw, ngram_modulo)
        return (g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, 0)
    g1 = fnv1a_ngram32(2, raw[offs[0] : offs[3]], ngram_modulo)
    g3 = fnv1a_ngram32(4, raw[offs[m - 3] : offs[m]], ngram_modulo)
    g4 = fnv1a_ngram32(5, raw[offs[m - 4] : offs[m]], ngram_modulo) if m >= 4 else 0
    out = [g0, g1, g2, g3, g4, 0, 0, 0, 0, 0, 0, 0]
    n_tri = m - 2
    if n_tri <= 7:
        for j in range(n_tri):
            out[5 + j] = fnv1a_ngram32(6, raw[offs[j] : offs[j + 3]], ngram_modulo)
    else:
        span = n_tri - 1
        for j in range(7):
            k = (j * span) // 6
            out[5 + j] = fnv1a_ngram32(6, raw[offs[k] : offs[k + 3]], ngram_modulo)
    return tuple(out)


def hash_token_features(
    token: str,
    stem_mode: str = "v1",
    u2_aux: U2AuxTables | None = None,
    ngram_modulo: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Return (hash_key64_utf8(lowercase(token)), 12 ngram IDs) for `v1` or `u2`."""
    if stem_mode == "u2":
        aux = u2_aux if u2_aux is not None else default_u2_aux_tables()
        mod = U2_NGRAM_MODULO if ngram_modulo is None else ngram_modulo
        low = u2_lowercase_context_free(token)
        return hash_key64_utf8(low.encode("utf-8")), u2_compute_ngrams12(token, aux, ngram_modulo=mod)
    mod = NGRAM_MODULO if ngram_modulo is None else ngram_modulo
    low = lowercase_context_free(token, stem_mode="v1")
    return hash_key64_utf8(low.encode("utf-8")), _compute_ngrams12_v1(low, ngram_modulo=mod)


def compute_ortho12(
    token: str,
    has_internal_conn: bool = False,
    preceded_by_nl_or_colon: bool = False,
    is_punct: bool = False,
    stem_mode: str = "v1",
) -> int:
    """Compute the 12-bit orthography feature ID (0..4095) matching the native engine."""
    if stem_mode == "u2":
        return u2_compute_ortho12(token, has_internal_conn, preceded_by_nl_or_colon, is_punct=is_punct)

    if is_punct or (len(token) == 1 and not (_v1_char_props(token)[0] or _v1_char_props(token)[1])):
        cp = ord(token[0]) if token else 0
        psub = _V1_PUNCT_SUBCLASS.get(cp, 7)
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
        is_al, is_dg, is_up, is_lo, sc = _v1_char_props(ch)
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
    pilots: np.ndarray          # [num_buckets] uint16
    slot_fps: np.ndarray        # [num_slots] int32 (u32 bit patterns)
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

    def lookup(self, token: str, stem_mode: str = "v1") -> tuple[int, bool]:
        """Lookup lowercase UTF-8 token in the MPHF table."""
        h64 = hash_key64_utf8(lowercase_context_free(token, stem_mode=stem_mode).encode("utf-8"))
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
        stem_mode: str = "v1",
    ) -> PtrHashTable:
        """Build a collision-free PtrHash table for a vocabulary of unique lowercase tokens."""
        if num_buckets <= 0 or (num_buckets & (num_buckets - 1)) != 0:
            raise ValueError(f"num_buckets must be power of two, got {num_buckets}")
        b_shift = 64 - int(math.log2(num_buckets))
        b_mask = num_buckets - 1

        seen_hashes: set[int] = set()
        buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(num_buckets)]
        for idx, raw_w in enumerate(words):
            low_w = lowercase_context_free(raw_w, stem_mode=stem_mode)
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


def _is_v1_word_base(ch: str) -> bool:
    is_al, is_dg, _, _, _ = _v1_char_props(ch)
    return is_al or is_dg


def _is_v1_word_cont(ch: str) -> bool:
    cp = ord(ch)
    if 0x0300 <= cp <= 0x036F:
        return True
    is_al, is_dg, _, _, _ = _v1_char_props(ch)
    return is_al or is_dg


def _scan_tokens_v1(text: str, ngram_modulo: int = NGRAM_MODULO) -> list[tuple[int, int, int, tuple[int, ...], int]]:
    """Exact baseline v1 `S0` pre-tokenizer & feature scanner."""
    n = len(text)
    out: list[tuple[int, int, int, tuple[int, ...], int]] = []
    i = 0
    prev_was_colon = False
    at_doc_start = True

    while i < n:
        saw_nl = False
        while i < n and _is_whitespace_cp(ord(text[i])):
            if _is_newline_cp(ord(text[i])):
                saw_nl = True
            i += 1
        if i >= n:
            break

        tok_start = i
        preceded_by_nl_or_colon = at_doc_start or saw_nl or prev_was_colon
        at_doc_start = False

        ch0 = text[i]
        if not _is_v1_word_base(ch0):
            tok_end = i + 1
            seg = text[tok_start:tok_end]
            h64, ngs = hash_token_features(seg, stem_mode="v1", ngram_modulo=ngram_modulo)
            oid = compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=True, stem_mode="v1")
            out.append((tok_start, tok_end, h64, ngs, oid))
            prev_was_colon = ch0 == ":"
            i = tok_end
            continue

        i += 1
        while i < n and _is_v1_word_cont(text[i]):
            i += 1

        has_conn = False
        while i < n:
            c_ch = text[i]
            if c_ch in ("-", "\u2011"):
                if i + 1 < n and _is_v1_word_base(text[i + 1]):
                    has_conn = True
                    i += 2
                    while i < n and _is_v1_word_cont(text[i]):
                        i += 1
                    continue
                break
            if c_ch in ("'", "\u2019", "\u02bc"):
                if i + 1 < n and _v1_char_props(text[i + 1])[0]:
                    j = i + 2
                    while j < n and _is_v1_word_cont(text[j]):
                        j += 1
                    if (j - (i + 1)) == 1 and text[i + 1] in _V1_EN_SINGLE_CLITICS:
                        break
                    has_conn = True
                    i = j
                    continue
                break
            if c_ch == "." and text[i - 1] in _DECIMAL_DIGITS and i + 1 < n and text[i + 1] in _DECIMAL_DIGITS:
                i += 2
                while i < n and _is_v1_word_cont(text[i]):
                    i += 1
                continue
            break

        seg = text[tok_start:i]
        h64, ngs = hash_token_features(seg, stem_mode="v1", ngram_modulo=ngram_modulo)
        oid = compute_ortho12(seg, has_conn, preceded_by_nl_or_colon, is_punct=False, stem_mode="v1")
        out.append((tok_start, i, h64, ngs, oid))
        prev_was_colon = False

    return out


def _scan_tokens_u2(
    text: str,
    u2_aux: U2AuxTables | None = None,
    ngram_modulo: int = U2_NGRAM_MODULO,
) -> list[tuple[int, int, int, tuple[int, ...], int]]:
    """Universal `S3_universal_grapheme` + 4-Axiom `U2-Stem v2` scanner (0 word/suffix lists, 0 regexes)."""
    aux = u2_aux if u2_aux is not None else default_u2_aux_tables()
    n = len(text)
    out: list[tuple[int, int, int, tuple[int, ...], int]] = []
    i = 0
    prev_was_colon = False
    at_doc_start = True

    while i < n:
        saw_nl = False
        while i < n:
            cp = ord(text[i])
            if _is_whitespace_cp(cp):
                if _is_newline_cp(cp):
                    saw_nl = True
                i += 1
            elif _is_bidi_format_cp(cp) or _is_joiner_cp(cp):
                i += 1
            else:
                break
        if i >= n:
            break

        tok_start = i
        preceded_by_nl_or_colon = at_doc_start or saw_nl or prev_was_colon
        at_doc_start = False

        cp0 = ord(text[i])
        wb0, _, _, lo0, up0, sc0 = _s3_cp_props(cp0)

        # 2. Non-word base (punctuation, symbols, standalone marks, or U+3007/radicals)
        if not wb0:
            i += 1
            while i < n:
                _, comb_m, _, _, _, _ = _s3_cp_props(ord(text[i]))
                if comb_m:
                    i += 1
                else:
                    break
            seg = text[tok_start:i]
            h64 = hash_key64_utf8(u2_lowercase_context_free(seg).encode("utf-8"))
            ngs = u2_compute_ngrams12(seg, aux, ngram_modulo=ngram_modulo)
            is_pnc = not _is_cjk_hanzi_cp(cp0)
            oid = u2_compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=is_pnc)
            out.append((tok_start, i, h64, ngs, oid))
            prev_was_colon = cp0 == 0x3A
            continue

        # 3. Atomic script cluster (CJK Han, Hangul, Thai/Lao/Myanmar/Khmer): 1 base + trailing Mn/Mc/Me
        if _is_s3_atomic_sc(sc0):
            i += 1
            while i < n:
                _, comb_m, _, _, _, _ = _s3_cp_props(ord(text[i]))
                if comb_m:
                    i += 1
                else:
                    break
            seg = text[tok_start:i]
            h64 = hash_key64_utf8(u2_lowercase_context_free(seg).encode("utf-8"))
            ngs = u2_compute_ngrams12(seg, aux, ngram_modulo=ngram_modulo)
            oid = u2_compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=False)
            out.append((tok_start, i, h64, ngs, oid))
            prev_was_colon = False
            continue

        # 4. Contiguous word run (respecting East/SE-Asian script boundaries, marks, ZWNJ/ZWJ, bidi)
        cur_sc = sc0
        prev_is_mn = False
        seg_has_lower = lo0
        seg_has_upper = up0
        i += 1
        while i < n:
            cp_n = ord(text[i])
            wb_n, comb_n, mn_n, lo_n, up_n, sc_n = _s3_cp_props(cp_n)
            if comb_n:
                prev_is_mn = mn_n
                i += 1
                continue

            if _is_joiner_cp(cp_n):
                if i + 1 < n:
                    wb_a, comb_a, _, _, _, sc_a = _s3_cp_props(ord(text[i + 1]))
                    if comb_a or (wb_a and (not _is_s3_atomic_sc(sc_a)) and _compatible_s3_script(cur_sc, sc_a)):
                        prev_is_mn = False
                        i += 1
                        continue
                if prev_is_mn:
                    prev_is_mn = False
                    i += 1
                    continue
                break

            if _is_bidi_format_cp(cp_n):
                if i + 1 < n:
                    wb_a, comb_a, _, _, _, sc_a = _s3_cp_props(ord(text[i + 1]))
                    if comb_a or (wb_a and (not _is_s3_atomic_sc(sc_a)) and _compatible_s3_script(cur_sc, sc_a)):
                        i += 1
                        continue
                break

            if (not wb_n) or _is_s3_atomic_sc(sc_n) or (not _compatible_s3_script(cur_sc, sc_n)):
                break
            if sc_n != SC_KANA_PROL:
                cur_sc = sc_n
            if lo_n:
                seg_has_lower = True
            elif up_n:
                seg_has_upper = True
            prev_is_mn = False
            i += 1

        # 5. Internal connectors (hyphen, apostrophe with Ll'Lu & n_base==1 rules, decimal dot)
        has_conn = False
        while i < n:
            c_ch = text[i]
            if c_ch in ("-", "\u2011"):
                if i + 1 < n:
                    wb_n, _, _, lo_n, up_n, sc_n = _s3_cp_props(ord(text[i + 1]))
                    if wb_n and (not _is_s3_atomic_sc(sc_n)) and _compatible_s3_script(cur_sc, sc_n):
                        has_conn = True
                        if lo_n:
                            seg_has_lower = True
                        elif up_n:
                            seg_has_upper = True
                        i += 2
                        while i < n:
                            wb_m, comb_m, _, lo_m, up_m, sc_m = _s3_cp_props(ord(text[i]))
                            if comb_m:
                                i += 1
                                continue
                            if wb_m and (not _is_s3_atomic_sc(sc_m)) and _compatible_s3_script(cur_sc, sc_m):
                                if lo_m:
                                    seg_has_lower = True
                                elif up_m:
                                    seg_has_upper = True
                                i += 1
                                continue
                            break
                        continue
                break

            if c_ch in ("'", "\u2019", "\u02bc"):
                if i + 1 < n:
                    cp_n = ord(text[i + 1])
                    _, _, _, lo_n, up_n, sc_n = _s3_cp_props(cp_n)
                    if seg_has_lower and (not seg_has_upper) and up_n:
                        break
                    if is_alpha_cp(cp_n) and (not _is_s3_atomic_sc(sc_n)) and _compatible_s3_script(cur_sc, sc_n):
                        j = i + 2
                        n_base = 1
                        post_has_lower = lo_n
                        post_has_upper = up_n
                        while j < n:
                            wb_m, comb_m, _, lo_m, up_m, sc_m = _s3_cp_props(ord(text[j]))
                            if comb_m:
                                j += 1
                                continue
                            if wb_m and (not _is_s3_atomic_sc(sc_m)) and _compatible_s3_script(cur_sc, sc_m):
                                n_base += 1
                                if lo_m:
                                    post_has_lower = True
                                elif up_m:
                                    post_has_upper = True
                                j += 1
                                continue
                            break
                        if n_base == 1:
                            break
                        has_conn = True
                        if post_has_lower:
                            seg_has_lower = True
                        if post_has_upper:
                            seg_has_upper = True
                        i = j
                        continue
                break

            if (
                c_ch == "."
                and (0x30 <= ord(text[i - 1]) <= 0x39)
                and i + 1 < n
                and (0x30 <= ord(text[i + 1]) <= 0x39)
            ):
                i += 2
                while i < n:
                    wb_m, comb_m, _, lo_m, up_m, sc_m = _s3_cp_props(ord(text[i]))
                    if comb_m or (wb_m and (not _is_s3_atomic_sc(sc_m)) and _compatible_s3_script(cur_sc, sc_m)):
                        if lo_m:
                            seg_has_lower = True
                        elif up_m:
                            seg_has_upper = True
                        i += 1
                    else:
                        break
                continue
            break

        seg = text[tok_start:i]
        h64 = hash_key64_utf8(u2_lowercase_context_free(seg).encode("utf-8"))
        ngs = u2_compute_ngrams12(seg, aux, ngram_modulo=ngram_modulo)
        oid = u2_compute_ortho12(seg, has_conn, preceded_by_nl_or_colon, is_punct=False)
        out.append((tok_start, i, h64, ngs, oid))
        prev_was_colon = False

    return out


def scan_tokens(
    text: str,
    stem_mode: str = "v1",
    u2_aux: U2AuxTables | None = None,
    ngram_modulo: int | None = None,
) -> list[tuple[int, int, int, tuple[int, ...], int]]:
    """Tokenize text into `(char_start, char_end, hash64, ngrams12, ortho12)` matching native Rust."""
    if stem_mode == "u2":
        mod = U2_NGRAM_MODULO if ngram_modulo is None else ngram_modulo
        return _scan_tokens_u2(text, u2_aux=u2_aux, ngram_modulo=mod)
    mod = NGRAM_MODULO if ngram_modulo is None else ngram_modulo
    return _scan_tokens_v1(text, ngram_modulo=mod)


def tokenize_spans(text: str, stem_mode: str = "v1") -> list[tuple[int, int]]:
    """Return `[(char_start, char_end), ...]` token character spans."""
    return [(s, e) for s, e, _, _, _ in scan_tokens(text, stem_mode=stem_mode)]


def encode_text_with_mphf(
    text: str,
    mphf: PtrHashTable,
    max_words: int = 192,
    stride: int = 160,
    stem_mode: str = "v1",
    u2_aux: U2AuxTables | None = None,
    ngram_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Encode arbitrary UTF-8 document into strided model windows ready for FlashDeltaSemiCRF."""
    ng_mod = (ngram_vocab_size - 1) if ngram_vocab_size is not None else (
        U2_NGRAM_MODULO if stem_mode == "u2" else NGRAM_MODULO
    )
    toks = scan_tokens(text, stem_mode=stem_mode, u2_aux=u2_aux, ngram_modulo=ng_mod)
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
