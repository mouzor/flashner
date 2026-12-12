"""U2-Stem: Universal Unicode Algebraic Stem (zero external runtime deps, < 64 KB aux tables).

Implements the dual-channel U2-Stem representation:
  - Channel 1: Collision-free UTF-8 PtrHash MPHF lexicon (`u8` zp=128 or `u4` zp=8 row quantization)
  - Channel 2: 4-Axiom structural-phonetic sub-token 12-gram features (with rich multi-slot `m == 1`
               Hangul Jamo & CJK Main/Ext-A atom expansion) + universal 12-bit `ortho12` (`4,096` IDs)

Deterministic zero-dep parity:
  Uses version-pinned Unicode 15.0 interval/lowercase tables (`u2_unicode_data.py`) + `< 58 KB`
  auxiliary binary tables (`tables/`), guaranteeing 100% bit-exact parity with zero-crate Rust.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .katana_tables import (
    CJK_COUNT,
    CJK_END,
    CJK_START,
    EXTA_COUNT,
    EXTA_END,
    EXTA_START,
    FNV32_OFFSET,
    FNV32_PRIME,
    FNV64_OFFSET,
    FNV64_PRIME,
    GOLDEN64,
    KIND_CJK_EXTA_1CHAR,
    KIND_CJK_MAIN_1CHAR,
    KIND_GENERAL,
    KIND_HANGUL_1SYL,
    MASK32,
    MASK64,
    TAG_BRAHMIC,
    TAG_CJK_DIS,
    TAG_CJK_EXTA_HI,
    TAG_CJK_EXTA_LO,
    TAG_CJK_PHON,
    TAG_CJK_RAD,
    TAG_HANGUL_L,
    TAG_HANGUL_T,
    TAG_HANGUL_V,
    _ABJAD_CANON,
    _MALAYALAM_CHILLU_BASE,
    _PUNCT_SUBCLASS,
    _is_bidi_or_bom_cf,
    _is_cjk_hanzi_cp,
    _is_non_brahmic_mn,
    lowercase_context_free,
    mark_atom_hash8,
)
from .u2_unicode_data import (
    is_alpha_cp,
    is_lower_cp,
    is_mc_cp,
    is_mn_cp,
    is_nd_cp,
    is_upper_cp,
    lowercase_cp_u15,
)

NUM_NGRAMS = 12
ORTHO_VOCAB_SIZE = 4096


@dataclass
class U2AuxTables:
    """Compact (< 58 KB) binary auxiliary tables for Axiom 1 (NFD+Stroke) and Axiom 4 (CJK+ExtA)."""

    cjk_lo: np.ndarray      # uint16[20992] (41,984 B)
    cjk_hi: np.ndarray      # uint8[10496]  (10,496 B)
    exta_start: np.ndarray  # uint16[222]   (   444 B)
    exta_rad: np.ndarray    # uint8[222]    (   222 B)
    nfd_cp: np.ndarray      # uint16[1128]  ( 2,256 B)
    nfd_base: np.ndarray    # uint16[1128]  ( 2,256 B)
    nfd_mark: np.ndarray    # uint8[1128]   ( 1,128 B)

    def __post_init__(self) -> None:
        self._nfd_cp_list = self.nfd_cp.tolist()
        self._exta_start_list = self.exta_start.tolist()

    @classmethod
    def load_dir(cls, tables_dir: Path) -> U2AuxTables:
        return cls(
            cjk_lo=np.frombuffer((tables_dir / "u2_cjk_lo.bin").read_bytes(), dtype=np.uint16),
            cjk_hi=np.frombuffer((tables_dir / "u2_cjk_hi.bin").read_bytes(), dtype=np.uint8),
            exta_start=np.frombuffer((tables_dir / "u2_exta_start.bin").read_bytes(), dtype=np.uint16),
            exta_rad=np.frombuffer((tables_dir / "u2_exta_rad.bin").read_bytes(), dtype=np.uint8),
            nfd_cp=np.frombuffer((tables_dir / "u2_nfd_cp.bin").read_bytes(), dtype=np.uint16),
            nfd_base=np.frombuffer((tables_dir / "u2_nfd_base.bin").read_bytes(), dtype=np.uint16),
            nfd_mark=np.frombuffer((tables_dir / "u2_nfd_mark.bin").read_bytes(), dtype=np.uint8),
        )

    def total_bytes(self) -> int:
        return (
            self.cjk_lo.nbytes
            + self.cjk_hi.nbytes
            + self.exta_start.nbytes
            + self.exta_rad.nbytes
            + self.nfd_cp.nbytes
            + self.nfd_base.nbytes
            + self.nfd_mark.nbytes
        )

    def lookup_cjk(self, cp: int) -> tuple[int, int, int]:
        """O(1) lookup returning (rad8 0..214, phon7 0..127, dis5 0..31)."""
        idx = cp - CJK_START
        lo = int(self.cjk_lo[idx])
        hi_byte = int(self.cjk_hi[idx >> 1])
        hi4 = (hi_byte & 0x0F) if ((idx & 1) == 0) else ((hi_byte >> 4) & 0x0F)
        code = lo | (hi4 << 16)
        rad8 = code & 0xFF
        phon7 = (code >> 8) & 0x7F
        dis5 = (code >> 15) & 0x1F
        return rad8, phon7, dis5

    def lookup_exta_rad(self, cp: int) -> int:
        """O(log 222) RLE lookup returning exact Kangxi radical (1..214) for U+3400..U+4DBF."""
        off = cp - EXTA_START
        idx = bisect.bisect_right(self._exta_start_list, off) - 1
        return int(self.exta_rad[idx]) if idx >= 0 else 0

    def lookup_nfd(self, cp: int) -> tuple[int, int] | None:
        """O(log N) binary search over BMP NFD+Stroke table returning (base_cp, mark_acc_u8)."""
        if cp > 0xFFFF:
            return None
        pos = bisect.bisect_left(self._nfd_cp_list, cp)
        if pos < len(self._nfd_cp_list) and self._nfd_cp_list[pos] == cp:
            return int(self.nfd_base[pos]), int(self.nfd_mark[pos])
        return None


def hash_key64_utf8(data: bytes) -> int:
    h = FNV64_OFFSET
    for b in data:
        h = ((h ^ b) * FNV64_PRIME) & MASK64
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & MASK64
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & MASK64
    return (h ^ (h >> 31)) & MASK64


def fnv1a_ngram32(tag: int, data: bytes, ngram_modulo: int = 65535) -> int:
    h = ((FNV32_OFFSET ^ (tag & 0xFF)) * FNV32_PRIME) & MASK32
    for b in data:
        h = ((h ^ b) * FNV32_PRIME) & MASK32
    return (h % ngram_modulo) + 1


def u2_decompose_units_ex(token: str, aux: U2AuxTables) -> tuple[list[bytes], int, int]:
    """Decompose token into (units, mark_sig_u32, atom_kind) with abelian NFC/NFD invariance."""
    low_cps: list[int] = []
    for ch in token:
        low_cps.extend(lowercase_cp_u15(ord(ch)))

    units: list[bytes] = []
    mark_sig = 0
    n_semantic_atoms = 0
    first_atom_kind = KIND_GENERAL

    def mix_mark(val: int) -> None:
        nonlocal mark_sig
        mark_sig = ((mark_sig * 131) ^ (val & 0xFFFF)) & MASK32
        if mark_sig == 0:
            mark_sig = 1

    i = 0
    n = len(low_cps)
    while i < n:
        cp = low_cps[i]

        # Strip invisible Bidi/BOM format controls cleanly
        if _is_bidi_or_bom_cf(cp):
            i += 1
            continue

        # Joiners ZWNJ (U+200C) and ZWJ (U+200D): preserve base cluster adjacency, record in mark_sig
        if cp == 0x200C or cp == 0x200D:
            mix_mark(mark_atom_hash8(cp))
            i += 1
            continue

        # Axiom 3a: Precomposed Hangul Syllables (U+AC00..U+D7A3, 0 KB table)
        if 0xAC00 <= cp <= 0xD7A3:
            s = cp - 0xAC00
            l_id = s // 588
            v_id = (s % 588) // 28
            t_id = s % 28
            units.append(bytes((TAG_HANGUL_L, l_id)))
            units.append(bytes((TAG_HANGUL_V, v_id)))
            units.append(bytes((TAG_HANGUL_T, t_id)))
            n_semantic_atoms += 1
            first_atom_kind = KIND_HANGUL_1SYL
            i += 1
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mix_mark(acc if acc != 0 else 1)
            continue

        # Axiom 3b: NFD Conjoining Hangul Jamo (U+1100..U+1112 + U+1161..U+1175 [+ U+11A8..U+11C2])
        if 0x1100 <= cp <= 0x1112 and (i + 1) < n and (0x1161 <= low_cps[i + 1] <= 0x1175):
            l_id = cp - 0x1100
            v_id = low_cps[i + 1] - 0x1161
            i += 2
            if i < n and (0x11A8 <= low_cps[i] <= 0x11C2):
                t_id = low_cps[i] - 0x11A7
                i += 1
            else:
                t_id = 0
            units.append(bytes((TAG_HANGUL_L, l_id)))
            units.append(bytes((TAG_HANGUL_V, v_id)))
            units.append(bytes((TAG_HANGUL_T, t_id)))
            n_semantic_atoms += 1
            first_atom_kind = KIND_HANGUL_1SYL
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mix_mark(acc if acc != 0 else 1)
            continue

        # Axiom 4a: CJK Unified Ideographs Main Block (U+4E00..U+9FFF, 51.25 KB LUT)
        if CJK_START <= cp <= CJK_END:
            rad8, phon7, dis5 = aux.lookup_cjk(cp)
            units.append(bytes((TAG_CJK_RAD, rad8)))
            units.append(bytes((TAG_CJK_PHON, phon7)))
            units.append(bytes((TAG_CJK_DIS, dis5)))
            n_semantic_atoms += 1
            first_atom_kind = KIND_CJK_MAIN_1CHAR
            i += 1
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mix_mark(acc if acc != 0 else 1)
            continue

        # Axiom 4b: CJK Extension A (U+3400..U+4DBF, 666 B exact radical RLE + 13-bit bijective offset)
        if EXTA_START <= cp <= EXTA_END:
            rad8 = aux.lookup_exta_rad(cp)
            off13 = cp - EXTA_START
            hi7 = (off13 >> 6) & 0x7F
            lo6 = off13 & 0x3F
            units.append(bytes((TAG_CJK_RAD, rad8)))
            units.append(bytes((TAG_CJK_EXTA_HI, hi7)))
            units.append(bytes((TAG_CJK_EXTA_LO, lo6)))
            n_semantic_atoms += 1
            first_atom_kind = KIND_CJK_EXTA_1CHAR
            i += 1
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mix_mark(acc if acc != 0 else 1)
            continue

        # Axiom 2a: Brahmic mod 0x80 Isomorphism (U+0900..U+0D7F; Sinhala U+0D80 excluded!)
        if 0x0900 <= cp <= 0x0D7F:
            if cp == 0x09CE:  # Bengali Khanda-Ta (ৎ) == ta (0x24) + virama (0x4D)
                units.append(bytes((TAG_BRAHMIC, 0x24)))
                units.append(bytes((TAG_BRAHMIC, 0x4D)))
                mix_mark(mark_atom_hash8(0x09CE))
                n_semantic_atoms += 2
                i += 1
                continue
            if cp in _MALAYALAM_CHILLU_BASE:
                units.append(bytes((TAG_BRAHMIC, _MALAYALAM_CHILLU_BASE[cp])))
                units.append(bytes((TAG_BRAHMIC, 0x4D)))
                mix_mark(mark_atom_hash8(cp))
                n_semantic_atoms += 2
                i += 1
                continue
            if (cp & 0x7F) == 0x3C:  # Standalone/stray Nukta
                mix_mark(mark_atom_hash8(0x093C))
                i += 1
                continue
            # Check canonical Nukta precomposed consonant (e.g. ड़ U+095C, ড় U+09DC, ଡ଼ U+0B5C)
            nfd_hit = aux.lookup_nfd(cp)
            if nfd_hit is not None:
                base_cp, acc = nfd_hit
                had_m = True
            else:
                base_cp, acc = cp, 0
                had_m = False
            i += 1
            # Absorb any trailing Indic Nukta (offset 0x3C) so precomposed ड़ == decomposed ड + ़!
            while i < n and (0x0900 <= low_cps[i] <= 0x0D7F) and ((low_cps[i] & 0x7F) == 0x3C):
                acc = (acc + mark_atom_hash8(0x093C)) & 0xFF
                had_m = True
                i += 1
            units.append(bytes((TAG_BRAHMIC, base_cp & 0x7F)))
            if had_m:
                mix_mark(acc if acc != 0 else 1)
            n_semantic_atoms += 1
            first_atom_kind = KIND_GENERAL
            continue

        # Axiom 2b: Arabic Tatweel
        if cp == 0x0640:
            mix_mark(mark_atom_hash8(0x0640))
            i += 1
            continue

        # Unattached leading combining Mn marks
        if _is_non_brahmic_mn(cp):
            acc = 0
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                i += 1
            mix_mark(acc if acc != 0 else 1)
            continue

        # Axiom 1 (NFD + Stroke/Bar/Dotless) + Axiom 2b (_ABJAD_CANON) + Abelian trailing Mn accumulator
        nfd_hit = aux.lookup_nfd(cp)
        if nfd_hit is not None:
            base_cp, acc = nfd_hit
            had_m = True
        else:
            base_cp, acc = cp, 0
            had_m = False

        if base_cp in _ABJAD_CANON:
            ab_base, ab_tag = _ABJAD_CANON[base_cp]
            base_cp = ab_base
            acc = (acc + ab_tag) & 0xFF
            had_m = True

        i += 1
        while i < n and _is_non_brahmic_mn(low_cps[i]):
            acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
            had_m = True
            i += 1

        units.append(chr(base_cp).encode("utf-8"))
        if had_m:
            mix_mark(acc if acc != 0 else 1)
        n_semantic_atoms += 1
        first_atom_kind = KIND_GENERAL

    atom_kind = first_atom_kind if n_semantic_atoms == 1 else KIND_GENERAL
    return units, mark_sig, atom_kind


def u2_decompose_units(token: str, aux: U2AuxTables) -> tuple[list[bytes], int]:
    """Return (units, mark_sig_u32) for token."""
    units, mark_sig, _ = u2_decompose_units_ex(token, aux)
    return units, mark_sig


def u2_compute_ngrams12(token: str, aux: U2AuxTables, ngram_modulo: int = 65535) -> tuple[int, ...]:
    """Compute 12 universal structural-phonetic sub-token n-gram IDs (with rich m == 1 atom slots)."""
    units, mark_sig, atom_kind = u2_decompose_units_ex(token, aux)
    m = len(units)
    if m == 0:
        if mark_sig != 0:
            ms = fnv1a_ngram32(8, mark_sig.to_bytes(4, "little"), ngram_modulo)
            return (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ms)
        return (0,) * NUM_NGRAMS

    mark_slot = fnv1a_ngram32(8, mark_sig.to_bytes(4, "little"), ngram_modulo) if mark_sig != 0 else 0

    # Specialized rich multi-slot expansion for single-syllable Hangul atoms (m_chars == 1 -> 10/12 active slots!)
    if atom_kind == KIND_HANGUL_1SYL and m == 3:
        u_l, u_v, u_t = units[0], units[1], units[2]
        l_id, v_id, t_id = u_l[1], u_v[1], u_t[1]
        u_lvt = u_l + u_v + u_t
        return (
            fnv1a_ngram32(1, u_l + u_v, ngram_modulo),                        # slot 0: (L, V) prefix-compatible
            fnv1a_ngram32(2, u_lvt, ngram_modulo),                            # slot 1: (L, V, T) prefix-3
            fnv1a_ngram32(3, u_v + u_t, ngram_modulo),                        # slot 2: (V, T) rime suffix-2
            fnv1a_ngram32(4, u_lvt, ngram_modulo),                            # slot 3: (L, V, T) suffix-3
            fnv1a_ngram32(9, u_l + u_t, ngram_modulo),                        # slot 4: (L, T) consonant skeleton
            fnv1a_ngram32(6, u_lvt, ngram_modulo),                            # slot 5: (L, V, T) interior trigram
            fnv1a_ngram32(10, u_l, ngram_modulo),                             # slot 6: onset L Jamo unigram
            fnv1a_ngram32(11, u_v, ngram_modulo),                             # slot 7: nucleus V Jamo unigram
            fnv1a_ngram32(12, u_t, ngram_modulo),                             # slot 8: coda T Jamo unigram
            fnv1a_ngram32(20, bytes((1 if t_id > 0 else 0, v_id)), ngram_modulo),  # slot 9: batchim + vowel allomorphy
            0,
            mark_slot,
        )

    # Specialized rich multi-slot expansion for 1-char CJK Main Hanzi atoms (U+4E00..U+9FFF -> 10-11/12 active slots!)
    if atom_kind == KIND_CJK_MAIN_1CHAR and m == 3:
        u_rad, u_phon, u_dis = units[0], units[1], units[2]
        rad8, phon7, dis5 = u_rad[1], u_phon[1], u_dis[1]
        phon_base5 = phon7 & 0x1F
        u_rpd = u_rad + u_phon + u_dis
        return (
            fnv1a_ngram32(1, u_rad + u_phon, ngram_modulo),                   # slot 0: (rad, phon7) prefix-2
            fnv1a_ngram32(2, u_rpd, ngram_modulo),                            # slot 1: canonical char prefix-3
            fnv1a_ngram32(3, u_phon + u_dis, ngram_modulo),                   # slot 2: (phon7, dis5) suffix-2
            fnv1a_ngram32(4, u_rpd, ngram_modulo),                            # slot 3: canonical char suffix-3
            fnv1a_ngram32(13, bytes((rad8, phon_base5)), ngram_modulo),       # slot 4: phono-semantic (rad8, phon_base5)
            fnv1a_ngram32(6, u_rpd, ngram_modulo),                            # slot 5: canonical char interior-3
            fnv1a_ngram32(14, u_rad, ngram_modulo),                           # slot 6: pure Kangxi radical (1..214)
            fnv1a_ngram32(15, u_phon, ngram_modulo),                          # slot 7: tonal syllable bucket phon7
            fnv1a_ngram32(16, bytes((phon_base5,)), ngram_modulo) if phon_base5 != 0 else 0,  # slot 8: toneless reading
            fnv1a_ngram32(17, u_rad + u_dis, ngram_modulo),                   # slot 9: radical + residual shape
            fnv1a_ngram32(18, bytes((rad8, dis5 >> 2)), ngram_modulo),        # slot 10: coarse radical + stroke band
            mark_slot,
        )

    # Specialized rich multi-slot expansion for 1-char CJK Extension A atoms (U+3400..U+4DBF -> 8/12 active slots!)
    if atom_kind == KIND_CJK_EXTA_1CHAR and m == 3:
        u_rad, u_hi, u_lo = units[0], units[1], units[2]
        u_all = u_rad + u_hi + u_lo
        return (
            fnv1a_ngram32(1, u_rad + u_hi, ngram_modulo),                     # slot 0: (rad, block_hi)
            fnv1a_ngram32(2, u_all, ngram_modulo),                            # slot 1: exact Ext-A char prefix-3
            fnv1a_ngram32(3, u_hi + u_lo, ngram_modulo),                      # slot 2: exact 13-bit Ext-A offset
            fnv1a_ngram32(4, u_all, ngram_modulo),                            # slot 3: exact Ext-A char suffix-3
            0,
            fnv1a_ngram32(6, u_all, ngram_modulo),                            # slot 5: exact Ext-A char interior-3
            fnv1a_ngram32(14, u_rad, ngram_modulo),                           # slot 6: SHARED Kangxi radical with Main CJK!
            fnv1a_ngram32(19, u_hi, ngram_modulo),                            # slot 7: 64-char radical-stroke neighborhood
            0,
            fnv1a_ngram32(17, u_rad + u_hi, ngram_modulo),                    # slot 9: radical + stroke neighborhood
            0,
            mark_slot,
        )

    offs = [0]
    acc = 0
    for u in units:
        acc += len(u)
        offs.append(acc)
    raw = b"".join(units)

    if m == 1:
        g0 = fnv1a_ngram32(1, raw, ngram_modulo)
        g2 = fnv1a_ngram32(3, raw, ngram_modulo)
        g_tok = fnv1a_ngram32(7, raw, ngram_modulo)
        return (g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, mark_slot)

    g0 = fnv1a_ngram32(1, raw[offs[0] : offs[2]], ngram_modulo)
    g2 = fnv1a_ngram32(3, raw[offs[m - 2] : offs[m]], ngram_modulo)
    if m == 2:
        g_tok = fnv1a_ngram32(7, raw, ngram_modulo)
        u0_h = fnv1a_ngram32(10, raw[offs[0] : offs[1]], ngram_modulo)
        u1_h = fnv1a_ngram32(11, raw[offs[1] : offs[2]], ngram_modulo)
        return (g0, 0, g2, 0, 0, g_tok, u0_h, u1_h, 0, 0, 0, mark_slot)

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

    if mark_slot != 0:
        out[11] = mark_slot
    return tuple(out)


def _first_visible_cp(token: str) -> int:
    for ch in token:
        cp = ord(ch)
        if not _is_bidi_or_bom_cf(cp):
            return cp
    return ord(token[0]) if token else 0


def u2_compute_ortho12(
    token: str,
    has_internal_conn: bool = False,
    preceded_by_nl_or_colon: bool = False,
    is_punct: bool = False,
) -> int:
    """Compute universal 12-bit orthography + script + directionality ID (0..4095)."""
    if is_punct:
        cp0 = _first_visible_cp(token)
        psub = _PUNCT_SUBCLASS.get(cp0, 7)
        return (psub << 6) | ((1 if preceded_by_nl_or_colon else 0) << 11)

    n_cyr_plain = n_cyr_ext = 0
    n_lat_ascii = n_lat_dia = 0
    n_hanzi = n_hangul = n_kana = 0
    n_arab = n_heb = 0
    n_indic_m80 = n_se_abugida = n_other_alpha = 0
    n_ascii_digit = n_uni_digit = 0
    n_upper = n_lower = 0
    n_base_chars = 0
    has_comb_dia = False
    has_rtl_mn = False
    first_alpha_seen = False
    first_alpha_upper = False
    upper_after_non_conn = False
    prev_was_conn = False

    for ch in token:
        cp = ord(ch)
        if _is_bidi_or_bom_cf(cp) or cp == 0x200C or cp == 0x200D or cp == 0x0640:
            continue

        # Non-Brahmic, non-SE-Asian combining Mn marks do not increment n_base_chars
        if (
            not (
                (0x0900 <= cp <= 0x0D7F)
                or (0x0E00 <= cp <= 0x0EFF)
                or (0x1000 <= cp <= 0x109F)
                or (0x1780 <= cp <= 0x17FF)
            )
            and is_mn_cp(cp)
        ):
            if (0x0591 <= cp <= 0x05C7) or (0x0610 <= cp <= 0x061A) or (0x064B <= cp <= 0x06ED):
                # Exclude Arabic hamza/madda components (0653..0655) so NFC 'إ' == NFD 'ا+0655'!
                if cp not in (0x0653, 0x0654, 0x0655):
                    has_rtl_mn = True
            else:
                has_comb_dia = True
            continue

        # Indic & SE-Asian combining marks (Mn/Mc) belong to their scripts without inflating n_base_chars if Mn
        if (0x0900 <= cp <= 0x0D7F) and (is_mn_cp(cp) or is_mc_cp(cp)):
            if is_mc_cp(cp):
                n_base_chars += 1
            n_indic_m80 += 1
            prev_was_conn = False
            continue
        if ((0x0E00 <= cp <= 0x0EFF) or (0x1000 <= cp <= 0x109F) or (0x1780 <= cp <= 0x17FF)) and (
            is_mn_cp(cp) or is_mc_cp(cp)
        ):
            if is_mc_cp(cp):
                n_base_chars += 1
            n_se_abugida += 1
            prev_was_conn = False
            continue

        # Hangul NFD Conjoining V/T Jamo (0x1160..0x11FF) attach to preceding L Jamo so NFC == NFD length!
        if 0x1160 <= cp <= 0x11FF:
            n_hangul += 1
            prev_was_conn = False
            continue

        n_base_chars += 1
        if _is_cjk_hanzi_cp(cp):
            n_hanzi += 1
            first_alpha_seen = True
            prev_was_conn = False
            continue

        is_al = is_alpha_cp(cp)
        is_dg = is_nd_cp(cp)
        is_up = is_upper_cp(cp)
        is_lo = is_lower_cp(cp)

        if is_al:
            if 0x0410 <= cp <= 0x044F:
                n_cyr_plain += 1
            elif (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F) or (0x1C80 <= cp <= 0x1C8F):
                n_cyr_ext += 1
            elif (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A):
                n_lat_ascii += 1
            elif (
                (0x00C0 <= cp <= 0x02AF)
                or (0x1E00 <= cp <= 0x1EFF)
                or (0x2C60 <= cp <= 0x2C7F)
                or (0xA720 <= cp <= 0xA7FF)
            ):
                n_lat_dia += 1
            elif (
                (0xAC00 <= cp <= 0xD7A3)
                or (0x1100 <= cp <= 0x115F)
                or (0x3130 <= cp <= 0x318F)
                or (0xA960 <= cp <= 0xA97F)
                or (0xD7B0 <= cp <= 0xD7FF)
            ):
                n_hangul += 1
            elif (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF65 <= cp <= 0xFF9F):
                n_kana += 1
            elif (
                (0x0600 <= cp <= 0x06FF)
                or (0x0750 <= cp <= 0x077F)
                or (0x08A0 <= cp <= 0x08FF)
                or (0xFB50 <= cp <= 0xFDFF)
                or (0xFE70 <= cp <= 0xFEFF)
            ):
                n_arab += 1
            elif (0x0590 <= cp <= 0x05FF) or (0xFB1D <= cp <= 0xFB4F):
                n_heb += 1
            elif 0x0900 <= cp <= 0x0D7F:
                n_indic_m80 += 1
            elif (0x0E00 <= cp <= 0x0EFF) or (0x1000 <= cp <= 0x109F) or (0x1780 <= cp <= 0x17FF):
                n_se_abugida += 1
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
            if 0x30 <= cp <= 0x39:
                n_ascii_digit += 1
            else:
                n_uni_digit += 1
            prev_was_conn = False
        else:
            prev_was_conn = cp in (0x002D, 0x0027, 0x2011, 0x2019, 0x02BC, 0x00B7, 0x05BE)

    n_cyr = n_cyr_plain + n_cyr_ext
    n_lat = n_lat_ascii + n_lat_dia
    n_cjk = n_hanzi + n_hangul + n_kana
    n_rtl = n_arab + n_heb
    n_abug = n_indic_m80 + n_se_abugida + n_other_alpha
    total_alpha = n_cyr + n_lat + n_cjk + n_rtl + n_abug
    total_digit = n_ascii_digit + n_uni_digit

    if total_alpha == 0 and total_digit == 0:
        cp0 = _first_visible_cp(token)
        psub = _PUNCT_SUBCLASS.get(cp0, 7)
        return (psub << 6) | ((1 if preceded_by_nl_or_colon else 0) << 11)

    if total_alpha == 0:
        script_major = 3
        script_sub = 0 if n_uni_digit == 0 else 1
    elif total_digit > 0:
        script_major = 4
        script_sub = 0
    elif n_cyr == total_alpha:
        script_major = 1
        script_sub = 1 if (n_cyr_ext > 0 or has_comb_dia) else 0
    elif n_lat == total_alpha:
        script_major = 2
        script_sub = 1 if (n_lat_dia > 0 or has_comb_dia) else 0
    elif n_cjk == total_alpha:
        script_major = 5
        if n_hanzi > 0 and n_kana > 0:
            script_sub = 3
        elif n_hangul > 0 and n_hanzi == 0 and n_kana == 0:
            script_sub = 1
        elif n_kana > 0 and n_hanzi == 0 and n_hangul == 0:
            script_sub = 2
        elif n_hanzi > 0 and n_hangul == 0:
            script_sub = 0
        else:
            script_sub = 4
    elif n_rtl == total_alpha:
        script_major = 6
        if n_heb > 0 and n_arab == 0:
            script_sub = 3 if has_rtl_mn else 1
        else:
            script_sub = 2 if has_rtl_mn else 0
    elif n_abug == total_alpha:
        script_major = 7
        if n_indic_m80 == total_alpha:
            script_sub = 0
        elif n_se_abugida == total_alpha:
            script_sub = 1
        else:
            script_sub = 2
    else:
        script_major = 4
        script_sub = 1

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

    len_ge5 = 1 if n_base_chars >= 5 else 0
    conn_bit = 1 if has_internal_conn else 0
    nl_bit = 1 if preceded_by_nl_or_colon else 0
    return casing | (script_major << 3) | (script_sub << 6) | (conn_bit << 9) | (len_ge5 << 10) | (nl_bit << 11)


def quantize_emb_u4_zp8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [V, D] fp32 matrix (even D) to packed uint4 nibbles [V, D//2] (zp=8) + float16 row scales."""
    w_f = np.asarray(w, dtype=np.float32)
    sc = (np.max(np.abs(w_f), axis=-1) / 7.0).astype(np.float16)
    sc_safe = np.where(sc.astype(np.float32) > 0.0, sc.astype(np.float32), 1.0)[:, None]
    q = np.clip(np.rint(w_f / sc_safe) + 8.0, 1.0, 15.0).astype(np.uint8)
    q[sc.astype(np.float32) == 0.0] = 8
    lo = q[:, 0::2] & 0x0F
    hi = (q[:, 1::2] & 0x0F) << 4
    return (lo | hi).astype(np.uint8), sc


def dequantize_emb_u4_zp8(packed: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Dequantize packed [V, D//2] uint4 + float16 row scales back to float32 [V, D]."""
    v, hd = packed.shape
    out = np.empty((v, hd * 2), dtype=np.float32)
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    sc_f = sc.astype(np.float32)[:, None]
    out[:, 0::2] = lo * sc_f
    out[:, 1::2] = hi * sc_f
    return out


class PtrHashTable:
    """Collision-free minimal perfect hash table matching FlashNER native PtrHashView."""

    def __init__(self, num_buckets: int, num_slots: int, pilots: np.ndarray, slot_fps: np.ndarray) -> None:
        self.num_buckets = num_buckets
        self.num_slots = num_slots
        self.pilots = pilots
        self.slot_fps = slot_fps
        self._bucket_shift = 64 - int(math.log2(num_buckets))
        self._bucket_mask = num_buckets - 1

    def lookup_hash(self, h64: int) -> tuple[int, bool]:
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
        h64 = hash_key64_utf8(lowercase_context_free(token).encode("utf-8"))
        return self.lookup_hash(h64)

    @classmethod
    def build(cls, words: Sequence[str], num_buckets: int = 32768, num_slots: int = 163840) -> PtrHashTable:
        b_shift = 64 - int(math.log2(num_buckets))
        b_mask = num_buckets - 1
        seen: set[int] = set()
        buckets: list[list[tuple[int, int]]] = [[] for _ in range(num_buckets)]
        for raw_w in words:
            h64 = hash_key64_utf8(lowercase_context_free(raw_w).encode("utf-8"))
            if h64 in seen:
                continue
            seen.add(h64)
            fp_u32 = ((h64 >> 18) & MASK32) | 1
            b = (h64 >> b_shift) & b_mask
            buckets[b].append((h64, fp_u32))

        pilots = np.zeros((num_buckets,), dtype=np.uint16)
        slot_fps_u32 = np.zeros((num_slots,), dtype=np.uint32)
        occupied = bytearray(num_slots)
        order = sorted(range(num_buckets), key=lambda bi: len(buckets[bi]), reverse=True)
        for bi in order:
            items = buckets[bi]
            if not items:
                continue
            placed = False
            for p in range(65536):
                mix_const = ((p + 1) * GOLDEN64) & MASK64
                cand: list[int] = []
                cset: set[int] = set()
                ok = True
                for h64, _ in items:
                    sl = (((h64 ^ mix_const) & MASK32) * num_slots) >> 32
                    if occupied[sl] or sl in cset:
                        ok = False
                        break
                    cset.add(sl)
                    cand.append(sl)
                if ok:
                    pilots[bi] = p
                    for (_, fp_u32), sl in zip(items, cand):
                        occupied[sl] = 1
                        slot_fps_u32[sl] = fp_u32
                    placed = True
                    break
            if not placed:
                raise RuntimeError(f"PtrHash placement failed for bucket {bi} (size={len(items)}, slots={num_slots})")
        return cls(num_buckets=num_buckets, num_slots=num_slots, pilots=pilots, slot_fps=slot_fps_u32.view(np.int32))
