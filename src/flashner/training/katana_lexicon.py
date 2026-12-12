"""Katana v0.2.0 scanner, signed 12-gram count-sketch, orthography, and document encoder.

Also re-exports auxiliary tables (`katana_tables`) and root-affix lexicon primitives (`katana_root`)
for backward-compatible `from flashner.training import katana_lexicon as kv` imports.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .katana_root import (
    AFFIX_LUT_SIZE,
    FLAG_AGGLUT_CHAIN,
    INNER_CHAIN_CAP,
    INNER_CHAIN_EXACT_CAP,
    INNER_CHAIN_FALLBACK_MOD,
    INNER_CHAIN_OFFSET,
    L_MAX_SFX,
    L_MIN_STEM,
    M61,
    MAX_ROLL_CPS,
    ROTOR_TABLE_ROWS,
    SINGLE_AFFIX_CAP,
    KatanaRootLexicon,
    RollingM61,
    add_m61,
    affix_fp32,
    affix_key,
    build_cuckoo_affix_lut,
    build_inner_chain_table_u32,
    compose_katana_root_affix_np,
    decode_lex_meta,
    init_rotor_tables_np,
    m61_hash_cps,
    m61_hash_str,
    mul_m61,
    pack_affix_lut_entry,
    pack_inner_chain_key_u32,
    pack_lex_meta,
    pack_tok_flags_u16,
    pack_tok_lex_slot_u32,
    pack_tok_ortho_u16,
    probe_affix_lut,
    sample_random_m61_base,
    sha1_katana_fingerprint,
    splitmix64,
    stem_fp32,
    stem_len_to_bin2,
    sub_m61,
    unpack_inner_chain_key_u32,
    unpack_tok_flags_u16,
    unpack_tok_lex_slot_u32,
    unpack_tok_ortho_u16,
)
from .katana_tables import (
    CJK_COUNT,
    CJK_END,
    CJK_START,
    DEFAULT_TABLES_DIR,
    DEFAULT_UNIHAN_ZIP,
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
    KatanaAuxTables,
    _ABJAD_CANON,
    _APOSTROPHE_CPS,
    _MALAYALAM_CHILLU_BASE,
    _PUNCT_SUBCLASS,
    _is_bidi_or_bom_cf,
    _is_cjk_hanzi_cp,
    _is_non_brahmic_mn,
    build_katana_v020_tables,
    lowercase_context_free,
    lowercase_cps_context_free,
    mark_atom_hash8,
)
from .u2_stem import u2_compute_ortho12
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
U2_NGRAM_MODULO = 65535
U2_NGRAM_VOCAB_SIZE = 65536
ORTHO_VOCAB_SIZE = 4096

SC_SPACED = 0
SC_HAN = 1
SC_HIRA = 2
SC_KATA = 3
SC_KANA_PROL = 4
SC_HANGUL = 5
SC_SE_ASIAN = 6
SC_OTHER = 7


# ---------------------------------------------------------------------------
# 1. Unicode Grapheme Classifiers & Signed Count-Sketch 12-gram Extraction
# ---------------------------------------------------------------------------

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


def _is_joiner_cp(cp: int) -> bool:
    return cp == 0x200C or cp == 0x200D


def _is_me_cp(cp: int) -> bool:
    return (
        (0x0488 <= cp <= 0x0489)
        or cp == 0x1ABE
        or (0x20DD <= cp <= 0x20E0)
        or (0x20E2 <= cp <= 0x20E4)
        or (0xA670 <= cp <= 0xA672)
    )


def _is_lt_cp(cp: int) -> bool:
    return (
        cp in (0x01C5, 0x01C8, 0x01CB, 0x01F2, 0x1FBC, 0x1FCC, 0x1FFC)
        or (0x1F88 <= cp <= 0x1F8F)
        or (0x1F98 <= cp <= 0x1F9F)
        or (0x1FA8 <= cp <= 0x1FAF)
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
        (0x0E00 <= cp <= 0x0EFF)
        or (0x1000 <= cp <= 0x109F)
        or (0x1780 <= cp <= 0x17FF)
        or (0x19E0 <= cp <= 0x19FF)
    )


_S3_CP_PROPS_CACHE: dict[int, tuple[bool, bool, bool, bool, bool, int]] = {}


def _s3_cp_props(cp: int) -> tuple[bool, bool, bool, bool, bool, int]:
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
        elif _is_cjk_hanzi_cp(cp) and (al or cp == 0x3007):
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


def _rotl32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & MASK32


def mix_mark_pos(mark_sig: int, val16: int, atom_idx: int) -> int:
    """Position-indexed mark_sig mixing (`NFC == NFD` invariant within grapheme cluster)."""
    x = _rotl32(mark_sig, 5) ^ (((val16 & 0xFFFF) * 0x9E37 + ((atom_idx & 0xFFFF) << 8)) & MASK32)
    return x if x != 0 else 1


def fnv1a_ngram32_signed(tag: int, data: bytes, ngram_modulo: int = U2_NGRAM_MODULO) -> tuple[int, int]:
    """Count-Sketch 32-bit FNV-1a returning `(bucket in 1..65535, sign_bit in {0, 1})`."""
    h = ((FNV32_OFFSET ^ (tag & 0xFF)) * FNV32_PRIME) & MASK32
    for b in data:
        h = ((h ^ b) * FNV32_PRIME) & MASK32
    return (h % ngram_modulo) + 1, (h >> 31) & 1


def u2_decompose_units_v020(token: str, aux: KatanaAuxTables) -> tuple[list[bytes], int, int]:
    """Decompose token into `(units, mark_sig_u32, atom_kind)` with v0.2.0 Unihan/Brahmic residuals."""
    low_cps: list[int] = []
    for ch in token:
        low_cps.extend(lowercase_cp_u15(ord(ch)))

    units: list[bytes] = []
    mark_sig = 0
    n_semantic_atoms = 0
    first_atom_kind = KIND_GENERAL

    i = 0
    n = len(low_cps)
    while i < n:
        cp = low_cps[i]

        if _is_bidi_or_bom_cf(cp):
            i += 1
            continue

        if cp == 0x200C or cp == 0x200D:
            mark_sig = mix_mark_pos(mark_sig, mark_atom_hash8(cp), n_semantic_atoms)
            i += 1
            continue

        if 0xAC00 <= cp <= 0xD7A3:
            s = cp - 0xAC00
            units.append(bytes((TAG_HANGUL_L, s // 588)))
            units.append(bytes((TAG_HANGUL_V, (s % 588) // 28)))
            units.append(bytes((TAG_HANGUL_T, s % 28)))
            atom_idx = n_semantic_atoms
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
                mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, atom_idx)
            continue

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
            atom_idx = n_semantic_atoms
            n_semantic_atoms += 1
            first_atom_kind = KIND_HANGUL_1SYL
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, atom_idx)
            continue

        # CJK Main (U+4E00..U+9FFF): T->S canonical slots + u16 codepoint residual in mark_sig (Slot 11)
        if CJK_START <= cp <= CJK_END:
            rad8, phon7, dis5 = aux.lookup_cjk(cp)
            units.append(bytes((TAG_CJK_RAD, rad8)))
            units.append(bytes((TAG_CJK_PHON, phon7)))
            units.append(bytes((TAG_CJK_DIS, dis5)))
            atom_idx = n_semantic_atoms
            n_semantic_atoms += 1
            first_atom_kind = KIND_CJK_MAIN_1CHAR
            mark_sig = mix_mark_pos(mark_sig, cp & 0xFFFF, atom_idx)
            i += 1
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, atom_idx)
            continue

        if EXTA_START <= cp <= EXTA_END:
            rad8 = aux.lookup_exta_rad(cp)
            off13 = cp - EXTA_START
            units.append(bytes((TAG_CJK_RAD, rad8)))
            units.append(bytes((TAG_CJK_EXTA_HI, (off13 >> 6) & 0x7F)))
            units.append(bytes((TAG_CJK_EXTA_LO, off13 & 0x3F)))
            atom_idx = n_semantic_atoms
            n_semantic_atoms += 1
            first_atom_kind = KIND_CJK_EXTA_1CHAR
            mark_sig = mix_mark_pos(mark_sig, cp & 0xFFFF, atom_idx)
            i += 1
            acc = 0
            had_m = False
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                had_m = True
                i += 1
            if had_m:
                mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, atom_idx)
            continue

        # Brahmic mod 0x80 + blk4 script-block residual in mark_sig
        if 0x0900 <= cp <= 0x0D7F:
            blk4 = ((cp - 0x0900) >> 7) + 1  # 1..9
            if cp == 0x09CE:
                units.append(bytes((TAG_BRAHMIC, 0x24)))
                units.append(bytes((TAG_BRAHMIC, 0x4D)))
                mark_sig = mix_mark_pos(mark_sig, (blk4 << 8) | mark_atom_hash8(0x09CE), n_semantic_atoms)
                n_semantic_atoms += 2
                i += 1
                continue
            if cp in _MALAYALAM_CHILLU_BASE:
                units.append(bytes((TAG_BRAHMIC, _MALAYALAM_CHILLU_BASE[cp])))
                units.append(bytes((TAG_BRAHMIC, 0x4D)))
                mark_sig = mix_mark_pos(mark_sig, (blk4 << 8) | mark_atom_hash8(cp), n_semantic_atoms)
                n_semantic_atoms += 2
                i += 1
                continue
            if (cp & 0x7F) == 0x3C:
                mark_sig = mix_mark_pos(mark_sig, (blk4 << 8) | mark_atom_hash8(0x093C), n_semantic_atoms)
                i += 1
                continue
            nfd_hit = aux.lookup_nfd(cp)
            if nfd_hit is not None:
                base_cp, acc = nfd_hit
                had_m = True
            else:
                base_cp, acc = cp, 0
                had_m = False
            i += 1
            while i < n and (0x0900 <= low_cps[i] <= 0x0D7F) and ((low_cps[i] & 0x7F) == 0x3C):
                acc = (acc + mark_atom_hash8(0x093C)) & 0xFF
                had_m = True
                i += 1
            units.append(bytes((TAG_BRAHMIC, base_cp & 0x7F)))
            mark_val = (blk4 << 8) | ((acc if acc != 0 else 1) if had_m else 0)
            mark_sig = mix_mark_pos(mark_sig, mark_val, n_semantic_atoms)
            n_semantic_atoms += 1
            first_atom_kind = KIND_GENERAL
            continue

        if cp == 0x0640:
            mark_sig = mix_mark_pos(mark_sig, mark_atom_hash8(0x0640), n_semantic_atoms)
            i += 1
            continue

        if _is_non_brahmic_mn(cp):
            acc = 0
            while i < n and _is_non_brahmic_mn(low_cps[i]):
                acc = (acc + mark_atom_hash8(low_cps[i])) & 0xFF
                i += 1
            mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, n_semantic_atoms)
            continue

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
            mark_sig = mix_mark_pos(mark_sig, acc if acc != 0 else 1, n_semantic_atoms)
        n_semantic_atoms += 1
        first_atom_kind = KIND_GENERAL

    atom_kind = first_atom_kind if n_semantic_atoms == 1 else KIND_GENERAL
    return units, mark_sig, atom_kind


def u2_compute_ngrams12_v020(
    token: str,
    aux: KatanaAuxTables,
    ngram_modulo: int = U2_NGRAM_MODULO,
) -> tuple[tuple[int, ...], int]:
    """Compute `(12 n-gram IDs, ng_sign12_u12)` with Rademacher Count-Sketch signs and residuals."""
    units, mark_sig, atom_kind = u2_decompose_units_v020(token, aux)
    m = len(units)

    def _pack(slots_and_signs: list[tuple[int, int]]) -> tuple[tuple[int, ...], int]:
        ids: list[int] = []
        sign_bits = 0
        for j, (bid, sbit) in enumerate(slots_and_signs):
            ids.append(bid)
            if bid != 0 and (sbit & 1):
                sign_bits |= 1 << j
        return tuple(ids), sign_bits

    mark_pair = fnv1a_ngram32_signed(8, mark_sig.to_bytes(4, "little"), ngram_modulo) if mark_sig != 0 else (0, 0)

    if m == 0:
        if mark_sig != 0:
            return _pack([(0, 0)] * 11 + [mark_pair])
        return (0,) * NUM_NGRAMS, 0

    if atom_kind == KIND_HANGUL_1SYL and m == 3:
        u_l, u_v, u_t = units[0], units[1], units[2]
        v_id, t_id = u_v[1], u_t[1]
        u_lvt = u_l + u_v + u_t
        return _pack([
            fnv1a_ngram32_signed(1, u_l + u_v, ngram_modulo),
            fnv1a_ngram32_signed(2, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(3, u_v + u_t, ngram_modulo),
            fnv1a_ngram32_signed(4, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(9, u_l + u_t, ngram_modulo),
            fnv1a_ngram32_signed(6, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(10, u_l, ngram_modulo),
            fnv1a_ngram32_signed(11, u_v, ngram_modulo),
            fnv1a_ngram32_signed(12, u_t, ngram_modulo),
            fnv1a_ngram32_signed(20, bytes((1 if t_id > 0 else 0, v_id)), ngram_modulo),
            (0, 0),
            mark_pair,
        ])

    if atom_kind == KIND_CJK_MAIN_1CHAR and m == 3:
        u_rad, u_phon, u_dis = units[0], units[1], units[2]
        rad8, phon7, dis5 = u_rad[1], u_phon[1], u_dis[1]
        phon_base5 = phon7 & 0x1F
        u_rpd = u_rad + u_phon + u_dis
        return _pack([
            fnv1a_ngram32_signed(1, u_rad + u_phon, ngram_modulo),
            fnv1a_ngram32_signed(2, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(3, u_phon + u_dis, ngram_modulo),
            fnv1a_ngram32_signed(4, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(13, bytes((rad8, phon_base5)), ngram_modulo),
            fnv1a_ngram32_signed(6, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(14, u_rad, ngram_modulo),
            fnv1a_ngram32_signed(15, u_phon, ngram_modulo),
            fnv1a_ngram32_signed(16, bytes((phon_base5,)), ngram_modulo) if phon_base5 != 0 else (0, 0),
            fnv1a_ngram32_signed(17, u_rad + u_dis, ngram_modulo),
            fnv1a_ngram32_signed(18, bytes((rad8, dis5 >> 2)), ngram_modulo),
            mark_pair,
        ])

    if atom_kind == KIND_CJK_EXTA_1CHAR and m == 3:
        u_rad, u_hi, u_lo = units[0], units[1], units[2]
        u_all = u_rad + u_hi + u_lo
        return _pack([
            fnv1a_ngram32_signed(1, u_rad + u_hi, ngram_modulo),
            fnv1a_ngram32_signed(2, u_all, ngram_modulo),
            fnv1a_ngram32_signed(3, u_hi + u_lo, ngram_modulo),
            fnv1a_ngram32_signed(4, u_all, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(6, u_all, ngram_modulo),
            fnv1a_ngram32_signed(14, u_rad, ngram_modulo),
            fnv1a_ngram32_signed(19, u_hi, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(17, u_rad + u_hi, ngram_modulo),
            (0, 0),
            mark_pair,
        ])

    offs = [0]
    acc = 0
    for u in units:
        acc += len(u)
        offs.append(acc)
    raw = b"".join(units)

    if m == 1:
        return _pack([
            fnv1a_ngram32_signed(1, raw, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(3, raw, ngram_modulo),
            (0, 0),
            (0, 0),
            fnv1a_ngram32_signed(7, raw, ngram_modulo),
            (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
            mark_pair,
        ])

    g0 = fnv1a_ngram32_signed(1, raw[offs[0] : offs[2]], ngram_modulo)
    g2 = fnv1a_ngram32_signed(3, raw[offs[m - 2] : offs[m]], ngram_modulo)
    if m == 2:
        return _pack([
            g0,
            (0, 0),
            g2,
            (0, 0),
            (0, 0),
            fnv1a_ngram32_signed(7, raw, ngram_modulo),
            fnv1a_ngram32_signed(10, raw[offs[0] : offs[1]], ngram_modulo),
            fnv1a_ngram32_signed(11, raw[offs[1] : offs[2]], ngram_modulo),
            (0, 0), (0, 0), (0, 0),
            mark_pair,
        ])

    g1 = fnv1a_ngram32_signed(2, raw[offs[0] : offs[3]], ngram_modulo)
    g3 = fnv1a_ngram32_signed(4, raw[offs[m - 3] : offs[m]], ngram_modulo)
    g4 = fnv1a_ngram32_signed(5, raw[offs[m - 4] : offs[m]], ngram_modulo) if m >= 4 else (0, 0)
    pairs: list[tuple[int, int]] = [g0, g1, g2, g3, g4] + [(0, 0)] * 7
    n_tri = m - 2
    if n_tri <= 7:
        for j in range(n_tri):
            pairs[5 + j] = fnv1a_ngram32_signed(6, raw[offs[j] : offs[j + 3]], ngram_modulo)
    else:
        span = n_tri - 1
        for j in range(7):
            k = (j * span) // 6
            pairs[5 + j] = fnv1a_ngram32_signed(6, raw[offs[k] : offs[k + 3]], ngram_modulo)

    if mark_sig != 0:
        pairs[11] = mark_pair
    return _pack(pairs)


# ---------------------------------------------------------------------------
# 2. Universal Grapheme Scanner (S3 v0.2.0)
# ---------------------------------------------------------------------------

def scan_tokens_s3_v020(
    text: str,
    aux: KatanaAuxTables,
    ngram_modulo: int = U2_NGRAM_MODULO,
) -> list[tuple[int, int, tuple[int, ...], int, int]]:
    """Universal `S3_universal_grapheme` scanner returning `(char_start, char_end, ngrams12, ng_sign12, ortho14)`.

    `ortho14` packs:
      - bits 0..11: `ortho12`
      - bit 12: `attach_prev` (`char_start[t] == char_end[t-1]`)
      - bit 13: `attach_next` (`char_end[t] == char_start[t+1]`)
    """
    n = len(text)
    raw_toks: list[tuple[int, int, tuple[int, ...], int, int]] = []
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
            elif _is_bidi_or_bom_cf(cp) or _is_joiner_cp(cp):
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

        if not wb0:
            i += 1
            while i < n:
                _, comb_m, _, _, _, _ = _s3_cp_props(ord(text[i]))
                if comb_m:
                    i += 1
                else:
                    break
            seg = text[tok_start:i]
            ngs, sgn = u2_compute_ngrams12_v020(seg, aux, ngram_modulo=ngram_modulo)
            is_pnc = not _is_cjk_hanzi_cp(cp0)
            oid = u2_compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=is_pnc)
            raw_toks.append((tok_start, i, ngs, sgn, oid))
            prev_was_colon = cp0 == 0x3A
            continue

        if _is_s3_atomic_sc(sc0):
            i += 1
            while i < n:
                _, comb_m, _, _, _, _ = _s3_cp_props(ord(text[i]))
                if comb_m:
                    i += 1
                else:
                    break
            seg = text[tok_start:i]
            ngs, sgn = u2_compute_ngrams12_v020(seg, aux, ngram_modulo=ngram_modulo)
            oid = u2_compute_ortho12(seg, False, preceded_by_nl_or_colon, is_punct=False)
            raw_toks.append((tok_start, i, ngs, sgn, oid))
            prev_was_colon = False
            continue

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
            if _is_bidi_or_bom_cf(cp_n):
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
        ngs, sgn = u2_compute_ngrams12_v020(seg, aux, ngram_modulo=ngram_modulo)
        oid = u2_compute_ortho12(seg, has_conn, preceded_by_nl_or_colon, is_punct=False)
        raw_toks.append((tok_start, i, ngs, sgn, oid))
        prev_was_colon = False

    nt = len(raw_toks)
    out: list[tuple[int, int, tuple[int, ...], int, int]] = []
    for t in range(nt):
        ts, te, ngs, sgn, oid12 = raw_toks[t]
        att_prev = 1 if (t > 0 and ts == raw_toks[t - 1][1]) else 0
        att_next = 1 if (t + 1 < nt and te == raw_toks[t + 1][0]) else 0
        oid14 = oid12 | (att_prev << 12) | (att_next << 13)
        out.append((ts, te, ngs, sgn, oid14))
    return out


scan_tokens_v020 = scan_tokens_s3_v020


# ---------------------------------------------------------------------------
# 3. Document & Windowed Encoders
# ---------------------------------------------------------------------------

def encode_document_tokens_v020(
    text: str,
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    ngram_modulo: int = U2_NGRAM_MODULO,
) -> dict[str, np.ndarray]:
    """Tokenize and encode all v0.2.0 features for a single document (1D token-level arrays)."""
    toks = scan_tokens_v020(text, aux=aux, ngram_modulo=ngram_modulo)
    n_tok = len(toks)
    if n_tok == 0:
        return {
            "char_starts": np.zeros((0,), dtype=np.int32),
            "char_ends": np.zeros((0,), dtype=np.int32),
            "lex_slots": np.zeros((0,), dtype=np.int32),
            "packed_lex_slots": np.zeros((0,), dtype=np.uint32),
            "affix_id_0": np.zeros((0,), dtype=np.uint16),
            "inner_chain_id": np.zeros((0,), dtype=np.uint8),
            "in_vocab": np.zeros((0,), dtype=np.uint8),
            "is_split": np.zeros((0,), dtype=np.uint8),
            "ngram_ids": np.zeros((0, NUM_NGRAMS), dtype=np.uint16),
            "ng_sign12": np.zeros((0,), dtype=np.uint16),
            "ortho_ids": np.zeros((0,), dtype=np.uint16),
            "tok_flags_b0": np.zeros((0,), dtype=np.uint8),
            "tok_flags_b1": np.zeros((0,), dtype=np.uint8),
        }

    starts = np.fromiter((t[0] for t in toks), dtype=np.int32, count=n_tok)
    ends = np.fromiter((t[1] for t in toks), dtype=np.int32, count=n_tok)
    ng_ids = np.array([t[2] for t in toks], dtype=np.uint16)
    ng_sgn = np.fromiter((t[3] for t in toks), dtype=np.uint16, count=n_tok)
    oid14_list = [t[4] for t in toks]
    spans_list = [(t[0], t[1]) for t in toks]

    lex_slots = np.zeros((n_tok,), dtype=np.int32)
    packed_lex = np.zeros((n_tok,), dtype=np.uint32)
    aff0_arr = np.zeros((n_tok,), dtype=np.uint16)
    inner_arr = np.zeros((n_tok,), dtype=np.uint8)
    inv_arr = np.zeros((n_tok,), dtype=np.uint8)
    spl_arr = np.zeros((n_tok,), dtype=np.uint8)
    ortho16_arr = np.zeros((n_tok,), dtype=np.uint16)
    flg_b0 = np.zeros((n_tok,), dtype=np.uint8)
    flg_b1 = np.zeros((n_tok,), dtype=np.uint8)

    roll = RollingM61(lex.m61_base)
    for ti in range(n_tok):
        ts, te = spans_list[ti]
        oid14 = oid14_list[ti]
        oid12 = oid14 & 0x0FFF
        att_p = (oid14 >> 12) & 1
        att_n = (oid14 >> 13) & 1
        sc_maj = (oid12 >> 3) & 0x7
        low_cps = lowercase_cps_context_free(text[ts:te])
        sl, inv, spl, a0, ic, slen, _ = lex.lookup_cps(low_cps, sc_maj, roll=roll)
        sbin = stem_len_to_bin2(slen)

        lex_slots[ti] = sl
        packed_lex[ti] = np.uint32(pack_tok_lex_slot_u32(sl, a0, ic))
        aff0_arr[ti] = a0
        inner_arr[ti] = ic
        inv_arr[ti] = 1 if inv else 0
        spl_arr[ti] = 1 if spl else 0
        ortho16_arr[ti] = np.uint16(pack_tok_ortho_u16(oid12, att_p, att_n, sbin))
        b0, b1 = pack_tok_flags_u16(inv, spl, a0 > 0, int(ng_sgn[ti]))
        flg_b0[ti] = b0
        flg_b1[ti] = b1

    return {
        "char_starts": starts,
        "char_ends": ends,
        "lex_slots": lex_slots,
        "packed_lex_slots": packed_lex,
        "affix_id_0": aff0_arr,
        "inner_chain_id": inner_arr,
        "in_vocab": inv_arr,
        "is_split": spl_arr,
        "ngram_ids": ng_ids,
        "ng_sign12": ng_sgn,
        "ortho_ids": ortho16_arr,
        "tok_flags_b0": flg_b0,
        "tok_flags_b1": flg_b1,
    }


def encode_text_v020(
    text: str,
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    max_words: int = 192,
    stride: int = 160,
    ngram_vocab_size: int = U2_NGRAM_VOCAB_SIZE,
) -> dict[str, Any]:
    """Encode arbitrary UTF-8 document into strided v0.2.0 model windows."""
    doc = encode_document_tokens_v020(text, lex, aux, ngram_modulo=ngram_vocab_size - 1)
    n_tok = len(doc["char_starts"])
    if n_tok == 0:
        return {
            "num_chunks": 0,
            "char_starts": np.zeros((0, 0), dtype=np.int32),
            "char_ends": np.zeros((0, 0), dtype=np.int32),
            "lex_slots": np.zeros((0, 0), dtype=np.int32),
            "packed_lex_slots": np.zeros((0, 0), dtype=np.uint32),
            "affix_id_0": np.zeros((0, 0), dtype=np.uint16),
            "inner_chain_id": np.zeros((0, 0), dtype=np.uint8),
            "in_vocab": np.zeros((0, 0), dtype=np.uint8),
            "is_split": np.zeros((0, 0), dtype=np.uint8),
            "ngram_ids": np.zeros((0, 0, NUM_NGRAMS), dtype=np.uint16),
            "ng_sign12": np.zeros((0, 0), dtype=np.uint16),
            "ortho_ids": np.zeros((0, 0), dtype=np.uint16),
            "tok_flags_b0": np.zeros((0, 0), dtype=np.uint8),
            "tok_flags_b1": np.zeros((0, 0), dtype=np.uint8),
            "valid_lens": np.zeros((0,), dtype=np.int32),
            "global_starts": np.zeros((0,), dtype=np.int32),
        }

    win_starts: list[int] = []
    pos = 0
    while True:
        win_starts.append(pos)
        if pos + max_words >= n_tok:
            break
        pos += stride

    num_c = len(win_starts)
    win_len = min(max_words, max((min(n_tok - ws, max_words) for ws in win_starts), default=0))
    out: dict[str, Any] = {
        "num_chunks": num_c,
        "char_starts": np.zeros((num_c, win_len), dtype=np.int32),
        "char_ends": np.zeros((num_c, win_len), dtype=np.int32),
        "lex_slots": np.zeros((num_c, win_len), dtype=np.int32),
        "packed_lex_slots": np.zeros((num_c, win_len), dtype=np.uint32),
        "affix_id_0": np.zeros((num_c, win_len), dtype=np.uint16),
        "inner_chain_id": np.zeros((num_c, win_len), dtype=np.uint8),
        "in_vocab": np.zeros((num_c, win_len), dtype=np.uint8),
        "is_split": np.zeros((num_c, win_len), dtype=np.uint8),
        "ngram_ids": np.zeros((num_c, win_len, NUM_NGRAMS), dtype=np.uint16),
        "ng_sign12": np.zeros((num_c, win_len), dtype=np.uint16),
        "ortho_ids": np.zeros((num_c, win_len), dtype=np.uint16),
        "tok_flags_b0": np.zeros((num_c, win_len), dtype=np.uint8),
        "tok_flags_b1": np.zeros((num_c, win_len), dtype=np.uint8),
        "valid_lens": np.zeros((num_c,), dtype=np.int32),
        "global_starts": np.array(win_starts, dtype=np.int32),
    }

    keys_1d = (
        "char_starts", "char_ends", "lex_slots", "packed_lex_slots", "affix_id_0",
        "inner_chain_id", "in_vocab", "is_split", "ng_sign12", "ortho_ids",
        "tok_flags_b0", "tok_flags_b1",
    )

    for ci, ws in enumerate(win_starts):
        we = min(n_tok, ws + max_words)
        ln = we - ws
        out["valid_lens"][ci] = ln
        for k1 in keys_1d:
            out[k1][ci, :ln] = doc[k1][ws:we]
        out["ngram_ids"][ci, :ln] = doc["ngram_ids"][ws:we]

    return out


__all__ = [
    "AFFIX_LUT_SIZE",
    "CJK_COUNT",
    "CJK_END",
    "CJK_START",
    "DEFAULT_TABLES_DIR",
    "DEFAULT_UNIHAN_ZIP",
    "EXTA_COUNT",
    "EXTA_END",
    "EXTA_START",
    "FLAG_AGGLUT_CHAIN",
    "FNV32_OFFSET",
    "FNV32_PRIME",
    "FNV64_OFFSET",
    "FNV64_PRIME",
    "GOLDEN64",
    "INNER_CHAIN_CAP",
    "INNER_CHAIN_EXACT_CAP",
    "INNER_CHAIN_FALLBACK_MOD",
    "INNER_CHAIN_OFFSET",
    "KIND_CJK_EXTA_1CHAR",
    "KIND_CJK_MAIN_1CHAR",
    "KIND_GENERAL",
    "KIND_HANGUL_1SYL",
    "KatanaAuxTables",
    "KatanaRootLexicon",
    "L_MAX_SFX",
    "L_MIN_STEM",
    "M61",
    "MASK32",
    "MASK64",
    "MAX_ROLL_CPS",
    "NUM_NGRAMS",
    "ORTHO_VOCAB_SIZE",
    "ROTOR_TABLE_ROWS",
    "RollingM61",
    "SC_HAN",
    "SC_HANGUL",
    "SC_HIRA",
    "SC_KANA_PROL",
    "SC_KATA",
    "SC_OTHER",
    "SC_SE_ASIAN",
    "SC_SPACED",
    "SINGLE_AFFIX_CAP",
    "TAG_BRAHMIC",
    "TAG_CJK_DIS",
    "TAG_CJK_EXTA_HI",
    "TAG_CJK_EXTA_LO",
    "TAG_CJK_PHON",
    "TAG_CJK_RAD",
    "TAG_HANGUL_L",
    "TAG_HANGUL_T",
    "TAG_HANGUL_V",
    "U2_NGRAM_MODULO",
    "U2_NGRAM_VOCAB_SIZE",
    "_ABJAD_CANON",
    "_APOSTROPHE_CPS",
    "_MALAYALAM_CHILLU_BASE",
    "_PUNCT_SUBCLASS",
    "add_m61",
    "affix_fp32",
    "affix_key",
    "build_cuckoo_affix_lut",
    "build_inner_chain_table_u32",
    "build_katana_v020_tables",
    "compose_katana_root_affix_np",
    "decode_lex_meta",
    "encode_document_tokens_v020",
    "encode_text_v020",
    "fnv1a_ngram32_signed",
    "init_rotor_tables_np",
    "is_alpha_cp",
    "is_lower_cp",
    "is_mc_cp",
    "is_mn_cp",
    "is_nd_cp",
    "is_upper_cp",
    "lowercase_context_free",
    "lowercase_cp_u15",
    "lowercase_cps_context_free",
    "m61_hash_cps",
    "m61_hash_str",
    "mark_atom_hash8",
    "mix_mark_pos",
    "mul_m61",
    "pack_affix_lut_entry",
    "pack_inner_chain_key_u32",
    "pack_lex_meta",
    "pack_tok_flags_u16",
    "pack_tok_lex_slot_u32",
    "pack_tok_ortho_u16",
    "probe_affix_lut",
    "sample_random_m61_base",
    "scan_tokens_s3_v020",
    "scan_tokens_v020",
    "sha1_katana_fingerprint",
    "splitmix64",
    "stem_fp32",
    "stem_len_to_bin2",
    "sub_m61",
    "u2_compute_ngrams12_v020",
    "u2_compute_ortho12",
    "u2_decompose_units_v020",
    "unpack_inner_chain_key_u32",
    "unpack_tok_flags_u16",
    "unpack_tok_lex_slot_u32",
    "unpack_tok_ortho_u16",
]
