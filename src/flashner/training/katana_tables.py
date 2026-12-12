"""Katana v0.2.0 auxiliary Unicode tables, builders, and shared canonicalization maps.

Provides:
  - Directional Unihan T -> S (`kSimplifiedVariant`) canonicalization tables (`58,786 B` total)
  - BMP NFD + stroke/bar/dotless decomposition table builder
  - Shared Abjad canonicalization, Malayalam chillu, punctuation subclass, and apostrophe maps
    reused by both `katana_lexicon.py` and `u2_stem.py`.
"""

from __future__ import annotations

import bisect
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .u2_unicode_data import is_mn_cp, lowercase_cp_u15

FNV32_OFFSET = 0x811C9DC5
FNV32_PRIME = 0x01000193
FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x00000100000001B3
GOLDEN64 = 0x9E3779B97F4A7C15
MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF

CJK_START = 0x4E00
CJK_END = 0x9FFF
CJK_COUNT = 20992

EXTA_START = 0x3400
EXTA_END = 0x4DBF
EXTA_COUNT = 6592

# Tagged non-UTF8 unit prefixes (0xF6..0xFE never occur in valid UTF-8 byte streams)
TAG_CJK_EXTA_HI = 0xF6
TAG_CJK_EXTA_LO = 0xF7
TAG_BRAHMIC = 0xF8
TAG_HANGUL_L = 0xF9
TAG_HANGUL_V = 0xFA
TAG_HANGUL_T = 0xFB
TAG_CJK_RAD = 0xFC
TAG_CJK_PHON = 0xFD
TAG_CJK_DIS = 0xFE

KIND_GENERAL = 0
KIND_HANGUL_1SYL = 1
KIND_CJK_MAIN_1CHAR = 2
KIND_CJK_EXTA_1CHAR = 3

DEFAULT_TABLES_DIR = Path(__file__).resolve().parent / "tables"
DEFAULT_UNIHAN_ZIP = Path("data/Unihan.zip")

# Abjad single-codepoint orthographic root canonicalization (Arabic, Persian, Urdu, Hebrew)
_ABJAD_CANON: dict[int, tuple[int, int]] = {
    0x0671: (0x0627, 0xA1),  # ALEF WASLA -> ALEF
    0x0649: (0x064A, 0xA2),  # ALEF MAKSURA -> YEH
    0x06CC: (0x064A, 0xA3),  # FARSI YEH -> YEH
    0x06D2: (0x064A, 0xA4),  # YEH BARREE -> YEH
    0x06A9: (0x0643, 0xA5),  # KEHEH -> KAF
    0x0629: (0x0647, 0xA6),  # TEH MARBUTA -> HEH
    0x06C1: (0x0647, 0xA7),  # HEH GOAL -> HEH
    0x06BE: (0x0647, 0xA8),  # HEH DOACHASHMEE -> HEH
    0x06D5: (0x0647, 0xA9),  # ARABIC AE -> HEH
    0x05DA: (0x05DB, 0xAA),  # HEBREW FINAL KAF -> KAF
    0x05DD: (0x05DE, 0xAB),  # HEBREW FINAL MEM -> MEM
    0x05DF: (0x05E0, 0xAC),  # HEBREW FINAL NUN -> NUN
    0x05E3: (0x05E4, 0xAD),  # HEBREW FINAL PE -> PE
    0x05E5: (0x05E6, 0xAE),  # HEBREW FINAL TSADI -> TSADI
}

# Malayalam Chillu dead-consonant letters (U+0D7A..U+0D7F) -> Brahmic base offset (+ virama 0x4D)
_MALAYALAM_CHILLU_BASE: dict[int, int] = {
    0x0D7A: 0x23,
    0x0D7B: 0x28,
    0x0D7C: 0x30,
    0x0D7D: 0x32,
    0x0D7E: 0x33,
    0x0D7F: 0x15,
}

# Universal syntactic punctuation subclasses (ASCII/Cyrillic/CJK/Arabic/Indic)
_PUNCT_SUBCLASS: dict[int, int] = {
    0x00AB: 1, 0x201C: 1, 0x201E: 1, 0x0022: 1, 0x0027: 1, 0x0060: 1,
    0x2018: 1, 0x2039: 1, 0x300C: 1, 0x300E: 1,
    0x00BB: 2, 0x201D: 2, 0x2019: 2, 0x203A: 2, 0x300D: 2, 0x300F: 2,
    0x0028: 3, 0x005B: 3, 0x007B: 3, 0x003C: 3,
    0xFF08: 3, 0xFF3B: 3, 0x3010: 3, 0x300A: 3, 0x3008: 3,
    0x0029: 4, 0x005D: 4, 0x007D: 4, 0x003E: 4,
    0xFF09: 4, 0xFF3D: 4, 0x3011: 4, 0x300B: 4, 0x3009: 4,
    0x002E: 5, 0x3002: 5, 0xFF0E: 5, 0x0964: 5, 0x0965: 5, 0x06D4: 5,
    0x002C: 6, 0x003B: 6, 0x003A: 6, 0x0021: 6, 0x003F: 6,
    0x060C: 6, 0x061B: 6, 0x061F: 6, 0x3001: 6,
    0xFF0C: 6, 0xFF1A: 6, 0xFF1B: 6, 0xFF01: 6, 0xFF1F: 6,
}

_APOSTROPHE_CPS = frozenset((0x0027, 0x2019, 0x02BC))


def _is_bidi_or_bom_cf(cp: int) -> bool:
    return (
        cp in (0x061C, 0x200E, 0x200F, 0xFEFF)
        or (0x202A <= cp <= 0x202E)
        or (0x2066 <= cp <= 0x2069)
    )


def _is_cjk_hanzi_cp(cp: int) -> bool:
    return (
        (CJK_START <= cp <= CJK_END)
        or (EXTA_START <= cp <= EXTA_END)
        or (0x3005 <= cp <= 0x3007)
        or (0x2E80 <= cp <= 0x2FDF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x20000 <= cp <= 0x323AF)
    )


def _is_non_brahmic_mn(cp: int) -> bool:
    if 0x0900 <= cp <= 0x0D7F:
        return False
    return is_mn_cp(cp)


def lowercase_cps_context_free(token: str) -> list[int]:
    """Context-free Unicode 15.0 lowercased scalar list (stripping invisible Bidi/BOM Cf controls)."""
    out_cps: list[int] = []
    for ch in token:
        cp = ord(ch)
        if _is_bidi_or_bom_cf(cp):
            continue
        out_cps.extend(lowercase_cp_u15(cp))
    return out_cps


def lowercase_context_free(token: str) -> str:
    """Context-free Unicode 15.0 lowercased string matching native Rust."""
    return "".join(chr(c) for c in lowercase_cps_context_free(token))


@dataclass
class KatanaAuxTables:
    """Compact (58,786 B) v0.2.0 auxiliary tables with directional Unihan T->S canonicalization."""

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
    def from_npz(cls, path: Path) -> KatanaAuxTables:
        z = np.load(path)
        return cls(
            cjk_lo=z["u2_cjk_lo"],
            cjk_hi=z["u2_cjk_hi"],
            exta_start=z["u2_exta_start"],
            exta_rad=z["u2_exta_rad"],
            nfd_cp=z["u2_nfd_cp"],
            nfd_base=z["u2_nfd_base"],
            nfd_mark=z["u2_nfd_mark"],
        )

    @classmethod
    def load_dir(cls, tables_dir: Path) -> KatanaAuxTables:
        return cls.from_tables_dir(tables_dir)

    @classmethod
    def from_tables_dir(cls, tables_dir: Path | None = None) -> KatanaAuxTables:
        tdir = Path(tables_dir) if tables_dir is not None else DEFAULT_TABLES_DIR
        return cls(
            cjk_lo=np.frombuffer((tdir / "u2_cjk_lo.bin").read_bytes(), dtype="<u2").copy(),
            cjk_hi=np.frombuffer((tdir / "u2_cjk_hi.bin").read_bytes(), dtype=np.uint8).copy(),
            exta_start=np.frombuffer((tdir / "u2_exta_start.bin").read_bytes(), dtype="<u2").copy(),
            exta_rad=np.frombuffer((tdir / "u2_exta_rad.bin").read_bytes(), dtype=np.uint8).copy(),
            nfd_cp=np.frombuffer((tdir / "u2_nfd_cp.bin").read_bytes(), dtype="<u2").copy(),
            nfd_base=np.frombuffer((tdir / "u2_nfd_base.bin").read_bytes(), dtype="<u2").copy(),
            nfd_mark=np.frombuffer((tdir / "u2_nfd_mark.bin").read_bytes(), dtype=np.uint8).copy(),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> KatanaAuxTables:
        z = np.load(path, allow_pickle=False)
        return cls(
            cjk_lo=z["u2_cjk_lo"].astype(np.uint16).copy(),
            cjk_hi=z["u2_cjk_hi"].astype(np.uint8).copy(),
            exta_start=z["u2_exta_start"].astype(np.uint16).copy(),
            exta_rad=z["u2_exta_rad"].astype(np.uint8).copy(),
            nfd_cp=z["u2_nfd_cp"].astype(np.uint16).copy(),
            nfd_base=z["u2_nfd_base"].astype(np.uint16).copy(),
            nfd_mark=z["u2_nfd_mark"].astype(np.uint8).copy(),
        )

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            u2_cjk_lo=self.cjk_lo,
            u2_cjk_hi=self.cjk_hi,
            u2_exta_start=self.exta_start,
            u2_exta_rad=self.exta_rad,
            u2_nfd_cp=self.nfd_cp,
            u2_nfd_base=self.nfd_base,
            u2_nfd_mark=self.nfd_mark,
        )

    def save_bins(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "u2_cjk_lo.bin").write_bytes(self.cjk_lo.tobytes())
        (out_dir / "u2_cjk_hi.bin").write_bytes(self.cjk_hi.tobytes())
        (out_dir / "u2_exta_start.bin").write_bytes(self.exta_start.tobytes())
        (out_dir / "u2_exta_rad.bin").write_bytes(self.exta_rad.tobytes())
        (out_dir / "u2_nfd_cp.bin").write_bytes(self.nfd_cp.tobytes())
        (out_dir / "u2_nfd_base.bin").write_bytes(self.nfd_base.tobytes())
        (out_dir / "u2_nfd_mark.bin").write_bytes(self.nfd_mark.tobytes())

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
        idx = cp - CJK_START
        lo = int(self.cjk_lo[idx])
        hi_byte = int(self.cjk_hi[idx >> 1])
        hi4 = (hi_byte & 0x0F) if ((idx & 1) == 0) else ((hi_byte >> 4) & 0x0F)
        code = lo | (hi4 << 16)
        return code & 0xFF, (code >> 8) & 0x7F, (code >> 15) & 0x1F

    def lookup_exta_rad(self, cp: int) -> int:
        off = cp - EXTA_START
        idx = bisect.bisect_right(self._exta_start_list, off) - 1
        return int(self.exta_rad[idx]) if idx >= 0 else 0

    def lookup_nfd(self, cp: int) -> tuple[int, int] | None:
        if cp > 0xFFFF:
            return None
        pos = bisect.bisect_left(self._nfd_cp_list, cp)
        if pos < len(self._nfd_cp_list) and self._nfd_cp_list[pos] == cp:
            return int(self.nfd_base[pos]), int(self.nfd_mark[pos])
        return None


def _fnv32_raw(data: bytes, tag: int = 0, use_tag: bool = False) -> int:
    h = ((FNV32_OFFSET ^ (tag & 0xFF)) * FNV32_PRIME) & MASK32 if use_tag else FNV32_OFFSET
    for b in data:
        h = ((h ^ b) * FNV32_PRIME) & MASK32
    return h


def mark_atom_hash8(mark_cp: int) -> int:
    """Deterministic 8-bit mark hash matching native Rust bit-for-bit."""
    if 0x0900 <= mark_cp <= 0x0D7F and (mark_cp & 0x7F) == 0x3C:
        mark_cp = 0x093C
    h = _fnv32_raw(mark_cp.to_bytes(4, "little"))
    v = (h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) & 0xFF
    return v if v != 0 else 1


def _synthetic_mod_hash8(mod_tag: str) -> int:
    h = _fnv32_raw(f"MOD:{mod_tag}".encode("utf-8"))
    v = (h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) & 0xFF
    return v if v != 0 else 1


def _build_axiom1_nfd_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    raw_decomp: dict[int, tuple[int, int]] = {}
    for cp in range(0x0080, 0xFFFF):
        if (0xD800 <= cp <= 0xDFFF) or (0xAC00 <= cp <= 0xD7A3) or (0xF900 <= cp <= 0xFAFF):
            continue
        ch = chr(cp)
        cat = unicodedata.category(ch)
        if not (cat.startswith("L") or cat.startswith("M")):
            continue
        nfd = unicodedata.normalize("NFD", ch)
        if nfd == ch:
            continue
        bases = [c for c in nfd if unicodedata.category(c) != "Mn"]
        marks = [c for c in nfd if unicodedata.category(c) == "Mn"]
        if len(bases) == 1 and len(marks) >= 1 and ord(bases[0]) < 0x10000:
            if 0x0900 <= cp <= 0x0D7F and not all((ord(m) & 0x7F) == 0x3C for m in marks):
                continue
            acc = 0
            for m in marks:
                acc = (acc + mark_atom_hash8(ord(m))) & 0xFF
            raw_decomp[cp] = (ord(bases[0]), acc if acc != 0 else 1)

    scan_cps = (
        list(range(0x00C0, 0x02B0))
        + list(range(0x0370, 0x0530))
        + list(range(0x1E00, 0x1F00))
        + list(range(0x2C60, 0x2C80))
    )
    for cp in scan_cps:
        if cp in raw_decomp:
            continue
        ch = chr(cp)
        if not unicodedata.category(ch).startswith("L"):
            continue
        nm = unicodedata.name(ch, "")
        if cp == 0x03C2:
            raw_decomp[cp] = (0x03C3, _synthetic_mod_hash8("FINAL_SIGMA"))
            continue

        matched_lat = False
        for prefix, is_cap in [("LATIN CAPITAL LETTER ", True), ("LATIN SMALL LETTER ", False)]:
            if nm.startswith(prefix):
                rest = nm[len(prefix) :]
                if " WITH " in rest:
                    base_s, mod_s = rest.split(" WITH ", 1)
                    if len(base_s) == 1 and "A" <= base_s <= "Z":
                        target = ord(base_s if is_cap else base_s.lower())
                        raw_decomp[cp] = (target, _synthetic_mod_hash8(f"LAT:{mod_s}"))
                        matched_lat = True
                elif rest == "DOTLESS I":
                    raw_decomp[cp] = (ord("i"), _synthetic_mod_hash8("LAT:DOTLESS_I"))
                    matched_lat = True
                elif rest == "DOTLESS J":
                    raw_decomp[cp] = (ord("j"), _synthetic_mod_hash8("LAT:DOTLESS_J"))
                    matched_lat = True
                elif rest == "ETH":
                    raw_decomp[cp] = (ord("D" if is_cap else "d"), _synthetic_mod_hash8("LAT:ETH"))
                    matched_lat = True
                elif rest == "LONG S":
                    raw_decomp[cp] = (ord("s"), _synthetic_mod_hash8("LAT:LONG_S"))
                    matched_lat = True
                elif rest == "SCHWA":
                    raw_decomp[cp] = (ord("E" if is_cap else "e"), _synthetic_mod_hash8("LAT:SCHWA"))
                    matched_lat = True
        if matched_lat:
            continue

        for prefix, case_word in [("CYRILLIC CAPITAL LETTER ", "CAPITAL"), ("CYRILLIC SMALL LETTER ", "SMALL")]:
            if nm.startswith(prefix):
                rest = nm[len(prefix) :]
                if " WITH " in rest:
                    base_s, mod_s = rest.split(" WITH ", 1)
                    try:
                        bch = unicodedata.lookup(f"CYRILLIC {case_word} LETTER {base_s}")
                        if ord(bch) != cp:
                            raw_decomp[cp] = (ord(bch), _synthetic_mod_hash8(f"CYR:{mod_s}"))
                    except KeyError:
                        pass
                elif rest == "BARRED O":
                    bch = "\u041e" if case_word == "CAPITAL" else "\u043e"
                    raw_decomp[cp] = (ord(bch), _synthetic_mod_hash8("CYR:BARRED_O"))
                elif rest == "STRAIGHT U":
                    bch = "\u0423" if case_word == "CAPITAL" else "\u0443"
                    raw_decomp[cp] = (ord(bch), _synthetic_mod_hash8("CYR:STRAIGHT_U"))
                elif rest == "SCHWA":
                    bch = "\u0410" if case_word == "CAPITAL" else "\u0430"
                    raw_decomp[cp] = (ord(bch), _synthetic_mod_hash8("CYR:SCHWA"))

    rows: list[tuple[int, int, int]] = []
    for cp in sorted(raw_decomp):
        bcp, m_acc = raw_decomp[cp]
        steps = 0
        while bcp in raw_decomp and steps < 8:
            nbcp, nm_acc = raw_decomp[bcp]
            m_acc = (m_acc + nm_acc) & 0xFF
            bcp = nbcp
            steps += 1
        rows.append((cp, bcp, m_acc if m_acc != 0 else 1))

    nfd_cp = np.array([r[0] for r in rows], dtype=np.uint16)
    nfd_base = np.array([r[1] for r in rows], dtype=np.uint16)
    nfd_mark = np.array([r[2] for r in rows], dtype=np.uint8)
    return nfd_cp, nfd_base, nfd_mark, {"total_entries": len(rows)}


def _extract_pinyin_tone(
    mandarin: dict[int, str],
    hanyu: dict[int, str],
    cantonese: dict[int, str],
    j_on: dict[int, str],
    kor: dict[int, str],
    cp: int,
) -> tuple[str, int]:
    py = mandarin.get(cp) or hanyu.get(cp)
    if not py:
        alt = cantonese.get(cp) or j_on.get(cp) or kor.get(cp) or ""
        return alt.lower(), 0
    nfd = unicodedata.normalize("NFD", py.lower())
    tone = 5
    out: list[str] = []
    for c in nfd:
        oc = ord(c)
        if oc == 0x0304:
            tone = 1
        elif oc == 0x0301:
            tone = 2
        elif oc == 0x030C:
            tone = 3
        elif oc == 0x0300:
            tone = 4
        elif unicodedata.category(c) == "Mn":
            continue
        else:
            out.append(c)
    return "".join(out), tone


def build_katana_v020_tables(unihan_zip: Path = DEFAULT_UNIHAN_ZIP) -> tuple[KatanaAuxTables, dict[str, Any]]:
    """Build v0.2.0 Katana tables with directional Unihan T -> S (`kSimplifiedVariant`) canonicalization."""
    rs_main: dict[int, tuple[int, int]] = {}
    rs_exta: dict[int, int] = {}
    mandarin: dict[int, str] = {}
    hanyu: dict[int, str] = {}
    cantonese: dict[int, str] = {}
    japanese_on: dict[int, str] = {}
    korean: dict[int, str] = {}
    four_corner: dict[int, str] = {}
    cangjie: dict[int, str] = {}
    simp_map: dict[int, int] = {}

    def parse_cp(s: str) -> int:
        return int(s[2:], 16)

    with zipfile.ZipFile(unihan_zip) as zf:
        with zf.open("Unihan_IRGSources.txt") as f:
            for raw in f:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3:
                    continue
                cp = parse_cp(p[0])
                if p[1] == "kRSUnicode":
                    first = p[2].split()[0]
                    rad_s, res_s = first.split(".")
                    rad = int(rad_s.rstrip("'"))
                    res = max(0, int(res_s))
                    if CJK_START <= cp <= CJK_END:
                        rs_main[cp] = (rad, res)
                    elif EXTA_START <= cp <= EXTA_END:
                        rs_exta[cp] = rad

        with zf.open("Unihan_Readings.txt") as f:
            for raw in f:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3:
                    continue
                cp = parse_cp(p[0])
                if not (CJK_START <= cp <= CJK_END):
                    continue
                fld, val = p[1], p[2]
                if fld == "kMandarin":
                    mandarin[cp] = val.split()[0]
                elif fld == "kHanyuPinyin":
                    hanyu[cp] = val.split(":", 1)[-1].split(",")[0].split()[0]
                elif fld == "kCantonese":
                    cantonese[cp] = val.split()[0]
                elif fld == "kJapaneseOn":
                    japanese_on[cp] = val.split()[0]
                elif fld == "kKorean":
                    korean[cp] = val.split()[0]

        with zf.open("Unihan_DictionaryLikeData.txt") as f:
            for raw in f:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3:
                    continue
                cp = parse_cp(p[0])
                if not (CJK_START <= cp <= CJK_END):
                    continue
                if p[1] == "kFourCornerCode":
                    four_corner[cp] = p[2].split()[0]
                elif p[1] == "kCangjie":
                    cangjie[cp] = p[2].split()[0]

        with zf.open("Unihan_Variants.txt") as f:
            for raw in f:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t")
                if len(p) < 3 or p[1] != "kSimplifiedVariant":
                    continue
                cp = parse_cp(p[0])
                if not (CJK_START <= cp <= CJK_END):
                    continue
                targets = [
                    int(tok.split("<")[0][2:], 16)
                    for tok in p[2].split()
                    if tok.startswith("U+")
                ]
                targets = [t for t in targets if t != cp and (CJK_START <= t <= CJK_END)]
                if targets:
                    simp_map[cp] = targets[0]

    canon_rep: dict[int, int] = {}
    for cp in range(CJK_START, CJK_END + 1):
        cur = cp
        seen = {cur}
        for _ in range(2):
            nxt = simp_map.get(cur)
            if nxt is None or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        canon_rep[cp] = cur

    used: set[int] = set()
    canon_code: dict[int, int] = {}
    overflows = 0
    secondary_probes = 0
    for rcp in sorted(set(canon_rep.values())):
        rad, resid = rs_main.get(rcp, (0, 0))
        py_base, tone = _extract_pinyin_tone(mandarin, hanyu, cantonese, japanese_on, korean, rcp)
        fc = four_corner.get(rcp, "")
        cj = cangjie.get(rcp, "")
        phon_base5 = (_fnv32_raw(py_base.encode("utf-8")) % 31) + 1 if py_base else 0
        tone2 = ((tone - 1) & 0x3) if (1 <= tone <= 4) else 0
        phon7 = (tone2 << 5) | phon_base5

        start_dis = _fnv32_raw(f"{resid}:{fc}:{cj}:{rcp}".encode("utf-8")) & 0x1F
        placed = False
        for step in range(32):
            dis = (start_dis + step) & 0x1F
            code = (rad & 0xFF) | (phon7 << 8) | (dis << 15)
            if code not in used:
                used.add(code)
                canon_code[rcp] = code
                placed = True
                break
        if not placed:
            for t_alt in range(1, 4):
                alt_phon7 = ((tone2 ^ t_alt) << 5) | phon_base5
                for step in range(32):
                    dis = (start_dis + step) & 0x1F
                    code = (rad & 0xFF) | (alt_phon7 << 8) | (dis << 15)
                    if code not in used:
                        used.add(code)
                        canon_code[rcp] = code
                        placed = True
                        secondary_probes += 1
                        break
                if placed:
                    break
        if not placed:
            overflows += 1
            canon_code[rcp] = (rad & 0xFF) | (phon7 << 8) | (start_dis << 15)

    cjk_lo = np.zeros((CJK_COUNT,), dtype=np.uint16)
    cjk_hi = np.zeros((CJK_COUNT // 2,), dtype=np.uint8)
    for idx, cp in enumerate(range(CJK_START, CJK_END + 1)):
        code = canon_code[canon_rep[cp]]
        cjk_lo[idx] = code & 0xFFFF
        hi4 = (code >> 16) & 0x0F
        if (idx & 1) == 0:
            cjk_hi[idx >> 1] |= hi4
        else:
            cjk_hi[idx >> 1] |= hi4 << 4

    runs: list[tuple[int, int]] = []
    cur_r = -1
    for idx, cp in enumerate(range(EXTA_START, EXTA_END + 1)):
        r = rs_exta.get(cp, 0)
        if r != cur_r:
            runs.append((idx, r))
            cur_r = r
    exta_start = np.array([r[0] for r in runs], dtype=np.uint16)
    exta_rad = np.array([r[1] for r in runs], dtype=np.uint8)

    nfd_cp, nfd_base, nfd_mark, nfd_stats = _build_axiom1_nfd_tables()
    aux = KatanaAuxTables(
        cjk_lo=cjk_lo,
        cjk_hi=cjk_hi,
        exta_start=exta_start,
        exta_rad=exta_rad,
        nfd_cp=nfd_cp,
        nfd_base=nfd_base,
        nfd_mark=nfd_mark,
    )
    stats = {
        "directional_t_to_s_mappings": len(simp_map),
        "canonical_reps": len(set(canon_rep.values())),
        "unique_u20_codes": len(used),
        "secondary_tone_probes": secondary_probes,
        "overflows": overflows,
        "nfd_entries": nfd_stats["total_entries"],
        "exta_rle_runs": len(runs),
        "total_bytes": aux.total_bytes(),
    }
    return aux, stats
