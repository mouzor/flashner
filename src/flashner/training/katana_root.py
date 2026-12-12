"""Katana-Root (x) Affix primitives: RollingM61, u8 PtrHash, Cuckoo affix LUT, and SO(2)^16 rotors.

Bit-exact Python reference matching the native Rust `katana_root` implementation:
  - Single-pass `F_{2^61 - 1}` rolling hash (`RollingM61`)
  - Canonical `u8` PtrHash (`mphf_pilots: u8[B]`) with offline bucket-eviction solver
  - Fused `lex_meta: u64[S]` (`fp32 [0..31] | pmask16 [32..47] | scale_f16 [48..63]`)
  - L1D 2-choice Cuckoo `affix_lut: u64[1024]` (`affix_id [0..8] | flags [9..15] | pmask16 [16..31] | fp32 [32..63]`)
  - Longest-stem-first + `FLAG_AGGLUT_CHAIN`-gated right-to-left suffix peeling
  - Orthogonal subspace-split `SO(2)^16` Givens rotor (`d_root=32, d_flex=32`)
"""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .katana_tables import (
    GOLDEN64,
    MASK32,
    MASK64,
    _APOSTROPHE_CPS,
    lowercase_cps_context_free,
)

M61 = (1 << 61) - 1
MAX_ROLL_CPS = 128
AFFIX_LUT_SIZE = 1024
SINGLE_AFFIX_CAP = 448      # affix_id 1..448 = single productive affixes; 449..511 = inner agglutinative chains
INNER_CHAIN_OFFSET = 448
INNER_CHAIN_EXACT_CAP = 48  # 1..48 -> exact `inner_chain_keys: u32[48]` (192 B L1D); 49..63 -> fallback hash buckets
INNER_CHAIN_FALLBACK_MOD = 15
INNER_CHAIN_CAP = 63        # 1..63 -> rows 449..511 in 512-row rotor/vec tables
ROTOR_TABLE_ROWS = 512
L_MIN_STEM = 3
L_MAX_SFX = 5

FLAG_AGGLUT_CHAIN = 0x01    # bit 0 of affix_lut flags: eligible for r >= 2 multi-suffix peel


# ---------------------------------------------------------------------------
# 1. Mersenne-61 Rolling Hash & SplitMix64
# ---------------------------------------------------------------------------

def mul_m61(a: int, b: int) -> int:
    p = a * b
    s = (p & M61) + (p >> 61)
    return s - M61 if s >= M61 else s


def add_m61(a: int, b: int) -> int:
    s = a + b
    return s - M61 if s >= M61 else s


def sub_m61(a: int, b: int) -> int:
    return a - b if a >= b else (a + M61 - b)


def splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def sample_random_m61_base() -> int:
    """Sample a CSPRNG odd generator `B in [3, M61 - 2]` once per `.fln` / cache build."""
    while True:
        b = (secrets.randbits(61) & M61) | 1
        if 3 <= b <= M61 - 2:
            return b


class RollingM61:
    """Exact mirror of `katana_root::RollingM61` (`<= 128` codepoints)."""

    __slots__ = ("base", "len", "h", "pw")

    def __init__(self, base: int) -> None:
        self.base = base % M61
        self.len = 0
        self.h = [0] * (MAX_ROLL_CPS + 1)
        self.pw = [0] * (MAX_ROLL_CPS + 1)
        self.pw[0] = 1

    def load_cps(self, low_cps: Sequence[int]) -> int:
        m = min(len(low_cps), MAX_ROLL_CPS)
        self.len = m
        b = self.base
        h_arr = self.h
        pw_arr = self.pw
        h_cur = 0
        pw_cur = 1
        for k in range(m):
            h_cur = add_m61(mul_m61(h_cur, b), int(low_cps[k]) + 1)
            pw_cur = mul_m61(pw_cur, b)
            h_arr[k + 1] = h_cur
            pw_arr[k + 1] = pw_cur
        return m

    def sub_hash(self, i: int, j: int) -> int:
        return sub_m61(self.h[j], mul_m61(self.h[i], self.pw[j - i]))

    def prefix(self, k: int) -> int:
        return self.h[k]


def m61_hash_cps(low_cps: Sequence[int], base: int) -> int:
    h = 0
    b = base % M61
    for cp in low_cps[:MAX_ROLL_CPS]:
        h = add_m61(mul_m61(h, b), int(cp) + 1)
    return h


def m61_hash_str(low_s: str, base: int) -> int:
    return m61_hash_cps([ord(c) for c in low_s], base)


# ---------------------------------------------------------------------------
# 2. Lexicon Metadata, Cuckoo Affix LUT, and Inner Chain Keys
# ---------------------------------------------------------------------------

def stem_fp32(h64: int) -> int:
    """31-bit non-zero verification fingerprint matching `katana_root::stem_fp32`."""
    return ((h64 >> 17) & MASK32) | 1


def pack_lex_meta(fp32: int, pmask16: int, scale_f16_bits: int = 0) -> int:
    return (fp32 & MASK32) | ((pmask16 & 0xFFFF) << 32) | ((scale_f16_bits & 0xFFFF) << 48)


def decode_lex_meta(w: int) -> tuple[int, int, int]:
    return w & MASK32, (w >> 32) & 0xFFFF, (w >> 48) & 0xFFFF


def affix_key(sfx_hash: int, script: int, length: int) -> int:
    """Exact mirror of `katana_root::affix_key`."""
    return splitmix64(sfx_hash ^ ((script & 0xFF) << 56) ^ ((length & 0xFF) << 48))


def affix_fp32(key: int) -> int:
    """Exact mirror of `katana_root::affix_fp32`."""
    return ((key >> 32) & MASK32) | 1


def pack_affix_lut_entry(affix_id: int, flags: int, pmask_aff: int, fp32_aff: int) -> int:
    assert 1 <= affix_id <= 511
    assert (pmask_aff & 1) == 0, "Bit 0 of pmask_aff must be 0 to guard indeclinable stems"
    return (affix_id & 0x1FF) | ((flags & 0x7F) << 9) | ((pmask_aff & 0xFFFF) << 16) | ((fp32_aff & MASK32) << 32)


def probe_affix_lut(lut: np.ndarray, key: int) -> tuple[int, int, int] | None:
    """2-choice Cuckoo probe matching `katana_root::probe_affix_lut`. Returns `(affix_id, flags, pmask_aff)`."""
    fp = affix_fp32(key)
    b0 = key & 0x3FF
    b1 = (key >> 10) & 0x3FF
    e0 = int(lut[b0])
    e1 = int(lut[b1])
    if ((e0 >> 32) & MASK32) == fp:
        e = e0
    elif ((e1 >> 32) & MASK32) == fp:
        e = e1
    else:
        return None
    aid = e & 0x1FF
    if aid == 0:
        return None
    return aid, (e >> 9) & 0x7F, (e >> 16) & 0xFFFF


def build_cuckoo_affix_lut(entries: Sequence[tuple[int, int, int, int]]) -> np.ndarray:
    """Build 0-collision 2-choice Cuckoo `affix_lut: u64[1024]`.

    Each item in `entries` is `(key_u64, affix_id_1..448, flags_u7, pmask_aff_u16)`.
    Uses non-backtracking Cuckoo kicks (`evict_b != prev_b`) with deterministic RNG tie-breaking.
    """
    if len(entries) > SINGLE_AFFIX_CAP:
        raise ValueError(f"Too many affixes ({len(entries)} > {SINGLE_AFFIX_CAP}) for 1024-entry Cuckoo LUT")
    rng = np.random.default_rng(20260401)
    lut = np.zeros((AFFIX_LUT_SIZE,), dtype=np.uint64)
    keys_at = [-1] * AFFIX_LUT_SIZE

    for idx, (key, aid, flg, pmask) in enumerate(entries):
        word = pack_affix_lut_entry(aid, flg, pmask, affix_fp32(key))
        cur_w = word
        cur_k = key
        cur_idx = idx
        prev_b = -1
        placed = False
        for _step in range(1024):
            b0 = cur_k & 0x3FF
            b1 = (cur_k >> 10) & 0x3FF
            if int(lut[b0]) == 0:
                lut[b0] = np.uint64(cur_w)
                keys_at[b0] = cur_idx
                placed = True
                break
            if int(lut[b1]) == 0:
                lut[b1] = np.uint64(cur_w)
                keys_at[b1] = cur_idx
                placed = True
                break
            if b0 == b1:
                evict_b = b0
            elif prev_b == b0:
                evict_b = b1
            elif prev_b == b1:
                evict_b = b0
            else:
                evict_b = b0 if int(rng.integers(0, 2)) == 0 else b1
            old_w = int(lut[evict_b])
            old_idx = keys_at[evict_b]
            old_k = entries[old_idx][0]
            lut[evict_b] = np.uint64(cur_w)
            keys_at[evict_b] = cur_idx
            prev_b = evict_b
            cur_w, cur_k, cur_idx = old_w, old_k, old_idx
        if not placed:
            raise RuntimeError(f"Cuckoo placement failed at affix #{idx} (total={len(entries)})")
    return lut


# Precomputed 256-entry SplitMix64 pilot table for branchless u8 PtrHash
_PILOT_MIX_U64 = tuple(splitmix64(p) for p in range(256))


def pack_inner_chain_key_u32(inner_ids: Sequence[int]) -> int:
    """Pack up to 3 inner 9-bit affix IDs `(a_1, a_2, a_3)` into a non-zero 27-bit `u32` key."""
    a1 = int(inner_ids[0]) & 0x1FF if len(inner_ids) >= 1 else 0
    a2 = int(inner_ids[1]) & 0x1FF if len(inner_ids) >= 2 else 0
    a3 = int(inner_ids[2]) & 0x1FF if len(inner_ids) >= 3 else 0
    return a1 | (a2 << 9) | (a3 << 18)


def unpack_inner_chain_key_u32(key_u32: int) -> tuple[int, ...]:
    out = []
    for sh in (0, 9, 18):
        aid = (int(key_u32) >> sh) & 0x1FF
        if aid != 0:
            out.append(aid)
    return tuple(out)


def build_inner_chain_table_u32(chain_tuples: Sequence[Sequence[int]]) -> tuple[np.ndarray, dict[tuple[int, ...], int]]:
    """Build sorted `inner_chain_keys: uint32[48]` (`192 B` zero-alloc L1D table for Rust `binary_search`)."""
    dedup_keys = list(
        dict.fromkeys(pack_inner_chain_key_u32(t) for t in chain_tuples if t and pack_inner_chain_key_u32(t) != 0)
    )[:INNER_CHAIN_EXACT_CAP]
    uniq_keys = sorted(dedup_keys)
    arr = np.zeros((INNER_CHAIN_EXACT_CAP,), dtype=np.uint32)
    cmap: dict[tuple[int, ...], int] = {}
    for idx, k32 in enumerate(uniq_keys):
        arr[idx] = np.uint32(k32)
        cmap[unpack_inner_chain_key_u32(k32)] = idx + 1
    return arr, cmap


# ---------------------------------------------------------------------------
# 3. KatanaRootLexicon (u8 PtrHash + Longest-Stem / Agglutinative Peel)
# ---------------------------------------------------------------------------

@dataclass
class KatanaRootLexicon:
    """`Katana-Root (x) Affix` paradigm lexicon with canonical `u8` PtrHash pilots."""

    m61_base: int
    num_buckets: int
    num_slots: int
    pilots_u8: np.ndarray        # uint8[num_buckets] (e.g. 32,768 B)
    lex_meta: np.ndarray         # uint64[num_slots]  (fp32 | pmask16<<32 | scale_f16<<48)
    affix_lut: np.ndarray        # uint64[1024]       (8,192 B L1D Cuckoo table)
    inner_chain_map: dict[tuple[int, ...], int]  # (a_1, ..., a_{r-1}) -> 1..48
    inner_chain_keys: np.ndarray | None = None   # uint32[48] sorted keys (`192 B`)

    def __post_init__(self) -> None:
        if self.num_buckets <= 0 or (self.num_buckets & (self.num_buckets - 1)) != 0:
            raise ValueError(f"num_buckets must be power of two, got {self.num_buckets}")
        self._bucket_shift = 64 - int(math.log2(self.num_buckets))
        self._bucket_mask = self.num_buckets - 1
        if self.inner_chain_keys is None:
            arr = np.zeros((INNER_CHAIN_EXACT_CAP,), dtype=np.uint32)
            for tup, cid in self.inner_chain_map.items():
                if 1 <= cid <= INNER_CHAIN_EXACT_CAP:
                    arr[cid - 1] = np.uint32(pack_inner_chain_key_u32(tup))
            self.inner_chain_keys = arr
        self._key_to_cid: dict[int, int] = {
            int(k): idx + 1 for idx, k in enumerate(self.inner_chain_keys.tolist()) if int(k) != 0
        }

    def ptrhash_slot(self, h64: int) -> int:
        b = (h64 >> self._bucket_shift) & self._bucket_mask
        p = int(self.pilots_u8[b])
        mixed = (((h64 ^ _PILOT_MIX_U64[p]) & MASK64) * GOLDEN64) & MASK64
        return ((mixed >> 32) * self.num_slots) >> 32

    def probe_stem_m61(self, h_m61: int) -> tuple[int, int, bool]:
        """Probe PtrHash on field hash `h_m61`. Returns `(slot, pmask16, fp_hit)`."""
        h64 = splitmix64(h_m61)
        slot = self.ptrhash_slot(h64)
        w = int(self.lex_meta[slot])
        if (w & MASK32) == stem_fp32(h64):
            return slot, (w >> 32) & 0xFFFF, True
        return 0, 0, False

    def lookup_inner_chain_id(self, inner_ids: Sequence[int]) -> int:
        """Zero-alloc O(1) inner chain lookup matching `inner_chain_keys: u32[48]` + `49..63` fallback."""
        if not inner_ids:
            return 0
        k32 = pack_inner_chain_key_u32(inner_ids)
        cid = self._key_to_cid.get(k32)
        if cid is not None:
            return cid
        return INNER_CHAIN_EXACT_CAP + 1 + (splitmix64(k32) % INNER_CHAIN_FALLBACK_MOD)

    @staticmethod
    def resolve_inner_chain_id(inner_ids: Sequence[int], chain_map: dict[tuple[int, ...], int]) -> int:
        if not inner_ids:
            return 0
        tup = tuple(int(x) for x in inner_ids[:3])
        cid = chain_map.get(tup)
        if cid is not None:
            return cid
        k32 = pack_inner_chain_key_u32(tup)
        return INNER_CHAIN_EXACT_CAP + 1 + (splitmix64(k32) % INNER_CHAIN_FALLBACK_MOD)

    def lookup_cps(
        self,
        low_cps: Sequence[int],
        script_major: int,
        roll: RollingM61 | None = None,
    ) -> tuple[int, bool, bool, int, int, int, int]:
        """Execute single-pass longest-stem lookup with bounded agglutinative suffix peeling.

        Returns:
          `(slot, in_vocab, is_split, affix_id_0, inner_chain_id, stem_len_cps, canonical_stem_m61)`
        """
        r = roll if roll is not None else RollingM61(self.m61_base)
        m = r.load_cps(low_cps)
        if m == 0:
            return 0, False, False, 0, 0, 0, 0

        # 1. Exact stem match (k = m, ell = 0, bit 0 of pmask16 must be 1)
        h_full = r.prefix(m)
        sl0, pm0, hit0 = self.probe_stem_m61(h_full)
        if hit0 and (pm0 & 1) != 0:
            return sl0, True, False, 0, 0, m, h_full

        # Only alphabetical scripts with inflectional morphology participate in suffix peeling
        if script_major not in (1, 2, 6, 7) or m <= L_MIN_STEM:
            return 0, False, False, 0, 0, m, h_full

        lut = self.affix_lut
        outer_oov_affix = 0

        # 2. Single-suffix inflectional scan (r = 1, k = m - 1 descending to max(L_MIN_STEM, m - L_MAX_SFX))
        k_min = max(L_MIN_STEM, m - L_MAX_SFX)
        for k in range(m - 1, k_min - 1, -1):
            sfx_len = m - k
            ah = probe_affix_lut(lut, affix_key(r.sub_hash(k, m), script_major, sfx_len))
            if ah is None:
                continue
            aid, _flg, pmask_aff = ah
            if outer_oov_affix == 0:
                outer_oov_affix = aid

            sl, pm_stem, hit = self.probe_stem_m61(r.prefix(k))
            if hit and (pm_stem & pmask_aff) != 0:
                return sl, True, True, aid, 0, k, r.prefix(k)

            # Check internal apostrophe connector right before suffix (e.g. `Ankara'da` -> k_apos=k-1)
            if k > L_MIN_STEM and low_cps[k - 1] in _APOSTROPHE_CPS:
                sl_a, pm_a, hit_a = self.probe_stem_m61(r.prefix(k - 1))
                if hit_a and (pm_a & pmask_aff) != 0:
                    return sl_a, True, True, aid, 0, k - 1, r.prefix(k - 1)

        # 3. Bounded right-to-left agglutinative peel (2 <= r <= 4, strictly `FLAG_AGGLUT_CHAIN`-gated)
        if m >= 6:
            cur = m
            chain: list[tuple[int, int]] = []  # [(affix_id, pmask_aff), ...] outermost-first
            for _step in range(4):
                max_l = min(L_MAX_SFX, cur - L_MIN_STEM)
                if max_l < 1:
                    break
                matched_step: tuple[int, int, int] | None = None
                for ell in range(max_l, 0, -1):
                    cand_k = cur - ell
                    ah = probe_affix_lut(lut, affix_key(r.sub_hash(cand_k, cur), script_major, ell))
                    if ah is not None and (ah[1] & FLAG_AGGLUT_CHAIN) != 0:
                        matched_step = (cand_k, ah[0], ah[2])
                        break
                if matched_step is None:
                    break
                next_cur, aid_s, pm_s = matched_step
                chain.append((aid_s, pm_s))
                if next_cur > L_MIN_STEM and low_cps[next_cur - 1] in _APOSTROPHE_CPS:
                    next_cur -= 1
                cur = next_cur
                if len(chain) >= 2:
                    sl_c, pm_c, hit_c = self.probe_stem_m61(r.prefix(cur))
                    if hit_c and (pm_c & pm_s) != 0:
                        a0 = chain[0][0]
                        inner_cid = self.lookup_inner_chain_id([x[0] for x in chain[1:]])
                        return sl_c, True, True, a0, inner_cid, cur, r.prefix(cur)

        return 0, False, False, outer_oov_affix, 0, m, h_full

    def lookup_token(self, token: str, ortho12: int | None = None) -> tuple[int, bool, bool, int, int, int, int]:
        from .u2_stem import u2_compute_ortho12

        low_cps = lowercase_cps_context_free(token)
        oid = u2_compute_ortho12(token) if ortho12 is None else (ortho12 & 0xFFF)
        script_major = (oid >> 3) & 0x7
        return self.lookup_cps(low_cps, script_major)

    @classmethod
    def build_u8_ptrhash(
        cls,
        stems_and_pmasks: Sequence[tuple[str, int]],
        m61_base: int,
        affix_lut: np.ndarray,
        inner_chain_map: dict[tuple[int, ...], int],
        num_buckets: int = 32768,
        num_slots: int = 98304,
    ) -> KatanaRootLexicon:
        """Build canonical `u8`-pilot PtrHash (`arXiv:2502.15539`) with offline bucket eviction."""
        if len(stems_and_pmasks) > int(num_slots * 0.98):
            raise ValueError(f"Too many stems ({len(stems_and_pmasks)}) for {num_slots} slots")
        b_shift = 64 - int(math.log2(num_buckets))
        b_mask = num_buckets - 1

        seen_h64: set[int] = set()
        buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(num_buckets)]
        for stem_s, pmask16 in stems_and_pmasks:
            h_m61 = m61_hash_cps(lowercase_cps_context_free(stem_s), m61_base)
            h64 = splitmix64(h_m61)
            if h64 in seen_h64:
                raise ValueError(f"Duplicate stem hash64 encountered for {stem_s!r}")
            seen_h64.add(h64)
            fp = stem_fp32(h64)
            b = (h64 >> b_shift) & b_mask
            buckets[b].append((h64, fp, int(pmask16) & 0xFFFF))

        pilots = np.zeros((num_buckets,), dtype=np.uint8)
        slot_owner = np.full((num_slots,), -1, dtype=np.int32)
        bucket_slots: list[list[int]] = [[] for _ in range(num_buckets)]

        unplaced = sorted([bi for bi in range(num_buckets) if buckets[bi]], key=lambda bi: len(buckets[bi]), reverse=True)
        evict_counts = np.zeros((num_buckets,), dtype=np.int32)
        rng = np.random.default_rng(20260205)

        stack: list[int] = list(reversed(unplaced))  # pop() gives largest bucket first
        max_ops = num_buckets * 40
        ops = 0

        while stack:
            ops += 1
            if ops > max_ops:
                raise RuntimeError(f"u8 PtrHash exceeded max_ops={max_ops} ({len(stack)} buckets left)")
            bi = stack.pop()
            items = buckets[bi]
            k_len = len(items)
            p_start = int(rng.integers(0, 256))

            placed = False
            best_p = -1
            best_cost = 1 << 30
            best_cands: list[int] = []
            best_evicts: set[int] = set()

            for step in range(256):
                p = (p_start + step) & 0xFF
                pmix = _PILOT_MIX_U64[p]
                cands: list[int] = []
                cset: set[int] = set()
                intra_ok = True
                for h64, _, _ in items:
                    mixed = (((h64 ^ pmix) & MASK64) * GOLDEN64) & MASK64
                    sl = ((mixed >> 32) * num_slots) >> 32
                    if sl in cset:
                        intra_ok = False
                        break
                    cset.add(sl)
                    cands.append(sl)
                if not intra_ok:
                    continue

                if all(slot_owner[sl] < 0 for sl in cands):
                    pilots[bi] = p
                    bucket_slots[bi] = cands
                    for sl in cands:
                        slot_owner[sl] = bi
                    placed = True
                    break

                # Score candidate eviction cost: strongly prefer evicting tiny, rarely-evicted buckets
                ev_b: set[int] = set()
                cost = 0
                valid_ev = True
                for sl in cands:
                    ow = int(slot_owner[sl])
                    if ow >= 0:
                        if len(buckets[ow]) > k_len + 2:
                            valid_ev = False
                            break
                        if ow not in ev_b:
                            ev_b.add(ow)
                            cost += (len(buckets[ow]) * 16) + int(evict_counts[ow]) * 64
                if valid_ev and cost < best_cost:
                    best_cost = cost
                    best_p = p
                    best_cands = cands
                    best_evicts = ev_b

            if not placed:
                if best_p < 0:
                    raise RuntimeError(f"u8 PtrHash failed to find valid pilot for bucket {bi} (size={k_len})")
                for ow in best_evicts:
                    for osl in bucket_slots[ow]:
                        slot_owner[osl] = -1
                    bucket_slots[ow] = []
                    evict_counts[ow] += 1
                    stack.append(ow)
                pilots[bi] = best_p
                bucket_slots[bi] = best_cands
                for sl in best_cands:
                    slot_owner[sl] = bi

        lex_meta = np.zeros((num_slots,), dtype=np.uint64)
        for bi in range(num_buckets):
            if not buckets[bi]:
                continue
            for (_, fp, pm), sl in zip(buckets[bi], bucket_slots[bi]):
                assert slot_owner[sl] == bi
                lex_meta[sl] = np.uint64(pack_lex_meta(fp, pm, 0))

        return cls(
            m61_base=m61_base,
            num_buckets=num_buckets,
            num_slots=num_slots,
            pilots_u8=pilots,
            lex_meta=lex_meta,
            affix_lut=affix_lut,
            inner_chain_map=dict(inner_chain_map),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> KatanaRootLexicon:
        z = np.load(path, allow_pickle=True)
        keys_arr = z["inner_chain_keys"].astype(np.uint32)
        cmap = {
            unpack_inner_chain_key_u32(int(k)): idx + 1
            for idx, k in enumerate(keys_arr.tolist())
            if int(k) != 0
        }
        m61_arr = z["m61_base"]
        m61_val = int(m61_arr[0]) if np.ndim(m61_arr) > 0 else int(m61_arr)
        nb_arr = z["num_buckets"]
        nb_val = int(nb_arr[0]) if np.ndim(nb_arr) > 0 else int(nb_arr)
        ns_arr = z["num_slots"]
        ns_val = int(ns_arr[0]) if np.ndim(ns_arr) > 0 else int(ns_arr)
        pil_key = "pilots_u8" if "pilots_u8" in z.files else "mphf_pilots"
        return cls(
            m61_base=m61_val,
            num_buckets=nb_val,
            num_slots=ns_val,
            pilots_u8=z[pil_key].astype(np.uint8),
            lex_meta=z["lex_meta"].astype(np.uint64),
            affix_lut=z["affix_lut"].astype(np.uint64),
            inner_chain_map=cmap,
            inner_chain_keys=keys_arr,
        )

    def save_npz(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            m61_base=np.array([self.m61_base], dtype=np.uint64),
            num_buckets=np.array([self.num_buckets], dtype=np.int64),
            num_slots=np.array([self.num_slots], dtype=np.int64),
            pilots_u8=self.pilots_u8.astype(np.uint8),
            lex_meta=self.lex_meta.astype(np.uint64),
            affix_lut=self.affix_lut.astype(np.uint64),
            inner_chain_keys=self.inner_chain_keys.astype(np.uint32)
            if self.inner_chain_keys is not None
            else np.zeros((INNER_CHAIN_EXACT_CAP,), dtype=np.uint32),
        )


# ---------------------------------------------------------------------------
# 4. TokFeat 40-Byte Bit-Packing & Unpacking Helpers
# ---------------------------------------------------------------------------

def stem_len_to_bin2(stem_len: int) -> int:
    if stem_len <= 2:
        return 0
    if stem_len <= 4:
        return 1
    if stem_len <= 6:
        return 2
    return 3


def pack_tok_lex_slot_u32(slot: int, affix_id_0: int, inner_chain_id: int) -> int:
    """Pack `(slot [0..16], affix_id_0 [17..25], inner_chain_id [26..31])` into `lex_slot: u32`."""
    return (slot & 0x1FFFF) | ((affix_id_0 & 0x1FF) << 17) | ((inner_chain_id & 0x3F) << 26)


def unpack_tok_lex_slot_u32(packed_u32: int) -> tuple[int, int, int]:
    return packed_u32 & 0x1FFFF, (packed_u32 >> 17) & 0x1FF, (packed_u32 >> 26) & 0x3F


def pack_tok_ortho_u16(ortho12: int, attach_prev: int, attach_next: int, stem_len_bin2: int) -> int:
    """Pack `(ortho12 [0..11], attach_prev [12], attach_next [13], stem_len_bin2 [14..15])` into `u16`."""
    return (
        (ortho12 & 0x0FFF)
        | ((attach_prev & 1) << 12)
        | ((attach_next & 1) << 13)
        | ((stem_len_bin2 & 0x3) << 14)
    )


def unpack_tok_ortho_u16(ortho_u16: int) -> tuple[int, int, int, int]:
    return (
        ortho_u16 & 0x0FFF,
        (ortho_u16 >> 12) & 1,
        (ortho_u16 >> 13) & 1,
        (ortho_u16 >> 14) & 0x3,
    )


def pack_tok_flags_u16(
    in_vocab: bool | int,
    is_split: bool | int,
    has_affix: bool | int,
    ng_sign12: int,
) -> tuple[int, int]:
    """Pack `(in_vocab_byte, pad_sign_hi8_byte)` for `TokFeat` offsets 14..15 (`2 B` total)."""
    b0 = (
        (1 if in_vocab else 0)
        | ((1 if is_split else 0) << 1)
        | ((1 if has_affix else 0) << 2)
        | ((ng_sign12 & 0xF) << 4)
    )
    b1 = (ng_sign12 >> 4) & 0xFF
    return b0, b1


def unpack_tok_flags_u16(b0: int, b1: int) -> tuple[int, int, int, int]:
    ng_sign12 = ((b0 >> 4) & 0xF) | ((b1 & 0xFF) << 4)
    return b0 & 1, (b0 >> 1) & 1, (b0 >> 2) & 1, ng_sign12


# ---------------------------------------------------------------------------
# 5. SO(2)^16 Subspace-Split Rotor Reference NumPy Helpers
# ---------------------------------------------------------------------------

def init_rotor_tables_np(
    num_rows: int = ROTOR_TABLE_ROWS,
    inner_chain_map: dict[tuple[int, ...], int] | None = None,
    seed: int = 20260301,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize `(affix_rotor_cs: f32[512, 16, 2], affix_vec: f32[512, 32])` with exact unit complex norm.

    - Row 0: exact identity rotor `(cos=1, sin=0)^16` and zero vector `0^32`.
    - Rows 1..448: small angle `theta ~ N(0, 0.15^2)` unit rotors `(cos theta, sin theta)` + `N(0, 0.03^2)` vec.
    - Rows 449..511: exact `prod_{q=1}^{r-1} rol_q(z_{a_q})` and `sum_{q=1}^{r-1} 2^{-q} u_{a_q}` for inner chains.
    """
    rng = np.random.default_rng(seed)
    rotor_cs = np.zeros((num_rows, 16, 2), dtype=np.float32)
    rotor_cs[:, :, 0] = 1.0  # identity cos=1, sin=0
    affix_vec = np.zeros((num_rows, 32), dtype=np.float32)

    thetas = rng.normal(0.0, 0.15, size=(SINGLE_AFFIX_CAP, 16)).astype(np.float32)
    rotor_cs[1 : 1 + SINGLE_AFFIX_CAP, :, 0] = np.cos(thetas)
    rotor_cs[1 : 1 + SINGLE_AFFIX_CAP, :, 1] = np.sin(thetas)
    affix_vec[1 : 1 + SINGLE_AFFIX_CAP] = rng.normal(0.0, 0.03, size=(SINGLE_AFFIX_CAP, 32)).astype(np.float32)

    if inner_chain_map:
        for chain_tup, cid in inner_chain_map.items():
            row_idx = INNER_CHAIN_OFFSET + int(cid)
            if not (INNER_CHAIN_OFFSET < row_idx < num_rows):
                continue
            zc = np.ones((16,), dtype=np.float32)
            zs = np.zeros((16,), dtype=np.float32)
            u_sum = np.zeros((32,), dtype=np.float32)
            for q_idx, aid in enumerate(chain_tup, start=1):
                rc = np.roll(rotor_cs[aid, :, 0], shift=q_idx % 16)
                rs = np.roll(rotor_cs[aid, :, 1], shift=q_idx % 16)
                zc, zs = (zc * rc - zs * rs), (zc * rs + zs * rc)
                u_sum += (0.5 ** q_idx) * affix_vec[aid]
            norm = np.sqrt(np.maximum(zc * zc + zs * zs, 1e-12))
            rotor_cs[row_idx, :, 0] = zc / norm
            rotor_cs[row_idx, :, 1] = zs / norm
            affix_vec[row_idx] = u_sum
    return rotor_cs, affix_vec


def compose_katana_root_affix_np(
    e_stem: np.ndarray,
    in_vocab: np.ndarray,
    affix_id_0: np.ndarray,
    inner_chain_id: np.ndarray,
    rotor_cs: np.ndarray,
    affix_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference for `SO(2)^16` subspace-split stem composition.

    Args:
      - `e_stem`: `[..., 64]` (`[e_root(0..32); e_flex(32..64)]`)
      - `in_vocab`: `[...]` (`0` or `1`)
      - `affix_id_0`: `[...]` (`0..448`)
      - `inner_chain_id`: `[...]` (`0..63`)
      - `rotor_cs`: `[512, 16, 2]` (`cos, sin`, normalized per row)
      - `affix_vec`: `[512, 32]`

    Returns:
      - `e_lex`: `[..., 64]` (when `in_vocab==0` and `affix_id_0 > 0`, `e_root=0` and `e_flex = u_chain`)
      - `u_chain`: `[..., 32]` (direct surface affix state for `MorphSimplex16` bypass)
    """
    inv = (in_vocab > 0).astype(np.float32)[..., None]
    e_masked = e_stem.astype(np.float32) * inv
    e_root = e_masked[..., :32]
    e_flex = e_masked[..., 32:].reshape(*e_masked.shape[:-1], 16, 2)

    z0 = rotor_cs[affix_id_0]
    u0 = affix_vec[affix_id_0]

    ic_i32 = np.asarray(inner_chain_id, dtype=np.int32)
    has_inner = ic_i32 > 0
    inner_rows = np.where(has_inner, INNER_CHAIN_OFFSET + ic_i32, 0)
    zi = rotor_cs[inner_rows]
    ui = np.where(has_inner[..., None], affix_vec[inner_rows], 0.0)

    zc = z0[..., 0] * zi[..., 0] - z0[..., 1] * zi[..., 1]
    zs = z0[..., 0] * zi[..., 1] + z0[..., 1] * zi[..., 0]

    fx = e_flex[..., 0]
    fy = e_flex[..., 1]
    rot_x = zc * fx - zs * fy
    rot_y = zs * fx + zc * fy
    rot_flex = np.stack([rot_x, rot_y], axis=-1).reshape(*e_masked.shape[:-1], 32)

    u_chain = u0 + ui
    e_lex = np.concatenate([e_root, rot_flex + u_chain], axis=-1)
    return e_lex, u_chain


def sha1_katana_fingerprint(lex: KatanaRootLexicon) -> str:
    h = hashlib.sha1()
    h.update(int(lex.m61_base).to_bytes(8, "little"))
    h.update(lex.pilots_u8.tobytes())
    h.update(lex.lex_meta[:256].tobytes())
    h.update(lex.affix_lut.tobytes())
    return h.hexdigest()[:12]
