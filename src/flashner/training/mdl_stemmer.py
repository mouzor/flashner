"""Unsupervised Distributional-Invariant MDL Stemmer & `Katana-Root (x) Affix` Lexicon Builder.

Zero hardcoded suffix dictionaries or wordlists:
  1. Nominal Entity-Span Attestation Filter: discovers productive nominal/proper-name inflectional
     affixes `a in Sigma_sigma^{1..5}` purely from the training corpus vocabulary statistics.
  2. Harris-Goldsmith Stem-Bleeding Elimination (`bleed_ratio(a, p)`): eliminates stem-bleeding
     pseudo-suffixes (`-вой = в+ой`, `-ну = н+у`, `-вна = вн+а`, `-ский = ск+ий`, `-ra = r+a`) where
     prefix `p` belongs to the invariant stem across the stem's paradigm.
  3. Greenberg Peripheral-Inflection / Re-Entry Closure: separates non-terminal derivational
     stem-formers (`-ов, -ев, -ин, -ск, -вн, -ник, -вич`) from terminal case/number inflections,
     paired with strict paradigm-level distributional invariance `D_JS <= 0.030` bits.
  4. Apostrophe & Post-Inflectional Chain Analyzer (`FLAG_AGGLUT_CHAIN = 0x01`): identifies true
     agglutinative suffixes (`Ankara'dakilerden -> ankara + ['da, ki, ler, den]`) without mislabeling
     fusional languages.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import katana_lexicon as kv

TAU_JS_BITS = 0.030


def has_forbidden_unseen_char(s: str) -> bool:
    """Reject Bengali U+0980..U+09FF and unseen Azerbaijani/Catalan `Ə/ə/Ŀ/ŀ`."""
    for ch in s:
        cp = ord(ch)
        if 0x0980 <= cp <= 0x09FF:
            return True
        if cp in (0x018F, 0x0259, 0x013F, 0x0140):
            return True
    return False


def pure_morph_script(low: str) -> int:
    """Return `script_major in {1, 2, 6, 7}` if `low` is pure alphabetic (+ optional internal apostrophe), else `0`."""
    sc = 0
    n_alpha = 0
    for ch in low:
        cp = ord(ch)
        if cp in kv._APOSTROPHE_CPS:
            continue
        if kv.is_mn_cp(cp) or kv.is_mc_cp(cp):
            continue
        if not kv.is_alpha_cp(cp):
            return 0
        n_alpha += 1
        if (0x0400 <= cp <= 0x052F) or (0x2DE0 <= cp <= 0x2DFF) or (0xA640 <= cp <= 0xA69F) or (0x1C80 <= cp <= 0x1C8F):
            cur = 1
        elif (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A) or (0x00C0 <= cp <= 0x02AF) or (0x1E00 <= cp <= 0x1EFF):
            cur = 2
        elif (0x0590 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB1D <= cp <= 0xFEFF):
            cur = 6
        elif 0x0900 <= cp <= 0x0D7F:
            cur = 7
        else:
            return 0
        if sc == 0:
            sc = cur
        elif sc != cur:
            return 0
    return sc if n_alpha >= 1 else 0


def is_pure_alpha_sfx(sfx: str) -> bool:
    return bool(sfx) and all(kv.is_alpha_cp(ord(c)) or kv.is_mn_cp(ord(c)) or kv.is_mc_cp(ord(c)) for c in sfx)


def js_divergence_bits(p_counts: np.ndarray, q_counts: np.ndarray, prior: float = 0.25) -> float:
    k = len(p_counts)
    p = (p_counts + prior) / (float(p_counts.sum()) + k * prior)
    q = (q_counts + prior) / (float(q_counts.sum()) + k * prior)
    m = 0.5 * (p + q)
    kl_p = float(np.sum(p * np.log2(np.maximum(p, 1e-15) / np.maximum(m, 1e-15))))
    kl_q = float(np.sum(q * np.log2(np.maximum(q, 1e-15) / np.maximum(m, 1e-15))))
    return max(0.0, 0.5 * (kl_p + kl_q))


def combined_paradigm_js_bits(vec8_a: np.ndarray, vec8_b: np.ndarray) -> float:
    """Compute `D_JS(P(Y|a) || P(Y|b)) + 0.15 * D_JS(P(Cap|a) || P(Cap|b))` in bits."""
    ya = np.array([vec8_a[0] + vec8_a[1], vec8_a[2] + vec8_a[3], vec8_a[4] + vec8_a[5], vec8_a[6] + vec8_a[7]])
    yb = np.array([vec8_b[0] + vec8_b[1], vec8_b[2] + vec8_b[3], vec8_b[4] + vec8_b[5], vec8_b[6] + vec8_b[7]])
    ca = np.array([vec8_a[0::2].sum(), vec8_a[1::2].sum()])
    cb = np.array([vec8_b[0::2].sum(), vec8_b[1::2].sum()])
    return js_divergence_bits(ya, yb, prior=0.25) + 0.15 * js_divergence_bits(ca, cb, prior=0.5)


@dataclass
class ScriptParadigmModel:
    script: int
    paradigms: list[set[str]]                 # index 0..P-1 corresponds to bit (p_idx + 1) in 1..15
    affix_pmask: dict[str, int]               # sfx -> u16 bitmask (bit 0 == 0)
    affix_agglut: dict[str, bool]             # sfx -> eligible for r >= 2 multi-suffix peel
    deriv_blockers: set[str]                  # discovered derivational stem-formers (never stripped)
    ending_priors: dict[str, int]             # 2- or 3-char stem ending -> prior pmask bits (bits 1..15)
    diagnostics: dict[str, Any]


def _discover_agglutinative_affixes(
    vocab: set[str],
    word_stats: dict[str, np.ndarray],
    word_dom_lang: dict[str, str],
) -> tuple[set[str], Counter[str], set[str]]:
    """Step 1: Detect proper-noun apostrophe-case languages and atomic agglutinative suffixes."""
    lang_ent_types: Counter[str] = Counter()
    lang_apos_ent_types: Counter[str] = Counter()
    for w, st in word_stats.items():
        if st[2:8].sum() < 1.0:
            continue
        lg = word_dom_lang.get(w, "")
        if not lg or lg == "codeswitch":
            continue
        lang_ent_types[lg] += 1
        if any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            lang_apos_ent_types[lg] += 1

    agglut_langs: set[str] = {
        lg for lg, ecnt in lang_ent_types.items() if ecnt >= 100 and (lang_apos_ent_types[lg] / ecnt) >= 0.04
    }

    apos_direct_sfx: Counter[str] = Counter()
    apos_tails_all: list[str] = []
    apos_chain_piece_sfx: Counter[str] = Counter()

    if not agglut_langs:
        return agglut_langs, apos_direct_sfx, set()

    vocab_agg = {w for w in vocab if word_dom_lang.get(w, "") in agglut_langs}
    for w in vocab_agg:
        for idx_c, ch in enumerate(w):
            if ord(ch) in kv._APOSTROPHE_CPS:
                r_pre = w[:idx_c]
                tail = w[idx_c + 1 :]
                if len(r_pre) >= 4 and r_pre in vocab and is_pure_alpha_sfx(tail) and 1 <= len(tail) <= 16:
                    if 2 <= len(tail) <= 3:
                        apos_direct_sfx[tail] += 1
                    elif len(tail) >= 4:
                        apos_tails_all.append(tail)
                break

    atomic_apos_sfx = {s for s, c in apos_direct_sfx.items() if c >= 3 and 2 <= len(s) <= 3}

    bridge_stems: dict[str, set[str]] = defaultdict(set)
    for w in vocab_agg:
        if len(w) < 8 or any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            continue
        m_w = len(w)
        for l_out in (2, 3):
            a_out = w[m_w - l_out : m_w]
            if a_out not in atomic_apos_sfx:
                continue
            mid = w[: m_w - l_out]
            if mid not in vocab_agg:
                continue
            m_mid = len(mid)
            for l_in in (2, 3):
                if m_mid - l_in < 4:
                    continue
                r_base = mid[: m_mid - l_in]
                if r_base in vocab_agg:
                    bridge_stems[mid[m_mid - l_in : m_mid]].add(r_base)

    for b_cand, r_set in bridge_stems.items():
        if len(r_set) >= 8:
            atomic_apos_sfx.add(b_cand)
            apos_chain_piece_sfx[b_cand] += len(r_set)

    for _pass in range(2):
        discovered_mid: Counter[str] = Counter()
        for tail in apos_tails_all:
            rem = tail
            peeled_any = False
            changed = True
            while changed and len(rem) >= 2:
                changed = False
                for ell in (3, 2):
                    if len(rem) >= ell and rem[:ell] in atomic_apos_sfx:
                        apos_chain_piece_sfx[rem[:ell]] += 1
                        rem = rem[ell:]
                        peeled_any = True
                        changed = True
                        break
                for ell in (3, 2):
                    if len(rem) >= ell and rem[-ell:] in atomic_apos_sfx:
                        apos_chain_piece_sfx[rem[-ell:]] += 1
                        rem = rem[:-ell]
                        peeled_any = True
                        changed = True
                        break
            if peeled_any and 2 <= len(rem) <= 3:
                discovered_mid[rem] += 1
                apos_chain_piece_sfx[rem] += 1
        for m_piece, m_cnt in discovered_mid.items():
            if m_cnt >= 2:
                atomic_apos_sfx.add(m_piece)

    return agglut_langs, apos_direct_sfx, atomic_apos_sfx


def _is_compound_apos_sfx(s: str, atomic_apos_sfx: set[str]) -> bool:
    if len(s) < 4 or not atomic_apos_sfx:
        return False
    dp = [False] * (len(s) + 1)
    dp[0] = True
    steps = [0] * (len(s) + 1)
    for i_pos in range(len(s)):
        if not dp[i_pos]:
            continue
        for ell in (2, 3):
            if i_pos + ell <= len(s) and s[i_pos : i_pos + ell] in atomic_apos_sfx:
                dp[i_pos + ell] = True
                steps[i_pos + ell] = max(steps[i_pos + ell], steps[i_pos] + 1)
    return dp[len(s)] and steps[len(s)] >= 2


def _filter_stem_bleeding(
    cand_affixes: set[str],
    multi_stems: dict[str, set[str]],
    apos_direct_sfx: Counter[str],
    atomic_apos_sfx: set[str],
) -> tuple[set[str], set[str]]:
    """Step 3 & 3b: Harris-Goldsmith stem-bleeding and 1-char boundary-shift elimination."""
    bleed_num: Counter[tuple[str, int]] = Counter()
    bleed_den: Counter[tuple[str, int]] = Counter()
    for r, ends in multi_stems.items():
        if len(r) < 4 or len(ends) < 3:
            continue
        for a in ends:
            if len(a) < 2 or a not in cand_affixes:
                continue
            others = [o for o in ends if o != a]
            if not others:
                continue
            for lp in range(1, len(a)):
                s_tail = a[lp:]
                if s_tail not in cand_affixes:
                    continue
                pref = a[:lp]
                bleed_den[(a, lp)] += len(others)
                bleed_num[(a, lp)] += sum(1 for o in others if o.startswith(pref))

    stem_bleed_rejected: set[str] = set()
    for a in list(cand_affixes):
        if len(a) < 2 or apos_direct_sfx[a] >= 3:
            continue
        for lp in range(1, len(a)):
            den = bleed_den.get((a, lp), 0)
            if den >= 20 and (bleed_num[(a, lp)] / den) >= 0.36:
                stem_bleed_rejected.add(a)
                break
    atomic_apos_sfx -= stem_bleed_rejected
    cand_affixes = cand_affixes - stem_bleed_rejected

    one_char_cands = {c for c in cand_affixes if len(c) == 1}
    if one_char_cands:
        right_self_num: Counter[str] = Counter()
        right_self_den: Counter[str] = Counter()
        left_abs_num: Counter[str] = Counter()
        left_abs_den: Counter[str] = Counter()

        for r, ends in multi_stems.items():
            if len(r) < 4 or len(ends) < 3:
                continue
            for c in ends:
                if c not in one_char_cands:
                    continue
                other_nonempty = [o for o in ends if o != c and o != ""]
                if other_nonempty:
                    right_self_den[c] += len(other_nonempty)
                    right_self_num[c] += sum(1 for o in other_nonempty if len(o) >= 2 and o.startswith(c))
                if len(r) >= 5:
                    left_abs_den[c] += 1
                    r_base = r[:-1]
                    sfx2 = r[-1] + c
                    if sfx2 in cand_affixes and len(multi_stems.get(r_base, ())) >= 3:
                        left_abs_num[c] += 1

        one_char_rejected: set[str] = set()
        for c in one_char_cands:
            r_rate = right_self_num[c] / max(1, right_self_den[c]) if right_self_den[c] >= 20 else 0.0
            l_rate = left_abs_num[c] / max(1, left_abs_den[c]) if left_abs_den[c] >= 20 else 0.0
            if r_rate >= 0.30 or l_rate >= 0.42:
                one_char_rejected.add(c)
                stem_bleed_rejected.add(c)
        cand_affixes -= one_char_rejected

    return cand_affixes, stem_bleed_rejected


def _filter_derivational_blockers(
    vocab: set[str],
    cand_affixes: set[str],
    multi_stems: dict[str, set[str]],
    word_stats: dict[str, np.ndarray],
    atomic_apos_sfx: set[str],
    min_pair_stems: int,
) -> tuple[set[str], set[str]]:
    """Step 4: Greenberg peripheral-inflection / secondary re-entry derivational stem-former filter."""
    def _is_true_agglut(a: str) -> bool:
        return len(a) >= 2 and (a in atomic_apos_sfx) and not _is_compound_apos_sfx(a, atomic_apos_sfx)

    short_cands = {a for a in cand_affixes if len(a) <= 2}
    sp_acc_a: dict[tuple[str, str], np.ndarray] = {}
    sp_acc_b: dict[tuple[str, str], np.ndarray] = {}
    sp_cnt: Counter[tuple[str, str]] = Counter()

    for r, ends in multi_stems.items():
        if len(r) < 4:
            continue
        short_in_r = sorted(e for e in ends if (e == "" or e in short_cands))
        if len(short_in_r) < 2:
            continue
        v_map: dict[str, np.ndarray | None] = {}
        for e in short_in_r:
            if e == "":
                v_map[e] = word_stats.get(r)
            else:
                v = word_stats.get(r + e)
                if v is None:
                    v = word_stats.get(r + "'" + e)
                v_map[e] = v
        for ia, a in enumerate(short_in_r):
            va = v_map[a]
            if va is None or va[8] < 3:
                continue
            for b in short_in_r[ia + 1 :]:
                if a != "" and not (len(a) == 1 and len(b) == 1):
                    continue
                vb = v_map[b]
                if vb is None or vb[8] < 3:
                    continue
                key = (a, b)
                wt = min(va[8], vb[8], 40.0)
                if key not in sp_acc_a:
                    sp_acc_a[key] = np.zeros((8,), dtype=np.float64)
                    sp_acc_b[key] = np.zeros((8,), dtype=np.float64)
                sp_acc_a[key] += wt * (va[:8] / va[8])
                sp_acc_b[key] += wt * (vb[:8] / vb[8])
                sp_cnt[key] += 1

    short_primary: set[str] = set()
    for (a, b), n_sh in sp_cnt.items():
        if n_sh >= min_pair_stems and combined_paradigm_js_bits(sp_acc_a[(a, b)], sp_acc_b[(a, b)]) <= TAU_JS_BITS:
            if a != "":
                short_primary.add(a)
            if b != "":
                short_primary.add(b)

    cand_deriv = {a for a in cand_affixes if 2 <= len(a) <= 4 and not _is_true_agglut(a)}
    for a in list(cand_affixes):
        if not _is_true_agglut(a):
            for split_i in range(2, min(5, len(a))):
                if a[split_i:] in short_primary:
                    sub_d = a[:split_i]
                    if not _is_true_agglut(sub_d):
                        cand_deriv.add(sub_d)

    rd_sec_cnt: Counter[tuple[str, str]] = Counter()
    rd_direct: set[tuple[str, str]] = set()
    for w in vocab:
        m = len(w)
        if m < 5 or any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            continue
        for ld in (2, 3, 4):
            if m - ld >= 3:
                d = w[m - ld :]
                if d in cand_deriv and w[: m - ld] in multi_stems:
                    rd_direct.add((w[: m - ld], d))
        for ls in (1, 2):
            if m - ls < 5:
                continue
            s = w[m - ls :]
            if s not in short_primary:
                continue
            rd_str = w[: m - ls]
            m_rd = len(rd_str)
            for ld in (2, 3, 4):
                if m_rd - ld >= 3:
                    d = rd_str[m_rd - ld :]
                    if d in cand_deriv and rd_str[: m_rd - ld] in multi_stems:
                        rd_sec_cnt[(rd_str[: m_rd - ld], d)] += 1

    d_base_cnt: Counter[str] = Counter()
    d_reentry_cnt: Counter[str] = Counter()
    d_js_pa: dict[str, np.ndarray] = {}
    d_js_pb: dict[str, np.ndarray] = {}
    d_js_n: Counter[str] = Counter()

    all_rd_pairs = rd_direct | {k for k, v in rd_sec_cnt.items() if v >= 2}
    for r, d in all_rd_pairs:
        in_v = (r, d) in rd_direct
        nsec = rd_sec_cnt.get((r, d), 0)
        d_base_cnt[d] += 1
        if (in_v and nsec >= 1) or nsec >= 2:
            d_reentry_cnt[d] += 1
        if in_v:
            vr = word_stats.get(r)
            vd = word_stats.get(r + d)
            if vr is not None and vd is not None and vr[8] >= 3 and vd[8] >= 3:
                wt = min(vr[8], vd[8], 40.0)
                if d not in d_js_pa:
                    d_js_pa[d] = np.zeros((8,), dtype=np.float64)
                    d_js_pb[d] = np.zeros((8,), dtype=np.float64)
                d_js_pa[d] += wt * (vr[:8] / vr[8])
                d_js_pb[d] += wt * (vd[:8] / vd[8])
                d_js_n[d] += 1

    deriv_blockers: set[str] = set()
    for d, bcnt in d_base_cnt.items():
        if bcnt < 10 or _is_true_agglut(d):
            continue
        reentry_rate = d_reentry_cnt[d] / bcnt
        d_js = combined_paradigm_js_bits(d_js_pa[d], d_js_pb[d]) if d_js_n[d] >= 6 else 0.0
        if reentry_rate >= 0.16 or d_js > TAU_JS_BITS:
            deriv_blockers.add(d)

    clean_cands: set[str] = set()
    for a in cand_affixes:
        if a in deriv_blockers:
            continue
        if not _is_true_agglut(a):
            is_comp = False
            for split_i in range(2, len(a)):
                if a[:split_i] in deriv_blockers and a[split_i:] in (short_primary | cand_affixes):
                    is_comp = True
                    break
            if is_comp:
                continue
        clean_cands.add(a)

    return clean_cands, deriv_blockers


def _build_invariance_graph_and_paradigms(
    script: int,
    clean_cands: set[str],
    multi_stems: dict[str, set[str]],
    word_stats: dict[str, np.ndarray],
    sfx_ent_stem_count: Counter[str],
    sfx_lang_counts: dict[str, Counter[str]],
    atomic_apos_sfx: set[str],
    min_stem_support: int,
    min_pair_stems: int,
) -> tuple[list[set[str]], dict[str, int], dict[str, bool]]:
    """Step 5 & 6: Build pairwise distributional-invariance graph and cluster into P <= 15 paradigms."""
    def _is_true_agglut(a: str) -> bool:
        return len(a) >= 2 and (a in atomic_apos_sfx) and not _is_compound_apos_sfx(a, atomic_apos_sfx)

    adj: dict[str, dict[str, tuple[int, float]]] = defaultdict(dict)
    clean_stem_ends: dict[str, list[str]] = {}
    for r, ends in multi_stems.items():
        if len(r) < 4:
            continue
        ce = [e for e in ends if (e == "" or e in clean_cands)]
        if len(ce) >= 2:
            clean_stem_ends[r] = ce

    pair_accum_a: dict[tuple[str, str], np.ndarray] = {}
    pair_accum_b: dict[tuple[str, str], np.ndarray] = {}
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_type_cooc: Counter[tuple[str, str]] = Counter()

    for r, ce in clean_stem_ends.items():
        ce_sorted = sorted(ce)
        vecs: dict[str, np.ndarray | None] = {}
        for e in ce_sorted:
            if e == "":
                vecs[e] = word_stats.get(r)
            else:
                v = word_stats.get(r + e)
                if v is None:
                    v = word_stats.get(r + "'" + e)
                vecs[e] = v
        for i_e, a in enumerate(ce_sorted):
            va = vecs[a]
            for b in ce_sorted[i_e + 1 :]:
                pair_type_cooc[(a, b)] += 1
                vb = vecs[b]
                if va is not None and vb is not None and va[8] >= 2 and vb[8] >= 2:
                    key = (a, b)
                    wt = min(va[8], vb[8], 40.0)
                    if key not in pair_accum_a:
                        pair_accum_a[key] = np.zeros((8,), dtype=np.float64)
                        pair_accum_b[key] = np.zeros((8,), dtype=np.float64)
                    pair_accum_a[key] += wt * (va[:8] / va[8])
                    pair_accum_b[key] += wt * (vb[:8] / vb[8])
                    pair_counts[key] += 1

    for (a, b), n_co in pair_type_cooc.items():
        is_agg = _is_true_agglut(a) or _is_true_agglut(b)
        if n_co < min_stem_support and not is_agg:
            continue
        if n_co < 5:
            continue
        n_stat = pair_counts[(a, b)]
        if n_stat >= min_pair_stems or (n_stat >= 3 and is_agg):
            d_js = combined_paradigm_js_bits(pair_accum_a[(a, b)], pair_accum_b[(a, b)])
            if d_js > TAU_JS_BITS and is_agg:
                ya = np.array([
                    pair_accum_a[(a, b)][0] + pair_accum_a[(a, b)][1],
                    pair_accum_a[(a, b)][2] + pair_accum_a[(a, b)][3],
                    pair_accum_a[(a, b)][4] + pair_accum_a[(a, b)][5],
                    pair_accum_a[(a, b)][6] + pair_accum_a[(a, b)][7],
                ])
                yb = np.array([
                    pair_accum_b[(a, b)][0] + pair_accum_b[(a, b)][1],
                    pair_accum_b[(a, b)][2] + pair_accum_b[(a, b)][3],
                    pair_accum_b[(a, b)][4] + pair_accum_b[(a, b)][5],
                    pair_accum_b[(a, b)][6] + pair_accum_b[(a, b)][7],
                ])
                d_js = js_divergence_bits(ya, yb, prior=0.25)
            if d_js <= TAU_JS_BITS:
                adj[a][b] = (n_co, d_js)
                adj[b][a] = (n_co, d_js)

    valid_affixes = {a for a in clean_cands if len(adj.get(a, ())) >= 1 or _is_true_agglut(a)}
    script_affix_budget = {1: 90, 2: 140, 6: 50, 7: 45}.get(script, 45)
    if len(valid_affixes) > script_affix_budget:
        ranked_aff = sorted(
            valid_affixes,
            key=lambda a: (100000 if _is_true_agglut(a) else 0) + sfx_ent_stem_count[a],
            reverse=True,
        )
        valid_affixes = set(ranked_aff[:script_affix_budget])

    sig_stem_savings: Counter[frozenset[str]] = Counter()
    for r, ends in multi_stems.items():
        if len(r) < 4:
            continue
        filt = frozenset(e for e in ends if (e == "" or e in valid_affixes))
        if len(filt) < 2 or filt == frozenset({""}):
            continue
        coherent = {e for e in filt if any((o in adj.get(e, ())) for o in filt if o != e)}
        if len(coherent) >= 2:
            fs = frozenset(coherent)
            sig_stem_savings[fs] += (len(fs) - 1) * len(r) * 5

    clusters: list[set[str]] = []
    cluster_weights: list[float] = []
    for fs, sav in sig_stem_savings.most_common(100):
        s_set = set(fs)
        merged = False
        for ci, c_set in enumerate(clusters):
            has_eps_a = "" in s_set
            has_eps_b = "" in c_set
            inter = len(s_set & c_set)
            union = len(s_set | c_set)
            jacc = inter / max(1, union)
            overlap_min = inter / max(1, min(len(s_set), len(c_set)))
            if has_eps_a == has_eps_b and (jacc >= 0.45 or overlap_min >= 0.75):
                c_set.update(s_set)
                cluster_weights[ci] += float(sav)
                merged = True
                break
        if not merged:
            clusters.append(s_set)
            cluster_weights.append(float(sav))

    agglut_affs = {a for a in valid_affixes if _is_true_agglut(a)}
    if agglut_affs:
        clusters.append({""} | set(agglut_affs))
        cluster_weights.append(1e9)

    covered_aff = set().union(*clusters) if clusters else set()
    missing_aff = valid_affixes - covered_aff
    if missing_aff:
        by_lg_miss: dict[str, set[str]] = defaultdict(set)
        for a in missing_aff:
            top_lg = sfx_lang_counts[a].most_common(1)[0][0] if sfx_lang_counts[a] else "misc"
            by_lg_miss[top_lg].add(a)
        for _lg_k, a_set in sorted(by_lg_miss.items(), key=lambda kvp: len(kvp[1]), reverse=True):
            if sum(1 for a in a_set if "" in adj.get(a, ())) * 2 >= len(a_set):
                a_set = set(a_set) | {""}
            clusters.append(a_set)
            cluster_weights.append(float(sum(sfx_ent_stem_count[a] for a in a_set if a != "") * 10))

    order = sorted(range(len(clusters)), key=lambda i: cluster_weights[i], reverse=True)
    top_paradigms = [clusters[i] for i in order[:15]]
    for i in order[15:]:
        extra = clusters[i]
        best_j = max(
            range(len(top_paradigms)),
            key=lambda j: (
                (1 if (("" in extra) == ("" in top_paradigms[j])) else 0) * 100
                + len(extra & top_paradigms[j])
            ),
        )
        top_paradigms[best_j].update(extra)

    affix_pmask: dict[str, int] = {}
    affix_agglut: dict[str, bool] = {}
    for p_idx, p_set in enumerate(top_paradigms):
        p_bit = 1 << (p_idx + 1)
        for a in p_set:
            if a == "":
                continue
            affix_pmask[a] = affix_pmask.get(a, 0) | p_bit

    for a in affix_pmask:
        affix_agglut[a] = a in agglut_affs

    return top_paradigms, affix_pmask, affix_agglut


def discover_script_paradigms_mdl(
    script: int,
    word_stats: dict[str, np.ndarray],
    word_dom_lang: dict[str, str],
) -> ScriptParadigmModel:
    """Unsupervised constrained MDL + `D_JS <= 0.03` paradigm & agglutinative-chain learner for one script."""
    vocab = {w for w in word_stats if len(w) >= kv.L_MIN_STEM}
    min_stem_support = 20 if script in (1, 2) else 8
    min_pair_stems = 8 if script in (1, 2) else 4
    min_ent_stems = 6 if script in (1, 2) else 3

    def is_entity_or_proper(w: str) -> bool:
        arr = word_stats.get(w)
        if arr is None:
            return False
        return float(arr[2:8].sum()) >= 1.0 or (arr[9] > 0 and float(arr[1::2].sum()) >= 2.0)

    # Step 1: Agglutinative apostrophe-case discovery
    agglut_langs, apos_direct_sfx, atomic_apos_sfx = _discover_agglutinative_affixes(vocab, word_stats, word_dom_lang)

    # Step 2: Enumerate candidate stem -> suffix cuts (`|r| >= 3`, `1 <= |a| <= 5`)
    stem_to_endings: dict[str, set[str]] = defaultdict(set)
    sfx_stem_count: Counter[str] = Counter()
    sfx_ent_stem_count: Counter[str] = Counter()
    sfx_ent_toks: Counter[str] = Counter()
    sfx_tot_toks: Counter[str] = Counter()
    sfx_lang_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for w in vocab:
        m = len(w)
        if not any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            stem_to_endings[w].add("")
        k_lo = max(kv.L_MIN_STEM, m - kv.L_MAX_SFX)
        for k in range(m - 1, k_lo - 1, -1):
            sfx = w[k:m]
            if not is_pure_alpha_sfx(sfx):
                continue
            if ord(w[k - 1]) in kv._APOSTROPHE_CPS:
                if k - 1 < kv.L_MIN_STEM:
                    continue
                stem = w[: k - 1]
            else:
                stem = w[:k]
            if any(ord(c) in kv._APOSTROPHE_CPS for c in stem):
                continue
            stem_to_endings[stem].add(sfx)

    multi_stems = {r: ends for r, ends in stem_to_endings.items() if len(ends) >= 2}
    for r, ends in multi_stems.items():
        r_is_ent = is_entity_or_proper(r) or any(
            is_entity_or_proper((r + e) if (r + e) in word_stats else (r + "'" + e)) for e in ends if e != ""
        )
        for a in ends:
            if a == "":
                continue
            sfx_stem_count[a] += 1
            wa = (r + a) if (r + a) in word_stats else (r + "'" + a)
            va = word_stats.get(wa)
            if va is not None:
                sfx_tot_toks[a] += float(va[8])
                sfx_ent_toks[a] += float(va[2:8].sum())
            if r_is_ent and (is_entity_or_proper(wa) or is_entity_or_proper(r)):
                sfx_ent_stem_count[a] += 1
            lg = word_dom_lang.get(wa, "")
            if lg and lg != "codeswitch":
                sfx_lang_counts[a][lg] += 1

    cand_affixes: set[str] = set()
    for a, cnt in sfx_stem_count.items():
        if _is_compound_apos_sfx(a, atomic_apos_sfx):
            continue
        if cnt < min_stem_support and a not in atomic_apos_sfx:
            continue
        ent_st = sfx_ent_stem_count[a]
        ent_rate = sfx_ent_toks[a] / max(1.0, sfx_tot_toks[a])
        if (ent_st >= min_ent_stems and ent_rate >= 0.055) or a in atomic_apos_sfx:
            cand_affixes.add(a)

    # Step 3 & 4: Stem-bleeding & derivational stem-former elimination
    cand_affixes, stem_bleed_rejected = _filter_stem_bleeding(cand_affixes, multi_stems, apos_direct_sfx, atomic_apos_sfx)
    clean_cands, deriv_blockers = _filter_derivational_blockers(
        vocab, cand_affixes, multi_stems, word_stats, atomic_apos_sfx, min_pair_stems
    )

    # Step 5 & 6: Invariance graph & paradigm clustering
    top_paradigms, affix_pmask, affix_agglut = _build_invariance_graph_and_paradigms(
        script,
        clean_cands,
        multi_stems,
        word_stats,
        sfx_ent_stem_count,
        sfx_lang_counts,
        atomic_apos_sfx,
        min_stem_support,
        min_pair_stems,
    )

    # Step 7: Stem-ending paradigm priors `P(pi_p | end_2..3(r))` for single-citation proper/entity stems
    end_total: Counter[str] = Counter()
    end_para_hits: dict[str, Counter[int]] = defaultdict(Counter)
    for w in vocab:
        if len(w) < 5 or any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            continue
        if not is_entity_or_proper(w):
            continue
        obs_nonempty = {a for a in stem_to_endings.get(w, ()) if a in affix_pmask}
        for elen in (2, 3):
            ekey = f"{elen}:{w[-elen:]}"
            end_total[ekey] += 1
            if len(obs_nonempty) >= 1:
                for p_idx, p_set in enumerate(top_paradigms):
                    if "" in p_set and len(obs_nonempty & p_set) >= (2 if len(p_set) >= 4 else 1):
                        end_para_hits[ekey][p_idx] += 1

    ending_priors: dict[str, int] = {}
    for ekey, tot in end_total.items():
        if tot < 15:
            continue
        pm_prior = 0
        for p_idx, cnt_p in end_para_hits[ekey].items():
            if (cnt_p / tot) >= 0.16 and len(top_paradigms[p_idx]) >= 4:
                pm_prior |= 1 << (p_idx + 1)
        if pm_prior != 0:
            ending_priors[ekey] = pm_prior

    diag = {
        "vocab_ge3": len(vocab),
        "multi_stems": len(multi_stems),
        "agglut_langs_detected": sorted(agglut_langs),
        "stem_bleed_rejected": len(stem_bleed_rejected),
        "sample_stem_bleed": sorted(stem_bleed_rejected)[:25],
        "num_deriv_blockers": len(deriv_blockers),
        "sample_deriv_blockers": sorted(deriv_blockers)[:25],
        "num_valid_affixes": len(affix_pmask),
        "num_agglut_affixes": sum(1 for v in affix_agglut.values() if v),
        "sample_agglut_affixes": sorted(a for a, v in affix_agglut.items() if v)[:25],
        "num_paradigms": len(top_paradigms),
        "paradigms_preview": [sorted(list(p))[:12] for p in top_paradigms],
        "num_ending_priors": len(ending_priors),
    }
    return ScriptParadigmModel(
        script=script,
        paradigms=top_paradigms,
        affix_pmask=affix_pmask,
        affix_agglut=affix_agglut,
        deriv_blockers=deriv_blockers,
        ending_priors=ending_priors,
        diagnostics=diag,
    )


def factor_vocabulary_into_stems(
    script: int,
    model: ScriptParadigmModel,
    words_to_factor: Sequence[str],
    all_known_words: set[str],
    entity_counts: dict[str, float],
) -> dict[str, int]:
    """Factor lowercase words of `script` into `{stem: pmask16}` guaranteeing 100% lookup recall."""
    paradigms = model.paradigms
    affix_pmask = model.affix_pmask
    affix_agglut = model.affix_agglut

    stem_obs_affs: dict[str, set[str]] = defaultdict(set)
    for w in all_known_words:
        m = len(w)
        if m < kv.L_MIN_STEM:
            continue
        if not any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            stem_obs_affs[w].add("")
        k_lo = max(kv.L_MIN_STEM, m - kv.L_MAX_SFX)
        for k in range(m - 1, k_lo - 1, -1):
            sfx = w[k:m]
            if sfx not in affix_pmask:
                continue
            if ord(w[k - 1]) in kv._APOSTROPHE_CPS:
                if k - 1 < kv.L_MIN_STEM:
                    continue
                st = w[: k - 1]
            else:
                st = w[:k]
            if not any(ord(c) in kv._APOSTROPHE_CPS for c in st):
                stem_obs_affs[st].add(sfx)

    def best_bound_or_free_stem(w: str) -> tuple[str, int]:
        m = len(w)
        if m < kv.L_MIN_STEM:
            return w, 0x0001

        k_lo = max(kv.L_MIN_STEM, m - kv.L_MAX_SFX)
        for k in range(m - 1, k_lo - 1, -1):
            sfx = w[k:m]
            pm_aff = affix_pmask.get(sfx, 0)
            if pm_aff == 0:
                continue
            has_apos = ord(w[k - 1]) in kv._APOSTROPHE_CPS
            if has_apos:
                if k - 1 < kv.L_MIN_STEM:
                    continue
                r = w[: k - 1]
            else:
                r = w[:k]
            if any(ord(c) in kv._APOSTROPHE_CPS for c in r):
                continue

            obs = stem_obs_affs.get(r, set())
            if len(r) == 3:
                ent_mass = sum(entity_counts.get(r + e, 0.0) for e in obs)
                if len(obs) < 3 or ent_mass < 5.0 or ("" not in obs):
                    continue

            if len(obs) < 2 and not has_apos:
                continue

            best_p_mask = 0
            best_overlap = 0
            for p_idx, p_set in enumerate(paradigms):
                p_bit = 1 << (p_idx + 1)
                if (pm_aff & p_bit) == 0:
                    continue
                ov = len(obs & p_set)
                if ov >= 2 or (has_apos and "" in obs and ov >= 1):
                    # Preserve Slavic neuter/toponym `-о` stems (`Иваново`, `Домодедово`) as exact indeclinables
                    if script == 1 and sfx == "о" and ("" in obs) and len(r) >= 5 and r.endswith(("ов", "ев", "ин")):
                        continue
                    if ov > best_overlap:
                        best_overlap = ov
                        best_p_mask = p_bit

            if best_p_mask != 0:
                bit0 = 0x0001 if ("" in obs) else 0x0000
                return r, (bit0 | best_p_mask)

        if m >= 6:
            cur = m
            peeled: list[str] = []
            for _ in range(4):
                max_l = min(kv.L_MAX_SFX, cur - kv.L_MIN_STEM)
                if max_l < 1:
                    break
                found: tuple[int, str] | None = None
                for ell in range(max_l, 0, -1):
                    cand_sfx = w[cur - ell : cur]
                    if affix_agglut.get(cand_sfx, False):
                        found = (cur - ell, cand_sfx)
                        break
                if found is None:
                    break
                nxt, csfx = found
                peeled.append(csfx)
                if nxt > kv.L_MIN_STEM and ord(w[nxt - 1]) in kv._APOSTROPHE_CPS:
                    nxt -= 1
                cur = nxt
                if len(peeled) >= 2:
                    r_cand = w[:cur]
                    if r_cand in all_known_words and not any(ord(c) in kv._APOSTROPHE_CPS for c in r_cand):
                        pm_in = affix_pmask[csfx]
                        return r_cand, (0x0001 | pm_in)

        pm = 0x0001
        obs_w = stem_obs_affs.get(w, set())
        if len(w) >= 4 and not any(ord(c) in kv._APOSTROPHE_CPS for c in w):
            for p_idx, p_set in enumerate(paradigms):
                if "" in p_set and len(obs_w & p_set) >= 2:
                    pm |= 1 << (p_idx + 1)
            if pm == 0x0001 and len(w) >= 5:
                p3 = model.ending_priors.get(f"3:{w[-3:]}", 0)
                p2 = model.ending_priors.get(f"2:{w[-2:]}", 0)
                if p3:
                    pm |= p3
                elif p2:
                    pm |= p2
        return w, pm

    stem_pmasks: dict[str, int] = {}
    for w in words_to_factor:
        r, pm = best_bound_or_free_stem(w)
        stem_pmasks[r] = stem_pmasks.get(r, 0) | pm

    for w in words_to_factor:
        if w in stem_pmasks and (stem_pmasks[w] & 1) != 0:
            continue
        m = len(w)
        matched = False
        if m > kv.L_MIN_STEM:
            k_lo = max(kv.L_MIN_STEM, m - kv.L_MAX_SFX)
            for k in range(m - 1, k_lo - 1, -1):
                sfx = w[k:m]
                pm_aff = affix_pmask.get(sfx, 0)
                if pm_aff == 0:
                    continue
                if (stem_pmasks.get(w[:k], 0) & pm_aff) != 0:
                    matched = True
                    break
                if k > kv.L_MIN_STEM and ord(w[k - 1]) in kv._APOSTROPHE_CPS:
                    if (stem_pmasks.get(w[: k - 1], 0) & pm_aff) != 0:
                        matched = True
                        break
        if not matched and m >= 6:
            cur = m
            peeled_c = 0
            for _ in range(4):
                max_l = min(kv.L_MAX_SFX, cur - kv.L_MIN_STEM)
                if max_l < 1:
                    break
                fnd = None
                for ell in range(max_l, 0, -1):
                    cs = w[cur - ell : cur]
                    if affix_agglut.get(cs, False):
                        fnd = (cur - ell, cs)
                        break
                if fnd is None:
                    break
                nx, cs = fnd
                peeled_c += 1
                if nx > kv.L_MIN_STEM and ord(w[nx - 1]) in kv._APOSTROPHE_CPS:
                    nx -= 1
                cur = nx
                if peeled_c >= 2 and (stem_pmasks.get(w[:cur], 0) & affix_pmask[cs]) != 0:
                    matched = True
                    break
        if not matched:
            stem_pmasks[w] = stem_pmasks.get(w, 0) | 0x0001

    return stem_pmasks
