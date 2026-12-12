#!/usr/bin/env python3
"""Prepare FlashNER v0.2.0 (Katana) MDL root-affix lexicon, PtrHash tables, and packed chunk datasets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from flashner.training import (
    NUM_NGRAMS,
    FlashV020Config,
    KatanaAuxTables,
    KatanaRootLexicon,
    build_cuckoo_affix_lut,
    build_inner_chain_table_u32,
    default_katana_tables_dir,
    discover_script_paradigms_mdl,
    encode_document_tokens_v020,
    factor_vocabulary_into_stems,
    sample_random_m61_base,
    scan_tokens_v020,
)
from flashner.training import katana_lexicon as kv
from flashner.training.mdl_stemmer import has_forbidden_unseen_char, pure_morph_script

LABELS = ("PER", "LOC", "ORG")
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
INFLECTIONAL_SCRIPTS = (1, 2, 6, 7)  # Cyrillic, Latin, Arabic/Hebrew, Indic

_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_NO_SPACE_BEFORE = frozenset(".,;:!?)]}»”’%")
_NO_SPACE_AFTER = frozenset("([{«“„")


def text_fingerprint(text: str) -> str:
    """Normalized whitespace-collapsed SHA-1 digest used to enforce train/val disjointness."""
    norm = " ".join(text.lower().split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def detokenize_bio(tokens: Sequence[str], bio_tags: Sequence[str]) -> tuple[str, list[dict[str, Any]]]:
    """Reconstruct natural text and char-offset spans from token and BIO sequences."""
    parts: list[str] = []
    spans: list[dict[str, Any]] = []
    cur_start: int | None = None
    cur_label: str | None = None
    out_len = 0
    prev_end = 0

    for tok, tag in zip(tokens, bio_tags):
        t = str(tok)
        if not t:
            continue
        need_space = bool(parts) and t[0] not in _NO_SPACE_BEFORE and parts[-1][-1] not in _NO_SPACE_AFTER
        if need_space:
            parts.append(" ")
            out_len += 1
        t_start = out_len
        parts.append(t)
        out_len += len(t)
        t_end = out_len

        if tag.startswith("B-"):
            if cur_start is not None and cur_label is not None:
                spans.append({"start": cur_start, "end": prev_end, "label": cur_label})
            cur_start = t_start
            cur_label = tag[2:]
        elif tag.startswith("I-") and cur_start is not None and cur_label == tag[2:]:
            pass
        else:
            if cur_start is not None and cur_label is not None:
                spans.append({"start": cur_start, "end": prev_end, "label": cur_label})
            cur_start = None
            cur_label = None
            if tag.startswith("I-"):
                cur_start = t_start
                cur_label = tag[2:]
        prev_end = t_end

    if cur_start is not None and cur_label is not None:
        spans.append({"start": cur_start, "end": prev_end, "label": cur_label})
    return "".join(parts), spans


def is_identifying_pii_per(text: str, start: int, end: int) -> bool:
    """Determine whether a PER span is identifying in mode='pii' (multi-word, initial, slash, or KV-preceded)."""
    seg = text[start:end]
    if not seg:
        return False
    if "." in seg or "/" in seg:
        return True
    if len(_ALPHA_WORD_RE.findall(seg)) >= 2:
        return True
    prefix = text[max(0, start - 28) : start]
    stripped = prefix.rstrip(" \t\r\n\"'«„([")
    if stripped and stripped[-1] in {":", "="}:
        return True
    if '":' in prefix[-12:]:
        return True
    return False


def derive_spans_pii(text: str, spans_ner: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive mode='pii' targets from mode='ner' spans without external heuristics."""
    return [
        dict(sp)
        for sp in spans_ner
        if sp.get("label") != "PER" or is_identifying_pii_per(text, int(sp["start"]), int(sp["end"]))
    ]


@dataclass
class V020CompactChunkDataset:
    """Compact CSR-packed dual-mode chunk dataset for FlashNER v0.2.0 (`Katana`) training."""

    offsets: np.ndarray
    lex_slots: np.ndarray
    in_vocab: np.ndarray
    is_split: np.ndarray
    affix_id_0: np.ndarray
    inner_chain_id: np.ndarray
    ngram_ids: np.ndarray
    ng_sign12: np.ndarray
    ortho_ids: np.ndarray
    pii_offsets: np.ndarray
    pii_spans: np.ndarray
    ner_offsets: np.ndarray
    ner_spans: np.ndarray
    latent_org: np.ndarray
    sample_weights: np.ndarray
    ner_weights: np.ndarray

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def get_chunk(self, idx: int) -> dict[str, Any]:
        t0, t1 = int(self.offsets[idx]), int(self.offsets[idx + 1])
        p0, p1 = int(self.pii_offsets[idx]), int(self.pii_offsets[idx + 1])
        n0, n1 = int(self.ner_offsets[idx]), int(self.ner_offsets[idx + 1])
        return {
            "lex_slots": self.lex_slots[t0:t1],
            "in_vocab": self.in_vocab[t0:t1],
            "is_split": self.is_split[t0:t1],
            "affix_id_0": self.affix_id_0[t0:t1],
            "inner_chain_id": self.inner_chain_id[t0:t1],
            "ngram_ids": self.ngram_ids[t0:t1],
            "ng_sign12": self.ng_sign12[t0:t1],
            "ortho_ids": self.ortho_ids[t0:t1],
            "pii_spans": [tuple(int(v) for v in row) for row in self.pii_spans[p0:p1]],
            "ner_spans": [tuple(int(v) for v in row) for row in self.ner_spans[n0:n1]],
            "latent_meta": int(self.latent_org[idx]),
            "sample_weight": float(self.sample_weights[idx]),
            "ner_weight": float(self.ner_weights[idx]),
        }

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            offsets=self.offsets,
            lex_slots=self.lex_slots,
            in_vocab=self.in_vocab,
            is_split=self.is_split,
            affix_id_0=self.affix_id_0,
            inner_chain_id=self.inner_chain_id,
            ngram_ids=self.ngram_ids,
            ng_sign12=self.ng_sign12,
            ortho_ids=self.ortho_ids,
            pii_offsets=self.pii_offsets,
            pii_spans=self.pii_spans,
            ner_offsets=self.ner_offsets,
            ner_spans=self.ner_spans,
            latent_org=self.latent_org,
            sample_weights=self.sample_weights,
            ner_weights=self.ner_weights,
        )

    @classmethod
    def load_npz(cls, path: Path) -> V020CompactChunkDataset:
        z = np.load(path)
        return cls(
            offsets=z["offsets"],
            lex_slots=z["lex_slots"],
            in_vocab=z["in_vocab"],
            is_split=z["is_split"],
            affix_id_0=z["affix_id_0"],
            inner_chain_id=z["inner_chain_id"],
            ngram_ids=z["ngram_ids"],
            ng_sign12=z["ng_sign12"],
            ortho_ids=z["ortho_ids"],
            pii_offsets=z["pii_offsets"],
            pii_spans=z["pii_spans"],
            ner_offsets=z["ner_offsets"],
            ner_spans=z["ner_spans"],
            latent_org=z["latent_org"],
            sample_weights=z["sample_weights"],
            ner_weights=z["ner_weights"],
        )


def build_katana_v020_lexicon(
    records: Sequence[dict[str, Any]],
    aux: KatanaAuxTables,
    *,
    num_buckets: int = 32768,
    num_slots: int = 131072,
    m61_base: int | None = None,
) -> tuple[KatanaRootLexicon, dict[str, Any]]:
    """Discover per-script MDL paradigms, factor stems, and build the v0.2.0 `KatanaRootLexicon`."""
    script_word_stats: dict[int, dict[str, np.ndarray]] = {sc: {} for sc in INFLECTIONAL_SCRIPTS}
    script_word_lang: dict[int, dict[str, Counter[str]]] = {sc: defaultdict(Counter) for sc in INFLECTIONAL_SCRIPTS}
    all_word_freq: Counter[str] = Counter()
    all_entity_counts: Counter[str] = Counter()

    for rec in records:
        txt = str(rec.get("text", ""))
        if not txt:
            continue
        lang = str(rec.get("lang", ""))
        toks = scan_tokens_v020(txt, aux=aux)
        if not toks:
            continue

        tok_lbl = [0] * len(toks)
        for sp in rec.get("spans_ner", rec.get("spans", ())):
            cid = LABEL_TO_ID.get(str(sp.get("label", "")))
            if cid is None:
                continue
            sp_s, sp_e = int(sp["start"]), int(sp["end"])
            for ti, (ts, te, _, _, _) in enumerate(toks):
                if ts >= sp_s and te <= sp_e:
                    tok_lbl[ti] = cid + 1  # 1=PER, 2=LOC, 3=ORG

        for ti, (ts, te, _, _, oid14) in enumerate(toks):
            seg = txt[ts:te]
            low = kv.lowercase_context_free(seg)
            if not low or len(low) > 48 or has_forbidden_unseen_char(low):
                continue
            all_word_freq[low] += 1
            lbl = tok_lbl[ti]
            if lbl > 0:
                all_entity_counts[low] += 1

            sc = pure_morph_script(low)
            if sc in script_word_stats:
                st = script_word_stats[sc].get(low)
                if st is None:
                    st = np.zeros((10,), dtype=np.float64)
                    script_word_stats[sc][low] = st
                cas = oid14 & 0x7
                is_cap = 1 if cas in (2, 3, 4, 5) else 0
                st[lbl * 2 + is_cap] += 1.0
                st[8] += 1.0
                if is_cap:
                    st[9] += 1.0
                if lang:
                    script_word_lang[sc][low][lang] += 1

    base = sample_random_m61_base() if m61_base is None else int(m61_base)
    max_stems = int(num_slots * 0.94)
    affix_entries: list[tuple[int, int, int, int]] = []
    affix_id_next = 1
    stem_pmasks: dict[str, int] = {}
    diagnostics: dict[str, Any] = {}

    for sc in INFLECTIONAL_SCRIPTS:
        w_stats = script_word_stats[sc]
        if not w_stats:
            continue
        dom_lang = {w: cnt.most_common(1)[0][0] for w, cnt in script_word_lang[sc].items() if cnt}
        pmodel = discover_script_paradigms_mdl(sc, w_stats, dom_lang)
        diagnostics[f"script_{sc}"] = pmodel.diagnostics

        for sfx, pmask in sorted(pmodel.affix_pmask.items()):
            if affix_id_next > kv.SINGLE_AFFIX_CAP:
                break
            flags = kv.FLAG_AGGLUT_CHAIN if pmodel.affix_agglut.get(sfx, False) else 0
            key = kv.affix_key(kv.m61_hash_str(sfx, base), sc, len(sfx))
            affix_entries.append((key, affix_id_next, flags, pmask))
            affix_id_next += 1

        sc_words = sorted(w_stats.keys(), key=lambda w: float(w_stats[w][8]), reverse=True)
        factored = factor_vocabulary_into_stems(sc, pmodel, sc_words, set(w_stats.keys()), dict(all_entity_counts))
        for st, pm in factored.items():
            stem_pmasks[st] = stem_pmasks.get(st, 0) | pm

    # Fill remaining capacity with high-frequency non-inflectional tokens and single-letter initials
    initials = [chr(cp) for cp in range(0x0430, 0x0450)] + ["\u0451"] + [chr(cp) for cp in range(ord("a"), ord("z") + 1)]
    for ch in initials:
        stem_pmasks[ch] = stem_pmasks.get(ch, 0) | 0x0001
    for w, _ in all_word_freq.most_common():
        if len(stem_pmasks) >= max_stems:
            break
        if w not in stem_pmasks:
            stem_pmasks[w] = 0x0001

    if len(stem_pmasks) > max_stems:
        ranked_stems = sorted(
            stem_pmasks.items(),
            key=lambda kvp: (all_entity_counts.get(kvp[0], 0) * 4 + all_word_freq.get(kvp[0], 0), kvp[1] > 1),
            reverse=True,
        )[:max_stems]
    else:
        ranked_stems = list(stem_pmasks.items())

    affix_lut = build_cuckoo_affix_lut(affix_entries)
    inner_keys, inner_map = build_inner_chain_table_u32([])
    lex = KatanaRootLexicon.build_u8_ptrhash(
        ranked_stems,
        m61_base=base,
        affix_lut=affix_lut,
        inner_chain_map=inner_map,
        num_buckets=num_buckets,
        num_slots=num_slots,
    )
    lex.inner_chain_keys = inner_keys
    diagnostics["total_stems"] = len(ranked_stems)
    diagnostics["total_affixes"] = len(affix_entries)
    diagnostics["num_buckets"] = num_buckets
    diagnostics["num_slots"] = num_slots
    return lex, diagnostics


def pack_records_to_v020_dataset(
    records: Sequence[dict[str, Any]],
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    cfg: FlashV020Config,
) -> V020CompactChunkDataset:
    """Tokenize JSONL records into CSR-packed v0.2.0 training chunks aligned to token boundaries."""
    offs = [0]
    p_offs = [0]
    n_offs = [0]
    lex_all: list[np.ndarray] = []
    inv_all: list[np.ndarray] = []
    spl_all: list[np.ndarray] = []
    aff0_all: list[np.ndarray] = []
    ic_all: list[np.ndarray] = []
    ng_all: list[np.ndarray] = []
    sgn_all: list[np.ndarray] = []
    or_all: list[np.ndarray] = []
    pii_all: list[np.ndarray] = []
    ner_all: list[np.ndarray] = []
    lat_l: list[int] = []
    sw_l: list[float] = []
    nw_l: list[float] = []

    max_w = cfg.max_chunk_tokens
    stride = cfg.stride_tokens

    for rec in records:
        txt = str(rec.get("text", ""))
        if not txt:
            continue
        doc = encode_document_tokens_v020(txt, lex, aux, ngram_modulo=cfg.ngram_vocab_size - 1)
        n_tok = len(doc["char_starts"])
        if n_tok == 0:
            continue
        s_map = {int(cs): i for i, cs in enumerate(doc["char_starts"].tolist())}
        e_map = {int(ce): i for i, ce in enumerate(doc["char_ends"].tolist())}

        def _align(raw_spans: Sequence[dict[str, Any]]) -> list[tuple[int, int, int]]:
            aligned = []
            for sp in raw_spans:
                cid = LABEL_TO_ID.get(str(sp.get("label", "")))
                if cid is None:
                    continue
                si = s_map.get(int(sp["start"]))
                ei = e_map.get(int(sp["end"]))
                if si is not None and ei is not None and 0 <= si <= ei and (ei - si) < cfg.max_span:
                    aligned.append((si, ei, cid))
            return aligned

        doc_pii = _align(rec.get("spans_pii", rec.get("spans", ())))
        doc_ner = _align(rec.get("spans_ner", rec.get("spans", ())))

        pos = 0
        while True:
            end_p = min(n_tok, pos + max_w)
            wlen = end_p - pos
            if wlen > 0:
                lex_all.append(doc["lex_slots"][pos:end_p])
                inv_all.append(doc["in_vocab"][pos:end_p])
                spl_all.append(doc["is_split"][pos:end_p])
                aff0_all.append(doc["affix_id_0"][pos:end_p])
                ic_all.append(doc["inner_chain_id"][pos:end_p])
                ng_all.append(doc["ngram_ids"][pos:end_p])
                sgn_all.append(doc["ng_sign12"][pos:end_p])
                or_all.append(doc["ortho_ids"][pos:end_p])
                cp = np.array([(s - pos, e - pos, c) for s, e, c in doc_pii if pos <= s and e < end_p], dtype=np.int16)
                cn = np.array([(s - pos, e - pos, c) for s, e, c in doc_ner if pos <= s and e < end_p], dtype=np.int16)
                if cp.size == 0:
                    cp = np.zeros((0, 3), dtype=np.int16)
                if cn.size == 0:
                    cn = np.zeros((0, 3), dtype=np.int16)
                pii_all.append(cp)
                ner_all.append(cn)
                offs.append(offs[-1] + wlen)
                p_offs.append(p_offs[-1] + len(cp))
                n_offs.append(n_offs[-1] + len(cn))
                lat_l.append(int(rec.get("latent_mode", 0)))
                sw_l.append(float(rec.get("sample_weight", 1.0)))
                nw_l.append(float(rec.get("ner_weight", 1.0)))
            if end_p >= n_tok:
                break
            pos += stride

    return V020CompactChunkDataset(
        offsets=np.array(offs, dtype=np.int64),
        lex_slots=np.concatenate(lex_all) if lex_all else np.zeros((0,), dtype=np.int32),
        in_vocab=np.concatenate(inv_all) if inv_all else np.zeros((0,), dtype=np.uint8),
        is_split=np.concatenate(spl_all) if spl_all else np.zeros((0,), dtype=np.uint8),
        affix_id_0=np.concatenate(aff0_all) if aff0_all else np.zeros((0,), dtype=np.uint16),
        inner_chain_id=np.concatenate(ic_all) if ic_all else np.zeros((0,), dtype=np.uint8),
        ngram_ids=np.concatenate(ng_all, axis=0) if ng_all else np.zeros((0, NUM_NGRAMS), dtype=np.uint16),
        ng_sign12=np.concatenate(sgn_all) if sgn_all else np.zeros((0,), dtype=np.uint16),
        ortho_ids=np.concatenate(or_all) if or_all else np.zeros((0,), dtype=np.uint16),
        pii_offsets=np.array(p_offs, dtype=np.int64),
        pii_spans=np.concatenate(pii_all, axis=0) if pii_all else np.zeros((0, 3), dtype=np.int16),
        ner_offsets=np.array(n_offs, dtype=np.int64),
        ner_spans=np.concatenate(ner_all, axis=0) if ner_all else np.zeros((0, 3), dtype=np.int16),
        latent_org=np.array(lat_l, dtype=np.uint8),
        sample_weights=np.array(sw_l, dtype=np.float32),
        ner_weights=np.array(nw_l, dtype=np.float32),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build FlashNER v0.2.0 (Katana) MDL root-affix lexicon, PtrHash tables, and packed chunk datasets."
    )
    parser.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train.jsonl", help="Training JSONL corpus.")
    parser.add_argument("--val-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl", help="Optional validation JSONL.")
    parser.add_argument("--tables-dir", type=Path, default=default_katana_tables_dir(), help="Katana Unicode tables directory.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "build" / "cache_v020", help="Output cache directory.")
    parser.add_argument("--num-buckets", type=int, default=32768, help="Power-of-two PtrHash bucket count.")
    parser.add_argument("--num-slots", type=int, default=131072, help="PtrHash lexical slot capacity.")
    parser.add_argument("--max-chunk-tokens", type=int, default=192, help="Maximum tokens per strided chunk.")
    parser.add_argument("--stride-tokens", type=int, default=160, help="Stride between overlapping chunks.")
    parser.add_argument("--max-span", type=int, default=28, help="Maximum Semi-CRF entity span width.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on training records for quick tests.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not args.train_jsonl.exists():
        print(f"[prepare_data] Missing training JSONL: {args.train_jsonl}", file=sys.stderr)
        return 1

    records = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit is not None:
        records = records[: args.limit]

    aux = KatanaAuxTables.from_tables_dir(args.tables_dir)
    cfg = FlashV020Config(
        mphf_buckets=args.num_buckets,
        mphf_slots=args.num_slots,
        max_chunk_tokens=args.max_chunk_tokens,
        stride_tokens=args.stride_tokens,
        max_span=args.max_span,
    )
    lex, diag = build_katana_v020_lexicon(records, aux, num_buckets=args.num_buckets, num_slots=args.num_slots)
    ds = pack_records_to_v020_dataset(records, lex, aux, cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_npz(args.out_dir / "train_chunks.npz")
    lex.save_npz(args.out_dir / "katana_lexicon.npz")
    (args.out_dir / "lexicon_stats.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[prepare_data] Built {len(ds):,} v0.2.0 chunks, {diag['total_stems']:,} stems, "
        f"{diag['total_affixes']} affixes in {time.perf_counter() - t0:.2f}s -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
