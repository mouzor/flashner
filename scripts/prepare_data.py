#!/usr/bin/env python3
"""Prepare FlashNER training and validation corpora, PtrHash lexicon, and cached tensors."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from flashner.training import (
    NUM_NGRAMS,
    FlashConfig,
    PtrHashTable,
    hash_key64_utf8,
    hash_token_features,
    lowercase_context_free,
    scan_tokens,
)

LABELS = ("PER", "LOC", "ORG")
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
BIO_STANDARD = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}

PII_GIVEN_TAGS = frozenset({"GIVENNAME", "GIVENNAME1", "GIVENNAME2", "FIRSTNAME", "MIDDLENAME"})
PII_SUR_TAGS = frozenset({"SURNAME", "LASTNAME", "LASTNAME1", "LASTNAME2", "LASTNAME3"})
PII_PER_TAGS = PII_GIVEN_TAGS | PII_SUR_TAGS
PII_LOC_TAGS = frozenset({"CITY", "COUNTRY", "STATE", "STREET"})

_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_NO_SPACE_BEFORE = frozenset(".,;:!?)]}»”’%")
_NO_SPACE_AFTER = frozenset("([{«“„")
_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "iu", "я": "ia",
}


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


def is_identifying_pii_per(text: str, start: int, end: int, role_hashes: frozenset[int] = frozenset()) -> bool:
    """Determine whether a PER span is identifying in mode='pii' (multi-word, initial, slash, KV, or role-preceded)."""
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
    if role_hashes:
        toks = scan_tokens(text)
        for ti, (ts, _, h64, _, oid) in enumerate(toks):
            if ts == start and ti >= 1 and ((toks[ti - 1][4] & 0x7) != 0) and (toks[ti - 1][2] in role_hashes):
                return True
    return False


def derive_spans_pii(text: str, spans_ner: Sequence[dict[str, Any]], role_hashes: frozenset[int] = frozenset()) -> list[dict[str, Any]]:
    """Derive mode='pii' targets from mode='ner' spans without external heuristics."""
    return [
        dict(sp)
        for sp in spans_ner
        if sp.get("label") != "PER" or is_identifying_pii_per(text, int(sp["start"]), int(sp["end"]), role_hashes=role_hashes)
    ]


def merge_4state_pii_spans(spans_a: Sequence[dict[str, Any]], spans_b: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Union non-overlapping entity spans keeping priority from spans_a first."""
    out: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for sp in list(spans_a) + list(spans_b):
        s, e = int(sp["start"]), int(sp["end"])
        if e <= s or any(max(s, os_) < min(e, oe_) for os_, oe_ in occupied):
            continue
        occupied.append((s, e))
        out.append({"start": s, "end": e, "label": str(sp["label"])})
    out.sort(key=lambda x: int(x["start"]))
    return out


def mine_role_predecessor_hashes(jsonl_path: Path, max_preds: int = 64) -> frozenset[int]:
    """Corpus-driven frequency ratio mining of single-token role predecessors before multi-word PER."""
    if not jsonl_path.exists():
        return frozenset()
    tot_c: Counter[int] = Counter()
    bef_fio: Counter[int] = Counter()
    tok_len: dict[int, int] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = r.get("text", "")
            if not txt:
                continue
            toks = scan_tokens(txt)
            s_map = {t[0]: i for i, t in enumerate(toks)}
            for ts, te, h64, _, oid in toks:
                if (oid & 0x7) != 0 and ((oid >> 3) & 0x7) in (1, 2):
                    tot_c[h64] += 1
                    tok_len[h64] = len(lowercase_context_free(txt[ts:te]))
            for sp in r.get("spans_pii", r.get("spans", ())):
                if sp.get("label") == "PER":
                    cs, ce = int(sp["start"]), int(sp["end"])
                    si = s_map.get(cs)
                    if si is not None and si >= 1 and len(txt[cs:ce].split()) >= 2:
                        _, pte, ph64, _, poid = toks[si - 1]
                        gap = txt[pte:cs]
                        if (poid & 0x7) != 0 and ((poid >> 3) & 0x7) in (1, 2) and gap.strip() == "" and "\n" not in gap:
                            bef_fio[ph64] += 1

    ranked = [
        (cb, cb / max(1, tot_c[h]), h)
        for h, cb in bef_fio.items()
        if cb >= 15 and tot_c[h] <= 3200 and tok_len.get(h, 0) >= 3 and (cb / max(1, tot_c[h])) >= 0.30
    ]
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return frozenset(h for _, _, h in ranked[:max_preds])


def add_single_letter_initials(words: list[str], target_vocab: int) -> list[str]:
    """Ensure 1-letter Cyrillic and Latin lowercase initials occupy slots inside v_lex."""
    out = [w for w in words]
    seen = set(out)
    initials = [chr(cp) for cp in range(0x0430, 0x0450)] + ["\u0451"] + [chr(cp) for cp in range(ord("a"), ord("z") + 1)]
    missing = [ch for ch in initials if ch not in seen]
    if not missing:
        return out[:target_vocab]
    if len(out) + len(missing) <= target_vocab:
        return out + missing
    return out[: max(0, target_vocab - len(missing))] + missing


@dataclass
class DualCompactChunkDataset:
    """Compact CSR-packed dual-mode chunk dataset for FlashNER training."""

    offsets: np.ndarray
    lex_slots: np.ndarray
    in_vocab: np.ndarray
    ngram_ids: np.ndarray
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
            "ngram_ids": self.ngram_ids[t0:t1],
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
            ngram_ids=self.ngram_ids,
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
    def load_npz(cls, path: Path) -> DualCompactChunkDataset:
        z = np.load(path)
        return cls(
            offsets=z["offsets"],
            lex_slots=z["lex_slots"],
            in_vocab=z["in_vocab"],
            ngram_ids=z["ngram_ids"],
            ortho_ids=z["ortho_ids"],
            pii_offsets=z["pii_offsets"],
            pii_spans=z["pii_spans"],
            ner_offsets=z["ner_offsets"],
            ner_spans=z["ner_spans"],
            latent_org=z["latent_org"],
            sample_weights=z["sample_weights"],
            ner_weights=z["ner_weights"],
        )


def pack_records_to_dataset(
    records: Sequence[dict[str, Any]],
    mphf: PtrHashTable,
    cfg: FlashConfig,
) -> DualCompactChunkDataset:
    """Tokenize JSONL records into CSR-packed training chunks aligned to token indices."""
    offs = [0]
    p_offs = [0]
    n_offs = [0]
    lex_all: list[np.ndarray] = []
    inv_all: list[np.ndarray] = []
    ng_all: list[np.ndarray] = []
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
        toks = scan_tokens(txt)
        n_tok = len(toks)
        if n_tok == 0:
            continue
        s_map = {t[0]: i for i, t in enumerate(toks)}
        e_map = {t[1]: i for i, t in enumerate(toks)}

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

        lx_doc = np.zeros((n_tok,), dtype=np.int32)
        iv_doc = np.zeros((n_tok,), dtype=np.uint8)
        ng_doc = np.array([t[3] for t in toks], dtype=np.uint16)
        or_doc = np.array([t[4] for t in toks], dtype=np.uint16)
        for i, t in enumerate(toks):
            sl, hit = mphf.lookup_hash(t[2])
            lx_doc[i] = sl
            iv_doc[i] = 1 if hit else 0

        pos = 0
        while True:
            end_p = min(n_tok, pos + max_w)
            wlen = end_p - pos
            if wlen > 0:
                lex_all.append(lx_doc[pos:end_p])
                inv_all.append(iv_doc[pos:end_p])
                ng_all.append(ng_doc[pos:end_p])
                or_all.append(or_doc[pos:end_p])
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

    return DualCompactChunkDataset(
        offsets=np.array(offs, dtype=np.int64),
        lex_slots=np.concatenate(lex_all) if lex_all else np.zeros((0,), dtype=np.int32),
        in_vocab=np.concatenate(inv_all) if inv_all else np.zeros((0,), dtype=np.uint8),
        ngram_ids=np.concatenate(ng_all, axis=0) if ng_all else np.zeros((0, NUM_NGRAMS), dtype=np.uint16),
        ortho_ids=np.concatenate(or_all) if or_all else np.zeros((0,), dtype=np.uint16),
        pii_offsets=np.array(p_offs, dtype=np.int64),
        pii_spans=np.concatenate(pii_all, axis=0) if pii_all else np.zeros((0, 3), dtype=np.int16),
        ner_offsets=np.array(n_offs, dtype=np.int64),
        ner_spans=np.concatenate(ner_all, axis=0) if ner_all else np.zeros((0, 3), dtype=np.int16),
        latent_org=np.array(lat_l, dtype=np.uint8),
        sample_weights=np.array(sw_l, dtype=np.float32),
        ner_weights=np.array(nw_l, dtype=np.float32),
    )


def build_lexicon_and_mphf(
    records: Sequence[dict[str, Any]],
    v_lex: int = 81920,
    num_buckets: int = 16384,
    num_slots: int = 82944,
) -> tuple[list[str], PtrHashTable]:
    """Build corpus-frequency lexicon with complete single-letter initials and PtrHash MPHF."""
    freq: Counter[str] = Counter()
    for r in records:
        txt = str(r.get("text", ""))
        if not txt:
            continue
        for ts, te, _, _, oid in scan_tokens(txt):
            if (oid & 0x7) != 0:
                w = lowercase_context_free(txt[ts:te])
                if len(w) <= 48:
                    freq[w] += 1
    top_words = [w for w, _ in freq.most_common(v_lex)]
    words = add_single_letter_initials(top_words, v_lex)
    mphf = PtrHashTable.build(words, num_buckets=num_buckets, num_slots=num_slots)
    return words, mphf


def main() -> int:
    parser = argparse.ArgumentParser(description="Build FlashNER lexicon, MPHF, and packed chunk datasets.")
    parser.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_core.jsonl")
    parser.add_argument("--val-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "build" / "cache")
    parser.add_argument("--v-lex", type=int, default=81920)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not args.train_jsonl.exists():
        print(f"[prepare_data] Missing training JSONL: {args.train_jsonl}", file=sys.stderr)
        return 1

    records = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit is not None:
        records = records[: args.limit]

    cfg = FlashConfig(v_lex=args.v_lex, mphf_buckets=16384, mphf_slots=82944)
    words, mphf = build_lexicon_and_mphf(records, v_lex=cfg.v_lex, num_buckets=cfg.mphf_buckets, num_slots=cfg.mphf_slots)
    ds = pack_records_to_dataset(records, mphf, cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_npz(args.out_dir / "train_chunks.npz")
    (args.out_dir / "lexicon.json").write_text(
        json.dumps({"tokens": words, "v_lex": len(words)}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(
        args.out_dir / "mphf.npz",
        num_buckets=np.array([mphf.num_buckets], dtype=np.int64),
        num_slots=np.array([mphf.num_slots], dtype=np.int64),
        pilots=mphf.pilots,
        slot_fps=mphf.slot_fps,
        slot_vocab_idx=mphf.slot_vocab_idx,
    )
    print(f"[prepare_data] Built {len(ds):,} chunks and {len(words):,}-word MPHF in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
