#!/usr/bin/env python3
"""Dual-mode FlashNER v0.2.0 (Katana) trainer with ActiveRowAdam, QAT, Scout, and Bent-FWHT calibration."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flashner.training import (
    ActiveRowAdam,
    FlashV020Config,
    FlashV020SemiCRF,
    KatanaAuxTables,
    KatanaRootLexicon,
    build_gold_segmentation_tensors,
    calibrate_v020_act_scales_and_audit,
    default_katana_tables_dir,
    encode_text_v020,
    semi_crf_gold_loss,
    stitch_document_chunks,
    viterbi_decode_batch_torch,
)
from prepare_data import V020CompactChunkDataset


class ModelEMA:
    """Exponential moving average over floating-point model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if not v.is_floating_point() or k.endswith("act_scale"):
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        sd = {k: v.to(dtype=model.state_dict()[k].dtype) for k, v in self.shadow.items() if k in model.state_dict()}
        model.load_state_dict(sd, strict=False)


def clamp_pii_non_per_channels(model: FlashV020SemiCRF) -> None:
    """Keep PII head LOC/ORG channels suppressed in PER-only identifying PII mode."""
    with torch.no_grad():
        if model.crf_proj.bias is not None:
            model.crf_proj.bias[1].fill_(-20.0)
            model.crf_proj.bias[2].fill_(-20.0)
            model.crf_proj.bias[4].fill_(-20.0)
            model.crf_proj.bias[5].fill_(-20.0)


def _unpack_v020_token_features(
    in_vocab: np.ndarray,
    is_split: np.ndarray,
    affix_id_0: np.ndarray,
    inner_chain_id: np.ndarray,
    ng_sign12: np.ndarray,
    ortho16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack packed v0.2.0 token arrays into `(ortho12, ng_signs, affix_chain, tok_meta, att_bits)`."""
    o12 = (ortho16 & 0x0FFF).astype(np.int64)
    att_p = ((ortho16 >> 12) & 1).astype(np.float32)
    att_n = ((ortho16 >> 13) & 1).astype(np.float32)
    sb2 = ((ortho16 >> 14) & 0x3).astype(np.float32)
    cas = o12 & 0x7

    iv = (in_vocab > 0).astype(np.uint8)
    sp = (is_split > 0).astype(np.uint8)
    tok_meta = np.stack(
        [
            (iv & (1 - sp)).astype(np.float32),
            (iv & sp).astype(np.float32),
            ((cas == 2) | (cas == 4)).astype(np.float32),
            (cas == 3).astype(np.float32),
            sb2 / 3.0,
        ],
        axis=-1,
    )
    att_bits = np.stack([att_p, att_n], axis=-1)
    affix_chain = np.stack([affix_id_0.astype(np.int64), inner_chain_id.astype(np.int64)], axis=-1)
    bits = np.arange(12, dtype=np.uint16)
    ng_signs = 1.0 - 2.0 * ((ng_sign12[..., None] >> bits) & 1).astype(np.float32)
    return o12, ng_signs, affix_chain, tok_meta, att_bits


def collate_v020_chunks(items: Sequence[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Collate variable-length v0.2.0 chunk dicts into padded model-ready batch tensors."""
    bsz = len(items)
    lens = [len(it["lex_slots"]) for it in items]
    max_m = max(1, max(lens))
    n_ng = items[0]["ngram_ids"].shape[1]

    lex = torch.zeros((bsz, max_m), dtype=torch.long)
    inv = torch.zeros((bsz, max_m), dtype=torch.uint8)
    ngs = torch.zeros((bsz, max_m, n_ng), dtype=torch.long)
    ng_sgn = torch.ones((bsz, max_m, n_ng), dtype=torch.float32)
    ors = torch.zeros((bsz, max_m), dtype=torch.long)
    aff = torch.zeros((bsz, max_m, 2), dtype=torch.long)
    tmeta = torch.zeros((bsz, max_m, 5), dtype=torch.float32)
    abits = torch.zeros((bsz, max_m, 2), dtype=torch.float32)
    pii_sp: list[list[tuple[int, int, int]]] = []
    ner_sp: list[list[tuple[int, int, int]]] = []
    sw = torch.zeros((bsz,), dtype=torch.float32)
    nw = torch.zeros((bsz,), dtype=torch.float32)

    for b, it in enumerate(items):
        ln = lens[b]
        o12, sgn_f, aff_c, tm_f, ab_f = _unpack_v020_token_features(
            it["in_vocab"], it["is_split"], it["affix_id_0"], it["inner_chain_id"], it["ng_sign12"], it["ortho_ids"]
        )
        lex[b, :ln] = torch.from_numpy(it["lex_slots"].astype(np.int64))
        inv[b, :ln] = torch.from_numpy(it["in_vocab"].astype(np.uint8))
        ngs[b, :ln] = torch.from_numpy(it["ngram_ids"].astype(np.int64))
        ng_sgn[b, :ln] = torch.from_numpy(sgn_f)
        ors[b, :ln] = torch.from_numpy(o12)
        aff[b, :ln] = torch.from_numpy(aff_c)
        tmeta[b, :ln] = torch.from_numpy(tm_f)
        abits[b, :ln] = torch.from_numpy(ab_f)
        pii_sp.append(it["pii_spans"])
        ner_sp.append(it["ner_spans"])
        sw[b] = it["sample_weight"]
        nw[b] = it["ner_weight"]

    return {
        "lex_slots": lex.to(device, non_blocking=True),
        "in_vocab": inv.to(device, non_blocking=True),
        "ngram_ids": ngs.to(device, non_blocking=True),
        "ng_signs": ng_sgn.to(device, non_blocking=True),
        "ortho_ids": ors.to(device, non_blocking=True),
        "affix_chain": aff.to(device, non_blocking=True),
        "tok_meta": tmeta.to(device, non_blocking=True),
        "att_bits": abits.to(device, non_blocking=True),
        "valid_lens": torch.tensor(lens, dtype=torch.int32, device=device),
        "pii_spans": pii_sp,
        "ner_spans": ner_sp,
        "sample_weights": sw.to(device, non_blocking=True),
        "ner_weights": nw.to(device, non_blocking=True),
    }


def encoded_doc_to_model_inputs(enc: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Convert `encode_text_v020` windowed NumPy output into `FlashV020SemiCRF` forward kwargs."""
    o12, sgn_f, aff_c, tm_f, ab_f = _unpack_v020_token_features(
        enc["in_vocab"], enc["is_split"], enc["affix_id_0"], enc["inner_chain_id"], enc["ng_sign12"], enc["ortho_ids"]
    )
    return {
        "lex_slots": torch.from_numpy(enc["lex_slots"].astype(np.int64)).to(device=device),
        "in_vocab": torch.from_numpy(enc["in_vocab"].astype(np.uint8)).to(device=device),
        "ngram_ids": torch.from_numpy(enc["ngram_ids"].astype(np.int64)).to(device=device),
        "ortho_ids": torch.from_numpy(o12).to(device=device),
        "valid_lens": torch.from_numpy(enc["valid_lens"].astype(np.int32)).to(device=device),
        "ng_signs": torch.from_numpy(sgn_f).to(device=device),
        "affix_chain": torch.from_numpy(aff_c).to(device=device),
        "tok_meta": torch.from_numpy(tm_f).to(device=device),
        "att_bits": torch.from_numpy(ab_f).to(device=device),
    }


def build_v020_calib_batches(
    rows: Sequence[dict[str, Any]],
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    cfg: FlashV020Config,
    *,
    max_batches: int = 24,
    batch_size: int = 32,
) -> list[dict[str, torch.Tensor]]:
    """Build tokenized calibration batches for `calibrate_v020_act_scales_and_audit`."""
    chunks: list[dict[str, Any]] = []
    for r in rows:
        txt = str(r.get("text", ""))
        if not txt:
            continue
        enc = encode_text_v020(
            txt,
            lex,
            aux,
            max_words=cfg.max_chunk_tokens,
            stride=cfg.stride_tokens,
            ngram_vocab_size=cfg.ngram_vocab_size,
        )
        for ci in range(int(enc["num_chunks"])):
            vl = int(enc["valid_lens"][ci])
            if vl <= 0:
                continue
            chunks.append({
                "lex_slots": enc["lex_slots"][ci, :vl],
                "in_vocab": enc["in_vocab"][ci, :vl],
                "is_split": enc["is_split"][ci, :vl],
                "affix_id_0": enc["affix_id_0"][ci, :vl],
                "inner_chain_id": enc["inner_chain_id"][ci, :vl],
                "ngram_ids": enc["ngram_ids"][ci, :vl],
                "ng_sign12": enc["ng_sign12"][ci, :vl],
                "ortho_ids": enc["ortho_ids"][ci, :vl],
                "pii_spans": [],
                "ner_spans": [],
                "sample_weight": 1.0,
                "ner_weight": 1.0,
            })
            if len(chunks) >= max_batches * batch_size:
                break
        if len(chunks) >= max_batches * batch_size:
            break

    cpu = torch.device("cpu")
    model_keys = ("lex_slots", "in_vocab", "ngram_ids", "ortho_ids", "valid_lens", "ng_signs", "affix_chain", "tok_meta", "att_bits")
    batches: list[dict[str, torch.Tensor]] = []
    for st in range(0, len(chunks), batch_size):
        b_full = collate_v020_chunks(chunks[st : st + batch_size], cpu)
        batches.append({k: b_full[k] for k in model_keys})
    return batches


def save_v020_checkpoint(
    path: Path,
    model: FlashV020SemiCRF,
    lex: KatanaRootLexicon,
    metrics: dict[str, Any],
) -> None:
    """Save a portable v0.2.0 training checkpoint bundle with config, weights, lexicon tables, and metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "mphf_data": {
                "m61_base": lex.m61_base,
                "num_buckets": lex.num_buckets,
                "num_slots": lex.num_slots,
                "pilots_u8": lex.pilots_u8,
                "lex_meta": lex.lex_meta,
                "affix_lut": lex.affix_lut,
                "inner_chain_keys": lex.inner_chain_keys,
            },
            "metrics": metrics,
        },
        path,
    )


def compute_span_f1(
    gold_docs: Sequence[Sequence[dict[str, Any]]],
    pred_docs: Sequence[Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute exact and overlap span micro F1 across predicted documents."""
    tp = fp = fn = 0
    ov_tp = ov_fp = ov_fn = 0
    for g_list, p_list in zip(gold_docs, pred_docs):
        g_set = {(int(s["start"]), int(s["end"]), str(s["label"])) for s in g_list}
        p_set = {(int(s["start"]), int(s["end"]), str(s["label"])) for s in p_list}
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

        matched_g: set[int] = set()
        for ps, pe, pl in p_set:
            hit = False
            for gi, (gs, ge, gl) in enumerate(g_set):
                if pl == gl and max(ps, gs) < min(pe, ge) and gi not in matched_g:
                    matched_g.add(gi)
                    hit = True
                    break
            if hit:
                ov_tp += 1
            else:
                ov_fp += 1
        ov_fn += len(g_set) - len(matched_g)

    def _f1(t: int, f_p: int, f_n: int) -> float:
        denom = 2 * t + f_p + f_n
        return (2.0 * t / denom) if denom > 0 else 1.0

    return {
        "exact_f1": round(_f1(tp, fp, fn), 6),
        "overlap_f1": round(_f1(ov_tp, ov_fp, ov_fn), 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_model_on_rows(
    model: FlashV020SemiCRF,
    rows: Sequence[dict[str, Any]],
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    device: torch.device,
    mode: str = "pii",
) -> dict[str, Any]:
    """Run exact Viterbi evaluation over JSONL records for a chosen mode ('pii' or 'ner')."""
    was_training = model.training
    model.eval()
    cfg = model.cfg
    gold_docs: list[list[dict[str, Any]]] = []
    pred_docs: list[list[dict[str, Any]]] = []
    key_spans = "spans_pii" if mode == "pii" else "spans_ner"

    with torch.no_grad():
        for r in rows:
            txt = str(r.get("text", ""))
            gold_docs.append(list(r.get(key_spans, r.get("spans", ()))))
            enc = encode_text_v020(
                txt,
                lex,
                aux,
                max_words=cfg.max_chunk_tokens,
                stride=cfg.stride_tokens,
                ngram_vocab_size=cfg.ngram_vocab_size,
            )
            if int(enc["num_chunks"]) == 0:
                pred_docs.append([])
                continue
            inp = encoded_doc_to_model_inputs(enc, device)
            out = model(**inp)
            ps = out["psi_span"] if mode == "pii" else out["psi_span_ner"]
            po = out["psi_o"] if mode == "pii" else out["psi_o_ner"]
            tr = model.crf_trans if mode == "pii" else model.ner_crf_trans
            active = (0,) if mode == "pii" else (0, 1, 2)
            ch_sp = viterbi_decode_batch_torch(ps, po, tr, inp["valid_lens"], active_classes=active)
            pred_docs.append(
                stitch_document_chunks(
                    ch_sp,
                    enc["char_starts"],
                    enc["char_ends"],
                    enc["global_starts"],
                    enc["valid_lens"],
                    labels=cfg.labels,
                    stride=cfg.stride_tokens,
                    max_words=cfg.max_chunk_tokens,
                )
            )

    if was_training:
        model.train()
    return compute_span_f1(gold_docs, pred_docs)


def train_high_recall_scout(
    model: FlashV020SemiCRF,
    train_ds: V020CompactChunkDataset,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    seed: int = 20260401,
) -> None:
    """Train only `V020Scout` parameters against positive-PER vs zero-PER chunk targets."""
    if len(train_ds) == 0:
        return
    for p in model.parameters():
        p.requires_grad = False
    for p in model.scout.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(model.scout.parameters(), lr=lr, weight_decay=0.01)
    n_tot = len(train_ds)
    rng = random.Random(seed)
    model.train()
    pos_w = torch.tensor([2.2], device=device)

    for _ in range(steps):
        idxs = [rng.randrange(n_tot) for _ in range(batch_size)]
        batch = collate_v020_chunks([train_ds.get_chunk(i) for i in idxs], device)
        y = torch.tensor(
            [1.0 if any(c == 0 for _, _, c in sp) else 0.0 for sp in batch["pii_spans"]],
            dtype=torch.float32,
            device=device,
        )
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            _, scout_in, _ = model.stem(
                batch["lex_slots"],
                batch["in_vocab"],
                batch["ngram_ids"],
                batch["ortho_ids"],
                ng_signs=batch["ng_signs"],
                affix_chain=batch["affix_chain"],
                tok_meta=batch["tok_meta"],
                lex_dropout=0.0,
            )
        logits = model.scout(scout_in, valid_lens=batch["valid_lens"])
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
        loss.backward()
        opt.step()

    for p in model.parameters():
        p.requires_grad = True


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FlashNER v0.2.0 (Katana) dual-mode NER/PII engine.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "build" / "cache_v020", help="Prepared v0.2.0 cache dir.")
    parser.add_argument("--val-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl", help="Optional validation JSONL.")
    parser.add_argument("--tables-dir", type=Path, default=default_katana_tables_dir(), help="Katana Unicode tables directory.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints_v020", help="Checkpoint output directory.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional v0.2.0 checkpoint to resume from.")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Chunks per optimization step.")
    parser.add_argument("--lr", type=float, default=6.0e-4, help="Peak learning rate for dense parameters.")
    parser.add_argument("--n-layers", type=int, default=8, help="Number of backbone layers (default: 8).")
    parser.add_argument("--max-span", type=int, default=28, help="Maximum Semi-CRF entity span width.")
    parser.add_argument("--crf-mode", choices=("a8_morph416", "standard_nofold"), default="a8_morph416", help="Semi-CRF head mode.")
    parser.add_argument("--quant-mode", choices=("fp32", "int8_vnni", "int4_tmac"), default="int8_vnni", help="QAT quantization mode.")
    parser.add_argument("--smoke-steps", type=int, default=0, help="Optional cap on steps per epoch for smoke tests.")
    parser.add_argument("--seed", type=int, default=20260401, help="Random seed.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_path = args.cache_dir / "train_chunks.npz"
    lex_path = args.cache_dir / "katana_lexicon.npz"
    if not ds_path.exists() or not lex_path.exists():
        print(f"[train] Missing v0.2.0 cache in {args.cache_dir}. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    aux = KatanaAuxTables.from_tables_dir(args.tables_dir)
    lex = KatanaRootLexicon.load_npz(lex_path)
    train_ds = V020CompactChunkDataset.load_npz(ds_path)

    if args.resume is not None and args.resume.exists():
        b = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = FlashV020Config.from_dict(b["config"])
        model = FlashV020SemiCRF(cfg)
        model.load_state_dict(b["model_state"], strict=False)
    else:
        delta_layers = tuple(range(1, args.n_layers, 2))
        kerns = (3, 3, 5, 3, 5, 3, 5, 3)[: args.n_layers]
        dils = (1, 1, 1, 2, 1, 1, 2, 1)[: args.n_layers]
        cfg = FlashV020Config(
            n_layers=args.n_layers,
            delta_layers=delta_layers,
            layer_kernels=kerns,
            layer_dilations=dils,
            mphf_buckets=lex.num_buckets,
            mphf_slots=lex.num_slots,
            max_span=args.max_span,
            crf_mode=args.crf_mode,
            quant_mode=args.quant_mode,
        )
        model = FlashV020SemiCRF(cfg)

    model.set_quant_mode(args.quant_mode)
    clamp_pii_non_per_channels(model)
    model.to(device)
    ema = ModelEMA(model, decay=0.999)

    lex_param = model.stem.lex_emb.weight
    dense_params = [p for p in model.parameters() if p is not lex_param and p.requires_grad]
    opt_dense = torch.optim.AdamW(dense_params, lr=args.lr, weight_decay=0.01)
    opt_lex = ActiveRowAdam([(lex_param, args.lr * 0.5)])

    n_tot = len(train_ds)
    rng = random.Random(args.seed)
    steps_per_ep = args.smoke_steps if args.smoke_steps > 0 else max(1, n_tot // args.batch_size)
    best_state = copy.deepcopy(model.state_dict())

    val_rows: list[dict[str, Any]] = []
    if args.val_jsonl.exists():
        val_rows = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for _st in range(1, steps_per_ep + 1):
            idxs = [rng.randrange(n_tot) for _ in range(args.batch_size)]
            batch = collate_v020_chunks([train_ds.get_chunk(i) for i in idxs], device)

            opt_dense.zero_grad(set_to_none=True)
            opt_lex.zero_grad()

            out = model(
                lex_slots=batch["lex_slots"],
                in_vocab=batch["in_vocab"],
                ngram_ids=batch["ngram_ids"],
                ortho_ids=batch["ortho_ids"],
                valid_lens=batch["valid_lens"],
                ng_signs=batch["ng_signs"],
                affix_chain=batch["affix_chain"],
                tok_meta=batch["tok_meta"],
                att_bits=batch["att_bits"],
            )
            g_sp_p, g_o_p = build_gold_segmentation_tensors(
                batch["pii_spans"], batch["valid_lens"], out["psi_span"].shape[1], model.cfg.max_span, model.cfg.num_labels, device
            )
            g_sp_n, g_o_n = build_gold_segmentation_tensors(
                batch["ner_spans"], batch["valid_lens"], out["psi_span_ner"].shape[1], model.cfg.max_span, model.cfg.num_labels, device
            )
            loss_p = semi_crf_gold_loss(
                out["psi_span"], out["psi_o"], model.crf_trans, batch["valid_lens"], g_sp_p, g_o_p, batch["sample_weights"], batch["pii_spans"]
            )
            loss_n = semi_crf_gold_loss(
                out["psi_span_ner"], out["psi_o_ner"], model.ner_crf_trans, batch["valid_lens"], g_sp_n, g_o_n, batch["ner_weights"], batch["ner_spans"]
            )
            loss = loss_p + loss_n

            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
            opt_dense.step()
            opt_lex.step()
            ema.update(model)
            clamp_pii_non_per_channels(model)
            tot_loss += float(loss.item())

        metrics: dict[str, Any] = {"epoch": ep, "loss": round(tot_loss / max(1, steps_per_ep), 5)}
        if val_rows:
            metrics["val_pii"] = evaluate_model_on_rows(model, val_rows[:256], lex, aux, device, mode="pii")
            metrics["val_ner"] = evaluate_model_on_rows(model, val_rows[:256], lex, aux, device, mode="ner")
        save_v020_checkpoint(args.out_dir / f"flashner_v020_ep{ep}.pt", model, lex, metrics)
        best_state = copy.deepcopy(model.state_dict())
        print(f"[train ep {ep}/{args.epochs}] loss={metrics['loss']:.4f} elapsed={time.perf_counter() - t0:.1f}s")

    model.load_state_dict(best_state)
    train_high_recall_scout(
        model,
        train_ds,
        device=device,
        steps=min(900, max(50, steps_per_ep)),
        batch_size=min(128, args.batch_size),
        seed=args.seed,
    )
    audit_report: dict[str, Any] = {}
    if val_rows:
        calib_batches = build_v020_calib_batches(val_rows[:600], lex, aux, cfg, max_batches=16, batch_size=32)
        if calib_batches:
            audit_report = calibrate_v020_act_scales_and_audit(model, calib_batches, device=device)

    final_metrics: dict[str, Any] = {"audit": audit_report}
    if val_rows:
        final_metrics["val_pii"] = evaluate_model_on_rows(model, val_rows[:512], lex, aux, device, mode="pii")
        final_metrics["val_ner"] = evaluate_model_on_rows(model, val_rows[:512], lex, aux, device, mode="ner")
    save_v020_checkpoint(args.out_dir / "flashner_v020_best.pt", model, lex, final_metrics)
    print(f"[train] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir / 'flashner_v020_best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
