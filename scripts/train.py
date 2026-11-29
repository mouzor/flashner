#!/usr/bin/env python3
"""Dual-mode FlashDeltaSemiCRF trainer with ActiveRowAdam, QAT, Scout, and guarded Stage C calibration."""

from __future__ import annotations

import argparse
import copy
import json
import math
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
    FlashConfig,
    FlashDeltaSemiCRF,
    PtrHashTable,
    build_act_scale_calib_batches,
    build_gold_segmentation_tensors,
    calibrate_static_act_scales,
    encode_text_with_mphf,
    semi_crf_gold_loss,
    semi_crf_log_marginals,
    stitch_document_chunks,
    viterbi_decode_batch_torch,
)
from prepare_data import DualCompactChunkDataset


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


class TeacherHiddenAdapter(nn.Module):
    """Lightweight residual projection from student hidden states to teacher 128-d feature space."""

    def __init__(self, d_student: int = 256, d_teacher: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(d_student, d_teacher, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(h.float()), dim=-1)


def clamp_pii_non_per_channels(model: FlashDeltaSemiCRF) -> None:
    """Keep PII head LOC/ORG channels suppressed in PER-only identifying PII mode."""
    with torch.no_grad():
        if model.crf_proj.bias is not None:
            model.crf_proj.bias[1].fill_(-20.0)
            model.crf_proj.bias[2].fill_(-20.0)
            model.crf_proj.bias[4].fill_(-20.0)
            model.crf_proj.bias[5].fill_(-20.0)


def collate_dual_chunks(items: Sequence[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Collate variable-length chunk dicts into padded batch tensors."""
    bsz = len(items)
    lens = [len(it["lex_slots"]) for it in items]
    max_m = max(1, max(lens))
    n_ng = items[0]["ngram_ids"].shape[1]

    lex = torch.zeros((bsz, max_m), dtype=torch.long)
    inv = torch.zeros((bsz, max_m), dtype=torch.uint8)
    ngs = torch.zeros((bsz, max_m, n_ng), dtype=torch.long)
    ors = torch.zeros((bsz, max_m), dtype=torch.long)
    pii_sp: list[list[tuple[int, int, int]]] = []
    ner_sp: list[list[tuple[int, int, int]]] = []
    sw = torch.zeros((bsz,), dtype=torch.float32)
    nw = torch.zeros((bsz,), dtype=torch.float32)

    for b, it in enumerate(items):
        ln = lens[b]
        lex[b, :ln] = torch.from_numpy(it["lex_slots"].astype(np.int64))
        inv[b, :ln] = torch.from_numpy(it["in_vocab"].astype(np.uint8))
        ngs[b, :ln] = torch.from_numpy(it["ngram_ids"].astype(np.int64))
        ors[b, :ln] = torch.from_numpy(it["ortho_ids"].astype(np.int64))
        pii_sp.append(it["pii_spans"])
        ner_sp.append(it["ner_spans"])
        sw[b] = it["sample_weight"]
        nw[b] = it["ner_weight"]

    return {
        "lex_slots": lex.to(device, non_blocking=True),
        "in_vocab": inv.to(device, non_blocking=True),
        "ngram_ids": ngs.to(device, non_blocking=True),
        "ortho_ids": ors.to(device, non_blocking=True),
        "valid_lens": torch.tensor(lens, dtype=torch.int32, device=device),
        "pii_spans": pii_sp,
        "ner_spans": ner_sp,
        "sample_weights": sw.to(device, non_blocking=True),
        "ner_weights": nw.to(device, non_blocking=True),
    }


def save_training_bundle(
    path: Path,
    model: FlashDeltaSemiCRF,
    mphf: PtrHashTable,
    metrics: dict[str, Any],
) -> None:
    """Save a portable training checkpoint bundle with config, weights, MPHF, and metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "mphf": {
                "num_buckets": mphf.num_buckets,
                "num_slots": mphf.num_slots,
                "pilots": mphf.pilots,
                "slot_fps": mphf.slot_fps,
                "slot_vocab_idx": mphf.slot_vocab_idx,
            },
            "metrics": metrics,
        },
        path,
    )


def compute_span_f1(
    gold_docs: Sequence[Sequence[dict[str, Any]]],
    pred_docs: Sequence[Sequence[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute exact and overlap span micro/per-class F1 across predicted documents."""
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
    model: FlashDeltaSemiCRF,
    rows: Sequence[dict[str, Any]],
    mphf: PtrHashTable,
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
            enc = encode_text_with_mphf(txt, mphf, max_words=cfg.max_chunk_tokens, stride=cfg.stride_tokens)
            if int(enc["num_chunks"]) == 0:
                pred_docs.append([])
                continue
            vl = torch.from_numpy(enc["valid_lens"]).to(device=device, dtype=torch.int32)
            out = model(
                torch.from_numpy(enc["lex_slots"]).to(device=device, dtype=torch.long),
                torch.from_numpy(enc["in_vocab"]).to(device=device, dtype=torch.uint8),
                torch.from_numpy(enc["ngram_ids"]).to(device=device, dtype=torch.long),
                torch.from_numpy(enc["ortho_ids"]).to(device=device, dtype=torch.long),
                vl,
            )
            ps = out["psi_span"] if mode == "pii" else out["psi_span_ner"]
            po = out["psi_o"] if mode == "pii" else out["psi_o_ner"]
            tr = model.crf_trans if mode == "pii" else model.ner_crf_trans
            active = (0,) if mode == "pii" else (0, 1, 2)
            ch_sp = viterbi_decode_batch_torch(ps, po, tr, vl, active_classes=active)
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
    model: FlashDeltaSemiCRF,
    train_ds: DualCompactChunkDataset,
    device: torch.device,
    steps: int = 900,
    batch_size: int = 128,
    lr: float = 1.2e-3,
) -> None:
    """Train only EmbeddedMicroScout parameters against positive-PER vs zero-PER chunk targets."""
    if len(train_ds) == 0:
        return
    for p in model.parameters():
        p.requires_grad = False
    for p in model.scout.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(model.scout.parameters(), lr=lr, weight_decay=0.01)
    n_tot = len(train_ds)
    rng = random.Random(20261129)
    model.train()
    pos_w = torch.tensor([2.2], device=device)

    for _ in range(steps):
        idxs = [rng.randrange(n_tot) for _ in range(batch_size)]
        batch = collate_dual_chunks([train_ds.get_chunk(i) for i in idxs], device)
        y = torch.tensor(
            [1.0 if any(c == 0 for _, _, c in sp) else 0.0 for sp in batch["pii_spans"]],
            dtype=torch.float32,
            device=device,
        )
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            _, scout_in = model.stem(batch["lex_slots"], batch["in_vocab"], batch["ngram_ids"], batch["ortho_ids"], lex_dropout=0.0)
        logits = model.scout(scout_in, valid_lens=batch["valid_lens"])
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
        loss.backward()
        opt.step()

    for p in model.parameters():
        p.requires_grad = True


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FlashDeltaSemiCRF dual-mode NER/PII engine.")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "build" / "cache")
    parser.add_argument("--val-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--quant-mode", choices=("fp32", "int8_vnni", "int4_tmac"), default="int8_vnni")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_path = args.cache_dir / "train_chunks.npz"
    mphf_path = args.cache_dir / "mphf.npz"
    if not ds_path.exists() or not mphf_path.exists():
        print(f"[train] Missing cache in {args.cache_dir}. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    z = np.load(mphf_path)
    mphf = PtrHashTable(
        num_buckets=int(z["num_buckets"][0]),
        num_slots=int(z["num_slots"][0]),
        pilots=z["pilots"],
        slot_fps=z["slot_fps"],
        slot_vocab_idx=z["slot_vocab_idx"],
    )
    train_ds = DualCompactChunkDataset.load_npz(ds_path)

    if args.resume is not None and args.resume.exists():
        b = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = FlashConfig.from_dict(b["config"])
        model = FlashDeltaSemiCRF(cfg)
        model.load_state_dict(b["model_state"], strict=False)
    else:
        cfg = FlashConfig(mphf_buckets=mphf.num_buckets, mphf_slots=mphf.num_slots, quant_mode=args.quant_mode)
        model = FlashDeltaSemiCRF(cfg)

    model.set_quant_mode(args.quant_mode)
    clamp_pii_non_per_channels(model)
    model.to(device)
    ema = ModelEMA(model, decay=0.999)

    lex_param = model.stem.lex_emb.weight
    dense_params = [p for p in model.parameters() if p is not lex_param and p.requires_grad]
    opt_dense = torch.optim.AdamW(dense_params, lr=args.lr, weight_decay=0.01)
    opt_lex = ActiveRowAdam([(lex_param, args.lr * 0.5)])

    n_tot = len(train_ds)
    rng = random.Random(20261129)
    steps_per_ep = args.smoke_steps if args.smoke_steps > 0 else max(1, n_tot // args.batch_size)
    best_state = copy.deepcopy(model.state_dict())

    val_rows: list[dict[str, Any]] = []
    if args.val_jsonl.exists():
        val_rows = [json.loads(ln) for ln in args.val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for st in range(1, steps_per_ep + 1):
            idxs = [rng.randrange(n_tot) for _ in range(args.batch_size)]
            batch = collate_dual_chunks([train_ds.get_chunk(i) for i in idxs], device)

            opt_dense.zero_grad(set_to_none=True)
            opt_lex.zero_grad()

            out = model(batch["lex_slots"], batch["in_vocab"], batch["ngram_ids"], batch["ortho_ids"], batch["valid_lens"])
            g_sp_p, g_o_p = build_gold_segmentation_tensors(
                batch["pii_spans"], batch["valid_lens"], out["psi_span"].shape[1], model.cfg.max_span, model.cfg.num_labels, device
            )
            g_sp_n, g_o_n = build_gold_segmentation_tensors(
                batch["ner_spans"], batch["valid_lens"], out["psi_span_ner"].shape[1], model.cfg.max_span, model.cfg.num_labels, device
            )
            loss_p = semi_crf_gold_loss(out["psi_span"], out["psi_o"], model.crf_trans, batch["valid_lens"], g_sp_p, g_o_p, batch["sample_weights"], batch["pii_spans"])
            loss_n = semi_crf_gold_loss(out["psi_span_ner"], out["psi_o_ner"], model.ner_crf_trans, batch["valid_lens"], g_sp_n, g_o_n, batch["ner_weights"], batch["ner_spans"])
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
            metrics["val_pii"] = evaluate_model_on_rows(model, val_rows[:256], mphf, device, mode="pii")
            metrics["val_ner"] = evaluate_model_on_rows(model, val_rows[:256], mphf, device, mode="ner")
        save_training_bundle(args.out_dir / f"flashner_ep{ep}.pt", model, mphf, metrics)
        best_state = copy.deepcopy(model.state_dict())
        print(f"[train ep {ep}/{args.epochs}] loss={metrics['loss']:.4f} elapsed={time.perf_counter() - t0:.1f}s")

    model.load_state_dict(best_state)
    train_high_recall_scout(model, train_ds, device=device, steps=min(900, max(50, steps_per_ep)), batch_size=min(128, args.batch_size))
    if val_rows:
        batches = build_act_scale_calib_batches(val_rows[:600], mphf, cfg, max_batches=16, batch_size=48)
        if batches:
            calibrate_static_act_scales(model, batches, device=device)

    final_metrics = {"val_pii": evaluate_model_on_rows(model, val_rows[:512], mphf, device, mode="pii")} if val_rows else {}
    save_training_bundle(args.out_dir / "flashner_best.pt", model, mphf, final_metrics)
    print(f"[train] Completed in {time.perf_counter() - t0:.1f}s -> {args.out_dir / 'flashner_best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
