#!/usr/bin/env python3
"""Export calibrated FlashDeltaSemiCRF checkpoints to single-file `.fln` models and golden parity vectors."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from flashner.training import (
    FlashConfig,
    FlashDeltaSemiCRF,
    FlnReferenceEngine,
    PtrHashTable,
    build_act_scale_calib_batches,
    calibrate_static_act_scales,
    encode_text_with_mphf,
    export_model_to_fln,
)


def strip_stage_c_offsets(bundle: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Undo baked Stage C head biases stored in bundle metrics so SWA blending stays unbiased."""
    sd = {k: v.clone() for k, v in bundle["model_state"].items()}
    rep = bundle.get("metrics") or bundle.get("calibration") or {}
    with torch.no_grad():
        if "crf_proj.bias" in sd:
            cb = rep.get("pii_cls_bias")
            ob = rep.get("pii_psi_o_bias")
            wb = rep.get("pii_per_width_biases_1to5")
            if isinstance(cb, (list, tuple)) and len(cb) == 3:
                sd["crf_proj.bias"][:3] -= torch.tensor(cb, dtype=sd["crf_proj.bias"].dtype)
            if isinstance(ob, (int, float)):
                sd["crf_proj.bias"][6] -= float(ob)
            if isinstance(wb, (list, tuple)):
                for d_i, val in enumerate(wb):
                    if d_i < 20:
                        sd["crf_proj.bias"][7 + d_i * 3] -= float(val)
        if "crf_ner_proj.bias" in sd:
            cb_n = rep.get("ner_cls_bias")
            ob_n = rep.get("ner_psi_o_bias")
            w0_n = rep.get("ner_width0_per_bias")
            if isinstance(cb_n, (list, tuple)) and len(cb_n) == 3:
                sd["crf_ner_proj.bias"][:3] -= torch.tensor(cb_n, dtype=sd["crf_ner_proj.bias"].dtype)
            if isinstance(ob_n, (int, float)):
                sd["crf_ner_proj.bias"][6] -= float(ob_n)
            if isinstance(w0_n, (int, float)):
                sd["crf_ner_proj.bias"][7] -= float(w0_n)
    return sd


def generate_golden_vectors(
    model: FlashDeltaSemiCRF,
    ref_eng: FlnReferenceEngine,
    mphf: PtrHashTable,
    texts: list[str],
    out_fln: Path,
    fln_size: int,
    calibration: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Compute exact PyTorch QAT vs `.fln` reference Pearson correlation and golden JSON payload."""
    cfg = model.cfg
    model_cpu = model.cpu().eval()
    all_q: list[np.ndarray] = []
    all_g: list[np.ndarray] = []
    cases: list[dict[str, Any]] = []

    for idx, txt in enumerate(texts):
        enc = encode_text_with_mphf(txt, mphf, max_words=cfg.max_chunk_tokens, stride=cfg.stride_tokens)
        if int(enc["num_chunks"]) <= 0:
            continue
        vlen = int(enc["valid_lens"][0])
        if vlen <= 0:
            continue
        with torch.no_grad():
            pt_out = model_cpu(
                torch.from_numpy(enc["lex_slots"][:1, :vlen]),
                torch.from_numpy(enc["in_vocab"][:1, :vlen]),
                torch.from_numpy(enc["ngram_ids"][:1, :vlen]),
                torch.from_numpy(enc["ortho_ids"][:1, :vlen]),
                torch.tensor([vlen], dtype=torch.int32),
            )
        g_out = ref_eng.forward_chunk(
            enc["lex_slots"][0, :vlen],
            enc["in_vocab"][0, :vlen],
            enc["ngram_ids"][0, :vlen],
            enc["ortho_ids"][0, :vlen],
            bypass_scout=True,
            mode="pii",
        )
        pt_s = pt_out["psi_span"][0].numpy()
        g_s = g_out["psi_span"]
        pt_sn = pt_out["psi_span_ner"][0].numpy()
        g_sn = g_out["psi_span_ner"]

        vq = [pt_out["psi_o"][0].numpy(), pt_out["psi_o_ner"][0].numpy(), np.array([float(pt_out["scout_logit"][0].item())], dtype=np.float32)]
        vg = [g_out["psi_o"], g_out["psi_o_ner"], np.array([float(g_out["scout_logit"])], dtype=np.float32)]
        for s in range(vlen):
            d_lim = min(cfg.max_span, vlen - s)
            vq.extend([pt_s[s, :d_lim].ravel(), pt_sn[s, :d_lim].ravel()])
            vg.extend([g_s[s, :d_lim].ravel(), g_sn[s, :d_lim].ravel()])
        all_q.append(np.concatenate(vq))
        all_g.append(np.concatenate(vg))
        cases.append({
            "case_id": idx,
            "text": txt,
            "valid_len": vlen,
            "char_starts": enc["char_starts"][0, :vlen].tolist(),
            "char_ends": enc["char_ends"][0, :vlen].tolist(),
            "lex_slots": enc["lex_slots"][0, :vlen].tolist(),
            "in_vocab": [int(v) for v in enc["in_vocab"][0, :vlen].tolist()],
            "ortho_ids": enc["ortho_ids"][0, :vlen].tolist(),
            "ngram_ids": enc["ngram_ids"][0, :vlen].tolist(),
            "scout_logit": round(float(g_out["scout_logit"]), 6),
            "psi_o": [round(float(v), 6) for v in g_out["psi_o"].tolist()],
            "psi_span_width0": [[round(float(c), 6) for c in row] for row in g_s[:, 0, :].tolist()],
            "viterbi_spans": [{"s": s, "e": e, "c": c, "prob": round(p, 6)} for s, e, c, p in g_out["spans"]],
            "viterbi_spans_ner": [{"s": s, "e": e, "c": c, "prob": round(p, 6)} for s, e, c, p in g_out["spans_ner"]],
        })

    pearson_r = float(np.corrcoef(np.concatenate(all_q), np.concatenate(all_g))[0, 1]) if all_q else 1.0
    payload = {
        "fln_path": str(out_fln),
        "size_bytes": fln_size,
        "size_mib": round(fln_size / (1024.0 * 1024.0), 4),
        "qat_vs_fln_pearson_r": round(pearson_r, 8),
        "calibration": calibration,
        "cases": cases,
    }
    return pearson_r, payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Export calibrated FlashDeltaSemiCRF checkpoints to .fln.")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "checkpoints" / "flashner_best.pt")
    parser.add_argument("--alt-ckpt", type=Path, default=None, help="Optional second checkpoint for SWA blend.")
    parser.add_argument("--swa-weight", type=float, default=0.30, help="Blend weight for --alt-ckpt when provided.")
    parser.add_argument("--calib-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "models" / "flashner.fln")
    parser.add_argument("--out-int4", type=Path, default=REPO_ROOT / "models" / "flashner_int4.fln")
    parser.add_argument("--golden-out", type=Path, default=REPO_ROOT / "models" / "golden_vectors.json")
    args = parser.parse_args()

    if not args.ckpt.exists():
        print(f"[export] Missing checkpoint: {args.ckpt}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = FlashConfig.from_dict(bundle["config"])
    cfg.lex_dropout = 0.0
    cfg.ner_gate_threshold = -100.0

    mphf = PtrHashTable(
        num_buckets=int(bundle["mphf"]["num_buckets"]),
        num_slots=int(bundle["mphf"]["num_slots"]),
        pilots=bundle["mphf"]["pilots"],
        slot_fps=bundle["mphf"]["slot_fps"],
        slot_vocab_idx=bundle["mphf"]["slot_vocab_idx"],
    )

    sd = {k: v.clone() for k, v in bundle["model_state"].items()}
    if args.alt_ckpt is not None and args.alt_ckpt.exists() and args.swa_weight > 0.0:
        alt = torch.load(args.alt_ckpt, map_location="cpu", weights_only=False)
        sd_alt = strip_stage_c_offsets(alt)
        w = float(args.swa_weight)
        for k, v in sd.items():
            if k in sd_alt and v.is_floating_point() and not k.endswith("act_scale"):
                sd[k] = ((1.0 - w) * v.float() + w * sd_alt[k].float()).to(v.dtype)

    model = FlashDeltaSemiCRF(cfg)
    model.set_quant_mode("int8_vnni")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    calib_texts: list[str] = []
    if args.calib_jsonl.exists():
        calib_rows = [json.loads(ln) for ln in args.calib_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:600]
        calib_texts = [str(r.get("text", "")) for r in calib_rows[:8] if r.get("text")]
        calib_batches = build_act_scale_calib_batches(calib_rows, mphf, cfg, max_batches=24, batch_size=48)
        if calib_batches:
            calibrate_static_act_scales(model, calib_batches, device=device, percentile_clip=0.9997, headroom=1.03)

    model_cpu = copy.deepcopy(model).cpu().eval()
    sz_i8 = export_model_to_fln(model_cpu, mphf, args.out, use_int4=False)
    sz_i4 = export_model_to_fln(model_cpu, mphf, args.out_int4, use_int4=True) if args.out_int4 else 0

    ref_eng = FlnReferenceEngine(args.out)
    calib_meta = bundle.get("metrics") or bundle.get("calibration") or {}
    pearson_r, golden_payload = generate_golden_vectors(model_cpu, ref_eng, mphf, calib_texts, args.out, sz_i8, calib_meta)

    args.golden_out.parent.mkdir(parents=True, exist_ok=True)
    args.golden_out.write_text(json.dumps(golden_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] Wrote {args.out} ({sz_i8:,} B, int4={sz_i4:,} B), r={pearson_r:.7f} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
