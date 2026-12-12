#!/usr/bin/env python3
"""Export calibrated FlashNER v0.2.0 (Katana) checkpoints to INT8/INT4 `.fln` models and golden parity vectors."""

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
    FlashV020Config,
    FlashV020SemiCRF,
    KatanaAuxTables,
    KatanaRootLexicon,
    V020FlnReferenceEngine,
    calibrate_v020_act_scales_and_audit,
    default_katana_tables_dir,
    encode_text_v020,
    export_v020_to_fln,
)
from train import build_v020_calib_batches, encoded_doc_to_model_inputs


def _lexicon_from_mphf_data(mphf_data: dict[str, Any]) -> KatanaRootLexicon:
    from flashner.training import katana_lexicon as kv

    pilots_u8 = np.asarray(mphf_data["pilots_u8"], dtype=np.uint8)
    lex_meta = np.asarray(mphf_data["lex_meta"], dtype=np.uint64)
    affix_lut = np.asarray(mphf_data["affix_lut"], dtype=np.uint64)
    ick = mphf_data.get("inner_chain_keys")
    ic_map: dict[tuple[int, ...], int] = {}
    keys_arr = None
    if ick is not None:
        keys_arr = np.asarray(ick, dtype=np.uint32)
        for idx, k in enumerate(keys_arr.tolist()):
            if int(k) != 0:
                ic_map[kv.unpack_inner_chain_key_u32(int(k))] = idx + 1
    return KatanaRootLexicon(
        m61_base=int(mphf_data["m61_base"]),
        num_buckets=int(mphf_data.get("num_buckets", len(pilots_u8))),
        num_slots=int(mphf_data.get("num_slots", len(lex_meta))),
        pilots_u8=pilots_u8,
        lex_meta=lex_meta,
        affix_lut=affix_lut,
        inner_chain_map=ic_map,
        inner_chain_keys=keys_arr,
    )


def generate_v020_golden_vectors(
    model: FlashV020SemiCRF,
    ref_eng: V020FlnReferenceEngine,
    lex: KatanaRootLexicon,
    aux: KatanaAuxTables,
    texts: list[str],
    out_fln: Path,
    fln_size: int,
    calibration: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Compute exact PyTorch QAT vs v0.2.0 `.fln` reference Pearson correlation and golden JSON payload."""
    cfg = model.cfg
    model_cpu = model.cpu().eval()
    cpu = torch.device("cpu")
    all_q: list[np.ndarray] = []
    all_g: list[np.ndarray] = []
    cases: list[dict[str, Any]] = []

    for idx, txt in enumerate(texts):
        enc = encode_text_v020(
            txt,
            lex,
            aux,
            max_words=cfg.max_chunk_tokens,
            stride=cfg.stride_tokens,
            ngram_vocab_size=cfg.ngram_vocab_size,
        )
        if int(enc["num_chunks"]) <= 0:
            continue
        vlen = int(enc["valid_lens"][0])
        if vlen <= 0:
            continue

        inp = encoded_doc_to_model_inputs(enc, cpu)
        inp_first = {k: (v[:1, :vlen] if v.dim() >= 2 else v[:1]) for k, v in inp.items()}
        with torch.no_grad():
            pt_out = model_cpu(**inp_first)
        g_out = ref_eng.encode_and_forward_text(txt, bypass_scout=True, mode="pii")

        pt_s = pt_out["psi_span"][0].numpy()
        g_s = g_out["psi_span"]
        pt_sn = pt_out["psi_span_ner"][0].numpy()
        g_sn = g_out["psi_span_ner"]

        vq = [
            pt_out["psi_o"][0].numpy(),
            pt_out["psi_o_ner"][0].numpy(),
            np.array([float(pt_out["scout_logit"][0].item())], dtype=np.float32),
        ]
        vg = [
            g_out["psi_o"],
            g_out["psi_o_ner"],
            np.array([float(g_out["scout_logit"])], dtype=np.float32),
        ]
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
    parser = argparse.ArgumentParser(description="Export calibrated FlashNER v0.2.0 (Katana) checkpoints to .fln.")
    parser.add_argument("--ckpt", type=Path, default=REPO_ROOT / "checkpoints_v020" / "flashner_v020_best.pt", help="Input v0.2.0 checkpoint.")
    parser.add_argument("--alt-ckpt", type=Path, default=None, help="Optional second checkpoint for SWA blend.")
    parser.add_argument("--swa-weight", type=float, default=0.30, help="Blend weight for --alt-ckpt when provided.")
    parser.add_argument("--calib-jsonl", type=Path, default=REPO_ROOT / "data" / "val.jsonl", help="Calibration JSONL for static act_scale audit.")
    parser.add_argument("--tables-dir", type=Path, default=default_katana_tables_dir(), help="Katana Unicode tables directory.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "models" / "flashner.fln", help="Output INT8 `.fln` path.")
    parser.add_argument("--out-int4", type=Path, default=REPO_ROOT / "models" / "flashner_int4.fln", help="Optional output INT4 `.fln` path.")
    parser.add_argument("--golden-out", type=Path, default=REPO_ROOT / "models" / "golden_vectors.json", help="Golden parity vectors JSON output.")
    parser.add_argument("--optimize-presign", action="store_true", help="Run coordinate descent to optimize pre_sign if any layer has kurtosis >= 3.5.")
    args = parser.parse_args()

    if not args.ckpt.exists():
        print(f"[export] Missing checkpoint: {args.ckpt}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = FlashV020Config.from_dict(bundle["config"])
    cfg.lex_dropout = 0.0
    cfg.ner_gate_threshold = -100.0

    mphf_data = bundle["mphf_data"]
    lex = _lexicon_from_mphf_data(mphf_data)
    aux = KatanaAuxTables.from_tables_dir(args.tables_dir)

    sd = {k: v.clone() for k, v in bundle["model_state"].items()}
    if args.alt_ckpt is not None and args.alt_ckpt.exists() and args.swa_weight > 0.0:
        alt = torch.load(args.alt_ckpt, map_location="cpu", weights_only=False)
        sd_alt = alt["model_state"]
        w = float(args.swa_weight)
        for k, v in sd.items():
            if k in sd_alt and v.is_floating_point() and not k.endswith("act_scale"):
                sd[k] = ((1.0 - w) * v.float() + w * sd_alt[k].float()).to(v.dtype)

    model = FlashV020SemiCRF(cfg)
    model.set_quant_mode("int8_vnni")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    calib_texts: list[str] = []
    audit_report: dict[str, Any] = {}
    if args.calib_jsonl.exists():
        calib_rows = [json.loads(ln) for ln in args.calib_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:600]
        calib_texts = [str(r.get("text", "")) for r in calib_rows[:8] if r.get("text")]
        calib_batches = build_v020_calib_batches(calib_rows, lex, aux, cfg, max_batches=24, batch_size=32)
        if calib_batches:
            audit_report = calibrate_v020_act_scales_and_audit(
                model,
                calib_batches,
                device=device,
                percentile_clip=0.9997,
                headroom=1.03,
                optimize_kurtosis_presign=args.optimize_presign,
            )

    model_cpu = copy.deepcopy(model).cpu().eval()
    sz_i8 = export_v020_to_fln(model_cpu, mphf_data, args.tables_dir, args.out, use_int4=False)
    sz_i4 = export_v020_to_fln(model_cpu, mphf_data, args.tables_dir, args.out_int4, use_int4=True) if args.out_int4 else 0

    ref_eng = V020FlnReferenceEngine(args.out)
    calib_meta = {"checkpoint_metrics": bundle.get("metrics", {}), "audit": audit_report}
    pearson_r, golden_payload = generate_v020_golden_vectors(
        model_cpu, ref_eng, lex, aux, calib_texts, args.out, sz_i8, calib_meta
    )

    args.golden_out.parent.mkdir(parents=True, exist_ok=True)
    args.golden_out.write_text(json.dumps(golden_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] Wrote {args.out} ({sz_i8:,} B, int4={sz_i4:,} B), r={pearson_r:.7f} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
