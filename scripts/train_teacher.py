#!/usr/bin/env python3
"""Train single-head or dual-head transformer Semi-CRF teachers for FlashNER distillation."""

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
    NEG_INF,
    KatanaAuxTables,
    build_gold_segmentation_tensors,
    default_katana_tables_dir,
    scan_tokens_v020,
    semi_crf_forward_logz,
)

LABELS = ("PER", "LOC", "ORG")
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
MAX_SPAN_W = 28
NUM_CLASSES = 3


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an existing nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.scaling = alpha / float(r)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scaling


def inject_lora(module: nn.Module, target_names: tuple[str, ...], r: int = 32, alpha: float = 32.0) -> int:
    """Replace matching Linear layers inside module with LoRALinear adapters."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(t in name for t in target_names):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            replaced += 1
        else:
            replaced += inject_lora(child, target_names, r=r, alpha=alpha)
    return replaced


def align_char_spans_to_tokens(
    spans: Sequence[dict[str, Any]],
    toks: Sequence[tuple[int, int, tuple[int, ...], int, int]],
    max_span: int = MAX_SPAN_W,
) -> list[tuple[int, int, int]]:
    """Align character-offset spans strictly onto pre-scanned token boundaries."""
    s_map = {t[0]: i for i, t in enumerate(toks)}
    e_map = {t[1]: i for i, t in enumerate(toks)}
    out: list[tuple[int, int, int]] = []
    for sp in spans:
        c_id = LABEL_TO_ID.get(str(sp.get("label", "")))
        if c_id is None:
            continue
        si = s_map.get(int(sp["start"]))
        ei = e_map.get(int(sp["end"]))
        if si is not None and ei is not None and 0 <= si <= ei and (ei - si) < max_span:
            out.append((si, ei, c_id))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def build_word_aligned_batch(
    tokenizer: Any,
    texts: Sequence[str],
    toks_batch: Sequence[Sequence[tuple[int, int, tuple[int, ...], int, int]]],
    max_subwords: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Tokenize texts with HF fast tokenizer and map subwords back to engine word spans."""
    enc = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_subwords,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    sub_offs_batch = enc.pop("offset_mapping").tolist()
    seq_len = int(enc["input_ids"].shape[1])
    bsz = len(texts)
    lens = [len(tk) for tk in toks_batch]
    max_m = max(1, max(lens))
    wf = torch.zeros((bsz, max_m), dtype=torch.long)
    wl = torch.zeros((bsz, max_m), dtype=torch.long)

    for bi, (tk_list, sub_offs) in enumerate(zip(toks_batch, sub_offs_batch)):
        valid_subs = [(idx, s, e) for idx, (s, e) in enumerate(sub_offs) if e > s]
        if not valid_subs:
            continue
        ptr = 0
        n_sub = len(valid_subs)
        last_valid = valid_subs[-1][0]
        for wi, t in enumerate(tk_list):
            ws, we = int(t[0]), int(t[1])
            while ptr < n_sub and valid_subs[ptr][2] <= ws:
                ptr += 1
            if ptr >= n_sub or valid_subs[ptr][1] >= we:
                fb = min(last_valid, seq_len - 1)
                wf[bi, wi] = fb
                wl[bi, wi] = fb
            else:
                first_i = valid_subs[ptr][0]
                last_i = first_i
                k = ptr + 1
                while k < n_sub and valid_subs[k][1] < we:
                    last_i = valid_subs[k][0]
                    k += 1
                wf[bi, wi] = min(first_i, seq_len - 1)
                wl[bi, wi] = min(last_i, seq_len - 1)

    return enc["input_ids"], enc["attention_mask"], wf, wl, lens


class TeacherSemiCRFModel(nn.Module):
    """Pretrained encoder with word-pooled bilinear Semi-Markov CRF head."""

    def __init__(
        self,
        model_id: str,
        trust_remote_code: bool = False,
        d_span: int = 128,
        use_lora: bool = False,
        lora_r: int = 32,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model_id = model_id
        self.trust_remote_code = trust_remote_code
        self.d_span = d_span
        self.encoder = AutoModel.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if use_lora:
            inject_lora(self.encoder, ("qkv", "query", "key", "value", "proj", "dense"), r=lora_r)

        h_dim = int(self.encoder.config.hidden_size)
        self.word_proj = nn.Linear(h_dim * 2, d_span * 2)
        self.start_proj = nn.Linear(d_span * 2, d_span)
        self.end_proj = nn.Linear(d_span * 2, d_span)
        self.u_start = nn.Linear(d_span * 2, NUM_CLASSES)
        self.u_end = nn.Linear(d_span * 2, NUM_CLASSES)
        self.u_o = nn.Linear(d_span * 2, 1)
        self.width_emb = nn.Parameter(torch.zeros(MAX_SPAN_W, NUM_CLASSES, d_span))
        self.trans = nn.Parameter(torch.zeros(NUM_CLASSES + 1, NUM_CLASSES + 1))
        nn.init.normal_(self.width_emb, std=0.02)

    def encode_words(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        wf: torch.Tensor,
        wl: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        b_idx = torch.arange(out.shape[0], device=out.device).unsqueeze(1)
        h_cat = torch.cat([out[b_idx, wf], out[b_idx, wl]], dim=-1)
        return F.gelu(self.word_proj(h_cat))

    def score_spans(self, word_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = word_h.shape
        qs = self.start_proj(word_h)
        ke = self.end_proj(word_h)
        us = self.u_start(word_h)
        ue = self.u_end(word_h)
        psi_o = self.u_o(word_h).squeeze(-1)

        scale = 1.0 / math.sqrt(float(self.d_span))
        psi_span = word_h.new_full((bsz, seq_len, MAX_SPAN_W, NUM_CLASSES), NEG_INF)
        for d in range(MAX_SPAN_W):
            lim = seq_len - d
            if lim <= 0:
                break
            q_s = qs[:, :lim].unsqueeze(2)  # [B, lim, 1, D]
            k_e = ke[:, d : d + lim].unsqueeze(2) + self.width_emb[d].view(1, 1, NUM_CLASSES, self.d_span)
            dot = (q_s * k_e).sum(dim=-1) * scale
            psi_span[:, :lim, d, :] = us[:, :lim] + ue[:, d : d + lim] + dot
        return psi_span, psi_o


class DualHeadTeacherSemiCRF(nn.Module):
    """Dual-head ('pii' + 'ner') Semi-Markov CRF teacher built over a shared encoder."""

    def __init__(self, model_id: str, trust_remote_code: bool = False, d_span: int = 128) -> None:
        super().__init__()
        self.base = TeacherSemiCRFModel(model_id=model_id, trust_remote_code=trust_remote_code, d_span=d_span)
        d_in = d_span * 2
        self.pii_start_proj = nn.Linear(d_in, d_span)
        self.pii_end_proj = nn.Linear(d_in, d_span)
        self.pii_u_start = nn.Linear(d_in, NUM_CLASSES)
        self.pii_u_end = nn.Linear(d_in, NUM_CLASSES)
        self.pii_u_o = nn.Linear(d_in, 1)
        self.pii_width_emb = nn.Parameter(torch.zeros(MAX_SPAN_W, NUM_CLASSES, d_span))
        self.pii_trans = nn.Parameter(torch.zeros(NUM_CLASSES + 1, NUM_CLASSES + 1))

    def copy_ner_to_pii_head(self) -> None:
        with torch.no_grad():
            self.pii_start_proj.load_state_dict(self.base.start_proj.state_dict())
            self.pii_end_proj.load_state_dict(self.base.end_proj.state_dict())
            self.pii_u_start.load_state_dict(self.base.u_start.state_dict())
            self.pii_u_end.load_state_dict(self.base.u_end.state_dict())
            self.pii_u_o.load_state_dict(self.base.u_o.state_dict())
            self.pii_width_emb.copy_(self.base.width_emb)
            self.pii_trans.copy_(self.base.trans)

    def forward_dual(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        wf: torch.Tensor,
        wl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        word_h = self.base.encode_words(input_ids, attention_mask, wf, wl)
        ps_n, po_n = self.base.score_spans(word_h)

        bsz, seq_len, _ = word_h.shape
        qs = self.pii_start_proj(word_h)
        ke = self.pii_end_proj(word_h)
        us = self.pii_u_start(word_h)
        ue = self.pii_u_end(word_h)
        po_p = self.pii_u_o(word_h).squeeze(-1)

        scale = 1.0 / math.sqrt(float(self.base.d_span))
        ps_p = word_h.new_full((bsz, seq_len, MAX_SPAN_W, NUM_CLASSES), NEG_INF)
        for d in range(MAX_SPAN_W):
            lim = seq_len - d
            if lim <= 0:
                break
            q_s = qs[:, :lim].unsqueeze(2)
            k_e = ke[:, d : d + lim].unsqueeze(2) + self.pii_width_emb[d].view(1, 1, NUM_CLASSES, self.base.d_span)
            dot = (q_s * k_e).sum(dim=-1) * scale
            ps_p[:, :lim, d, :] = us[:, :lim] + ue[:, d : d + lim] + dot

        return word_h, ps_p, po_p, ps_n, po_n


def semi_crf_marginals_loss(
    psi_span: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
    spans_batch: Sequence[Sequence[tuple[int, int, int]]],
    latent_modes: Sequence[int] | None = None,
) -> torch.Tensor:
    """Dual-mode Semi-CRF NLL supporting observed gold segmentations and latent LOC/ORG mode."""
    bsz, max_m, max_span, num_classes = psi_span.shape
    gold_sp, gold_o = build_gold_segmentation_tensors(
        spans_batch, valid_lens, max_m=max_m, max_span=max_span, num_classes=num_classes, device=psi_span.device
    )
    psi_f = psi_span.float()
    po_f = psi_o.float()
    tr_f = trans.float()

    log_z = semi_crf_forward_logz(psi_f, po_f, tr_f, valid_lens)
    if latent_modes is None or all(m == 0 for m in latent_modes):
        g_start = psi_f.new_zeros((bsz, max_m, max_span, num_classes))
        for b, sp_l in enumerate(spans_batch):
            ml = int(valid_lens[b].item())
            for s, e, c in sp_l:
                d = e - s
                if 0 <= s <= e < ml and d < max_span and 0 <= c < num_classes:
                    g_start[b, s, d, c] = 1.0
        gold_sc = (psi_f * g_start).sum(dim=(1, 2, 3)) + (po_f * gold_o.float()).sum(dim=1)
        return (log_z - gold_sc).clamp(min=0.0).mean()

    # Latent clamped forward DP when non-PER classes may be unannotated (latent_mode > 0)
    clamped_span = psi_f.clone()
    clamped_o = po_f.clone()
    v_list = valid_lens.tolist()
    for b, sp_l in enumerate(spans_batch):
        ml = min(max_m, int(v_list[b]))
        lm = int(latent_modes[b]) if b < len(latent_modes) else 0
        if lm == 0:
            clamped_span[b, :ml].fill_(NEG_INF)
            clamped_o[b, :ml].fill_(NEG_INF)
            occ = [False] * ml
            for s, e, c in sp_l:
                d = e - s
                if 0 <= s <= e < ml and d < max_span:
                    clamped_span[b, s, d, c] = psi_f[b, s, d, c]
                    for t in range(s, e + 1):
                        occ[t] = True
            for t in range(ml):
                if not occ[t]:
                    clamped_o[b, t] = po_f[b, t]
        else:
            occ = [False] * ml
            for s, e, c in sp_l:
                d = e - s
                if 0 <= s <= e < ml and d < max_span:
                    clamped_span[b, s, d].fill_(NEG_INF)
                    clamped_span[b, s, d, c] = psi_f[b, s, d, c]
                    for t in range(s, e + 1):
                        occ[t] = True
            for t in range(ml):
                if occ[t]:
                    clamped_o[b, t] = NEG_INF
                else:
                    clamped_span[b, t, :, 0] = NEG_INF
                    if lm == 1:
                        clamped_span[b, t, :, 1:] = NEG_INF
    log_z_gold = semi_crf_forward_logz(clamped_span, clamped_o, tr_f, valid_lens)
    return (log_z - log_z_gold).clamp(min=0.0).mean()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FlashNER Semi-CRF distillation teacher.")
    parser.add_argument("--mode", choices=("single", "dual"), default="dual")
    parser.add_argument("--model-id", type=str, default="deepvk/RuModernBERT-base")
    parser.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train.jsonl")
    parser.add_argument("--tables-dir", type=Path, default=default_katana_tables_dir())
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional single-head checkpoint for dual init.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "checkpoints" / "teacher_dual.pt")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-enc", type=float, default=1.0e-5)
    parser.add_argument("--lr-head", type=float, default=1.2e-4)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    if not args.train_jsonl.exists():
        print(f"[teacher] Missing training JSONL: {args.train_jsonl}", file=sys.stderr)
        return 1

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        print("[teacher] Empty training dataset", file=sys.stderr)
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if args.mode == "single":
        model: nn.Module = TeacherSemiCRFModel(model_id=args.model_id)
    else:
        dual = DualHeadTeacherSemiCRF(model_id=args.model_id)
        if args.init_ckpt is not None and args.init_ckpt.exists():
            pl = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            dual.base.load_state_dict(pl.get("state_dict", pl), strict=False)
        dual.copy_ner_to_pii_head()
        model = dual

    model.to(device)
    enc_params = [p for n, p in model.named_parameters() if "encoder" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "encoder" not in n and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr_enc, "weight_decay": 0.01},
        {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, args.steps // 10), num_training_steps=args.steps)

    t0 = time.perf_counter()
    aux = KatanaAuxTables.from_tables_dir(args.tables_dir)
    model.train()
    for step in range(1, args.steps + 1):
        batch = random.choices(records, k=args.batch_size)
        texts = [str(r["text"]) for r in batch]
        toks_b = [scan_tokens_v020(tx, aux=aux) for tx in texts]
        ner_b = [align_char_spans_to_tokens(r.get("spans_ner", r.get("spans", ())), tk) for r, tk in zip(batch, toks_b)]
        pii_b = [align_char_spans_to_tokens(r.get("spans_pii", r.get("spans", ())), tk) for r, tk in zip(batch, toks_b)]
        inp, attn, wf, wl, lens = build_word_aligned_batch(tokenizer, texts, toks_b)
        vl = torch.tensor(lens, dtype=torch.int32, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if isinstance(model, DualHeadTeacherSemiCRF):
                _, ps_p, po_p, ps_n, po_n = model.forward_dual(inp.to(device), attn.to(device), wf.to(device), wl.to(device))
                loss_n = semi_crf_marginals_loss(ps_n, po_n, model.base.trans, vl, ner_b)
                loss_p = semi_crf_marginals_loss(ps_p, po_p, model.pii_trans, vl, pii_b)
                loss = 0.5 * (loss_n + loss_p)
            else:
                wh = model.encode_words(inp.to(device), attn.to(device), wf.to(device), wl.to(device))
                ps, po = model.score_spans(wh)
                loss = semi_crf_marginals_loss(ps, po, model.trans, vl, ner_b)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps:
            print(f"[teacher step {step}/{args.steps}] loss={float(loss.item()):.4f} elapsed={time.perf_counter() - t0:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_id": args.model_id,
            "mode": args.mode,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        args.out,
    )
    print(f"[teacher] Saved checkpoint -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
