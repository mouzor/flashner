"""Exact vectorized O(M * W * C) Semi-Markov CRF DP, marginals, and Viterbi stitching."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

NEG_INF = -1.0e4


def build_gold_segmentation_tensors(
    spans_batch: Sequence[Sequence[tuple[int, int, int]]],
    valid_lens: Sequence[int] | torch.Tensor,
    max_m: int,
    max_span: int = 20,
    num_classes: int = 3,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert chunk-local entity spans [(s, e, cls), ...] into end-indexed masks.

    Returns (gold_span_mask [B, M, W, C], gold_o_mask [B, M]) where the remaining tokens
    not covered by entity spans are explicitly marked as Outside (O).
    """
    bsz = len(spans_batch)
    v_list = valid_lens.tolist() if isinstance(valid_lens, torch.Tensor) else [int(x) for x in valid_lens]
    gold_span_mask = torch.zeros((bsz, max_m, max_span, num_classes), dtype=torch.bool, device=device)
    gold_o_mask = torch.zeros((bsz, max_m), dtype=torch.bool, device=device)

    for b, sp_list in enumerate(spans_batch):
        m_len = min(max_m, int(v_list[b]))
        if m_len <= 0:
            continue
        occupied = [False] * m_len
        sorted_sp = sorted(sp_list, key=lambda x: (int(x[0]), int(x[1])))
        for s_raw, e_raw, cls_raw in sorted_sp:
            s_i, e_i, c_i = int(s_raw), int(e_raw), int(cls_raw)
            d = e_i - s_i
            if s_i < 0 or e_i >= m_len or d < 0 or d >= max_span or c_i < 0 or c_i >= num_classes:
                continue
            if any(occupied[s_i : e_i + 1]):
                continue
            for t in range(s_i, e_i + 1):
                occupied[t] = True
            gold_span_mask[b, e_i, d, c_i] = True
        for t in range(m_len):
            if not occupied[t]:
                gold_o_mask[b, t] = True

    return gold_span_mask, gold_o_mask


def _gather_end_indexed_spans(
    psi_span: torch.Tensor,
    max_span: int,
    valid_lens: torch.Tensor,
) -> torch.Tensor:
    """Repack start-indexed potentials [B, M, W, C] into end-indexed [B, M, W, C] at (b, e, d, c)."""
    bsz, max_m, w_dim, c_dim = psi_span.shape
    device = psi_span.device
    e_idx = torch.arange(max_m, device=device, dtype=torch.long).view(1, max_m, 1)
    d_idx = torch.arange(w_dim, device=device, dtype=torch.long).view(1, 1, w_dim)
    s_idx = e_idx - d_idx
    valid_width = (s_idx >= 0) & (e_idx < valid_lens.view(bsz, 1, 1))
    s_clamped = s_idx.clamp(min=0)
    b_idx = torch.arange(bsz, device=device, dtype=torch.long).view(bsz, 1, 1)
    gathered = psi_span[b_idx, s_clamped, d_idx]  # [B, M, W, C]
    return gathered.masked_fill(~valid_width.unsqueeze(-1), NEG_INF)


def _semi_crf_dp_forward(
    psi_end: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact forward Semi-Markov CRF DP in fp32.

    Returns (alpha [B, M+1, C+1], prev_by_start [B, M, C+1], log_z [B]).
    """
    bsz, max_m, max_span, num_classes = psi_end.shape
    num_states = num_classes + 1
    device = psi_end.device

    alpha_init = psi_end.new_full((bsz, num_states), NEG_INF)
    alpha_init[:, num_classes] = 0.0
    alpha_steps = [alpha_init]
    prev_steps: list[torch.Tensor] = []

    e_grid = torch.arange(max_m, device=device, dtype=torch.long)
    d_grid = torch.arange(max_span, device=device, dtype=torch.long)
    trans_b = trans.float().unsqueeze(0)
    psi_o_f = psi_o.float()
    psi_end_f = psi_end.float()

    for e in range(max_m):
        alpha_e = alpha_steps[-1]  # [B, C+1]
        prev_e = torch.logsumexp(alpha_e.unsqueeze(2) + trans_b, dim=1)  # [B, C+1]
        prev_steps.append(prev_e)

        next_o = psi_o_f[:, e] + prev_e[:, num_classes]
        w_lim = min(max_span, e + 1)
        prev_stack = torch.stack(
            [prev_steps[e - d][:, :num_classes] for d in range(w_lim)], dim=1
        )  # [B, w_lim, C]
        cand_spans = prev_stack + psi_end_f[:, e, :w_lim, :]
        next_c = torch.logsumexp(cand_spans, dim=1)  # [B, C]
        next_alpha = torch.cat([next_c, next_o.unsqueeze(1)], dim=1)

        active = (e_grid[e] < valid_lens).unsqueeze(1)
        alpha_steps.append(torch.where(active, next_alpha, alpha_e))

    alpha_all = torch.stack(alpha_steps, dim=1)  # [B, M+1, C+1]
    prev_all = torch.stack(prev_steps, dim=1) if prev_steps else psi_end.new_zeros((bsz, 0, num_states))
    log_z = torch.logsumexp(alpha_all[torch.arange(bsz, device=device), valid_lens.long()], dim=1)
    return alpha_all, prev_all, log_z


def semi_crf_forward_logz(
    psi_span: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
) -> torch.Tensor:
    """Compute exact Semi-Markov CRF partition log-Z [B] in fp32."""
    psi_end = _gather_end_indexed_spans(psi_span, psi_span.shape[2], valid_lens)
    _, _, log_z = _semi_crf_dp_forward(psi_end, psi_o, trans, valid_lens)
    return log_z


def semi_crf_log_marginals(
    psi_span: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact start-indexed entity span log-marginals via forward-backward DP.

    Returns (log_z [B], log_m_span [B, M, W, C], log_m_o [B, M]).
    """
    bsz, max_m, max_span, num_classes = psi_span.shape
    num_states = num_classes + 1
    device = psi_span.device

    psi_end = _gather_end_indexed_spans(psi_span, max_span, valid_lens).float()
    psi_o_f = psi_o.float()
    trans_f = trans.float()

    alpha_all, prev_all, log_z = _semi_crf_dp_forward(psi_end, psi_o_f, trans_f, valid_lens)

    # Backward DP: beta[t, prev_state] = logsumexp suffix score after boundary t with incoming state prev_state
    beta_steps: list[torch.Tensor] = [psi_end.new_zeros((bsz, num_states)) for _ in range(max_m + 1)]
    valid_l = valid_lens.long()
    trans_b = trans_f.unsqueeze(0)

    for s in range(max_m - 1, -1, -1):
        w_lim = min(max_span, max_m - s)
        # Future states starting at s:
        # - O at position s transitions to beta[s+1]
        in_o = psi_o_f[:, s] + torch.logsumexp(trans_b[:, :, num_classes] + beta_steps[s + 1][:, num_classes : num_classes + 1], dim=1) if False else None
        # Exact suffix score given starting state c at boundary s
        beta_o_next = beta_steps[s + 1][:, num_classes] + psi_o_f[:, s]  # [B]
        c_terms = []
        for d in range(w_lim):
            e = s + d
            e_valid = (e < valid_l).unsqueeze(1)
            term_d = psi_end[:, e, d, :] + beta_steps[e + 1][:, :num_classes]  # [B, C]
            c_terms.append(term_d.masked_fill(~e_valid, NEG_INF))
        beta_c_next = torch.logsumexp(torch.stack(c_terms, dim=1), dim=1)  # [B, C]
        out_next = torch.cat([beta_c_next, beta_o_next.unsqueeze(1)], dim=1)  # [B, C+1]

        beta_s = torch.logsumexp(trans_b + out_next.unsqueeze(1), dim=2)  # [B, C+1]
        past_end = (s >= valid_l).unsqueeze(1)
        at_end = (s == valid_l).unsqueeze(1)
        cur_zero = psi_end.new_zeros((bsz, num_states))
        beta_steps[s] = torch.where(past_end, cur_zero, torch.where(at_end, cur_zero, beta_s))

    beta_all = torch.stack(beta_steps, dim=1)  # [B, M+1, C+1]

    # Marginals at start-indexed (b, s, d, c):
    # log_m_span[b, s, d, c] = prev_all[b, s, c] + psi_span[b, s, d, c] + beta_all[b, s+d+1, c] - log_z[b]
    b_idx = torch.arange(bsz, device=device, dtype=torch.long).view(bsz, 1, 1)
    s_grid = torch.arange(max_m, device=device, dtype=torch.long).view(1, max_m, 1)
    d_grid = torch.arange(max_span, device=device, dtype=torch.long).view(1, 1, max_span)
    e_idx = s_grid + d_grid
    in_bounds = e_idx < valid_l.view(bsz, 1, 1)
    end_t = (e_idx + 1).clamp(max=max_m)

    prev_c = prev_all[:, :, :num_classes].unsqueeze(2)  # [B, M, 1, C]
    beta_end = beta_all[b_idx, end_t, :num_classes]      # [B, M, W, C]
    log_m_span = prev_c + psi_span.float() + beta_end - log_z.view(bsz, 1, 1, 1)
    log_m_span = log_m_span.masked_fill(~in_bounds.unsqueeze(-1), NEG_INF)

    tok_valid = torch.arange(max_m, device=device, dtype=torch.long).view(1, max_m) < valid_l.view(bsz, 1)
    log_m_o = prev_all[:, :, num_classes] + psi_o_f + beta_all[:, 1 : max_m + 1, num_classes] - log_z.view(bsz, 1)
    log_m_o = log_m_o.masked_fill(~tok_valid, NEG_INF)
    return log_z, log_m_span, log_m_o


def semi_crf_gold_loss(
    psi_span: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
    gold_span_mask: torch.Tensor,
    gold_o_mask: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    spans_list: Sequence[Sequence[tuple[int, int, int]]] | None = None,
) -> torch.Tensor:
    """Compute exact Semi-Markov CRF negative log-likelihood per sample (weighted mean)."""
    bsz, max_m, max_span, num_classes = psi_span.shape
    device = psi_span.device
    psi_end = _gather_end_indexed_spans(psi_span, max_span, valid_lens).float()
    psi_o_f = psi_o.float()
    trans_f = trans.float()

    _, _, log_z = _semi_crf_dp_forward(psi_end, psi_o_f, trans_f, valid_lens)

    emission_span = (psi_end * gold_span_mask.to(dtype=torch.float32)).sum(dim=(1, 2, 3))
    emission_o = (psi_o_f * gold_o_mask.to(dtype=torch.float32)).sum(dim=1)

    trans_score = torch.zeros((bsz,), dtype=torch.float32, device=device)
    v_list = valid_lens.tolist()
    if spans_list is not None:
        for b in range(bsz):
            m_len = int(v_list[b])
            if m_len <= 0:
                continue
            segs = sorted(
                [(int(s), int(e), int(c)) for s, e, c in spans_list[b] if 0 <= int(s) <= int(e) < m_len and (int(e) - int(s)) < max_span]
            )
            prev_c = num_classes
            cur_t = 0
            acc = 0.0
            for s_i, e_i, c_i in segs:
                if s_i < cur_t:
                    continue
                while cur_t < s_i:
                    acc += float(trans_f[prev_c, num_classes].item())
                    prev_c = num_classes
                    cur_t += 1
                acc += float(trans_f[prev_c, c_i].item())
                prev_c = c_i
                cur_t = e_i + 1
            while cur_t < m_len:
                acc += float(trans_f[prev_c, num_classes].item())
                prev_c = num_classes
                cur_t += 1
            trans_score[b] = acc
    else:
        # Derive exact transitions from gold masks when spans_list is omitted
        for b in range(bsz):
            m_len = int(v_list[b])
            if m_len <= 0:
                continue
            prev_c = num_classes
            t = 0
            while t < m_len:
                if bool(gold_o_mask[b, t].item()):
                    trans_score[b] = trans_score[b] + trans_f[prev_c, num_classes]
                    prev_c = num_classes
                    t += 1
                else:
                    matched = False
                    for d in range(min(max_span, m_len - t)):
                        row = gold_span_mask[b, t + d, d]
                        if bool(row.any().item()):
                            c_i = int(row.long().argmax().item())
                            trans_score[b] = trans_score[b] + trans_f[prev_c, c_i]
                            prev_c = c_i
                            t = t + d + 1
                            matched = True
                            break
                    if not matched:
                        trans_score[b] = trans_score[b] + trans_f[prev_c, num_classes]
                        prev_c = num_classes
                        t += 1

    nll = (log_z - (emission_span + emission_o + trans_score)).clamp(min=0.0)
    if sample_weights is not None:
        w = sample_weights.float()
        return (nll * w).sum() / w.sum().clamp(min=1e-6)
    return nll.mean()


def teacher_marginal_kl_loss(
    student_log_m: torch.Tensor,
    teacher_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse/dense marginal cross-entropy / KL between teacher span probs and student log-marginals."""
    s_lm = student_log_m.float().clamp(min=-30.0)
    t_p = teacher_probs.float().clamp(min=0.0)
    mask = valid_mask.float()
    loss_el = -(t_p * s_lm) * mask
    per_sample = loss_el.sum(dim=(1, 2, 3))
    if sample_weights is not None:
        w = sample_weights.float()
        return (per_sample * w).sum() / w.sum().clamp(min=1e-6)
    return per_sample.mean()


def viterbi_decode_chunk(
    psi_span: np.ndarray,
    psi_o: np.ndarray,
    trans: np.ndarray,
    valid_len: int,
    active_classes: Sequence[int] | None = None,
) -> list[tuple[int, int, int, float]]:
    """Exact CPU O(M * W * C) Viterbi decoder for a single chunk [M, W, C].

    Returns sorted list of (start_tok, end_tok, class_id, calibrated_prob).
    """
    m = int(valid_len)
    if m <= 0:
        return []
    max_span, num_classes = psi_span.shape[1], psi_span.shape[2]
    num_states = num_classes + 1
    active = set(range(num_classes)) if active_classes is None else {int(c) for c in active_classes}

    alpha = np.full((m + 1, num_states), -1.0e30, dtype=np.float32)
    alpha[0, num_classes] = 0.0
    prev_score = np.full((m, num_states), -1.0e30, dtype=np.float32)
    prev_arg = np.full((m, num_states), num_classes, dtype=np.int32)
    back_s = np.zeros((m + 1, num_states), dtype=np.int32)
    back_c = np.full((m + 1, num_states), num_classes, dtype=np.int32)

    psi_o_prefix = np.zeros((m + 1,), dtype=np.float32)
    psi_o_prefix[1:] = np.cumsum(psi_o[:m], dtype=np.float32)

    for e in range(m):
        t = e + 1
        for c in range(num_states):
            if c < num_classes and c not in active:
                continue
            best_v = -1.0e30
            best_p = num_classes
            for cp in range(num_states):
                if cp < num_classes and cp not in active:
                    continue
                v = float(alpha[e, cp]) + float(trans[cp, c])
                if v > best_v:
                    best_v = v
                    best_p = cp
            prev_score[e, c] = best_v
            prev_arg[e, c] = best_p

        alpha[t, num_classes] = float(psi_o[e]) + float(prev_score[e, num_classes])
        back_s[t, num_classes] = e
        back_c[t, num_classes] = int(prev_arg[e, num_classes])

        w_lim = min(max_span, e + 1)
        for c in sorted(active):
            best_v = -1.0e30
            best_s = e
            best_p = num_classes
            for d in range(w_lim):
                s = e - d
                v = float(prev_score[s, c]) + float(psi_span[s, d, c])
                if v > best_v:
                    best_v = v
                    best_s = s
                    best_p = int(prev_arg[s, c])
            alpha[t, c] = best_v
            back_s[t, c] = best_s
            back_c[t, c] = best_p

    cur_c = num_classes
    best_final = float(alpha[m, num_classes])
    for c in sorted(active):
        val = float(alpha[m, c])
        if val > best_final or (c == 0 and len(active) == num_classes and val >= best_final):
            best_final = val
            cur_c = c

    t_oo = float(trans[num_classes, num_classes])
    spans: list[tuple[int, int, int, float]] = []
    cur_t = m
    while cur_t > 0:
        s = int(back_s[cur_t, cur_c])
        prev_c = int(back_c[cur_t, cur_c])
        e = cur_t - 1
        if cur_c < num_classes:
            d = e - s
            span_sc = float(psi_span[s, d, cur_c]) + float(trans[prev_c, cur_c])
            out_sc = float(psi_o_prefix[e + 1] - psi_o_prefix[s]) + float(trans[prev_c, num_classes]) + float(d) * t_oo
            margin = max(-20.0, min(20.0, span_sc - out_sc))
            prob = 1.0 / (1.0 + float(np.exp(-margin)))
            spans.append((s, e, cur_c, prob))
        cur_t = s
        cur_c = prev_c
    spans.reverse()
    return spans


def viterbi_decode_batch_torch(
    psi_span: torch.Tensor,
    psi_o: torch.Tensor,
    trans: torch.Tensor,
    valid_lens: torch.Tensor,
    active_classes: Sequence[int] | None = None,
) -> list[list[tuple[int, int, int, float]]]:
    """Decode a batch of Semi-Markov CRF chunks cleanly on CPU."""
    ps = psi_span.detach().cpu().float().numpy()
    po = psi_o.detach().cpu().float().numpy()
    tr = trans.detach().cpu().float().numpy()
    vl = valid_lens.detach().cpu().tolist()
    return [viterbi_decode_chunk(ps[b], po[b], tr, int(vl[b]), active_classes=active_classes) for b in range(ps.shape[0])]


def stitch_document_chunks(
    chunk_spans: Sequence[Sequence[tuple[int, int, int, float]]],
    char_starts: np.ndarray,
    char_ends: np.ndarray,
    global_starts: Sequence[int] | np.ndarray,
    valid_lens: Sequence[int] | np.ndarray,
    labels: Sequence[str] = ("PER", "LOC", "ORG"),
    stride: int = 160,
    max_words: int = 192,
) -> list[dict[str, object]]:
    """Stitch overlapping chunk token spans into deduplicated document char-offset spans."""
    n_chunks = len(chunk_spans)
    best_by_tok: dict[tuple[int, int, int], tuple[int, int, int, float]] = {}
    overlap = max(0, max_words - stride)
    half_ov = overlap // 2

    for ci in range(n_chunks):
        vlen = int(valid_lens[ci])
        gs = int(global_starts[ci])
        if vlen <= 0:
            continue
        left_keep = 0 if ci == 0 else min(half_ov, vlen)
        right_keep = vlen if ci == n_chunks - 1 else max(0, vlen - half_ov)
        for s_i, e_i, c_i, prob in chunk_spans[ci]:
            if s_i < 0 or e_i >= vlen or s_i > e_i:
                continue
            mid = (s_i + e_i) // 2
            if mid < left_keep or mid >= right_keep:
                continue
            cs = int(char_starts[ci, s_i])
            ce = int(char_ends[ci, e_i])
            if ce <= cs:
                continue
            key = (cs, ce, int(c_i))
            prev = best_by_tok.get(key)
            if prev is None or prob > prev[3]:
                best_by_tok[key] = (cs, ce, int(c_i), float(prob))

    cands = sorted(best_by_tok.values(), key=lambda x: (-x[3], -(x[1] - x[0]), x[0]))
    accepted: list[tuple[int, int, int, float]] = []
    for cs, ce, c_i, prob in cands:
        if any(max(cs, ac_s) < min(ce, ac_e) for ac_s, ac_e, _, _ in accepted):
            continue
        accepted.append((cs, ce, c_i, prob))

    accepted.sort(key=lambda x: x[0])
    return [
        {"start": cs, "end": ce, "label": labels[c_i], "score": round(prob, 6)}
        for cs, ce, c_i, prob in accepted
    ]
