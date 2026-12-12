"""FlashDeltaSemiCRF architecture and ActiveRowAdam sparse-row optimizer."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FlashConfig
from .quant_algebra import HadamardQuantLinear, fake_quant_emb_u4_zp8


def unit_rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Parameter-free RMS normalization along the last dimension."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)


def shift_channels(
    x: torch.Tensor,
    kernel_size: int = 3,
    dilation: int = 1,
    group_ch: int = 32,
) -> torch.Tensor:
    """Zero-parameter temporal channel shift along sequence dimension."""
    bsz, seq_len, dim = x.shape
    g = group_ch
    d = dilation
    if seq_len <= 0 or g <= 0:
        return x
    chunks: list[torch.Tensor] = []
    if kernel_size == 3:
        pad_l = x.new_zeros((bsz, min(d, seq_len), g))
        g0 = torch.cat([pad_l, x[:, : max(0, seq_len - d), :g]], dim=1) if seq_len > d else x.new_zeros((bsz, seq_len, g))
        pad_r = x.new_zeros((bsz, min(d, seq_len), g))
        g1 = torch.cat([x[:, d:, g : 2 * g], pad_r], dim=1) if seq_len > d else x.new_zeros((bsz, seq_len, g))
        chunks = [g0, g1, x[:, :, 2 * g :]]
    else:
        d2 = 2 * d
        g0 = torch.cat([x.new_zeros((bsz, min(d2, seq_len), g)), x[:, : max(0, seq_len - d2), :g]], dim=1) if seq_len > d2 else x.new_zeros((bsz, seq_len, g))
        g1 = torch.cat([x.new_zeros((bsz, min(d, seq_len), g)), x[:, : max(0, seq_len - d), g : 2 * g]], dim=1) if seq_len > d else x.new_zeros((bsz, seq_len, g))
        g2 = torch.cat([x[:, d:, 2 * g : 3 * g], x.new_zeros((bsz, min(d, seq_len), g))], dim=1) if seq_len > d else x.new_zeros((bsz, seq_len, g))
        g3 = torch.cat([x[:, d2:, 3 * g : 4 * g], x.new_zeros((bsz, min(d2, seq_len), g))], dim=1) if seq_len > d2 else x.new_zeros((bsz, seq_len, g))
        chunks = [g0, g1, g2, g3, x[:, :, 4 * g :]]
    return torch.cat(chunks, dim=-1)


class DecomposedOrtho12Stem(nn.Module):
    """Collision-free PtrHash lexical + hashed char n-gram + ortho12 + H-Net morph stem."""

    def __init__(self, cfg: FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lex_emb = nn.Embedding(cfg.mphf_slots, cfg.d_lex)
        self.ngram_emb = nn.Embedding(cfg.ngram_vocab_size, cfg.d_ngram)
        self.ngram_slot_w = nn.Parameter(torch.ones(cfg.num_ngrams, cfg.d_ngram) / math.sqrt(float(cfg.num_ngrams)))
        self.ortho_emb = nn.Embedding(cfg.ortho_vocab_size, cfg.d_ortho)

        self.morph_dw = nn.Conv1d(cfg.d_ngram, cfg.d_ngram, kernel_size=3, padding=1, groups=cfg.d_ngram)
        self.hnet_gate = nn.Linear(cfg.d_ngram + 1, 1)
        self.stem_proj = HadamardQuantLinear(
            cfg.d_lex + cfg.d_ngram + cfg.d_ortho + cfg.d_ngram,
            cfg.d_model,
            bias=True,
            fwht_block_size=256,
            quant_mode=cfg.quant_mode,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.lex_emb.weight, std=0.04)
        nn.init.normal_(self.ngram_emb.weight, std=0.04)
        with torch.no_grad():
            self.ngram_emb.weight[0].zero_()
        nn.init.normal_(self.ortho_emb.weight, std=0.05)

    def forward(
        self,
        lex_slots: torch.Tensor,
        in_vocab: torch.Tensor,
        ngram_ids: torch.Tensor,
        ortho_ids: torch.Tensor,
        lex_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (stem_out [B, M, d_model], scout_in [B, M, d_scout])."""
        e_lex = self.lex_emb(lex_slots.clamp(min=0, max=self.cfg.mphf_slots - 1))
        if self.cfg.lex_bits == 4 and self.cfg.quant_mode != "fp32":
            e_lex = fake_quant_emb_u4_zp8(e_lex)
        inv = in_vocab.to(dtype=e_lex.dtype).unsqueeze(-1)
        e_lex = e_lex * inv
        if self.training and lex_dropout > 0.0:
            keep = (torch.rand_like(inv) >= lex_dropout).to(dtype=e_lex.dtype)
            e_lex = e_lex * keep
            inv_gate = inv * keep
        else:
            inv_gate = inv

        ng_idx = ngram_ids.clamp(min=0, max=self.cfg.ngram_vocab_size - 1)
        e_ng = self.ngram_emb(ng_idx)  # [B, M, 12, d_ngram]
        ng_nonzero = (ng_idx > 0).to(dtype=e_ng.dtype).unsqueeze(-1)
        e_ng = (e_ng * ng_nonzero * self.ngram_slot_w.view(1, 1, self.cfg.num_ngrams, self.cfg.d_ngram)).sum(dim=2)

        e_ortho = self.ortho_emb(ortho_ids.clamp(min=0, max=self.cfg.ortho_vocab_size - 1))

        # Depthwise k=3 conv over (e_ng + e_ortho)
        morph_in = (e_ng + e_ortho).transpose(1, 2)  # [B, d_ngram, M]
        e_morph = F.relu(self.morph_dw(morph_in).transpose(1, 2))

        gate_in = torch.cat([e_morph, inv_gate], dim=-1)
        gamma = torch.sigmoid(self.hnet_gate(gate_in).clamp(-30.0, 30.0))
        e_tok = (1.0 - gamma) * e_lex + gamma * e_morph

        stem_cat = unit_rms(torch.cat([e_tok, e_morph, e_ortho, e_ng], dim=-1))
        stem_out = self.stem_proj(stem_cat)
        scout_in = e_tok + e_ortho
        return stem_out, scout_in


class EmbeddedMicroScout(nn.Module):
    """Lightweight chunk-level early-exit binary/entity classifier on stem representations."""

    def __init__(self, d_in: int = 64, quant_mode: str = "int8_vnni") -> None:
        super().__init__()
        self.fc1 = HadamardQuantLinear(d_in, d_in, bias=True, fwht_block_size=64, quant_mode=quant_mode)
        self.fc2 = HadamardQuantLinear(d_in, d_in, bias=True, fwht_block_size=64, quant_mode=quant_mode)
        self.head = nn.Linear(d_in * 2, 1)

    def forward(self, scout_in: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        x1_in = shift_channels(unit_rms(scout_in), kernel_size=5, dilation=1, group_ch=8)
        s1 = F.relu(self.fc1(x1_in))
        x2_in = shift_channels(unit_rms(s1), kernel_size=5, dilation=2, group_ch=8)
        s2 = s1 + F.relu(self.fc2(x2_in))

        if valid_lens is not None:
            bsz, seq_len, _ = s2.shape
            mask = torch.arange(seq_len, device=s2.device).unsqueeze(0) < valid_lens.view(bsz, 1)
            m_f = mask.unsqueeze(-1).to(dtype=s2.dtype)
            mean_p = (s2 * m_f).sum(dim=1) / valid_lens.view(bsz, 1).to(dtype=s2.dtype).clamp(min=1.0)
            max_p = s2.masked_fill(~mask.unsqueeze(-1), -1.0e9).amax(dim=1)
        else:
            mean_p = s2.mean(dim=1)
            max_p = s2.amax(dim=1)
        return self.head(torch.cat([mean_p, max_p], dim=-1)).squeeze(-1)


class WindowedRoPEAttention(nn.Module):
    """Pre-shifted windowed local self-attention with RoPE and SpinQuant-compatible projections."""

    def __init__(self, cfg: FlashConfig, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.window_radius = cfg.window_radius
        self.rope_theta = cfg.rope_theta
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.attn_qkv = HadamardQuantLinear(cfg.d_model, cfg.d_model * 3, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)
        self.attn_out = HadamardQuantLinear(cfg.d_model, cfg.d_model, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)

        half_d = cfg.d_head // 2
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, half_d, dtype=torch.float32) * 2.0 / float(cfg.d_head)))
        pos = torch.arange(max(cfg.max_chunk_tokens, 256), dtype=torch.float32).unsqueeze(1)
        angles = pos * inv_freq.unsqueeze(0)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def _apply_rope(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        bsz, n_h, seq_len, d_h = x.shape
        cos = self.rope_cos[:seq_len].to(device=x.device, dtype=x.dtype).view(1, 1, seq_len, d_h // 2)
        sin = self.rope_sin[:seq_len].to(device=x.device, dtype=x.dtype).view(1, 1, seq_len, d_h // 2)
        x_pair = x.view(bsz, n_h, seq_len, d_h // 2, 2)
        ev, od = x_pair[..., 0], x_pair[..., 1]
        out_ev = (ev * cos - od * sin) * scale
        out_od = (ev * sin + od * cos) * scale
        return torch.stack([out_ev, out_od], dim=-1).reshape(bsz, n_h, seq_len, d_h)

    def forward(self, x: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h_in = shift_channels(unit_rms(x), kernel_size=self.kernel_size, dilation=self.dilation, group_ch=32)
        qkv = self.attn_qkv(h_in)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scale = 1.0 / math.sqrt(float(self.d_head))
        q = self._apply_rope(q, scale=scale)
        k = self._apply_rope(k, scale=1.0)

        scores = torch.matmul(q, k.transpose(-1, -2))  # [B, H, M, M]
        pos = torch.arange(seq_len, device=x.device)
        win_mask = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs() <= self.window_radius
        if valid_lens is not None:
            v_mask = pos.unsqueeze(0) < valid_lens.view(bsz, 1)
            full_mask = win_mask.view(1, 1, seq_len, seq_len) & v_mask.view(bsz, 1, 1, seq_len)
        else:
            full_mask = win_mask.view(1, 1, seq_len, seq_len)

        attn = torch.softmax(scores.float().masked_fill(~full_mask, -1.0e9), dim=-1).to(dtype=x.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.attn_out(unit_rms(ctx))


def _bi_delta_dir(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    reverse: bool = False,
) -> torch.Tensor:
    """Single-direction gated delta recurrence matching native engine scan."""
    bsz, n_h, seq_len, dk = q_hat.shape
    dv = v.shape[-1]
    state = q_hat.new_zeros((bsz, n_h, dv, dk), dtype=torch.float32)
    outputs = [None] * seq_len
    indices = range(seq_len - 1, -1, -1) if reverse else range(seq_len)

    qf, kf, vf = q_hat.float(), k_hat.float(), v.float()
    af, bf = alpha.float(), beta.float()
    for t in indices:
        qt = qf[:, :, t, :]      # [B, H, dk]
        kt = kf[:, :, t, :]      # [B, H, dk]
        vt = vf[:, :, t, :]      # [B, H, dv]
        at = af[:, :, t].unsqueeze(-1)  # [B, H, 1]
        bt = bf[:, :, t].unsqueeze(-1)  # [B, H, 1]
        sk = torch.einsum("bhvk,bhk->bhv", state, kt)
        wv = bt * (vt - at * sk)
        state = at.unsqueeze(-1) * state + wv.unsqueeze(-1) * kt.unsqueeze(-2)
        ot = torch.einsum("bhvk,bhk->bhv", state, qt)
        outputs[t] = ot
    return torch.stack(outputs, dim=2).to(dtype=v.dtype)  # [B, H, M, dv]


class BiGatedDeltaNet(nn.Module):
    """Bidirectional Gated-DeltaNet with L1-friendly state S in R^{32x32}."""

    def __init__(self, cfg: FlashConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_delta_heads
        self.dk = cfg.d_delta_k
        self.dv = cfg.d_delta_v
        self.in_proj = HadamardQuantLinear(
            cfg.d_model,
            self.n_heads * (2 * self.dk + self.dv) + self.n_heads * 4,
            bias=True,
            fwht_block_size=256,
            quant_mode=cfg.quant_mode,
        )
        self.out_proj = HadamardQuantLinear(
            self.n_heads * self.dv,
            cfg.d_model,
            bias=True,
            fwht_block_size=128 if (self.n_heads * self.dv) % 256 != 0 else 256,
            quant_mode=cfg.quant_mode,
        )
        # Engine expects 64-element FWHT when K=128 (since 128 % 256 != 0)
        self.out_proj.fwht_block_size = 256 if (self.n_heads * self.dv) % 256 == 0 else 64

    def forward(self, x: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        proj = self.in_proj(unit_rms(x))
        q_dim = self.n_heads * self.dk
        k_dim = self.n_heads * self.dk
        v_dim = self.n_heads * self.dv
        q_raw, k_raw, v_raw, gates = torch.split(proj, [q_dim, k_dim, v_dim, self.n_heads * 4], dim=-1)

        q = q_raw.view(bsz, seq_len, self.n_heads, self.dk).transpose(1, 2)
        k = k_raw.view(bsz, seq_len, self.n_heads, self.dk).transpose(1, 2)
        v = v_raw.view(bsz, seq_len, self.n_heads, self.dv).transpose(1, 2)

        q_hat = q * torch.rsqrt(q.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12).to(dtype=q.dtype)
        k_hat = k * torch.rsqrt(k.float().pow(2).sum(dim=-1, keepdim=True) + 1e-12).to(dtype=k.dtype)

        # Note layout [alpha_fwd (4), beta_fwd (4), alpha_bwd (4), beta_bwd (4)] across total gates [16]
        gates_t = gates.transpose(1, 2)  # [B, 16, M]
        a_fwd = torch.sigmoid(gates_t[:, 0:4, :].clamp(-30.0, 30.0))
        b_fwd = 2.0 * torch.sigmoid(gates_t[:, 4:8, :].clamp(-30.0, 30.0))
        a_bwd = torch.sigmoid(gates_t[:, 8:12, :].clamp(-30.0, 30.0))
        b_bwd = 2.0 * torch.sigmoid(gates_t[:, 12:16, :].clamp(-30.0, 30.0))

        if valid_lens is not None:
            mask = (torch.arange(seq_len, device=x.device).view(1, 1, seq_len) < valid_lens.view(bsz, 1, 1)).to(dtype=v.dtype)
            v = v * mask.unsqueeze(-1)

        o_sum = _bi_delta_dir(q_hat, k_hat, v, a_fwd, b_fwd, reverse=False) + _bi_delta_dir(
            q_hat, k_hat, v, a_bwd, b_bwd, reverse=True
        )
        o_cat = o_sum.transpose(1, 2).contiguous().view(bsz, seq_len, v_dim)
        return self.out_proj(unit_rms(o_cat))


class OutlierFreeFFN(nn.Module):
    """ReLU6 FFN with intermediate RMS norm and online FWHT projections."""

    def __init__(self, cfg: FlashConfig) -> None:
        super().__init__()
        self.up = HadamardQuantLinear(cfg.d_model, cfg.d_ff, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)
        self.down = HadamardQuantLinear(cfg.d_ff, cfg.d_model, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu6(self.up(unit_rms(x)))
        return self.down(unit_rms(h))


class FlashBackboneLayer(nn.Module):
    """Single backbone layer: WindowedRoPEAttention + optional BiGatedDeltaNet + OutlierFreeFFN."""

    def __init__(self, cfg: FlashConfig, layer_idx: int) -> None:
        super().__init__()
        k_sz = cfg.layer_kernels[layer_idx] if layer_idx < len(cfg.layer_kernels) else 3
        dil = cfg.layer_dilations[layer_idx] if layer_idx < len(cfg.layer_dilations) else 1
        self.attn = WindowedRoPEAttention(cfg, kernel_size=k_sz, dilation=dil)
        self.has_delta = layer_idx in cfg.delta_layers
        self.delta = BiGatedDeltaNet(cfg) if self.has_delta else None
        self.ffn = OutlierFreeFFN(cfg)

    def forward(self, x: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(x, valid_lens=valid_lens)
        if self.delta is not None:
            x = x + self.delta(x, valid_lens=valid_lens)
        x = x + self.ffn(x)
        return x


class FlashDeltaSemiCRF(nn.Module):
    """Dual-Mode ('pii' and 'ner') Hybrid DeltaNet + Semi-Markov CRF NER engine."""

    def __init__(self, cfg: FlashConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = DecomposedOrtho12Stem(cfg)

        self.scout = EmbeddedMicroScout(d_in=cfg.d_scout, quant_mode=cfg.quant_mode)
        self.layers = nn.ModuleList([FlashBackboneLayer(cfg, i) for i in range(cfg.n_layers)])

        # Factorized CRF projection padded to 16-col VNNI alignment (368 at W=20, 384 at W=28, 400 at W=32)
        crf_out_padded = cfg.crf_out_padded
        self.crf_proj = HadamardQuantLinear(cfg.d_model, crf_out_padded, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)
        self.width_emb = nn.Parameter(torch.zeros(cfg.max_span, cfg.num_labels, cfg.d_span))
        self.crf_trans = nn.Parameter(torch.zeros(cfg.num_labels + 1, cfg.num_labels + 1))

        self.crf_ner_proj = HadamardQuantLinear(cfg.d_model, crf_out_padded, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode)
        self.ner_width_emb = nn.Parameter(torch.zeros(cfg.max_span, cfg.num_labels, cfg.d_span))
        self.ner_crf_trans = nn.Parameter(torch.zeros(cfg.num_labels + 1, cfg.num_labels + 1))

        with torch.no_grad():
            nn.init.normal_(self.width_emb, std=0.02)
            nn.init.normal_(self.ner_width_emb, std=0.02)
            for tr in (self.crf_trans, self.ner_crf_trans):
                tr.zero_()
                tr[:-1, :-1].fill_(-0.5)
                tr.diagonal().fill_(0.0)

    @property
    def lex_emb(self) -> nn.Embedding:
        return self.stem.lex_emb

    @property
    def ngram_emb(self) -> nn.Embedding:
        return self.stem.ngram_emb

    @property
    def ngram_slot_w(self) -> nn.Parameter:
        return self.stem.ngram_slot_w

    @property
    def ortho_emb(self) -> nn.Embedding:
        return self.stem.ortho_emb

    def set_quant_mode(self, mode: str) -> None:
        """Switch all HadamardQuantLinear layers between 'fp32', 'int8_vnni', and 'int4_tmac'."""
        self.cfg.quant_mode = mode
        for m in self.modules():
            if isinstance(m, HadamardQuantLinear):
                m.quant_mode = mode

    def load_lex_init(self, lex_weight: torch.Tensor, slot_vocab_idx: Sequence[int]) -> None:
        """Scatter pre-trained lexical vectors into MPHF slots."""
        with torch.no_grad():
            self.lex_emb.weight.zero_()
            for slot_i, vocab_i in enumerate(slot_vocab_idx):
                vi = int(vocab_i)
                if 0 <= vi < lex_weight.shape[0] and slot_i < self.lex_emb.weight.shape[0]:
                    self.lex_emb.weight[slot_i].copy_(lex_weight[vi, : self.cfg.d_lex].to(dtype=self.lex_emb.weight.dtype))

    def _score_crf_head(
        self,
        h_rms: torch.Tensor,
        proj_layer: HadamardQuantLinear,
        width_emb: nn.Parameter,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_rms.shape
        c_dim = self.cfg.num_labels
        w_dim = self.cfg.max_span
        ds = self.cfg.d_span
        hp = proj_layer(h_rms)  # [B, M, crf_out_padded]

        uw_off = 2 * c_dim + 1
        qs_off = uw_off + w_dim * c_dim
        ke_off = qs_off + c_dim * ds

        u_start = hp[:, :, 0:c_dim]
        u_end = hp[:, :, c_dim : 2 * c_dim]
        psi_o = hp[:, :, 2 * c_dim]
        u_width = hp[:, :, uw_off : uw_off + w_dim * c_dim].view(bsz, seq_len, w_dim, c_dim)
        qs = hp[:, :, qs_off : qs_off + c_dim * ds].view(bsz, seq_len, c_dim, ds)
        ke = hp[:, :, ke_off : ke_off + c_dim * ds].view(bsz, seq_len, c_dim, ds)

        scale_ds = 1.0 / math.sqrt(float(ds))
        psi_span = hp.new_zeros((bsz, seq_len, w_dim, c_dim))
        for d in range(w_dim):
            lim = seq_len - d
            if lim <= 0:
                break
            ke_w = ke[:, d : d + lim] + width_emb[d].view(1, 1, c_dim, ds)
            dot = (qs[:, :lim] * ke_w).sum(dim=-1) * scale_ds
            psi_span[:, :lim, d, :] = u_start[:, :lim] + u_end[:, d : d + lim] + u_width[:, :lim, d, :] + dot
        return psi_span, psi_o

    def forward(
        self,
        lex_slots: torch.Tensor,
        in_vocab: torch.Tensor,
        ngram_ids: torch.Tensor,
        ortho_ids: torch.Tensor,
        valid_lens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        drop = self.cfg.lex_dropout if self.training else 0.0
        x, scout_in = self.stem(lex_slots, in_vocab, ngram_ids, ortho_ids, lex_dropout=drop)
        scout_logit = self.scout(scout_in, valid_lens=valid_lens)

        for layer in self.layers:
            x = layer(x, valid_lens=valid_lens)

        h_rms = unit_rms(x)
        psi_span, psi_o = self._score_crf_head(h_rms, self.crf_proj, self.width_emb)
        psi_span_ner, psi_o_ner = self._score_crf_head(h_rms, self.crf_ner_proj, self.ner_width_emb)
        return {
            "psi_span": psi_span,
            "psi_o": psi_o,
            "psi_span_ner": psi_span_ner,
            "psi_o_ner": psi_o_ner,
            "scout_logit": scout_logit,
            "hidden": h_rms,
        }


class ActiveRowAdam:
    """Active-row-only Adam updater for dense lexical parameter blocks without inactive-step decay."""

    def __init__(
        self,
        groups: list[tuple[torch.nn.Parameter, float]],
        betas: tuple[float, float] = (0.90, 0.98),
        eps: float = 1e-8,
        max_row_grad_norm: float = 1.0,
    ) -> None:
        self.groups = groups
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.max_row_grad_norm = max_row_grad_norm
        self.state: list[dict[str, torch.Tensor]] = [
            {
                "exp_avg": torch.zeros_like(p.data, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(p.data, dtype=torch.float32),
                "row_steps": torch.zeros((p.shape[0],), dtype=torch.long, device=p.device),
            }
            for p, _ in groups
        ]

    def zero_grad(self) -> None:
        for p, _ in self.groups:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_mult: float = 1.0) -> tuple[int, int]:
        act_counts: list[int] = []
        for (p, base_lr), st in zip(self.groups, self.state):
            if p.grad is None:
                act_counts.append(0)
                continue
            g = p.grad.detach().float()
            active = g.abs().amax(dim=-1) > 1e-12
            n_act = int(active.sum().item())
            act_counts.append(n_act)
            if n_act == 0:
                continue

            g_act = g[active]
            row_gn = g_act.norm(dim=-1, keepdim=True)
            g_act = g_act * (self.max_row_grad_norm / row_gn.clamp(min=self.max_row_grad_norm))

            t = st["row_steps"][active] + 1
            st["row_steps"][active] = t

            m_act = self.beta1 * st["exp_avg"][active] + (1.0 - self.beta1) * g_act
            v_act = self.beta2 * st["exp_avg_sq"][active] + (1.0 - self.beta2) * (g_act * g_act)
            st["exp_avg"][active] = m_act
            st["exp_avg_sq"][active] = v_act

            tf = t.float().unsqueeze(-1)
            bc1 = 1.0 - torch.pow(self.beta1, tf)
            bc2 = 1.0 - torch.pow(self.beta2, tf)
            step_dir = (m_act / bc1) / ((v_act / bc2).sqrt() + self.eps)
            p.data[active] -= (base_lr * lr_mult) * step_dir.to(p.data.dtype)

        return (act_counts[0] if len(act_counts) > 0 else 0, act_counts[1] if len(act_counts) > 1 else 0)
