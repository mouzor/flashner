"""FlashNER v0.2.0 (`Katana`) neural architecture: Bent-FWHT linear layers, stem, scout, backbone, and Semi-CRF."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling import shift_channels, unit_rms
from .quant_algebra import (
    clear_hadamard_cache,
    fake_quant_emb_u4_zp8,
    fake_quant_emb_u8_zp128,
    fwht_blocks,
)

# ---------------------------------------------------------------------------
# 1. Bent Pre-Sign & Quantization-Aware Hadamard Linear
# ---------------------------------------------------------------------------
_BENT_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def clear_v020_gpu_caches() -> None:
    """Release cached Hadamard and Bent pre-sign tensors and cuBLAS workspaces."""
    _BENT_CACHE.clear()
    clear_hadamard_cache()
    if torch.cuda.is_available() and hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()


def get_bent_sign(dim: int, block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached Maiorana-McFarland bent pre-sign vector of length `dim` for `block_size`."""
    key = (dim, block_size, str(device), dtype)
    t = _BENT_CACHE.get(key)
    if t is None:
        n_bits = int(round(math.log2(block_size)))
        assert (1 << n_bits) == block_size and (n_bits % 2 == 0), f"Invalid bent block_size={block_size}"
        k = torch.arange(block_size, dtype=torch.int64)
        f = torch.zeros_like(k)
        for j in range(0, n_bits, 2):
            f = f ^ (((k >> j) & 1) & ((k >> (j + 1)) & 1))
        sb = (1.0 - 2.0 * f.float()).repeat(dim // block_size).to(device=device, dtype=dtype)
        _BENT_CACHE[key] = sb
        t = sb
    return t


class V020QuantLinear(nn.Module):
    """Quantization-aware linear layer with optional Maiorana-McFarland bent pre-sign and FWHT rotation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        fwht_block_size: int | None = None,
        bent_block_size: int = 0,
        quant_mode: str = "int8_vnni",
        dynamic_act_scale: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        if fwht_block_size is None:
            fwht_block_size = 256 if in_features % 256 == 0 else (64 if in_features % 64 == 0 else 1)
        self.fwht_block_size = fwht_block_size
        self.bent_block_size = bent_block_size
        self.quant_mode = quant_mode
        self.dynamic_act_scale = dynamic_act_scale
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.register_buffer("act_scale", torch.tensor(0.0, dtype=torch.float32))
        self.custom_pre_sign: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(max(1, fan_in))
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        w_in = self.weight
        if self.custom_pre_sign is not None:
            sb = self.custom_pre_sign.to(device=x.device, dtype=x.dtype)
            x_in = x_in * sb
            w_in = w_in * sb.to(dtype=w_in.dtype)
        elif self.bent_block_size > 1:
            sb = get_bent_sign(self.in_features, self.bent_block_size, x.device, x.dtype)
            x_in = x_in * sb
            w_in = w_in * sb.to(dtype=w_in.dtype)

        x_rot = fwht_blocks(x_in, self.fwht_block_size) if self.fwht_block_size > 1 else x_in
        w_rot = fwht_blocks(w_in, self.fwht_block_size) if self.fwht_block_size > 1 else w_in

        if self.quant_mode == "fp32":
            return F.linear(x_rot, w_rot, self.bias)

        x_f = x_rot.float()
        if (not self.dynamic_act_scale) and float(self.act_scale.detach().item()) > 0.0:
            sx = self.act_scale.float().clamp(min=1e-6)
        else:
            sx = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        qx = torch.clamp(torch.round(x_f / sx) + 128.0, 0.0, 255.0)
        x_q = (x_f + ((qx - 128.0) * sx - x_f).detach()).to(dtype=x.dtype)

        w_f = w_rot.float()
        if self.quant_mode == "int4_tmac":
            sw = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
            qw = torch.clamp(torch.round(w_f / sw), -8.0, 7.0)
        else:
            sw = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
            qw = torch.clamp(torch.round(w_f / sw), -127.0, 127.0)
        w_q = (w_f + (qw * sw - w_f).detach()).to(dtype=w_rot.dtype)
        return F.linear(x_q, w_q, self.bias)


# ---------------------------------------------------------------------------
# 2. v0.2.0 Config
# ---------------------------------------------------------------------------
@dataclass
class FlashV020Config:
    """Configuration for FlashNER v0.2.0 (`FlashV020SemiCRF`)."""

    d_model: int = 256
    n_layers: int = 8
    d_ff: int = 512
    n_heads: int = 4
    d_head: int = 64
    window_radius: int = 12
    rope_theta: float = 10000.0

    delta_layers: tuple[int, ...] = (1, 3, 5, 7)
    n_delta_heads: int = 4
    d_delta_k: int = 32
    d_delta_v: int = 32
    pre_write_delta: bool = True
    per_head_delta_rms: bool = True

    layer_kernels: tuple[int, ...] = (3, 3, 5, 3, 5, 3, 5, 3)
    layer_dilations: tuple[int, ...] = (1, 1, 1, 2, 1, 1, 2, 1)

    # Stem & Katana-Root lexicon
    stem_mode: str = "katana_v020"
    lex_bits: int = 8  # u8_zp128 row-quantized root stems
    mphf_slots: int = 131072
    mphf_buckets: int = 32768
    d_lex: int = 64
    ngram_vocab_size: int = 65536
    num_ngrams: int = 12
    d_ngram: int = 64
    ortho_vocab_size: int = 4096
    d_ortho: int = 64
    d_scout: int = 64

    # Affix rotor & H-Net v2 gate
    use_affix_rotor: bool = True
    num_affixes: int = 512
    hnet_v2_extra: int = 5  # exact, split, first_upper, all_upper, len_norm

    # Semi-CRF head (`a8_morph416` or `standard_nofold`)
    crf_mode: str = "a8_morph416"
    use_endpoint_simplex: bool = False  # default False: O(M) adjacent-pair prefix cohesion
    labels: tuple[str, ...] = ("PER", "LOC", "ORG")
    num_labels: int = 3
    max_span: int = 28
    d_span: int = 48

    max_chunk_tokens: int = 192
    stride_tokens: int = 160
    gate_threshold: float = -4.5
    ner_gate_threshold: float = -100.0
    dropout: float = 0.08
    lex_dropout: float = 0.15
    quant_mode: str = "int8_vnni"

    def __post_init__(self) -> None:
        if self.crf_mode not in ("a8_morph416", "standard_nofold"):
            raise ValueError(f"Unsupported crf_mode={self.crf_mode!r}; expected 'a8_morph416' or 'standard_nofold'")
        if not (1 <= self.max_span <= 32):
            raise ValueError(f"max_span must be in 1..=32, got {self.max_span}")
        if self.lex_bits not in (4, 8):
            raise ValueError(f"lex_bits must be 4 or 8, got {self.lex_bits}")

    @property
    def crf_out_padded(self) -> int:
        if self.crf_mode == "a8_morph416":
            return 416
        logical = 2 * self.num_labels + 1 + self.max_span * self.num_labels + 2 * self.num_labels * self.d_span
        return (logical + 15) & ~15

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("delta_layers", "layer_kernels", "layer_dilations", "labels"):
            d[k] = list(d[k])
        d["table_cap"] = self.mphf_slots
        d["supported_modes"] = ["pii", "ner"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlashV020Config:
        """Deserialize configuration from a dictionary, ignoring unknown fields."""
        valid = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid}
        for tup_key in ("delta_layers", "layer_kernels", "layer_dilations", "labels"):
            if tup_key in filtered and isinstance(filtered[tup_key], list):
                filtered[tup_key] = tuple(filtered[tup_key])
        return cls(**filtered)


# ---------------------------------------------------------------------------
# 3. Katana v0.2.0 Stem (Signed Count-Sketch, SO(2)^16 Rotor, Bent StemProj)
# ---------------------------------------------------------------------------
class KatanaV020Stem(nn.Module):
    """Subspace-split root-affix lexical + signed 12-gram + orthography + H-Net v2 stem."""

    def __init__(self, cfg: FlashV020Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.lex_emb = nn.Embedding(cfg.mphf_slots, cfg.d_lex)
        self.ngram_emb = nn.Embedding(cfg.ngram_vocab_size, cfg.d_ngram)
        self.ngram_slot_w = nn.Parameter(torch.ones(cfg.num_ngrams, cfg.d_ngram) / math.sqrt(float(cfg.num_ngrams)))
        self.ortho_emb = nn.Embedding(cfg.ortho_vocab_size, cfg.d_ortho)

        if cfg.use_affix_rotor:
            # 512 rows: 0=identity, 1..448=single affixes, 449..511=inner chains (448 + inner_chain_id)
            self.affix_angles = nn.Parameter(torch.zeros(cfg.num_affixes, 16))
            self.affix_vec = nn.Parameter(torch.zeros(cfg.num_affixes, 32))
            nn.init.normal_(self.affix_angles, std=0.15)
            nn.init.normal_(self.affix_vec, std=0.03)
            with torch.no_grad():
                self.affix_angles[0].zero_()
                self.affix_vec[0].zero_()
            self.inner_chain_list: list[tuple[int, ...]] = []
            self.hnet_gate = nn.Linear(cfg.d_ngram + cfg.hnet_v2_extra, 1)
        else:
            self.inner_chain_list = []
            self.hnet_gate = nn.Linear(cfg.d_ngram + 1, 1)

        self.morph_dw = nn.Conv1d(cfg.d_ngram, cfg.d_ngram, kernel_size=3, padding=1, groups=cfg.d_ngram)
        self.stem_proj = V020QuantLinear(
            cfg.d_lex + cfg.d_ngram + cfg.d_ortho + cfg.d_ngram,
            cfg.d_model,
            bias=True,
            fwht_block_size=256,
            bent_block_size=256,
            quant_mode=cfg.quant_mode,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.lex_emb.weight, std=0.04)
        nn.init.normal_(self.ngram_emb.weight, std=0.04)
        with torch.no_grad():
            self.ngram_emb.weight[0].zero_()
        nn.init.normal_(self.ortho_emb.weight, std=0.05)

    def effective_rotor_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(rotor_cs [512, 16, 2], affix_vec [512, 32])` matching `.fln` f16 tables."""
        ang_f = self.affix_angles.float()
        ang_masked = torch.cat([ang_f[:1] * 0.0, ang_f[1:]], dim=0)
        vec_masked = torch.cat([self.affix_vec[:1].float() * 0.0, self.affix_vec[1:].float()], dim=0)
        cs = torch.stack([torch.cos(ang_masked), torch.sin(ang_masked)], dim=-1)  # [512, 16, 2]

        if self.inner_chain_list:
            # Compose rows 449..448+len(inner_chain_list) from single-affix rows 1..448
            cs_list = [cs[:449]]
            vec_list = [vec_masked[:449]]
            for cid_idx, tup in enumerate(self.inner_chain_list):
                if 449 + cid_idx >= self.cfg.num_affixes:
                    break
                zc = cs.new_ones((16,))
                zs = cs.new_zeros((16,))
                us = vec_masked.new_zeros((32,))
                for q_i, aid in enumerate(tup, start=1):
                    rc = torch.roll(cs[aid, :, 0], shifts=q_i % 16, dims=0)
                    rs = torch.roll(cs[aid, :, 1], shifts=q_i % 16, dims=0)
                    zc, zs = (zc * rc - zs * rs), (zc * rs + zs * rc)
                    us = us + (0.5 ** q_i) * vec_masked[aid]
                nrm = torch.rsqrt((zc * zc + zs * zs).clamp(min=1e-12))
                cs_list.append(torch.stack([zc * nrm, zs * nrm], dim=-1).unsqueeze(0))
                vec_list.append(us.unsqueeze(0))
            rem_r = self.cfg.num_affixes - (449 + len(cs_list) - 1)
            if rem_r > 0:
                cs_list.append(cs[self.cfg.num_affixes - rem_r :])
                vec_list.append(vec_masked[self.cfg.num_affixes - rem_r :])
            cs = torch.cat(cs_list, dim=0)
            vec_masked = torch.cat(vec_list, dim=0)

        if self.cfg.quant_mode != "fp32":
            cs = cs + (cs.to(torch.float16).float() - cs).detach()
            vec_masked = vec_masked + (vec_masked.to(torch.float16).float() - vec_masked).detach()
        return cs, vec_masked

    def forward(
        self,
        lex_slots: torch.Tensor,
        in_vocab: torch.Tensor,
        ngram_ids: torch.Tensor,
        ortho_ids: torch.Tensor,
        ng_signs: torch.Tensor | None = None,
        affix_chain: torch.Tensor | None = None,  # [B, M, 2]: (affix_id_0 in 0..448, inner_chain_id in 0..63)
        tok_meta: torch.Tensor | None = None,     # [B, M, 5] float: exact, split, first_up, all_up, len_bin_norm
        lex_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(stem_out [B, M, 256], scout_in [B, M, 64], u_chain [B, M, 32])`."""
        e_lex = self.lex_emb(lex_slots.clamp(min=0, max=self.cfg.mphf_slots - 1))
        if self.cfg.quant_mode != "fp32":
            e_lex = fake_quant_emb_u4_zp8(e_lex) if self.cfg.lex_bits == 4 else fake_quant_emb_u8_zp128(e_lex)
        inv = in_vocab.to(dtype=e_lex.dtype).unsqueeze(-1)
        e_lex = e_lex * inv

        keep: torch.Tensor | None = None
        if self.training and lex_dropout > 0.0:
            keep = (torch.rand_like(inv) >= lex_dropout).to(dtype=e_lex.dtype)
            e_lex = e_lex * keep
            inv_gate = inv * keep
        else:
            inv_gate = inv

        bsz, seq_len, _ = e_lex.shape
        u_chain = e_lex.new_zeros((bsz, seq_len, 32))

        if self.cfg.use_affix_rotor and affix_chain is not None:
            # 2 lookups matching `compose_katana_root_affix_np`: affix_id_0 in 0..448, inner_row = 448 + inner_cid
            rotor_cs, vec_f = self.effective_rotor_tables()
            e_root = e_lex[..., :32]
            ef_pair = e_lex[..., 32:].float().view(bsz, seq_len, 16, 2)

            a0 = affix_chain[:, :, 0].clamp(min=0, max=self.cfg.num_affixes - 1).long()
            ic = affix_chain[:, :, 1].clamp(min=0, max=63).long()
            inner_rows = torch.where(ic > 0, (448 + ic).clamp(max=self.cfg.num_affixes - 1), torch.zeros_like(ic))

            z0 = rotor_cs[a0]
            u0 = vec_f[a0]
            zi = rotor_cs[inner_rows]
            ui = vec_f[inner_rows]

            zc = z0[..., 0] * zi[..., 0] - z0[..., 1] * zi[..., 1]
            zs = z0[..., 0] * zi[..., 1] + z0[..., 1] * zi[..., 0]
            fx, fy = ef_pair[..., 0], ef_pair[..., 1]
            rot_x = zc * fx - zs * fy
            rot_y = zs * fx + zc * fy
            rot_flex = torch.stack([rot_x, rot_y], dim=-1).reshape(bsz, seq_len, 32).to(dtype=e_lex.dtype)
            u_chain = (u0 + ui).to(dtype=e_lex.dtype)
            if keep is not None:
                # Mask affix chain alongside dropped lexical rows to simulate OOV cleanly
                u_chain = u_chain * keep
            e_lex = torch.cat([e_root, rot_flex + u_chain], dim=-1)

        ng_idx = ngram_ids.clamp(min=0, max=self.cfg.ngram_vocab_size - 1)
        e_ng = self.ngram_emb(ng_idx)  # [B, M, 12, d_ngram]
        if self.cfg.quant_mode != "fp32":
            e_ng = fake_quant_emb_u8_zp128(e_ng)
        ng_nonzero = (ng_idx > 0).to(dtype=e_ng.dtype).unsqueeze(-1)
        if ng_signs is not None:
            ng_nonzero = ng_nonzero * ng_signs.to(dtype=e_ng.dtype).unsqueeze(-1)
        e_ng = (e_ng * ng_nonzero * self.ngram_slot_w.view(1, 1, self.cfg.num_ngrams, self.cfg.d_ngram)).sum(dim=2)

        e_ortho = self.ortho_emb(ortho_ids.clamp(min=0, max=self.cfg.ortho_vocab_size - 1))
        if self.cfg.quant_mode != "fp32":
            e_ortho = (e_ortho.float() + (e_ortho.to(torch.float16).float() - e_ortho.float()).detach()).to(dtype=e_ortho.dtype)

        morph_in = (e_ng + e_ortho).transpose(1, 2)
        e_morph = F.relu(self.morph_dw(morph_in).transpose(1, 2))

        if self.cfg.use_affix_rotor and tok_meta is not None:
            meta_f = tok_meta.to(dtype=e_morph.dtype).clone()
            meta_f[:, :, :2] = meta_f[:, :, :2] * inv_gate
            gate_in = torch.cat([e_morph, meta_f], dim=-1)
        elif self.cfg.use_affix_rotor:
            pad_meta = torch.cat([inv_gate, e_morph.new_zeros((bsz, seq_len, self.cfg.hnet_v2_extra - 1))], dim=-1)
            gate_in = torch.cat([e_morph, pad_meta], dim=-1)
        else:
            gate_in = torch.cat([e_morph, inv_gate], dim=-1)

        gamma = torch.sigmoid(self.hnet_gate(gate_in).clamp(-30.0, 30.0))
        e_tok = (1.0 - gamma) * e_lex + gamma * e_morph

        stem_cat = unit_rms(torch.cat([e_tok, e_morph, e_ortho, e_ng], dim=-1))
        stem_out = self.stem_proj(stem_cat)
        scout_in = e_tok + e_ortho
        return stem_out, scout_in, u_chain


class V020Scout(nn.Module):
    """Lightweight chunk-level early-exit binary gate operating on stem features."""

    def __init__(self, d_in: int = 64, quant_mode: str = "int8_vnni") -> None:
        super().__init__()
        self.fc1 = V020QuantLinear(d_in, d_in, bias=True, fwht_block_size=64, bent_block_size=64, quant_mode=quant_mode)
        self.fc2 = V020QuantLinear(d_in, d_in, bias=True, fwht_block_size=64, bent_block_size=64, quant_mode=quant_mode)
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


# ---------------------------------------------------------------------------
# 4. Windowed RoPE Attention, Pre-Write Bi-Gated-DeltaNet, and Outlier-Free FFN
# ---------------------------------------------------------------------------
class V020WindowedAttention(nn.Module):
    """Pre-shifted windowed local self-attention with RoPE and quantized FWHT projections."""

    def __init__(self, cfg: FlashV020Config, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.window_radius = cfg.window_radius
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.attn_qkv = V020QuantLinear(
            cfg.d_model, cfg.d_model * 3, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode
        )
        self.attn_out = V020QuantLinear(
            cfg.d_model, cfg.d_model, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode
        )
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
        return torch.stack([(ev * cos - od * sin) * scale, (ev * sin + od * cos) * scale], dim=-1).reshape(bsz, n_h, seq_len, d_h)

    def forward(self, x: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h_in = shift_channels(unit_rms(x), kernel_size=self.kernel_size, dilation=self.dilation, group_ch=32)
        qkv = self.attn_qkv(h_in)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = self._apply_rope(q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2), scale=1.0 / math.sqrt(float(self.d_head)))
        k = self._apply_rope(k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2), scale=1.0)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2))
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


def wy_delta_dir(
    q_hat: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    reverse: bool = False,
    pre_write: bool = True,
) -> torch.Tensor:
    """Exact parallel WY solver for Gated-DeltaNet (`pre_write=True` computes `o_t = S_{t-1} q_hat_t`)."""
    if reverse:
        q_f = torch.flip(q_hat.float(), dims=[2])
        k_f = torch.flip(k_hat.float(), dims=[2])
        v_f = torch.flip(v.float(), dims=[2])
        la_f = torch.flip(log_alpha.float(), dims=[2])
        b_f = torch.flip(beta.float(), dims=[2])
    else:
        q_f, k_f, v_f, la_f, b_f = q_hat.float(), k_hat.float(), v.float(), log_alpha.float(), beta.float()

    seq_len = q_f.shape[2]
    device = q_f.device
    idx = torch.arange(seq_len, device=device)
    causal_ge = idx.unsqueeze(1) >= idx.unsqueeze(0)
    strict_gt = idx.unsqueeze(1) > idx.unsqueeze(0)

    c = torch.cumsum(la_f, dim=2)  # [B, H, M]
    log_gamma = (c.unsqueeze(3) - c.unsqueeze(2)).masked_fill(~causal_ge.view(1, 1, seq_len, seq_len), -1.0e9)
    gamma = torch.exp(log_gamma) * causal_ge.view(1, 1, seq_len, seq_len).to(torch.float32)

    kk = torch.matmul(k_f, k_f.transpose(-1, -2))
    l_strict = (b_f.unsqueeze(3) * gamma * kk) * strict_gt.view(1, 1, seq_len, seq_len).to(torch.float32)
    eye = torch.eye(seq_len, device=device, dtype=torch.float32).view(1, 1, seq_len, seq_len)
    rhs = b_f.unsqueeze(-1) * v_f
    w = torch.linalg.solve_triangular(eye + l_strict, rhs, upper=False, unitriangular=True)

    qk = torch.matmul(q_f, k_f.transpose(-1, -2))
    if pre_write:
        c_prev = F.pad(c[:, :, :-1], (1, 0), value=0.0)
        log_g_pre = (c_prev.unsqueeze(3) - c.unsqueeze(2)).masked_fill(~strict_gt.view(1, 1, seq_len, seq_len), -1.0e9)
        gamma_pre = torch.exp(log_g_pre) * strict_gt.view(1, 1, seq_len, seq_len).to(torch.float32)
        out = torch.matmul(gamma_pre * qk, w)
    else:
        out = torch.matmul(gamma * qk, w)

    if reverse:
        out = torch.flip(out, dims=[2])
    return out.to(dtype=v.dtype)


class V020BiGatedDeltaNet(nn.Module):
    """Bidirectional Gated-DeltaNet with per-head RMS normalization and FWHT-128 output projection."""

    def __init__(self, cfg: FlashV020Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_delta_heads
        self.dk = cfg.d_delta_k
        self.dv = cfg.d_delta_v
        self.pre_write = cfg.pre_write_delta
        self.per_head_rms = cfg.per_head_delta_rms

        self.in_proj = V020QuantLinear(
            cfg.d_model,
            self.n_heads * (2 * self.dk + self.dv) + self.n_heads * 4,
            bias=True,
            fwht_block_size=256,
            quant_mode=cfg.quant_mode,
        )
        self.out_proj = V020QuantLinear(
            self.n_heads * self.dv,
            cfg.d_model,
            bias=True,
            fwht_block_size=128,
            bent_block_size=0,
            quant_mode=cfg.quant_mode,
        )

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

        gates_f = gates.transpose(1, 2).float()
        la_fwd = F.logsigmoid(gates_f[:, 0:4, :].clamp(-30.0, 30.0))
        b_fwd = 2.0 * torch.sigmoid(gates_f[:, 4:8, :].clamp(-30.0, 30.0))
        la_bwd = F.logsigmoid(gates_f[:, 8:12, :].clamp(-30.0, 30.0))
        b_bwd = 2.0 * torch.sigmoid(gates_f[:, 12:16, :].clamp(-30.0, 30.0))

        if valid_lens is not None:
            mask = (torch.arange(seq_len, device=x.device).view(1, 1, seq_len) < valid_lens.view(bsz, 1, 1)).to(dtype=v.dtype)
            v = v * mask.unsqueeze(-1)

        o_sum = wy_delta_dir(q_hat, k_hat, v, la_fwd, b_fwd, reverse=False, pre_write=self.pre_write) + wy_delta_dir(
            q_hat, k_hat, v, la_bwd, b_bwd, reverse=True, pre_write=self.pre_write
        )
        if self.per_head_rms:
            o_sum = unit_rms(o_sum)
        o_cat = o_sum.transpose(1, 2).contiguous().view(bsz, seq_len, v_dim)
        if not self.per_head_rms:
            o_cat = unit_rms(o_cat)
        return self.out_proj(o_cat)


class V020OutlierFreeFFN(nn.Module):
    """ReLU6 FFN with bent pre-sign on non-negative activations before the down-projection FWHT."""

    def __init__(self, cfg: FlashV020Config) -> None:
        super().__init__()
        self.up = V020QuantLinear(
            cfg.d_model, cfg.d_ff, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode
        )
        self.down = V020QuantLinear(
            cfg.d_ff, cfg.d_model, bias=True, fwht_block_size=256, bent_block_size=256, quant_mode=cfg.quant_mode
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu6(self.up(unit_rms(x)))
        return self.down(unit_rms(h))


class V020BackboneLayer(nn.Module):
    """Single backbone layer: WindowedRoPEAttention + optional BiGatedDeltaNet + OutlierFreeFFN."""

    def __init__(self, cfg: FlashV020Config, layer_idx: int) -> None:
        super().__init__()
        k_sz = cfg.layer_kernels[layer_idx]
        dil = cfg.layer_dilations[layer_idx]
        self.attn = V020WindowedAttention(cfg, kernel_size=k_sz, dilation=dil)
        self.has_delta = layer_idx in cfg.delta_layers
        self.delta = V020BiGatedDeltaNet(cfg) if self.has_delta else None
        self.ffn = V020OutlierFreeFFN(cfg)

    def forward(self, x: torch.Tensor, valid_lens: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(x, valid_lens=valid_lens)
        if self.delta is not None:
            x = x + self.delta(x, valid_lens=valid_lens)
        x = x + self.ffn(x)
        return x


# ---------------------------------------------------------------------------
# 5. MorphSimplex16 Semi-CRF Head (416-column)
# ---------------------------------------------------------------------------
def _simplex_unification(
    p: torch.Tensor,          # [B, M, 16]
    mu_raw: torch.Tensor,     # [C, 15]
    idx_a: torch.Tensor,
    idx_b: torch.Tensor,
) -> torch.Tensor:
    """Compute U_c(a, b) = log(0.02 + sum_{k=0..14} mu_{c,k} p_{a,k} p_{b,k}) -> [B, ..., C]."""
    mu = F.softplus(mu_raw.float())
    mu = mu * (15.0 / mu.mean(dim=-1, keepdim=True).clamp(min=1e-4))
    pa = p[:, idx_a, :15].float()
    pb = p[:, idx_b, :15].float()
    prod = pa * pb
    val = torch.einsum("blf,cf->blc", prod, mu) + 0.02
    return torch.log(val.clamp(min=1e-5))


class MorphSimplexHeadParams(nn.Module):
    """Compact morphosyntactic unification parameters for the 416-column MorphSimplex16 head."""

    def __init__(self, num_labels: int = 3, with_roles: bool = True) -> None:
        super().__init__()
        self.with_roles = with_roles
        self.morph_bypass = nn.Linear(34, 16, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.morph_bypass.weight)
            self.morph_bypass.weight.mul_(0.5)
        k = torch.arange(15, dtype=torch.float32)
        eta = 0.15 * torch.cos(2.0 * math.pi * (k + 1.0) / 15.0)
        mu_init = 15.0 * (1.0 + eta)
        inv_sp = torch.log(torch.expm1(mu_init))
        self.mu_raw = nn.Parameter(inv_sp.unsqueeze(0).repeat(num_labels, 1))
        self.gamma_adj = nn.Parameter(torch.full((num_labels,), 0.5))
        self.gamma_end = nn.Parameter(torch.full((num_labels,), 0.25))
        self.beta_L = nn.Parameter(torch.full((num_labels,), 0.5))
        self.beta_R = nn.Parameter(torch.full((num_labels,), 0.5))
        self.alpha_att_in = nn.Parameter(torch.zeros(num_labels, 2))
        self.beta_att_extL = nn.Parameter(torch.zeros(num_labels, 2))
        self.beta_att_extR = nn.Parameter(torch.zeros(num_labels, 2))
        self.delta_clitic = nn.Parameter(torch.full((num_labels,), -0.5))
        if with_roles:
            self.v_role = nn.Parameter(torch.ones(num_labels, 8) * 0.35)


# ---------------------------------------------------------------------------
# 6. Full FlashV020SemiCRF Model
# ---------------------------------------------------------------------------
class FlashV020SemiCRF(nn.Module):
    """Dual-mode (`pii` and `ner`) FlashNER v0.2.0 (`Katana`) Semi-Markov CRF model."""

    def __init__(self, cfg: FlashV020Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = KatanaV020Stem(cfg)
        self.scout = V020Scout(d_in=cfg.d_scout, quant_mode=cfg.quant_mode)
        self.layers = nn.ModuleList([V020BackboneLayer(cfg, i) for i in range(cfg.n_layers)])

        crf_cols = cfg.crf_out_padded
        self.crf_proj = V020QuantLinear(
            cfg.d_model, crf_cols, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode
        )
        self.crf_trans = nn.Parameter(torch.zeros(cfg.num_labels + 1, cfg.num_labels + 1))

        self.crf_ner_proj = V020QuantLinear(
            cfg.d_model, crf_cols, bias=True, fwht_block_size=256, quant_mode=cfg.quant_mode
        )
        self.ner_crf_trans = nn.Parameter(torch.zeros(cfg.num_labels + 1, cfg.num_labels + 1))

        if cfg.crf_mode == "a8_morph416":
            self.pii_morph: MorphSimplexHeadParams | None = MorphSimplexHeadParams(cfg.num_labels, with_roles=True)
            self.ner_morph: MorphSimplexHeadParams | None = MorphSimplexHeadParams(cfg.num_labels, with_roles=True)
        else:
            self.pii_morph = None
            self.ner_morph = None

        with torch.no_grad():
            for tr in (self.crf_trans, self.ner_crf_trans):
                tr.zero_()
                tr[:-1, :-1].fill_(-0.5)
                tr.diagonal().fill_(0.0)

    def set_quant_mode(self, mode: str) -> None:
        self.cfg.quant_mode = mode
        for m in self.modules():
            if isinstance(m, V020QuantLinear):
                m.quant_mode = mode

    def _score_crf_morph416(
        self,
        h_rms: torch.Tensor,
        proj_layer: V020QuantLinear,
        morph_p: MorphSimplexHeadParams,
        u_chain: torch.Tensor,
        att_bits: torch.Tensor,   # [B, M, 2] float (att_prev, att_next)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_rms.shape
        c_dim = self.cfg.num_labels
        w_dim = self.cfg.max_span
        ds = self.cfg.d_span
        uw_off = 2 * c_dim + 1
        qs_off = uw_off + w_dim * c_dim
        ke_off = qs_off + c_dim * ds

        hp = proj_layer(h_rms).float()
        u_start = hp[:, :, 0:c_dim]
        u_end = hp[:, :, c_dim : 2 * c_dim]
        psi_o = hp[:, :, 2 * c_dim]
        u_width = hp[:, :, uw_off:qs_off].view(bsz, seq_len, w_dim, c_dim)
        qs = hp[:, :, qs_off:ke_off].view(bsz, seq_len, c_dim, ds)
        ke = hp[:, :, ke_off : ke_off + c_dim * ds].view(bsz, seq_len, c_dim, ds)

        # MorphSimplex16 (cols 384..400) + surface affix bypass
        bypass_in = torch.cat([u_chain.float(), att_bits.float()], dim=-1)
        z_t = hp[:, :, 384:400] + morph_p.morph_bypass(bypass_in)
        p_t = F.softmax(z_t, dim=-1)  # [B, M, 16]
        r_R = hp[:, :, 400:408]
        r_L = hp[:, :, 408:416]

        scale_ds = 1.0 / math.sqrt(float(ds))
        ke_pad = F.pad(ke, (0, 0, 0, 0, 0, w_dim - 1))
        ke_win = ke_pad.unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 4, 2, 3)
        dot = (qs.unsqueeze(2) * ke_win).sum(dim=-1) * scale_ds

        att_prev_i = att_bits[:, :, 0].round().long().clamp(0, 1)
        att_next_i = att_bits[:, :, 1].round().long().clamp(0, 1)

        if seq_len > 1:
            t_idx = torch.arange(seq_len - 1, device=hp.device)
            u_adj = _simplex_unification(p_t, morph_p.mu_raw, t_idx, t_idx + 1)
            role_adj = torch.einsum("bmr,cr,bmr->bmc", r_R[:, :-1], morph_p.v_role.float(), r_L[:, 1:])
            att_link = att_next_i[:, :-1]
            a_adj = (
                morph_p.gamma_adj.float().view(1, 1, c_dim) * u_adj
                + role_adj
                + morph_p.alpha_att_in.float()[:, att_link].permute(1, 2, 0)
            )
            p_pref = F.pad(torch.cumsum(a_adj, dim=1), (0, 0, 1, 0))
            pen_L = F.pad(F.softplus(a_adj), (0, 0, 1, 0)) * F.softplus(morph_p.beta_L.float()).view(1, 1, c_dim)
            pen_R = F.pad(F.softplus(a_adj), (0, 0, 0, 1)) * F.softplus(morph_p.beta_R.float()).view(1, 1, c_dim)
            p_next_nonnom = F.pad(p_t[:, 1:, 15], (0, 1))
            clitic_R = (
                morph_p.delta_clitic.float().view(1, 1, c_dim)
                * att_bits[:, :, 1].float().unsqueeze(-1)
                * p_next_nonnom.unsqueeze(-1)
            )
        else:
            p_pref = hp.new_zeros((bsz, 1, c_dim))
            pen_L = hp.new_zeros((bsz, 1, c_dim))
            pen_R = hp.new_zeros((bsz, 1, c_dim))
            clitic_R = hp.new_zeros((bsz, 1, c_dim))

        ext_L = morph_p.beta_att_extL.float()[:, att_prev_i].permute(1, 2, 0)
        ext_R = morph_p.beta_att_extR.float()[:, att_next_i].permute(1, 2, 0)

        u_start_new = u_start - pen_L + ext_L
        u_end_new = u_end - pen_R + ext_R + clitic_R
        u_end_new_win = F.pad(u_end_new, (0, 0, 0, w_dim - 1)).unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 3, 2)

        p_pref_win = F.pad(p_pref, (0, 0, 0, w_dim - 1)).unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 3, 2)
        cohesion_win = p_pref_win - p_pref.unsqueeze(2)

        if self.cfg.use_endpoint_simplex and seq_len > 2:
            mu = F.softplus(morph_p.mu_raw.float())
            mu = mu * (15.0 / mu.mean(dim=-1, keepdim=True).clamp(min=1e-4))
            p_nom = p_t[:, :, :15]
            p_nom_win = F.pad(p_nom, (0, 0, 0, w_dim - 1)).unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 3, 2)
            prod_se = p_nom.unsqueeze(2) * p_nom_win
            u_se = torch.log((torch.einsum("bmwf,cf->bmwc", prod_se, mu) + 0.02).clamp(min=1e-5))
            d_mask = (torch.arange(w_dim, device=hp.device) >= 2).view(1, 1, w_dim, 1).to(torch.float32)
            end_uni = morph_p.gamma_end.float().view(1, 1, 1, c_dim) * u_se * d_mask
        else:
            end_uni = hp.new_zeros((bsz, seq_len, w_dim, c_dim))

        psi_span = u_start_new.unsqueeze(2) + u_end_new_win + u_width + dot + cohesion_win + end_uni
        s_grid = torch.arange(seq_len, device=hp.device).view(1, seq_len, 1, 1)
        d_grid = torch.arange(w_dim, device=hp.device).view(1, 1, w_dim, 1)
        psi_span = psi_span.masked_fill((s_grid + d_grid) >= seq_len, 0.0)
        return psi_span, psi_o

    def _score_crf_std(
        self,
        h_rms: torch.Tensor,
        proj_layer: V020QuantLinear,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_rms.shape
        c_dim = self.cfg.num_labels
        w_dim = self.cfg.max_span
        ds = self.cfg.d_span
        uw_off = 2 * c_dim + 1
        qs_off = uw_off + w_dim * c_dim
        ke_off = qs_off + c_dim * ds

        hp = proj_layer(h_rms).float()
        u_start = hp[:, :, 0:c_dim]
        u_end = hp[:, :, c_dim : 2 * c_dim]
        psi_o = hp[:, :, 2 * c_dim]
        u_width = hp[:, :, uw_off:qs_off].view(bsz, seq_len, w_dim, c_dim)
        qs = hp[:, :, qs_off:ke_off].view(bsz, seq_len, c_dim, ds)
        ke = hp[:, :, ke_off : ke_off + c_dim * ds].view(bsz, seq_len, c_dim, ds)

        scale_ds = 1.0 / math.sqrt(float(ds))
        ke_win = F.pad(ke, (0, 0, 0, 0, 0, w_dim - 1)).unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 4, 2, 3)
        dot = (qs.unsqueeze(2) * ke_win).sum(dim=-1) * scale_ds
        u_end_win = F.pad(u_end, (0, 0, 0, w_dim - 1)).unfold(dimension=1, size=w_dim, step=1).permute(0, 1, 3, 2)
        psi_span = u_start.unsqueeze(2) + u_end_win + u_width + dot
        s_grid = torch.arange(seq_len, device=hp.device).view(1, seq_len, 1, 1)
        d_grid = torch.arange(w_dim, device=hp.device).view(1, 1, w_dim, 1)
        psi_span = psi_span.masked_fill((s_grid + d_grid) >= seq_len, 0.0)
        return psi_span, psi_o

    def forward(
        self,
        lex_slots: torch.Tensor,
        in_vocab: torch.Tensor,
        ngram_ids: torch.Tensor,
        ortho_ids: torch.Tensor,
        valid_lens: torch.Tensor | None = None,
        ng_signs: torch.Tensor | None = None,
        affix_chain: torch.Tensor | None = None,
        tok_meta: torch.Tensor | None = None,
        att_bits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        drop = self.cfg.lex_dropout if self.training else 0.0
        x, scout_in, u_chain = self.stem(
            lex_slots, in_vocab, ngram_ids, ortho_ids,
            ng_signs=ng_signs, affix_chain=affix_chain, tok_meta=tok_meta, lex_dropout=drop,
        )
        scout_logit = self.scout(scout_in, valid_lens=valid_lens)

        for layer in self.layers:
            x = layer(x, valid_lens=valid_lens)

        h_rms = unit_rms(x)
        if att_bits is None:
            att_bits = h_rms.new_zeros((h_rms.shape[0], h_rms.shape[1], 2))

        if self.cfg.crf_mode == "a8_morph416":
            assert self.pii_morph is not None and self.ner_morph is not None
            psi_span, psi_o = self._score_crf_morph416(h_rms, self.crf_proj, self.pii_morph, u_chain, att_bits)
            psi_span_ner, psi_o_ner = self._score_crf_morph416(h_rms, self.crf_ner_proj, self.ner_morph, u_chain, att_bits)
        else:
            psi_span, psi_o = self._score_crf_std(h_rms, self.crf_proj)
            psi_span_ner, psi_o_ner = self._score_crf_std(h_rms, self.crf_ner_proj)

        return {
            "psi_span": psi_span,
            "psi_o": psi_o,
            "psi_span_ner": psi_span_ner,
            "psi_o_ner": psi_o_ner,
            "scout_logit": scout_logit,
            "hidden": h_rms,
        }
