"""FlashNER v0.2.0 (`Katana`) 64B-Aligned `.fln` Exporter, Calibrator, and Int-Exact Reference Engine."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .export import (
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_I8_VNNI_TILE,
    DTYPE_I32,
    DTYPE_U4_TMAC_LUT,
    DTYPE_U8,
    DTYPE_U16,
    ENTRY_STRUCT,
    FLN_MAGIC,
    HEADER_STRUCT,
    U2_AUX_TENSOR_SPECS,
    FlnWriter,
    _quantize_emb_u8_zp128,
)
from .katana_modeling import (
    FlashV020Config,
    FlashV020SemiCRF,
    MorphSimplexHeadParams,
    V020QuantLinear,
    get_bent_sign,
)
from .modeling import shift_channels
from .quant_algebra import (
    dequantize_emb_u4_zp8,
    fwht_blocks,
    fwht_blocks_f64,
    fwht_blocks_numpy,
    pack_i8_vnni_tile,
    pack_u4_tmac_lut,
    quantize_emb_u4_zp8,
    unpack_i8_vnni_tile,
    unpack_u4_tmac_lut,
)
from .semi_crf import viterbi_decode_chunk


def make_bent_sign_f64(dim: int, block_size: int) -> np.ndarray:
    """Return float64 Maiorana-McFarland bent pre-sign vector of length `dim` for `block_size`."""
    n_bits = int(round(math.log2(block_size)))
    assert (1 << n_bits) == block_size and (n_bits % 2 == 0)
    k = np.arange(block_size, dtype=np.int64)
    f = np.zeros_like(k)
    for j in range(0, n_bits, 2):
        f ^= ((k >> j) & 1) & ((k >> (j + 1)) & 1)
    sb = 1.0 - 2.0 * f.astype(np.float64)
    return np.tile(sb, dim // block_size)


def default_katana_tables_dir() -> Path:
    """Return bundled 58,786 B Katana auxiliary Unicode tables directory."""
    return Path(__file__).resolve().parent / "tables"


def _add_v020_quant_linear(writer: FlnWriter, prefix: str, mod: V020QuantLinear, use_int4: bool = False) -> None:
    """Export V020QuantLinear with float64 Bent+FWHT rotation into INT8 VNNI or INT4 T-MAC LUT."""
    w_f64 = mod.weight.detach().cpu().double().numpy()
    cps = getattr(mod, "custom_pre_sign", None)
    if cps is not None:
        ps_f64 = cps.detach().cpu().double().numpy()
        w_f64 = w_f64 * ps_f64[None, :]
        writer.add_tensor(f"{prefix}.pre_sign", ps_f64.astype(np.float32), DTYPE_F32)
    elif mod.bent_block_size > 1:
        s_f64 = make_bent_sign_f64(mod.in_features, mod.bent_block_size)
        w_f64 = w_f64 * s_f64[None, :]
    if mod.fwht_block_size > 1:
        w_f64 = fwht_blocks_f64(w_f64, mod.fwht_block_size)

    n, k = w_f64.shape
    act_sc = 0.0 if mod.dynamic_act_scale else float(mod.act_scale.detach().cpu().item())
    if use_int4:
        w_scale = np.maximum(np.max(np.abs(w_f64), axis=-1), 1e-6).astype(np.float32) / np.float32(7.0)
        w_i4 = np.clip(np.rint(w_f64 / w_scale.astype(np.float64)[:, None]), -8.0, 7.0).astype(np.int8)
        packed, bias_corr = pack_u4_tmac_lut(w_i4)
        dt_code = DTYPE_U4_TMAC_LUT
    else:
        w_scale = (np.maximum(np.max(np.abs(w_f64), axis=-1), 1e-6) / 127.0).astype(np.float32)
        w_i8 = np.clip(np.rint(w_f64 / w_scale.astype(np.float64)[:, None]), -127.0, 127.0).astype(np.int8)
        packed, bias_corr = pack_i8_vnni_tile(w_i8)
        dt_code = DTYPE_I8_VNNI_TILE

    sx = act_sc if act_sc > 0.0 else 1.0
    eff_scale = (np.float64(sx) * w_scale.astype(np.float64)).astype(np.float32)

    writer.add_tensor(f"{prefix}.weight", packed, dt_code, logical_shape=(n, k))
    writer.add_tensor(f"{prefix}.bias_corr", bias_corr.astype(np.int32), DTYPE_I32)
    writer.add_tensor(f"{prefix}.act_scale", np.array([act_sc], dtype=np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.eff_scale", eff_scale, DTYPE_F32)
    b_np = mod.bias.detach().cpu().float().numpy() if mod.bias is not None else np.zeros((n,), dtype=np.float32)
    writer.add_tensor(f"{prefix}.bias", b_np.astype(np.float32), DTYPE_F32)


@torch.no_grad()
def calibrate_v020_act_scales_and_audit(
    model: FlashV020SemiCRF,
    calib_batches: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
    percentile_clip: float = 0.9997,
    headroom: float = 1.03,
    recalibrate: bool = True,
    optimize_kurtosis_presign: bool = False,
) -> dict[str, Any]:
    """Calibrate static `act_scale` across `calib_batches` and audit clip <= 4.0 sigma & kurtosis < 3.5."""
    was_train = model.training
    model.eval()
    named_q = [(n, m) for n, m in model.named_modules() if isinstance(m, V020QuantLinear) and not m.dynamic_act_scale]
    rec_abs: dict[str, list[torch.Tensor]] = {n: [] for n, _ in named_q}
    raw_in: dict[str, list[torch.Tensor]] = {n: [] for n, _ in named_q}
    sum_x2: dict[str, float] = {n: 0.0 for n, _ in named_q}
    sum_x4: dict[str, float] = {n: 0.0 for n, _ in named_q}
    cnt_el: dict[str, int] = {n: 0 for n, _ in named_q}

    cur_vl: list[torch.Tensor | None] = [None]
    handles = []
    for name, mod in named_q:
        def _mk(nm: str):
            def _hook(m: V020QuantLinear, inp: tuple[torch.Tensor, ...]) -> None:
                x_raw = inp[0].detach().float()
                if optimize_kurtosis_presign and len(raw_in[nm]) < 40:
                    if x_raw.dim() == 3 and cur_vl[0] is not None:
                        vl0 = cur_vl[0]
                        vm0 = torch.arange(x_raw.shape[1], device=x_raw.device).unsqueeze(0) < vl0.unsqueeze(1)
                        raw_in[nm].append(x_raw[vm0].cpu())
                    else:
                        raw_in[nm].append(x_raw.reshape(-1, m.in_features).cpu())
                x = x_raw
                cps = getattr(m, "custom_pre_sign", None)
                if cps is not None:
                    x = x * cps.to(device=x.device, dtype=torch.float32)
                elif m.bent_block_size > 1:
                    sb = get_bent_sign(m.in_features, m.bent_block_size, x.device, torch.float32)
                    x = x * sb
                x_rot = fwht_blocks(x, m.fwht_block_size) if m.fwht_block_size > 1 else x
                if x_rot.dim() == 3 and cur_vl[0] is not None:
                    vl = cur_vl[0]
                    vmask = torch.arange(x_rot.shape[1], device=x_rot.device).unsqueeze(0) < vl.unsqueeze(1)
                    x_rot = x_rot[vmask]
                rec_abs[nm].append(x_rot.abs().reshape(-1).cpu())
                x2 = x_rot.pow(2)
                sum_x2[nm] += float(x2.sum().item())
                sum_x4[nm] += float(x2.pow(2).sum().item())
                cnt_el[nm] += int(x_rot.numel())
            return _hook
        handles.append(mod.register_forward_pre_hook(_mk(name)))

    try:
        for b in calib_batches:
            cur_vl[0] = b["valid_lens"].to(device) if ("valid_lens" in b and b["valid_lens"] is not None) else None
            kw = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            model(**kw)
    finally:
        for h in handles:
            h.remove()

    tensors: dict[str, Any] = {}
    max_clip = 0.0
    max_kurt = 0.0
    clip_violations: list[str] = []
    kurt_violations: list[str] = []

    for name, mod in named_q:
        nel = max(1, cnt_el[name])
        m2 = sum_x2[name] / nel
        m4 = sum_x4[name] / nel
        kurt = m4 / max(m2 * m2, 1e-12)
        rms = math.sqrt(max(m2, 1e-12))
        if recalibrate and rec_abs[name]:
            vals = torch.cat(rec_abs[name], dim=0)
            if vals.numel() > 2_000_000:
                vals = vals[:: max(1, vals.numel() // 2_000_000)]
            q_val = float(torch.quantile(vals, percentile_clip).item())
            capped = min(q_val * headroom, 3.995 * rms)
            mod.act_scale.fill_(max(capped / 127.0, 1e-6))
        clip_abs = float(mod.act_scale.detach().cpu().item()) * 127.0
        clip_sigma = clip_abs / max(rms, 1e-6)
        max_clip = max(max_clip, clip_sigma)
        max_kurt = max(max_kurt, kurt)
        if clip_sigma > 4.0:
            clip_violations.append(f"{name}:{clip_sigma:.3f}s")
        if kurt >= 3.5:
            kurt_violations.append(f"{name}:{kurt:.3f}")
        tensors[name] = {
            "act_scale": round(float(mod.act_scale.detach().cpu().item()), 7),
            "clip_sigma": round(clip_sigma, 4),
            "kurtosis": round(kurt, 4),
        }

    if optimize_kurtosis_presign and kurt_violations:
        gen = torch.Generator(device=device)
        gen.manual_seed(20260205)
        mod_map = dict(named_q)
        for viol in kurt_violations:
            vname = viol.split(":")[0]
            vmod = mod_map[vname]
            if not raw_in[vname] or vmod.fwht_block_size <= 1:
                continue
            x_cat = torch.cat(raw_in[vname], dim=0).to(device)
            if x_cat.shape[0] > 16384:
                x_cat = x_cat[:: max(1, x_cat.shape[0] // 16384)]
            best_k = 1e9
            best_s_dev: torch.Tensor | None = None
            for _ in range(512):
                s_cand = torch.randint(0, 2, (vmod.in_features,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
                xr = fwht_blocks(x_cat * s_cand.unsqueeze(0), vmod.fwht_block_size)
                x2c = xr.pow(2)
                m2c = float(x2c.mean().item())
                m4c = float(x2c.pow(2).mean().item())
                kc = m4c / max(m2c * m2c, 1e-12)
                if kc < best_k:
                    best_k = kc
                    best_s_dev = s_cand.clone()
            # Greedy coordinate sign-flip descent across input channels to reduce kurtosis below 3.5
            if best_s_dev is not None and best_k > 3.15:
                for _pass in range(2):
                    improved = False
                    for j_col in range(vmod.in_features):
                        best_s_dev[j_col] = -best_s_dev[j_col]
                        xr = fwht_blocks(x_cat * best_s_dev.unsqueeze(0), vmod.fwht_block_size)
                        x2c = xr.pow(2)
                        kc = float(x2c.pow(2).mean().item()) / max(float(x2c.mean().item()) ** 2, 1e-12)
                        if kc < best_k - 1e-5:
                            best_k = kc
                            improved = True
                        else:
                            best_s_dev[j_col] = -best_s_dev[j_col]
                    if not improved or best_k <= 3.10:
                        break
            if best_s_dev is not None:
                vmod.custom_pre_sign = best_s_dev.detach().cpu().clone()
                print(f"[audit] Optimized explicit pre_sign for {vname}: kurtosis -> ~{best_k:.3f}", flush=True)
        if was_train:
            model.train()
        return calibrate_v020_act_scales_and_audit(
            model, calib_batches, device, percentile_clip=percentile_clip, headroom=headroom, recalibrate=recalibrate, optimize_kurtosis_presign=False
        )

    if was_train:
        model.train()
    return {
        "max_clip_sigma": round(max_clip, 4),
        "max_kurtosis": round(max_kurt, 4),
        "clip_violations_gt_4s": clip_violations,
        "kurtosis_violations_ge_3p5": kurt_violations,
        "tensors": tensors,
    }


def _add_morph_head_tensors(writer: FlnWriter, prefix: str, mp: MorphSimplexHeadParams) -> None:
    writer.add_tensor(f"{prefix}.morph_bypass", mp.morph_bypass.weight.detach().cpu().numpy().astype(np.float16), DTYPE_F16)
    writer.add_tensor(f"{prefix}.mu_raw", mp.mu_raw.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.gamma_adj", mp.gamma_adj.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.gamma_end", mp.gamma_end.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.beta_L", mp.beta_L.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.beta_R", mp.beta_R.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.alpha_att_in", mp.alpha_att_in.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.beta_att_extL", mp.beta_att_extL.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.beta_att_extR", mp.beta_att_extR.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.delta_clitic", mp.delta_clitic.detach().cpu().numpy().astype(np.float32), DTYPE_F32)
    if mp.with_roles:
        writer.add_tensor(f"{prefix}.v_role", mp.v_role.detach().cpu().numpy().astype(np.float32), DTYPE_F32)


def export_v020_to_fln(
    model: FlashV020SemiCRF,
    mphf_data: dict[str, Any],
    tables_dir: Path | None,
    out_path: Path,
    *,
    use_int4: bool = False,
    int4_scout: bool = False,
    int4_crf: bool = False,
) -> int:
    """Export `FlashV020SemiCRF` + Katana-Root-x-Affix tables to 64B-aligned `.fln`."""
    m = model.cpu().eval()
    cfg = m.cfg
    m61_base = int(mphf_data["m61_base"])
    pilots_u8 = np.asarray(mphf_data["pilots_u8"], dtype=np.uint8)
    lex_meta_u64 = np.asarray(mphf_data["lex_meta"], dtype=np.uint64).copy()
    affix_lut_u64 = np.asarray(mphf_data["affix_lut"], dtype=np.uint64)

    meta = cfg.to_dict()
    meta["num_buckets"] = int(pilots_u8.shape[0])
    meta["num_slots"] = int(lex_meta_u64.shape[0])
    meta["quant_mode"] = "int4_tmac" if use_int4 else "int8_vnni"
    meta["lex_quant"] = "u4_zp8" if cfg.lex_bits == 4 else "u8_zp128"
    meta["pilot_bits"] = 8
    meta["m61_base_hex"] = f"{m61_base:016x}"
    meta["m61_base_lo32"] = int(m61_base & 0xFFFFFFFF)
    meta["m61_base_hi32"] = int((m61_base >> 32) & 0xFFFFFFFF)
    meta["bent_presign"] = True
    meta["delta_fwht128"] = True
    meta["delta_pre_write_read"] = bool(cfg.pre_write_delta)
    meta["delta_per_head_rms"] = bool(cfg.per_head_delta_rms)
    meta["width_folded"] = True

    writer = FlnWriter(meta)
    writer.add_tensor("m61_base_u64", np.array([m61_base], dtype="<u8").view(np.uint8).reshape(1, 8), DTYPE_U8)
    writer.add_tensor("mphf_pilots_u8", pilots_u8, DTYPE_U8)

    lex_w = m.stem.lex_emb.weight.detach().numpy()
    if cfg.lex_bits == 4:
        lex_packed, lex_sc = quantize_emb_u4_zp8(lex_w)
        writer.add_tensor("lex_emb", lex_packed, DTYPE_U8)
    else:
        lex_u8, lex_sc = _quantize_emb_u8_zp128(lex_w)
        writer.add_tensor("lex_emb", lex_u8, DTYPE_U8)

    # Fuse `scale_f16` bits into `lex_meta` bits [48..63] (`katana_root::decode_lex_meta`)
    sc_u16 = lex_sc.view(np.uint16).astype(np.uint64)
    lex_meta_fused = (lex_meta_u64 & np.uint64(0x0000FFFFFFFFFFFF)) | (sc_u16 << np.uint64(48))
    writer.add_tensor("lex_meta", np.ascontiguousarray(lex_meta_fused, dtype="<u8").view(np.uint8).reshape(-1, 8), DTYPE_U8)
    writer.add_tensor("affix_lut", np.ascontiguousarray(affix_lut_u64, dtype="<u8").view(np.uint8).reshape(1024, 8), DTYPE_U8)
    if "inner_chain_keys" in mphf_data and mphf_data["inner_chain_keys"] is not None:
        ick = np.asarray(mphf_data["inner_chain_keys"], dtype=np.uint32).view(np.int32)
        writer.add_tensor("inner_chain_keys", ick, DTYPE_I32)

    if cfg.use_affix_rotor:
        with torch.no_grad():
            prev_q = m.stem.cfg.quant_mode
            m.stem.cfg.quant_mode = "fp32"
            rcs, avec = m.stem.effective_rotor_tables()
            m.stem.cfg.quant_mode = prev_q
        writer.add_tensor("affix_rotor_cs", rcs.numpy().astype(np.float16), DTYPE_F16)
        writer.add_tensor("affix_vec", avec.numpy().astype(np.float16), DTYPE_F16)

    ng_u8, ng_sc = _quantize_emb_u8_zp128(m.stem.ngram_emb.weight.detach().numpy())
    writer.add_tensor("ngram_emb", ng_u8, DTYPE_U8)
    writer.add_tensor("ngram_scale", ng_sc, DTYPE_F16)
    writer.add_tensor("ngram_slot_w", m.stem.ngram_slot_w.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("ortho_emb", m.stem.ortho_emb.weight.detach().numpy().astype(np.float16), DTYPE_F16)

    dw_w = m.stem.morph_dw.weight.detach().numpy().squeeze(1).T.astype(np.float32)  # [3, 64]
    writer.add_tensor("morph_dw_w", dw_w, DTYPE_F32)
    writer.add_tensor("morph_dw_b", m.stem.morph_dw.bias.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("hnet_gate_w", m.stem.hnet_gate.weight.detach().numpy().squeeze(0).astype(np.float32), DTYPE_F32)
    writer.add_tensor("hnet_gate_b", m.stem.hnet_gate.bias.detach().numpy().astype(np.float32), DTYPE_F32)

    # Katana auxiliary Unicode tables (`58,786 B`)
    t_dir = default_katana_tables_dir() if tables_dir is None else Path(tables_dir)
    for tname, expected_bytes, dt_code in U2_AUX_TENSOR_SPECS:
        raw_b = (t_dir / f"{tname}.bin").read_bytes()
        assert len(raw_b) == expected_bytes, f"{tname}: {len(raw_b)} != {expected_bytes}"
        np_dt = np.uint16 if dt_code == DTYPE_U16 else np.uint8
        writer.add_tensor(tname, np.frombuffer(raw_b, dtype=np_dt), dt_code)

    _add_v020_quant_linear(writer, "scout_fc1", m.scout.fc1, use_int4=(use_int4 and int4_scout))
    if m.scout.fc1.bent_block_size > 1 and getattr(m.scout.fc1, "custom_pre_sign", None) is None:
        ps_fc1 = make_bent_sign_f64(m.scout.fc1.in_features, m.scout.fc1.bent_block_size).astype(np.float32)
        writer.add_tensor("scout_fc1.pre_sign", ps_fc1, DTYPE_F32)
    _add_v020_quant_linear(writer, "scout_fc2", m.scout.fc2, use_int4=(use_int4 and int4_scout))
    writer.add_tensor("scout_head_w", m.scout.head.weight.detach().numpy().squeeze(0).astype(np.float32), DTYPE_F32)
    writer.add_tensor("scout_head_b", m.scout.head.bias.detach().numpy().astype(np.float32), DTYPE_F32)

    _add_v020_quant_linear(writer, "stem_proj", m.stem.stem_proj, use_int4=use_int4)

    for idx, layer in enumerate(m.layers):
        pfx = f"layers.{idx}"
        _add_v020_quant_linear(writer, f"{pfx}.attn_qkv", layer.attn.attn_qkv, use_int4=use_int4)
        _add_v020_quant_linear(writer, f"{pfx}.attn_out", layer.attn.attn_out, use_int4=use_int4)
        if layer.delta is not None:
            _add_v020_quant_linear(writer, f"{pfx}.delta_in", layer.delta.in_proj, use_int4=use_int4)
            _add_v020_quant_linear(writer, f"{pfx}.delta_out", layer.delta.out_proj, use_int4=use_int4)
        _add_v020_quant_linear(writer, f"{pfx}.ffn_up", layer.ffn.up, use_int4=use_int4)
        _add_v020_quant_linear(writer, f"{pfx}.ffn_down", layer.ffn.down, use_int4=use_int4)

    _add_v020_quant_linear(writer, "crf_proj", m.crf_proj, use_int4=(use_int4 and int4_crf))
    writer.add_tensor("crf_trans", m.crf_trans.detach().numpy().astype(np.float32), DTYPE_F32)
    _add_v020_quant_linear(writer, "crf_ner_proj", m.crf_ner_proj, use_int4=(use_int4 and int4_crf))
    writer.add_tensor("ner_crf_trans", m.ner_crf_trans.detach().numpy().astype(np.float32), DTYPE_F32)

    if cfg.crf_mode == "a8_morph416" and m.pii_morph is not None and m.ner_morph is not None:
        _add_morph_head_tensors(writer, "pii_morph", m.pii_morph)
        _add_morph_head_tensors(writer, "ner_morph", m.ner_morph)

    return writer.write(out_path)


class V020FlnReferenceEngine:
    """Exact-int NumPy reference interpreter matching the native Rust SIMD v0.2.0 runtime."""

    def __init__(self, fln_path: Path) -> None:
        raw = Path(fln_path).read_bytes()
        assert raw[:8] == FLN_MAGIC, f"Invalid magic in {fln_path}"
        _, _, n_tensors, entry_sz, json_off, json_len, table_off, _, _ = HEADER_STRUCT.unpack_from(raw, 8)
        self.meta: dict[str, Any] = json.loads(raw[json_off : json_off + json_len].decode("utf-8"))
        self.tensors: dict[str, tuple[int, tuple[int, ...], memoryview]] = {}
        mv = memoryview(raw)
        self._raw = raw
        for i in range(n_tensors):
            pos = table_off + i * entry_sz
            name_b, dt, ndim, s0, s1, s2, s3, off, blen = ENTRY_STRUCT.unpack_from(raw, pos)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            self.tensors[name] = (dt, tuple([s0, s1, s2, s3][:ndim]), mv[off : off + blen])

    def _arr(self, name: str, np_dtype: Any) -> np.ndarray:
        _, shape, buf = self.tensors[name]
        return np.frombuffer(buf, dtype=np_dtype).reshape(shape)

    def _u64_vec(self, name: str) -> np.ndarray:
        _, shape, buf = self.tensors[name]
        return np.frombuffer(buf, dtype="<u8").reshape(shape[0])

    @staticmethod
    def _unit_rms(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        x32 = x.astype(np.float32)
        return x32 * (1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps)))

    def _qlinear(self, prefix: str, x: np.ndarray, fwht_sz: int, bent_sz: int = 0) -> np.ndarray:
        dt, (n, k), w_buf = self.tensors[f"{prefix}.weight"]
        assert dt in (DTYPE_I8_VNNI_TILE, DTYPE_U4_TMAC_LUT)
        bias_corr = self._arr(f"{prefix}.bias_corr", np.int32).astype(np.int64)
        act_sc = float(self._arr(f"{prefix}.act_scale", np.float32).reshape(-1)[0])
        eff_sc = self._arr(f"{prefix}.eff_scale", np.float32)
        bias = self._arr(f"{prefix}.bias", np.float32)

        x_in = np.asarray(x, dtype=np.float32).copy()
        if f"{prefix}.pre_sign" in self.tensors:
            ps = self._arr(f"{prefix}.pre_sign", np.float32)
            x_in = x_in * np.tile(ps, k // len(ps))
        elif bent_sz > 1:
            sb = make_bent_sign_f64(k, bent_sz).astype(np.float32)
            x_in = x_in * sb
        x_rot = fwht_blocks_numpy(x_in, fwht_sz) if fwht_sz > 1 else x_in

        x_2d = x_rot.reshape(-1, k)
        if act_sc > 0.0:
            sx = np.float32(max(act_sc, 1e-6))
            u8 = np.clip(np.rint(x_2d / sx) + 128.0, 0.0, 255.0).astype(np.uint8)
            row_eff = eff_sc[None, :]
        else:
            row_sx = np.maximum(np.max(np.abs(x_2d), axis=1, keepdims=True), 1e-6) / np.float32(127.0)
            u8 = np.clip(np.rint(x_2d / row_sx) + 128.0, 0.0, 255.0).astype(np.uint8)
            row_eff = row_sx * eff_sc[None, :]

        if dt == DTYPE_I8_VNNI_TILE:
            n_p16 = (n + 15) & ~15
            k_p4 = (k + 3) & ~3
            tiles = np.frombuffer(w_buf, dtype=np.int8).reshape(n_p16 // 16, k_p4 // 4, 16, 4)
            w_mat = unpack_i8_vnni_tile(tiles, n, k).astype(np.int64)
        else:
            w_mat = unpack_u4_tmac_lut(w_buf, n, k).astype(np.int64)

        acc = u8.astype(np.int64) @ w_mat.T + bias_corr[None, :]
        y = acc.astype(np.float32) * row_eff + bias[None, :]
        return y.reshape(*x_rot.shape[:-1], n)

    def _run_stem(
        self,
        lex_slots: np.ndarray,
        in_vocab: np.ndarray,
        ngram_ids: np.ndarray,
        ortho_ids: np.ndarray,
        ng_signs: np.ndarray | None,
        affix_chain: np.ndarray | None,
        tok_meta: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(stem_cat [M, 256], scout_in [M, 64], u_chain [M, 32])`."""
        m = len(lex_slots)
        lex_raw = self._arr("lex_emb", np.uint8)
        lex_meta = self._u64_vec("lex_meta")
        sc_u16 = ((lex_meta >> np.uint64(48)) & np.uint64(0xFFFF)).astype(np.uint16)
        lex_sc_f16 = sc_u16.view(np.float16)

        inv = (in_vocab > 0).astype(np.float32)[:, None]
        if int(self.meta.get("lex_bits", 8)) == 4:
            e_lex = dequantize_emb_u4_zp8(lex_raw[lex_slots], lex_sc_f16[lex_slots]) * inv
        else:
            e_lex = ((lex_raw[lex_slots].astype(np.int32) - 128).astype(np.float32) * lex_sc_f16[lex_slots].astype(np.float32)[:, None]) * inv

        u_chain = np.zeros((m, 32), dtype=np.float32)
        if bool(self.meta.get("use_affix_rotor", False)) and affix_chain is not None:
            rcs = self._arr("affix_rotor_cs", np.float16).astype(np.float32)
            avec = self._arr("affix_vec", np.float16).astype(np.float32)
            a0 = np.clip(affix_chain[:, 0], 0, rcs.shape[0] - 1)
            ic = np.clip(affix_chain[:, 1], 0, 63)
            ir = np.where(ic > 0, np.minimum(448 + ic, rcs.shape[0] - 1), 0)
            z0, u0 = rcs[a0], avec[a0]
            zi, ui = rcs[ir], avec[ir]
            zc = z0[:, :, 0] * zi[:, :, 0] - z0[:, :, 1] * zi[:, :, 1]
            zs = z0[:, :, 0] * zi[:, :, 1] + z0[:, :, 1] * zi[:, :, 0]
            ef = e_lex[:, 32:].reshape(m, 16, 2)
            rx = zc * ef[:, :, 0] - zs * ef[:, :, 1]
            ry = zs * ef[:, :, 0] + zc * ef[:, :, 1]
            u_chain = u0 + ui
            e_lex = np.concatenate([e_lex[:, :32], np.stack([rx, ry], axis=-1).reshape(m, 32) + u_chain], axis=-1)

        ng_u8 = self._arr("ngram_emb", np.uint8)
        ng_sc = self._arr("ngram_scale", np.float16).astype(np.float32)
        slot_w = self._arr("ngram_slot_w", np.float32)
        ng_raw = (ng_u8[ngram_ids].astype(np.int32) - 128).astype(np.float32) * ng_sc[ngram_ids][..., None]
        nz = (ngram_ids > 0).astype(np.float32)
        if ng_signs is not None:
            nz = nz * ng_signs.astype(np.float32)
        e_ng = np.sum(ng_raw * nz[..., None] * slot_w[None, :, :], axis=1)

        e_ortho = self._arr("ortho_emb", np.float16).astype(np.float32)[ortho_ids & 0xFFF]
        morph_in = e_ng + e_ortho
        dw_w = self._arr("morph_dw_w", np.float32)
        dw_b = self._arr("morph_dw_b", np.float32)
        pad = np.pad(morph_in, ((1, 1), (0, 0)))
        e_morph = np.maximum(0.0, pad[:-2] * dw_w[0] + pad[1:-1] * dw_w[1] + pad[2:] * dw_w[2] + dw_b)

        gw = self._arr("hnet_gate_w", np.float32)
        gb = float(self._arr("hnet_gate_b", np.float32)[0])
        if gw.shape[0] > 65:
            tm = tok_meta.astype(np.float32) if tok_meta is not None else np.hstack([inv, np.zeros((m, gw.shape[0] - 65), np.float32)])
            g_in = np.concatenate([e_morph, tm], axis=-1)
        else:
            g_in = np.concatenate([e_morph, inv], axis=-1)
        g_dot = np.clip(g_in @ gw + gb, -30.0, 30.0)
        gamma = 1.0 / (1.0 + np.exp(-g_dot))
        e_tok = (1.0 - gamma)[:, None] * e_lex + gamma[:, None] * e_morph
        scout_in = e_tok + e_ortho
        stem_cat = self._unit_rms(np.concatenate([e_tok, e_morph, e_ortho, e_ng], axis=-1))
        return stem_cat, scout_in, u_chain

    def _run_scout(self, scout_in: np.ndarray) -> float:
        s_t1 = shift_channels(torch.from_numpy(self._unit_rms(scout_in)).unsqueeze(0), 5, 1, 8).squeeze(0).numpy()
        fc1_bent = 64 if ("scout_fc1.pre_sign" in self.tensors) else 0
        s1 = np.maximum(0.0, self._qlinear("scout_fc1", s_t1, fwht_sz=64, bent_sz=fc1_bent))
        s_t2 = shift_channels(torch.from_numpy(self._unit_rms(s1)).unsqueeze(0), 5, 2, 8).squeeze(0).numpy()
        s2 = s1 + np.maximum(0.0, self._qlinear("scout_fc2", s_t2, fwht_sz=64, bent_sz=64))
        sc_feat = np.concatenate([s2.mean(axis=0), s2.max(axis=0)], axis=0)
        return float(sc_feat @ self._arr("scout_head_w", np.float32) + self._arr("scout_head_b", np.float32)[0])

    def _run_attention(
        self,
        x: np.ndarray,
        pfx: str,
        k_sz: int,
        dil: int,
        r_cos: np.ndarray,
        r_sin: np.ndarray,
        win_mask: np.ndarray,
    ) -> np.ndarray:
        m = x.shape[0]
        h_in = shift_channels(torch.from_numpy(self._unit_rms(x)).unsqueeze(0), k_sz, dil, 32).squeeze(0).numpy()
        qkv = self._qlinear(f"{pfx}.attn_qkv", h_in, fwht_sz=256, bent_sz=0)
        q = qkv[:, :256].reshape(m, 4, 64).transpose(1, 0, 2)
        k = qkv[:, 256:512].reshape(m, 4, 64).transpose(1, 0, 2)
        v = qkv[:, 512:768].reshape(m, 4, 64).transpose(1, 0, 2)

        def _rope(arr: np.ndarray, sc: float) -> np.ndarray:
            p = arr.reshape(4, m, 32, 2)
            ev, od = p[..., 0], p[..., 1]
            return np.stack([(ev * r_cos - od * r_sin) * sc, (ev * r_sin + od * r_cos) * sc], axis=-1).reshape(4, m, 64)

        q = _rope(q, 1.0 / math.sqrt(64.0))
        k = _rope(k, 1.0)
        att_sc = np.where(win_mask[None, :, :], np.matmul(q, k.transpose(0, 2, 1)), -1.0e9)
        att_sc -= np.max(att_sc, axis=-1, keepdims=True)
        att_p = np.exp(att_sc)
        att_p /= np.sum(att_p, axis=-1, keepdims=True)
        ctx = np.matmul(att_p, v).transpose(1, 0, 2).reshape(m, 256)
        return self._qlinear(f"{pfx}.attn_out", self._unit_rms(ctx), fwht_sz=256, bent_sz=0)

    def _run_delta(self, x: np.ndarray, pfx: str, pre_write: bool, per_head_rms: bool) -> np.ndarray:
        m = x.shape[0]
        d_proj = self._qlinear(f"{pfx}.delta_in", self._unit_rms(x), fwht_sz=256, bent_sz=0)
        qd = d_proj[:, :128].reshape(m, 4, 32)
        kd = d_proj[:, 128:256].reshape(m, 4, 32)
        vd = d_proj[:, 256:384].reshape(m, 4, 32)
        gt = d_proj[:, 384:400]
        qh = qd / np.sqrt(np.sum(qd * qd, axis=-1, keepdims=True) + 1e-12)
        kh = kd / np.sqrt(np.sum(kd * kd, axis=-1, keepdims=True) + 1e-12)
        af = 1.0 / (1.0 + np.exp(-np.clip(gt[:, 0:4], -30.0, 30.0)))
        bf = 2.0 / (1.0 + np.exp(-np.clip(gt[:, 4:8], -30.0, 30.0)))
        ab = 1.0 / (1.0 + np.exp(-np.clip(gt[:, 8:12], -30.0, 30.0)))
        bb = 2.0 / (1.0 + np.exp(-np.clip(gt[:, 12:16], -30.0, 30.0)))

        o_sum = np.zeros_like(vd)
        st_f = np.zeros((4, 32, 32), dtype=np.float32)
        for t in range(m):
            if pre_write:
                o_sum[t] += np.einsum("hvk,hk->hv", st_f, qh[t])
            sk = np.einsum("hvk,hk->hv", st_f, kh[t])
            wv = bf[t, :, None] * (vd[t] - af[t, :, None] * sk)
            st_f = af[t, :, None, None] * st_f + wv[:, :, None] * kh[t, :, None, :]
            if not pre_write:
                o_sum[t] += np.einsum("hvk,hk->hv", st_f, qh[t])

        st_b = np.zeros((4, 32, 32), dtype=np.float32)
        for t in range(m - 1, -1, -1):
            if pre_write:
                o_sum[t] += np.einsum("hvk,hk->hv", st_b, qh[t])
            sk = np.einsum("hvk,hk->hv", st_b, kh[t])
            wv = bb[t, :, None] * (vd[t] - ab[t, :, None] * sk)
            st_b = ab[t, :, None, None] * st_b + wv[:, :, None] * kh[t, :, None, :]
            if not pre_write:
                o_sum[t] += np.einsum("hvk,hk->hv", st_b, qh[t])

        d_norm = self._unit_rms(o_sum).reshape(m, 128) if per_head_rms else self._unit_rms(o_sum.reshape(m, 128))
        return self._qlinear(f"{pfx}.delta_out", d_norm, fwht_sz=128, bent_sz=0)

    def _score_crf(
        self,
        h_rms: np.ndarray,
        proj_prefix: str,
        morph_prefix: str,
        u_chain: np.ndarray,
        att_bits: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        m = h_rms.shape[0]
        c_dim = int(self.meta["num_labels"])
        w_dim = int(self.meta["max_span"])
        ds = int(self.meta["d_span"])
        crf_mode = str(self.meta.get("crf_mode", "a8_morph416"))
        hp = self._qlinear(proj_prefix, h_rms, fwht_sz=256, bent_sz=0)

        uw_off = 2 * c_dim + 1
        qs_off = uw_off + w_dim * c_dim
        ke_off = qs_off + c_dim * ds
        u_s = hp[:, 0:c_dim]
        u_e = hp[:, c_dim : 2 * c_dim]
        psi_o = hp[:, 2 * c_dim]
        u_w = hp[:, uw_off:qs_off].reshape(m, w_dim, c_dim)
        qs = hp[:, qs_off:ke_off].reshape(m, c_dim, ds)
        ke = hp[:, ke_off : ke_off + c_dim * ds].reshape(m, c_dim, ds)
        scale_ds = np.float32(1.0 / math.sqrt(float(ds)))

        if crf_mode == "standard_nofold":
            psi_span = np.full((m, w_dim, c_dim), -1.0e4, dtype=np.float32)
            for d in range(w_dim):
                lim = m - d
                if lim <= 0:
                    break
                dot = np.sum(qs[:lim] * ke[d : d + lim], axis=-1) * scale_ds
                psi_span[:lim, d, :] = u_s[:lim] + u_e[d : d + lim] + u_w[:lim, d, :] + dot
            return psi_span, psi_o

        if crf_mode == "a8_morph416":
            w_byp = self._arr(f"{morph_prefix}.morph_bypass", np.float16).astype(np.float32)
            byp_in = np.concatenate([u_chain.astype(np.float32), att_bits.astype(np.float32)], axis=-1)
            z_t = hp[:, 384:400] + byp_in @ w_byp.T
            z_shift = z_t - np.max(z_t, axis=-1, keepdims=True)
            ez = np.exp(z_shift)
            p_t = ez / np.sum(ez, axis=-1, keepdims=True)
            r_R = hp[:, 400:408]
            r_L = hp[:, 408:416]

            mu_raw = self._arr(f"{morph_prefix}.mu_raw", np.float32)
            mu = np.log1p(np.exp(-np.abs(mu_raw))) + np.maximum(mu_raw, 0.0)
            mu = mu * (15.0 / np.maximum(np.mean(mu, axis=-1, keepdims=True), 1e-4))
            gamma_adj = self._arr(f"{morph_prefix}.gamma_adj", np.float32)
            beta_L_raw = self._arr(f"{morph_prefix}.beta_L", np.float32)
            beta_R_raw = self._arr(f"{morph_prefix}.beta_R", np.float32)
            beta_L = np.log1p(np.exp(-np.abs(beta_L_raw))) + np.maximum(beta_L_raw, 0.0)
            beta_R = np.log1p(np.exp(-np.abs(beta_R_raw))) + np.maximum(beta_R_raw, 0.0)
            alpha_att_in = self._arr(f"{morph_prefix}.alpha_att_in", np.float32)
            beta_att_extL = self._arr(f"{morph_prefix}.beta_att_extL", np.float32)
            beta_att_extR = self._arr(f"{morph_prefix}.beta_att_extR", np.float32)
            delta_clitic = self._arr(f"{morph_prefix}.delta_clitic", np.float32)
            v_role = self._arr(f"{morph_prefix}.v_role", np.float32)

            att_p = np.clip(np.rint(att_bits[:, 0]).astype(np.int64), 0, 1)
            att_n = np.clip(np.rint(att_bits[:, 1]).astype(np.int64), 0, 1)

            if m > 1:
                prod = p_t[:-1, :15] * p_t[1:, :15]
                u_adj = np.log(np.maximum(prod @ mu.T + 0.02, 1e-5))
                role_adj = (r_R[:-1] * r_L[1:]) @ v_role.T
                att_in = alpha_att_in[:, att_n[:-1]].T
                a_adj = gamma_adj[None, :] * u_adj + role_adj + att_in
                sp_a = np.log1p(np.exp(-np.abs(a_adj))) + np.maximum(a_adj, 0.0)
                p_pref = np.vstack([np.zeros((1, c_dim), np.float32), np.cumsum(a_adj, axis=0)])
                pen_L = np.vstack([np.zeros((1, c_dim), np.float32), sp_a]) * beta_L[None, :]
                pen_R = np.vstack([sp_a, np.zeros((1, c_dim), np.float32)]) * beta_R[None, :]
                p_next_nn = np.append(p_t[1:, 15], np.float32(0.0))
                clitic_R = delta_clitic[None, :] * att_bits[:, 1:2].astype(np.float32) * p_next_nn[:, None]
            else:
                p_pref = np.zeros((1, c_dim), np.float32)
                pen_L = np.zeros((1, c_dim), np.float32)
                pen_R = np.zeros((1, c_dim), np.float32)
                clitic_R = np.zeros((1, c_dim), np.float32)

            u_s_new = u_s - pen_L + beta_att_extL[:, att_p].T
            u_e_new = u_e - pen_R + beta_att_extR[:, att_n].T + clitic_R
            psi_span = np.full((m, w_dim, c_dim), -1.0e4, dtype=np.float32)
            for d in range(w_dim):
                lim = m - d
                if lim <= 0:
                    break
                dot = np.sum(qs[:lim] * ke[d : d + lim], axis=-1) * scale_ds
                coh = p_pref[d : d + lim] - p_pref[:lim]
                psi_span[:lim, d, :] = u_s_new[:lim] + u_e_new[d : d + lim] + u_w[:lim, d, :] + dot + coh
            return psi_span, psi_o

        raise NotImplementedError(f"Reference crf_mode={crf_mode!r} not implemented")

    def forward_chunk(
        self,
        lex_slots: np.ndarray,
        in_vocab: np.ndarray,
        ngram_ids: np.ndarray,
        ortho_ids: np.ndarray,
        ng_signs: np.ndarray | None = None,
        affix_chain: np.ndarray | None = None,
        tok_meta: np.ndarray | None = None,
        att_bits: np.ndarray | None = None,
        bypass_scout: bool = True,
        mode: str = "pii",
    ) -> dict[str, Any]:
        """Run exact-int reference forward pass + Viterbi decode on a single chunk."""
        m = len(lex_slots)
        if m == 0:
            return {"skipped": True, "scout_logit": -100.0, "spans": [], "spans_ner": []}

        stem_cat, scout_in, u_chain = self._run_stem(
            lex_slots, in_vocab, ngram_ids, ortho_ids, ng_signs, affix_chain, tok_meta
        )
        scout_logit = self._run_scout(scout_in)
        thr = float(self.meta["ner_gate_threshold"] if mode == "ner" else self.meta["gate_threshold"])
        if not bypass_scout and thr > -50.0 and scout_logit < thr:
            return {"skipped": True, "scout_logit": scout_logit, "spans": [], "spans_ner": []}

        x = self._qlinear("stem_proj", stem_cat, fwht_sz=256, bent_sz=256)
        pre_write = bool(self.meta.get("delta_pre_write_read", True))
        per_head_rms = bool(self.meta.get("delta_per_head_rms", True))

        inv_f = 1.0 / (float(self.meta["rope_theta"]) ** (np.arange(32, dtype=np.float32) * 2.0 / 64.0))
        ang = np.arange(m, dtype=np.float32)[:, None] * inv_f[None, :]
        r_cos, r_sin = np.cos(ang)[None, :, :], np.sin(ang)[None, :, :]
        pos = np.arange(m)
        win_mask = np.abs(pos[None, :] - pos[:, None]) <= int(self.meta["window_radius"])

        for idx in range(int(self.meta["n_layers"])):
            pfx = f"layers.{idx}"
            k_sz = int(self.meta["layer_kernels"][idx])
            dil = int(self.meta["layer_dilations"][idx])
            x = x + self._run_attention(x, pfx, k_sz, dil, r_cos, r_sin, win_mask)
            if f"{pfx}.delta_in.weight" in self.tensors:
                x = x + self._run_delta(x, pfx, pre_write, per_head_rms)
            ff_up = np.clip(self._qlinear(f"{pfx}.ffn_up", self._unit_rms(x), fwht_sz=256, bent_sz=0), 0.0, 6.0)
            x = x + self._qlinear(f"{pfx}.ffn_down", self._unit_rms(ff_up), fwht_sz=256, bent_sz=256)

        h_rms = self._unit_rms(x)
        ab = att_bits if att_bits is not None else np.zeros((m, 2), dtype=np.float32)
        psi_span, psi_o = self._score_crf(h_rms, "crf_proj", "pii_morph", u_chain, ab)
        spans_pii = viterbi_decode_chunk(psi_span, psi_o, self._arr("crf_trans", np.float32), m)

        psi_span_ner, psi_o_ner = self._score_crf(h_rms, "crf_ner_proj", "ner_morph", u_chain, ab)
        spans_ner = viterbi_decode_chunk(psi_span_ner, psi_o_ner, self._arr("ner_crf_trans", np.float32), m)

        return {
            "skipped": False,
            "scout_logit": scout_logit,
            "psi_span": psi_span,
            "psi_o": psi_o,
            "psi_span_ner": psi_span_ner,
            "psi_o_ner": psi_o_ner,
            "spans": spans_pii,
            "spans_ner": spans_ner,
        }

    def encode_and_forward_text(
        self,
        text: str,
        *,
        bypass_scout: bool = True,
        mode: str = "pii",
    ) -> dict[str, Any]:
        """Tokenize `text` using the `.fln`-embedded Katana lexicon + Unicode tables and run `forward_chunk`."""
        from . import katana_lexicon as kv

        aux = kv.KatanaAuxTables(
            cjk_lo=self._arr("u2_cjk_lo", "<u2"),
            cjk_hi=self._arr("u2_cjk_hi", np.uint8),
            exta_start=self._arr("u2_exta_start", "<u2"),
            exta_rad=self._arr("u2_exta_rad", np.uint8),
            nfd_cp=self._arr("u2_nfd_cp", "<u2"),
            nfd_base=self._arr("u2_nfd_base", "<u2"),
            nfd_mark=self._arr("u2_nfd_mark", np.uint8),
        )
        ic_map: dict[tuple[int, ...], int] = {}
        if "inner_chain_keys" in self.tensors:
            ick = self._arr("inner_chain_keys", np.int32).view(np.uint32)
            for idx, k in enumerate(ick.tolist()):
                if int(k) != 0:
                    ic_map[kv.unpack_inner_chain_key_u32(int(k))] = idx + 1
        pilots_u8 = self._arr("mphf_pilots_u8", np.uint8)
        lex_meta = self._u64_vec("lex_meta")
        affix_lut = self._u64_vec("affix_lut")
        m61_base = int(self._u64_vec("m61_base_u64")[0])
        lex_obj = kv.KatanaRootLexicon(
            m61_base=m61_base,
            num_buckets=int(len(pilots_u8)),
            num_slots=int(len(lex_meta)),
            pilots_u8=pilots_u8,
            lex_meta=lex_meta,
            affix_lut=affix_lut,
            inner_chain_map=ic_map,
        )

        max_m = int(self.meta.get("max_chunk_tokens", 192))
        toks = kv.scan_tokens_v020(text, aux)[:max_m]
        vlen = len(toks)
        if vlen == 0:
            return {"valid_len": 0, "skipped": True, "scout_logit": -100.0, "spans": [], "spans_ner": []}

        lx = np.zeros(vlen, np.int64)
        iv = np.zeros(vlen, np.uint8)
        sp = np.zeros(vlen, np.uint8)
        ng = np.zeros((vlen, 12), np.int64)
        s12 = np.zeros(vlen, np.uint16)
        or12 = np.zeros(vlen, np.int64)
        aff = np.zeros((vlen, 2), np.int64)
        tm = np.zeros((vlen, 5), np.float32)
        ab = np.zeros((vlen, 2), np.float32)

        for ti, (ts, te, ngs, sgn12, oid14) in enumerate(toks):
            sl, hit, is_sp, a0, icid, slen, _ = lex_obj.lookup_token(text[ts:te], oid14)
            sb2 = kv.stem_len_to_bin2(slen)
            ap = (oid14 >> 12) & 1
            an = (oid14 >> 13) & 1
            o12 = oid14 & 0xFFF
            cas = o12 & 0x7
            lx[ti] = sl
            iv[ti] = 1 if hit else 0
            sp[ti] = 1 if is_sp else 0
            ng[ti] = ngs
            s12[ti] = sgn12
            or12[ti] = o12
            aff[ti] = [a0, icid]
            tm[ti] = [
                float(iv[ti] & (1 - sp[ti])),
                float(iv[ti] & sp[ti]),
                float(cas in (2, 4)),
                float(cas == 3),
                float(sb2) / 3.0,
            ]
            ab[ti] = [float(ap), float(an)]

        sgn_f = 1.0 - 2.0 * ((s12[:, None] >> np.arange(12, dtype=np.uint16)) & 1).astype(np.float32)
        out = self.forward_chunk(
            lx,
            iv,
            ng,
            or12,
            ng_signs=sgn_f,
            affix_chain=aff,
            tok_meta=tm,
            att_bits=ab,
            bypass_scout=bypass_scout,
            mode=mode,
        )
        out["valid_len"] = vlen
        return out


def build_v020_smoke_test_fln(
    out_path: Path,
    *,
    use_int4: bool = False,
    seed: int = 2026,
) -> tuple[FlashV020SemiCRF, dict[str, Any], int]:
    """Build a compact deterministic v0.2.0 Katana model and export `.fln`."""
    from . import katana_lexicon as kv

    torch.manual_seed(seed)
    m61_base = 0x13779B97F4A7C15D
    stems = [("иван", 0x0003), ("петров", 0x0003), ("москв", 0x0005), ("john", 0x0001), ("berlin", 0x0001)]
    aff_entries = [
        (kv.affix_key(kv.m61_hash_str("а", m61_base), 1, 1), 1, 0, 0x0002),
        (kv.affix_key(kv.m61_hash_str("у", m61_base), 1, 1), 2, 0, 0x0002),
        (kv.affix_key(kv.m61_hash_str("е", m61_base), 1, 1), 3, 0, 0x0004),
    ]
    affix_lut = kv.build_cuckoo_affix_lut(aff_entries)
    lex = kv.KatanaRootLexicon.build_u8_ptrhash(
        stems,
        m61_base=m61_base,
        affix_lut=affix_lut,
        inner_chain_map={},
        num_buckets=64,
        num_slots=256,
    )
    aux = kv.KatanaAuxTables.from_tables_dir()

    cfg = FlashV020Config(
        n_layers=2,
        delta_layers=(1,),
        pre_write_delta=False,
        per_head_delta_rms=True,
        layer_kernels=(3, 5),
        layer_dilations=(1, 1),
        mphf_slots=lex.num_slots,
        mphf_buckets=lex.num_buckets,
        crf_mode="a8_morph416",
        lex_dropout=0.0,
        dropout=0.0,
        quant_mode="int4_tmac" if use_int4 else "int8_vnni",
    )
    m = FlashV020SemiCRF(cfg).eval()
    mphf_data = {
        "m61_base": lex.m61_base,
        "pilots_u8": lex.pilots_u8,
        "lex_meta": lex.lex_meta,
        "affix_lut": lex.affix_lut,
    }
    sz = export_v020_to_fln(
        m,
        mphf_data,
        default_katana_tables_dir(),
        Path(out_path),
        use_int4=use_int4,
    )
    return m, {"lexicon": lex, "aux": aux, "mphf_data": mphf_data}, sz
