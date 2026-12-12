"""Single-file `.fln` exporter (`FLNR\x01\x00\x00\x00`), activation calibration, and Python reference engine."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .config import FlashConfig
from .modeling import FlashDeltaSemiCRF, shift_channels
from .quant_algebra import (
    HadamardQuantLinear,
    dequantize_emb_u4_zp8,
    fwht_blocks,
    fwht_blocks_numpy,
    pack_i8_vnni_tile,
    pack_u4_tmac_lut,
    quantize_emb_u4_zp8,
    unpack_i8_vnni_tile,
)
from .semi_crf import stitch_document_chunks, viterbi_decode_chunk
from .tokenizer import NUM_NGRAMS, PtrHashTable, default_u2_aux_tables, encode_text_with_mphf
from .u2_stem import U2AuxTables

FLN_MAGIC = b"FLNR\x01\x00\x00\x00"
HEADER_STRUCT = struct.Struct("<IIIIQQQQQ")  # 56 bytes (+ 8B magic = 64B header)
ENTRY_STRUCT = struct.Struct("<40sII4IQQ")    # 80 bytes per tensor directory entry

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_I32 = 2
DTYPE_U16 = 3
DTYPE_U8 = 4
DTYPE_I8_VNNI_TILE = 5
DTYPE_U4_TMAC_LUT = 6

U2_AUX_TENSOR_SPECS: tuple[tuple[str, int, int], ...] = (
    ("u2_cjk_lo", 20992 * 2, DTYPE_U16),    # 41,984 B
    ("u2_cjk_hi", 10496, DTYPE_U8),         # 10,496 B
    ("u2_exta_start", 222 * 2, DTYPE_U16),  #    444 B
    ("u2_exta_rad", 222, DTYPE_U8),         #    222 B
    ("u2_nfd_cp", 1128 * 2, DTYPE_U16),     #  2,256 B
    ("u2_nfd_base", 1128 * 2, DTYPE_U16),   #  2,256 B
    ("u2_nfd_mark", 1128, DTYPE_U8),        #  1,128 B
)


def _align64(n: int) -> int:
    return (n + 63) & ~63


def bent_sign_vector(block: int) -> np.ndarray:
    """Maiorana-McFarland sign code s(k) = (-1)^{k0k1 ^ k2k3 ^ ...} (b=256: 4 pairs, b=64: 3 pairs).

    b=128 has no bent function; we use the semi-bent concatenation [s64, s64] (|H s| in {0, sqrt2}),
    exactly matching the Rust engine's `apply_bent_sign_inplace`.
    """
    if block == 128:
        return np.tile(bent_sign_vector(64), 2)
    pairs = {256: 4, 64: 3}[block]
    k = np.arange(block)
    par = np.zeros(block, dtype=np.int64)
    for b in range(pairs):
        par ^= ((k >> (2 * b)) & 1) & ((k >> (2 * b + 1)) & 1)
    return np.where(par != 0, -1.0, 1.0).astype(np.float32)


class FlnWriter:
    """Write 64-byte aligned `.fln` model bundles."""

    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_tensor(self, name: str, arr: np.ndarray, dtype_code: int, logical_shape: tuple[int, ...] | None = None) -> None:
        if len(name.encode("utf-8")) > 40:
            raise ValueError(f"Tensor name exceeds 40 bytes: {name!r}")
        shape = tuple(int(d) for d in (logical_shape if logical_shape is not None else arr.shape))
        self.tensors.append((name, dtype_code, shape, np.ascontiguousarray(arr).tobytes()))

    def write(self, path: Path) -> int:
        meta_bytes = json.dumps(self.metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        json_offset = 64
        table_offset = _align64(json_offset + len(meta_bytes))
        n_tensors = len(self.tensors)
        data_offset = _align64(table_offset + n_tensors * 80)

        cur_off = data_offset
        entries = bytearray()
        for name, dtype_code, shape, raw in self.tensors:
            ndim = len(shape)
            s = list(shape) + [0] * (4 - ndim)
            name_b = name.encode("utf-8").ljust(40, b"\x00")
            entries.extend(ENTRY_STRUCT.pack(name_b, dtype_code, ndim, s[0], s[1], s[2], s[3], cur_off, len(raw)))
            cur_off = _align64(cur_off + len(raw))

        total_size = cur_off
        header = HEADER_STRUCT.pack(64, 0, n_tensors, 80, json_offset, len(meta_bytes), table_offset, data_offset, 0)

        out = bytearray(total_size)
        out[0:8] = FLN_MAGIC
        out[8:64] = header
        out[json_offset : json_offset + len(meta_bytes)] = meta_bytes
        out[table_offset : table_offset + len(entries)] = entries
        for entry_i, (_, _, _, raw) in enumerate(self.tensors):
            off = struct.unpack_from("<Q", entries, entry_i * 80 + 64)[0]
            out[off : off + len(raw)] = raw

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(out)
        return total_size


def _quantize_emb_u8_zp128(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [V, D] fp32 matrix to uint8 (zp=128) + float16 row scales."""
    w_f = np.asarray(w, dtype=np.float32)
    sc = (np.max(np.abs(w_f), axis=-1) / 127.0).astype(np.float16)
    sc_safe = np.where(sc.astype(np.float32) > 0.0, sc.astype(np.float32), 1.0)[:, None]
    u8 = np.clip(np.rint(w_f / sc_safe) + 128.0, 0.0, 255.0).astype(np.uint8)
    u8[sc.astype(np.float32) == 0.0] = 128
    return u8, sc


def _add_quant_linear(writer: FlnWriter, prefix: str, mod: HadamardQuantLinear, use_int4: bool = False) -> None:
    w_np = mod.weight.detach().cpu().float().numpy()
    if mod.fwht_block_size > 1:
        w_np = fwht_blocks_numpy(w_np, mod.fwht_block_size)
    n, k = w_np.shape
    act_sc = float(mod.act_scale.detach().cpu().item())

    if use_int4:
        w_scale = np.maximum(np.max(np.abs(w_np), axis=-1), 1e-6).astype(np.float32) / 7.0
        w_i4 = np.clip(np.rint(w_np / w_scale[:, None]), -8.0, 7.0).astype(np.int8)
        packed, bias_corr = pack_u4_tmac_lut(w_i4)
        writer.add_tensor(f"{prefix}.weight", packed, DTYPE_U4_TMAC_LUT, logical_shape=(n, k))
    else:
        w_scale = np.maximum(np.max(np.abs(w_np), axis=-1), 1e-6).astype(np.float32) / 127.0
        w_i8 = np.clip(np.rint(w_np / w_scale[:, None]), -127.0, 127.0).astype(np.int8)
        packed, bias_corr = pack_i8_vnni_tile(w_i8)
        writer.add_tensor(f"{prefix}.weight", packed, DTYPE_I8_VNNI_TILE, logical_shape=(n, k))

    sx = act_sc if act_sc > 0.0 else 1.0
    eff_scale = (sx * w_scale).astype(np.float32)
    writer.add_tensor(f"{prefix}.bias_corr", bias_corr.astype(np.int32), DTYPE_I32)
    writer.add_tensor(f"{prefix}.act_scale", np.array([act_sc], dtype=np.float32), DTYPE_F32)
    writer.add_tensor(f"{prefix}.eff_scale", eff_scale, DTYPE_F32)
    b_np = mod.bias.detach().cpu().float().numpy() if mod.bias is not None else np.zeros((n,), dtype=np.float32)
    writer.add_tensor(f"{prefix}.bias", b_np.astype(np.float32), DTYPE_F32)


@torch.no_grad()
def build_act_scale_calib_batches(
    rows: Sequence[dict[str, Any]],
    mphf: PtrHashTable,
    cfg: FlashConfig,
    max_batches: int = 24,
    batch_size: int = 48,
    u2_aux: U2AuxTables | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build tokenized calibration batches for static rotated activation scale estimation."""
    lex_l, inv_l, ng_l, or_l, vl_l = [], [], [], [], []
    max_m = cfg.max_chunk_tokens
    aux = (u2_aux if u2_aux is not None else default_u2_aux_tables()) if cfg.stem_mode == "u2" else None
    for row in rows:
        txt = str(row.get("text", ""))
        if not txt:
            continue
        enc = encode_text_with_mphf(
            txt,
            mphf,
            max_words=cfg.max_chunk_tokens,
            stride=cfg.stride_tokens,
            stem_mode=cfg.stem_mode,
            u2_aux=aux,
            ngram_vocab_size=cfg.ngram_vocab_size,
        )
        for ci in range(enc["num_chunks"]):
            vl = int(enc["valid_lens"][ci])
            if vl <= 0:
                continue
            lx = np.zeros((max_m,), dtype=np.int64)
            iv = np.zeros((max_m,), dtype=np.uint8)
            ng = np.zeros((max_m, NUM_NGRAMS), dtype=np.int64)
            od = np.zeros((max_m,), dtype=np.int64)
            lx[:vl] = enc["lex_slots"][ci, :vl]
            iv[:vl] = enc["in_vocab"][ci, :vl]
            ng[:vl] = enc["ngram_ids"][ci, :vl]
            od[:vl] = enc["ortho_ids"][ci, :vl]
            lex_l.append(lx)
            inv_l.append(iv)
            ng_l.append(ng)
            or_l.append(od)
            vl_l.append(vl)
            if len(vl_l) >= max_batches * batch_size:
                break
        if len(vl_l) >= max_batches * batch_size:
            break

    batches = []
    for st in range(0, len(vl_l), batch_size):
        en = min(len(vl_l), st + batch_size)
        ml = max(vl_l[st:en])
        batches.append((
            torch.from_numpy(np.stack(lex_l[st:en], axis=0)[:, :ml]),
            torch.from_numpy(np.stack(inv_l[st:en], axis=0)[:, :ml]),
            torch.from_numpy(np.stack(ng_l[st:en], axis=0)[:, :ml]),
            torch.from_numpy(np.stack(or_l[st:en], axis=0)[:, :ml]),
            torch.tensor(vl_l[st:en], dtype=torch.int32),
        ))
    return batches


@torch.no_grad()
def calibrate_static_act_scales(
    model: FlashDeltaSemiCRF,
    calib_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    percentile_clip: float = 0.9997,
    headroom: float = 1.03,
) -> None:
    """Calibrate per-layer FWHT-rotated activation scales using percentile clipping."""
    was_training = model.training
    model.eval()
    rec: dict[HadamardQuantLinear, list[torch.Tensor]] = {
        m: [] for m in model.modules() if isinstance(m, HadamardQuantLinear)
    }
    handles = []
    for mod in rec:
        def _hook(m: HadamardQuantLinear, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().float()
            x_rot = fwht_blocks(x, m.fwht_block_size) if (m.pre_fwht and m.fwht_block_size > 1) else x
            rec[m].append(x_rot.abs().reshape(-1).cpu())
        handles.append(mod.register_forward_pre_hook(_hook))

    try:
        for lx, iv, ng, od, vl in calib_batches:
            model(lx.to(device), iv.to(device), ng.to(device), od.to(device), vl.to(device))
    finally:
        for h in handles:
            h.remove()

    for mod, chunks in rec.items():
        if not chunks:
            continue
        vals = torch.cat(chunks, dim=0)
        if vals.numel() > 2_000_000:
            step = max(1, vals.numel() // 2_000_000)
            vals = vals[::step]
        q_val = float(torch.quantile(vals, percentile_clip).item())
        mod.act_scale.fill_(max(q_val * headroom / 127.0, 1e-6))

    if was_training:
        model.train()


def export_model_to_fln(
    model: FlashDeltaSemiCRF,
    mphf: PtrHashTable,
    out_path: Path,
    use_int4: bool = False,
    keep_heads_int8: bool | None = None,
    u2_tables_dir: Path | None = None,
) -> int:
    """Export trained FlashDeltaSemiCRF + PtrHash MPHF (+ U2-Stem v2 tables if `u2`) to `.fln`."""
    m = model.cpu().eval()
    cfg = m.cfg
    eff_keep_heads_int8 = cfg.keep_heads_int8 if keep_heads_int8 is None else bool(keep_heads_int8)
    head_int4 = use_int4 and (not eff_keep_heads_int8)

    meta = cfg.to_dict()
    meta["num_buckets"] = int(mphf.num_buckets)
    meta["num_slots"] = int(mphf.num_slots)
    meta["quant_mode"] = "int4_tmac" if use_int4 else "int8_vnni"
    meta["keep_heads_int8"] = eff_keep_heads_int8
    meta["lex_quant"] = "u4_zp8" if cfg.lex_bits == 4 else "u8_zp128"
    if cfg.stem_mode == "u2":
        meta["u2_stem_version"] = 2

    writer = FlnWriter(meta)
    writer.add_tensor("mphf_pilots", mphf.pilots.astype(np.uint16), DTYPE_U16)
    writer.add_tensor("lex_fp", mphf.slot_fps.astype(np.int32), DTYPE_I32)

    lex_w = m.stem.lex_emb.weight.detach().numpy()
    if cfg.lex_bits == 4:
        lex_packed, lex_sc = quantize_emb_u4_zp8(lex_w)
        writer.add_tensor("lex_emb", lex_packed, DTYPE_U8)
        writer.add_tensor("lex_scale", lex_sc, DTYPE_F16)
    else:
        lex_u8, lex_sc = _quantize_emb_u8_zp128(lex_w)
        writer.add_tensor("lex_emb", lex_u8, DTYPE_U8)
        writer.add_tensor("lex_scale", lex_sc, DTYPE_F16)

    ng_u8, ng_sc = _quantize_emb_u8_zp128(m.stem.ngram_emb.weight.detach().numpy())
    writer.add_tensor("ngram_emb", ng_u8, DTYPE_U8)
    writer.add_tensor("ngram_scale", ng_sc, DTYPE_F16)
    writer.add_tensor("ngram_slot_w", m.stem.ngram_slot_w.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("ortho_emb", m.stem.ortho_emb.weight.detach().numpy().astype(np.float16), DTYPE_F16)

    dw_w = m.stem.morph_dw.weight.detach().numpy().squeeze(1).T.astype(np.float32)  # [3, d_ngram]
    writer.add_tensor("morph_dw_w", dw_w, DTYPE_F32)
    writer.add_tensor("morph_dw_b", m.stem.morph_dw.bias.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("hnet_gate_w", m.stem.hnet_gate.weight.detach().numpy().squeeze(0).astype(np.float32), DTYPE_F32)
    writer.add_tensor("hnet_gate_b", m.stem.hnet_gate.bias.detach().numpy().astype(np.float32), DTYPE_F32)

    if cfg.stem_mode == "u2":
        tdir = Path(u2_tables_dir) if u2_tables_dir is not None else (Path(__file__).resolve().parent / "tables")
        raw_total = 0
        for tname, expected_bytes, dt_code in U2_AUX_TENSOR_SPECS:
            raw_b = (tdir / f"{tname}.bin").read_bytes()
            if len(raw_b) != expected_bytes:
                raise ValueError(f"U2 table '{tname}.bin' size mismatch: got {len(raw_b)} B, expected {expected_bytes} B")
            raw_total += len(raw_b)
            np_dt = np.uint16 if dt_code == DTYPE_U16 else np.uint8
            writer.add_tensor(tname, np.frombuffer(raw_b, dtype=np_dt), dt_code)
        if raw_total != 58786:
            raise ValueError(f"Unexpected U2 auxiliary table byte sum: {raw_total}")

    _add_quant_linear(writer, "scout_fc1", m.scout.fc1, use_int4=head_int4)
    _add_quant_linear(writer, "scout_fc2", m.scout.fc2, use_int4=head_int4)
    writer.add_tensor("scout_head_w", m.scout.head.weight.detach().numpy().squeeze(0).astype(np.float32), DTYPE_F32)
    writer.add_tensor("scout_head_b", m.scout.head.bias.detach().numpy().astype(np.float32), DTYPE_F32)

    _add_quant_linear(writer, "stem_proj", m.stem.stem_proj, use_int4=use_int4)

    for idx, layer in enumerate(m.layers):
        pfx = f"layers.{idx}"
        _add_quant_linear(writer, f"{pfx}.attn_qkv", layer.attn.attn_qkv, use_int4=use_int4)
        _add_quant_linear(writer, f"{pfx}.attn_out", layer.attn.attn_out, use_int4=use_int4)
        if layer.delta is not None:
            _add_quant_linear(writer, f"{pfx}.delta_in", layer.delta.in_proj, use_int4=use_int4)
            _add_quant_linear(writer, f"{pfx}.delta_out", layer.delta.out_proj, use_int4=use_int4)
        _add_quant_linear(writer, f"{pfx}.ffn_up", layer.ffn.up, use_int4=use_int4)
        _add_quant_linear(writer, f"{pfx}.ffn_down", layer.ffn.down, use_int4=use_int4)

    _add_quant_linear(writer, "crf_proj", m.crf_proj, use_int4=head_int4)
    writer.add_tensor("width_emb", m.width_emb.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("crf_trans", m.crf_trans.detach().numpy().astype(np.float32), DTYPE_F32)

    _add_quant_linear(writer, "crf_ner_proj", m.crf_ner_proj, use_int4=head_int4)
    writer.add_tensor("ner_width_emb", m.ner_width_emb.detach().numpy().astype(np.float32), DTYPE_F32)
    writer.add_tensor("ner_crf_trans", m.ner_crf_trans.detach().numpy().astype(np.float32), DTYPE_F32)

    return writer.write(out_path)


class FlnReferenceEngine:
    """Pure Python+NumPy `.fln` reference interpreter matching native Rust numerical behavior."""

    def __init__(self, fln_path: Path) -> None:
        raw = Path(fln_path).read_bytes()
        if raw[:8] != FLN_MAGIC:
            raise ValueError(f"Invalid .fln magic in {fln_path}")
        _, _, n_tensors, entry_sz, json_off, json_len, table_off, _, _ = HEADER_STRUCT.unpack_from(raw, 8)
        self.meta: dict[str, Any] = json.loads(raw[json_off : json_off + json_len].decode("utf-8"))
        self.cfg = FlashConfig.from_dict(self.meta)

        self.tensors: dict[str, tuple[int, tuple[int, ...], memoryview]] = {}
        mv = memoryview(raw)
        self._raw = raw
        for i in range(n_tensors):
            pos = table_off + i * entry_sz
            name_b, dt, ndim, s0, s1, s2, s3, off, blen = ENTRY_STRUCT.unpack_from(raw, pos)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            shape = tuple([s0, s1, s2, s3][:ndim])
            self.tensors[name] = (dt, shape, mv[off : off + blen])

        if "u2_cjk_lo" in self.tensors:
            self.stem_mode = "u2"
            self.cfg.stem_mode = "u2"
            self.u2_aux: U2AuxTables | None = U2AuxTables(
                cjk_lo=self._arr("u2_cjk_lo", np.uint16),
                cjk_hi=self._arr("u2_cjk_hi", np.uint8),
                exta_start=self._arr("u2_exta_start", np.uint16),
                exta_rad=self._arr("u2_exta_rad", np.uint8),
                nfd_cp=self._arr("u2_nfd_cp", np.uint16),
                nfd_base=self._arr("u2_nfd_base", np.uint16),
                nfd_mark=self._arr("u2_nfd_mark", np.uint8),
            )
        else:
            self.stem_mode = "v1"
            self.cfg.stem_mode = "v1"
            self.u2_aux = None

        _, lex_shape, _ = self.tensors["lex_emb"]
        self.is_lex_u4 = len(lex_shape) == 2 and lex_shape[1] == (self.cfg.d_lex // 2)
        if self.is_lex_u4:
            self.cfg.lex_bits = 4

        self.mphf = PtrHashTable(
            num_buckets=int(self.meta.get("num_buckets", self.cfg.mphf_buckets)),
            num_slots=int(self.meta.get("num_slots", self.cfg.mphf_slots)),
            pilots=self._arr("mphf_pilots", np.uint16),
            slot_fps=self._arr("lex_fp", np.int32),
            slot_vocab_idx=np.full((int(self.meta.get("num_slots", self.cfg.mphf_slots)),), -1, dtype=np.int32),
        )

    def _arr(self, name: str, np_dtype: Any) -> np.ndarray:
        _, shape, buf = self.tensors[name]
        return np.frombuffer(buf, dtype=np_dtype).reshape(shape)

    def _f32(self, name: str) -> np.ndarray:
        return self._arr(name, np.float32)

    def _f16_as_f32(self, name: str) -> np.ndarray:
        return self._arr(name, np.float16).astype(np.float32)

    def _qlinear(self, prefix: str, x: np.ndarray) -> np.ndarray:
        dt, (n, k), w_buf = self.tensors[f"{prefix}.weight"]
        bias_corr = self._arr(f"{prefix}.bias_corr", np.int32)
        act_sc = float(self._f32(f"{prefix}.act_scale").reshape(-1)[0])
        eff_sc = self._f32(f"{prefix}.eff_scale")
        sx = act_sc if act_sc > 0.0 else 1.0
        w_scale = eff_sc / sx
        bias = self._f32(f"{prefix}.bias")

        fwht_sz = self._fwht_size_for(prefix, k)
        x_in = np.asarray(x, dtype=np.float32)
        if f"{prefix}.pre_sign" in self.tensors:
            ps = self._f32(f"{prefix}.pre_sign").reshape(-1)
            x_in = x_in * np.tile(ps, k // ps.shape[0])
        elif self._is_bent_target(prefix):
            x_in = x_in * np.tile(bent_sign_vector(fwht_sz), k // fwht_sz)
        x_rot = fwht_blocks_numpy(x_in, fwht_sz) if fwht_sz > 1 else x_in
        orig_shape = x_rot.shape
        x_2d = x_rot.reshape(-1, k)
        if act_sc > 0.0:
            row_sx = np.full((x_2d.shape[0], 1), max(act_sc, 1e-6), dtype=np.float32)
        else:
            row_sx = np.maximum(np.max(np.abs(x_2d), axis=1, keepdims=True), 1e-6) / 127.0
        u8 = np.clip(np.rint(x_2d / row_sx) + 128.0, 0.0, 255.0).astype(np.uint8)

        if dt == DTYPE_I8_VNNI_TILE:
            n_p16 = (n + 15) & ~15
            k_p4 = (k + 3) & ~3
            tiles = np.frombuffer(w_buf, dtype=np.int8).reshape(n_p16 // 16, k_p4 // 4, 16, 4)
            w_mat = unpack_i8_vnni_tile(tiles, n, k).astype(np.int32)
        elif dt == DTYPE_U4_TMAC_LUT:
            n_p32 = (n + 31) & ~31
            k_p4 = (k + 3) & ~3
            u_buf = np.frombuffer(w_buf, dtype=np.uint8).reshape(n_p32 // 32, k_p4, 16)
            w_pad = np.empty((n_p32, k_p4), dtype=np.int32)
            for nb in range(n_p32 // 32):
                lo = (u_buf[nb, :, :] & 0x0F).astype(np.int32) - 8
                hi = ((u_buf[nb, :, :] >> 4) & 0x0F).astype(np.int32) - 8
                w_pad[nb * 32 : nb * 32 + 16, :] = lo.T
                w_pad[nb * 32 + 16 : nb * 32 + 32, :] = hi.T
            w_mat = w_pad[:n, :k]
        else:
            raise ValueError(f"Unsupported weight dtype {dt}")

        acc = u8.astype(np.int32) @ w_mat.T + bias_corr[None, :]
        y = acc.astype(np.float32) * (row_sx * w_scale[None, :]) + bias[None, :]
        return y.reshape(*orig_shape[:-1], n)

    @staticmethod
    def _unit_rms(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))

    def _flag(self, name: str) -> bool:
        v = self.meta.get(name, False)
        return bool(v) if not isinstance(v, (int, float)) else v != 0

    def _fwht_size_for(self, prefix: str, k: int) -> int:
        if prefix.endswith(".delta_out") and self._flag("delta_fwht128") and k % 128 == 0:
            return 128
        return 256 if k % 256 == 0 else (64 if k % 64 == 0 else 1)

    def _is_bent_target(self, prefix: str) -> bool:
        if not self._flag("bent_presign"):
            return False
        return prefix.endswith(".ffn_down") or prefix in ("stem_proj", "scout_fc2")

    def _width_emb_or_none(self, name: str) -> np.ndarray | None:
        if self._flag("width_folded") or name not in self.tensors:
            return None
        return self._f32(name)

    def _run_crf_head(self, h_rms: np.ndarray, prefix: str, w_emb: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        m = h_rms.shape[0]
        c_dim, w_dim, ds = self.cfg.num_labels, self.cfg.max_span, self.cfg.d_span
        hp = self._qlinear(prefix, h_rms)

        uw_off = 2 * c_dim + 1
        qs_off = uw_off + w_dim * c_dim
        ke_off = qs_off + c_dim * ds

        u_s = hp[:, 0:c_dim]
        u_e = hp[:, c_dim : 2 * c_dim]
        psi_o = hp[:, 2 * c_dim]
        u_w = hp[:, uw_off : uw_off + w_dim * c_dim].reshape(m, w_dim, c_dim)
        qs = hp[:, qs_off : qs_off + c_dim * ds].reshape(m, c_dim, ds)
        ke = hp[:, ke_off : ke_off + c_dim * ds].reshape(m, c_dim, ds)

        scale_ds = 1.0 / math.sqrt(float(ds))
        psi_span = np.full((m, w_dim, c_dim), -1.0e4, dtype=np.float32)
        for d in range(w_dim):
            lim = m - d
            if lim <= 0:
                break
            ke_w = ke[d : d + lim] + (w_emb[d][None, :, :] if w_emb is not None else 0.0)
            dot = np.sum(qs[:lim] * ke_w, axis=-1) * scale_ds
            psi_span[:lim, d, :] = u_s[:lim] + u_e[d : d + lim] + u_w[:lim, d, :] + dot
        return psi_span, psi_o

    def forward_chunk(
        self,
        lex_slots: np.ndarray,
        in_vocab: np.ndarray,
        ngram_ids: np.ndarray,
        ortho_ids: np.ndarray,
        bypass_scout: bool = False,
        mode: str = "pii",
    ) -> dict[str, Any]:
        """Run exact Python reference forward + Viterbi decode on one chunk."""
        m = len(lex_slots)
        if m == 0:
            return {"skipped": True, "scout_logit": -100.0, "spans": [], "spans_ner": []}

        lex_raw = self._arr("lex_emb", np.uint8)
        lex_sc_f16 = self._arr("lex_scale", np.float16)
        if self.is_lex_u4:
            e_lex = dequantize_emb_u4_zp8(lex_raw[lex_slots], lex_sc_f16[lex_slots]) * in_vocab[:, None].astype(np.float32)
        else:
            lex_sc = lex_sc_f16.astype(np.float32)
            e_lex = ((lex_raw[lex_slots].astype(np.int32) - 128).astype(np.float32) * lex_sc[lex_slots, None]) * in_vocab[:, None].astype(np.float32)

        ng_u8 = self._arr("ngram_emb", np.uint8)
        ng_sc = self._f16_as_f32("ngram_scale")
        slot_w = self._f32("ngram_slot_w")
        ng_raw = (ng_u8[ngram_ids].astype(np.int32) - 128).astype(np.float32) * ng_sc[ngram_ids][..., None]
        ng_raw *= (ngram_ids > 0)[..., None].astype(np.float32)
        e_ng = np.sum(ng_raw * slot_w[None, :, :], axis=1)

        e_ortho = self._f16_as_f32("ortho_emb")[ortho_ids]
        morph_in = e_ng + e_ortho
        dw_w = self._f32("morph_dw_w")
        dw_b = self._f32("morph_dw_b")
        pad = np.pad(morph_in, ((1, 1), (0, 0)))
        e_morph = np.maximum(0.0, pad[:-2] * dw_w[0] + pad[1:-1] * dw_w[1] + pad[2:] * dw_w[2] + dw_b)

        gw = self._f32("hnet_gate_w")
        gb = float(self._f32("hnet_gate_b")[0])
        g_dot = np.clip(e_morph @ gw[:64] + in_vocab.astype(np.float32) * gw[64] + gb, -30.0, 30.0)
        gamma = 1.0 / (1.0 + np.exp(-g_dot))
        e_tok = (1.0 - gamma)[:, None] * e_lex + gamma[:, None] * e_morph
        scout_in = e_tok + e_ortho

        s_t1 = shift_channels(torch.from_numpy(self._unit_rms(scout_in)).unsqueeze(0), 5, 1, 8).squeeze(0).numpy()
        s1 = np.maximum(0.0, self._qlinear("scout_fc1", s_t1))
        s_t2 = shift_channels(torch.from_numpy(self._unit_rms(s1)).unsqueeze(0), 5, 2, 8).squeeze(0).numpy()
        s2 = s1 + np.maximum(0.0, self._qlinear("scout_fc2", s_t2))
        sc_feat = np.concatenate([s2.mean(axis=0), s2.max(axis=0)], axis=0)
        scout_logit = float(sc_feat @ self._f32("scout_head_w") + self._f32("scout_head_b")[0])

        thr = self.cfg.ner_gate_threshold if mode == "ner" else self.cfg.gate_threshold
        if not bypass_scout and thr > -50.0 and scout_logit < thr:
            return {"skipped": True, "scout_logit": scout_logit, "spans": [], "spans_ner": []}

        stem_cat = self._unit_rms(np.concatenate([e_tok, e_morph, e_ortho, e_ng], axis=-1))
        x = self._qlinear("stem_proj", stem_cat)

        half_d = self.cfg.d_head // 2
        inv_f = 1.0 / (self.cfg.rope_theta ** (np.arange(half_d, dtype=np.float32) * 2.0 / self.cfg.d_head))
        ang = np.arange(m, dtype=np.float32)[:, None] * inv_f[None, :]
        r_cos, r_sin = np.cos(ang)[None, :, :], np.sin(ang)[None, :, :]
        pos = np.arange(m)
        win_mask = np.abs(pos[None, :] - pos[:, None]) <= self.cfg.window_radius

        for idx in range(self.cfg.n_layers):
            pfx = f"layers.{idx}"
            k_sz = self.cfg.layer_kernels[idx] if idx < len(self.cfg.layer_kernels) else 3
            dil = self.cfg.layer_dilations[idx] if idx < len(self.cfg.layer_dilations) else 1
            h_in = shift_channels(torch.from_numpy(self._unit_rms(x)).unsqueeze(0), k_sz, dil, 32).squeeze(0).numpy()
            qkv = self._qlinear(f"{pfx}.attn_qkv", h_in)
            q = qkv[:, :256].reshape(m, 4, 64).transpose(1, 0, 2)
            k = qkv[:, 256:512].reshape(m, 4, 64).transpose(1, 0, 2)
            v = qkv[:, 512:768].reshape(m, 4, 64).transpose(1, 0, 2)

            def _rope(arr: np.ndarray, sc: float) -> np.ndarray:
                p = arr.reshape(4, m, 32, 2)
                ev, od = p[..., 0], p[..., 1]
                out = np.stack([(ev * r_cos - od * r_sin) * sc, (ev * r_sin + od * r_cos) * sc], axis=-1)
                return out.reshape(4, m, 64)

            q = _rope(q, 1.0 / math.sqrt(64.0))
            k = _rope(k, 1.0)
            att_sc = np.matmul(q, k.transpose(0, 2, 1))
            att_sc = np.where(win_mask[None, :, :], att_sc, -1.0e9)
            att_sc = att_sc - np.max(att_sc, axis=-1, keepdims=True)
            att_p = np.exp(att_sc)
            att_p /= np.sum(att_p, axis=-1, keepdims=True)
            ctx = np.matmul(att_p, v).transpose(1, 0, 2).reshape(m, 256)
            x = x + self._qlinear(f"{pfx}.attn_out", self._unit_rms(ctx))

            if f"{pfx}.delta_in.weight" in self.tensors:
                d_proj = self._qlinear(f"{pfx}.delta_in", self._unit_rms(x))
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
                pre_write = self._flag("delta_pre_write_read")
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
                if self._flag("delta_per_head_rms"):
                    o_in = self._unit_rms(o_sum).reshape(m, 128)
                else:
                    o_in = self._unit_rms(o_sum.reshape(m, 128))
                x = x + self._qlinear(f"{pfx}.delta_out", o_in)

            ff_up = np.clip(self._qlinear(f"{pfx}.ffn_up", self._unit_rms(x)), 0.0, 6.0)
            x = x + self._qlinear(f"{pfx}.ffn_down", self._unit_rms(ff_up))

        h_rms = self._unit_rms(x)
        psi_span, psi_o = self._run_crf_head(h_rms, "crf_proj", self._width_emb_or_none("width_emb"))
        tr_pii = self._f32("crf_trans")
        spans_pii = viterbi_decode_chunk(psi_span, psi_o, tr_pii, m)

        if "crf_ner_proj.weight" in self.tensors:
            psi_span_ner, psi_o_ner = self._run_crf_head(h_rms, "crf_ner_proj", self._width_emb_or_none("ner_width_emb"))
            tr_ner = self._f32("ner_crf_trans")
            spans_ner = viterbi_decode_chunk(psi_span_ner, psi_o_ner, tr_ner, m)
        else:
            psi_span_ner, psi_o_ner, spans_ner = psi_span, psi_o, spans_pii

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

    def predict(self, text: str, mode: str = "pii", bypass_scout: bool = False) -> list[dict[str, Any]]:
        enc = encode_text_with_mphf(
            text,
            self.mphf,
            max_words=self.cfg.max_chunk_tokens,
            stride=self.cfg.stride_tokens,
            stem_mode=self.stem_mode,
            u2_aux=self.u2_aux,
            ngram_vocab_size=self.cfg.ngram_vocab_size,
        )
        n_c = int(enc["num_chunks"])
        if n_c == 0:
            return []
        key = "spans_ner" if mode == "ner" else "spans"
        chunk_spans = []
        for ci in range(n_c):
            vl = int(enc["valid_lens"][ci])
            res = self.forward_chunk(
                enc["lex_slots"][ci, :vl],
                enc["in_vocab"][ci, :vl],
                enc["ngram_ids"][ci, :vl],
                enc["ortho_ids"][ci, :vl],
                bypass_scout=bypass_scout,
                mode=mode,
            )
            chunk_spans.append(res[key])
        return stitch_document_chunks(
            chunk_spans,
            enc["char_starts"],
            enc["char_ends"],
            enc["global_starts"],
            enc["valid_lens"],
            labels=self.cfg.labels,
            stride=self.cfg.stride_tokens,
            max_words=self.cfg.max_chunk_tokens,
        )


def build_smoke_test_fln(
    out_path: Path,
    seed: int = 20261129,
    stem_mode: str = "v1",
    n_layers: int = 6,
    max_span: int = 20,
    lex_bits: int = 8,
    use_int4: bool = False,
) -> tuple[FlashDeltaSemiCRF, PtrHashTable, int]:
    """Build a small deterministic smoke-test `.fln` file for unit and FFI parity tests."""
    torch.manual_seed(seed)
    words = [
        "иван", "петров", "москва", "сбербанк", "john", "doe", "london", "google",
        "espagne", "nguyễn", "北京", "김민준", "دبي", "दिल्ली", "กรุงเทพมหานคร",
    ]
    ng_vocab = 65536 if stem_mode == "u2" else 32768
    delta_l = tuple(range(1, n_layers, 2))
    kerns = (3, 3, 5, 3, 5, 3, 5, 3)[:n_layers]
    dils = (1, 1, 1, 2, 1, 1, 2, 1)[:n_layers]
    cfg = FlashConfig(
        n_layers=n_layers,
        delta_layers=delta_l,
        layer_kernels=kerns,
        layer_dilations=dils,
        stem_mode=stem_mode,
        lex_bits=lex_bits,
        v_lex=len(words),
        mphf_buckets=16,
        mphf_slots=64,
        ngram_vocab_size=ng_vocab,
        max_span=max_span,
        quant_mode="int4_tmac" if use_int4 else "int8_vnni",
    )
    mphf = PtrHashTable.build(words, num_buckets=cfg.mphf_buckets, num_slots=cfg.mphf_slots, stem_mode=stem_mode)
    model = FlashDeltaSemiCRF(cfg).eval()
    sz = export_model_to_fln(model, mphf, out_path, use_int4=use_int4)
    return model, mphf, sz
