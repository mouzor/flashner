"""Orthogonal rotations, FWHT, QAT fake quantization, and VNNI/T-MAC weight packing."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def hadamard_matrix(n: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return orthonormal n x n Sylvester Hadamard matrix (n must be a power of two)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of two, got {n}")
    key = (n, "cpu")
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.ones((1, 1), dtype=torch.float32)
        cur = 1
        while cur < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            cur *= 2
        mat = h / math.sqrt(float(n))
        _HADAMARD_CACHE[key] = mat
    out = mat.to(dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


def fwht_blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply orthonormal Fast Walsh-Hadamard Transform across blocks of the last dimension."""
    if block_size <= 1:
        return x
    if (block_size & (block_size - 1)) != 0:
        raise ValueError(f"FWHT block_size must be power of two, got {block_size}")
    in_dim = x.shape[-1]
    if in_dim % block_size != 0:
        raise ValueError(f"Last dim {in_dim} must be divisible by block_size {block_size}")
    h = hadamard_matrix(block_size, device=x.device, dtype=x.dtype)
    orig_shape = x.shape
    blocks = x.reshape(-1, in_dim // block_size, block_size)
    out = torch.matmul(blocks, h)
    return out.reshape(orig_shape)


def fwht_blocks_numpy(x: np.ndarray, block_size: int) -> np.ndarray:
    """NumPy orthonormal FWHT over last dimension using iterative butterfly stages."""
    arr = np.asarray(x, dtype=np.float32).copy()
    if block_size <= 1:
        return arr
    in_dim = arr.shape[-1]
    if in_dim % block_size != 0:
        raise ValueError(f"Last dim {in_dim} must be divisible by block_size {block_size}")
    orig_shape = arr.shape
    blk = arr.reshape(-1, block_size)
    h = 1
    while h < block_size:
        blk_view = blk.reshape(-1, block_size // (2 * h), 2, h)
        a = blk_view[:, :, 0, :].copy()
        b = blk_view[:, :, 1, :].copy()
        blk_view[:, :, 0, :] = a + b
        blk_view[:, :, 1, :] = a - b
        h <<= 1
    blk *= 1.0 / math.sqrt(float(block_size))
    return blk.reshape(orig_shape)


class BlockCayleyOrthogonal(nn.Module):
    """Block-diagonal Cayley orthogonal rotation Q(A) = (I - A)(I + A)^(-1) over K x K blocks."""

    def __init__(self, dim: int, block_size: int = 32) -> None:
        super().__init__()
        if dim % block_size != 0:
            raise ValueError(f"dim={dim} must be divisible by block_size={block_size}")
        self.dim = dim
        self.block_size = block_size
        self.num_blocks = dim // block_size
        self.skew_raw = nn.Parameter(torch.zeros(self.num_blocks, block_size, block_size))

    def matrix(self) -> torch.Tensor:
        """Compute full [dim, dim] orthonormal block-diagonal matrix."""
        a = self.skew_raw.float()
        a_skew = 0.5 * (a - a.transpose(-1, -2))
        eye = torch.eye(self.block_size, device=a.device, dtype=torch.float32).unsqueeze(0)
        q_blocks = torch.linalg.solve(eye + a_skew, eye - a_skew)
        return torch.block_diag(*[q_blocks[i] for i in range(self.num_blocks)])

    def forward(self, x: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        """Apply Q or Q^T along the last dimension of x."""
        q = self.matrix().to(device=x.device, dtype=x.dtype)
        return F.linear(x, q.T if transpose else q)


def fake_quant_act_u8_zp128(x: torch.Tensor, act_scale: torch.Tensor | None = None) -> torch.Tensor:
    """STE unsigned-8 activation quantization (zp=128) matching CPU VNNI u8 quantization."""
    x_f = x.float()
    if act_scale is not None and float(act_scale.detach().item()) > 0.0:
        sx = act_scale.float().clamp(min=1e-6)
    else:
        sx = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(x_f / sx) + 128.0, 0.0, 255.0)
    x_q = (q - 128.0) * sx
    return (x_f + (x_q - x_f).detach()).to(dtype=x.dtype)


def fake_quant_weight_i8(w: torch.Tensor) -> torch.Tensor:
    """STE symmetric per-channel int8 [-127, 127] weight quantization."""
    w_f = w.float()
    sw = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(w_f / sw), -127.0, 127.0)
    w_q = q * sw
    return (w_f + (w_q - w_f).detach()).to(dtype=w.dtype)


def fake_quant_weight_int4(w: torch.Tensor) -> torch.Tensor:
    """STE symmetric per-channel signed int4 [-8, 7] weight quantization."""
    w_f = w.float()
    sw = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.clamp(torch.round(w_f / sw), -8.0, 7.0)
    w_q = q * sw
    return (w_f + (w_q - w_f).detach()).to(dtype=w.dtype)


class HadamardQuantLinear(nn.Module):
    """Quantization-aware linear layer with online FWHT rotation and VNNI/T-MAC support."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        fwht_block_size: int | None = None,
        quant_mode: str = "int8_vnni",
        pre_fwht: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.pre_fwht = pre_fwht
        if fwht_block_size is None:
            fwht_block_size = 256 if in_features % 256 == 0 else (64 if in_features % 64 == 0 else 1)
        self.fwht_block_size = fwht_block_size
        self.quant_mode = quant_mode
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.register_buffer("act_scale", torch.tensor(0.0, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(max(1, fan_in))
            nn.init.uniform_(self.bias, -bound, bound)

    def effective_weight(self) -> torch.Tensor:
        """Return effective unquantized weight (already rotated when pre_fwht is enabled)."""
        w = self.weight
        if self.fwht_block_size > 1:
            w = fwht_blocks(w, self.fwht_block_size)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "fp32":
            return F.linear(x, self.weight, self.bias)
        x_rot = fwht_blocks(x, self.fwht_block_size) if (self.pre_fwht and self.fwht_block_size > 1) else x
        w_rot = fwht_blocks(self.weight, self.fwht_block_size) if self.fwht_block_size > 1 else self.weight
        x_q = fake_quant_act_u8_zp128(x_rot, self.act_scale)
        if self.quant_mode == "int4_tmac":
            w_q = fake_quant_weight_int4(w_rot)
        else:
            w_q = fake_quant_weight_i8(w_rot)
        return F.linear(x_q, w_q, self.bias)


def pack_i8_vnni_tile(w_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K] int8 weights into [N_pad16/16, K_pad4/4, 16, 4] VNNI tiles and bias_corr[N]."""
    w = np.asarray(w_i8, dtype=np.int8)
    n, k = w.shape
    n_pad16 = (n + 15) & ~15
    k_pad4 = (k + 3) & ~3
    w_pad = np.zeros((n_pad16, k_pad4), dtype=np.int8)
    w_pad[:n, :k] = w
    tiles = w_pad.reshape(n_pad16 // 16, 16, k_pad4 // 4, 4).transpose(0, 2, 1, 3).copy()
    bias_corr = (-128 * w.astype(np.int32).sum(axis=1)).astype(np.int32)
    return tiles, bias_corr


def unpack_i8_vnni_tile(tiles: np.ndarray, n: int, k: int) -> np.ndarray:
    """Unpack [N_pad16/16, K_pad4/4, 16, 4] VNNI tiles back into [N, K] int8."""
    t = np.asarray(tiles, dtype=np.int8)
    nb, kg, _, _ = t.shape
    w_pad = t.transpose(0, 2, 1, 3).reshape(nb * 16, kg * 4)
    return w_pad[:n, :k].copy()


def pack_u4_tmac_lut(w_i4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K] signed int4 [-8..7] weights into [N_pad32/32, K_pad4, 16] uint8 nibbles and bias_corr[N]."""
    w = np.clip(np.asarray(w_i4, dtype=np.int16), -8, 7)
    n, k = w.shape
    n_pad32 = (n + 31) & ~31
    k_pad4 = (k + 3) & ~3
    bias_corr = (-128 * w.astype(np.int32).sum(axis=1)).astype(np.int32)

    u_pad = np.full((n_pad32, k_pad4), 8, dtype=np.uint8)
    u_pad[:n, :k] = (w + 8).astype(np.uint8)
    u_blk = u_pad.reshape(n_pad32 // 32, 32, k_pad4).transpose(0, 2, 1)
    lo = u_blk[:, :, :16]
    hi = u_blk[:, :, 16:]
    packed = ((lo & 0x0F) | ((hi & 0x0F) << 4)).astype(np.uint8).copy()
    return packed, bias_corr


def simulate_vpdpbusd_linear(
    x_f32: np.ndarray,
    w_tiles_i8: np.ndarray,
    bias_corr: np.ndarray,
    w_scale: np.ndarray,
    bias_f32: np.ndarray | None,
    n: int,
    k: int,
    fwht_block_size: int = 256,
    act_scale: float | None = None,
) -> np.ndarray:
    """Exact NumPy simulation of vpdpbusd u8*i8 linear layer with zp=128 correction."""
    x_rot = fwht_blocks_numpy(x_f32, fwht_block_size) if fwht_block_size > 1 else np.asarray(x_f32, dtype=np.float32)
    orig_shape = x_rot.shape
    x_2d = x_rot.reshape(-1, k)
    if act_scale is not None and act_scale > 0.0:
        sx = np.full((x_2d.shape[0], 1), max(act_scale, 1e-6), dtype=np.float32)
    else:
        sx = np.maximum(np.max(np.abs(x_2d), axis=1, keepdims=True), 1e-6) / 127.0
    u8 = np.clip(np.rint(x_2d / sx) + 128.0, 0.0, 255.0).astype(np.uint8)
    w_i8 = unpack_i8_vnni_tile(w_tiles_i8, n, k)
    acc_i32 = u8.astype(np.int32) @ w_i8.astype(np.int32).T + bias_corr[None, :].astype(np.int32)
    y = acc_i32.astype(np.float32) * (sx * w_scale[None, :].astype(np.float32))
    if bias_f32 is not None:
        y = y + bias_f32[None, :].astype(np.float32)
    return y.reshape(*orig_shape[:-1], n)
