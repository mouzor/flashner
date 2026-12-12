//! `FlashDelta-SemiCRF` ragged forward engine (`d = 256, d_ff = 512, W <= 32, C = 3`)
//! with compile-time verified `ThreadWorkspace <= 512 KB` and dual-mode (`"pii"` / `"ner"`) CRF.

mod backbone;
mod crf;
mod stem;
mod stream;
mod weights;

use crate::fln::FlnDType;
use crate::kernels::{
    dequant_epilogue_strided_f32, fast_exp_f32, fwht_blocks_inplace,
    fwht_blocks_maybe_bent_inplace, gemm_u4_i32_dispatch, gemm_vnni_i32_dispatch,
    quantize_activations_u8_zp128, EpilogueAct, KernelKind,
};

pub use stream::{finalize_document_spans, stream_infer_slice};
pub use weights::{
    AffixRotorView, CrfHeadView, LayerView, ModelWeights, MorphHeadView, QuantLinearView,
    ThreadWorkspace,
};

pub const MAX_CHUNK_M: usize = 192;
pub const D_MODEL: usize = 256;
pub const D_FF: usize = 512;
pub const MAX_W: usize = 32;
pub const MAX_C: usize = 3;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InferMode {
    Pii,
    Ner,
}

impl InferMode {
    pub fn from_str_opt(s: Option<&str>) -> Result<Self, String> {
        match s.unwrap_or("pii").trim().to_ascii_lowercase().as_str() {
            "" | "pii" | "default" | "strict" => Ok(Self::Pii),
            "ner" | "academic" | "full" => Ok(Self::Ner),
            other => Err(format!(
                "Unsupported mode '{other}' (expected 'pii' or 'ner')"
            )),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct DecodedSpan {
    pub start_char: u32,
    pub end_char: u32,
    pub label_id: u32,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct DebugChunkPotentials {
    pub valid_len: usize,
    pub scout_logit: f32,
    pub psi_o: Vec<f32>,
    pub psi_span_width0: Vec<[f32; 3]>,
    pub psi_span_width1: Vec<[f32; 3]>,
    pub spans: Vec<(usize, usize, usize, f32)>,
}

/// Fixed-capacity per-chunk Viterbi span buffer (`<= MAX_CHUNK_M` spans, stack-resident, 0 heap allocs).
#[derive(Copy, Clone)]
pub struct ChunkSpans {
    len: usize,
    buf: [(u16, u16, u8, f32); MAX_CHUNK_M],
}

impl Default for ChunkSpans {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkSpans {
    pub const fn new() -> Self {
        Self {
            len: 0,
            buf: [(0, 0, 0, 0.0); MAX_CHUNK_M],
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(super) fn push(&mut self, s: usize, e: usize, c: usize, p: f32) {
        if self.len < MAX_CHUNK_M {
            self.buf[self.len] = (s as u16, e as u16, c as u8, p);
            self.len += 1;
        }
    }

    #[inline(always)]
    pub(super) fn reverse(&mut self) {
        self.buf[..self.len].reverse();
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> (usize, usize, usize, f32) {
        let (s, e, c, p) = self.buf[i];
        (s as usize, e as usize, c as usize, p)
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, usize, usize, f32)> + '_ {
        (0..self.len).map(move |i| self.get(i))
    }
}

#[inline(always)]
pub(super) fn softplus_exact(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else {
        z.clamp(-80.0, 20.0).exp().ln_1p()
    }
}

#[inline(always)]
pub(super) fn sigmoid_clamped(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + fast_exp_f32(-xc))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn fast_ln_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127;
    let mant_bits = bits & 0x007F_FFFF;
    let m = if mant_bits > 0x0035_04F3 {
        exp += 1;
        f32::from_bits(mant_bits | 0x3F00_0000)
    } else {
        f32::from_bits(mant_bits | 0x3F80_0000)
    };
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = u * (2.0 + u2 * (0.666_666_7 + u2 * (0.4 + u2 * 0.285_714_3)));
    (exp as f32) * core::f32::consts::LN_2 + ln_m
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn fast_softplus_f32(z: f32) -> f32 {
    let az = z.abs();
    if az > 18.0 {
        return z.max(0.0);
    }
    let y = fast_exp_f32(-az);
    let u = y / (2.0 + y);
    let u2 = u * u;
    let ln1p = u * (2.0 + u2 * (0.666_666_7 + u2 * (0.4 + u2 * (0.285_714_3 + u2 * 0.222_222_22))));
    z.max(0.0) + ln1p
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let a4 = _mm_add_ps(lo, hi);
    let a2 = _mm_add_ps(a4, _mm_movehl_ps(a4, a4));
    let a1 = _mm_add_ss(a2, _mm_shuffle_ps(a2, a2, 1));
    _mm_cvtss_f32(a1)
}

/// Out-of-place row-wise `unit_rms`: `dst[t, c] = src[t, c] * rsqrt(mean_c(src[t, c]^2) + 1e-5)`.
#[inline]
pub(super) fn unit_rms_rows(src: &[f32], dst: &mut [f32], m: usize, dim: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && dim.is_multiple_of(8)
        {
            unsafe {
                unit_rms_rows_avx2(src, dst, m, dim);
            }
            return;
        }
    }
    let inv_d = 1.0 / (dim as f32);
    for r in 0..m {
        let sr = &src[r * dim..(r + 1) * dim];
        let dr = &mut dst[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in sr {
            sq += v * v;
        }
        let scale = 1.0 / (sq * inv_d + 1e-5).sqrt();
        for c in 0..dim {
            dr[c] = sr[c] * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unit_rms_rows_avx2(src: &[f32], dst: &mut [f32], m: usize, dim: usize) {
    use core::arch::x86_64::*;
    let inv_d = 1.0 / (dim as f32);
    for r in 0..m {
        let sp = src.as_ptr().add(r * dim);
        let dp = dst.as_mut_ptr().add(r * dim);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= dim {
            let v = _mm256_loadu_ps(sp.add(c));
            acc = _mm256_fmadd_ps(v, v, acc);
            c += 8;
        }
        let sq = hsum256_ps(acc);
        let vscale = _mm256_set1_ps(1.0 / (sq * inv_d + 1e-5).sqrt());
        c = 0;
        while c + 8 <= dim {
            let v = _mm256_loadu_ps(sp.add(c));
            _mm256_storeu_ps(dp.add(c), _mm256_mul_ps(v, vscale));
            c += 8;
        }
    }
}

#[inline]
pub(super) fn unit_rms_inplace(buf: &mut [f32], m: usize, dim: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && dim.is_multiple_of(8)
        {
            unsafe {
                unit_rms_inplace_avx2(buf, m, dim);
            }
            return;
        }
    }
    let inv_d = 1.0 / (dim as f32);
    for r in 0..m {
        let row = &mut buf[r * dim..(r + 1) * dim];
        let sq: f32 = row.iter().map(|&v| v * v).sum();
        let scale = 1.0 / (sq * inv_d + 1e-5).sqrt();
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn unit_rms_inplace_avx2(buf: &mut [f32], m: usize, dim: usize) {
    use core::arch::x86_64::*;
    let inv_d = 1.0 / (dim as f32);
    for r in 0..m {
        let p = buf.as_mut_ptr().add(r * dim);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0usize;
        while c + 8 <= dim {
            let v = _mm256_loadu_ps(p.add(c));
            acc = _mm256_fmadd_ps(v, v, acc);
            c += 8;
        }
        let sq = hsum256_ps(acc);
        let vscale = _mm256_set1_ps(1.0 / (sq * inv_d + 1e-5).sqrt());
        c = 0;
        while c + 8 <= dim {
            let v = _mm256_loadu_ps(p.add(c));
            _mm256_storeu_ps(p.add(c), _mm256_mul_ps(v, vscale));
            c += 8;
        }
    }
}

/// Zero-allocation in-place temporal channel shift (`group_ch = 8` or `32`).
#[inline]
pub(super) fn shift_channels_inplace(
    buf: &mut [f32],
    m: usize,
    dim: usize,
    kernel_size: usize,
    dilation: usize,
    group_ch: usize,
) {
    let g = group_ch;
    let d = dilation;
    if kernel_size == 3 {
        // Group 0 (`0..g`): `out[t] = in[t - d]` -> backward loop
        for t in (0..m).rev() {
            if t >= d {
                buf.copy_within((t - d) * dim..(t - d) * dim + g, t * dim);
            } else {
                buf[t * dim..t * dim + g].fill(0.0);
            }
        }
        // Group 1 (`g..2*g`): `out[t] = in[t + d]` -> forward loop
        for t in 0..m {
            if t + d < m {
                buf.copy_within((t + d) * dim + g..(t + d) * dim + 2 * g, t * dim + g);
            } else {
                buf[t * dim + g..t * dim + 2 * g].fill(0.0);
            }
        }
    } else {
        let d2 = 2 * d;
        // Groups 0 & 1 (`t - 2d`, `t - d`) -> backward loop
        for t in (0..m).rev() {
            if t >= d2 {
                buf.copy_within((t - d2) * dim..(t - d2) * dim + g, t * dim);
            } else {
                buf[t * dim..t * dim + g].fill(0.0);
            }
            if t >= d {
                buf.copy_within((t - d) * dim + g..(t - d) * dim + 2 * g, t * dim + g);
            } else {
                buf[t * dim + g..t * dim + 2 * g].fill(0.0);
            }
        }
        // Groups 2 & 3 (`t + d`, `t + 2d`) -> forward loop
        for t in 0..m {
            if t + d < m {
                buf.copy_within(
                    (t + d) * dim + 2 * g..(t + d) * dim + 3 * g,
                    t * dim + 2 * g,
                );
            } else {
                buf[t * dim + 2 * g..t * dim + 3 * g].fill(0.0);
            }
            if t + d2 < m {
                buf.copy_within(
                    (t + d2) * dim + 3 * g..(t + d2) * dim + 4 * g,
                    t * dim + 3 * g,
                );
            } else {
                buf[t * dim + 3 * g..t * dim + 4 * g].fill(0.0);
            }
        }
    }
}

/// Execute `QuantLinear` over quantized `u_pad[0..m_rows, K]` for column slice `[col0..col0+bn]`
/// (`col0 % 32 == 0` for `U4_TMAC_LUT`, `col0 % 16 == 0` for `I8_VNNI_TILE`), using L1-resident
/// `acc_i32` (`[48, 32]`) and writing `f32` output with `out_stride`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_quant_linear_submatrix(
    ql: &QuantLinearView<'_>,
    kernel: KernelKind,
    u_pad: &[u8],
    row_scales: &[f32],
    acc_i32: &mut [i32; 1_536],
    m_rows: usize,
    col0: usize,
    bn: usize,
    dst: &mut [f32],
    out_stride: usize,
    dst_col0: usize,
    act: EpilogueAct,
    add_residual: bool,
) {
    let k = ql.k;
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;

    if ql.dtype == FlnDType::I8VnniTile {
        let (max_step_n, max_bm) = if m_rows <= 24 {
            (64usize, 24usize)
        } else if m_rows <= 48 {
            (32usize, 48usize)
        } else {
            (16usize, 96usize)
        };
        let mut c_off = 0usize;
        while c_off < bn {
            let c_cur = col0 + c_off;
            debug_assert_eq!(c_cur % 16, 0);
            let step_n = (bn - c_off).min(max_step_n);
            let n_tiles = step_n.div_ceil(16);
            let tile_idx = c_cur / 16;
            let w_slice =
                &ql.w_i8()[tile_idx * k_groups * 64..(tile_idx + n_tiles) * k_groups * 64];
            let bc_slice = &ql.bias_corr[c_cur..c_cur + step_n];
            let ws_slice = &ql.w_scales[c_cur..c_cur + step_n];
            let bf_slice = &ql.bias[c_cur..c_cur + step_n];

            let mut r0 = 0usize;
            while r0 < m_rows {
                let bm = (m_rows - r0).min(max_bm);
                let u_sub = &u_pad[r0 * k_pad4..(r0 + bm) * k_pad4];
                let rs_sub = &row_scales[r0..r0 + bm];

                gemm_vnni_i32_dispatch(
                    kernel,
                    u_sub,
                    w_slice,
                    bc_slice,
                    &mut acc_i32[..bm * step_n],
                    bm,
                    step_n,
                    k,
                );
                dequant_epilogue_strided_f32(
                    &acc_i32[..bm * step_n],
                    rs_sub,
                    ws_slice,
                    Some(bf_slice),
                    &mut dst[r0 * out_stride..(r0 + bm) * out_stride],
                    out_stride,
                    dst_col0 + c_off,
                    bm,
                    step_n,
                    act,
                    add_residual,
                );
                r0 += bm;
            }
            c_off += step_n;
        }
    } else {
        let mut c_off = 0usize;
        while c_off < bn {
            let c_cur = col0 + c_off;
            debug_assert_eq!(c_cur % 32, 0);
            let step_n = (bn - c_off).min(32);
            let blk32 = c_cur / 32;
            let w_slice = &ql.weight_bytes[blk32 * k_pad4 * 16..(blk32 + 1) * k_pad4 * 16];
            let bc_slice = &ql.bias_corr[c_cur..c_cur + step_n];
            let ws_slice = &ql.w_scales[c_cur..c_cur + step_n];
            let bf_slice = &ql.bias[c_cur..c_cur + step_n];

            let mut r0 = 0usize;
            while r0 < m_rows {
                let bm = (m_rows - r0).min(48);
                let u_sub = &u_pad[r0 * k_pad4..(r0 + bm) * k_pad4];
                let rs_sub = &row_scales[r0..r0 + bm];

                gemm_u4_i32_dispatch(
                    kernel,
                    u_sub,
                    w_slice,
                    bc_slice,
                    &mut acc_i32[..bm * step_n],
                    bm,
                    step_n,
                    k,
                );
                dequant_epilogue_strided_f32(
                    &acc_i32[..bm * step_n],
                    rs_sub,
                    ws_slice,
                    Some(bf_slice),
                    &mut dst[r0 * out_stride..(r0 + bm) * out_stride],
                    out_stride,
                    dst_col0 + c_off,
                    bm,
                    step_n,
                    act,
                    add_residual,
                );
                r0 += bm;
            }
            c_off += step_n;
        }
    }
}

/// Multiply every row element-wise by an explicit periodic sign vector (`x[i] *= ps[i % ps.len()]`).
#[inline]
fn apply_explicit_presign(x: &mut [f32], ps: &[f32]) {
    let p = ps.len();
    #[cfg(target_arch = "x86_64")]
    {
        if p.is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
            unsafe {
                apply_explicit_presign_avx2(x, ps);
            }
            return;
        }
    }
    for row in x.chunks_exact_mut(p) {
        for (v, &s) in row.iter_mut().zip(ps.iter()) {
            *v *= s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_explicit_presign_avx2(x: &mut [f32], ps: &[f32]) {
    use core::arch::x86_64::*;
    let p = ps.len();
    let ps_ptr = ps.as_ptr();
    for row in x.chunks_exact_mut(p) {
        let rp = row.as_mut_ptr();
        let mut c = 0usize;
        while c + 8 <= p {
            let v = _mm256_loadu_ps(rp.add(c));
            let s = _mm256_loadu_ps(ps_ptr.add(c));
            _mm256_storeu_ps(rp.add(c), _mm256_mul_ps(v, s));
            c += 8;
        }
    }
}

#[inline(always)]
pub(super) fn quantize_for_qlinear(
    ql: &QuantLinearView<'_>,
    x: &[f32],
    m: usize,
    u_pad: &mut [u8],
    row_scales: &mut [f32],
) {
    quantize_activations_u8_zp128(x, m, ql.k, Some(ql.act_scale), u_pad, row_scales);
    if ql.eff_baked {
        row_scales[..m].fill(1.0);
    }
}

/// Prep `prepped_in[0..m*k]` in-place with FWHT (+ optional pre-sign), quantize, and run `[m, ql.n]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_quant_linear_full(
    ql: &QuantLinearView<'_>,
    kernel: KernelKind,
    prepped_in: &mut [f32],
    u_pad: &mut [u8],
    row_scales: &mut [f32],
    acc_i32: &mut [i32; 1_536],
    m: usize,
    dst: &mut [f32],
    act: EpilogueAct,
    add_residual: bool,
) {
    if let Some(ps) = ql.pre_sign {
        apply_explicit_presign(&mut prepped_in[..m * ql.k], ps);
        fwht_blocks_inplace(&mut prepped_in[..m * ql.k], ql.fwht_size);
    } else {
        fwht_blocks_maybe_bent_inplace(&mut prepped_in[..m * ql.k], ql.fwht_size, ql.bent_presign);
    }
    quantize_for_qlinear(ql, &prepped_in[..m * ql.k], m, u_pad, row_scales);
    run_quant_linear_submatrix(
        ql,
        kernel,
        u_pad,
        row_scales,
        acc_i32,
        m,
        0,
        ql.n,
        dst,
        ql.n,
        0,
        act,
        add_residual,
    );
}

#[cfg(target_arch = "x86_64")]
struct ScopedMxcsrFtzDaz {
    prev: u32,
}

#[cfg(target_arch = "x86_64")]
impl ScopedMxcsrFtzDaz {
    #[inline(always)]
    fn enter() -> Self {
        unsafe {
            #[allow(deprecated)]
            let prev = core::arch::x86_64::_mm_getcsr();
            let desired = prev | 0x8040; // FTZ (bit 15) | DAZ (bit 6)
            if desired != prev {
                #[allow(deprecated)]
                core::arch::x86_64::_mm_setcsr(desired);
            }
            Self { prev }
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for ScopedMxcsrFtzDaz {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe {
            #[allow(deprecated)]
            let cur = core::arch::x86_64::_mm_getcsr();
            if cur != self.prev {
                #[allow(deprecated)]
                core::arch::x86_64::_mm_setcsr(self.prev);
            }
        }
    }
}

/// Execute unpadded ragged forward pass over exact token count `m` (`1..=192`) in `ws`.
#[allow(clippy::too_many_arguments)]
pub fn forward_chunk_ragged(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    label_mask: u32,
    kernel: KernelKind,
    mode: InferMode,
    bypass_scout: bool,
    out_spans: &mut ChunkSpans,
    debug_out: Option<&mut DebugChunkPotentials>,
) {
    out_spans.clear();
    if m == 0 {
        return;
    }
    debug_assert!(m <= MAX_CHUNK_M);
    #[cfg(target_arch = "x86_64")]
    let _mxcsr_guard = ScopedMxcsrFtzDaz::enter();

    // `compute_stem` writes `u_chain_buf[0..m]` unconditionally when `katana_root.is_some()`.
    let mut u_chain_uninit = core::mem::MaybeUninit::<[[f32; 32]; MAX_CHUNK_M]>::uninit();
    let u_chain_buf: &mut [[f32; 32]; MAX_CHUNK_M] = unsafe { &mut *u_chain_uninit.as_mut_ptr() };

    // 1. Stem embeddings, depthwise morphological conv, and H-Net dynamic router.
    stem::compute_stem(weights, ws, m, kernel, u_chain_buf);

    // 2. Embedded Micro-Scout (`d = 64`) early-exit gate.
    let (scout_logit, early_exit) = stem::run_micro_scout(
        weights,
        ws,
        m,
        kernel,
        mode,
        bypass_scout,
        debug_out.is_some(),
    );
    if early_exit {
        return;
    }

    // 3. `d = 256` stem projection (`ws.buf_a` -> `ws.x`).
    stem::run_stem_projection(weights, ws, m, kernel);

    // 4. Hybrid Windowed-RoPE + Bi-Gated-DeltaNet + Outlier-Free ReLU6 FFN backbone.
    backbone::run_backbone_layers(weights, ws, m, kernel);

    // 5. Dual-mode Semi-Markov CRF scoring and Viterbi decoding.
    crf::run_semi_crf_decode(
        weights,
        ws,
        m,
        label_mask,
        kernel,
        mode,
        scout_logit,
        u_chain_buf,
        out_spans,
        debug_out,
    );
}
