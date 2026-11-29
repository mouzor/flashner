//! `FlashDelta-SemiCRF` ragged forward engine (`d = 256, d_ff = 512, L = 6, W = 20, C = 3`)
//! with compile-time verified `ThreadWorkspace <= 512 KB` and dual-mode (`"pii"` / `"ner"`) CRF.

use crate::fln::{f16_to_f32, EngineConfig, FlnDType, FlnFile};
#[cfg(target_arch = "x86_64")]
use crate::kernels::fast_exp_avx2;
use crate::kernels::{
    dequant_epilogue_strided_f32, fast_exp_f32, fwht_blocks_inplace, gemm_u4_i32_dispatch,
    gemm_vnni_i32_dispatch, quantize_activations_u8_zp128, EpilogueAct, KernelKind,
};
use crate::tokenizer::{
    PtrHashView, StreamCursor, TokFeat, TokenizerScratch, MAX_WINDOW_TOKENS, NUM_NGRAMS,
};

pub const MAX_CHUNK_M: usize = 192;
pub const D_MODEL: usize = 256;
pub const D_FF: usize = 512;
pub const MAX_W: usize = 20;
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
    pub spans: Vec<(usize, usize, usize, f32)>,
}

/// Zero-copy quantized linear layer view over `.fln` mmap slices.
pub struct QuantLinearView<'a> {
    pub n: usize,
    pub k: usize,
    pub fwht_size: usize,
    pub dtype: FlnDType,
    pub weight_bytes: &'a [u8],
    pub bias_corr: &'a [i32],
    pub act_scale: f32,
    pub w_scales: Vec<f32>,
    pub bias: &'a [f32],
}

impl<'a> QuantLinearView<'a> {
    pub fn load(fln: &'a FlnFile, prefix: &str) -> Result<Self, String> {
        let w_name = format!("{prefix}.weight");
        let (desc, weight_bytes) = fln.raw_bytes(&w_name)?;
        if desc.dtype != FlnDType::I8VnniTile && desc.dtype != FlnDType::U4TmacLut {
            return Err(format!(
                "Unsupported quantized linear dtype {:?} for '{w_name}'",
                desc.dtype
            ));
        }
        let n = desc.shape[0];
        let k = desc.shape[1];
        let fwht_size = if k % 256 == 0 { 256 } else { 64 };

        let bias_corr = fln.slice_i32(&format!("{prefix}.bias_corr"))?;
        let act_scale = if fln.has_tensor(&format!("{prefix}.act_scale")) {
            fln.slice_f32(&format!("{prefix}.act_scale"))?[0]
        } else {
            0.0
        };
        let bias = fln.slice_f32(&format!("{prefix}.bias"))?;

        let w_scales: Vec<f32> = if fln.has_tensor(&format!("{prefix}.eff_scale")) {
            let eff = fln.slice_f32(&format!("{prefix}.eff_scale"))?;
            let sx = if act_scale > 0.0 { act_scale } else { 1.0 };
            eff.iter().map(|&e| e / sx).collect()
        } else {
            fln.slice_f32(&format!("{prefix}.scale"))?.to_vec()
        };

        if bias_corr.len() < n || w_scales.len() < n || bias.len() < n {
            return Err(format!("QuantLinear '{prefix}' parameter length < N={n}"));
        }

        Ok(Self {
            n,
            k,
            fwht_size,
            dtype: desc.dtype,
            weight_bytes,
            bias_corr,
            act_scale,
            w_scales,
            bias,
        })
    }

    #[inline(always)]
    pub fn w_i8(&self) -> &[i8] {
        unsafe {
            core::slice::from_raw_parts(
                self.weight_bytes.as_ptr() as *const i8,
                self.weight_bytes.len(),
            )
        }
    }
}

pub struct CrfHeadView<'a> {
    pub proj: QuantLinearView<'a>,
    pub width_emb: &'a [f32], // [W, C, d_span]
    pub trans: &'a [f32],     // [4, 4]
}

pub struct LayerView<'a> {
    pub kernel_size: usize,
    pub dilation: usize,
    pub attn_qkv: QuantLinearView<'a>,
    pub attn_out: QuantLinearView<'a>,
    pub delta_in: Option<QuantLinearView<'a>>,
    pub delta_out: Option<QuantLinearView<'a>>,
    pub ffn_up: QuantLinearView<'a>,
    pub ffn_down: QuantLinearView<'a>,
}

/// Zero-copy view of `.fln` tensors and precomputed F32 scales.
pub struct ModelWeights<'a> {
    pub cfg: EngineConfig,
    pub mphf: PtrHashView<'a>,
    pub lex_u8: &'a [u8],
    pub lex_scale_f16: &'a [u16],
    pub ngram_u8: &'a [u8],
    pub ngram_scale_f32: Vec<f32>,
    pub ngram_slot_w: &'a [f32], // [12, 64]
    pub ortho_f32: Vec<f32>,     // [4096, 64]
    pub morph_dw_w: &'a [f32],   // [3, 64]
    pub morph_dw_b: &'a [f32],   // [64]
    pub hnet_gate_w: &'a [f32],  // [65]
    pub hnet_gate_b: f32,
    pub scout_fc1: QuantLinearView<'a>,
    pub scout_fc2: QuantLinearView<'a>,
    pub scout_head_w: &'a [f32], // [128]
    pub scout_head_b: f32,
    pub stem_proj: QuantLinearView<'a>,
    pub layers: Vec<LayerView<'a>>,
    pub crf_pii: CrfHeadView<'a>,
    pub crf_ner: Option<CrfHeadView<'a>>,
    pub rope_cos: Vec<f32>, // [MAX_CHUNK_M, 32]
    pub rope_sin: Vec<f32>, // [MAX_CHUNK_M, 32]
}

impl<'a> ModelWeights<'a> {
    pub fn from_fln(fln: &'a FlnFile) -> Result<Self, String> {
        let cfg = fln.config.clone();
        if cfg.d_model != D_MODEL || cfg.d_ff != D_FF {
            return Err(format!(
                "Unsupported backbone dims d_model={} d_ff={} (expected 256, 512)",
                cfg.d_model, cfg.d_ff
            ));
        }

        let num_buckets = fln
            .meta_raw
            .get("num_buckets")
            .and_then(|v| v.as_usize())
            .unwrap_or(cfg.mphf_buckets);
        let num_slots = fln
            .meta_raw
            .get("num_slots")
            .and_then(|v| v.as_usize())
            .unwrap_or(cfg.mphf_slots);

        let pilots = fln.slice_u16("mphf_pilots")?;
        let slot_fps = fln.slice_i32("lex_fp")?;
        let mphf = PtrHashView::new(num_buckets, num_slots, pilots, slot_fps)?;

        let lex_u8 = fln.slice_u8("lex_emb")?;
        let lex_scale_f16 = fln.slice_u16("lex_scale")?;

        let ngram_u8 = fln.slice_u8("ngram_emb")?;
        let ngram_scale_f16 = fln.slice_u16("ngram_scale")?;
        let ngram_scale_f32: Vec<f32> = ngram_scale_f16.iter().map(|&b| f16_to_f32(b)).collect();
        let ngram_slot_w = fln.slice_f32("ngram_slot_w")?;

        let ortho_f16 = fln.slice_u16("ortho_emb")?;
        let ortho_f32: Vec<f32> = ortho_f16.iter().map(|&b| f16_to_f32(b)).collect();

        let morph_dw_w = fln.slice_f32("morph_dw_w")?;
        let morph_dw_b = fln.slice_f32("morph_dw_b")?;
        let hnet_gate_w = fln.slice_f32("hnet_gate_w")?;
        let hnet_gate_b = fln.slice_f32("hnet_gate_b")?[0];

        let scout_fc1 = QuantLinearView::load(fln, "scout_fc1")?;
        let scout_fc2 = QuantLinearView::load(fln, "scout_fc2")?;
        let scout_head_w = fln.slice_f32("scout_head_w")?;
        let scout_head_b = fln.slice_f32("scout_head_b")?[0];

        let stem_proj = QuantLinearView::load(fln, "stem_proj")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let pfx = format!("layers.{l}");
            let attn_qkv = QuantLinearView::load(fln, &format!("{pfx}.attn_qkv"))?;
            let attn_out = QuantLinearView::load(fln, &format!("{pfx}.attn_out"))?;
            let has_delta = fln.has_tensor(&format!("{pfx}.delta_in.weight"));
            let (delta_in, delta_out) = if has_delta {
                (
                    Some(QuantLinearView::load(fln, &format!("{pfx}.delta_in"))?),
                    Some(QuantLinearView::load(fln, &format!("{pfx}.delta_out"))?),
                )
            } else {
                (None, None)
            };
            let ffn_up = QuantLinearView::load(fln, &format!("{pfx}.ffn_up"))?;
            let ffn_down = QuantLinearView::load(fln, &format!("{pfx}.ffn_down"))?;

            layers.push(LayerView {
                kernel_size: *cfg.layer_kernels.get(l).unwrap_or(&3),
                dilation: *cfg.layer_dilations.get(l).unwrap_or(&1),
                attn_qkv,
                attn_out,
                delta_in,
                delta_out,
                ffn_up,
                ffn_down,
            });
        }

        let crf_pii = CrfHeadView {
            proj: QuantLinearView::load(fln, "crf_proj")?,
            width_emb: fln.slice_f32("width_emb")?,
            trans: fln.slice_f32("crf_trans")?,
        };

        let crf_ner = if fln.has_tensor("crf_ner_proj.weight") {
            let w_emb = if fln.has_tensor("ner_width_emb") {
                fln.slice_f32("ner_width_emb")?
            } else {
                crf_pii.width_emb
            };
            let tr = if fln.has_tensor("ner_crf_trans") {
                fln.slice_f32("ner_crf_trans")?
            } else {
                crf_pii.trans
            };
            Some(CrfHeadView {
                proj: QuantLinearView::load(fln, "crf_ner_proj")?,
                width_emb: w_emb,
                trans: tr,
            })
        } else {
            None
        };

        let half_d = cfg.d_head / 2;
        let mut inv_freq = vec![0.0f32; half_d];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(half_d) {
            *slot = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / (cfg.d_head as f32));
        }
        let max_m = cfg.max_chunk_tokens.max(MAX_CHUNK_M);
        let mut rope_cos = vec![0.0f32; max_m * half_d];
        let mut rope_sin = vec![0.0f32; max_m * half_d];
        for pos in 0..max_m {
            for i in 0..half_d {
                let ang = (pos as f32) * inv_freq[i];
                rope_cos[pos * half_d + i] = ang.cos();
                rope_sin[pos * half_d + i] = ang.sin();
            }
        }

        Ok(Self {
            cfg,
            mphf,
            lex_u8,
            lex_scale_f16,
            ngram_u8,
            ngram_scale_f32,
            ngram_slot_w,
            ortho_f32,
            morph_dw_w,
            morph_dw_b,
            hnet_gate_w,
            hnet_gate_b,
            scout_fc1,
            scout_fc2,
            scout_head_w,
            scout_head_b,
            stem_proj,
            layers,
            crf_pii,
            crf_ner,
            rope_cos,
            rope_sin,
        })
    }
}

/// Fixed per-thread workspace (`<= 512 KB`, 64-byte aligned, zero runtime malloc).
#[repr(align(64))]
pub struct ThreadWorkspace {
    pub tok_ring: [TokFeat; MAX_WINDOW_TOKENS], // 10,240 B (10.0 KB)
    pub tok_scratch: TokenizerScratch,          //  1,040 B ( 1.0 KB)
    pub x: [f32; MAX_CHUNK_M * D_MODEL],        // 196,608 B (192.0 KB)
    pub buf_a: [f32; MAX_CHUNK_M * D_MODEL],    // 196,608 B (192.0 KB)
    pub buf_scratch: [f32; 15_360],             //  61,440 B ( 60.0 KB)
    pub u_pad: [u8; MAX_CHUNK_M * D_MODEL],     //  49,152 B ( 48.0 KB)
    pub row_scales: [f32; MAX_CHUNK_M],         //     768 B
    pub acc_i32: [i32; 1_536],                  //   6,144 B (  6.0 KB, 48x32 L1 tile)
    pub viterbi_back: [u16; (MAX_CHUNK_M + 1) * 4], //   1,544 B
}

// Compile-time check that `ThreadWorkspace <= 512 KB` (`524,288` bytes).
const _: () = assert!(core::mem::size_of::<ThreadWorkspace>() <= 512 * 1024);

impl ThreadWorkspace {
    /// Allocate directly on the heap via `alloc_zeroed` so worker stacks stay small.
    pub fn new_boxed() -> Box<Self> {
        let layout = core::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

#[inline(always)]
fn sigmoid_clamped(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-xc).exp())
}

/// In-place row-wise `unit_rms`: `x[t, c] *= rsqrt(mean_c(x[t, c]^2) + 1e-5)`.
#[inline]
fn unit_rms_rows(src: &[f32], dst: &mut [f32], m: usize, dim: usize) {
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
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        let sq = _mm_cvtss_f32(s1);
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
fn unit_rms_inplace(buf: &mut [f32], m: usize, dim: usize) {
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
fn shift_channels_inplace(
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

/// Execute `QuantLinear` over quantized `u_pad[r0..r0+bm, K]` for column slice `[col0..col0+bn]`
/// (`col0 % 32 == 0` for `U4_TMAC_LUT`, `col0 % 16 == 0` for `I8_VNNI_TILE`), using L1-resident
/// `acc_i32` (`[48, 32]`) and writing `f32` output with `out_stride` (`dst[r * out_stride + dst_col0..]`).
#[allow(clippy::too_many_arguments)]
fn run_quant_linear_submatrix(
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
        // Outer loop over 16-column VNNI weight tiles (`4 KB` @ K=256, `8 KB` @ K=512) in L1D.
        let mut c_off = 0usize;
        while c_off < bn {
            let c_cur = col0 + c_off;
            debug_assert_eq!(c_cur % 16, 0);
            let step_n = (bn - c_off).min(16);
            let tile_idx = c_cur / 16;
            let w_slice = &ql.w_i8()[tile_idx * k_groups * 64..(tile_idx + 1) * k_groups * 64];
            let bc_slice = &ql.bias_corr[c_cur..c_cur + step_n];
            let ws_slice = &ql.w_scales[c_cur..c_cur + step_n];
            let bf_slice = &ql.bias[c_cur..c_cur + step_n];

            let mut r0 = 0usize;
            while r0 < m_rows {
                let bm = (m_rows - r0).min(96); // `96 * 16 = 1,536 == acc_i32.len()`, `96 = 16 * 6`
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
        // Outer loop over 32-column `U4_TMAC_LUT` panels (`4 KB` @ K=256, `8 KB` @ K=512) in L1D.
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

/// Prep `in_f32[0..m*k]` in-place with `FWHT`, quantize into `u_pad` + `row_scales`, and run full `[m, ql.n]`.
#[allow(clippy::too_many_arguments)]
fn run_quant_linear_full(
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
    fwht_blocks_inplace(&mut prepped_in[..m * ql.k], ql.fwht_size);
    quantize_activations_u8_zp128(
        &prepped_in[..m * ql.k],
        m,
        ql.k,
        Some(ql.act_scale),
        u_pad,
        row_scales,
    );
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

#[inline]
fn apply_rope_head64_inplace(
    vec_m64: &mut [f32],
    m: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
    scale: f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                apply_rope_head64_avx2(vec_m64, m, rope_cos, rope_sin, scale);
            }
            return;
        }
    }

    for t in 0..m {
        let row = &mut vec_m64[t * 64..(t + 1) * 64];
        let cos_r = &rope_cos[t * 32..(t + 1) * 32];
        let sin_r = &rope_sin[t * 32..(t + 1) * 32];
        for i in 0..32 {
            let ev = row[2 * i];
            let od = row[2 * i + 1];
            let c = cos_r[i];
            let s = sin_r[i];
            row[2 * i] = (ev * c - od * s) * scale;
            row[2 * i + 1] = (ev * s + od * c) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_rope_head64_avx2(
    vec_m64: &mut [f32],
    m: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
    scale: f32,
) {
    use core::arch::x86_64::*;
    let perm_dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    let vscale = _mm256_set1_ps(scale);

    for t in 0..m {
        let rp = vec_m64.as_mut_ptr().add(t * 64);
        let cp = rope_cos.as_ptr().add(t * 32);
        let sp = rope_sin.as_ptr().add(t * 32);
        for j in 0..8 {
            let v = _mm256_loadu_ps(rp.add(j * 8));
            let v_swap = _mm256_shuffle_ps(v, v, 0xB1);
            let c128 = _mm_loadu_ps(cp.add(j * 4));
            let s128 = _mm_loadu_ps(sp.add(j * 4));
            let c256 = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(c128), perm_dup);
            let s256 = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(s128), perm_dup);
            let rot = _mm256_fmaddsub_ps(v, c256, _mm256_mul_ps(v_swap, s256));
            _mm256_storeu_ps(rp.add(j * 8), _mm256_mul_ps(rot, vscale));
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn windowed_attn_head64(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    m: usize,
    radius: usize,
    ctx_out: &mut [f32], // [m, 256] stride, writing cols [head_col0..head_col0+64]
    head_col0: usize,
    q_start_t: usize,
    q_count: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                windowed_attn_head64_avx2(
                    q_h, k_h, v_h, m, radius, ctx_out, head_col0, q_start_t, q_count,
                );
            }
            return;
        }
    }

    let mut scores = [0.0f32; 64];
    for qi in 0..q_count {
        let t = q_start_t + qi;
        let q_row = &q_h[qi * 64..(qi + 1) * 64];
        let j0 = t.saturating_sub(radius);
        let j1 = (t + radius + 1).min(m);
        let win_len = j1 - j0;

        let mut max_sc = -1.0e30f32;
        for (wi, j) in (j0..j1).enumerate() {
            let k_row = &k_h[j * 64..(j + 1) * 64];
            let mut dot = 0.0f32;
            for d in 0..64 {
                dot += q_row[d] * k_row[d];
            }
            scores[wi] = dot;
            if dot > max_sc {
                max_sc = dot;
            }
        }

        let mut sum_exp = 0.0f32;
        for sc in &mut scores[..win_len] {
            let e = fast_exp_f32(*sc - max_sc);
            *sc = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp;

        let dst = &mut ctx_out[t * D_MODEL + head_col0..t * D_MODEL + head_col0 + 64];
        dst.fill(0.0);
        for (wi, j) in (j0..j1).enumerate() {
            let p = scores[wi] * inv_sum;
            let v_row = &v_h[j * 64..(j + 1) * 64];
            for d in 0..64 {
                dst[d] += p * v_row[d];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn windowed_attn_head64_avx2(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    m: usize,
    radius: usize,
    ctx_out: &mut [f32],
    head_col0: usize,
    q_start_t: usize,
    q_count: usize,
) {
    use core::arch::x86_64::*;
    let mut scores = [0.0f32; 64];

    for qi in 0..q_count {
        let t = q_start_t + qi;
        let qp = q_h.as_ptr().add(qi * 64);
        let q0 = _mm256_loadu_ps(qp);
        let q1 = _mm256_loadu_ps(qp.add(8));
        let q2 = _mm256_loadu_ps(qp.add(16));
        let q3 = _mm256_loadu_ps(qp.add(24));
        let q4 = _mm256_loadu_ps(qp.add(32));
        let q5 = _mm256_loadu_ps(qp.add(40));
        let q6 = _mm256_loadu_ps(qp.add(48));
        let q7 = _mm256_loadu_ps(qp.add(56));

        let j0 = t.saturating_sub(radius);
        let j1 = (t + radius + 1).min(m);
        let win_len = j1 - j0;

        let mut max_sc = -1.0e30f32;
        for (wi, j) in (j0..j1).enumerate() {
            let kp = k_h.as_ptr().add(j * 64);
            let mut s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
            let mut s1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kp.add(8)));
            s0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kp.add(16)), s0);
            s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kp.add(24)), s1);
            s0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kp.add(32)), s0);
            s1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kp.add(40)), s1);
            s0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kp.add(48)), s0);
            s1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kp.add(56)), s1);

            let sum8 = _mm256_add_ps(s0, s1);
            let hi = _mm256_extractf128_ps(sum8, 1);
            let lo = _mm256_castps256_ps128(sum8);
            let a4 = _mm_add_ps(lo, hi);
            let a2 = _mm_add_ps(a4, _mm_movehl_ps(a4, a4));
            let a1 = _mm_add_ss(a2, _mm_shuffle_ps(a2, a2, 1));
            let dot = _mm_cvtss_f32(a1);
            scores[wi] = dot;
            if dot > max_sc {
                max_sc = dot;
            }
        }

        let vmax = _mm256_set1_ps(max_sc);
        let mut vsum = _mm256_setzero_ps();
        let mut wi = 0usize;
        while wi + 8 <= win_len {
            let sv = _mm256_sub_ps(_mm256_loadu_ps(scores.as_ptr().add(wi)), vmax);
            let ev = fast_exp_avx2(sv);
            _mm256_storeu_ps(scores.as_mut_ptr().add(wi), ev);
            vsum = _mm256_add_ps(vsum, ev);
            wi += 8;
        }
        let mut sum_exp = hsum256_ps(vsum);
        while wi < win_len {
            let e = fast_exp_f32(scores[wi] - max_sc);
            scores[wi] = e;
            sum_exp += e;
            wi += 1;
        }
        let inv_sum = 1.0 / sum_exp;

        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let mut c4 = _mm256_setzero_ps();
        let mut c5 = _mm256_setzero_ps();
        let mut c6 = _mm256_setzero_ps();
        let mut c7 = _mm256_setzero_ps();

        for (wi, j) in (j0..j1).enumerate() {
            let vp = _mm256_set1_ps(scores[wi] * inv_sum);
            let vptr = v_h.as_ptr().add(j * 64);
            c0 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr), c0);
            c1 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(8)), c1);
            c2 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(16)), c2);
            c3 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(24)), c3);
            c4 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(32)), c4);
            c5 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(40)), c5);
            c6 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(48)), c6);
            c7 = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vptr.add(56)), c7);
        }

        let dp = ctx_out.as_mut_ptr().add(t * D_MODEL + head_col0);
        _mm256_storeu_ps(dp, c0);
        _mm256_storeu_ps(dp.add(8), c1);
        _mm256_storeu_ps(dp.add(16), c2);
        _mm256_storeu_ps(dp.add(24), c3);
        _mm256_storeu_ps(dp.add(32), c4);
        _mm256_storeu_ps(dp.add(40), c5);
        _mm256_storeu_ps(dp.add(48), c6);
        _mm256_storeu_ps(dp.add(56), c7);
    }
}

/// L1-resident `Bi-Gated-DeltaNet` single-head scan (`S_t^T in R^{32_k x 32_v}` = `4 KB`).
///
/// Recurrence:
/// `u_t = S_{t-1} @ k_hat_t` -> `w_t = beta_t * (v_t - alpha_t * u_t)` -> `S_t = alpha_t * S_{t-1} + outer(w_t, k_hat_t)`
/// -> `o_t += S_t @ q_hat_t`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn delta_head_scan_avx2(
    qd: &[f32],    // [m, 128]
    kd: &[f32],    // [m, 128]
    vd: &[f32],    // [m, 128]
    gates: &[f32], // [m, 16]
    head: usize,
    m: usize,
    out_m128: &mut [f32], // [m, 128]
) {
    use core::arch::x86_64::*;
    // Store `M_state = S^T` of shape `[32_k, 32_v]` (`4 KB` aligned on stack).
    #[repr(align(64))]
    struct State32x32([f32; 1024]);

    let h_off = head * 32;

    // 1. Forward scan `t = 0 .. m`
    let mut st = State32x32([0.0f32; 1024]);
    for t in 0..m {
        let q_ptr = qd.as_ptr().add(t * 32);
        let k_ptr = kd.as_ptr().add(t * 32);
        let v_ptr = vd.as_ptr().add(t * 32);
        let g_row = &gates[t * 16..(t + 1) * 16];
        let alpha = sigmoid_clamped(g_row[head]);
        let beta = 2.0 * sigmoid_clamped(g_row[4 + head]);

        // L2-normalize q & k (`eps = 1e-12`).
        let mut q0 = _mm256_loadu_ps(q_ptr);
        let mut q1 = _mm256_loadu_ps(q_ptr.add(8));
        let mut q2 = _mm256_loadu_ps(q_ptr.add(16));
        let mut q3 = _mm256_loadu_ps(q_ptr.add(24));
        let mut k0 = _mm256_loadu_ps(k_ptr);
        let mut k1 = _mm256_loadu_ps(k_ptr.add(8));
        let mut k2 = _mm256_loadu_ps(k_ptr.add(16));
        let mut k3 = _mm256_loadu_ps(k_ptr.add(24));

        let q_sq = hsum256_ps(_mm256_add_ps(
            _mm256_fmadd_ps(q0, q0, _mm256_mul_ps(q1, q1)),
            _mm256_fmadd_ps(q2, q2, _mm256_mul_ps(q3, q3)),
        ));
        let k_sq = hsum256_ps(_mm256_add_ps(
            _mm256_fmadd_ps(k0, k0, _mm256_mul_ps(k1, k1)),
            _mm256_fmadd_ps(k2, k2, _mm256_mul_ps(k3, k3)),
        ));
        let v_qn = _mm256_set1_ps(1.0 / (q_sq + 1e-12).sqrt());
        let v_kn = _mm256_set1_ps(1.0 / (k_sq + 1e-12).sqrt());
        q0 = _mm256_mul_ps(q0, v_qn);
        q1 = _mm256_mul_ps(q1, v_qn);
        q2 = _mm256_mul_ps(q2, v_qn);
        q3 = _mm256_mul_ps(q3, v_qn);
        k0 = _mm256_mul_ps(k0, v_kn);
        k1 = _mm256_mul_ps(k1, v_kn);
        k2 = _mm256_mul_ps(k2, v_kn);
        k3 = _mm256_mul_ps(k3, v_kn);

        let mut q_hat = [0.0f32; 32];
        let mut k_hat = [0.0f32; 32];
        _mm256_storeu_ps(q_hat.as_mut_ptr(), q0);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(8), q1);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(16), q2);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(24), q3);
        _mm256_storeu_ps(k_hat.as_mut_ptr(), k0);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(8), k1);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(16), k2);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(24), k3);

        // sk = S @ k_hat = sum_{i=0..32} k_hat[i] * M_state[i, 0..32]
        let mut u0 = _mm256_setzero_ps();
        let mut u1 = _mm256_setzero_ps();
        let mut u2 = _mm256_setzero_ps();
        let mut u3 = _mm256_setzero_ps();
        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st.0.as_ptr().add(i * 32);
            u0 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp), u0);
            u1 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(8)), u1);
            u2 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(16)), u2);
            u3 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(24)), u3);
        }

        // wvec = beta * (v_t - alpha * sk)
        let valpha = _mm256_set1_ps(alpha);
        let vbeta = _mm256_set1_ps(beta);
        let w0 = _mm256_mul_ps(vbeta, _mm256_fnmadd_ps(valpha, u0, _mm256_loadu_ps(v_ptr)));
        let w1 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u1, _mm256_loadu_ps(v_ptr.add(8))),
        );
        let w2 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u2, _mm256_loadu_ps(v_ptr.add(16))),
        );
        let w3 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u3, _mm256_loadu_ps(v_ptr.add(24))),
        );

        // Update M_state[i, :] = alpha * M_state[i, :] + k_hat[i] * wvec[:] AND accumulate o_fwd = S_t @ q_hat
        let mut o0 = _mm256_setzero_ps();
        let mut o1 = _mm256_setzero_ps();
        let mut o2 = _mm256_setzero_ps();
        let mut o3 = _mm256_setzero_ps();
        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let qi = _mm256_set1_ps(q_hat[i]);
            let sp = st.0.as_mut_ptr().add(i * 32);
            let m0 = _mm256_fmadd_ps(ki, w0, _mm256_mul_ps(valpha, _mm256_load_ps(sp)));
            let m1 = _mm256_fmadd_ps(ki, w1, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(8))));
            let m2 = _mm256_fmadd_ps(ki, w2, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(16))));
            let m3 = _mm256_fmadd_ps(ki, w3, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(24))));
            _mm256_store_ps(sp, m0);
            _mm256_store_ps(sp.add(8), m1);
            _mm256_store_ps(sp.add(16), m2);
            _mm256_store_ps(sp.add(24), m3);
            o0 = _mm256_fmadd_ps(qi, m0, o0);
            o1 = _mm256_fmadd_ps(qi, m1, o1);
            o2 = _mm256_fmadd_ps(qi, m2, o2);
            o3 = _mm256_fmadd_ps(qi, m3, o3);
        }

        let op = out_m128.as_mut_ptr().add(t * 128 + h_off);
        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
    }

    // 2. Backward scan `t = m - 1 ..= 0` (accumulates `+ S_bwd @ q_hat` into `out_m128`)
    let mut st_b = State32x32([0.0f32; 1024]);
    for t in (0..m).rev() {
        let q_ptr = qd.as_ptr().add(t * 32);
        let k_ptr = kd.as_ptr().add(t * 32);
        let v_ptr = vd.as_ptr().add(t * 32);
        let g_row = &gates[t * 16..(t + 1) * 16];
        let alpha = sigmoid_clamped(g_row[8 + head]);
        let beta = 2.0 * sigmoid_clamped(g_row[12 + head]);

        let mut q0 = _mm256_loadu_ps(q_ptr);
        let mut q1 = _mm256_loadu_ps(q_ptr.add(8));
        let mut q2 = _mm256_loadu_ps(q_ptr.add(16));
        let mut q3 = _mm256_loadu_ps(q_ptr.add(24));
        let mut k0 = _mm256_loadu_ps(k_ptr);
        let mut k1 = _mm256_loadu_ps(k_ptr.add(8));
        let mut k2 = _mm256_loadu_ps(k_ptr.add(16));
        let mut k3 = _mm256_loadu_ps(k_ptr.add(24));

        let q_sq = hsum256_ps(_mm256_add_ps(
            _mm256_fmadd_ps(q0, q0, _mm256_mul_ps(q1, q1)),
            _mm256_fmadd_ps(q2, q2, _mm256_mul_ps(q3, q3)),
        ));
        let k_sq = hsum256_ps(_mm256_add_ps(
            _mm256_fmadd_ps(k0, k0, _mm256_mul_ps(k1, k1)),
            _mm256_fmadd_ps(k2, k2, _mm256_mul_ps(k3, k3)),
        ));
        let v_qn = _mm256_set1_ps(1.0 / (q_sq + 1e-12).sqrt());
        let v_kn = _mm256_set1_ps(1.0 / (k_sq + 1e-12).sqrt());
        q0 = _mm256_mul_ps(q0, v_qn);
        q1 = _mm256_mul_ps(q1, v_qn);
        q2 = _mm256_mul_ps(q2, v_qn);
        q3 = _mm256_mul_ps(q3, v_qn);
        k0 = _mm256_mul_ps(k0, v_kn);
        k1 = _mm256_mul_ps(k1, v_kn);
        k2 = _mm256_mul_ps(k2, v_kn);
        k3 = _mm256_mul_ps(k3, v_kn);

        let mut q_hat = [0.0f32; 32];
        let mut k_hat = [0.0f32; 32];
        _mm256_storeu_ps(q_hat.as_mut_ptr(), q0);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(8), q1);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(16), q2);
        _mm256_storeu_ps(q_hat.as_mut_ptr().add(24), q3);
        _mm256_storeu_ps(k_hat.as_mut_ptr(), k0);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(8), k1);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(16), k2);
        _mm256_storeu_ps(k_hat.as_mut_ptr().add(24), k3);

        let mut u0 = _mm256_setzero_ps();
        let mut u1 = _mm256_setzero_ps();
        let mut u2 = _mm256_setzero_ps();
        let mut u3 = _mm256_setzero_ps();
        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st_b.0.as_ptr().add(i * 32);
            u0 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp), u0);
            u1 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(8)), u1);
            u2 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(16)), u2);
            u3 = _mm256_fmadd_ps(ki, _mm256_load_ps(sp.add(24)), u3);
        }

        let valpha = _mm256_set1_ps(alpha);
        let vbeta = _mm256_set1_ps(beta);
        let w0 = _mm256_mul_ps(vbeta, _mm256_fnmadd_ps(valpha, u0, _mm256_loadu_ps(v_ptr)));
        let w1 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u1, _mm256_loadu_ps(v_ptr.add(8))),
        );
        let w2 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u2, _mm256_loadu_ps(v_ptr.add(16))),
        );
        let w3 = _mm256_mul_ps(
            vbeta,
            _mm256_fnmadd_ps(valpha, u3, _mm256_loadu_ps(v_ptr.add(24))),
        );

        let op = out_m128.as_mut_ptr().add(t * 128 + h_off);
        let mut o0 = _mm256_loadu_ps(op);
        let mut o1 = _mm256_loadu_ps(op.add(8));
        let mut o2 = _mm256_loadu_ps(op.add(16));
        let mut o3 = _mm256_loadu_ps(op.add(24));

        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let qi = _mm256_set1_ps(q_hat[i]);
            let sp = st_b.0.as_mut_ptr().add(i * 32);
            let m0 = _mm256_fmadd_ps(ki, w0, _mm256_mul_ps(valpha, _mm256_load_ps(sp)));
            let m1 = _mm256_fmadd_ps(ki, w1, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(8))));
            let m2 = _mm256_fmadd_ps(ki, w2, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(16))));
            let m3 = _mm256_fmadd_ps(ki, w3, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(24))));
            _mm256_store_ps(sp, m0);
            _mm256_store_ps(sp.add(8), m1);
            _mm256_store_ps(sp.add(16), m2);
            _mm256_store_ps(sp.add(24), m3);
            o0 = _mm256_fmadd_ps(qi, m0, o0);
            o1 = _mm256_fmadd_ps(qi, m1, o1);
            o2 = _mm256_fmadd_ps(qi, m2, o2);
            o3 = _mm256_fmadd_ps(qi, m3, o3);
        }

        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let a4 = _mm_add_ps(lo, hi);
    let a2 = _mm_add_ps(a4, _mm_movehl_ps(a4, a4));
    let a1 = _mm_add_ss(a2, _mm_shuffle_ps(a2, a2, 1));
    _mm_cvtss_f32(a1)
}

fn delta_head_scan_scalar(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    gates: &[f32],
    head: usize,
    m: usize,
    out_m128: &mut [f32],
) {
    let h_off = head * 32;
    let mut s_f = [0.0f32; 1024]; // [32_v, 32_k]
    for t in 0..m {
        let qr = &qd[t * 32..(t + 1) * 32];
        let kr = &kd[t * 32..(t + 1) * 32];
        let vr = &vd[t * 32..(t + 1) * 32];
        let gr = &gates[t * 16..(t + 1) * 16];
        let af = sigmoid_clamped(gr[head]);
        let bf = 2.0 * sigmoid_clamped(gr[4 + head]);

        let qn = 1.0 / (qr.iter().map(|x| x * x).sum::<f32>() + 1e-12).sqrt();
        let kn = 1.0 / (kr.iter().map(|x| x * x).sum::<f32>() + 1e-12).sqrt();
        let mut q_hat = [0.0f32; 32];
        let mut k_hat = [0.0f32; 32];
        for i in 0..32 {
            q_hat[i] = qr[i] * qn;
            k_hat[i] = kr[i] * kn;
        }
        let mut out_r = [0.0f32; 32];
        for v_i in 0..32 {
            let row = &mut s_f[v_i * 32..(v_i + 1) * 32];
            let mut sk = 0.0f32;
            for k_i in 0..32 {
                sk += row[k_i] * k_hat[k_i];
            }
            let wv = bf * (vr[v_i] - af * sk);
            let mut o_acc = 0.0f32;
            for k_i in 0..32 {
                let ns = af * row[k_i] + wv * k_hat[k_i];
                row[k_i] = ns;
                o_acc += ns * q_hat[k_i];
            }
            out_r[v_i] = o_acc;
        }
        out_m128[t * 128 + h_off..t * 128 + h_off + 32].copy_from_slice(&out_r);
    }

    let mut s_b = [0.0f32; 1024];
    for t in (0..m).rev() {
        let qr = &qd[t * 32..(t + 1) * 32];
        let kr = &kd[t * 32..(t + 1) * 32];
        let vr = &vd[t * 32..(t + 1) * 32];
        let gr = &gates[t * 16..(t + 1) * 16];
        let ab = sigmoid_clamped(gr[8 + head]);
        let bb = 2.0 * sigmoid_clamped(gr[12 + head]);

        let qn = 1.0 / (qr.iter().map(|x| x * x).sum::<f32>() + 1e-12).sqrt();
        let kn = 1.0 / (kr.iter().map(|x| x * x).sum::<f32>() + 1e-12).sqrt();
        let mut q_hat = [0.0f32; 32];
        let mut k_hat = [0.0f32; 32];
        for i in 0..32 {
            q_hat[i] = qr[i] * qn;
            k_hat[i] = kr[i] * kn;
        }
        for v_i in 0..32 {
            let row = &mut s_b[v_i * 32..(v_i + 1) * 32];
            let mut sk = 0.0f32;
            for k_i in 0..32 {
                sk += row[k_i] * k_hat[k_i];
            }
            let wv = bb * (vr[v_i] - ab * sk);
            let mut o_acc = 0.0f32;
            for k_i in 0..32 {
                let ns = ab * row[k_i] + wv * k_hat[k_i];
                row[k_i] = ns;
                o_acc += ns * q_hat[k_i];
            }
            out_m128[t * 128 + h_off + v_i] += o_acc;
        }
    }
}

/// Exact O(M * W * C) Semi-Markov CRF Bilinear Potentials (`psi_by_end[(e * MAX_C + c) * 24 + d]`).
/// When `active_c == 1` (`label_mask == 0x1`), computes only `c = 0` (`PER`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_semi_crf_potentials_avx2(
    ws_x: &[f32],
    ws_a: &[f32],
    w_emb: &[f32], // [20, 3, 48] = 2880 floats
    m: usize,
    c_start: usize,
    c_end: usize,
    scale_ds: f32,
    psi_by_end: &mut [f32], // [m * MAX_C * 24]
) {
    use core::arch::x86_64::*;

    #[inline]
    fn row_ptr(ws_x: &[f32], ws_a: &[f32], t: usize) -> *const f32 {
        if t < 128 {
            unsafe { ws_x.as_ptr().add(t * 368) }
        } else {
            unsafe { ws_a.as_ptr().add((t - 128) * 368) }
        }
    }

    for s in 0..m {
        let hp_s = row_ptr(ws_x, ws_a, s);
        let qs_base = hp_s.add(67);
        let d_lim = MAX_W.min(m - s);

        for c in c_start..c_end {
            let qp = qs_base.add(c * 48);
            let q0 = _mm256_loadu_ps(qp);
            let q1 = _mm256_loadu_ps(qp.add(8));
            let q2 = _mm256_loadu_ps(qp.add(16));
            let q3 = _mm256_loadu_ps(qp.add(24));
            let q4 = _mm256_loadu_ps(qp.add(32));
            let q5 = _mm256_loadu_ps(qp.add(40));
            let u_s_c = *hp_s.add(c);

            for d in 0..d_lim {
                let e = s + d;
                let hp_e = row_ptr(ws_x, ws_a, e);
                let kp = hp_e.add(211 + c * 48);
                let wp = w_emb.as_ptr().add(d * 144 + c * 48);

                let kw0 = _mm256_add_ps(_mm256_loadu_ps(kp), _mm256_loadu_ps(wp));
                let kw1 = _mm256_add_ps(_mm256_loadu_ps(kp.add(8)), _mm256_loadu_ps(wp.add(8)));
                let kw2 = _mm256_add_ps(_mm256_loadu_ps(kp.add(16)), _mm256_loadu_ps(wp.add(16)));
                let kw3 = _mm256_add_ps(_mm256_loadu_ps(kp.add(24)), _mm256_loadu_ps(wp.add(24)));
                let kw4 = _mm256_add_ps(_mm256_loadu_ps(kp.add(32)), _mm256_loadu_ps(wp.add(32)));
                let kw5 = _mm256_add_ps(_mm256_loadu_ps(kp.add(40)), _mm256_loadu_ps(wp.add(40)));

                let mut acc0 = _mm256_mul_ps(q0, kw0);
                let mut acc1 = _mm256_mul_ps(q1, kw1);
                acc0 = _mm256_fmadd_ps(q2, kw2, acc0);
                acc1 = _mm256_fmadd_ps(q3, kw3, acc1);
                acc0 = _mm256_fmadd_ps(q4, kw4, acc0);
                acc1 = _mm256_fmadd_ps(q5, kw5, acc1);

                let dot = hsum256_ps(_mm256_add_ps(acc0, acc1));
                let u_e_c = *hp_e.add(3 + c);
                let u_w_c = *hp_s.add(7 + d * 3 + c);
                *psi_by_end.get_unchecked_mut((e * MAX_C + c) * 24 + d) =
                    u_s_c + u_e_c + u_w_c + dot * scale_ds;
            }
        }
    }
}

/// Exact O(M * W * C) Semi-Markov CRF Viterbi decoder.
fn viterbi_decode_semi_crf(
    psi_by_end: &[f32], // [m * MAX_C * 24], indexed `(e * MAX_C + c) * 24 + d`
    psi_o: &[f32],      // [m]
    trans: &[f32],      // [4, 4]
    m: usize,
    active_c: usize,
    back_packed: &mut [u16; (MAX_CHUNK_M + 1) * 4],
    out_spans: &mut Vec<(usize, usize, usize, f32)>,
) {
    out_spans.clear();
    if m == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                viterbi_decode_semi_crf_avx2(
                    psi_by_end,
                    psi_o,
                    trans,
                    m,
                    active_c,
                    back_packed,
                    out_spans,
                );
            }
            return;
        }
    }

    let mut alpha = [-1.0e30f32; (MAX_CHUNK_M + 1) * 4];
    alpha[3] = 0.0;

    let mut prev_score = [0.0f32; MAX_CHUNK_M * 4];
    let mut prev_arg = [3u8; MAX_CHUNK_M * 4];
    let mut psi_o_prefix = [0.0f32; MAX_CHUNK_M + 1];
    for i in 0..m {
        psi_o_prefix[i + 1] = psi_o_prefix[i] + psi_o[i];
    }

    for e in 0..m {
        let t = e + 1;
        for c in 0..4 {
            if c < MAX_C && c >= active_c {
                prev_score[e * 4 + c] = -1.0e30;
                continue;
            }
            let mut best_v = -1.0e30f32;
            let mut best_p = 3u8;
            for cp in 0..4 {
                if cp < MAX_C && cp >= active_c {
                    continue;
                }
                let v = alpha[e * 4 + cp] + trans[cp * 4 + c];
                if v > best_v {
                    best_v = v;
                    best_p = cp as u8;
                }
            }
            prev_score[e * 4 + c] = best_v;
            prev_arg[e * 4 + c] = best_p;
        }

        alpha[t * 4 + 3] = psi_o[e] + prev_score[e * 4 + 3];
        back_packed[t * 4 + 3] = ((e as u16) << 2) | (prev_arg[e * 4 + 3] as u16);

        let w_lim = MAX_W.min(e + 1);
        for c in 0..active_c {
            let mut best_v = -1.0e30f32;
            let mut best_s = e;
            let mut best_p = 3u8;
            let p_base = (e * MAX_C + c) * 24;
            for d in 0..w_lim {
                let s = e - d;
                let v = prev_score[s * 4 + c] + psi_by_end[p_base + d];
                if v > best_v {
                    best_v = v;
                    best_s = s;
                    best_p = prev_arg[s * 4 + c];
                }
            }
            alpha[t * 4 + c] = best_v;
            back_packed[t * 4 + c] = ((best_s as u16) << 2) | (best_p as u16);
        }
    }

    let mut cur_c = 3usize;
    let mut best_final = alpha[m * 4 + 3];
    for c in 0..active_c {
        if alpha[m * 4 + c] > best_final
            || (c == 0 && active_c == MAX_C && alpha[m * 4] >= best_final)
        {
            best_final = alpha[m * 4 + c];
            cur_c = c;
        }
    }

    let t_oo = trans[3 * 4 + 3];
    let mut cur_t = m;
    while cur_t > 0 {
        let bp = back_packed[cur_t * 4 + cur_c];
        let s = (bp >> 2) as usize;
        let prev_c = (bp & 3) as usize;
        let e = cur_t - 1;
        if cur_c < MAX_C {
            let d = e - s;
            let span_sc = psi_by_end[(e * MAX_C + cur_c) * 24 + d] + trans[prev_c * 4 + cur_c];
            let out_sc =
                (psi_o_prefix[e + 1] - psi_o_prefix[s]) + trans[prev_c * 4 + 3] + (d as f32) * t_oo;
            let margin = (span_sc - out_sc).clamp(-20.0, 20.0);
            let prob = 1.0 / (1.0 + (-margin).exp());
            out_spans.push((s, e, cur_c, prob));
        }
        cur_t = s;
        cur_c = prev_c;
    }
    out_spans.reverse();
}

/// AVX2-vectorized `W = 20` Semi-Markov Viterbi decoder.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn viterbi_decode_semi_crf_avx2(
    psi_by_end: &[f32],
    psi_o: &[f32],
    trans: &[f32],
    m: usize,
    active_c: usize,
    back_packed: &mut [u16; (MAX_CHUNK_M + 1) * 4],
    out_spans: &mut Vec<(usize, usize, usize, f32)>,
) {
    use core::arch::x86_64::*;

    let mut alpha = [-1.0e30f32; (MAX_CHUNK_M + 1) * 4];
    alpha[3] = 0.0;

    // Store reversed `prev_score[c][MAX_CHUNK_M - 1 + 24 - s]` with `-1e30` guard tail so
    // `prev_rev[c][(MAX_CHUNK_M - 1 - e) + d]` is unit-stride `+d` without bounds branches.
    let mut prev_rev = [[-1.0e30f32; MAX_CHUNK_M + 24]; MAX_C];
    let mut prev_arg = [3u8; MAX_CHUNK_M * 4];
    let mut psi_o_prefix = [0.0f32; MAX_CHUNK_M + 1];
    for i in 0..m {
        psi_o_prefix[i + 1] = psi_o_prefix[i] + psi_o[i];
    }

    let idx_0_7 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let idx_8_15 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let idx_16_23 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let vneg = _mm256_set1_ps(-1.0e30);
    let v20 = _mm256_set1_epi32(MAX_W as i32);

    for e in 0..m {
        let t = e + 1;
        let rev_pos = MAX_CHUNK_M - 1 - e;

        // 1. Best transition into state `c` starting at `e`
        let prev_o: f32;
        let prev_o_arg: u8;
        if active_c == 1 {
            // Fast 2-state `{0 = PER, 3 = O}` transitions
            let a0 = alpha[e * 4];
            let a3 = alpha[e * 4 + 3];
            let v00 = a0 + trans[0];
            let v30 = a3 + trans[12];
            if v00 >= v30 {
                prev_rev[0][rev_pos] = v00;
                prev_arg[e * 4] = 0;
            } else {
                prev_rev[0][rev_pos] = v30;
                prev_arg[e * 4] = 3;
            }
            let v03 = a0 + trans[3];
            let v33 = a3 + trans[15];
            if v03 >= v33 {
                prev_o = v03;
                prev_o_arg = 0;
            } else {
                prev_o = v33;
                prev_o_arg = 3;
            }
        } else {
            for c in 0..MAX_C {
                let mut best_v = alpha[e * 4] + trans[c];
                let mut best_p = 0u8;
                for cp in 1..4 {
                    let v = alpha[e * 4 + cp] + trans[cp * 4 + c];
                    if v > best_v {
                        best_v = v;
                        best_p = cp as u8;
                    }
                }
                prev_rev[c][rev_pos] = best_v;
                prev_arg[e * 4 + c] = best_p;
            }
            let mut best_v = alpha[e * 4] + trans[3];
            let mut best_p = 0u8;
            for cp in 1..4 {
                let v = alpha[e * 4 + cp] + trans[cp * 4 + 3];
                if v > best_v {
                    best_v = v;
                    best_p = cp as u8;
                }
            }
            prev_o = best_v;
            prev_o_arg = best_p;
        }

        // 2. Outside segment `(e, e, 3)`
        alpha[t * 4 + 3] = *psi_o.get_unchecked(e) + prev_o;
        back_packed[t * 4 + 3] = ((e as u16) << 2) | (prev_o_arg as u16);

        // 3. AVX2 vectorized `W = 20` width max + argmax for each active class `c`
        let vwlim = _mm256_set1_epi32(MAX_W.min(e + 1) as i32);
        let m0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vwlim, idx_0_7));
        let m1 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vwlim, idx_8_15));
        let m2 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_min_epi32(vwlim, v20), idx_16_23));

        for c in 0..active_c {
            let pr_ptr = prev_rev[c].as_ptr().add(rev_pos);
            let ps_ptr = psi_by_end.as_ptr().add((e * MAX_C + c) * 24);

            let v0 = _mm256_blendv_ps(
                vneg,
                _mm256_add_ps(_mm256_loadu_ps(pr_ptr), _mm256_loadu_ps(ps_ptr)),
                m0,
            );
            let v1 = _mm256_blendv_ps(
                vneg,
                _mm256_add_ps(
                    _mm256_loadu_ps(pr_ptr.add(8)),
                    _mm256_loadu_ps(ps_ptr.add(8)),
                ),
                m1,
            );
            let v2 = _mm256_blendv_ps(
                vneg,
                _mm256_add_ps(
                    _mm256_loadu_ps(pr_ptr.add(16)),
                    _mm256_loadu_ps(ps_ptr.add(16)),
                ),
                m2,
            );

            let mut best_vec = v0;
            let mut best_idx = idx_0_7;

            let gt1 = _mm256_cmp_ps(v1, best_vec, _CMP_GT_OS);
            best_vec = _mm256_blendv_ps(best_vec, v1, gt1);
            best_idx = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(best_idx),
                _mm256_castsi256_ps(idx_8_15),
                gt1,
            ));

            let gt2 = _mm256_cmp_ps(v2, best_vec, _CMP_GT_OS);
            best_vec = _mm256_blendv_ps(best_vec, v2, gt2);
            best_idx = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(best_idx),
                _mm256_castsi256_ps(idx_16_23),
                gt2,
            ));

            let mut vals8 = [0.0f32; 8];
            let mut idxs8 = [0i32; 8];
            _mm256_storeu_ps(vals8.as_mut_ptr(), best_vec);
            _mm256_storeu_si256(idxs8.as_mut_ptr() as *mut __m256i, best_idx);

            let mut best_v = vals8[0];
            let mut best_d = idxs8[0] as usize;
            for lane in 1..8 {
                let lv = vals8[lane];
                let ld = idxs8[lane] as usize;
                if lv > best_v || (lv == best_v && ld < best_d) {
                    best_v = lv;
                    best_d = ld;
                }
            }

            let best_s = e - best_d;
            let best_p = prev_arg[best_s * 4 + c];
            alpha[t * 4 + c] = best_v;
            back_packed[t * 4 + c] = ((best_s as u16) << 2) | (best_p as u16);
        }
    }

    let mut cur_c = 0usize;
    let mut best_final = alpha[m * 4];
    if active_c == 1 {
        if alpha[m * 4 + 3] > best_final {
            cur_c = 3;
        }
    } else {
        for c in 1..4 {
            if alpha[m * 4 + c] > best_final {
                best_final = alpha[m * 4 + c];
                cur_c = c;
            }
        }
    }

    let t_oo = trans[3 * 4 + 3];
    let mut cur_t = m;
    while cur_t > 0 {
        let bp = back_packed[cur_t * 4 + cur_c];
        let s = (bp >> 2) as usize;
        let prev_c = (bp & 3) as usize;
        let e = cur_t - 1;
        if cur_c < MAX_C {
            let d = e - s;
            let span_sc =
                *psi_by_end.get_unchecked((e * MAX_C + cur_c) * 24 + d) + trans[prev_c * 4 + cur_c];
            let out_sc =
                (psi_o_prefix[e + 1] - psi_o_prefix[s]) + trans[prev_c * 4 + 3] + (d as f32) * t_oo;
            let margin = (span_sc - out_sc).clamp(-20.0, 20.0);
            let prob = 1.0 / (1.0 + (-margin).exp());
            out_spans.push((s, e, cur_c, prob));
        }
        cur_t = s;
        cur_c = prev_c;
    }
    out_spans.reverse();
}

/// AVX2+FMA Stem Embedding + Depthwise `k=3` Morph Conv + `H-Net` Dynamic Router.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_stem_avx2(weights: &ModelWeights<'_>, ws: &mut ThreadWorkspace, m: usize) {
    use core::arch::x86_64::*;
    let zp128 = _mm256_set1_epi32(128);
    let vzero = _mm256_setzero_ps();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_u8_deq8(ptr: *const u8, zp: __m256i) -> __m256 {
        let b8 = _mm_loadl_epi64(ptr as *const __m128i);
        let i32x8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(b8), zp);
        _mm256_cvtepi32_ps(i32x8)
    }

    for t in 0..m {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let op = weights.ortho_f32.as_ptr().add((tok.ortho_id as usize) * 64);

        let mut ng0 = _mm256_setzero_ps();
        let mut ng1 = _mm256_setzero_ps();
        let mut ng2 = _mm256_setzero_ps();
        let mut ng3 = _mm256_setzero_ps();
        let mut ng4 = _mm256_setzero_ps();
        let mut ng5 = _mm256_setzero_ps();
        let mut ng6 = _mm256_setzero_ps();
        let mut ng7 = _mm256_setzero_ps();

        for (s, &ng_raw) in tok.ngrams.iter().enumerate().take(NUM_NGRAMS) {
            let ng_id = ng_raw as usize;
            if ng_id == 0 {
                continue;
            }
            let sc = *weights.ngram_scale_f32.get_unchecked(ng_id);
            if sc == 0.0 {
                continue;
            }
            let vsc = _mm256_set1_ps(sc);
            let up = weights.ngram_u8.as_ptr().add(ng_id * 64);
            let sw = weights.ngram_slot_w.as_ptr().add(s * 64);

            ng0 = _mm256_fmadd_ps(
                load_u8_deq8(up, zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw)),
                ng0,
            );
            ng1 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(8), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(8))),
                ng1,
            );
            ng2 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(16), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(16))),
                ng2,
            );
            ng3 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(24), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(24))),
                ng3,
            );
            ng4 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(32), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(32))),
                ng4,
            );
            ng5 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(40), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(40))),
                ng5,
            );
            ng6 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(48), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(48))),
                ng6,
            );
            ng7 = _mm256_fmadd_ps(
                load_u8_deq8(up.add(56), zp128),
                _mm256_mul_ps(vsc, _mm256_loadu_ps(sw.add(56))),
                ng7,
            );
        }

        let o0 = _mm256_loadu_ps(op);
        let o1 = _mm256_loadu_ps(op.add(8));
        let o2 = _mm256_loadu_ps(op.add(16));
        let o3 = _mm256_loadu_ps(op.add(24));
        let o4 = _mm256_loadu_ps(op.add(32));
        let o5 = _mm256_loadu_ps(op.add(40));
        let o6 = _mm256_loadu_ps(op.add(48));
        let o7 = _mm256_loadu_ps(op.add(56));

        let ap = ws.buf_a.as_mut_ptr().add(base);
        _mm256_storeu_ps(ap.add(128), o0);
        _mm256_storeu_ps(ap.add(136), o1);
        _mm256_storeu_ps(ap.add(144), o2);
        _mm256_storeu_ps(ap.add(152), o3);
        _mm256_storeu_ps(ap.add(160), o4);
        _mm256_storeu_ps(ap.add(168), o5);
        _mm256_storeu_ps(ap.add(176), o6);
        _mm256_storeu_ps(ap.add(184), o7);

        _mm256_storeu_ps(ap.add(192), ng0);
        _mm256_storeu_ps(ap.add(200), ng1);
        _mm256_storeu_ps(ap.add(208), ng2);
        _mm256_storeu_ps(ap.add(216), ng3);
        _mm256_storeu_ps(ap.add(224), ng4);
        _mm256_storeu_ps(ap.add(232), ng5);
        _mm256_storeu_ps(ap.add(240), ng6);
        _mm256_storeu_ps(ap.add(248), ng7);

        let xp = ws.x.as_mut_ptr().add(t * 64);
        _mm256_storeu_ps(xp, _mm256_add_ps(ng0, o0));
        _mm256_storeu_ps(xp.add(8), _mm256_add_ps(ng1, o1));
        _mm256_storeu_ps(xp.add(16), _mm256_add_ps(ng2, o2));
        _mm256_storeu_ps(xp.add(24), _mm256_add_ps(ng3, o3));
        _mm256_storeu_ps(xp.add(32), _mm256_add_ps(ng4, o4));
        _mm256_storeu_ps(xp.add(40), _mm256_add_ps(ng5, o5));
        _mm256_storeu_ps(xp.add(48), _mm256_add_ps(ng6, o6));
        _mm256_storeu_ps(xp.add(56), _mm256_add_ps(ng7, o7));
    }

    let dw0 = weights.morph_dw_w.as_ptr();
    let dw1 = weights.morph_dw_w.as_ptr().add(64);
    let dw2 = weights.morph_dw_w.as_ptr().add(128);
    let dwb = weights.morph_dw_b.as_ptr();
    let gw = weights.hnet_gate_w.as_ptr();
    let gb = weights.hnet_gate_b;
    let gw_inv = *gw.add(64);

    for t in 0..m {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let ap = ws.buf_a.as_mut_ptr().add(base);
        let sp = ws.buf_scratch.as_mut_ptr().add(t * 64);
        let cp = ws.x.as_ptr().add(t * 64);

        let mut g_acc = _mm256_setzero_ps();
        for j in 0..8 {
            let off = j * 8;
            let ml = if t > 0 {
                _mm256_loadu_ps(ws.x.as_ptr().add((t - 1) * 64 + off))
            } else {
                vzero
            };
            let mc = _mm256_loadu_ps(cp.add(off));
            let mr = if t + 1 < m {
                _mm256_loadu_ps(ws.x.as_ptr().add((t + 1) * 64 + off))
            } else {
                vzero
            };
            let mut mv = _mm256_fmadd_ps(
                ml,
                _mm256_loadu_ps(dw0.add(off)),
                _mm256_loadu_ps(dwb.add(off)),
            );
            mv = _mm256_fmadd_ps(mc, _mm256_loadu_ps(dw1.add(off)), mv);
            mv = _mm256_fmadd_ps(mr, _mm256_loadu_ps(dw2.add(off)), mv);
            mv = _mm256_max_ps(mv, vzero);
            _mm256_storeu_ps(ap.add(64 + off), mv);
            g_acc = _mm256_fmadd_ps(mv, _mm256_loadu_ps(gw.add(off)), g_acc);
        }

        let g_dot = gb + (tok.in_vocab as f32) * gw_inv + hsum256_ps(g_acc);
        let gamma = sigmoid_clamped(g_dot);
        let vg = _mm256_set1_ps(gamma);

        if tok.in_vocab != 0 {
            let slot = tok.lex_slot as usize;
            let lsc = f16_to_f32(*weights.lex_scale_f16.get_unchecked(slot));
            let v_lex_mul = _mm256_set1_ps((1.0 - gamma) * lsc);
            let lp = weights.lex_u8.as_ptr().add(slot * 64);
            for j in 0..8 {
                let off = j * 8;
                let em = _mm256_loadu_ps(ap.add(64 + off));
                let eo = _mm256_loadu_ps(ap.add(128 + off));
                let el = load_u8_deq8(lp.add(off), zp128);
                let blend = _mm256_fmadd_ps(el, v_lex_mul, _mm256_mul_ps(vg, em));
                _mm256_storeu_ps(ap.add(off), blend);
                _mm256_storeu_ps(sp.add(off), _mm256_add_ps(blend, eo));
            }
        } else {
            for j in 0..8 {
                let off = j * 8;
                let em = _mm256_loadu_ps(ap.add(64 + off));
                let eo = _mm256_loadu_ps(ap.add(128 + off));
                let blend = _mm256_mul_ps(vg, em);
                _mm256_storeu_ps(ap.add(off), blend);
                _mm256_storeu_ps(sp.add(off), _mm256_add_ps(blend, eo));
            }
        }
    }
}

/// Branchless in-register AVX2+FMA Scout mean+max pooling (`8` sum YMMs + `8` max YMMs).
#[inline]
fn scout_pool_and_head(s2_m64: &[f32], m: usize, head_w: &[f32], head_b: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { scout_pool_and_head_avx2(s2_m64, m, head_w, head_b) };
        }
    }
    let inv_m = 1.0 / (m as f32);
    let mut sum_pool = [0.0f32; 64];
    let mut max_pool = [-1.0e30f32; 64];
    for t in 0..m {
        let row = &s2_m64[t * 64..(t + 1) * 64];
        for k in 0..64 {
            let v = row[k];
            sum_pool[k] += v;
            if v > max_pool[k] {
                max_pool[k] = v;
            }
        }
    }
    let mut sc_dot = head_b;
    for k in 0..64 {
        sc_dot += (sum_pool[k] * inv_m) * head_w[k];
        sc_dot += max_pool[k] * head_w[64 + k];
    }
    sc_dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scout_pool_and_head_avx2(s2_m64: &[f32], m: usize, head_w: &[f32], head_b: f32) -> f32 {
    use core::arch::x86_64::*;
    let p0 = s2_m64.as_ptr();
    let mut s0 = _mm256_loadu_ps(p0);
    let mut s1 = _mm256_loadu_ps(p0.add(8));
    let mut s2 = _mm256_loadu_ps(p0.add(16));
    let mut s3 = _mm256_loadu_ps(p0.add(24));
    let mut s4 = _mm256_loadu_ps(p0.add(32));
    let mut s5 = _mm256_loadu_ps(p0.add(40));
    let mut s6 = _mm256_loadu_ps(p0.add(48));
    let mut s7 = _mm256_loadu_ps(p0.add(56));

    let mut x0 = s0;
    let mut x1 = s1;
    let mut x2 = s2;
    let mut x3 = s3;
    let mut x4 = s4;
    let mut x5 = s5;
    let mut x6 = s6;
    let mut x7 = s7;

    for t in 1..m {
        let rp = p0.add(t * 64);
        let v0 = _mm256_loadu_ps(rp);
        let v1 = _mm256_loadu_ps(rp.add(8));
        let v2 = _mm256_loadu_ps(rp.add(16));
        let v3 = _mm256_loadu_ps(rp.add(24));
        let v4 = _mm256_loadu_ps(rp.add(32));
        let v5 = _mm256_loadu_ps(rp.add(40));
        let v6 = _mm256_loadu_ps(rp.add(48));
        let v7 = _mm256_loadu_ps(rp.add(56));

        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        s2 = _mm256_add_ps(s2, v2);
        s3 = _mm256_add_ps(s3, v3);
        s4 = _mm256_add_ps(s4, v4);
        s5 = _mm256_add_ps(s5, v5);
        s6 = _mm256_add_ps(s6, v6);
        s7 = _mm256_add_ps(s7, v7);

        x0 = _mm256_max_ps(x0, v0);
        x1 = _mm256_max_ps(x1, v1);
        x2 = _mm256_max_ps(x2, v2);
        x3 = _mm256_max_ps(x3, v3);
        x4 = _mm256_max_ps(x4, v4);
        x5 = _mm256_max_ps(x5, v5);
        x6 = _mm256_max_ps(x6, v6);
        x7 = _mm256_max_ps(x7, v7);
    }

    let vinv = _mm256_set1_ps(1.0 / (m as f32));
    let wp = head_w.as_ptr();
    let wp_max = wp.add(64);

    let mut acc = _mm256_mul_ps(_mm256_mul_ps(s0, vinv), _mm256_loadu_ps(wp));
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s1, vinv), _mm256_loadu_ps(wp.add(8)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s2, vinv), _mm256_loadu_ps(wp.add(16)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s3, vinv), _mm256_loadu_ps(wp.add(24)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s4, vinv), _mm256_loadu_ps(wp.add(32)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s5, vinv), _mm256_loadu_ps(wp.add(40)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s6, vinv), _mm256_loadu_ps(wp.add(48)), acc);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(s7, vinv), _mm256_loadu_ps(wp.add(56)), acc);

    acc = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp_max), acc);
    acc = _mm256_fmadd_ps(x1, _mm256_loadu_ps(wp_max.add(8)), acc);
    acc = _mm256_fmadd_ps(x2, _mm256_loadu_ps(wp_max.add(16)), acc);
    acc = _mm256_fmadd_ps(x3, _mm256_loadu_ps(wp_max.add(24)), acc);
    acc = _mm256_fmadd_ps(x4, _mm256_loadu_ps(wp_max.add(32)), acc);
    acc = _mm256_fmadd_ps(x5, _mm256_loadu_ps(wp_max.add(40)), acc);
    acc = _mm256_fmadd_ps(x6, _mm256_loadu_ps(wp_max.add(48)), acc);
    acc = _mm256_fmadd_ps(x7, _mm256_loadu_ps(wp_max.add(56)), acc);

    head_b + hsum256_ps(acc)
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
    out_spans: &mut Vec<(usize, usize, usize, f32)>,
    mut debug_out: Option<&mut DebugChunkPotentials>,
) {
    out_spans.clear();
    if m == 0 {
        return;
    }
    debug_assert!(m <= MAX_CHUNK_M);

    // -----------------------------------------------------------------------
    // 1. Stem Embeddings (`e_lex`, `e_ng`, `e_ortho`), `dw_conv1d_k3`, and `H-Net` Router
    //    `ws.buf_a[0..m*256]` holds `stem_cat = [e_blend(64), e_morph(64), e_ortho(64), e_ng(64)]`.
    // -----------------------------------------------------------------------
    #[cfg(target_arch = "x86_64")]
    let used_avx2_stem = if kernel != KernelKind::ScalarRef
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        unsafe {
            compute_stem_avx2(weights, ws, m);
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2_stem = false;

    if !used_avx2_stem {
        for t in 0..m {
            let tok = ws.tok_ring[t];
            let base = t * 256;

            let o_src =
                &weights.ortho_f32[(tok.ortho_id as usize) * 64..(tok.ortho_id as usize + 1) * 64];
            ws.buf_a[base + 128..base + 192].copy_from_slice(o_src);

            let mut ng_acc = [0.0f32; 64];
            for s in 0..NUM_NGRAMS {
                let ng_id = tok.ngrams[s] as usize;
                if ng_id == 0 {
                    continue;
                }
                let sc = unsafe { *weights.ngram_scale_f32.get_unchecked(ng_id) };
                if sc == 0.0 {
                    continue;
                }
                let u_row = &weights.ngram_u8[ng_id * 64..(ng_id + 1) * 64];
                let sw_row = &weights.ngram_slot_w[s * 64..(s + 1) * 64];
                for k in 0..64 {
                    let deq = ((u_row[k] as i32 - 128) as f32) * sc;
                    ng_acc[k] += deq * sw_row[k];
                }
            }
            ws.buf_a[base + 192..base + 256].copy_from_slice(&ng_acc);

            for k in 0..64 {
                ws.x[t * 64 + k] = ng_acc[k] + o_src[k];
            }
        }

        let dw0 = &weights.morph_dw_w[0..64];
        let dw1 = &weights.morph_dw_w[64..128];
        let dw2 = &weights.morph_dw_w[128..192];
        let dwb = weights.morph_dw_b;
        let gw = weights.hnet_gate_w;
        let gb = weights.hnet_gate_b;

        for t in 0..m {
            let tok = ws.tok_ring[t];
            let base = t * 256;
            let m_cur = &ws.x[t * 64..(t + 1) * 64];

            let mut g_dot = gb + (tok.in_vocab as f32) * gw[64];
            let mut e_morph = [0.0f32; 64];
            for k in 0..64 {
                let ml = if t > 0 { ws.x[(t - 1) * 64 + k] } else { 0.0 };
                let mr = if t + 1 < m {
                    ws.x[(t + 1) * 64 + k]
                } else {
                    0.0
                };
                let mv = (ml * dw0[k] + m_cur[k] * dw1[k] + mr * dw2[k] + dwb[k]).max(0.0);
                e_morph[k] = mv;
                g_dot += mv * gw[k];
            }
            ws.buf_a[base + 64..base + 128].copy_from_slice(&e_morph);

            let gamma = sigmoid_clamped(g_dot);
            let one_minus_g = 1.0 - gamma;

            if tok.in_vocab != 0 {
                let slot = tok.lex_slot as usize;
                let lsc = f16_to_f32(unsafe { *weights.lex_scale_f16.get_unchecked(slot) });
                let l_row = &weights.lex_u8[slot * 64..(slot + 1) * 64];
                for k in 0..64 {
                    let e_lex_k = ((l_row[k] as i32 - 128) as f32) * lsc;
                    let blend = one_minus_g * e_lex_k + gamma * e_morph[k];
                    ws.buf_a[base + k] = blend;
                    ws.buf_scratch[t * 64 + k] = blend + ws.buf_a[base + 128 + k];
                }
            } else {
                for (k, &em) in e_morph.iter().enumerate() {
                    let blend = gamma * em;
                    ws.buf_a[base + k] = blend;
                    ws.buf_scratch[t * 64 + k] = blend + ws.buf_a[base + 128 + k];
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Embedded Micro-Scout (`d = 64`) Early-Exit Gate (`ws.x` scratch `[0..2*m*64]`)
    //    Uses `ner_gate_threshold` in `mode="ner"` (falling back to `gate_threshold` if absent).
    // -----------------------------------------------------------------------
    let eff_gate_threshold = match mode {
        InferMode::Ner => weights.cfg.ner_gate_threshold,
        InferMode::Pii => weights.cfg.gate_threshold,
    };
    let need_scout = debug_out.is_some() || (!bypass_scout && eff_gate_threshold > -50.0);

    let scout_logit = if need_scout {
        let m64 = m * 64;
        unit_rms_inplace(&mut ws.buf_scratch[..m64], m, 64);
        shift_channels_inplace(&mut ws.buf_scratch[..m64], m, 64, 5, 1, 8);
        // s1 in ws.x[0..m64]
        run_quant_linear_full(
            &weights.scout_fc1,
            kernel,
            &mut ws.buf_scratch[..m64],
            &mut ws.u_pad,
            &mut ws.row_scales,
            &mut ws.acc_i32,
            m,
            &mut ws.x[..m64],
            EpilogueAct::Relu,
            false,
        );
        // s2_in = shift(rms(s1), 5, 2, 8) -> ws.buf_scratch[0..m64]
        ws.buf_scratch[..m64].copy_from_slice(&ws.x[..m64]);
        unit_rms_inplace(&mut ws.buf_scratch[..m64], m, 64);
        shift_channels_inplace(&mut ws.buf_scratch[..m64], m, 64, 5, 2, 8);
        // s2 = s1 + relu(scout_fc2(s2_in)) accumulated onto ws.x[0..m64]
        run_quant_linear_full(
            &weights.scout_fc2,
            kernel,
            &mut ws.buf_scratch[..m64],
            &mut ws.u_pad,
            &mut ws.row_scales,
            &mut ws.acc_i32,
            m,
            &mut ws.x[..m64],
            EpilogueAct::Relu,
            true,
        );

        scout_pool_and_head(&ws.x[..m64], m, weights.scout_head_w, weights.scout_head_b)
    } else {
        0.0f32
    };

    if !bypass_scout && debug_out.is_none() && scout_logit < eff_gate_threshold {
        return;
    }

    // -----------------------------------------------------------------------
    // 3. `d = 256` Stem Projection (`ws.buf_a` -> `ws.x`)
    // -----------------------------------------------------------------------
    unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
    run_quant_linear_full(
        &weights.stem_proj,
        kernel,
        &mut ws.buf_a[..m * D_MODEL],
        &mut ws.u_pad,
        &mut ws.row_scales,
        &mut ws.acc_i32,
        m,
        &mut ws.x[..m * D_MODEL],
        EpilogueAct::Identity,
        false,
    );

    // -----------------------------------------------------------------------
    // 4. 6-Layer Hybrid `Windowed-RoPE` + `Bi-Gated-DeltaNet` + `OutlierFreeFFN` Backbone
    // -----------------------------------------------------------------------
    let radius = weights.cfg.window_radius;
    for layer in &weights.layers {
        // 4a. Windowed-RoPE local self-attention (`w = 25`, in-place RMS + shift)
        ws.buf_a[..m * D_MODEL].copy_from_slice(&ws.x[..m * D_MODEL]);
        unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
        shift_channels_inplace(
            &mut ws.buf_a[..m * D_MODEL],
            m,
            D_MODEL,
            layer.kernel_size,
            layer.dilation,
            32,
        );
        fwht_blocks_inplace(&mut ws.buf_a[..m * D_MODEL], 256);
        quantize_activations_u8_zp128(
            &ws.buf_a[..m * D_MODEL],
            m,
            D_MODEL,
            Some(layer.attn_qkv.act_scale),
            &mut ws.u_pad,
            &mut ws.row_scales,
        );

        // Stack buffers `q_h` & `v_h` (<= 96 KB combined) + `ws.buf_scratch[..m*64]` (`k_h`).
        let mut q_h_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * 64]>::uninit();
        let q_h_buf: &mut [f32] =
            unsafe { core::slice::from_raw_parts_mut(q_h_uninit.as_mut_ptr() as *mut f32, m * 64) };
        let mut v_h_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * 64]>::uninit();
        let v_h_buf: &mut [f32] =
            unsafe { core::slice::from_raw_parts_mut(v_h_uninit.as_mut_ptr() as *mut f32, m * 64) };
        let k_h_buf = &mut ws.buf_scratch[..m * 64];

        for h in 0..4 {
            let q_col0 = h * 64;
            let k_col0 = 256 + h * 64;
            let v_col0 = 512 + h * 64;

            run_quant_linear_submatrix(
                &layer.attn_qkv,
                kernel,
                &ws.u_pad,
                &ws.row_scales,
                &mut ws.acc_i32,
                m,
                q_col0,
                64,
                q_h_buf,
                64,
                0,
                EpilogueAct::Identity,
                false,
            );
            apply_rope_head64_inplace(q_h_buf, m, &weights.rope_cos, &weights.rope_sin, 0.125);

            run_quant_linear_submatrix(
                &layer.attn_qkv,
                kernel,
                &ws.u_pad,
                &ws.row_scales,
                &mut ws.acc_i32,
                m,
                k_col0,
                64,
                k_h_buf,
                64,
                0,
                EpilogueAct::Identity,
                false,
            );
            apply_rope_head64_inplace(k_h_buf, m, &weights.rope_cos, &weights.rope_sin, 1.0);

            run_quant_linear_submatrix(
                &layer.attn_qkv,
                kernel,
                &ws.u_pad,
                &ws.row_scales,
                &mut ws.acc_i32,
                m,
                v_col0,
                64,
                v_h_buf,
                64,
                0,
                EpilogueAct::Identity,
                false,
            );

            windowed_attn_head64(
                q_h_buf,
                k_h_buf,
                v_h_buf,
                m,
                radius,
                &mut ws.buf_a[..m * D_MODEL],
                q_col0,
                0,
                m,
            );
        }

        // `x += attn_out(rms(ctx))` in-place on `ws.buf_a`
        unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
        run_quant_linear_full(
            &layer.attn_out,
            kernel,
            &mut ws.buf_a[..m * D_MODEL],
            &mut ws.u_pad,
            &mut ws.row_scales,
            &mut ws.acc_i32,
            m,
            &mut ws.x[..m * D_MODEL],
            EpilogueAct::Identity,
            true,
        );

        // 4b. Bi-Gated-DeltaNet (layers 1, 3, 5; 4 KB state per head)
        if let (Some(delta_in), Some(delta_out)) = (&layer.delta_in, &layer.delta_out) {
            ws.buf_a[..m * D_MODEL].copy_from_slice(&ws.x[..m * D_MODEL]);
            unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
            fwht_blocks_inplace(&mut ws.buf_a[..m * D_MODEL], 256);
            quantize_activations_u8_zp128(
                &ws.buf_a[..m * D_MODEL],
                m,
                D_MODEL,
                Some(delta_in.act_scale),
                &mut ws.u_pad,
                &mut ws.row_scales,
            );

            let m32 = m * 32;
            let m128 = m * 128;
            // `ws.buf_scratch` (15,360 floats) holds `gates [192*16]` + `qd_h [6,144]` + `kd_h [6,144]`.
            let (gates_all, qk_rest) = ws.buf_scratch.split_at_mut(MAX_CHUNK_M * 16);
            let (qd_h_all, kd_h_all) = qk_rest.split_at_mut(MAX_CHUNK_M * 32);
            // `ws.buf_a` (49,152 floats) holds `o_sum [192*128]` + `vd_h [6,144]`.
            let (o_sum_all, vd_h_all) = ws.buf_a.split_at_mut(MAX_CHUNK_M * 128);

            let gates_buf = &mut gates_all[..m * 16];
            let qd_h = &mut qd_h_all[..m32];
            let kd_h = &mut kd_h_all[..m32];
            let vd_h = &mut vd_h_all[..m32];
            let o_sum = &mut o_sum_all[..m128];

            run_quant_linear_submatrix(
                delta_in,
                kernel,
                &ws.u_pad,
                &ws.row_scales,
                &mut ws.acc_i32,
                m,
                384,
                16,
                gates_buf,
                16,
                0,
                EpilogueAct::Identity,
                false,
            );

            for head in 0..4 {
                let h_col = head * 32;
                run_quant_linear_submatrix(
                    delta_in,
                    kernel,
                    &ws.u_pad,
                    &ws.row_scales,
                    &mut ws.acc_i32,
                    m,
                    h_col,
                    32,
                    qd_h,
                    32,
                    0,
                    EpilogueAct::Identity,
                    false,
                );
                run_quant_linear_submatrix(
                    delta_in,
                    kernel,
                    &ws.u_pad,
                    &ws.row_scales,
                    &mut ws.acc_i32,
                    m,
                    128 + h_col,
                    32,
                    kd_h,
                    32,
                    0,
                    EpilogueAct::Identity,
                    false,
                );
                run_quant_linear_submatrix(
                    delta_in,
                    kernel,
                    &ws.u_pad,
                    &ws.row_scales,
                    &mut ws.acc_i32,
                    m,
                    256 + h_col,
                    32,
                    vd_h,
                    32,
                    0,
                    EpilogueAct::Identity,
                    false,
                );

                #[cfg(target_arch = "x86_64")]
                {
                    if kernel != KernelKind::ScalarRef
                        && std::is_x86_feature_detected!("avx2")
                        && std::is_x86_feature_detected!("fma")
                    {
                        unsafe {
                            delta_head_scan_avx2(qd_h, kd_h, vd_h, gates_buf, head, m, o_sum);
                        }
                        continue;
                    }
                }
                delta_head_scan_scalar(qd_h, kd_h, vd_h, gates_buf, head, m, o_sum);
            }

            unit_rms_inplace(&mut ws.buf_a[..m128], m, 128);
            run_quant_linear_full(
                delta_out,
                kernel,
                &mut ws.buf_a[..m128],
                &mut ws.u_pad,
                &mut ws.row_scales,
                &mut ws.acc_i32,
                m,
                &mut ws.x[..m * D_MODEL],
                EpilogueAct::Identity,
                true,
            );
        }

        // 4c. Outlier-Free ReLU6 FFN (256 -> 512 -> 256, striped by B = 96 tokens in ws.buf_a)
        let mut r0 = 0usize;
        while r0 < m {
            let bm = (m - r0).min(96);
            unit_rms_rows(
                &ws.x[r0 * D_MODEL..(r0 + bm) * D_MODEL],
                &mut ws.buf_a[..bm * D_MODEL],
                bm,
                D_MODEL,
            );
            fwht_blocks_inplace(&mut ws.buf_a[..bm * D_MODEL], layer.ffn_up.fwht_size);
            quantize_activations_u8_zp128(
                &ws.buf_a[..bm * D_MODEL],
                bm,
                D_MODEL,
                Some(layer.ffn_up.act_scale),
                &mut ws.u_pad,
                &mut ws.row_scales,
            );
            run_quant_linear_submatrix(
                &layer.ffn_up,
                kernel,
                &ws.u_pad,
                &ws.row_scales,
                &mut ws.acc_i32,
                bm,
                0,
                D_FF,
                &mut ws.buf_a[..bm * D_FF],
                D_FF,
                0,
                EpilogueAct::Relu6,
                false,
            );
            unit_rms_inplace(&mut ws.buf_a[..bm * D_FF], bm, D_FF);
            run_quant_linear_full(
                &layer.ffn_down,
                kernel,
                &mut ws.buf_a[..bm * D_FF],
                &mut ws.u_pad,
                &mut ws.row_scales,
                &mut ws.acc_i32,
                bm,
                &mut ws.x[r0 * D_MODEL..(r0 + bm) * D_MODEL],
                EpilogueAct::Identity,
                true,
            );
            r0 += bm;
        }
    }

    // -----------------------------------------------------------------------
    // 5. Dual-Mode Factorized Bilinear Semi-Markov CRF + Viterbi
    //    Rows `0..m.min(128)` in `ws.x`, rows `128..m` in `ws.buf_a`.
    // -----------------------------------------------------------------------
    let crf_head = match mode {
        InferMode::Ner => weights.crf_ner.as_ref().unwrap_or(&weights.crf_pii),
        InferMode::Pii => &weights.crf_pii,
    };

    ws.buf_a[..m * D_MODEL].copy_from_slice(&ws.x[..m * D_MODEL]);
    unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
    fwht_blocks_inplace(&mut ws.buf_a[..m * D_MODEL], 256);
    quantize_activations_u8_zp128(
        &ws.buf_a[..m * D_MODEL],
        m,
        D_MODEL,
        Some(crf_head.proj.act_scale),
        &mut ws.u_pad,
        &mut ws.row_scales,
    );

    #[inline(always)]
    fn get_hp_row<'w>(ws_x: &'w [f32], ws_a: &'w [f32], t: usize) -> &'w [f32] {
        if t < 128 {
            &ws_x[t * 368..(t + 1) * 368]
        } else {
            let r = t - 128;
            &ws_a[r * 368..(r + 1) * 368]
        }
    }

    let crf_is_per_only = crf_head.proj.bias[1] <= -12.0 && crf_head.proj.bias[2] <= -12.0;
    let m_lo = m.min(128);
    let scale_ds = 1.0f32 / (48.0f32).sqrt();
    let w_emb = crf_head.width_emb; // [20, 3, 48]

    if label_mask == 0x1 && debug_out.is_none() {
        // 5a. Compute only the `224` `PER`/`psi_O` columns (`0..128` & `192..288`) first.
        run_quant_linear_submatrix(
            &crf_head.proj,
            kernel,
            &ws.u_pad[..m_lo * D_MODEL],
            &ws.row_scales[..m_lo],
            &mut ws.acc_i32,
            m_lo,
            0,
            128,
            &mut ws.x[..m_lo * 368],
            368,
            0,
            EpilogueAct::Identity,
            false,
        );
        run_quant_linear_submatrix(
            &crf_head.proj,
            kernel,
            &ws.u_pad[..m_lo * D_MODEL],
            &ws.row_scales[..m_lo],
            &mut ws.acc_i32,
            m_lo,
            192,
            96,
            &mut ws.x[..m_lo * 368],
            368,
            192,
            EpilogueAct::Identity,
            false,
        );
        if m > 128 {
            let m_hi = m - 128;
            run_quant_linear_submatrix(
                &crf_head.proj,
                kernel,
                &ws.u_pad[128 * D_MODEL..m * D_MODEL],
                &ws.row_scales[128..m],
                &mut ws.acc_i32,
                m_hi,
                0,
                128,
                &mut ws.buf_a[..m_hi * 368],
                368,
                0,
                EpilogueAct::Identity,
                false,
            );
            run_quant_linear_submatrix(
                &crf_head.proj,
                kernel,
                &ws.u_pad[128 * D_MODEL..m * D_MODEL],
                &ws.row_scales[128..m],
                &mut ws.acc_i32,
                m_hi,
                192,
                96,
                &mut ws.buf_a[..m_hi * 368],
                368,
                192,
                EpilogueAct::Identity,
                false,
            );
        }

        let mut psi_o = [0.0f32; MAX_CHUNK_M];
        let mut prefix_o = [0.0f32; MAX_CHUNK_M + 1];
        for t in 0..m {
            let v = get_hp_row(&ws.x, &ws.buf_a, t)[6];
            psi_o[t] = v;
            prefix_o[t + 1] = prefix_o[t] + v;
        }

        let psi_by_end = &mut ws.buf_scratch[..m * MAX_C * 24];
        #[cfg(target_arch = "x86_64")]
        let used_avx2_c0 = if kernel != KernelKind::ScalarRef
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            unsafe {
                compute_semi_crf_potentials_avx2(
                    &ws.x, &ws.buf_a, w_emb, m, 0, 1, scale_ds, psi_by_end,
                );
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_avx2_c0 = false;

        if !used_avx2_c0 {
            for s in 0..m {
                let hp_s = get_hp_row(&ws.x, &ws.buf_a, s);
                let qs_s = &hp_s[67..115];
                let d_lim = MAX_W.min(m - s);
                for d in 0..d_lim {
                    let e = s + d;
                    let hp_e = get_hp_row(&ws.x, &ws.buf_a, e);
                    let ke_e = &hp_e[211..259];
                    let we_d = &w_emb[d * 144..d * 144 + 48];
                    let mut dot = 0.0f32;
                    for r in 0..48 {
                        dot += qs_s[r] * (ke_e[r] + we_d[r]);
                    }
                    psi_by_end[(e * MAX_C) * 24 + d] =
                        hp_s[0] + hp_e[3] + hp_s[7 + d * 3] + dot * scale_ds;
                }
            }
        }

        // 5b. Exact graph-substitution upper-bound pre-filter:
        // Replacing the first `PER` segment `(s, e=s+d, 0)` in any 4-state segmentation `y` with
        // `d + 1` single-token `O` segments changes total score `Phi(y) - Phi(y')` by at most
        // `psi(s,d,0) - sum_{t=s..=e} psi_O[t] - d * T[3,3] + U_in(s) + U_out(e)`.
        // When strictly `< -1e-5` for all `(s, d)`, no optimal 4-state path can contain `PER`.
        let tr = crf_head.trans;
        let t_oo = tr[15];
        let u_in_s0 = tr[12] - t_oo;
        let mut u_in_any = tr[0] - tr[3];
        for a in 1..4 {
            let diff = tr[a * 4] - tr[a * 4 + 3];
            if diff > u_in_any {
                u_in_any = diff;
            }
        }
        let mut u_out_mid = tr[0] - tr[12];
        for b in 1..4 {
            let diff = tr[b] - tr[12 + b];
            if diff > u_out_mid {
                u_out_mid = diff;
            }
        }

        let mut has_viable_per = false;
        'check_per: for s in 0..m {
            let u_in = if s == 0 { u_in_s0 } else { u_in_any };
            let pref_s = prefix_o[s];
            let d_lim = MAX_W.min(m - s);
            for d in 0..d_lim {
                let e = s + d;
                let u_out = if e + 1 < m { u_out_mid } else { 0.0 };
                let ub_gain = psi_by_end[(e * MAX_C) * 24 + d]
                    - (prefix_o[e + 1] - pref_s)
                    - (d as f32) * t_oo
                    + u_in
                    + u_out;
                if ub_gain >= -1.0e-5 {
                    has_viable_per = true;
                    break 'check_per;
                }
            }
        }

        if !has_viable_per {
            return;
        }

        // 5c. Viable `PER` candidate exists: if 4-state CRF head is active, compute remaining `144` `LOC`/`ORG` columns.
        let active_c = if crf_is_per_only {
            1usize
        } else {
            run_quant_linear_submatrix(
                &crf_head.proj,
                kernel,
                &ws.u_pad[..m_lo * D_MODEL],
                &ws.row_scales[..m_lo],
                &mut ws.acc_i32,
                m_lo,
                128,
                64,
                &mut ws.x[..m_lo * 368],
                368,
                128,
                EpilogueAct::Identity,
                false,
            );
            run_quant_linear_submatrix(
                &crf_head.proj,
                kernel,
                &ws.u_pad[..m_lo * D_MODEL],
                &ws.row_scales[..m_lo],
                &mut ws.acc_i32,
                m_lo,
                288,
                80,
                &mut ws.x[..m_lo * 368],
                368,
                288,
                EpilogueAct::Identity,
                false,
            );
            if m > 128 {
                let m_hi = m - 128;
                run_quant_linear_submatrix(
                    &crf_head.proj,
                    kernel,
                    &ws.u_pad[128 * D_MODEL..m * D_MODEL],
                    &ws.row_scales[128..m],
                    &mut ws.acc_i32,
                    m_hi,
                    128,
                    64,
                    &mut ws.buf_a[..m_hi * 368],
                    368,
                    128,
                    EpilogueAct::Identity,
                    false,
                );
                run_quant_linear_submatrix(
                    &crf_head.proj,
                    kernel,
                    &ws.u_pad[128 * D_MODEL..m * D_MODEL],
                    &ws.row_scales[128..m],
                    &mut ws.acc_i32,
                    m_hi,
                    288,
                    80,
                    &mut ws.buf_a[..m_hi * 368],
                    368,
                    288,
                    EpilogueAct::Identity,
                    false,
                );
            }

            let psi_by_end2 = &mut ws.buf_scratch[..m * MAX_C * 24];
            #[cfg(target_arch = "x86_64")]
            let used_avx2_c12 = if kernel != KernelKind::ScalarRef
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                unsafe {
                    compute_semi_crf_potentials_avx2(
                        &ws.x,
                        &ws.buf_a,
                        w_emb,
                        m,
                        1,
                        MAX_C,
                        scale_ds,
                        psi_by_end2,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let used_avx2_c12 = false;

            if !used_avx2_c12 {
                for s in 0..m {
                    let hp_s = get_hp_row(&ws.x, &ws.buf_a, s);
                    let qs_s = &hp_s[67..211];
                    let d_lim = MAX_W.min(m - s);
                    for d in 0..d_lim {
                        let e = s + d;
                        let hp_e = get_hp_row(&ws.x, &ws.buf_a, e);
                        let ke_e = &hp_e[211..355];
                        let we_d = &w_emb[d * 144..(d + 1) * 144];
                        let uw_base = 7 + d * 3;
                        for c in 1..MAX_C {
                            let off = c * 48;
                            let mut dot = 0.0f32;
                            for r in 0..48 {
                                dot += qs_s[off + r] * (ke_e[off + r] + we_d[off + r]);
                            }
                            psi_by_end2[(e * MAX_C + c) * 24 + d] =
                                hp_s[c] + hp_e[3 + c] + hp_s[uw_base + c] + dot * scale_ds;
                        }
                    }
                }
            }
            MAX_C
        };

        viterbi_decode_semi_crf(
            &ws.buf_scratch[..m * MAX_C * 24],
            &psi_o[..m],
            crf_head.trans,
            m,
            active_c,
            &mut ws.viterbi_back,
            out_spans,
        );
        return;
    }

    // General multi-label (`label_mask != 0x1`) or `debug_out.is_some()` path: full 368 columns + 4-state Viterbi.
    run_quant_linear_submatrix(
        &crf_head.proj,
        kernel,
        &ws.u_pad[..m_lo * D_MODEL],
        &ws.row_scales[..m_lo],
        &mut ws.acc_i32,
        m_lo,
        0,
        368,
        &mut ws.x[..m_lo * 368],
        368,
        0,
        EpilogueAct::Identity,
        false,
    );
    if m > 128 {
        let m_hi = m - 128;
        run_quant_linear_submatrix(
            &crf_head.proj,
            kernel,
            &ws.u_pad[128 * D_MODEL..m * D_MODEL],
            &ws.row_scales[128..m],
            &mut ws.acc_i32,
            m_hi,
            0,
            368,
            &mut ws.buf_a[..m_hi * 368],
            368,
            0,
            EpilogueAct::Identity,
            false,
        );
    }

    let mut psi_o = [0.0f32; MAX_CHUNK_M];
    for (t, dst) in psi_o.iter_mut().enumerate().take(m) {
        *dst = get_hp_row(&ws.x, &ws.buf_a, t)[6];
    }

    let psi_by_end = &mut ws.buf_scratch[..m * MAX_C * 24];

    #[cfg(target_arch = "x86_64")]
    let used_avx2_crf = if kernel != KernelKind::ScalarRef
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        unsafe {
            compute_semi_crf_potentials_avx2(
                &ws.x, &ws.buf_a, w_emb, m, 0, MAX_C, scale_ds, psi_by_end,
            );
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx2_crf = false;

    if !used_avx2_crf {
        for s in 0..m {
            let hp_s = get_hp_row(&ws.x, &ws.buf_a, s);
            let qs_s = &hp_s[67..211];
            let d_lim = MAX_W.min(m - s);

            for d in 0..d_lim {
                let e = s + d;
                let hp_e = get_hp_row(&ws.x, &ws.buf_a, e);
                let ke_e = &hp_e[211..355];
                let we_d = &w_emb[d * 144..(d + 1) * 144];
                let uw_base = 7 + d * 3;

                for c in 0..MAX_C {
                    let off = c * 48;
                    let mut dot = 0.0f32;
                    for r in 0..48 {
                        dot += qs_s[off + r] * (ke_e[off + r] + we_d[off + r]);
                    }
                    psi_by_end[(e * MAX_C + c) * 24 + d] =
                        hp_s[c] + hp_e[3 + c] + hp_s[uw_base + c] + dot * scale_ds;
                }
            }
        }
    }

    viterbi_decode_semi_crf(
        psi_by_end,
        &psi_o[..m],
        crf_head.trans,
        m,
        MAX_C,
        &mut ws.viterbi_back,
        out_spans,
    );

    if let Some(dbg) = &mut debug_out {
        dbg.valid_len = m;
        dbg.scout_logit = scout_logit;
        dbg.psi_o = psi_o[..m].to_vec();
        dbg.psi_span_width0.clear();
        for s in 0..m {
            dbg.psi_span_width0.push([
                psi_by_end[(s * MAX_C) * 24],
                psi_by_end[(s * MAX_C + 1) * 24],
                psi_by_end[(s * MAX_C + 2) * 24],
            ]);
        }
        dbg.spans = out_spans.clone();
    }
}

/// Stream a UTF-8 document slice `[slice_start..slice_limit)` through the `ThreadWorkspace` ring buffer.
#[allow(clippy::too_many_arguments)]
pub fn stream_infer_slice(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    full_text: &str,
    slice_start: usize,
    slice_limit: usize,
    char_base: u32,
    owned_char_end_excl: Option<u32>,
    label_mask: u32,
    kernel: KernelKind,
    mode: InferMode,
    bypass_scout: bool,
    out_candidates: &mut Vec<DecodedSpan>,
) {
    let max_w = weights.cfg.max_chunk_tokens.min(MAX_CHUNK_M);
    let stride = weights.cfg.stride_tokens.min(max_w).max(1);
    let overlap = max_w.saturating_sub(stride);
    let half_ov = (overlap / 2) as f32;

    let mut cursor = StreamCursor::from_slice(full_text, slice_start, slice_limit, char_base);
    let mut wlen = cursor.next_tokens(
        full_text,
        Some(&weights.mphf),
        &mut ws.tok_scratch,
        &mut ws.tok_ring[..max_w],
    );
    if wlen == 0 {
        return;
    }

    let mut chunk_spans = Vec::with_capacity(16);
    let mut chunk_idx = 0usize;

    loop {
        let is_last_chunk = wlen < max_w || {
            // Peek if any non-ws token remains before `slice_limit`
            let mut probe = cursor;
            let mut tmp_tok = [TokFeat::default(); 1];
            probe.next_tokens(full_text, None, &mut ws.tok_scratch, &mut tmp_tok) == 0
        };

        forward_chunk_ragged(
            weights,
            ws,
            wlen,
            label_mask,
            kernel,
            mode,
            bypass_scout,
            &mut chunk_spans,
            None,
        );

        let min_mid = if chunk_idx == 0 { 0.0f32 } else { half_ov };
        let max_mid = if is_last_chunk {
            wlen as f32
        } else {
            (max_w as f32) - half_ov
        };

        for &(s_tok, e_tok, lbl_id, prob) in &chunk_spans {
            if (label_mask & (1u32 << lbl_id)) == 0 {
                continue;
            }
            let mid = 0.5 * ((s_tok + e_tok) as f32);
            if mid < min_mid || mid >= max_mid {
                continue;
            }
            let cs = ws.tok_ring[s_tok].char_start;
            let ce = ws.tok_ring[e_tok].char_end;
            if ce <= cs {
                continue;
            }
            // In parallel slice streaming with halo, only keep spans whose start_char belongs to `[char_base, owned_char_end_excl)`
            if let Some(max_cs) = owned_char_end_excl {
                if cs < char_base || cs >= max_cs {
                    continue;
                }
            }
            out_candidates.push(DecodedSpan {
                start_char: cs,
                end_char: ce,
                label_id: lbl_id as u32,
                score: prob,
            });
        }

        if is_last_chunk {
            break;
        }

        // Slide overlap tokens `[stride..max_w]` -> `[0..overlap]` in ring buffer.
        if overlap > 0 {
            ws.tok_ring.copy_within(stride..max_w, 0);
        }
        let added = cursor.next_tokens(
            full_text,
            Some(&weights.mphf),
            &mut ws.tok_scratch,
            &mut ws.tok_ring[overlap..max_w],
        );
        if added == 0 {
            break;
        }
        wlen = overlap + added;
        chunk_idx += 1;
    }
}

/// Deduplicate and resolve cross-window boundary overlaps by posterior score.
pub fn finalize_document_spans(cands: &mut Vec<DecodedSpan>) {
    if cands.len() <= 1 {
        return;
    }

    // 1. Dedup identical `(start_char, end_char, label_id)` keeping max `score`
    cands.sort_unstable_by(|a, b| {
        a.start_char
            .cmp(&b.start_char)
            .then_with(|| a.end_char.cmp(&b.end_char))
            .then_with(|| a.label_id.cmp(&b.label_id))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    cands.dedup_by(|b, a| {
        // `a` is kept if true; sorted highest score first so `a` already has max score.
        a.start_char == b.start_char && a.end_char == b.end_char && a.label_id == b.label_id
    });

    if cands.len() <= 1 {
        return;
    }

    // Fast linear check when already non-overlapping.
    let mut any_overlap = false;
    for w in cands.windows(2) {
        if w[1].start_char < w[0].end_char {
            any_overlap = true;
            break;
        }
    }
    if !any_overlap {
        return;
    }

    // Rare cross-window boundary conflict: rank by `(score, span_len)` descending
    cands.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (b.end_char - b.start_char).cmp(&(a.end_char - a.start_char)))
    });
    let mut accepted: Vec<DecodedSpan> = Vec::with_capacity(cands.len());
    for &sp in cands.iter() {
        let conflict = accepted
            .iter()
            .any(|ac| !(sp.end_char <= ac.start_char || sp.start_char >= ac.end_char));
        if !conflict {
            accepted.push(sp);
        }
    }
    accepted.sort_unstable_by(|a, b| {
        a.start_char
            .cmp(&b.start_char)
            .then_with(|| a.end_char.cmp(&b.end_char))
    });
    *cands = accepted;
}
