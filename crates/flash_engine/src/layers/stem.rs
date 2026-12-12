//! Stem embedding lookup (`v1`/`u2` and `katana_v020` `SO(2)^16` affix rotor),
//! depthwise `k=3` morphological conv, H-Net dynamic router, and Micro-Scout early-exit gate.

use crate::fln::f16_to_f32;
use crate::kernels::{EpilogueAct, KernelKind};
use crate::tokenizer::NUM_NGRAMS;

#[cfg(target_arch = "x86_64")]
use super::hsum256_ps;
use super::{
    run_quant_linear_full, shift_channels_inplace, sigmoid_clamped, unit_rms_inplace, InferMode,
    ModelWeights, ThreadWorkspace, D_MODEL, MAX_CHUNK_M,
};

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_u8_deq8(
    ptr: *const u8,
    zp: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let b8 = _mm_loadl_epi64(ptr as *const __m128i);
    let i32x8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(b8), zp);
    _mm256_cvtepi32_ps(i32x8)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_u4_zp8_deq8(
    ptr4: *const u8,
    zp: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let raw32 = core::ptr::read_unaligned(ptr4 as *const u32);
    let lo4 = _mm_cvtsi32_si128((raw32 & 0x0F0F_0F0F) as i32);
    let hi4 = _mm_cvtsi32_si128(((raw32 >> 4) & 0x0F0F_0F0F) as i32);
    let bytes8 = _mm_unpacklo_epi8(lo4, hi4);
    let i32x8 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes8), zp);
    _mm256_cvtepi32_ps(i32x8)
}

/// Dispatch stem embeddings + depthwise morphological conv + H-Net router into `ws.buf_a` (`[m, 256]`)
/// and `ws.buf_scratch` (`[m, 64]` scout input).
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
pub(super) fn compute_stem(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    kernel: KernelKind,
    u_chain_out: &mut [[f32; 32]; MAX_CHUNK_M],
) {
    if weights.katana_root.is_some() {
        #[cfg(target_arch = "x86_64")]
        if kernel != KernelKind::ScalarRef
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            unsafe {
                compute_stem_v020_avx2(weights, ws, m, u_chain_out);
            }
            return;
        }
        compute_stem_v020_scalar(weights, ws, m, u_chain_out);
    } else {
        #[cfg(target_arch = "x86_64")]
        if kernel != KernelKind::ScalarRef
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            unsafe {
                compute_stem_legacy_avx2(weights, ws, m);
            }
            return;
        }
        compute_stem_legacy_scalar(weights, ws, m);
    }
}

/// Run Embedded Micro-Scout (`d = 64`) and return `(scout_logit, should_early_exit)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_micro_scout(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    kernel: KernelKind,
    mode: InferMode,
    bypass_scout: bool,
    need_debug: bool,
) -> (f32, bool) {
    let eff_gate_threshold = match mode {
        InferMode::Ner => weights.cfg.ner_gate_threshold,
        InferMode::Pii => weights.cfg.gate_threshold,
    };
    let need_scout = need_debug || (!bypass_scout && eff_gate_threshold > -50.0);
    if !need_scout {
        return (0.0f32, false);
    }

    let m64 = m * 64;
    unit_rms_inplace(&mut ws.buf_scratch[..m64], m, 64);
    shift_channels_inplace(&mut ws.buf_scratch[..m64], m, 64, 5, 1, 8);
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

    ws.buf_scratch[..m64].copy_from_slice(&ws.x[..m64]);
    unit_rms_inplace(&mut ws.buf_scratch[..m64], m, 64);
    shift_channels_inplace(&mut ws.buf_scratch[..m64], m, 64, 5, 2, 8);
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

    let scout_logit =
        scout_pool_and_head(&ws.x[..m64], m, weights.scout_head_w, weights.scout_head_b);
    let early_exit = !bypass_scout && !need_debug && scout_logit < eff_gate_threshold;
    (scout_logit, early_exit)
}

/// Project 256-dim stem concatenation (`ws.buf_a`) into `ws.x`.
#[inline]
pub(super) fn run_stem_projection(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    kernel: KernelKind,
) {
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
}

/// AVX2+FMA legacy (`v1` / `u2`) Stem Embedding + Depthwise `k=3` Morph Conv + H-Net Router.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_stem_legacy_avx2(weights: &ModelWeights<'_>, ws: &mut ThreadWorkspace, m: usize) {
    use core::arch::x86_64::*;
    let zp128 = _mm256_set1_epi32(128);
    let zp8 = _mm256_set1_epi32(8);
    let vzero = _mm256_setzero_ps();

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
            if weights.is_lex_u4 {
                let lp = weights.lex_u8.as_ptr().add(slot * 32);
                for j in 0..8 {
                    let off = j * 8;
                    let em = _mm256_loadu_ps(ap.add(64 + off));
                    let eo = _mm256_loadu_ps(ap.add(128 + off));
                    let el = load_u4_zp8_deq8(lp.add(j * 4), zp8);
                    let blend = _mm256_fmadd_ps(el, v_lex_mul, _mm256_mul_ps(vg, em));
                    _mm256_storeu_ps(ap.add(off), blend);
                    _mm256_storeu_ps(sp.add(off), _mm256_add_ps(blend, eo));
                }
            } else {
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

/// Scalar legacy (`v1` / `u2`) Stem Embedding + Depthwise `k=3` Morph Conv + H-Net Router.
fn compute_stem_legacy_scalar(weights: &ModelWeights<'_>, ws: &mut ThreadWorkspace, m: usize) {
    for t in 0..m {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let o_src =
            &weights.ortho_f32[(tok.ortho_id as usize) * 64..(tok.ortho_id as usize + 1) * 64];
        ws.buf_a[base + 128..base + 192].copy_from_slice(o_src);

        let mut ng_acc = [0.0f32; 64];
        for (s, &ng_raw) in tok.ngrams.iter().enumerate().take(NUM_NGRAMS) {
            let ng_id = ng_raw as usize;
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
            if weights.is_lex_u4 {
                let l_row = &weights.lex_u8[slot * 32..(slot + 1) * 32];
                for (j, &byte) in l_row.iter().enumerate() {
                    let k0 = 2 * j;
                    let k1 = 2 * j + 1;
                    let el0 = (((byte & 0x0F) as i32 - 8) as f32) * lsc;
                    let el1 = ((((byte >> 4) & 0x0F) as i32 - 8) as f32) * lsc;
                    let b0 = one_minus_g * el0 + gamma * e_morph[k0];
                    let b1 = one_minus_g * el1 + gamma * e_morph[k1];
                    ws.buf_a[base + k0] = b0;
                    ws.buf_a[base + k1] = b1;
                    ws.buf_scratch[t * 64 + k0] = b0 + ws.buf_a[base + 128 + k0];
                    ws.buf_scratch[t * 64 + k1] = b1 + ws.buf_a[base + 128 + k1];
                }
            } else {
                let l_row = &weights.lex_u8[slot * 64..(slot + 1) * 64];
                for k in 0..64 {
                    let e_lex_k = ((l_row[k] as i32 - 128) as f32) * lsc;
                    let blend = one_minus_g * e_lex_k + gamma * e_morph[k];
                    ws.buf_a[base + k] = blend;
                    ws.buf_scratch[t * 64 + k] = blend + ws.buf_a[base + 128 + k];
                }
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

/// AVX2+FMA v0.2.0 Stem (`Katana-Root (x) Affix` `SO(2)^16` Rotor + Signed `ng_sign12` + `H-Net v2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_stem_v020_avx2(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    u_chain_out: &mut [[f32; 32]; MAX_CHUNK_M],
) {
    use core::arch::x86_64::*;
    let zp128 = _mm256_set1_epi32(128);
    let zp8 = _mm256_set1_epi32(8);
    let vzero = _mm256_setzero_ps();

    for t in 0..m {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let ortho12 = (tok.ortho_id & 0x0FFF) as usize;
        let op = weights.ortho_f32.as_ptr().add(ortho12 * 64);
        let ng_sign12 = (((tok.in_vocab >> 4) as u16) & 0xF) | ((tok._pad as u16) << 4);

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
            let sign = if ((ng_sign12 >> s) & 1) != 0 {
                -1.0f32
            } else {
                1.0f32
            };
            let vsc = _mm256_set1_ps(sc * sign);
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

    let kr = weights.katana_root.as_ref().unwrap();
    let dw0 = weights.morph_dw_w.as_ptr();
    let dw1 = weights.morph_dw_w.as_ptr().add(64);
    let dw2 = weights.morph_dw_w.as_ptr().add(128);
    let dwb = weights.morph_dw_b.as_ptr();
    let gw = weights.hnet_gate_w;
    let gw_ptr = gw.as_ptr();
    let gb = weights.hnet_gate_b;

    for (t, uc_slot) in u_chain_out.iter_mut().enumerate().take(m) {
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
            g_acc = _mm256_fmadd_ps(mv, _mm256_loadu_ps(gw_ptr.add(off)), g_acc);
        }

        let inv = (tok.in_vocab & 1) != 0;
        let is_sp = ((tok.in_vocab >> 1) & 1) != 0;
        let ortho12 = tok.ortho_id & 0x0FFF;
        let meta_dot = if gw.len() >= 69 {
            let cas = ortho12 & 0x7;
            let tm0 = if inv && !is_sp { 1.0f32 } else { 0.0f32 };
            let tm1 = if inv && is_sp { 1.0f32 } else { 0.0f32 };
            let tm2 = if cas == 2 || cas == 4 { 1.0f32 } else { 0.0f32 };
            let tm3 = if cas == 3 { 1.0f32 } else { 0.0f32 };
            let tm4 = (((tok.ortho_id >> 14) & 0x3) as f32) / 3.0f32;
            tm0 * gw[64] + tm1 * gw[65] + tm2 * gw[66] + tm3 * gw[67] + tm4 * gw[68]
        } else {
            (if inv { 1.0f32 } else { 0.0f32 }) * gw[64]
        };
        let gamma = sigmoid_clamped(gb + meta_dot + hsum256_ps(g_acc));
        let vg = _mm256_set1_ps(gamma);
        let v_omg = _mm256_set1_ps(1.0 - gamma);

        let slot = (tok.lex_slot & 0x1FFFF) as usize;
        let a0 = ((tok.lex_slot >> 17) & 0x1FF) as usize;
        let ic = ((tok.lex_slot >> 26) & 0x3F) as usize;

        let mut e_lex = [0.0f32; 64];
        if inv {
            let w_meta = *kr.lex_meta.get_unchecked(slot);
            let lsc = f16_to_f32((w_meta >> 48) as u16);
            let vlsc = _mm256_set1_ps(lsc);
            if weights.is_lex_u4 {
                let lp = weights.lex_u8.as_ptr().add(slot * 32);
                for j in 0..8 {
                    let el = _mm256_mul_ps(load_u4_zp8_deq8(lp.add(j * 4), zp8), vlsc);
                    _mm256_storeu_ps(e_lex.as_mut_ptr().add(j * 8), el);
                }
            } else {
                let lp = weights.lex_u8.as_ptr().add(slot * 64);
                for j in 0..8 {
                    let el = _mm256_mul_ps(load_u8_deq8(lp.add(j * 8), zp128), vlsc);
                    _mm256_storeu_ps(e_lex.as_mut_ptr().add(j * 8), el);
                }
            }
        }

        if let Some(ref rot) = weights.affix_rotor {
            let a0_c = a0.min(rot.num_rows - 1);
            let ir = if ic > 0 {
                (448 + ic).min(rot.num_rows - 1)
            } else {
                0
            };
            let z0 = &rot.rotor_cs[a0_c * 32..(a0_c + 1) * 32];
            let zi = &rot.rotor_cs[ir * 32..(ir + 1) * 32];
            let u0 = &rot.affix_vec[a0_c * 32..(a0_c + 1) * 32];
            let ui = &rot.affix_vec[ir * 32..(ir + 1) * 32];
            for j in 0..4 {
                let off = j * 8;
                let vu = _mm256_add_ps(
                    _mm256_loadu_ps(u0.as_ptr().add(off)),
                    _mm256_loadu_ps(ui.as_ptr().add(off)),
                );
                _mm256_storeu_ps(uc_slot.as_mut_ptr().add(off), vu);
            }
            if inv {
                for j in 0..4 {
                    let off = j * 8;
                    let vz0 = _mm256_loadu_ps(z0.as_ptr().add(off));
                    let vzi = _mm256_loadu_ps(zi.as_ptr().add(off));
                    let z0_re = _mm256_moveldup_ps(vz0);
                    let z0_im = _mm256_movehdup_ps(vz0);
                    let zi_sw = _mm256_shuffle_ps(vzi, vzi, 0xB1);
                    let vz = _mm256_fmaddsub_ps(z0_re, vzi, _mm256_mul_ps(z0_im, zi_sw));

                    let vf = _mm256_loadu_ps(e_lex.as_ptr().add(32 + off));
                    let z_re = _mm256_moveldup_ps(vz);
                    let z_im = _mm256_movehdup_ps(vz);
                    let vf_sw = _mm256_shuffle_ps(vf, vf, 0xB1);
                    let rot_f = _mm256_fmaddsub_ps(z_re, vf, _mm256_mul_ps(z_im, vf_sw));
                    let vuc = _mm256_loadu_ps(uc_slot.as_ptr().add(off));
                    _mm256_storeu_ps(e_lex.as_mut_ptr().add(32 + off), _mm256_add_ps(rot_f, vuc));
                }
            } else {
                e_lex[32..64].copy_from_slice(uc_slot);
            }
        } else {
            *uc_slot = [0.0f32; 32];
        }

        for j in 0..8 {
            let off = j * 8;
            let el = _mm256_loadu_ps(e_lex.as_ptr().add(off));
            let em = _mm256_loadu_ps(ap.add(64 + off));
            let eo = _mm256_loadu_ps(ap.add(128 + off));
            let blend = _mm256_fmadd_ps(v_omg, el, _mm256_mul_ps(vg, em));
            _mm256_storeu_ps(ap.add(off), blend);
            _mm256_storeu_ps(sp.add(off), _mm256_add_ps(blend, eo));
        }
    }
}

fn compute_stem_v020_scalar(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    u_chain_out: &mut [[f32; 32]; MAX_CHUNK_M],
) {
    let kr = weights.katana_root.as_ref().unwrap();
    for t in 0..m {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let ortho12 = (tok.ortho_id & 0x0FFF) as usize;
        let o_src = &weights.ortho_f32[ortho12 * 64..(ortho12 + 1) * 64];
        ws.buf_a[base + 128..base + 192].copy_from_slice(o_src);

        let ng_sign12 = (((tok.in_vocab >> 4) as u16) & 0xF) | ((tok._pad as u16) << 4);
        let mut ng_acc = [0.0f32; 64];
        for (s, &ng_raw) in tok.ngrams.iter().enumerate().take(NUM_NGRAMS) {
            let ng_id = ng_raw as usize;
            if ng_id == 0 {
                continue;
            }
            let sc = weights.ngram_scale_f32[ng_id];
            if sc == 0.0 {
                continue;
            }
            let sign = if ((ng_sign12 >> s) & 1) != 0 {
                -1.0f32
            } else {
                1.0f32
            };
            let sc_signed = sc * sign;
            let u_row = &weights.ngram_u8[ng_id * 64..(ng_id + 1) * 64];
            let sw_row = &weights.ngram_slot_w[s * 64..(s + 1) * 64];
            for k in 0..64 {
                let deq = ((u_row[k] as i32 - 128) as f32) * sc_signed;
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

    for (t, uc_slot) in u_chain_out.iter_mut().enumerate().take(m) {
        let tok = ws.tok_ring[t];
        let base = t * 256;
        let m_cur = &ws.x[t * 64..(t + 1) * 64];

        let mut morph_dot = 0.0f32;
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
            morph_dot += mv * gw[k];
        }
        ws.buf_a[base + 64..base + 128].copy_from_slice(&e_morph);

        let inv = (tok.in_vocab & 1) != 0;
        let is_sp = ((tok.in_vocab >> 1) & 1) != 0;
        let ortho12 = tok.ortho_id & 0x0FFF;
        let meta_dot = if gw.len() >= 69 {
            let cas = ortho12 & 0x7;
            let tm0 = if inv && !is_sp { 1.0f32 } else { 0.0f32 };
            let tm1 = if inv && is_sp { 1.0f32 } else { 0.0f32 };
            let tm2 = if cas == 2 || cas == 4 { 1.0f32 } else { 0.0f32 };
            let tm3 = if cas == 3 { 1.0f32 } else { 0.0f32 };
            let tm4 = (((tok.ortho_id >> 14) & 0x3) as f32) / 3.0f32;
            tm0 * gw[64] + tm1 * gw[65] + tm2 * gw[66] + tm3 * gw[67] + tm4 * gw[68]
        } else {
            (if inv { 1.0f32 } else { 0.0f32 }) * gw[64]
        };
        let gamma = sigmoid_clamped(gb + morph_dot + meta_dot);
        let one_minus_g = 1.0 - gamma;

        let slot = (tok.lex_slot & 0x1FFFF) as usize;
        let a0 = ((tok.lex_slot >> 17) & 0x1FF) as usize;
        let ic = ((tok.lex_slot >> 26) & 0x3F) as usize;

        let mut e_lex = [0.0f32; 64];
        if inv {
            let w_meta = kr.lex_meta[slot];
            let lsc = f16_to_f32((w_meta >> 48) as u16);
            if weights.is_lex_u4 {
                let l_row = &weights.lex_u8[slot * 32..(slot + 1) * 32];
                for (j, &byte) in l_row.iter().enumerate() {
                    e_lex[2 * j] = (((byte & 0x0F) as i32 - 8) as f32) * lsc;
                    e_lex[2 * j + 1] = ((((byte >> 4) & 0x0F) as i32 - 8) as f32) * lsc;
                }
            } else {
                let l_row = &weights.lex_u8[slot * 64..(slot + 1) * 64];
                for k in 0..64 {
                    e_lex[k] = ((l_row[k] as i32 - 128) as f32) * lsc;
                }
            }
        }

        if let Some(ref rot) = weights.affix_rotor {
            let a0_c = a0.min(rot.num_rows - 1);
            let ir = if ic > 0 {
                (448 + ic).min(rot.num_rows - 1)
            } else {
                0
            };
            let z0 = &rot.rotor_cs[a0_c * 32..(a0_c + 1) * 32];
            let zi = &rot.rotor_cs[ir * 32..(ir + 1) * 32];
            let u0 = &rot.affix_vec[a0_c * 32..(a0_c + 1) * 32];
            let ui = &rot.affix_vec[ir * 32..(ir + 1) * 32];
            for k in 0..32 {
                uc_slot[k] = u0[k] + ui[k];
            }
            if inv {
                for p in 0..16 {
                    let zc = z0[2 * p] * zi[2 * p] - z0[2 * p + 1] * zi[2 * p + 1];
                    let zs = z0[2 * p] * zi[2 * p + 1] + z0[2 * p + 1] * zi[2 * p];
                    let fx = e_lex[32 + 2 * p];
                    let fy = e_lex[32 + 2 * p + 1];
                    e_lex[32 + 2 * p] = (zc * fx - zs * fy) + uc_slot[2 * p];
                    e_lex[32 + 2 * p + 1] = (zs * fx + zc * fy) + uc_slot[2 * p + 1];
                }
            } else {
                e_lex[32..64].copy_from_slice(uc_slot);
            }
        } else {
            *uc_slot = [0.0f32; 32];
        }

        for k in 0..64 {
            let blend = one_minus_g * e_lex[k] + gamma * e_morph[k];
            ws.buf_a[base + k] = blend;
            ws.buf_scratch[t * 64 + k] = blend + ws.buf_a[base + 128 + k];
        }
    }
}
