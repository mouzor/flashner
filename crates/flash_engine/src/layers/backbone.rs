//! Hybrid `Windowed-RoPE` local self-attention, L1-resident `Bi-Gated-DeltaNet` recurrence,
//! and striped `Outlier-Free ReLU6 FFN` backbone layers.

#[cfg(target_arch = "x86_64")]
use crate::kernels::fast_exp_avx2;
use crate::kernels::{fast_exp_f32, fwht_blocks_inplace, EpilogueAct, KernelKind};

#[cfg(target_arch = "x86_64")]
use super::hsum256_ps;
use super::{
    quantize_for_qlinear, run_quant_linear_full, run_quant_linear_submatrix,
    shift_channels_inplace, sigmoid_clamped, unit_rms_inplace, unit_rms_rows, LayerView,
    ModelWeights, QuantLinearView, ThreadWorkspace, D_FF, D_MODEL, MAX_CHUNK_M,
};

/// Execute all backbone layers (`Windowed-RoPE` -> optional `Bi-Gated-DeltaNet` -> `ReLU6 FFN`).
pub(super) fn run_backbone_layers(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    kernel: KernelKind,
) {
    let radius = weights.cfg.window_radius;
    for layer in &weights.layers {
        run_windowed_attn_layer(layer, weights, ws, kernel, m, radius);
        if let (Some(delta_in), Some(delta_out)) = (&layer.delta_in, &layer.delta_out) {
            run_delta_layer(delta_in, delta_out, weights, ws, kernel, m);
        }
        run_ffn_layer(layer, ws, kernel, m);
    }
}

fn run_windowed_attn_layer(
    layer: &LayerView<'_>,
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    kernel: KernelKind,
    m: usize,
    radius: usize,
) {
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
    quantize_for_qlinear(
        &layer.attn_qkv,
        &ws.buf_a[..m * D_MODEL],
        m,
        &mut ws.u_pad,
        &mut ws.row_scales,
    );

    // For `m <= 80` (`3 * m * 64 <= 15,360 == ws.buf_scratch.len()`), all three `q_h`, `k_h`, `v_h`
    // live inside `ws.buf_scratch` with 0 stack bytes; `m > 80` uses an `#[inline(never)]` frame.
    if m <= 80 {
        let m64 = m * 64;
        let (q_h_buf, kv_rest) = ws.buf_scratch[..3 * m64].split_at_mut(m64);
        let (k_h_buf, v_h_buf) = kv_rest.split_at_mut(m64);
        run_attn_heads_with_bufs(
            layer,
            weights,
            kernel,
            &ws.u_pad,
            &ws.row_scales,
            &mut ws.acc_i32,
            q_h_buf,
            k_h_buf,
            v_h_buf,
            &mut ws.buf_a[..m * D_MODEL],
            m,
            radius,
        );
    } else {
        run_attn_heads_large_m(layer, weights, ws, kernel, m, radius);
    }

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
}

fn run_delta_layer(
    delta_in: &QuantLinearView<'_>,
    delta_out: &QuantLinearView<'_>,
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    kernel: KernelKind,
    m: usize,
) {
    ws.buf_a[..m * D_MODEL].copy_from_slice(&ws.x[..m * D_MODEL]);
    unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
    fwht_blocks_inplace(&mut ws.buf_a[..m * D_MODEL], 256);
    quantize_for_qlinear(
        delta_in,
        &ws.buf_a[..m * D_MODEL],
        m,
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
        if kernel != KernelKind::ScalarRef
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            unsafe {
                delta_head_scan_avx2(
                    qd_h,
                    kd_h,
                    vd_h,
                    gates_buf,
                    head,
                    m,
                    weights.cfg.delta_pre_write_read,
                    o_sum,
                );
            }
            continue;
        }
        delta_head_scan_scalar(
            qd_h,
            kd_h,
            vd_h,
            gates_buf,
            head,
            m,
            weights.cfg.delta_pre_write_read,
            o_sum,
        );
    }

    if weights.cfg.delta_per_head_rms {
        unit_rms_inplace(&mut ws.buf_a[..m128], m * 4, 32);
    } else {
        unit_rms_inplace(&mut ws.buf_a[..m128], m, 128);
    }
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

fn run_ffn_layer(layer: &LayerView<'_>, ws: &mut ThreadWorkspace, kernel: KernelKind, m: usize) {
    // Outlier-Free ReLU6 FFN (256 -> 512 -> 256), striped by B = 96 tokens in ws.buf_a.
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
        quantize_for_qlinear(
            &layer.ffn_up,
            &ws.buf_a[..bm * D_MODEL],
            bm,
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_attn_heads_with_bufs(
    layer: &LayerView<'_>,
    weights: &ModelWeights<'_>,
    kernel: KernelKind,
    u_pad: &[u8],
    row_scales: &[f32],
    acc_i32: &mut [i32; 1_536],
    q_h_buf: &mut [f32],
    k_h_buf: &mut [f32],
    v_h_buf: &mut [f32],
    ctx_out: &mut [f32],
    m: usize,
    radius: usize,
) {
    for h in 0..4 {
        let q_col0 = h * 64;
        let k_col0 = 256 + h * 64;
        let v_col0 = 512 + h * 64;

        run_quant_linear_submatrix(
            &layer.attn_qkv,
            kernel,
            u_pad,
            row_scales,
            acc_i32,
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
            u_pad,
            row_scales,
            acc_i32,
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
            u_pad,
            row_scales,
            acc_i32,
            m,
            v_col0,
            64,
            v_h_buf,
            64,
            0,
            EpilogueAct::Identity,
            false,
        );

        windowed_attn_head64(q_h_buf, k_h_buf, v_h_buf, m, radius, ctx_out, q_col0, 0, m);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_attn_heads_large_m(
    layer: &LayerView<'_>,
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    kernel: KernelKind,
    m: usize,
    radius: usize,
) {
    let mut q_h_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * 64]>::uninit();
    let q_h_buf: &mut [f32] =
        unsafe { core::slice::from_raw_parts_mut(q_h_uninit.as_mut_ptr() as *mut f32, m * 64) };
    let mut v_h_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * 64]>::uninit();
    let v_h_buf: &mut [f32] =
        unsafe { core::slice::from_raw_parts_mut(v_h_uninit.as_mut_ptr() as *mut f32, m * 64) };
    let k_h_buf = &mut ws.buf_scratch[..m * 64];
    run_attn_heads_with_bufs(
        layer,
        weights,
        kernel,
        &ws.u_pad,
        &ws.row_scales,
        &mut ws.acc_i32,
        q_h_buf,
        k_h_buf,
        v_h_buf,
        &mut ws.buf_a[..m * D_MODEL],
        m,
        radius,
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

            let dot = hsum256_ps(_mm256_add_ps(s0, s1));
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
/// When `PRE_WRITE == false`: post-write read `o_t += S_t @ q_hat_t`.
/// When `PRE_WRITE == true`: pre-write read `o_t += S_{t-1} @ q_hat_t` before updating `S_t`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn delta_head_scan_avx2(
    qd: &[f32],    // [m, 32]
    kd: &[f32],    // [m, 32]
    vd: &[f32],    // [m, 32]
    gates: &[f32], // [m, 16]
    head: usize,
    m: usize,
    pre_write_read: bool,
    out_m128: &mut [f32], // [m, 128]
) {
    if pre_write_read {
        delta_head_scan_avx2_impl::<true>(qd, kd, vd, gates, head, m, out_m128);
    } else {
        delta_head_scan_avx2_impl::<false>(qd, kd, vd, gates, head, m, out_m128);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn delta_head_scan_avx2_impl<const PRE_WRITE: bool>(
    qd: &[f32],    // [m, 32]
    kd: &[f32],    // [m, 32]
    vd: &[f32],    // [m, 32]
    gates: &[f32], // [m, 16]
    head: usize,
    m: usize,
    out_m128: &mut [f32], // [m, 128]
) {
    use core::arch::x86_64::*;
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
        let mut o0 = _mm256_setzero_ps();
        let mut o1 = _mm256_setzero_ps();
        let mut o2 = _mm256_setzero_ps();
        let mut o3 = _mm256_setzero_ps();
        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st.0.as_ptr().add(i * 32);
            let s0 = _mm256_load_ps(sp);
            let s1 = _mm256_load_ps(sp.add(8));
            let s2 = _mm256_load_ps(sp.add(16));
            let s3 = _mm256_load_ps(sp.add(24));
            u0 = _mm256_fmadd_ps(ki, s0, u0);
            u1 = _mm256_fmadd_ps(ki, s1, u1);
            u2 = _mm256_fmadd_ps(ki, s2, u2);
            u3 = _mm256_fmadd_ps(ki, s3, u3);
            if PRE_WRITE {
                let qi = _mm256_set1_ps(q_hat[i]);
                o0 = _mm256_fmadd_ps(qi, s0, o0);
                o1 = _mm256_fmadd_ps(qi, s1, o1);
                o2 = _mm256_fmadd_ps(qi, s2, o2);
                o3 = _mm256_fmadd_ps(qi, s3, o3);
            }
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

        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st.0.as_mut_ptr().add(i * 32);
            let m0 = _mm256_fmadd_ps(ki, w0, _mm256_mul_ps(valpha, _mm256_load_ps(sp)));
            let m1 = _mm256_fmadd_ps(ki, w1, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(8))));
            let m2 = _mm256_fmadd_ps(ki, w2, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(16))));
            let m3 = _mm256_fmadd_ps(ki, w3, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(24))));
            _mm256_store_ps(sp, m0);
            _mm256_store_ps(sp.add(8), m1);
            _mm256_store_ps(sp.add(16), m2);
            _mm256_store_ps(sp.add(24), m3);
            if !PRE_WRITE {
                let qi = _mm256_set1_ps(q_hat[i]);
                o0 = _mm256_fmadd_ps(qi, m0, o0);
                o1 = _mm256_fmadd_ps(qi, m1, o1);
                o2 = _mm256_fmadd_ps(qi, m2, o2);
                o3 = _mm256_fmadd_ps(qi, m3, o3);
            }
        }

        let op = out_m128.as_mut_ptr().add(t * 128 + h_off);
        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
    }

    // 2. Backward scan `t = m - 1 ..= 0`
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

        let op = out_m128.as_mut_ptr().add(t * 128 + h_off);
        let mut o0 = _mm256_loadu_ps(op);
        let mut o1 = _mm256_loadu_ps(op.add(8));
        let mut o2 = _mm256_loadu_ps(op.add(16));
        let mut o3 = _mm256_loadu_ps(op.add(24));

        let mut u0 = _mm256_setzero_ps();
        let mut u1 = _mm256_setzero_ps();
        let mut u2 = _mm256_setzero_ps();
        let mut u3 = _mm256_setzero_ps();
        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st_b.0.as_ptr().add(i * 32);
            let s0 = _mm256_load_ps(sp);
            let s1 = _mm256_load_ps(sp.add(8));
            let s2 = _mm256_load_ps(sp.add(16));
            let s3 = _mm256_load_ps(sp.add(24));
            u0 = _mm256_fmadd_ps(ki, s0, u0);
            u1 = _mm256_fmadd_ps(ki, s1, u1);
            u2 = _mm256_fmadd_ps(ki, s2, u2);
            u3 = _mm256_fmadd_ps(ki, s3, u3);
            if PRE_WRITE {
                let qi = _mm256_set1_ps(q_hat[i]);
                o0 = _mm256_fmadd_ps(qi, s0, o0);
                o1 = _mm256_fmadd_ps(qi, s1, o1);
                o2 = _mm256_fmadd_ps(qi, s2, o2);
                o3 = _mm256_fmadd_ps(qi, s3, o3);
            }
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

        for (i, &k_val) in k_hat.iter().enumerate() {
            let ki = _mm256_set1_ps(k_val);
            let sp = st_b.0.as_mut_ptr().add(i * 32);
            let m0 = _mm256_fmadd_ps(ki, w0, _mm256_mul_ps(valpha, _mm256_load_ps(sp)));
            let m1 = _mm256_fmadd_ps(ki, w1, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(8))));
            let m2 = _mm256_fmadd_ps(ki, w2, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(16))));
            let m3 = _mm256_fmadd_ps(ki, w3, _mm256_mul_ps(valpha, _mm256_load_ps(sp.add(24))));
            _mm256_store_ps(sp, m0);
            _mm256_store_ps(sp.add(8), m1);
            _mm256_store_ps(sp.add(16), m2);
            _mm256_store_ps(sp.add(24), m3);
            if !PRE_WRITE {
                let qi = _mm256_set1_ps(q_hat[i]);
                o0 = _mm256_fmadd_ps(qi, m0, o0);
                o1 = _mm256_fmadd_ps(qi, m1, o1);
                o2 = _mm256_fmadd_ps(qi, m2, o2);
                o3 = _mm256_fmadd_ps(qi, m3, o3);
            }
        }

        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        _mm256_storeu_ps(op.add(16), o2);
        _mm256_storeu_ps(op.add(24), o3);
    }
}

#[allow(clippy::too_many_arguments)]
fn delta_head_scan_scalar(
    qd: &[f32],
    kd: &[f32],
    vd: &[f32],
    gates: &[f32],
    head: usize,
    m: usize,
    pre_write_read: bool,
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
            let mut o_pre = 0.0f32;
            for k_i in 0..32 {
                let s_val = row[k_i];
                sk += s_val * k_hat[k_i];
                if pre_write_read {
                    o_pre += s_val * q_hat[k_i];
                }
            }
            let wv = bf * (vr[v_i] - af * sk);
            let mut o_post = 0.0f32;
            for k_i in 0..32 {
                let ns = af * row[k_i] + wv * k_hat[k_i];
                row[k_i] = ns;
                if !pre_write_read {
                    o_post += ns * q_hat[k_i];
                }
            }
            out_r[v_i] = if pre_write_read { o_pre } else { o_post };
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
            let mut o_pre = 0.0f32;
            for k_i in 0..32 {
                let s_val = row[k_i];
                sk += s_val * k_hat[k_i];
                if pre_write_read {
                    o_pre += s_val * q_hat[k_i];
                }
            }
            let wv = bb * (vr[v_i] - ab * sk);
            let mut o_post = 0.0f32;
            for k_i in 0..32 {
                let ns = ab * row[k_i] + wv * k_hat[k_i];
                row[k_i] = ns;
                if !pre_write_read {
                    o_post += ns * q_hat[k_i];
                }
            }
            out_m128[t * 128 + h_off + v_i] += if pre_write_read { o_pre } else { o_post };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delta_pre_write_read_avx2_scalar_parity() {
        let m = 17usize;
        let mut qd = vec![0.0f32; m * 32];
        let mut kd = vec![0.0f32; m * 32];
        let mut vd = vec![0.0f32; m * 32];
        let mut gates = vec![0.0f32; m * 16];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let r = z ^ (z >> 31);
            (((r & 0xFFFF) as f32) / 32768.0) - 1.0
        };
        for v in qd
            .iter_mut()
            .chain(kd.iter_mut())
            .chain(vd.iter_mut())
            .chain(gates.iter_mut())
        {
            *v = next_f();
        }
        // Make t=2 and t=10 share the exact same key/query to test non-self-shadowing pre-write read.
        for i in 0..32 {
            kd[10 * 32 + i] = kd[2 * 32 + i];
            qd[10 * 32 + i] = kd[2 * 32 + i];
        }

        for pre_write in [false, true] {
            for head in 0..4 {
                let mut out_scalar = vec![0.0f32; m * 128];
                delta_head_scan_scalar(&qd, &kd, &vd, &gates, head, m, pre_write, &mut out_scalar);
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                    let mut out_avx2 = vec![0.0f32; m * 128];
                    unsafe {
                        delta_head_scan_avx2(
                            &qd,
                            &kd,
                            &vd,
                            &gates,
                            head,
                            m,
                            pre_write,
                            &mut out_avx2,
                        );
                    }
                    for i in 0..out_scalar.len() {
                        assert!(
                            (out_scalar[i] - out_avx2[i]).abs() <= 1e-5,
                            "delta pre_write={pre_write} head={head} idx={i}: scalar={} avx2={}",
                            out_scalar[i],
                            out_avx2[i]
                        );
                    }
                }
            }
        }

        // Pre-write read gives d o_t / d v_t == 0 (no self-shadowing) in both scan
        // directions, while post-write read includes v_t in o_t.
        let t_probe = 5usize;
        for pre_write in [false, true] {
            let mut base = vec![0.0f32; m * 128];
            let mut pert = vec![0.0f32; m * 128];
            let mut vd2 = vd.clone();
            for i in 0..32 {
                vd2[t_probe * 32 + i] += 0.75;
            }
            delta_head_scan_scalar(&qd, &kd, &vd, &gates, 1, m, pre_write, &mut base);
            delta_head_scan_scalar(&qd, &kd, &vd2, &gates, 1, m, pre_write, &mut pert);
            let diff: f32 = (0..32)
                .map(|i| (base[t_probe * 128 + 32 + i] - pert[t_probe * 128 + 32 + i]).abs())
                .sum();
            if pre_write {
                assert!(diff == 0.0, "pre-write read must ignore v_t, diff={diff}");
            } else {
                assert!(diff > 1e-4, "post-write read must see v_t, diff={diff}");
            }
        }
    }
}
