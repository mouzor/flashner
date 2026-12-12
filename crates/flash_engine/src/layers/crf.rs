//! Factorized bilinear and morphosyntactic Semi-Markov CRF potential scorers and Viterbi decoder.

#[cfg(target_arch = "x86_64")]
use crate::kernels::fast_exp_avx2;
use crate::kernels::{fwht_blocks_inplace, EpilogueAct, KernelKind};
use crate::tokenizer::TokFeat;

#[cfg(target_arch = "x86_64")]
use super::{fast_ln_f32, fast_softplus_f32, hsum256_ps};
use super::{
    quantize_for_qlinear, run_quant_linear_submatrix, softplus_exact, unit_rms_inplace, ChunkSpans,
    CrfHeadView, DebugChunkPotentials, InferMode, ModelWeights, MorphHeadView, QuantLinearView,
    ThreadWorkspace, D_MODEL, MAX_C, MAX_CHUNK_M, MAX_W,
};

#[inline(always)]
fn hp_row<'w>(
    ws_x: &'w [f32],
    ws_a: &'w [f32],
    t: usize,
    proj_n: usize,
    split_m: usize,
) -> &'w [f32] {
    if t < split_m {
        &ws_x[t * proj_n..(t + 1) * proj_n]
    } else {
        let r = t - split_m;
        &ws_a[r * proj_n..(r + 1) * proj_n]
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hp_row_ptr(
    ws_x: &[f32],
    ws_a: &[f32],
    t: usize,
    proj_n: usize,
    split_m: usize,
) -> *const f32 {
    if t < split_m {
        ws_x.as_ptr().add(t * proj_n)
    } else {
        ws_a.as_ptr().add((t - split_m) * proj_n)
    }
}

#[allow(clippy::too_many_arguments)]
fn project_crf_cols(
    proj: &QuantLinearView<'_>,
    kernel: KernelKind,
    ws: &mut ThreadWorkspace,
    m: usize,
    split_m: usize,
    col0: usize,
    bn: usize,
) {
    if bn == 0 {
        return;
    }
    let proj_n = proj.n;
    let m_lo = m.min(split_m);
    run_quant_linear_submatrix(
        proj,
        kernel,
        &ws.u_pad[..m_lo * D_MODEL],
        &ws.row_scales[..m_lo],
        &mut ws.acc_i32,
        m_lo,
        col0,
        bn,
        &mut ws.x[..m_lo * proj_n],
        proj_n,
        col0,
        EpilogueAct::Identity,
        false,
    );
    if m > split_m {
        let m_hi = m - split_m;
        run_quant_linear_submatrix(
            proj,
            kernel,
            &ws.u_pad[split_m * D_MODEL..m * D_MODEL],
            &ws.row_scales[split_m..m],
            &mut ws.acc_i32,
            m_hi,
            col0,
            bn,
            &mut ws.buf_a[..m_hi * proj_n],
            proj_n,
            col0,
            EpilogueAct::Identity,
            false,
        );
    }
}

fn fill_debug_potentials(
    dbg: &mut DebugChunkPotentials,
    m: usize,
    w_max: usize,
    scout_logit: f32,
    psi_o: &[f32],
    psi_by_end: &[f32],
    out_spans: &ChunkSpans,
) {
    dbg.valid_len = m;
    dbg.scout_logit = scout_logit;
    dbg.psi_o = psi_o[..m].to_vec();
    dbg.psi_span_width0.clear();
    dbg.psi_span_width1.clear();
    for s in 0..m {
        dbg.psi_span_width0.push([
            psi_by_end[(s * MAX_C) * MAX_W],
            psi_by_end[(s * MAX_C + 1) * MAX_W],
            psi_by_end[(s * MAX_C + 2) * MAX_W],
        ]);
        if s + 1 < m && w_max > 1 {
            let e1 = s + 1;
            dbg.psi_span_width1.push([
                psi_by_end[(e1 * MAX_C) * MAX_W + 1],
                psi_by_end[(e1 * MAX_C + 1) * MAX_W + 1],
                psi_by_end[(e1 * MAX_C + 2) * MAX_W + 1],
            ]);
        }
    }
    dbg.spans = out_spans.iter().collect();
}

/// Exact upper-bound admissibility check for single-class (`c = 0`) Viterbi early exit.
fn has_viable_per_span(
    psi_by_end: &[f32],
    prefix_o: &[f32],
    trans: &[f32],
    m: usize,
    w_max: usize,
) -> bool {
    let t_oo = trans[15];
    let u_in_s0 = trans[12] - t_oo;
    let mut u_in_any = trans[0] - trans[3];
    for a in 1..4 {
        let diff = trans[a * 4] - trans[a * 4 + 3];
        if diff > u_in_any {
            u_in_any = diff;
        }
    }
    let mut u_out_mid = trans[0] - trans[12];
    for b in 1..4 {
        let diff = trans[b] - trans[12 + b];
        if diff > u_out_mid {
            u_out_mid = diff;
        }
    }
    for s in 0..m {
        let u_in = if s == 0 { u_in_s0 } else { u_in_any };
        let pref_s = prefix_o[s];
        let d_lim = w_max.min(m - s);
        for d in 0..d_lim {
            let e = s + d;
            let u_out = if e + 1 < m { u_out_mid } else { 0.0 };
            let ub_gain = psi_by_end[(e * MAX_C) * MAX_W + d]
                - (prefix_o[e + 1] - pref_s)
                - (d as f32) * t_oo
                + u_in
                + u_out;
            if ub_gain >= -1.0e-5 {
                return true;
            }
        }
    }
    false
}

/// Run dual-mode Semi-Markov CRF projection, potential scoring, and Viterbi decoding.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_semi_crf_decode(
    weights: &ModelWeights<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    label_mask: u32,
    kernel: KernelKind,
    mode: InferMode,
    scout_logit: f32,
    u_chain_buf: &[[f32; 32]; MAX_CHUNK_M],
    out_spans: &mut ChunkSpans,
    debug_out: Option<&mut DebugChunkPotentials>,
) {
    let crf_head = match mode {
        InferMode::Ner => weights.crf_ner.as_ref().unwrap_or(&weights.crf_pii),
        InferMode::Pii => &weights.crf_pii,
    };

    ws.buf_a[..m * D_MODEL].copy_from_slice(&ws.x[..m * D_MODEL]);
    unit_rms_inplace(&mut ws.buf_a[..m * D_MODEL], m, D_MODEL);
    fwht_blocks_inplace(&mut ws.buf_a[..m * D_MODEL], 256);
    quantize_for_qlinear(
        &crf_head.proj,
        &ws.buf_a[..m * D_MODEL],
        m,
        &mut ws.u_pad,
        &mut ws.row_scales,
    );

    let crf_is_per_only = crf_head.proj.bias[1] <= -12.0 && crf_head.proj.bias[2] <= -12.0;
    let eff_label_mask = if mode == InferMode::Pii && crf_is_per_only {
        label_mask & 0x1
    } else {
        label_mask
    };
    if eff_label_mask == 0 && debug_out.is_none() {
        return;
    }

    let w_max = weights.cfg.max_span.min(MAX_W);
    let mut psi_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C * MAX_W]>::uninit();
    let psi_len = m * MAX_C * MAX_W;
    let psi_by_end: &mut [f32] = unsafe {
        let base_ptr = psi_uninit.as_mut_ptr() as *mut f32;
        core::ptr::write_bytes(base_ptr, 0, psi_len);
        core::slice::from_raw_parts_mut(base_ptr, psi_len)
    };

    if weights.cfg.crf_mode == "a8_morph416" {
        if let Some(ref mp) = crf_head.morph {
            run_morph_crf_decode(
                crf_head,
                mp,
                ws,
                m,
                w_max,
                eff_label_mask,
                crf_is_per_only,
                kernel,
                scout_logit,
                u_chain_buf,
                psi_by_end,
                out_spans,
                debug_out,
            );
            return;
        }
    }

    run_bilinear_crf_decode(
        crf_head,
        ws,
        m,
        w_max,
        eff_label_mask,
        crf_is_per_only,
        kernel,
        scout_logit,
        psi_by_end,
        out_spans,
        debug_out,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_morph_crf_decode(
    crf_head: &CrfHeadView<'_>,
    mp: &MorphHeadView,
    ws: &mut ThreadWorkspace,
    m: usize,
    w_max: usize,
    eff_label_mask: u32,
    crf_is_per_only: bool,
    kernel: KernelKind,
    scout_logit: f32,
    u_chain_buf: &[[f32; 32]; MAX_CHUNK_M],
    psi_by_end: &mut [f32],
    out_spans: &mut ChunkSpans,
    debug_out: Option<&mut DebugChunkPotentials>,
) {
    let proj_n = crf_head.proj.n;
    let split_m = ((MAX_CHUNK_M * D_MODEL) / proj_n).min(128);
    let uw_off = 7usize;
    let qs_off = uw_off + w_max * MAX_C;
    let ke_off = qs_off + MAX_C * 48;
    let scale_ds = 1.0f32 / (48.0f32).sqrt();

    let mut u_s_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let mut u_e_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let mut p_pref_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let u_s_new: &mut [f32; MAX_CHUNK_M * MAX_C] = unsafe { &mut *u_s_uninit.as_mut_ptr() };
    let u_e_new: &mut [f32; MAX_CHUNK_M * MAX_C] = unsafe { &mut *u_e_uninit.as_mut_ptr() };
    let p_pref: &mut [f32; MAX_CHUNK_M * MAX_C] = unsafe { &mut *p_pref_uninit.as_mut_ptr() };

    let sparse_per_only = eff_label_mask == 0x1 && debug_out.is_none() && crf_is_per_only;
    let active_c = if sparse_per_only { 1usize } else { MAX_C };

    if sparse_per_only {
        // Sparse PII projection: only `c=0` tiles `[0..a_end)`, `[b_start..b_end)`, and `[384..416)`.
        let a_end = ((qs_off + 48 + 31) & !31).min(384);
        let b_start = (ke_off & !31).max(a_end).min(384);
        let b_end = ((ke_off + 48 + 31) & !31).max(b_start).min(384);
        for &(c0, cn) in &[(0usize, a_end), (b_start, b_end - b_start), (384, 32)] {
            project_crf_cols(&crf_head.proj, kernel, ws, m, split_m, c0, cn);
        }
    } else {
        project_crf_cols(&crf_head.proj, kernel, ws, m, split_m, 0, proj_n);
    }

    compute_morph_simplex_terms(
        &ws.x,
        &ws.buf_a,
        proj_n,
        split_m,
        m,
        384,
        active_c,
        kernel,
        &ws.tok_ring,
        u_chain_buf,
        mp,
        u_s_new,
        u_e_new,
        p_pref,
    );

    let mut psi_o = [0.0f32; MAX_CHUNK_M];
    let mut prefix_o = [0.0f32; MAX_CHUNK_M + 1];
    for t in 0..m {
        let v = hp_row(&ws.x, &ws.buf_a, t, proj_n, split_m)[6];
        psi_o[t] = v;
        prefix_o[t + 1] = prefix_o[t] + v;
    }

    score_morph_crf_potentials(
        &ws.x, &ws.buf_a, u_s_new, u_e_new, p_pref, m, proj_n, split_m, w_max, uw_off, qs_off,
        ke_off, 0, active_c, scale_ds, kernel, psi_by_end,
    );

    if sparse_per_only && !has_viable_per_span(psi_by_end, &prefix_o, crf_head.trans, m, w_max) {
        return;
    }

    viterbi_decode_semi_crf(
        psi_by_end,
        &psi_o[..m],
        crf_head.trans,
        m,
        w_max,
        active_c,
        &mut ws.viterbi_back,
        out_spans,
    );

    if let Some(dbg) = debug_out {
        fill_debug_potentials(dbg, m, w_max, scout_logit, &psi_o, psi_by_end, out_spans);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bilinear_crf_decode(
    crf_head: &CrfHeadView<'_>,
    ws: &mut ThreadWorkspace,
    m: usize,
    w_max: usize,
    eff_label_mask: u32,
    crf_is_per_only: bool,
    kernel: KernelKind,
    scout_logit: f32,
    psi_by_end: &mut [f32],
    out_spans: &mut ChunkSpans,
    debug_out: Option<&mut DebugChunkPotentials>,
) {
    let proj_n = crf_head.proj.n;
    let split_m = ((MAX_CHUNK_M * D_MODEL) / proj_n).min(128);
    let uw_off = 7usize;
    let qs_off = uw_off + w_max * MAX_C;
    let ke_off = qs_off + MAX_C * 48;
    let scale_ds = 1.0f32 / (48.0f32).sqrt();
    let w_emb = crf_head.width_emb;

    let mut psi_o = [0.0f32; MAX_CHUNK_M];
    let active_c = if eff_label_mask == 0x1 && debug_out.is_none() {
        let a_end = ((qs_off + 48 + 31) & !31).min(proj_n);
        let b_start = (ke_off & !31).max(a_end).min(proj_n);
        let b_end = ((ke_off + 48 + 31) & !31).max(b_start).min(proj_n);

        project_crf_cols(&crf_head.proj, kernel, ws, m, split_m, 0, a_end);
        project_crf_cols(
            &crf_head.proj,
            kernel,
            ws,
            m,
            split_m,
            b_start,
            b_end - b_start,
        );

        let mut prefix_o = [0.0f32; MAX_CHUNK_M + 1];
        for t in 0..m {
            let v = hp_row(&ws.x, &ws.buf_a, t, proj_n, split_m)[6];
            psi_o[t] = v;
            prefix_o[t + 1] = prefix_o[t] + v;
        }

        score_bilinear_crf_potentials(
            &ws.x, &ws.buf_a, w_emb, m, proj_n, split_m, w_max, uw_off, qs_off, ke_off, 0, 1,
            scale_ds, kernel, psi_by_end,
        );

        if !has_viable_per_span(psi_by_end, &prefix_o, crf_head.trans, m, w_max) {
            return;
        }

        if crf_is_per_only {
            1usize
        } else {
            project_crf_cols(
                &crf_head.proj,
                kernel,
                ws,
                m,
                split_m,
                a_end,
                b_start.saturating_sub(a_end),
            );
            project_crf_cols(
                &crf_head.proj,
                kernel,
                ws,
                m,
                split_m,
                b_end,
                proj_n.saturating_sub(b_end),
            );
            score_bilinear_crf_potentials(
                &ws.x, &ws.buf_a, w_emb, m, proj_n, split_m, w_max, uw_off, qs_off, ke_off, 1,
                MAX_C, scale_ds, kernel, psi_by_end,
            );
            MAX_C
        }
    } else {
        project_crf_cols(&crf_head.proj, kernel, ws, m, split_m, 0, proj_n);
        for (t, dst) in psi_o.iter_mut().enumerate().take(m) {
            *dst = hp_row(&ws.x, &ws.buf_a, t, proj_n, split_m)[6];
        }
        score_bilinear_crf_potentials(
            &ws.x, &ws.buf_a, w_emb, m, proj_n, split_m, w_max, uw_off, qs_off, ke_off, 0, MAX_C,
            scale_ds, kernel, psi_by_end,
        );
        MAX_C
    };

    viterbi_decode_semi_crf(
        psi_by_end,
        &psi_o[..m],
        crf_head.trans,
        m,
        w_max,
        active_c,
        &mut ws.viterbi_back,
        out_spans,
    );

    if let Some(dbg) = debug_out {
        fill_debug_potentials(dbg, m, w_max, scout_logit, &psi_o, psi_by_end, out_spans);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn compute_morph_simplex_terms(
    ws_x: &[f32],
    ws_a: &[f32],
    proj_n: usize,
    split_m: usize,
    m: usize,
    z_off: usize,
    c_limit: usize,
    kernel: KernelKind,
    tok_ring: &[TokFeat],
    u_chain: &[[f32; 32]; MAX_CHUNK_M],
    mp: &MorphHeadView,
    u_s_new: &mut [f32; MAX_CHUNK_M * MAX_C],
    u_e_new: &mut [f32; MAX_CHUNK_M * MAX_C],
    p_pref: &mut [f32; MAX_CHUNK_M * MAX_C],
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = kernel != KernelKind::ScalarRef
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;

    let mut p_nom_uninit = core::mem::MaybeUninit::<[[f32; 16]; MAX_CHUNK_M]>::uninit();
    let p_nom: &mut [[f32; 16]; MAX_CHUNK_M] = unsafe { &mut *p_nom_uninit.as_mut_ptr() };

    for t in 0..m {
        let hp_t = hp_row(ws_x, ws_a, t, proj_n, split_m);
        let att_p = ((tok_ring[t].ortho_id >> 12) & 1) as f32;
        let att_n = ((tok_ring[t].ortho_id >> 13) & 1) as f32;
        let uc = &u_chain[t];
        let mut z = [0.0f32; 16];
        let mut z_max = -1.0e30f32;

        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                use core::arch::x86_64::*;
                let up = uc.as_ptr();
                let u0 = _mm256_loadu_ps(up);
                let u1 = _mm256_loadu_ps(up.add(8));
                let u2 = _mm256_loadu_ps(up.add(16));
                let u3 = _mm256_loadu_ps(up.add(24));
                for (j, zj) in z.iter_mut().enumerate() {
                    let bp = mp.morph_bypass.as_ptr().add(j * 34);
                    let mut acc0 = _mm256_mul_ps(u0, _mm256_loadu_ps(bp));
                    let mut acc1 = _mm256_mul_ps(u1, _mm256_loadu_ps(bp.add(8)));
                    acc0 = _mm256_fmadd_ps(u2, _mm256_loadu_ps(bp.add(16)), acc0);
                    acc1 = _mm256_fmadd_ps(u3, _mm256_loadu_ps(bp.add(24)), acc1);
                    let dot = hsum256_ps(_mm256_add_ps(acc0, acc1))
                        + (*bp.add(32)) * att_p
                        + (*bp.add(33)) * att_n;
                    let v = hp_t[z_off + j] + dot;
                    *zj = v;
                    if v > z_max {
                        z_max = v;
                    }
                }
                let vmax = _mm256_set1_ps(z_max);
                let e0 = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(z.as_ptr()), vmax));
                let e1 = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(z.as_ptr().add(8)), vmax));
                let esum = hsum256_ps(_mm256_add_ps(e0, e1));
                let vinv = _mm256_set1_ps(1.0 / esum);
                _mm256_storeu_ps(p_nom[t].as_mut_ptr(), _mm256_mul_ps(e0, vinv));
                _mm256_storeu_ps(p_nom[t].as_mut_ptr().add(8), _mm256_mul_ps(e1, vinv));
            }
            continue;
        }

        for (j, zj) in z.iter_mut().enumerate() {
            let bw = &mp.morph_bypass[j * 34..(j + 1) * 34];
            let mut dot = bw[32] * att_p + bw[33] * att_n;
            for k in 0..32 {
                dot += bw[k] * uc[k];
            }
            let v = hp_t[z_off + j] + dot;
            *zj = v;
            if v > z_max {
                z_max = v;
            }
        }
        let mut esum = 0.0f32;
        for j in 0..16 {
            let ev = (z[j] - z_max).exp();
            p_nom[t][j] = ev;
            esum += ev;
        }
        let inv_s = 1.0 / esum;
        for j in 0..16 {
            p_nom[t][j] *= inv_s;
        }
    }

    let mut pen_l_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let mut pen_r_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let mut clitic_r_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M * MAX_C]>::uninit();
    let mc = m * MAX_C;
    let (pen_l, pen_r, clitic_r): (&mut [f32], &mut [f32], &mut [f32]) = unsafe {
        let pl = pen_l_uninit.as_mut_ptr() as *mut f32;
        let pr = pen_r_uninit.as_mut_ptr() as *mut f32;
        let cr = clitic_r_uninit.as_mut_ptr() as *mut f32;
        core::ptr::write_bytes(pl, 0, MAX_C);
        core::ptr::write_bytes(pr.add((m - 1) * MAX_C), 0, MAX_C);
        core::ptr::write_bytes(cr.add((m - 1) * MAX_C), 0, MAX_C);
        (
            core::slice::from_raw_parts_mut(pl, mc),
            core::slice::from_raw_parts_mut(pr, mc),
            core::slice::from_raw_parts_mut(cr, mc),
        )
    };
    p_pref[..MAX_C].fill(0.0);

    if m > 1 {
        for t in 0..(m - 1) {
            let att_link = ((tok_ring[t].ortho_id >> 13) & 1) as usize;
            let hp_t = hp_row(ws_x, ws_a, t, proj_n, split_m);
            let hp_nx = hp_row(ws_x, ws_a, t + 1, proj_n, split_m);
            let p_next_15 = p_nom[t + 1][15];

            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    use core::arch::x86_64::*;
                    let pp0 = _mm256_mul_ps(
                        _mm256_loadu_ps(p_nom[t].as_ptr()),
                        _mm256_loadu_ps(p_nom[t + 1].as_ptr()),
                    );
                    let pp1 = _mm256_mul_ps(
                        _mm256_loadu_ps(p_nom[t].as_ptr().add(8)),
                        _mm256_loadu_ps(p_nom[t + 1].as_ptr().add(8)),
                    );
                    let role_pair = if mp.v_role.is_some() {
                        _mm256_mul_ps(
                            _mm256_loadu_ps(hp_t.as_ptr().add(400)),
                            _mm256_loadu_ps(hp_nx.as_ptr().add(408)),
                        )
                    } else {
                        _mm256_setzero_ps()
                    };
                    for c in 0..c_limit {
                        let mu_p = mp.mu[c].as_ptr();
                        let prod_sum = 0.02f32
                            + hsum256_ps(_mm256_fmadd_ps(
                                pp0,
                                _mm256_loadu_ps(mu_p),
                                _mm256_mul_ps(pp1, _mm256_loadu_ps(mu_p.add(8))),
                            ));
                        let u_adj = fast_ln_f32(prod_sum.max(1e-5));
                        let role_adj = if let Some(ref vr) = mp.v_role {
                            hsum256_ps(_mm256_mul_ps(role_pair, _mm256_loadu_ps(vr[c].as_ptr())))
                        } else {
                            0.0
                        };
                        let a_adj =
                            mp.gamma_adj[c] * u_adj + role_adj + mp.alpha_att_in[c][att_link];
                        p_pref[(t + 1) * MAX_C + c] = p_pref[t * MAX_C + c] + a_adj;
                        let sp_a = fast_softplus_f32(a_adj);
                        pen_l[(t + 1) * MAX_C + c] = sp_a * mp.sp_beta_l[c];
                        pen_r[t * MAX_C + c] = sp_a * mp.sp_beta_r[c];
                        clitic_r[t * MAX_C + c] =
                            mp.delta_clitic[c] * (att_link as f32) * p_next_15;
                    }
                }
                continue;
            }

            let mut p_prod = [0.0f32; 16];
            for k in 0..15 {
                p_prod[k] = p_nom[t][k] * p_nom[t + 1][k];
            }

            for c in 0..c_limit {
                let mut prod_sum = 0.02f32;
                for k in 0..15 {
                    prod_sum += mp.mu[c][k] * p_prod[k];
                }
                let u_adj = prod_sum.max(1e-5).ln();
                let role_adj = if let Some(ref vr) = mp.v_role {
                    let mut rs = 0.0f32;
                    for r in 0..8 {
                        rs += hp_t[400 + r] * vr[c][r] * hp_nx[408 + r];
                    }
                    rs
                } else {
                    0.0
                };
                let a_adj = mp.gamma_adj[c] * u_adj + role_adj + mp.alpha_att_in[c][att_link];
                p_pref[(t + 1) * MAX_C + c] = p_pref[t * MAX_C + c] + a_adj;
                let sp_a = softplus_exact(a_adj);
                pen_l[(t + 1) * MAX_C + c] = sp_a * mp.sp_beta_l[c];
                pen_r[t * MAX_C + c] = sp_a * mp.sp_beta_r[c];
                clitic_r[t * MAX_C + c] = mp.delta_clitic[c] * (att_link as f32) * p_next_15;
            }
        }
    }

    for t in 0..m {
        let hp_t = hp_row(ws_x, ws_a, t, proj_n, split_m);
        let att_p = ((tok_ring[t].ortho_id >> 12) & 1) as usize;
        let att_n = ((tok_ring[t].ortho_id >> 13) & 1) as usize;
        for c in 0..c_limit {
            u_s_new[t * MAX_C + c] = hp_t[c] - pen_l[t * MAX_C + c] + mp.beta_att_ext_l[c][att_p];
            u_e_new[t * MAX_C + c] = hp_t[3 + c] - pen_r[t * MAX_C + c]
                + mp.beta_att_ext_r[c][att_n]
                + clitic_r[t * MAX_C + c];
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn score_morph_crf_potentials(
    ws_x: &[f32],
    ws_a: &[f32],
    u_s_new: &[f32; MAX_CHUNK_M * MAX_C],
    u_e_new: &[f32; MAX_CHUNK_M * MAX_C],
    p_pref: &[f32; MAX_CHUNK_M * MAX_C],
    m: usize,
    proj_n: usize,
    split_m: usize,
    w_max: usize,
    uw_off: usize,
    qs_off: usize,
    ke_off: usize,
    c_start: usize,
    c_end: usize,
    scale_ds: f32,
    kernel: KernelKind,
    psi_by_end: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if kernel != KernelKind::ScalarRef
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        unsafe {
            compute_morph_crf_potentials_avx2(
                ws_x, ws_a, u_s_new, u_e_new, p_pref, m, proj_n, split_m, w_max, qs_off, ke_off,
                c_start, c_end, scale_ds, psi_by_end,
            );
        }
        return;
    }

    for s in 0..m {
        let hp_s = hp_row(ws_x, ws_a, s, proj_n, split_m);
        let d_lim = w_max.min(m - s);
        for d in 0..d_lim {
            let e = s + d;
            let hp_e = hp_row(ws_x, ws_a, e, proj_n, split_m);
            let uw_base = uw_off + d * 3;
            for c in c_start..c_end {
                let off = c * 48;
                let qs_c = &hp_s[qs_off + off..qs_off + off + 48];
                let ke_c = &hp_e[ke_off + off..ke_off + off + 48];
                let mut dot = 0.0f32;
                for r in 0..48 {
                    dot += qs_c[r] * ke_c[r];
                }
                let coh = p_pref[e * MAX_C + c] - p_pref[s * MAX_C + c];
                psi_by_end[(e * MAX_C + c) * MAX_W + d] = u_s_new[s * MAX_C + c]
                    + u_e_new[e * MAX_C + c]
                    + hp_s[uw_base + c]
                    + dot * scale_ds
                    + coh;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn compute_morph_crf_potentials_avx2(
    ws_x: &[f32],
    ws_a: &[f32],
    u_s_new: &[f32; MAX_CHUNK_M * MAX_C],
    u_e_new: &[f32; MAX_CHUNK_M * MAX_C],
    p_pref: &[f32; MAX_CHUNK_M * MAX_C],
    m: usize,
    proj_n: usize,
    split_m: usize,
    w_max: usize,
    qs_off: usize,
    ke_off: usize,
    c_start: usize,
    c_end: usize,
    scale_ds: f32,
    psi_by_end: &mut [f32],
) {
    use core::arch::x86_64::*;

    for s in 0..m {
        let hp_s = hp_row_ptr(ws_x, ws_a, s, proj_n, split_m);
        let qs_base = hp_s.add(qs_off);
        let d_lim = w_max.min(m - s);

        for c in c_start..c_end {
            let qp = qs_base.add(c * 48);
            let q0 = _mm256_loadu_ps(qp);
            let q1 = _mm256_loadu_ps(qp.add(8));
            let q2 = _mm256_loadu_ps(qp.add(16));
            let q3 = _mm256_loadu_ps(qp.add(24));
            let q4 = _mm256_loadu_ps(qp.add(32));
            let q5 = _mm256_loadu_ps(qp.add(40));
            let u_s_c = u_s_new[s * MAX_C + c];
            let p_pref_s = p_pref[s * MAX_C + c];

            for d in 0..d_lim {
                let e = s + d;
                let hp_e = hp_row_ptr(ws_x, ws_a, e, proj_n, split_m);
                let kp = hp_e.add(ke_off + c * 48);

                let mut acc0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
                let mut acc1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kp.add(8)));
                acc0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kp.add(16)), acc0);
                acc1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kp.add(24)), acc1);
                acc0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kp.add(32)), acc0);
                acc1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kp.add(40)), acc1);

                let dot = hsum256_ps(_mm256_add_ps(acc0, acc1));
                let u_e_c = u_e_new[e * MAX_C + c];
                let u_w_c = *hp_s.add(7 + d * 3 + c);
                let coh = p_pref[e * MAX_C + c] - p_pref_s;
                *psi_by_end.get_unchecked_mut((e * MAX_C + c) * MAX_W + d) =
                    u_s_c + u_e_c + u_w_c + dot * scale_ds + coh;
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn score_bilinear_crf_potentials(
    ws_x: &[f32],
    ws_a: &[f32],
    w_emb: Option<&[f32]>,
    m: usize,
    proj_n: usize,
    split_m: usize,
    w_max: usize,
    uw_off: usize,
    qs_off: usize,
    ke_off: usize,
    c_start: usize,
    c_end: usize,
    scale_ds: f32,
    kernel: KernelKind,
    psi_by_end: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if kernel != KernelKind::ScalarRef
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        unsafe {
            compute_semi_crf_potentials_avx2(
                ws_x, ws_a, w_emb, m, proj_n, split_m, w_max, qs_off, ke_off, c_start, c_end,
                scale_ds, psi_by_end,
            );
        }
        return;
    }

    for s in 0..m {
        let hp_s = hp_row(ws_x, ws_a, s, proj_n, split_m);
        let d_lim = w_max.min(m - s);
        for d in 0..d_lim {
            let e = s + d;
            let hp_e = hp_row(ws_x, ws_a, e, proj_n, split_m);
            let uw_base = uw_off + d * 3;
            for c in c_start..c_end {
                let off = c * 48;
                let qs_c = &hp_s[qs_off + off..qs_off + off + 48];
                let ke_c = &hp_e[ke_off + off..ke_off + off + 48];
                let mut dot = 0.0f32;
                if let Some(we) = w_emb {
                    let we_dc = &we[d * 144 + off..d * 144 + off + 48];
                    for r in 0..48 {
                        dot += qs_c[r] * (ke_c[r] + we_dc[r]);
                    }
                } else {
                    for r in 0..48 {
                        dot += qs_c[r] * ke_c[r];
                    }
                }
                psi_by_end[(e * MAX_C + c) * MAX_W + d] =
                    hp_s[c] + hp_e[3 + c] + hp_s[uw_base + c] + dot * scale_ds;
            }
        }
    }
}

/// Exact O(M * W * C) Semi-Markov CRF Bilinear Potentials (`psi_by_end[(e * MAX_C + c) * MAX_W + d]`).
/// Supports dynamic `w_max <= 32`, dynamic `proj_n` (`368..416`), and optional `width_emb` (`None` when width-folded).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_semi_crf_potentials_avx2(
    ws_x: &[f32],
    ws_a: &[f32],
    w_emb: Option<&[f32]>, // [w_max, 3, 48] or None
    m: usize,
    proj_n: usize,
    split_m: usize,
    w_max: usize,
    qs_off: usize,
    ke_off: usize,
    c_start: usize,
    c_end: usize,
    scale_ds: f32,
    psi_by_end: &mut [f32], // [m * MAX_C * MAX_W]
) {
    use core::arch::x86_64::*;

    let w_ptr_opt = w_emb.map(|sl| sl.as_ptr());

    for s in 0..m {
        let hp_s = hp_row_ptr(ws_x, ws_a, s, proj_n, split_m);
        let qs_base = hp_s.add(qs_off);
        let d_lim = w_max.min(m - s);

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
                let hp_e = hp_row_ptr(ws_x, ws_a, e, proj_n, split_m);
                let kp = hp_e.add(ke_off + c * 48);

                let (kw0, kw1, kw2, kw3, kw4, kw5) = if let Some(w_base) = w_ptr_opt {
                    let wp = w_base.add(d * 144 + c * 48);
                    (
                        _mm256_add_ps(_mm256_loadu_ps(kp), _mm256_loadu_ps(wp)),
                        _mm256_add_ps(_mm256_loadu_ps(kp.add(8)), _mm256_loadu_ps(wp.add(8))),
                        _mm256_add_ps(_mm256_loadu_ps(kp.add(16)), _mm256_loadu_ps(wp.add(16))),
                        _mm256_add_ps(_mm256_loadu_ps(kp.add(24)), _mm256_loadu_ps(wp.add(24))),
                        _mm256_add_ps(_mm256_loadu_ps(kp.add(32)), _mm256_loadu_ps(wp.add(32))),
                        _mm256_add_ps(_mm256_loadu_ps(kp.add(40)), _mm256_loadu_ps(wp.add(40))),
                    )
                } else {
                    (
                        _mm256_loadu_ps(kp),
                        _mm256_loadu_ps(kp.add(8)),
                        _mm256_loadu_ps(kp.add(16)),
                        _mm256_loadu_ps(kp.add(24)),
                        _mm256_loadu_ps(kp.add(32)),
                        _mm256_loadu_ps(kp.add(40)),
                    )
                };

                let mut acc0 = _mm256_mul_ps(q0, kw0);
                let mut acc1 = _mm256_mul_ps(q1, kw1);
                acc0 = _mm256_fmadd_ps(q2, kw2, acc0);
                acc1 = _mm256_fmadd_ps(q3, kw3, acc1);
                acc0 = _mm256_fmadd_ps(q4, kw4, acc0);
                acc1 = _mm256_fmadd_ps(q5, kw5, acc1);

                let dot = hsum256_ps(_mm256_add_ps(acc0, acc1));
                let u_e_c = *hp_e.add(3 + c);
                let u_w_c = *hp_s.add(7 + d * 3 + c);
                *psi_by_end.get_unchecked_mut((e * MAX_C + c) * MAX_W + d) =
                    u_s_c + u_e_c + u_w_c + dot * scale_ds;
            }
        }
    }
}

/// Exact O(M * W * C) Semi-Markov CRF Viterbi decoder (`w_max <= 32`).
#[allow(clippy::too_many_arguments)]
fn viterbi_decode_semi_crf(
    psi_by_end: &[f32], // [m * MAX_C * MAX_W], indexed `(e * MAX_C + c) * MAX_W + d`
    psi_o: &[f32],      // [m]
    trans: &[f32],      // [4, 4]
    m: usize,
    w_max: usize,
    active_c: usize,
    back_packed: &mut [u16; (MAX_CHUNK_M + 1) * 4],
    out_spans: &mut ChunkSpans,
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
                    w_max,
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

        let w_lim = w_max.min(e + 1);
        for c in 0..active_c {
            let mut best_v = -1.0e30f32;
            let mut best_s = e;
            let mut best_p = 3u8;
            let p_base = (e * MAX_C + c) * MAX_W;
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
            let span_sc = psi_by_end[(e * MAX_C + cur_c) * MAX_W + d] + trans[prev_c * 4 + cur_c];
            let out_sc =
                (psi_o_prefix[e + 1] - psi_o_prefix[s]) + trans[prev_c * 4 + 3] + (d as f32) * t_oo;
            let margin = (span_sc - out_sc).clamp(-20.0, 20.0);
            let prob = 1.0 / (1.0 + (-margin).exp());
            out_spans.push(s, e, cur_c, prob);
        }
        cur_t = s;
        cur_c = prev_c;
    }
    out_spans.reverse();
}

/// AVX2-vectorized dynamic `W <= 32` Semi-Markov Viterbi decoder.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_decode_semi_crf_avx2(
    psi_by_end: &[f32],
    psi_o: &[f32],
    trans: &[f32],
    m: usize,
    w_max: usize,
    active_c: usize,
    back_packed: &mut [u16; (MAX_CHUNK_M + 1) * 4],
    out_spans: &mut ChunkSpans,
) {
    use core::arch::x86_64::*;

    let mut alpha_uninit = core::mem::MaybeUninit::<[f32; (MAX_CHUNK_M + 1) * 4]>::uninit();
    let alpha: &mut [f32; (MAX_CHUNK_M + 1) * 4] = &mut *alpha_uninit.as_mut_ptr();
    alpha[0] = -1.0e30;
    alpha[1] = -1.0e30;
    alpha[2] = -1.0e30;
    alpha[3] = 0.0;

    let mut prev_rev_uninit =
        core::mem::MaybeUninit::<[[f32; MAX_CHUNK_M + MAX_W]; MAX_C]>::uninit();
    let prev_rev: &mut [[f32; MAX_CHUNK_M + MAX_W]; MAX_C] = &mut *prev_rev_uninit.as_mut_ptr();
    for row in prev_rev.iter_mut().take(active_c) {
        row[MAX_CHUNK_M..MAX_CHUNK_M + MAX_W].fill(-1.0e30);
    }
    let mut prev_arg_uninit = core::mem::MaybeUninit::<[u8; MAX_CHUNK_M * 4]>::uninit();
    let prev_arg: &mut [u8; MAX_CHUNK_M * 4] = &mut *prev_arg_uninit.as_mut_ptr();
    let mut psi_o_pref_uninit = core::mem::MaybeUninit::<[f32; MAX_CHUNK_M + 1]>::uninit();
    let psi_o_prefix: &mut [f32; MAX_CHUNK_M + 1] = &mut *psi_o_pref_uninit.as_mut_ptr();
    psi_o_prefix[0] = 0.0;
    for i in 0..m {
        psi_o_prefix[i + 1] = psi_o_prefix[i] + psi_o[i];
    }

    let idx_0_7 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let idx_8_15 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let idx_16_23 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let idx_24_31 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    let vneg = _mm256_set1_ps(-1.0e30);
    let vwmax = _mm256_set1_epi32(w_max as i32);

    for e in 0..m {
        let t = e + 1;
        let rev_pos = MAX_CHUNK_M - 1 - e;

        let prev_o: f32;
        let prev_o_arg: u8;
        if active_c == 1 {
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

        alpha[t * 4 + 3] = *psi_o.get_unchecked(e) + prev_o;
        back_packed[t * 4 + 3] = ((e as u16) << 2) | (prev_o_arg as u16);

        let w_lim = w_max.min(e + 1);
        let vwlim = _mm256_set1_epi32(w_lim as i32);
        let m0 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vwlim, idx_0_7));
        let m1 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vwlim, idx_8_15));
        let m2 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(
            _mm256_min_epi32(vwlim, vwmax),
            idx_16_23,
        ));

        for c in 0..active_c {
            let pr_ptr = prev_rev[c].as_ptr().add(rev_pos);
            let ps_ptr = psi_by_end.as_ptr().add((e * MAX_C + c) * MAX_W);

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

            if w_lim > 24 {
                let m3 = _mm256_castsi256_ps(_mm256_cmpgt_epi32(vwlim, idx_24_31));
                let v3 = _mm256_blendv_ps(
                    vneg,
                    _mm256_add_ps(
                        _mm256_loadu_ps(pr_ptr.add(24)),
                        _mm256_loadu_ps(ps_ptr.add(24)),
                    ),
                    m3,
                );
                let gt3 = _mm256_cmp_ps(v3, best_vec, _CMP_GT_OS);
                best_vec = _mm256_blendv_ps(best_vec, v3, gt3);
                best_idx = _mm256_castps_si256(_mm256_blendv_ps(
                    _mm256_castsi256_ps(best_idx),
                    _mm256_castsi256_ps(idx_24_31),
                    gt3,
                ));
            }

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
            let span_sc = *psi_by_end.get_unchecked((e * MAX_C + cur_c) * MAX_W + d)
                + trans[prev_c * 4 + cur_c];
            let out_sc =
                (psi_o_prefix[e + 1] - psi_o_prefix[s]) + trans[prev_c * 4 + 3] + (d as f32) * t_oo;
            let margin = (span_sc - out_sc).clamp(-20.0, 20.0);
            let prob = 1.0 / (1.0 + (-margin).exp());
            out_spans.push(s, e, cur_c, prob);
        }
        cur_t = s;
        cur_c = prev_c;
    }
    out_spans.reverse();
}
