//! Bounded-memory overlapping window streaming and cross-window span deduplication.

use crate::kernels::KernelKind;
use crate::tokenizer::{StreamCursor, TokFeat};

use super::{
    forward_chunk_ragged, ChunkSpans, DecodedSpan, InferMode, ModelWeights, ThreadWorkspace,
    MAX_CHUNK_M,
};

#[allow(clippy::too_many_arguments)]
fn collect_window_candidates(
    tok_ring: &[TokFeat],
    chunk_spans: &ChunkSpans,
    chunk_idx: usize,
    wlen: usize,
    max_w: usize,
    half_ov: f32,
    is_last_chunk: bool,
    char_base: u32,
    owned_char_end_excl: Option<u32>,
    label_mask: u32,
    out_candidates: &mut Vec<DecodedSpan>,
) {
    let min_mid = if chunk_idx == 0 { 0.0f32 } else { half_ov };
    let max_mid = if is_last_chunk {
        wlen as f32
    } else {
        (max_w as f32) - half_ov
    };

    for (s_tok, e_tok, lbl_id, prob) in chunk_spans.iter() {
        if (label_mask & (1u32 << lbl_id)) == 0 {
            continue;
        }
        let mid = 0.5 * ((s_tok + e_tok) as f32);
        if mid < min_mid || mid >= max_mid {
            continue;
        }
        let cs = tok_ring[s_tok].char_start;
        let ce = tok_ring[e_tok].char_end;
        if ce <= cs {
            continue;
        }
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

    if weights.katana_root.is_some() {
        let Some(aux) = weights.u2_aux.as_ref() else {
            return;
        };
        let root = weights.katana_root.as_ref();
        let mut cursor =
            StreamCursor::from_slice_mode(full_text, slice_start, slice_limit, char_base, true);
        let mut wlen = cursor.next_tokens_v020(
            full_text,
            root,
            aux,
            weights.ngram_modulo,
            &mut ws.tok_scratch,
            &mut ws.tok_ring[..max_w],
            None,
            None,
        );
        if wlen == 0 {
            return;
        }
        let mut chunk_spans = ChunkSpans::new();
        let mut chunk_idx = 0usize;
        loop {
            let is_last_chunk = wlen < max_w || {
                let mut probe = cursor;
                let mut tmp_tok = [TokFeat::default(); 1];
                probe.next_tokens_v020(
                    full_text,
                    None,
                    aux,
                    weights.ngram_modulo,
                    &mut ws.tok_scratch,
                    &mut tmp_tok,
                    None,
                    None,
                ) == 0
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
            collect_window_candidates(
                &ws.tok_ring,
                &chunk_spans,
                chunk_idx,
                wlen,
                max_w,
                half_ov,
                is_last_chunk,
                char_base,
                owned_char_end_excl,
                label_mask,
                out_candidates,
            );
            if is_last_chunk {
                break;
            }
            if overlap > 0 {
                ws.tok_ring.copy_within(stride..max_w, 0);
            }
            let added = cursor.next_tokens_v020(
                full_text,
                root,
                aux,
                weights.ngram_modulo,
                &mut ws.tok_scratch,
                &mut ws.tok_ring[overlap..max_w],
                None,
                None,
            );
            if added == 0 {
                break;
            }
            wlen = overlap + added;
            chunk_idx += 1;
        }
        return;
    }

    let is_u2 = weights.u2_aux.is_some();
    let mut cursor =
        StreamCursor::from_slice_mode(full_text, slice_start, slice_limit, char_base, is_u2);
    let mut wlen = cursor.next_tokens_mode(
        full_text,
        Some(&weights.mphf),
        weights.u2_aux.as_ref(),
        weights.ngram_modulo,
        &mut ws.tok_scratch,
        &mut ws.tok_ring[..max_w],
        None,
    );
    if wlen == 0 {
        return;
    }

    let mut chunk_spans = ChunkSpans::new();
    let mut chunk_idx = 0usize;
    loop {
        let is_last_chunk = wlen < max_w || {
            let mut probe = cursor;
            let mut tmp_tok = [TokFeat::default(); 1];
            probe.next_tokens_mode(
                full_text,
                None,
                weights.u2_aux.as_ref(),
                weights.ngram_modulo,
                &mut ws.tok_scratch,
                &mut tmp_tok,
                None,
            ) == 0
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
        collect_window_candidates(
            &ws.tok_ring,
            &chunk_spans,
            chunk_idx,
            wlen,
            max_w,
            half_ov,
            is_last_chunk,
            char_base,
            owned_char_end_excl,
            label_mask,
            out_candidates,
        );
        if is_last_chunk {
            break;
        }

        if overlap > 0 {
            ws.tok_ring.copy_within(stride..max_w, 0);
        }
        let added = cursor.next_tokens_mode(
            full_text,
            Some(&weights.mphf),
            weights.u2_aux.as_ref(),
            weights.ngram_modulo,
            &mut ws.tok_scratch,
            &mut ws.tok_ring[overlap..max_w],
            None,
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

    // 1. Dedup identical `(start_char, end_char, label_id)` keeping max `score`.
    cands.sort_unstable_by(|a, b| {
        a.start_char
            .cmp(&b.start_char)
            .then_with(|| a.end_char.cmp(&b.end_char))
            .then_with(|| a.label_id.cmp(&b.label_id))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    cands.dedup_by(|b, a| {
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

    // Rare cross-window boundary conflict: rank by `(score, span_len)` descending.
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
