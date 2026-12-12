//! FlashNER v0.2.0 Katana morphological tokenizer (`S3_universal_grapheme` + signed 12-gram
//! count-sketch + Katana root-and-affix lookup) producing packed 40-byte `TokFeat` records.

use crate::katana_root::{
    pack_tok_flags_u16, pack_tok_lex_slot_u32, pack_tok_ortho_u16, stem_len_to_bin2,
    KatanaLookupResult, KatanaRootView, RollingM61, MAX_ROLL_CPS,
};
use crate::u2_stem::{
    is_bidi_or_bom_cf, punct_subclass_u2, u2_compute_ortho12, u2_finish_ngrams12_v020_u16offs,
    u2_ngrams12_v020, U2AuxView, KIND_GENERAL,
};
use crate::u2_unicode_tables::lowercase_cp_u15;

use super::fast_paths::{is_fast_ascii_punct, scan_fast_word, scan_s3_token_bounds, skip_ws_u2};
use super::{has_attached_next_token, StreamCursor, TokFeat, TokenizerScratch};

#[inline(always)]
fn do_root_lookup(
    root: Option<&KatanaRootView<'_>>,
    low_cps: &[u32],
    script_major: u8,
    roll: &mut RollingM61,
) -> KatanaLookupResult {
    if let Some(r) = root {
        r.lookup_cps(low_cps, script_major, roll)
    } else {
        let m = roll.load_cps(low_cps);
        KatanaLookupResult {
            slot: 0,
            in_vocab: false,
            is_split: false,
            affix_id_0: 0,
            inner_chain_id: 0,
            stem_len_cps: m,
            stem_m61: roll.prefix(m),
        }
    }
}

#[inline]
fn do_root_lookup_seg(
    root: Option<&KatanaRootView<'_>>,
    seg: &str,
    script_major: u8,
    clean_cps: &mut [u32; MAX_ROLL_CPS],
    roll: &mut RollingM61,
) -> KatanaLookupResult {
    let mut n_clean = 0usize;
    let mut lb = [0u32; 2];
    'fill: for ch in seg.chars() {
        let cp = ch as u32;
        if is_bidi_or_bom_cf(cp) {
            continue;
        }
        let cnt = lowercase_cp_u15(cp, &mut lb);
        for &lcp in &lb[..cnt] {
            if n_clean >= MAX_ROLL_CPS {
                break 'fill;
            }
            clean_cps[n_clean] = lcp;
            n_clean += 1;
        }
    }
    do_root_lookup(root, &clean_cps[..n_clean], script_major, roll)
}

impl StreamCursor {
    /// FlashNER v0.2.0 Katana morphological scanner with inline ASCII/Cyrillic fast path
    /// and exact `TokFeat` 40-byte bit packing.
    #[allow(clippy::too_many_arguments)]
    pub fn next_tokens_v020(
        &mut self,
        full_text: &str,
        root: Option<&KatanaRootView<'_>>,
        aux: &U2AuxView<'_>,
        ngram_modulo: u32,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
        mut out_byte_spans: Option<&mut [(u32, u32)]>,
        mut out_stem_m61: Option<&mut [u64]>,
    ) -> usize {
        let bytes = full_text.as_bytes();
        let limit = self.limit;
        let max_out = out.len();
        let mut emitted = 0usize;
        let base_m61 = root.map(|r| r.m61_base).unwrap_or(3);
        let mut roll = RollingM61::new(base_m61);
        let mut clean_cps = [0u32; MAX_ROLL_CPS];

        while emitted < max_out && self.b_idx < limit {
            let saw_newline = skip_ws_u2(bytes, &mut self.b_idx, &mut self.char_idx, limit);
            if self.b_idx >= limit {
                break;
            }

            let tok_b_start = self.b_idx;
            let tok_c_start = self.char_idx;
            let preceded_by_nl_or_colon = self.at_doc_start || saw_newline || self.prev_was_colon;
            self.at_doc_start = false;
            let att_prev = (self.prev_tok_char_end == Some(tok_c_start)) as u16;

            let (end_b, end_c, ngrams, ng_sign12, ortho12, lk, is_colon) =
                if is_fast_ascii_punct(bytes, tok_b_start, limit) {
                    // Fast Path A: Single-byte ASCII punctuation with no trailing marks
                    let b0 = unsafe { *bytes.get_unchecked(tok_b_start) };
                    let raw1 = [b0];
                    let offs1 = [0u16, 1u16];
                    let (ngrams, ng_sign12) = u2_finish_ngrams12_v020_u16offs(
                        &raw1,
                        &offs1,
                        1,
                        0,
                        KIND_GENERAL,
                        ngram_modulo,
                    );
                    let psub = punct_subclass_u2(b0 as u32);
                    let ortho12 = (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
                    let low1 = [b0 as u32];
                    let lk = do_root_lookup(root, &low1, 0, &mut roll);
                    (
                        tok_b_start + 1,
                        tok_c_start + 1,
                        ngrams,
                        ng_sign12,
                        ortho12,
                        lk,
                        b0 == b':',
                    )
                } else if let Some(fw) = scan_fast_word::<true>(
                    bytes,
                    tok_b_start,
                    tok_c_start,
                    limit,
                    preceded_by_nl_or_colon,
                    scratch,
                ) {
                    // Fast Path B: Inline single-pass ASCII + Plain-Cyrillic (U+0410..=U+044F)
                    let (ngrams, ng_sign12) = u2_finish_ngrams12_v020_u16offs(
                        &scratch.u2.raw[..fw.raw_len],
                        &scratch.u2.offs[..=fw.num_units],
                        fw.num_units,
                        fw.mark_sig,
                        KIND_GENERAL,
                        ngram_modulo,
                    );
                    let lk = do_root_lookup(
                        root,
                        &scratch.u2.low_cps[..fw.num_units],
                        fw.script_major,
                        &mut roll,
                    );
                    (fw.end_b, fw.end_c, ngrams, ng_sign12, fw.ortho12, lk, false)
                } else {
                    // Exact Multilingual `S3_universal_grapheme` + Katana v0.2.0 Path
                    let sp = scan_s3_token_bounds(bytes, tok_b_start, tok_c_start, limit);
                    let seg =
                        unsafe { core::str::from_utf8_unchecked(&bytes[tok_b_start..sp.end_b]) };
                    let (ngrams, ng_sign12) =
                        u2_ngrams12_v020(seg, aux, ngram_modulo, &mut scratch.u2);
                    let ortho12 = u2_compute_ortho12(
                        seg,
                        sp.has_internal_conn,
                        preceded_by_nl_or_colon,
                        sp.is_punct,
                    );
                    let sc_maj = ((ortho12 >> 3) & 0x7) as u8;
                    let lk = do_root_lookup_seg(root, seg, sc_maj, &mut clean_cps, &mut roll);
                    (
                        sp.end_b,
                        sp.end_c,
                        ngrams,
                        ng_sign12,
                        ortho12,
                        lk,
                        sp.is_colon,
                    )
                };

            let att_next = has_attached_next_token(bytes, end_b, limit) as u16;
            let ortho_id = pack_tok_ortho_u16(
                ortho12,
                att_prev,
                att_next,
                stem_len_to_bin2(lk.stem_len_cps),
            );
            let lex_slot = pack_tok_lex_slot_u32(lk.slot, lk.affix_id_0, lk.inner_chain_id);
            let (flg_b0, flg_b1) = pack_tok_flags_u16(
                lk.in_vocab,
                lk.is_split,
                lk.affix_id_0 > 0,
                false,
                ng_sign12,
            );

            if let Some(bs_out) = out_byte_spans.as_deref_mut() {
                bs_out[emitted] = (tok_b_start as u32, end_b as u32);
            }
            if let Some(hm_out) = out_stem_m61.as_deref_mut() {
                hm_out[emitted] = lk.stem_m61;
            }
            out[emitted] = TokFeat {
                char_start: tok_c_start,
                char_end: end_c,
                lex_slot,
                ortho_id,
                in_vocab: flg_b0,
                _pad: flg_b1,
                ngrams,
            };
            emitted += 1;
            self.prev_was_colon = is_colon;
            self.prev_tok_char_end = Some(end_c);
            self.b_idx = end_b;
            self.char_idx = end_c;
        }

        emitted
    }
}
