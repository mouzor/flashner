//! Legacy `v1` (`S0` + raw UTF-8 n-grams) and `u2` (`S3_universal_grapheme` + `U2-Stem v2`)
//! streaming tokenizer implementations for backward-compatible `.fln` models.

use crate::u2_stem::{
    encode_utf8_cp, punct_subclass_u2, u2_compute_ortho12, u2_finish_ngrams12_u16offs,
    u2_hash_and_ngrams12, U2AuxView, KIND_GENERAL,
};
use crate::unicode_tables::{
    ALPHA_RANGES_HI, FLAG_ALPHA, FLAG_LOWER, FLAG_UPPER, LOWER_RANGES_HI, LUT_0530, TO_LOWER_HI,
    UPPER_RANGES_HI,
};

use super::fast_paths::{
    is_fast_ascii_punct, scan_fast_word, scan_s3_token_bounds, skip_ws_u2, skip_ws_v1,
};
use super::{
    decode_utf8, finalize_fnv64, PtrHashView, StreamCursor, TokFeat, TokenizerScratch,
    FNV32_OFFSET, FNV32_PRIME, FNV64_OFFSET, FNV64_PRIME, NUM_NGRAMS,
};

#[inline(always)]
fn in_ranges(ranges: &[(u32, u32)], cp: u32) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                core::cmp::Ordering::Greater
            } else if cp > hi {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline(always)]
fn classify_cp(cp: u32) -> (u8, u8, u32) {
    if (cp as usize) < LUT_0530.len() {
        let e = unsafe { *LUT_0530.get_unchecked(cp as usize) };
        return (e.flags, e.script, e.lower_cp as u32);
    }
    classify_cp_hi(cp)
}

fn classify_cp_hi(cp: u32) -> (u8, u8, u32) {
    let mut flags = 0u8;
    let mut script = 0u8;
    if in_ranges(&ALPHA_RANGES_HI, cp) {
        flags |= FLAG_ALPHA;
        script = if (0x2DE0..=0x2DFF).contains(&cp)
            || (0xA640..=0xA69F).contains(&cp)
            || (0x1C80..=0x1C8F).contains(&cp)
        {
            1 // Cyr
        } else if (0x1E00..=0x1EFF).contains(&cp) {
            2 // Lat
        } else {
            5 // Other
        };
    }
    if in_ranges(&UPPER_RANGES_HI, cp) {
        flags |= FLAG_UPPER;
    }
    if in_ranges(&LOWER_RANGES_HI, cp) {
        flags |= FLAG_LOWER;
    }
    let low = match TO_LOWER_HI.binary_search_by_key(&cp, |&(k, _)| k) {
        Ok(idx) => TO_LOWER_HI[idx].1,
        Err(_) => cp,
    };
    (flags, script, low)
}

#[inline(always)]
fn is_combining_mark_cp(cp: u32) -> bool {
    (0x0300..=0x036F).contains(&cp)
}

#[inline(always)]
fn is_word_base_cp(cp: u32, flags: u8) -> bool {
    if cp < 0x80 {
        (cp as u8).is_ascii_alphanumeric()
    } else {
        (flags & FLAG_ALPHA) != 0
    }
}

#[inline(always)]
fn is_word_cont_cp(cp: u32, flags: u8) -> bool {
    if cp < 0x80 {
        (cp as u8).is_ascii_alphanumeric()
    } else {
        is_combining_mark_cp(cp) || (flags & FLAG_ALPHA) != 0
    }
}

#[inline(always)]
fn is_en_single_clitic_cp(cp: u32) -> bool {
    matches!(cp, 0x73 | 0x53 | 0x64 | 0x44 | 0x6D | 0x4D | 0x74 | 0x54)
}

#[inline(always)]
fn punct_subclass_cp(cp: u32) -> u16 {
    match cp {
        0x00AB | 0x201C | 0x201E | 0x0022 | 0x0027 | 0x0060 => 1,
        0x00BB | 0x201D | 0x2019 => 2,
        0x28 | 0x5B | 0x7B | 0x3C => 3,        // ( [ { <
        0x29 | 0x5D | 0x7D | 0x3E => 4,        // ) ] } >
        0x2E => 5,                             // .
        0x2C | 0x3B | 0x3A | 0x21 | 0x3F => 6, // , ; : ! ?
        _ => 7,
    }
}

#[inline(always)]
fn fnv1a_ngram32_mod_v1(tag: u8, data: &[u8], ngram_modulo: u32) -> u16 {
    let mut h = (FNV32_OFFSET ^ (tag as u32)).wrapping_mul(FNV32_PRIME);
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(FNV32_PRIME);
    }
    ((h % ngram_modulo) + 1) as u16
}

trait V1Offset: Copy {
    fn as_usize(self) -> usize;
}

impl V1Offset for u16 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl V1Offset for usize {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self
    }
}

#[inline(always)]
fn finish_ngrams12_v1<O: V1Offset>(
    raw: &[u8],
    offs: &[O],
    m: usize,
    ngram_modulo: u32,
) -> [u16; NUM_NGRAMS] {
    if m == 0 {
        return [0u16; NUM_NGRAMS];
    }
    if m < 2 {
        let g_tok = fnv1a_ngram32_mod_v1(7, raw, ngram_modulo);
        return [0, 0, 0, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
    }
    let g0 = fnv1a_ngram32_mod_v1(
        1,
        &raw[offs[0].as_usize()..offs[2].as_usize()],
        ngram_modulo,
    );
    let g2 = fnv1a_ngram32_mod_v1(
        3,
        &raw[offs[m - 2].as_usize()..offs[m].as_usize()],
        ngram_modulo,
    );
    if m < 3 {
        let g_tok = fnv1a_ngram32_mod_v1(7, raw, ngram_modulo);
        return [g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
    }
    let g1 = fnv1a_ngram32_mod_v1(
        2,
        &raw[offs[0].as_usize()..offs[3].as_usize()],
        ngram_modulo,
    );
    let g3 = fnv1a_ngram32_mod_v1(
        4,
        &raw[offs[m - 3].as_usize()..offs[m].as_usize()],
        ngram_modulo,
    );
    let g4 = if m >= 4 {
        fnv1a_ngram32_mod_v1(
            5,
            &raw[offs[m - 4].as_usize()..offs[m].as_usize()],
            ngram_modulo,
        )
    } else {
        0
    };

    let mut out = [g0, g1, g2, g3, g4, 0, 0, 0, 0, 0, 0, 0];
    let n_tri = m - 2;
    if n_tri <= 7 {
        for j in 0..n_tri {
            out[5 + j] = fnv1a_ngram32_mod_v1(
                6,
                &raw[offs[j].as_usize()..offs[j + 3].as_usize()],
                ngram_modulo,
            );
        }
    } else {
        let span = n_tri - 1;
        for j in 0..7 {
            let k = (j * span) / 6;
            out[5 + j] = fnv1a_ngram32_mod_v1(
                6,
                &raw[offs[k].as_usize()..offs[k + 3].as_usize()],
                ngram_modulo,
            );
        }
    }
    out
}

impl TokenizerScratch {
    #[inline(always)]
    fn reset(&mut self) {
        self.low_len = 0;
        self.char_offs[0] = 0;
        self.num_low_chars = 0;
    }

    #[inline(always)]
    fn push_ascii(&mut self, lb: u8, h64: &mut u64) {
        *h64 = (*h64 ^ (lb as u64)).wrapping_mul(FNV64_PRIME);
        if self.low_len < 512 && self.num_low_chars < 256 {
            self.low_bytes[self.low_len] = lb;
            self.low_len += 1;
            self.num_low_chars += 1;
            self.char_offs[self.num_low_chars] = self.low_len as u16;
        }
    }

    #[inline(always)]
    fn push_cp(&mut self, orig_cp: u32, low_cp: u32, h64: &mut u64) {
        if low_cp < 0x80 {
            self.push_ascii(low_cp as u8, h64);
        } else if low_cp < 0x800 {
            let lb0 = (0xC0 | (low_cp >> 6)) as u8;
            let lb1 = (0x80 | (low_cp & 0x3F)) as u8;
            *h64 = (*h64 ^ (lb0 as u64)).wrapping_mul(FNV64_PRIME);
            *h64 = (*h64 ^ (lb1 as u64)).wrapping_mul(FNV64_PRIME);
            if self.low_len + 2 <= 512 && self.num_low_chars < 256 {
                self.low_bytes[self.low_len] = lb0;
                self.low_bytes[self.low_len + 1] = lb1;
                self.low_len += 2;
                self.num_low_chars += 1;
                self.char_offs[self.num_low_chars] = self.low_len as u16;
            }
        } else if orig_cp == 0x0130 {
            // Latin Capital Letter I With Dot Above ('İ') lowercases to 'i' + U+0307 (2 codepoints)
            *h64 = (*h64 ^ 0x69).wrapping_mul(FNV64_PRIME);
            if self.low_len < 512 && self.num_low_chars < 256 {
                self.low_bytes[self.low_len] = 0x69;
                self.low_len += 1;
                self.num_low_chars += 1;
                self.char_offs[self.num_low_chars] = self.low_len as u16;
            }
            *h64 = (*h64 ^ 0xCC).wrapping_mul(FNV64_PRIME);
            *h64 = (*h64 ^ 0x87).wrapping_mul(FNV64_PRIME);
            if self.low_len + 2 <= 512 && self.num_low_chars < 256 {
                self.low_bytes[self.low_len] = 0xCC;
                self.low_bytes[self.low_len + 1] = 0x87;
                self.low_len += 2;
                self.num_low_chars += 1;
                self.char_offs[self.num_low_chars] = self.low_len as u16;
            }
        } else {
            // Multi-codepoint Unicode lowercasing (e.g. 'ß' -> "ss") via char::to_lowercase().
            if orig_cp != low_cp && !(0x0400..=0x052F).contains(&orig_cp) {
                if let Some(ch) = char::from_u32(orig_cp) {
                    for lc in ch.to_lowercase() {
                        let mut tmp = [0u8; 4];
                        let enc = lc.encode_utf8(&mut tmp).len();
                        for &eb in &tmp[..enc] {
                            *h64 = (*h64 ^ (eb as u64)).wrapping_mul(FNV64_PRIME);
                        }
                        if self.low_len + enc <= 512 && self.num_low_chars < 256 {
                            self.low_bytes[self.low_len..self.low_len + enc]
                                .copy_from_slice(&tmp[..enc]);
                            self.low_len += enc;
                            self.num_low_chars += 1;
                            self.char_offs[self.num_low_chars] = self.low_len as u16;
                        }
                    }
                    return;
                }
            }
            let mut tmp = [0u8; 4];
            let enc = encode_utf8_cp(low_cp, &mut tmp);
            for &eb in &tmp[..enc] {
                *h64 = (*h64 ^ (eb as u64)).wrapping_mul(FNV64_PRIME);
            }
            if self.low_len + enc <= 512 && self.num_low_chars < 256 {
                self.low_bytes[self.low_len..self.low_len + enc].copy_from_slice(&tmp[..enc]);
                self.low_len += enc;
                self.num_low_chars += 1;
                self.char_offs[self.num_low_chars] = self.low_len as u16;
            }
        }
    }

    #[inline(always)]
    fn compute_ngrams12_v1(
        &self,
        full_tok_bytes_if_huge: Option<&[u8]>,
        ngram_modulo: u32,
    ) -> [u16; NUM_NGRAMS] {
        if let Some(huge_tok) = full_tok_bytes_if_huge {
            let low_str: String = core::str::from_utf8(huge_tok)
                .unwrap_or("")
                .chars()
                .flat_map(|c| c.to_lowercase())
                .collect();
            let raw = low_str.as_bytes();
            let mut offs: Vec<usize> = low_str.char_indices().map(|(b, _)| b).collect();
            offs.push(raw.len());
            return finish_ngrams12_v1(raw, &offs, offs.len() - 1, ngram_modulo);
        }
        finish_ngrams12_v1(
            &self.low_bytes[..self.low_len],
            &self.char_offs,
            self.num_low_chars,
            ngram_modulo,
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn pack_ortho12_word(
    n_cyr: u32,
    n_lat: u32,
    n_other_alpha: u32,
    n_digit: u32,
    n_upper: u32,
    n_lower: u32,
    first_alpha_upper: bool,
    upper_after_non_conn: bool,
    has_internal_conn: bool,
    len_ge5: bool,
    preceded_by_nl_or_colon: bool,
) -> u16 {
    let total_alpha = n_cyr + n_lat + n_other_alpha;
    let script: u16 = if total_alpha == 0 {
        if n_digit > 0 {
            3
        } else {
            5
        }
    } else if n_digit > 0 {
        4
    } else if n_cyr == total_alpha {
        1
    } else if n_lat == total_alpha {
        2
    } else if n_other_alpha == total_alpha {
        5
    } else {
        4
    };

    let casing: u16 = if total_alpha == 0 {
        0
    } else if total_alpha == 1 && n_upper == 1 {
        5
    } else if n_upper == 0 {
        1
    } else if n_lower == 0 && n_upper >= 2 {
        3
    } else if first_alpha_upper && !upper_after_non_conn {
        2
    } else {
        4
    };

    casing
        | (script << 3)
        | ((has_internal_conn as u16) << 9)
        | ((len_ge5 as u16) << 10)
        | ((preceded_by_nl_or_colon as u16) << 11)
}

#[inline(always)]
fn advance_word_cont(bytes: &[u8], limit: usize, mut b_idx: usize, mut c_idx: u32) -> (usize, u32) {
    while b_idx < limit {
        let b = unsafe { *bytes.get_unchecked(b_idx) };
        if b < 0x80 {
            if b.is_ascii_alphanumeric() {
                b_idx += 1;
                c_idx += 1;
            } else {
                break;
            }
        } else {
            let (cp, nb) = decode_utf8(bytes, b_idx);
            let (flags, _, _) = classify_cp(cp);
            if is_word_cont_cp(cp, flags) {
                b_idx = nb;
                c_idx += 1;
            } else {
                break;
            }
        }
    }
    (b_idx, c_idx)
}

#[inline]
fn scan_v1_connectors(
    bytes: &[u8],
    limit: usize,
    mut end_b: usize,
    mut end_c: u32,
) -> (usize, u32, bool) {
    let mut has_internal_conn = false;
    while end_b < limit {
        let (conn_cp, after_conn_b) = decode_utf8(bytes, end_b);
        if conn_cp == 0x2D || conn_cp == 0x2011 {
            if after_conn_b < limit {
                let (ncp, nb2) = decode_utf8(bytes, after_conn_b);
                let (nfl, _, _) = classify_cp(ncp);
                if is_word_base_cp(ncp, nfl) {
                    has_internal_conn = true;
                    let (nb_end, nc_end) = advance_word_cont(bytes, limit, nb2, end_c + 2);
                    end_b = nb_end;
                    end_c = nc_end;
                    continue;
                }
            }
            break;
        }
        if matches!(conn_cp, 0x27 | 0x2019 | 0x02BC) {
            if after_conn_b < limit {
                let (ncp, nb2) = decode_utf8(bytes, after_conn_b);
                let (nfl, _, _) = classify_cp(ncp);
                if (nfl & FLAG_ALPHA) != 0 {
                    let (next_end_b, next_end_c) = advance_word_cont(bytes, limit, nb2, end_c + 2);
                    let suffix_chars = next_end_c - (end_c + 1);
                    if suffix_chars == 1 && is_en_single_clitic_cp(ncp) {
                        break;
                    }
                    has_internal_conn = true;
                    end_b = next_end_b;
                    end_c = next_end_c;
                    continue;
                }
            }
            break;
        }
        if conn_cp == 0x2E
            && bytes[end_b - 1].is_ascii_digit()
            && after_conn_b < limit
            && bytes[after_conn_b].is_ascii_digit()
        {
            let (nb_end, nc_end) = advance_word_cont(bytes, limit, after_conn_b + 1, end_c + 2);
            end_b = nb_end;
            end_c = nc_end;
            continue;
        }
        break;
    }
    (end_b, end_c, has_internal_conn)
}

fn extract_word_slow_v1(
    tok_bytes: &[u8],
    tok_char_len: u32,
    has_internal_conn: bool,
    preceded_by_nl_or_colon: bool,
    ngram_modulo: u32,
    scratch: &mut TokenizerScratch,
) -> (u64, [u16; NUM_NGRAMS], u16) {
    scratch.reset();
    let mut h64 = FNV64_OFFSET;
    let mut n_cyr: u32 = 0;
    let mut n_lat: u32 = 0;
    let mut n_other_alpha: u32 = 0;
    let mut n_digit: u32 = 0;
    let mut n_upper: u32 = 0;
    let mut n_lower: u32 = 0;
    let mut first_alpha_seen = false;
    let mut first_alpha_upper = false;
    let mut upper_after_non_conn = false;
    let mut prev_was_conn = false;

    let mut idx = 0usize;
    while idx < tok_bytes.len() {
        let b0 = tok_bytes[idx];
        if b0 < 0x80 {
            idx += 1;
            let lb = if b0.is_ascii_uppercase() {
                n_lat += 1;
                n_upper += 1;
                if !first_alpha_seen {
                    first_alpha_seen = true;
                    first_alpha_upper = true;
                } else if !prev_was_conn {
                    upper_after_non_conn = true;
                }
                prev_was_conn = false;
                b0 + 32
            } else if b0.is_ascii_lowercase() {
                n_lat += 1;
                n_lower += 1;
                if !first_alpha_seen {
                    first_alpha_seen = true;
                }
                prev_was_conn = false;
                b0
            } else if b0.is_ascii_digit() {
                n_digit += 1;
                prev_was_conn = false;
                b0
            } else {
                prev_was_conn = b0 == b'-' || b0 == b'\'';
                b0
            };
            scratch.push_ascii(lb, &mut h64);
        } else {
            let (cp, nb) = decode_utf8(tok_bytes, idx);
            idx = nb;
            let (flags, sc, low_cp) = classify_cp(cp);
            if !is_combining_mark_cp(cp) {
                if (flags & FLAG_ALPHA) != 0 {
                    if sc == 1 {
                        n_cyr += 1;
                    } else if sc == 2 {
                        n_lat += 1;
                    } else {
                        n_other_alpha += 1;
                    }
                    let is_up = (flags & FLAG_UPPER) != 0;
                    if is_up {
                        n_upper += 1;
                    } else if (flags & FLAG_LOWER) != 0 {
                        n_lower += 1;
                    }
                    if !first_alpha_seen {
                        first_alpha_seen = true;
                        first_alpha_upper = is_up;
                    } else if is_up && !prev_was_conn {
                        upper_after_non_conn = true;
                    }
                    prev_was_conn = false;
                } else {
                    prev_was_conn = matches!(cp, 0x2011 | 0x2019 | 0x02BC);
                }
            }
            scratch.push_cp(cp, low_cp, &mut h64);
        }
    }

    let h64_final = finalize_fnv64(h64);
    let huge = if tok_char_len > 250 {
        Some(tok_bytes)
    } else {
        None
    };
    let ngrams = scratch.compute_ngrams12_v1(huge, ngram_modulo);
    let ortho_id = pack_ortho12_word(
        n_cyr,
        n_lat,
        n_other_alpha,
        n_digit,
        n_upper,
        n_lower,
        first_alpha_upper,
        upper_after_non_conn,
        has_internal_conn,
        tok_char_len >= 5,
        preceded_by_nl_or_colon,
    );
    (h64_final, ngrams, ortho_id)
}

#[inline(always)]
fn lookup_mphf(mphf: Option<&PtrHashView<'_>>, h64_final: u64) -> (u32, u8) {
    if let Some(m) = mphf {
        let (s, hit) = m.lookup_hash(h64_final);
        (s, hit as u8)
    } else {
        (h64_final as u32, 0)
    }
}

impl StreamCursor {
    pub(super) fn next_tokens_v1(
        &mut self,
        full_text: &str,
        mphf: Option<&PtrHashView<'_>>,
        ngram_modulo: u32,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
        mut out_h64: Option<&mut [u64]>,
    ) -> usize {
        let bytes = full_text.as_bytes();
        let limit = self.limit;
        let max_out = out.len();
        let mut emitted = 0usize;

        while emitted < max_out && self.b_idx < limit {
            let saw_newline = skip_ws_v1(bytes, &mut self.b_idx, &mut self.char_idx, limit);
            if self.b_idx >= limit {
                break;
            }

            let tok_b_start = self.b_idx;
            let tok_c_start = self.char_idx;
            let preceded_by_nl_or_colon = self.at_doc_start || saw_newline || self.prev_was_colon;
            self.at_doc_start = false;

            let b0 = unsafe { *bytes.get_unchecked(tok_b_start) };
            let (first_cp, next_b, first_flags, first_script, first_low) = if b0 < 0x80 {
                let e = unsafe { *LUT_0530.get_unchecked(b0 as usize) };
                (
                    b0 as u32,
                    tok_b_start + 1,
                    e.flags,
                    e.script,
                    e.lower_cp as u32,
                )
            } else {
                let (cp, nb) = decode_utf8(bytes, tok_b_start);
                let (fl, sc, lo) = classify_cp(cp);
                (cp, nb, fl, sc, lo)
            };

            let (end_b, end_c, h64_final, ngrams, ortho_id, is_colon) =
                if !is_word_base_cp(first_cp, first_flags) {
                    let tok_c_end = tok_c_start + 1;
                    scratch.reset();
                    let mut h64 = FNV64_OFFSET;
                    scratch.push_cp(first_cp, first_low, &mut h64);
                    let h64_final = finalize_fnv64(h64);
                    let ngrams = scratch.compute_ngrams12_v1(None, ngram_modulo);
                    let psub = punct_subclass_cp(first_cp);
                    let ortho_id = (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
                    (
                        next_b,
                        tok_c_end,
                        h64_final,
                        ngrams,
                        ortho_id,
                        first_cp == (b':' as u32),
                    )
                } else {
                    // Fast single-pass scan of base word segment
                    scratch.reset();
                    let mut h64 = FNV64_OFFSET;
                    let mut n_cyr: u32 = 0;
                    let mut n_lat: u32 = 0;
                    let mut n_other_alpha: u32 = 0;
                    let mut n_digit: u32 = 0;
                    let mut n_upper: u32 = 0;
                    let mut n_lower: u32 = 0;
                    let mut first_alpha_seen = false;
                    let mut first_alpha_upper = false;
                    let mut upper_after_non_conn = false;

                    if (first_flags & FLAG_ALPHA) != 0 {
                        if first_script == 1 {
                            n_cyr = 1;
                        } else if first_script == 2 {
                            n_lat = 1;
                        } else {
                            n_other_alpha = 1;
                        }
                        let is_up = (first_flags & FLAG_UPPER) != 0;
                        if is_up {
                            n_upper = 1;
                        } else if (first_flags & FLAG_LOWER) != 0 {
                            n_lower = 1;
                        }
                        first_alpha_seen = true;
                        first_alpha_upper = is_up;
                    } else {
                        n_digit = 1;
                    }
                    scratch.push_cp(first_cp, first_low, &mut h64);

                    let mut end_b = next_b;
                    let mut end_c = tok_c_start + 1;

                    while end_b < limit {
                        let b = unsafe { *bytes.get_unchecked(end_b) };
                        if b < 0x80 {
                            if b.is_ascii_lowercase() {
                                n_lat += 1;
                                n_lower += 1;
                                if !first_alpha_seen {
                                    first_alpha_seen = true;
                                }
                                scratch.push_ascii(b, &mut h64);
                                end_b += 1;
                                end_c += 1;
                            } else if b.is_ascii_uppercase() {
                                n_lat += 1;
                                n_upper += 1;
                                if !first_alpha_seen {
                                    first_alpha_seen = true;
                                    first_alpha_upper = true;
                                } else {
                                    upper_after_non_conn = true;
                                }
                                scratch.push_ascii(b + 32, &mut h64);
                                end_b += 1;
                                end_c += 1;
                            } else if b.is_ascii_digit() {
                                n_digit += 1;
                                scratch.push_ascii(b, &mut h64);
                                end_b += 1;
                                end_c += 1;
                            } else {
                                break;
                            }
                        } else if (b & 0xFC) == 0xD0 && end_b + 1 < limit {
                            let b1 = unsafe { *bytes.get_unchecked(end_b + 1) };
                            let cp = (((b & 0x1F) as usize) << 6) | ((b1 & 0x3F) as usize);
                            let e = unsafe { *LUT_0530.get_unchecked(cp) };
                            if (e.flags & FLAG_ALPHA) == 0 {
                                break;
                            }
                            n_cyr += 1;
                            let is_up = (e.flags & FLAG_UPPER) != 0;
                            if is_up {
                                n_upper += 1;
                            } else if (e.flags & FLAG_LOWER) != 0 {
                                n_lower += 1;
                            }
                            if !first_alpha_seen {
                                first_alpha_seen = true;
                                first_alpha_upper = is_up;
                            } else if is_up {
                                upper_after_non_conn = true;
                            }
                            scratch.push_cp(cp as u32, e.lower_cp as u32, &mut h64);
                            end_b += 2;
                            end_c += 1;
                        } else {
                            let (cp, nb) = decode_utf8(bytes, end_b);
                            let (flags, sc, low_cp) = classify_cp(cp);
                            if !is_word_cont_cp(cp, flags) {
                                break;
                            }
                            if !is_combining_mark_cp(cp) && (flags & FLAG_ALPHA) != 0 {
                                if sc == 1 {
                                    n_cyr += 1;
                                } else if sc == 2 {
                                    n_lat += 1;
                                } else {
                                    n_other_alpha += 1;
                                }
                                let is_up = (flags & FLAG_UPPER) != 0;
                                if is_up {
                                    n_upper += 1;
                                } else if (flags & FLAG_LOWER) != 0 {
                                    n_lower += 1;
                                }
                                if !first_alpha_seen {
                                    first_alpha_seen = true;
                                    first_alpha_upper = is_up;
                                } else if is_up {
                                    upper_after_non_conn = true;
                                }
                            }
                            scratch.push_cp(cp, low_cp, &mut h64);
                            end_b = nb;
                            end_c += 1;
                        }
                    }

                    let maybe_conn = if end_b < limit {
                        let nb0 = bytes[end_b];
                        nb0 == b'-'
                            || nb0 == b'\''
                            || (nb0 == b'.' && bytes[end_b - 1].is_ascii_digit())
                            || nb0 == 0xE2
                            || nb0 == 0xCA
                    } else {
                        false
                    };

                    if !maybe_conn {
                        let tok_char_len = end_c - tok_c_start;
                        let h64_final = finalize_fnv64(h64);
                        let huge = if tok_char_len > 250 {
                            Some(&bytes[tok_b_start..end_b])
                        } else {
                            None
                        };
                        let ngrams = scratch.compute_ngrams12_v1(huge, ngram_modulo);
                        let ortho_id = pack_ortho12_word(
                            n_cyr,
                            n_lat,
                            n_other_alpha,
                            n_digit,
                            n_upper,
                            n_lower,
                            first_alpha_upper,
                            upper_after_non_conn,
                            false,
                            tok_char_len >= 5,
                            preceded_by_nl_or_colon,
                        );
                        (end_b, end_c, h64_final, ngrams, ortho_id, false)
                    } else {
                        let (end_b, end_c, has_internal_conn) =
                            scan_v1_connectors(bytes, limit, end_b, end_c);
                        let tok_char_len = end_c - tok_c_start;
                        let (h64_final, ngrams, ortho_id) = extract_word_slow_v1(
                            &bytes[tok_b_start..end_b],
                            tok_char_len,
                            has_internal_conn,
                            preceded_by_nl_or_colon,
                            ngram_modulo,
                            scratch,
                        );
                        (end_b, end_c, h64_final, ngrams, ortho_id, false)
                    }
                };

            let (lex_slot, in_vocab) = lookup_mphf(mphf, h64_final);
            if let Some(h_out) = out_h64.as_deref_mut() {
                h_out[emitted] = h64_final;
            }
            out[emitted] = TokFeat {
                char_start: tok_c_start,
                char_end: end_c,
                lex_slot,
                ortho_id,
                in_vocab,
                _pad: 0,
                ngrams,
            };
            emitted += 1;
            self.prev_was_colon = is_colon;
            self.b_idx = end_b;
            self.char_idx = end_c;
        }

        emitted
    }

    /// Multilingual `S3_universal_grapheme` + `U2-Stem v2` scanner with inline ASCII/Cyrillic fast path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn next_tokens_u2(
        &mut self,
        full_text: &str,
        mphf: Option<&PtrHashView<'_>>,
        aux: &U2AuxView<'_>,
        ngram_modulo: u32,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
        mut out_h64: Option<&mut [u64]>,
    ) -> usize {
        let bytes = full_text.as_bytes();
        let limit = self.limit;
        let max_out = out.len();
        let mut emitted = 0usize;

        while emitted < max_out && self.b_idx < limit {
            let saw_newline = skip_ws_u2(bytes, &mut self.b_idx, &mut self.char_idx, limit);
            if self.b_idx >= limit {
                break;
            }

            let tok_b_start = self.b_idx;
            let tok_c_start = self.char_idx;
            let preceded_by_nl_or_colon = self.at_doc_start || saw_newline || self.prev_was_colon;
            self.at_doc_start = false;

            let (end_b, end_c, h64_final, ngrams, ortho_id, is_colon) =
                if is_fast_ascii_punct(bytes, tok_b_start, limit) {
                    // Fast Path A: Single-byte ASCII punctuation with no trailing marks
                    let b0 = unsafe { *bytes.get_unchecked(tok_b_start) };
                    let h64_final =
                        finalize_fnv64((FNV64_OFFSET ^ (b0 as u64)).wrapping_mul(FNV64_PRIME));
                    let raw1 = [b0];
                    let offs1 = [0u16, 1u16];
                    let ngrams =
                        u2_finish_ngrams12_u16offs(&raw1, &offs1, 1, 0, KIND_GENERAL, ngram_modulo);
                    let psub = punct_subclass_u2(b0 as u32);
                    let ortho_id = (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
                    (
                        tok_b_start + 1,
                        tok_c_start + 1,
                        h64_final,
                        ngrams,
                        ortho_id,
                        b0 == b':',
                    )
                } else if let Some(fw) = scan_fast_word::<false>(
                    bytes,
                    tok_b_start,
                    tok_c_start,
                    limit,
                    preceded_by_nl_or_colon,
                    scratch,
                ) {
                    // Fast Path B: Inline single-pass ASCII + Plain-Cyrillic (U+0410..=U+044F)
                    let ngrams = u2_finish_ngrams12_u16offs(
                        &scratch.u2.raw[..fw.raw_len],
                        &scratch.u2.offs[..=fw.num_units],
                        fw.num_units,
                        fw.mark_sig,
                        KIND_GENERAL,
                        ngram_modulo,
                    );
                    (fw.end_b, fw.end_c, fw.h64_final, ngrams, fw.ortho12, false)
                } else {
                    // Exact Multilingual `S3_universal_grapheme` + `U2-Stem v2` Path
                    let sp = scan_s3_token_bounds(bytes, tok_b_start, tok_c_start, limit);
                    let seg =
                        unsafe { core::str::from_utf8_unchecked(&bytes[tok_b_start..sp.end_b]) };
                    let (h64_final, ngrams) =
                        u2_hash_and_ngrams12(seg, aux, ngram_modulo, &mut scratch.u2);
                    let ortho_id = u2_compute_ortho12(
                        seg,
                        sp.has_internal_conn,
                        preceded_by_nl_or_colon,
                        sp.is_punct,
                    );
                    (sp.end_b, sp.end_c, h64_final, ngrams, ortho_id, sp.is_colon)
                };

            let (lex_slot, in_vocab) = lookup_mphf(mphf, h64_final);
            if let Some(h_out) = out_h64.as_deref_mut() {
                h_out[emitted] = h64_final;
            }
            out[emitted] = TokFeat {
                char_start: tok_c_start,
                char_end: end_c,
                lex_slot,
                ortho_id,
                in_vocab,
                _pad: 0,
                ngrams,
            };
            emitted += 1;
            self.prev_was_colon = is_colon;
            self.b_idx = end_b;
            self.char_idx = end_c;
        }

        emitted
    }
}
