//! Shared whitespace, inline ASCII/Cyrillic fast paths, and `S3_universal_grapheme`
//! token boundary scanners reused across both `u2` and `katana_v020` tokenization.

use crate::u2_stem::{
    compatible_s3_script, is_alpha_u2, is_bidi_or_bom_cf, is_cjk_hanzi_cp, is_joiner_cp,
    is_s3_atomic_sc, is_upper_or_lt_u2, mix_mark_pos_v020, mix_mark_u2, s3_cp_props, SC_KANA_PROL,
};

use super::{
    decode_utf8, finalize_fnv64, is_newline_cp, is_ws_cp, TokenizerScratch, FNV64_OFFSET,
    FNV64_PRIME,
};

/// Advance past whitespace in `v1` mode, returning `true` if a newline was crossed.
#[inline(always)]
pub(super) fn skip_ws_v1(
    bytes: &[u8],
    b_idx: &mut usize,
    char_idx: &mut u32,
    limit: usize,
) -> bool {
    let mut saw_newline = false;
    while *b_idx < limit {
        let b = unsafe { *bytes.get_unchecked(*b_idx) };
        if b == b' ' {
            *b_idx += 1;
            *char_idx += 1;
        } else if b < 0x80 {
            if (0x09..=0x0D).contains(&b) {
                if b == b'\n' || b == b'\r' {
                    saw_newline = true;
                }
                *b_idx += 1;
                *char_idx += 1;
            } else {
                break;
            }
        } else {
            let (cp, nb) = decode_utf8(bytes, *b_idx);
            if is_ws_cp(cp) {
                if is_newline_cp(cp) {
                    saw_newline = true;
                }
                *b_idx = nb;
                *char_idx += 1;
            } else {
                break;
            }
        }
    }
    saw_newline
}

/// Advance past whitespace, bidi/BOM format controls, and isolated joiners in `u2`/`katana_v020` modes.
#[inline(always)]
pub(super) fn skip_ws_u2(
    bytes: &[u8],
    b_idx: &mut usize,
    char_idx: &mut u32,
    limit: usize,
) -> bool {
    let mut saw_newline = false;
    while *b_idx < limit {
        let b = unsafe { *bytes.get_unchecked(*b_idx) };
        if b == b' ' {
            *b_idx += 1;
            *char_idx += 1;
        } else if b < 0x80 {
            if (0x09..=0x0D).contains(&b) {
                if b == b'\n' || b == b'\r' {
                    saw_newline = true;
                }
                *b_idx += 1;
                *char_idx += 1;
            } else {
                break;
            }
        } else {
            let (cp, nb) = decode_utf8(bytes, *b_idx);
            if is_ws_cp(cp) {
                if is_newline_cp(cp) {
                    saw_newline = true;
                }
                *b_idx = nb;
                *char_idx += 1;
            } else if is_bidi_or_bom_cf(cp) || is_joiner_cp(cp) {
                *b_idx = nb;
                *char_idx += 1;
            } else {
                break;
            }
        }
    }
    saw_newline
}

/// True for single-byte ASCII punctuation with no trailing combining mark (`< 0xCC` excludes `>= U+0300`).
#[inline(always)]
pub(super) fn is_fast_ascii_punct(bytes: &[u8], tok_b_start: usize, limit: usize) -> bool {
    let b0 = unsafe { *bytes.get_unchecked(tok_b_start) };
    b0 < 0x80
        && !b0.is_ascii_alphanumeric()
        && (tok_b_start + 1 >= limit || bytes[tok_b_start + 1] < 0xCC)
}

#[inline(always)]
fn can_start_fast_word(bytes: &[u8], tok_b_start: usize, limit: usize) -> bool {
    let b0 = unsafe { *bytes.get_unchecked(tok_b_start) };
    b0.is_ascii_alphanumeric()
        || ((b0 == 0xD0 || b0 == 0xD1) && tok_b_start + 1 < limit && {
            let b1 = unsafe { *bytes.get_unchecked(tok_b_start + 1) };
            let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            (0x0410..=0x044F).contains(&cp)
        })
}

pub(super) struct FastWordScan {
    pub end_b: usize,
    pub end_c: u32,
    pub raw_len: usize,
    pub num_units: usize,
    pub mark_sig: u32,
    pub h64_final: u64,
    pub ortho12: u16,
    pub script_major: u8,
}

/// Inline single-pass ASCII + Plain-Cyrillic (`U+0410..=U+044F`) word fast path.
/// Handles >98% of RU/EN/Romance words (including `Ll -> ' -> Lu/Lt` splits) without table lookups.
#[inline(always)]
pub(super) fn scan_fast_word<const IS_V020: bool>(
    bytes: &[u8],
    tok_b_start: usize,
    tok_c_start: u32,
    limit: usize,
    preceded_by_nl_or_colon: bool,
    scratch: &mut TokenizerScratch,
) -> Option<FastWordScan> {
    if !can_start_fast_word(bytes, tok_b_start, limit) {
        return None;
    }

    let max_units = if IS_V020 { 128 } else { 380 };
    let mut h64 = FNV64_OFFSET;
    let mut raw_len = 0usize;
    let mut num_units = 0usize;
    scratch.u2.offs[0] = 0;
    let mut mark_sig = 0u32;

    let mut n_cyr_plain = 0u32;
    let mut n_lat_ascii = 0u32;
    let mut n_ascii_digit = 0u32;
    let mut n_upper = 0u32;
    let mut n_lower = 0u32;
    let mut first_alpha_seen = false;
    let mut first_alpha_upper = false;
    let mut upper_after_non_conn = false;

    let mut end_b = tok_b_start;
    let mut end_c = tok_c_start;
    let mut overflowed = false;

    while end_b < limit {
        let b = unsafe { *bytes.get_unchecked(end_b) };
        if b < 0x80 {
            let lb = if b.is_ascii_lowercase() {
                n_lat_ascii += 1;
                n_lower += 1;
                first_alpha_seen = true;
                b
            } else if b.is_ascii_uppercase() {
                n_lat_ascii += 1;
                n_upper += 1;
                if !first_alpha_seen {
                    first_alpha_seen = true;
                    first_alpha_upper = true;
                } else {
                    upper_after_non_conn = true;
                }
                b + 32
            } else if b.is_ascii_digit() {
                n_ascii_digit += 1;
                b
            } else {
                break;
            };
            if !IS_V020 {
                h64 = (h64 ^ (lb as u64)).wrapping_mul(FNV64_PRIME);
            }
            if raw_len < 380 && num_units < max_units {
                if IS_V020 {
                    scratch.u2.low_cps[num_units] = lb as u32;
                }
                scratch.u2.raw[raw_len] = lb;
                raw_len += 1;
                num_units += 1;
                scratch.u2.offs[num_units] = raw_len as u16;
            } else {
                overflowed = true;
                break;
            }
            end_b += 1;
            end_c += 1;
        } else if (b == 0xD0 || b == 0xD1) && end_b + 1 < limit {
            let b1 = unsafe { *bytes.get_unchecked(end_b + 1) };
            let cp = (((b & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
            if !(0x0410..=0x044F).contains(&cp) {
                break;
            }
            n_cyr_plain += 1;
            let low_cp = if cp <= 0x042F {
                n_upper += 1;
                if !first_alpha_seen {
                    first_alpha_seen = true;
                    first_alpha_upper = true;
                } else {
                    upper_after_non_conn = true;
                }
                cp + 0x20
            } else {
                n_lower += 1;
                first_alpha_seen = true;
                cp
            };
            let lb0 = (0xC0 | (low_cp >> 6)) as u8;
            let lb1 = (0x80 | (low_cp & 0x3F)) as u8;
            if !IS_V020 {
                h64 = (h64 ^ (lb0 as u64)).wrapping_mul(FNV64_PRIME);
                h64 = (h64 ^ (lb1 as u64)).wrapping_mul(FNV64_PRIME);
            }
            if raw_len + 2 <= 380 && num_units < max_units {
                if IS_V020 {
                    scratch.u2.low_cps[num_units] = low_cp;
                }
                if low_cp == 0x0439 {
                    // Russian 'й' (0x0439) -> canonical NFD base 'и' (0xD0 0xB8) + mark 218
                    scratch.u2.raw[raw_len] = 0xD0;
                    scratch.u2.raw[raw_len + 1] = 0xB8;
                    if IS_V020 {
                        mix_mark_pos_v020(&mut mark_sig, 218, num_units);
                    } else {
                        mix_mark_u2(&mut mark_sig, 218);
                    }
                } else {
                    scratch.u2.raw[raw_len] = lb0;
                    scratch.u2.raw[raw_len + 1] = lb1;
                }
                raw_len += 2;
                num_units += 1;
                scratch.u2.offs[num_units] = raw_len as u16;
            } else {
                overflowed = true;
                break;
            }
            end_b += 2;
            end_c += 1;
        } else {
            break;
        }
    }

    let fast_ok = !overflowed
        && num_units > 0
        && if end_b >= limit {
            true
        } else {
            let nb0 = bytes[end_b];
            if nb0 < 0x80 {
                if nb0 != b'-'
                    && nb0 != b'\''
                    && !(nb0 == b'.'
                        && bytes[end_b - 1].is_ascii_digit()
                        && end_b + 1 < limit
                        && bytes[end_b + 1].is_ascii_digit())
                {
                    true
                } else if nb0 == b'\'' && n_lower > 0 && n_upper == 0 && end_b + 1 < limit {
                    // Pure-lowercase -> ASCII apostrophe -> Uppercase/Titlecase (`l'Espagne`, `d'Israël`, `l'ONU`)
                    let b_after = bytes[end_b + 1];
                    b_after.is_ascii_uppercase()
                        || (b_after >= 0x80 && is_upper_or_lt_u2(decode_utf8(bytes, end_b + 1).0))
                } else {
                    false
                }
            } else {
                false
            }
        };

    if !fast_ok {
        return None;
    }

    let total_alpha = n_cyr_plain + n_lat_ascii;
    let (script_major, script_sub): (u16, u16) = if total_alpha == 0 {
        (3, 0)
    } else if n_ascii_digit > 0 {
        (4, 0)
    } else if n_cyr_plain == total_alpha {
        (1, 0)
    } else if n_lat_ascii == total_alpha {
        (2, 0)
    } else {
        (4, 1)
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
    let len_ge5 = if (end_c - tok_c_start) >= 5 {
        1u16
    } else {
        0u16
    };
    let ortho12 = casing
        | (script_major << 3)
        | (script_sub << 6)
        | (len_ge5 << 10)
        | ((preceded_by_nl_or_colon as u16) << 11);

    Some(FastWordScan {
        end_b,
        end_c,
        raw_len,
        num_units,
        mark_sig,
        h64_final: if IS_V020 { 0 } else { finalize_fnv64(h64) },
        ortho12,
        script_major: script_major as u8,
    })
}

pub(super) struct S3TokenSpan {
    pub end_b: usize,
    pub end_c: u32,
    pub has_internal_conn: bool,
    pub is_punct: bool,
    pub is_colon: bool,
}

#[inline]
fn consume_trailing_marks(bytes: &[u8], limit: usize, end_b: &mut usize, end_c: &mut u32) {
    while *end_b < limit {
        let (cp_m, nb_m) = decode_utf8(bytes, *end_b);
        let (_, comb_m, _, _, _, _) = s3_cp_props(cp_m);
        if comb_m {
            *end_b = nb_m;
            *end_c += 1;
        } else {
            break;
        }
    }
}

/// Exact multilingual `S3_universal_grapheme` token boundary scanner.
#[inline]
pub(super) fn scan_s3_token_bounds(
    bytes: &[u8],
    tok_b_start: usize,
    tok_c_start: u32,
    limit: usize,
) -> S3TokenSpan {
    let (cp0, mut end_b) = decode_utf8(bytes, tok_b_start);
    let mut end_c = tok_c_start + 1;
    let (wb0, _, _, lo0, up0, sc0) = s3_cp_props(cp0);

    // Non-word base (punctuation, symbols, standalone marks, U+3007 / radicals)
    if !wb0 {
        consume_trailing_marks(bytes, limit, &mut end_b, &mut end_c);
        return S3TokenSpan {
            end_b,
            end_c,
            has_internal_conn: false,
            is_punct: !is_cjk_hanzi_cp(cp0),
            is_colon: cp0 == 0x3A,
        };
    }

    // Atomic script cluster (CJK Han, Hangul, Thai/Lao/Myanmar/Khmer): 1 base + trailing Mn/Mc/Me
    if is_s3_atomic_sc(sc0) {
        consume_trailing_marks(bytes, limit, &mut end_b, &mut end_c);
        return S3TokenSpan {
            end_b,
            end_c,
            has_internal_conn: false,
            is_punct: false,
            is_colon: false,
        };
    }

    // Contiguous word run (respecting East/SE-Asian script boundaries, marks, ZWNJ/ZWJ, bidi)
    let mut cur_sc = sc0;
    let mut prev_is_mn = false;
    let mut seg_has_lower = lo0;
    let mut seg_has_upper = up0;

    while end_b < limit {
        let (cp_n, nb_n) = decode_utf8(bytes, end_b);
        let (wb_n, comb_n, mn_n, lo_n, up_n, sc_n) = s3_cp_props(cp_n);
        if comb_n {
            prev_is_mn = mn_n;
            end_b = nb_n;
            end_c += 1;
            continue;
        }
        if is_joiner_cp(cp_n) {
            if nb_n < limit {
                let (cp_a, _) = decode_utf8(bytes, nb_n);
                let (wb_a, comb_a, _, _, _, sc_a) = s3_cp_props(cp_a);
                if comb_a || (wb_a && !is_s3_atomic_sc(sc_a) && compatible_s3_script(cur_sc, sc_a))
                {
                    prev_is_mn = false;
                    end_b = nb_n;
                    end_c += 1;
                    continue;
                }
            }
            if prev_is_mn {
                prev_is_mn = false;
                end_b = nb_n;
                end_c += 1;
                continue;
            }
            break;
        }
        if is_bidi_or_bom_cf(cp_n) {
            if nb_n < limit {
                let (cp_a, _) = decode_utf8(bytes, nb_n);
                let (wb_a, comb_a, _, _, _, sc_a) = s3_cp_props(cp_a);
                if comb_a || (wb_a && !is_s3_atomic_sc(sc_a) && compatible_s3_script(cur_sc, sc_a))
                {
                    end_b = nb_n;
                    end_c += 1;
                    continue;
                }
            }
            break;
        }
        if !wb_n || is_s3_atomic_sc(sc_n) || !compatible_s3_script(cur_sc, sc_n) {
            break;
        }
        if sc_n != SC_KANA_PROL {
            cur_sc = sc_n;
        }
        if lo_n {
            seg_has_lower = true;
        } else if up_n {
            seg_has_upper = true;
        }
        prev_is_mn = false;
        end_b = nb_n;
        end_c += 1;
    }

    // Internal connectors (hyphen, apostrophe with Ll'Lu & n_base==1 rules, decimal dot)
    let mut has_internal_conn = false;
    while end_b < limit {
        let (conn_cp, after_conn_b) = decode_utf8(bytes, end_b);
        if conn_cp == 0x2D || conn_cp == 0x2011 {
            if after_conn_b < limit {
                let (cp_n, nb2) = decode_utf8(bytes, after_conn_b);
                let (wb_n, _, _, lo_n, up_n, sc_n) = s3_cp_props(cp_n);
                if wb_n && !is_s3_atomic_sc(sc_n) && compatible_s3_script(cur_sc, sc_n) {
                    has_internal_conn = true;
                    if lo_n {
                        seg_has_lower = true;
                    } else if up_n {
                        seg_has_upper = true;
                    }
                    end_b = nb2;
                    end_c += 2;
                    while end_b < limit {
                        let (cp_m, nb_m) = decode_utf8(bytes, end_b);
                        let (wb_m, comb_m, _, lo_m, up_m, sc_m) = s3_cp_props(cp_m);
                        if comb_m {
                            end_b = nb_m;
                            end_c += 1;
                            continue;
                        }
                        if wb_m && !is_s3_atomic_sc(sc_m) && compatible_s3_script(cur_sc, sc_m) {
                            if lo_m {
                                seg_has_lower = true;
                            } else if up_m {
                                seg_has_upper = true;
                            }
                            end_b = nb_m;
                            end_c += 1;
                            continue;
                        }
                        break;
                    }
                    continue;
                }
            }
            break;
        }

        if matches!(conn_cp, 0x27 | 0x2019 | 0x02BC) {
            if after_conn_b < limit {
                let (cp_n, nb2) = decode_utf8(bytes, after_conn_b);
                let (_, _, _, lo_n, up_n, sc_n) = s3_cp_props(cp_n);
                if seg_has_lower && !seg_has_upper && up_n {
                    break;
                }
                if is_alpha_u2(cp_n) && !is_s3_atomic_sc(sc_n) && compatible_s3_script(cur_sc, sc_n)
                {
                    let mut jb = nb2;
                    let mut jc = end_c + 2;
                    let mut n_base = 1usize;
                    let mut post_has_lower = lo_n;
                    let mut post_has_upper = up_n;
                    while jb < limit {
                        let (cp_m, nb_m) = decode_utf8(bytes, jb);
                        let (wb_m, comb_m, _, lo_m, up_m, sc_m) = s3_cp_props(cp_m);
                        if comb_m {
                            jb = nb_m;
                            jc += 1;
                            continue;
                        }
                        if wb_m && !is_s3_atomic_sc(sc_m) && compatible_s3_script(cur_sc, sc_m) {
                            n_base += 1;
                            if lo_m {
                                post_has_lower = true;
                            } else if up_m {
                                post_has_upper = true;
                            }
                            jb = nb_m;
                            jc += 1;
                            continue;
                        }
                        break;
                    }
                    if n_base == 1 {
                        break;
                    }
                    has_internal_conn = true;
                    if post_has_lower {
                        seg_has_lower = true;
                    }
                    if post_has_upper {
                        seg_has_upper = true;
                    }
                    end_b = jb;
                    end_c = jc;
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
            end_b = after_conn_b + 1;
            end_c += 2;
            while end_b < limit {
                let (cp_m, nb_m) = decode_utf8(bytes, end_b);
                let (wb_m, comb_m, _, lo_m, up_m, sc_m) = s3_cp_props(cp_m);
                if comb_m || (wb_m && !is_s3_atomic_sc(sc_m) && compatible_s3_script(cur_sc, sc_m))
                {
                    if lo_m {
                        seg_has_lower = true;
                    } else if up_m {
                        seg_has_upper = true;
                    }
                    end_b = nb_m;
                    end_c += 1;
                } else {
                    break;
                }
            }
            continue;
        }
        break;
    }

    S3TokenSpan {
        end_b,
        end_c,
        has_internal_conn,
        is_punct: false,
        is_colon: false,
    }
}
