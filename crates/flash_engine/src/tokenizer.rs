//! Streaming UTF-8 tokenizer, 12-bit orthography, 12-slot char n-grams,
//! and O(1) PtrHash MPHF + `u32` fingerprint lookup.
//!
//! Operates in a fixed ring buffer (`MAX_WINDOW_TOKENS = 256`) inside `ThreadWorkspace`.

use crate::unicode_tables::{
    ALPHA_RANGES_HI, FLAG_ALPHA, FLAG_LOWER, FLAG_UPPER, LOWER_RANGES_HI, LUT_0530, TO_LOWER_HI,
    UPPER_RANGES_HI,
};

pub const NGRAM_MODULO: u32 = 32767;
pub const NGRAM_VOCAB_SIZE: usize = 32768;
pub const ORTHO_VOCAB_SIZE: usize = 4096;
pub const NUM_NGRAMS: usize = 12;
pub const MAX_WINDOW_TOKENS: usize = 256;

const FNV32_OFFSET: u32 = 0x811C_9DC5;
const FNV32_PRIME: u32 = 0x0100_0193;

const FNV64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01B3;
const GOLDEN64: u64 = 0x9E37_79B9_7F4A_7C15;

/// Fixed 40-byte token record stored in the streaming L1 ring buffer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TokFeat {
    pub char_start: u32,
    pub char_end: u32,
    pub lex_slot: u32,
    pub ortho_id: u16,
    pub in_vocab: u8,
    pub _pad: u8,
    pub ngrams: [u16; NUM_NGRAMS],
}

/// Zero-copy PtrHash MPHF view over `.fln` mmap slices.
#[derive(Copy, Clone)]
pub struct PtrHashView<'a> {
    pub num_buckets: usize,
    pub bucket_shift: u32,
    pub bucket_mask: usize,
    pub num_slots: u64,
    pub pilots: &'a [u16],
    pub slot_fps_i32: &'a [i32],
}

impl<'a> PtrHashView<'a> {
    pub fn new(
        num_buckets: usize,
        num_slots: usize,
        pilots: &'a [u16],
        slot_fps_i32: &'a [i32],
    ) -> Result<Self, String> {
        if !num_buckets.is_power_of_two() || num_buckets == 0 {
            return Err(format!(
                "mphf_buckets must be power of two, got {num_buckets}"
            ));
        }
        if pilots.len() < num_buckets {
            return Err(format!(
                "mphf_pilots len {} < num_buckets {}",
                pilots.len(),
                num_buckets
            ));
        }
        if slot_fps_i32.len() < num_slots {
            return Err(format!(
                "lex_fp len {} < num_slots {}",
                slot_fps_i32.len(),
                num_slots
            ));
        }
        let log2_b = num_buckets.trailing_zeros();
        let bucket_shift = 64 - log2_b;
        Ok(Self {
            num_buckets,
            bucket_shift,
            bucket_mask: num_buckets - 1,
            num_slots: num_slots as u64,
            pilots,
            slot_fps_i32,
        })
    }

    /// O(1) branchless PtrHash lookup with 32-bit fingerprint verification.
    #[inline(always)]
    pub fn lookup_hash(&self, h64: u64) -> (u32, bool) {
        let b = ((h64 >> self.bucket_shift) as usize) & self.bucket_mask;
        let p = unsafe { *self.pilots.get_unchecked(b) } as u64;
        let mix_const = (p.wrapping_add(1)).wrapping_mul(GOLDEN64);
        let mixed = (h64 ^ mix_const) & 0xFFFF_FFFF;
        let slot = ((mixed.wrapping_mul(self.num_slots)) >> 32) as usize;
        let fp = ((h64 >> 18) as u32) | 1;
        let stored_fp = (unsafe { *self.slot_fps_i32.get_unchecked(slot) }) as u32;
        let hit = stored_fp == fp;
        (if hit { slot as u32 } else { 0 }, hit)
    }
}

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
pub fn is_ws_cp(cp: u32) -> bool {
    if cp <= 0x20 {
        return cp == 0x20 || (0x09..=0x0D).contains(&cp);
    }
    if cp < 0x1680 {
        return cp == 0x85 || cp == 0xA0;
    }
    if (0x2000..=0x200A).contains(&cp) {
        return true;
    }
    matches!(cp, 0x1680 | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
}

#[inline(always)]
pub fn is_newline_cp(cp: u32) -> bool {
    matches!(cp, 0x0A | 0x0D | 0x85 | 0x2028 | 0x2029)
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
fn decode_utf8(bytes: &[u8], idx: usize) -> (u32, usize) {
    let b0 = unsafe { *bytes.get_unchecked(idx) };
    if b0 < 0x80 {
        return (b0 as u32, idx + 1);
    }
    if b0 < 0xE0 {
        let b1 = unsafe { *bytes.get_unchecked(idx + 1) };
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        return (cp, idx + 2);
    }
    if b0 < 0xF0 {
        let b1 = unsafe { *bytes.get_unchecked(idx + 1) };
        let b2 = unsafe { *bytes.get_unchecked(idx + 2) };
        let cp = (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        return (cp, idx + 3);
    }
    let b1 = unsafe { *bytes.get_unchecked(idx + 1) };
    let b2 = unsafe { *bytes.get_unchecked(idx + 2) };
    let b3 = unsafe { *bytes.get_unchecked(idx + 3) };
    let cp = (((b0 & 0x07) as u32) << 18)
        | (((b1 & 0x3F) as u32) << 12)
        | (((b2 & 0x3F) as u32) << 6)
        | ((b3 & 0x3F) as u32);
    (cp, idx + 4)
}

#[inline(always)]
fn encode_utf8_cp(cp: u32, out: &mut [u8; 4]) -> usize {
    if cp < 0x80 {
        out[0] = cp as u8;
        1
    } else if cp < 0x800 {
        out[0] = (0xC0 | (cp >> 6)) as u8;
        out[1] = (0x80 | (cp & 0x3F)) as u8;
        2
    } else if cp < 0x10000 {
        out[0] = (0xE0 | (cp >> 12)) as u8;
        out[1] = (0x80 | ((cp >> 6) & 0x3F)) as u8;
        out[2] = (0x80 | (cp & 0x3F)) as u8;
        3
    } else {
        out[0] = (0xF0 | (cp >> 18)) as u8;
        out[1] = (0x80 | ((cp >> 12) & 0x3F)) as u8;
        out[2] = (0x80 | ((cp >> 6) & 0x3F)) as u8;
        out[3] = (0x80 | (cp & 0x3F)) as u8;
        4
    }
}

#[inline(always)]
pub fn hash_key64_utf8(data: &[u8]) -> u64 {
    let mut h = FNV64_OFFSET;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(FNV64_PRIME);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline(always)]
fn finalize_fnv64(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline(always)]
pub fn fnv1a_ngram32(tag: u8, data: &[u8]) -> u16 {
    let mut h = (FNV32_OFFSET ^ (tag as u32)).wrapping_mul(FNV32_PRIME);
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(FNV32_PRIME);
    }
    ((h % NGRAM_MODULO) + 1) as u16
}

/// Fixed-capacity L1 token scratch buffer (zero heap allocations, `1,544 bytes` inside `ThreadWorkspace`).
pub struct TokenizerScratch {
    pub low_bytes: [u8; 512],
    pub low_len: usize,
    pub char_offs: [u16; 257],
    pub num_low_chars: usize,
}

impl Default for TokenizerScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenizerScratch {
    pub const fn new() -> Self {
        Self {
            low_bytes: [0u8; 512],
            low_len: 0,
            char_offs: [0u16; 257],
            num_low_chars: 0,
        }
    }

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
    fn compute_ngrams12(&self, full_tok_bytes_if_huge: Option<&[u8]>) -> [u16; NUM_NGRAMS] {
        // Fallback for pathological >255-char token (e.g. base64 blob)
        if let Some(huge_tok) = full_tok_bytes_if_huge {
            let low_str: String = core::str::from_utf8(huge_tok)
                .unwrap_or("")
                .chars()
                .flat_map(|c| c.to_lowercase())
                .collect();
            return compute_ngrams12_slow(&low_str);
        }

        let m = self.num_low_chars;
        if m == 0 {
            return [0u16; NUM_NGRAMS];
        }
        let raw = &self.low_bytes[..self.low_len];
        let offs = &self.char_offs;
        if m < 2 {
            let g_tok = fnv1a_ngram32(7, raw);
            return [0, 0, 0, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
        }
        let g0 = fnv1a_ngram32(1, &raw[offs[0] as usize..offs[2] as usize]);
        let g2 = fnv1a_ngram32(3, &raw[offs[m - 2] as usize..offs[m] as usize]);
        if m < 3 {
            let g_tok = fnv1a_ngram32(7, raw);
            return [g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
        }
        let g1 = fnv1a_ngram32(2, &raw[offs[0] as usize..offs[3] as usize]);
        let g3 = fnv1a_ngram32(4, &raw[offs[m - 3] as usize..offs[m] as usize]);
        let g4 = if m >= 4 {
            fnv1a_ngram32(5, &raw[offs[m - 4] as usize..offs[m] as usize])
        } else {
            0
        };

        let mut out = [g0, g1, g2, g3, g4, 0, 0, 0, 0, 0, 0, 0];
        let n_tri = m - 2;
        if n_tri <= 7 {
            for j in 0..n_tri {
                out[5 + j] = fnv1a_ngram32(6, &raw[offs[j] as usize..offs[j + 3] as usize]);
            }
        } else {
            let span = n_tri - 1;
            for j in 0..7 {
                let k = (j * span) / 6;
                out[5 + j] = fnv1a_ngram32(6, &raw[offs[k] as usize..offs[k + 3] as usize]);
            }
        }
        out
    }
}

fn compute_ngrams12_slow(low: &str) -> [u16; NUM_NGRAMS] {
    let raw = low.as_bytes();
    let mut offs: Vec<usize> = low.char_indices().map(|(b, _)| b).collect();
    offs.push(raw.len());
    let m = offs.len() - 1;
    if m == 0 {
        return [0u16; NUM_NGRAMS];
    }
    if m < 2 {
        let g_tok = fnv1a_ngram32(7, raw);
        return [0, 0, 0, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
    }
    let g0 = fnv1a_ngram32(1, &raw[offs[0]..offs[2]]);
    let g2 = fnv1a_ngram32(3, &raw[offs[m - 2]..offs[m]]);
    if m < 3 {
        let g_tok = fnv1a_ngram32(7, raw);
        return [g0, 0, g2, 0, 0, g_tok, 0, 0, 0, 0, 0, 0];
    }
    let g1 = fnv1a_ngram32(2, &raw[offs[0]..offs[3]]);
    let g3 = fnv1a_ngram32(4, &raw[offs[m - 3]..offs[m]]);
    let g4 = if m >= 4 {
        fnv1a_ngram32(5, &raw[offs[m - 4]..offs[m]])
    } else {
        0
    };
    let mut out = [g0, g1, g2, g3, g4, 0, 0, 0, 0, 0, 0, 0];
    let n_tri = m - 2;
    if n_tri <= 7 {
        for j in 0..n_tri {
            out[5 + j] = fnv1a_ngram32(6, &raw[offs[j]..offs[j + 3]]);
        }
    } else {
        let span = n_tri - 1;
        for j in 0..7 {
            let k = (j * span) / 6;
            out[5 + j] = fnv1a_ngram32(6, &raw[offs[k]..offs[k + 3]]);
        }
    }
    out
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

/// Mutable streaming cursor over UTF-8 bytes `[0..limit)`.
#[derive(Copy, Clone, Debug)]
pub struct StreamCursor {
    pub b_idx: usize,
    pub limit: usize,
    pub char_idx: u32,
    pub prev_was_colon: bool,
    pub at_doc_start: bool,
}

impl StreamCursor {
    pub fn new(text: &str) -> Self {
        Self {
            b_idx: 0,
            limit: text.len(),
            char_idx: 0,
            prev_was_colon: false,
            at_doc_start: true,
        }
    }

    pub fn from_slice(full_text: &str, slice_start: usize, limit: usize, char_base: u32) -> Self {
        let (at_doc_start, prev_was_colon) = if slice_start == 0 {
            (true, false)
        } else {
            inspect_preceding_context(full_text, slice_start)
        };
        Self {
            b_idx: slice_start,
            limit,
            char_idx: char_base,
            prev_was_colon,
            at_doc_start,
        }
    }

    /// Scan up to `count` tokens into `out[0..count]`, returning actual number of tokens written.
    pub fn next_tokens(
        &mut self,
        full_text: &str,
        mphf: Option<&PtrHashView<'_>>,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
    ) -> usize {
        let bytes = full_text.as_bytes();
        let limit = self.limit;
        let max_out = out.len();
        let mut emitted = 0usize;

        while emitted < max_out && self.b_idx < limit {
            let mut saw_newline = false;
            while self.b_idx < limit {
                let b = unsafe { *bytes.get_unchecked(self.b_idx) };
                if b == b' ' {
                    self.b_idx += 1;
                    self.char_idx += 1;
                } else if b < 0x80 {
                    if (0x09..=0x0D).contains(&b) {
                        if b == b'\n' || b == b'\r' {
                            saw_newline = true;
                        }
                        self.b_idx += 1;
                        self.char_idx += 1;
                    } else {
                        break;
                    }
                } else {
                    let (cp, nb) = decode_utf8(bytes, self.b_idx);
                    if is_ws_cp(cp) {
                        if is_newline_cp(cp) {
                            saw_newline = true;
                        }
                        self.b_idx = nb;
                        self.char_idx += 1;
                    } else {
                        break;
                    }
                }
            }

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

            if !is_word_base_cp(first_cp, first_flags) {
                let tok_c_end = tok_c_start + 1;
                scratch.reset();
                let mut h64 = FNV64_OFFSET;
                scratch.push_cp(first_cp, first_low, &mut h64);
                let h64_final = finalize_fnv64(h64);
                let ngrams = scratch.compute_ngrams12(None);
                let psub = punct_subclass_cp(first_cp);
                let ortho_id = (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
                let (lex_slot, in_vocab) = if let Some(m) = mphf {
                    let (s, hit) = m.lookup_hash(h64_final);
                    (s, hit as u8)
                } else {
                    ((h64_final as u32), 0)
                };

                out[emitted] = TokFeat {
                    char_start: tok_c_start,
                    char_end: tok_c_end,
                    lex_slot,
                    ortho_id,
                    in_vocab,
                    _pad: 0,
                    ngrams,
                };
                emitted += 1;
                self.prev_was_colon = first_cp == (b':' as u32);
                self.b_idx = next_b;
                self.char_idx = tok_c_end;
                continue;
            }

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
                    // Fast inline 2-byte UTF-8 Cyrillic block U+0400..=U+04FF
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

            // Check internal hyphen, lexical apostrophe, or digit.digit decimal
            let maybe_conn = if end_b < limit {
                let nb0 = bytes[end_b];
                nb0 == b'-'
                    || nb0 == b'\''
                    || (nb0 == b'.' && bytes[end_b - 1].is_ascii_digit())
                    || nb0 == 0xE2 // U+2011 / U+2019
                    || nb0 == 0xCA // U+02BC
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
                let ngrams = scratch.compute_ngrams12(huge);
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
                let (lex_slot, in_vocab) = if let Some(m) = mphf {
                    let (s, hit) = m.lookup_hash(h64_final);
                    (s, hit as u8)
                } else {
                    ((h64_final as u32), 0)
                };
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
                self.prev_was_colon = false;
                self.b_idx = end_b;
                self.char_idx = end_c;
                continue;
            }

            // Slow path (<2% of tokens): internal '-', '\'', or 'digit.digit'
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
                            let (next_end_b, next_end_c) =
                                advance_word_cont(bytes, limit, nb2, end_c + 2);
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
                    let (nb_end, nc_end) =
                        advance_word_cont(bytes, limit, after_conn_b + 1, end_c + 2);
                    end_b = nb_end;
                    end_c = nc_end;
                    continue;
                }
                break;
            }

            let tok_char_len = end_c - tok_c_start;
            let (h64_final, ngrams, ortho_id) = extract_word_slow(
                &bytes[tok_b_start..end_b],
                tok_char_len,
                has_internal_conn,
                preceded_by_nl_or_colon,
                scratch,
            );
            let (lex_slot, in_vocab) = if let Some(m) = mphf {
                let (s, hit) = m.lookup_hash(h64_final);
                (s, hit as u8)
            } else {
                ((h64_final as u32), 0)
            };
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
            self.prev_was_colon = false;
            self.b_idx = end_b;
            self.char_idx = end_c;
        }

        emitted
    }
}

fn extract_word_slow(
    tok_bytes: &[u8],
    tok_char_len: u32,
    has_internal_conn: bool,
    preceded_by_nl_or_colon: bool,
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
    let ngrams = scratch.compute_ngrams12(huge);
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

fn inspect_preceding_context(full_text: &str, slice_start: usize) -> (bool, bool) {
    let prefix = &full_text[..slice_start];
    for (_, ch) in prefix.char_indices().rev() {
        let cp = ch as u32;
        if is_ws_cp(cp) {
            if is_newline_cp(cp) {
                return (true, false);
            }
        } else {
            return (false, cp == (b':' as u32));
        }
    }
    (true, false)
}

/// Fast SIMD-friendly UTF-8 Unicode scalar count (`(byte & 0xC0) != 0x80`).
#[inline]
pub fn count_utf8_chars(bytes: &[u8]) -> u32 {
    let mut count: u32 = 0;
    let (chunks, rem) = bytes.as_chunks::<64>();
    for blk in chunks {
        let mut local = 0u32;
        for &b in blk {
            local += ((b as i8) >= -64) as u32;
        }
        count = count.wrapping_add(local);
    }
    for &b in rem {
        count += ((b as i8) >= -64) as u32;
    }
    count
}

/// Partition `text` into up to `num_parts` byte ranges aligned on newline or ASCII whitespace.
pub fn split_long_text_ranges(text: &str, num_parts: usize) -> Vec<(usize, usize, u32)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len == 0 || num_parts <= 1 {
        return vec![(0, len, 0)];
    }

    let mut boundaries = Vec::with_capacity(num_parts + 1);
    boundaries.push(0usize);
    let mut prev = 0usize;
    for p in 1..num_parts {
        let target = (p * len) / num_parts;
        if target <= prev {
            continue;
        }
        // Prefer splitting right after '\n' within 4 KB so `saw_newline` is natural
        let nl_limit = (target + 4096).min(len);
        let mut split = target;
        let mut found_nl = false;
        while split < nl_limit {
            if bytes[split] == b'\n' {
                split += 1;
                found_nl = true;
                break;
            }
            split += 1;
        }
        if !found_nl {
            split = target;
            while split < len && !matches!(bytes[split], b' ' | b'\n' | b'\t' | b'\r') {
                split += 1;
            }
        }
        if split > prev && split < len {
            boundaries.push(split);
            prev = split;
        }
    }
    boundaries.push(len);

    let mut out = Vec::with_capacity(boundaries.len() - 1);
    let mut char_acc = 0u32;
    for w in boundaries.windows(2) {
        let s = w[0];
        let e = w[1];
        out.push((s, e, char_acc));
        if e < len {
            char_acc = char_acc.wrapping_add(count_utf8_chars(&bytes[s..e]));
        }
    }
    out
}
