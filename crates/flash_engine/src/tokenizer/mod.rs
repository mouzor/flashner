//! Streaming UTF-8 tokenizer (`katana_v020`, `u2`, and `v1`), 12-bit orthography,
//! 12-slot sub-token n-grams, and O(1) PtrHash MPHF + `u32` fingerprint lookup.
//!
//! - `katana_v020` mode: `S3_universal_grapheme` + signed 12-gram count-sketch + Katana root-affix lookup.
//! - `u2` mode (`u2_aux == Some(...)`): `S3_universal_grapheme` (with an inline ASCII/Cyrillic
//!   fast path and Romance `Ll -> ' -> Lu/Lt` rule) + `U2-Stem v2` + universal `ortho12`.
//! - `v1` mode (`u2_aux == None`): FlashNER v0.1.0 `S0` + raw UTF-8 n-grams + 3-script `ortho12`.

mod fast_paths;
mod katana_v020;
mod legacy;

use crate::u2_stem::{is_bidi_or_bom_cf, is_joiner_cp, U2AuxView, U2Scratch};

pub const NGRAM_MODULO: u32 = 32767;
pub const NGRAM_VOCAB_SIZE: usize = 32768;
pub const ORTHO_VOCAB_SIZE: usize = 4096;
pub const NUM_NGRAMS: usize = 12;
pub const MAX_WINDOW_TOKENS: usize = 192;

pub(super) const FNV32_OFFSET: u32 = 0x811C_9DC5;
pub(super) const FNV32_PRIME: u32 = 0x0100_0193;

pub(super) const FNV64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
pub(super) const FNV64_PRIME: u64 = 0x0000_0100_0000_01B3;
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
pub(super) fn decode_utf8(bytes: &[u8], idx: usize) -> (u32, usize) {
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
pub fn hash_key64_utf8(data: &[u8]) -> u64 {
    let mut h = FNV64_OFFSET;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(FNV64_PRIME);
    }
    finalize_fnv64(h)
}

#[inline(always)]
pub(super) fn finalize_fnv64(mut h: u64) -> u64 {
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

/// Fixed-capacity L1 token scratch buffer (zero heap allocations inside `ThreadWorkspace`).
pub struct TokenizerScratch {
    pub low_bytes: [u8; 512],
    pub low_len: usize,
    pub char_offs: [u16; 257],
    pub num_low_chars: usize,
    pub u2: U2Scratch,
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
            u2: U2Scratch::new(),
        }
    }
}

/// Mutable streaming cursor over UTF-8 bytes `[0..limit)`.
#[derive(Copy, Clone, Debug)]
pub struct StreamCursor {
    pub b_idx: usize,
    pub limit: usize,
    pub char_idx: u32,
    pub prev_was_colon: bool,
    pub at_doc_start: bool,
    pub prev_tok_char_end: Option<u32>,
}

#[inline(always)]
pub(super) fn has_attached_next_token(bytes: &[u8], next_b: usize, limit: usize) -> bool {
    if next_b >= limit {
        return false;
    }
    let b = unsafe { *bytes.get_unchecked(next_b) };
    if b < 0x80 {
        return b != b' ' && !(0x09..=0x0D).contains(&b);
    }
    let (cp, _) = decode_utf8(bytes, next_b);
    !is_ws_cp(cp) && !is_bidi_or_bom_cf(cp) && !is_joiner_cp(cp)
}

#[inline]
fn prev_char_was_attached(full_text: &str, slice_start: usize) -> bool {
    if slice_start == 0 {
        return false;
    }
    if let Some(ch) = full_text[..slice_start].chars().next_back() {
        let cp = ch as u32;
        !is_ws_cp(cp) && !is_bidi_or_bom_cf(cp) && !is_joiner_cp(cp)
    } else {
        false
    }
}

fn inspect_preceding_context(full_text: &str, slice_start: usize, is_u2: bool) -> (bool, bool) {
    let prefix = &full_text[..slice_start];
    for (_, ch) in prefix.char_indices().rev() {
        let cp = ch as u32;
        if is_ws_cp(cp) {
            if is_newline_cp(cp) {
                return (true, false);
            }
        } else if is_u2 && (is_bidi_or_bom_cf(cp) || is_joiner_cp(cp)) {
            continue;
        } else {
            return (false, cp == (b':' as u32));
        }
    }
    (true, false)
}

impl StreamCursor {
    pub fn new(text: &str) -> Self {
        Self {
            b_idx: 0,
            limit: text.len(),
            char_idx: 0,
            prev_was_colon: false,
            at_doc_start: true,
            prev_tok_char_end: None,
        }
    }

    pub fn from_slice(full_text: &str, slice_start: usize, limit: usize, char_base: u32) -> Self {
        Self::from_slice_mode(full_text, slice_start, limit, char_base, false)
    }

    pub fn from_slice_mode(
        full_text: &str,
        slice_start: usize,
        limit: usize,
        char_base: u32,
        is_u2: bool,
    ) -> Self {
        let (at_doc_start, prev_was_colon) = if slice_start == 0 {
            (true, false)
        } else {
            inspect_preceding_context(full_text, slice_start, is_u2)
        };
        let prev_tok_char_end = if is_u2 && prev_char_was_attached(full_text, slice_start) {
            Some(char_base)
        } else {
            None
        };
        Self {
            b_idx: slice_start,
            limit,
            char_idx: char_base,
            prev_was_colon,
            at_doc_start,
            prev_tok_char_end,
        }
    }

    /// Scan up to `out.len()` tokens in legacy `v1` mode (`NGRAM_MODULO = 32767`).
    pub fn next_tokens(
        &mut self,
        full_text: &str,
        mphf: Option<&PtrHashView<'_>>,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
    ) -> usize {
        self.next_tokens_v1(full_text, mphf, NGRAM_MODULO, scratch, out, None)
    }

    /// Scan up to `out.len()` tokens in either `v1` (`u2_aux == None`) or `u2` (`u2_aux == Some(...)`) mode.
    #[allow(clippy::too_many_arguments)]
    pub fn next_tokens_mode(
        &mut self,
        full_text: &str,
        mphf: Option<&PtrHashView<'_>>,
        u2_aux: Option<&U2AuxView<'_>>,
        ngram_modulo: u32,
        scratch: &mut TokenizerScratch,
        out: &mut [TokFeat],
        out_h64: Option<&mut [u64]>,
    ) -> usize {
        match u2_aux {
            Some(aux) => {
                self.next_tokens_u2(full_text, mphf, aux, ngram_modulo, scratch, out, out_h64)
            }
            None => self.next_tokens_v1(full_text, mphf, ngram_modulo, scratch, out, out_h64),
        }
    }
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

/// Partition `text` into up to `num_parts` byte ranges aligned on newline, ASCII whitespace, or CJK sentence stop.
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
            let ws_limit = (target + 4096).min(len);
            while split < ws_limit && !matches!(bytes[split], b' ' | b'\n' | b'\t' | b'\r') {
                // Also accept CJK ideographic full stop '。' (\xE3\x80\x82) for unspaced CJK docs
                if split + 3 <= len
                    && bytes[split] == 0xE3
                    && bytes[split + 1] == 0x80
                    && bytes[split + 2] == 0x82
                {
                    split += 3;
                    break;
                }
                split += 1;
            }
            if split == ws_limit && ws_limit < len {
                while split < len && !matches!(bytes[split], b' ' | b'\n' | b'\t' | b'\r') {
                    if split + 3 <= len
                        && bytes[split] == 0xE3
                        && bytes[split + 1] == 0x80
                        && bytes[split + 2] == 0x82
                    {
                        split += 3;
                        break;
                    }
                    split += 1;
                }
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
