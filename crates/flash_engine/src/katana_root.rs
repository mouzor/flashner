//! Katana root-and-affix primitives: single-pass `F_{2^61-1}` rolling hash, `O(1)` substring
//! hashes, SplitMix64 finalizer, fused `lex_meta: u64` decode, and L1-resident
//! `affix_lut: u64[1024]` 2-choice cuckoo probe. Zero heap allocations; all state lives in fixed
//! stack arrays.

pub const M61: u64 = (1u64 << 61) - 1;
pub const MAX_ROLL_CPS: usize = 128;
pub const AFFIX_LUT_SIZE: usize = 1024;
pub const L_MIN_STEM: usize = 3;
pub const L_MAX_SFX: usize = 5;
pub const FLAG_AGGLUT_CHAIN: u8 = 0x01;
pub const INNER_CHAIN_EXACT_CAP: usize = 48;
pub const INNER_CHAIN_FALLBACK_MOD: u64 = 15;
pub const INNER_CHAIN_OFFSET: usize = 448;

const GOLDEN64: u64 = 0x9E37_79B9_7F4A_7C15;

/// `(a * b) mod (2^61 - 1)`, branch-light (one conditional subtract).
#[inline(always)]
pub fn mul_m61(a: u64, b: u64) -> u64 {
    let p = (a as u128) * (b as u128);
    let lo = (p as u64) & M61;
    let hi = (p >> 61) as u64;
    let s = lo + hi;
    if s >= M61 {
        s - M61
    } else {
        s
    }
}

#[inline(always)]
pub fn add_m61(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= M61 {
        s - M61
    } else {
        s
    }
}

#[inline(always)]
pub fn sub_m61(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a + M61 - b
    }
}

#[inline(always)]
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fixed-capacity prefix hashes `H_0..H_m` and powers `B^0..B^m` for one token (`<= 128` cps).
pub struct RollingM61 {
    pub base: u64,
    pub len: usize,
    pub h: [u64; MAX_ROLL_CPS + 1],
    pub pw: [u64; MAX_ROLL_CPS + 1],
}

impl RollingM61 {
    pub const fn new(base: u64) -> Self {
        Self {
            base,
            len: 0,
            h: [0u64; MAX_ROLL_CPS + 1],
            pw: [0u64; MAX_ROLL_CPS + 1],
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.len = 0;
        self.h[0] = 0;
        self.pw[0] = 1;
    }

    /// Push one lowercased scalar (`a_k = cp + 1`). Returns `false` if capacity is exceeded.
    #[inline(always)]
    pub fn push_cp(&mut self, low_cp: u32) -> bool {
        if self.len >= MAX_ROLL_CPS {
            return false;
        }
        let k = self.len;
        self.h[k + 1] = add_m61(mul_m61(self.h[k], self.base), (low_cp as u64) + 1);
        self.pw[k + 1] = mul_m61(self.pw[k], self.base);
        self.len = k + 1;
        true
    }

    /// Exact field hash of substring `u[i+1..=j]` (`0 <= i < j <= len`).
    #[inline(always)]
    pub fn sub_hash(&self, i: usize, j: usize) -> u64 {
        debug_assert!(i < j && j <= self.len);
        sub_m61(self.h[j], mul_m61(self.h[i], self.pw[j - i]))
    }

    #[inline(always)]
    pub fn prefix(&self, k: usize) -> u64 {
        self.h[k]
    }

    /// Load up to `MAX_ROLL_CPS` (`128`) lowercased scalars in one pass and return loaded length `m`.
    #[inline]
    pub fn load_cps(&mut self, low_cps: &[u32]) -> usize {
        let m = low_cps.len().min(MAX_ROLL_CPS);
        self.len = m;
        self.h[0] = 0;
        self.pw[0] = 1;
        let b = self.base;
        let mut h_cur = 0u64;
        let mut pw_cur = 1u64;
        for (k, &cp) in low_cps.iter().take(m).enumerate() {
            h_cur = add_m61(mul_m61(h_cur, b), (cp as u64) + 1);
            pw_cur = mul_m61(pw_cur, b);
            self.h[k + 1] = h_cur;
            self.pw[k + 1] = pw_cur;
        }
        m
    }
}

/// Decoded fused per-slot `lex_meta` word: `fp32 [0..31] | pmask16 [32..47] | scale_f16 [48..63]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LexMeta {
    pub fp32: u32,
    pub pmask: u16,
    pub scale_f16: u16,
}

#[inline(always)]
pub fn decode_lex_meta(w: u64) -> LexMeta {
    LexMeta {
        fp32: w as u32,
        pmask: (w >> 32) as u16,
        scale_f16: (w >> 48) as u16,
    }
}

#[inline(always)]
pub fn stem_fp32(h64: u64) -> u32 {
    ((h64 >> 17) as u32) | 1
}

/// Decoded `affix_lut` entry: `affix_id [0..8] | flags [9..15] | pmask_aff [16..31] | fp32_aff [32..63]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AffixHit {
    pub affix_id: u16,
    pub flags: u8,
    pub pmask: u16,
}

#[inline(always)]
pub fn affix_key(sfx_hash: u64, script: u8, len: usize) -> u64 {
    splitmix64(sfx_hash ^ ((script as u64) << 56) ^ ((len as u64) << 48))
}

#[inline(always)]
pub fn affix_fp32(key: u64) -> u32 {
    ((key >> 32) as u32) | 1
}

/// 2-choice cuckoo probe on the L1-resident `affix_lut` (8 KiB). Returns `None` on miss.
#[inline(always)]
pub fn probe_affix_lut(lut: &[u64], key: u64) -> Option<AffixHit> {
    debug_assert!(lut.len() >= AFFIX_LUT_SIZE);
    let fp = affix_fp32(key);
    let b0 = (key & 0x3FF) as usize;
    let b1 = ((key >> 10) & 0x3FF) as usize;
    let e0 = unsafe { *lut.get_unchecked(b0) };
    let e1 = unsafe { *lut.get_unchecked(b1) };
    let e = if (e0 >> 32) as u32 == fp {
        e0
    } else if (e1 >> 32) as u32 == fp {
        e1
    } else {
        return None;
    };
    let id = (e & 0x1FF) as u16;
    if id == 0 {
        return None;
    }
    Some(AffixHit {
        affix_id: id,
        flags: ((e >> 9) & 0x7F) as u8,
        pmask: (e >> 16) as u16,
    })
}

/// Result of single-pass `Katana-Root (x) Affix` stem + suffix peel lookup.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct KatanaLookupResult {
    pub slot: u32,
    pub in_vocab: bool,
    pub is_split: bool,
    pub affix_id_0: u16,
    pub inner_chain_id: u8,
    pub stem_len_cps: usize,
    pub stem_m61: u64,
}

/// Zero-copy view over `.fln` `Katana-Root (x) Affix` tables (`pilots_u8`, `lex_meta`, `affix_lut`, `inner_chain_keys`).
#[derive(Copy, Clone, Debug)]
pub struct KatanaRootView<'a> {
    pub m61_base: u64,
    pub num_buckets: usize,
    pub bucket_shift: u32,
    pub bucket_mask: usize,
    pub num_slots: u64,
    pub pilots_u8: &'a [u8],
    pub lex_meta: &'a [u64],
    pub affix_lut: &'a [u64],
    pub inner_chain_keys: &'a [u32],
}

impl<'a> KatanaRootView<'a> {
    pub fn new(
        m61_base: u64,
        num_buckets: usize,
        num_slots: usize,
        pilots_u8: &'a [u8],
        lex_meta: &'a [u64],
        affix_lut: &'a [u64],
        inner_chain_keys: &'a [u32],
    ) -> Result<Self, String> {
        if !num_buckets.is_power_of_two() || num_buckets == 0 {
            return Err(format!(
                "mphf_buckets must be power of two, got {num_buckets}"
            ));
        }
        if pilots_u8.len() < num_buckets {
            return Err(format!(
                "mphf_pilots_u8 len {} < num_buckets {}",
                pilots_u8.len(),
                num_buckets
            ));
        }
        if lex_meta.len() < num_slots {
            return Err(format!(
                "lex_meta len {} < num_slots {}",
                lex_meta.len(),
                num_slots
            ));
        }
        if affix_lut.len() < AFFIX_LUT_SIZE {
            return Err(format!(
                "affix_lut len {} < {}",
                affix_lut.len(),
                AFFIX_LUT_SIZE
            ));
        }
        let log2_b = num_buckets.trailing_zeros();
        Ok(Self {
            m61_base: m61_base % M61,
            num_buckets,
            bucket_shift: 64 - log2_b,
            bucket_mask: num_buckets - 1,
            num_slots: num_slots as u64,
            pilots_u8,
            lex_meta,
            affix_lut,
            inner_chain_keys,
        })
    }

    #[inline(always)]
    pub fn ptrhash_slot(&self, h64: u64) -> usize {
        let b = ((h64 >> self.bucket_shift) as usize) & self.bucket_mask;
        let p = unsafe { *self.pilots_u8.get_unchecked(b) } as u64;
        let mixed = (h64 ^ splitmix64(p)).wrapping_mul(GOLDEN64);
        (((mixed >> 32) as u128 * (self.num_slots as u128)) >> 32) as usize
    }

    #[inline(always)]
    pub fn probe_stem_m61(&self, h_m61: u64) -> (u32, u16, bool) {
        let h64 = splitmix64(h_m61);
        let slot = self.ptrhash_slot(h64);
        let w = unsafe { *self.lex_meta.get_unchecked(slot) };
        let lm = decode_lex_meta(w);
        if lm.fp32 == stem_fp32(h64) {
            (slot as u32, lm.pmask, true)
        } else {
            (0, 0, false)
        }
    }

    #[inline]
    pub fn lookup_inner_chain_id(&self, inner_ids: &[u16]) -> u8 {
        if inner_ids.is_empty() {
            return 0;
        }
        let a1 = (inner_ids[0] as u32) & 0x1FF;
        let a2 = (inner_ids.get(1).copied().unwrap_or(0) as u32) & 0x1FF;
        let a3 = (inner_ids.get(2).copied().unwrap_or(0) as u32) & 0x1FF;
        let k32 = a1 | (a2 << 9) | (a3 << 18);
        if k32 != 0 {
            for (idx, &k) in self.inner_chain_keys.iter().enumerate() {
                if k == k32 {
                    return (idx + 1) as u8;
                }
            }
        }
        (INNER_CHAIN_EXACT_CAP as u64 + 1 + (splitmix64(k32 as u64) % INNER_CHAIN_FALLBACK_MOD))
            as u8
    }

    /// Execute single-pass Longest-Stem + Bounded Agglutinative Peel matching `KatanaRootLexicon.lookup_cps`.
    #[inline]
    pub fn lookup_cps(
        &self,
        low_cps: &[u32],
        script_major: u8,
        roll: &mut RollingM61,
    ) -> KatanaLookupResult {
        roll.base = self.m61_base;
        let m = roll.load_cps(low_cps);
        if m == 0 {
            return KatanaLookupResult::default();
        }

        // 1. Exact stem match (k = m, ell = 0, bit 0 of pmask16 must be 1)
        let h_full = roll.prefix(m);
        let (sl0, pm0, hit0) = self.probe_stem_m61(h_full);
        if hit0 && (pm0 & 1) != 0 {
            return KatanaLookupResult {
                slot: sl0,
                in_vocab: true,
                is_split: false,
                affix_id_0: 0,
                inner_chain_id: 0,
                stem_len_cps: m,
                stem_m61: h_full,
            };
        }

        // Only alphabetical scripts with inflectional morphology participate in suffix peeling
        if !matches!(script_major, 1 | 2 | 6 | 7) || m <= L_MIN_STEM {
            return KatanaLookupResult {
                slot: 0,
                in_vocab: false,
                is_split: false,
                affix_id_0: 0,
                inner_chain_id: 0,
                stem_len_cps: m,
                stem_m61: h_full,
            };
        }

        let lut = self.affix_lut;
        let mut outer_oov_affix = 0u16;

        // 2. Single-suffix inflectional scan (r = 1, k = m - 1 down to max(L_MIN_STEM, m - L_MAX_SFX))
        let k_min = L_MIN_STEM.max(m.saturating_sub(L_MAX_SFX));
        for k in (k_min..=m - 1).rev() {
            let sfx_len = m - k;
            let Some(ah) =
                probe_affix_lut(lut, affix_key(roll.sub_hash(k, m), script_major, sfx_len))
            else {
                continue;
            };
            if outer_oov_affix == 0 {
                outer_oov_affix = ah.affix_id;
            }
            let (sl, pm_stem, hit) = self.probe_stem_m61(roll.prefix(k));
            if hit && (pm_stem & ah.pmask) != 0 {
                return KatanaLookupResult {
                    slot: sl,
                    in_vocab: true,
                    is_split: true,
                    affix_id_0: ah.affix_id,
                    inner_chain_id: 0,
                    stem_len_cps: k,
                    stem_m61: roll.prefix(k),
                };
            }
            if k > L_MIN_STEM && matches!(low_cps[k - 1], 0x0027 | 0x2019 | 0x02BC) {
                let (sl_a, pm_a, hit_a) = self.probe_stem_m61(roll.prefix(k - 1));
                if hit_a && (pm_a & ah.pmask) != 0 {
                    return KatanaLookupResult {
                        slot: sl_a,
                        in_vocab: true,
                        is_split: true,
                        affix_id_0: ah.affix_id,
                        inner_chain_id: 0,
                        stem_len_cps: k - 1,
                        stem_m61: roll.prefix(k - 1),
                    };
                }
            }
        }

        // 3. Bounded right-to-left agglutinative peel (2 <= r <= 4, strictly `FLAG_AGGLUT_CHAIN`-gated)
        if m >= 6 {
            let mut cur = m;
            let mut chain_aids = [0u16; 4];
            let mut chain_len = 0usize;
            for _step in 0..4 {
                if cur <= L_MIN_STEM {
                    break;
                }
                let max_l = L_MAX_SFX.min(cur - L_MIN_STEM);
                let mut matched_step: Option<(usize, u16, u16)> = None;
                for ell in (1..=max_l).rev() {
                    let cand_k = cur - ell;
                    if let Some(ah) = probe_affix_lut(
                        lut,
                        affix_key(roll.sub_hash(cand_k, cur), script_major, ell),
                    ) {
                        if (ah.flags & FLAG_AGGLUT_CHAIN) != 0 {
                            matched_step = Some((cand_k, ah.affix_id, ah.pmask));
                            break;
                        }
                    }
                }
                let Some((mut next_cur, aid_s, pm_s)) = matched_step else {
                    break;
                };
                chain_aids[chain_len] = aid_s;
                chain_len += 1;
                if next_cur > L_MIN_STEM
                    && matches!(low_cps[next_cur - 1], 0x0027 | 0x2019 | 0x02BC)
                {
                    next_cur -= 1;
                }
                cur = next_cur;
                if chain_len >= 2 {
                    let (sl_c, pm_c, hit_c) = self.probe_stem_m61(roll.prefix(cur));
                    if hit_c && (pm_c & pm_s) != 0 {
                        let a0 = chain_aids[0];
                        let inner_cid = self.lookup_inner_chain_id(&chain_aids[1..chain_len]);
                        return KatanaLookupResult {
                            slot: sl_c,
                            in_vocab: true,
                            is_split: true,
                            affix_id_0: a0,
                            inner_chain_id: inner_cid,
                            stem_len_cps: cur,
                            stem_m61: roll.prefix(cur),
                        };
                    }
                }
            }
        }

        KatanaLookupResult {
            slot: 0,
            in_vocab: false,
            is_split: false,
            affix_id_0: outer_oov_affix,
            inner_chain_id: 0,
            stem_len_cps: m,
            stem_m61: h_full,
        }
    }
}

#[inline(always)]
pub fn stem_len_to_bin2(stem_len: usize) -> u16 {
    if stem_len <= 2 {
        0
    } else if stem_len <= 4 {
        1
    } else if stem_len <= 6 {
        2
    } else {
        3
    }
}

#[inline(always)]
pub fn pack_tok_lex_slot_u32(slot: u32, affix_id_0: u16, inner_chain_id: u8) -> u32 {
    (slot & 0x1FFFF)
        | (((affix_id_0 as u32) & 0x1FF) << 17)
        | (((inner_chain_id as u32) & 0x3F) << 26)
}

#[inline(always)]
pub fn pack_tok_ortho_u16(
    ortho12: u16,
    attach_prev: u16,
    attach_next: u16,
    stem_len_bin2: u16,
) -> u16 {
    (ortho12 & 0x0FFF)
        | ((attach_prev & 1) << 12)
        | ((attach_next & 1) << 13)
        | ((stem_len_bin2 & 0x3) << 14)
}

#[inline(always)]
pub fn pack_tok_flags_u16(
    in_vocab: bool,
    is_split: bool,
    has_affix: bool,
    reserved_flag: bool,
    ng_sign12: u16,
) -> (u8, u8) {
    let b0 = (in_vocab as u8)
        | ((is_split as u8) << 1)
        | ((has_affix as u8) << 2)
        | ((reserved_flag as u8) << 3)
        | (((ng_sign12 & 0xF) as u8) << 4);
    let b1 = ((ng_sign12 >> 4) & 0xFF) as u8;
    (b0, b1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_m61_substring_identity_and_field_ops() {
        let base = 0x1377_9B97_F4A7_C15D % M61;
        let mut r = RollingM61::new(base);
        r.reset();
        let word: Vec<u32> = "ивановой".chars().map(|c| c as u32).collect();
        for &cp in &word {
            assert!(r.push_cp(cp));
        }
        // Independent recompute of every substring hash must equal O(1) sub_hash.
        for i in 0..word.len() {
            for j in (i + 1)..=word.len() {
                let mut h = 0u64;
                for &cp in &word[i..j] {
                    h = add_m61(mul_m61(h, base), (cp as u64) + 1);
                }
                assert_eq!(h, r.sub_hash(i, j), "substring ({i},{j})");
            }
        }
        assert_eq!(mul_m61(M61 - 1, M61 - 1), 1);
        assert_eq!(sub_m61(0, 1), M61 - 1);
    }

    #[test]
    fn test_affix_lut_cuckoo_probe_and_lex_meta_decode() {
        let mut lut = vec![0u64; AFFIX_LUT_SIZE];
        let key = affix_key(0x08dd_aa37_d44e_10b2, 1, 2);
        let fp = affix_fp32(key) as u64;
        let pm: u64 = 0b0000_0000_0010_0110;
        let entry = (fp << 32) | (pm << 16) | (3u64 << 9) | 77;
        lut[((key >> 10) & 0x3FF) as usize] = entry; // second choice bucket
        let hit = probe_affix_lut(&lut, key).expect("affix must hit");
        assert_eq!(hit.affix_id, 77);
        assert_eq!(hit.flags, 3);
        assert_eq!(hit.pmask, pm as u16);
        assert!(probe_affix_lut(&lut, affix_key(0x437, 1, 1)).is_none());

        let w = (0x3C00u64 << 48) | (0x0005u64 << 32) | 0xDEAD_BEEF;
        let lm = decode_lex_meta(w);
        assert_eq!(lm.fp32, 0xDEAD_BEEF);
        assert_eq!(lm.pmask, 5);
        assert_eq!(lm.scale_f16, 0x3C00);
    }
}
