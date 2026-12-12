//! Zero-dependency native Rust implementation of `U2-Stem v2` + `S3` Unicode predicates.
//!
//! Maps the 7 compact (`58,786 B` raw) auxiliary tables (`u2_cjk_lo`, `u2_cjk_hi`,
//! `u2_exta_start`, `u2_exta_rad`, `u2_nfd_cp`, `u2_nfd_base`, `u2_nfd_mark`) zero-copy
//! directly from `.fln` OS `mmap` slices and executes in fixed stack/workspace buffers.

use crate::fln::FlnFile;
use crate::u2_unicode_tables::{
    in_ranges, lowercase_cp_u15, ALPHA_RANGES, LOWER_RANGES, MC_RANGES, MN_RANGES, ND_RANGES,
    UPPER_RANGES,
};

const FNV32_OFFSET: u32 = 0x811C_9DC5;
const FNV32_PRIME: u32 = 0x0100_0193;
const FNV64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01B3;

pub const CJK_START: u32 = 0x4E00;
pub const CJK_END: u32 = 0x9FFF;
pub const CJK_COUNT: usize = 20_992;

pub const EXTA_START: u32 = 0x3400;
pub const EXTA_END: u32 = 0x4DBF;
pub const EXTA_RUNS: usize = 222;
pub const NFD_ENTRIES: usize = 1_128;

const TAG_CJK_EXTA_HI: u8 = 0xF6;
const TAG_CJK_EXTA_LO: u8 = 0xF7;
const TAG_BRAHMIC: u8 = 0xF8;
const TAG_HANGUL_L: u8 = 0xF9;
const TAG_HANGUL_V: u8 = 0xFA;
const TAG_HANGUL_T: u8 = 0xFB;
const TAG_CJK_RAD: u8 = 0xFC;
const TAG_CJK_PHON: u8 = 0xFD;
const TAG_CJK_DIS: u8 = 0xFE;

pub const KIND_GENERAL: u8 = 0;
pub const KIND_HANGUL_1SYL: u8 = 1;
pub const KIND_CJK_MAIN_1CHAR: u8 = 2;
pub const KIND_CJK_EXTA_1CHAR: u8 = 3;

// Coarse script classes for `S3_universal_grapheme` script-transition boundaries
pub const SC_SPACED: u8 = 0;
pub const SC_HAN: u8 = 1;
pub const SC_HIRA: u8 = 2;
pub const SC_KATA: u8 = 3;
pub const SC_KANA_PROL: u8 = 4;
pub const SC_HANGUL: u8 = 5;
pub const SC_SE_ASIAN: u8 = 6;
pub const SC_OTHER: u8 = 7;

/// Zero-copy view over the 7 `U2-Stem v2` binary auxiliary tables (`58,786 B` total) inside `.fln`.
#[derive(Copy, Clone, Debug)]
pub struct U2AuxView<'a> {
    pub cjk_lo: &'a [u16],     // 20,992 entries (41,984 B)
    pub cjk_hi: &'a [u8],      // 10,496 entries (10,496 B)
    pub exta_start: &'a [u16], //    222 entries (   444 B)
    pub exta_rad: &'a [u8],    //    222 entries (   222 B)
    pub nfd_cp: &'a [u16],     //  1,128 entries ( 2,256 B)
    pub nfd_base: &'a [u16],   //  1,128 entries ( 2,256 B)
    pub nfd_mark: &'a [u8],    //  1,128 entries ( 1,128 B)
}

impl<'a> U2AuxView<'a> {
    pub fn from_fln(fln: &'a FlnFile) -> Result<Self, String> {
        let cjk_lo = fln.slice_u16("u2_cjk_lo")?;
        let cjk_hi = fln.slice_u8("u2_cjk_hi")?;
        let exta_start = fln.slice_u16("u2_exta_start")?;
        let exta_rad = fln.slice_u8("u2_exta_rad")?;
        let nfd_cp = fln.slice_u16("u2_nfd_cp")?;
        let nfd_base = fln.slice_u16("u2_nfd_base")?;
        let nfd_mark = fln.slice_u8("u2_nfd_mark")?;

        if cjk_lo.len() != CJK_COUNT || cjk_hi.len() != CJK_COUNT / 2 {
            return Err(format!(
                "Invalid u2_cjk_lo/hi lengths ({}, {})",
                cjk_lo.len(),
                cjk_hi.len()
            ));
        }
        if exta_start.len() != EXTA_RUNS || exta_rad.len() != EXTA_RUNS {
            return Err(format!(
                "Invalid u2_exta_start/rad lengths ({}, {})",
                exta_start.len(),
                exta_rad.len()
            ));
        }
        if nfd_cp.len() != NFD_ENTRIES
            || nfd_base.len() != NFD_ENTRIES
            || nfd_mark.len() != NFD_ENTRIES
        {
            return Err(format!(
                "Invalid u2_nfd table lengths ({}, {}, {})",
                nfd_cp.len(),
                nfd_base.len(),
                nfd_mark.len()
            ));
        }

        Ok(Self {
            cjk_lo,
            cjk_hi,
            exta_start,
            exta_rad,
            nfd_cp,
            nfd_base,
            nfd_mark,
        })
    }

    #[inline(always)]
    pub fn lookup_cjk(&self, cp: u32) -> (u8, u8, u8) {
        let idx = (cp - CJK_START) as usize;
        let lo = unsafe { *self.cjk_lo.get_unchecked(idx) } as u32;
        let hi_b = unsafe { *self.cjk_hi.get_unchecked(idx >> 1) } as u32;
        let hi4 = if (idx & 1) == 0 {
            hi_b & 0x0F
        } else {
            (hi_b >> 4) & 0x0F
        };
        let code = lo | (hi4 << 16);
        (
            (code & 0xFF) as u8,
            ((code >> 8) & 0x7F) as u8,
            ((code >> 15) & 0x1F) as u8,
        )
    }

    #[inline(always)]
    pub fn lookup_exta_rad(&self, cp: u32) -> u8 {
        let off = (cp - EXTA_START) as u16;
        let pos = self.exta_start.partition_point(|&x| x <= off);
        if pos > 0 {
            self.exta_rad[pos - 1]
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn lookup_nfd(&self, cp: u32) -> Option<(u32, u8)> {
        if cp > 0xFFFF {
            return None;
        }
        let k = cp as u16;
        match self.nfd_cp.binary_search(&k) {
            Ok(i) => Some((self.nfd_base[i] as u32, self.nfd_mark[i])),
            Err(_) => None,
        }
    }
}

/// Fixed-capacity L1 scratch buffers for zero-allocation `U2-Stem v2` decomposition (`<= 120` codepoints).
pub struct U2Scratch {
    pub low_cps: [u32; 128],
    pub raw: [u8; 384],
    pub offs: [u16; 385],
}

impl Default for U2Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl U2Scratch {
    pub const fn new() -> Self {
        Self {
            low_cps: [0u32; 128],
            raw: [0u8; 384],
            offs: [0u16; 385],
        }
    }
}

#[inline(always)]
pub fn encode_utf8_cp(cp: u32, out: &mut [u8; 4]) -> usize {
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
pub fn is_bidi_or_bom_cf(cp: u32) -> bool {
    matches!(
        cp,
        0x061C | 0x200E | 0x200F | 0xFEFF | 0x202A..=0x202E | 0x2066..=0x2069
    )
}

#[inline(always)]
pub fn is_joiner_cp(cp: u32) -> bool {
    cp == 0x200C || cp == 0x200D
}

#[inline(always)]
pub fn is_cjk_hanzi_cp(cp: u32) -> bool {
    matches!(
        cp,
        CJK_START..=CJK_END
            | EXTA_START..=EXTA_END
            | 0x3005..=0x3007
            | 0x2E80..=0x2FDF
            | 0xF900..=0xFAFF
            | 0x20000..=0x323AF
    )
}

#[inline(always)]
pub fn is_mn_u2(cp: u32) -> bool {
    cp >= 0x0300 && in_ranges(&MN_RANGES, cp)
}

#[inline(always)]
pub fn is_mc_u2(cp: u32) -> bool {
    cp >= 0x0900 && in_ranges(&MC_RANGES, cp)
}

#[inline(always)]
pub fn is_me_u2(cp: u32) -> bool {
    matches!(
        cp,
        0x0488..=0x0489 | 0x1ABE | 0x20DD..=0x20E0 | 0x20E2..=0x20E4 | 0xA670..=0xA672
    )
}

#[inline(always)]
pub fn is_lt_u2(cp: u32) -> bool {
    matches!(
        cp,
        0x01C5
            | 0x01C8
            | 0x01CB
            | 0x01F2
            | 0x1F88..=0x1F8F
            | 0x1F98..=0x1F9F
            | 0x1FA8..=0x1FAF
            | 0x1FBC
            | 0x1FCC
            | 0x1FFC
    )
}

#[inline(always)]
pub fn is_nd_u2(cp: u32) -> bool {
    if cp < 0x80 {
        (0x30..=0x39).contains(&cp)
    } else {
        in_ranges(&ND_RANGES, cp)
    }
}

#[inline(always)]
pub fn is_alpha_u2(cp: u32) -> bool {
    if cp < 0x80 {
        (0x41..=0x5A).contains(&cp) || (0x61..=0x7A).contains(&cp)
    } else {
        in_ranges(&ALPHA_RANGES, cp)
    }
}

#[inline(always)]
pub fn is_upper_u2(cp: u32) -> bool {
    if cp < 0x80 {
        (0x41..=0x5A).contains(&cp)
    } else {
        in_ranges(&UPPER_RANGES, cp)
    }
}

#[inline(always)]
pub fn is_upper_or_lt_u2(cp: u32) -> bool {
    is_upper_u2(cp) || (cp >= 0x01C5 && is_lt_u2(cp))
}

#[inline(always)]
pub fn is_lower_u2(cp: u32) -> bool {
    if cp < 0x80 {
        (0x61..=0x7A).contains(&cp)
    } else {
        in_ranges(&LOWER_RANGES, cp)
    }
}

#[inline(always)]
fn is_hiragana_cp(cp: u32) -> bool {
    (0x3040..=0x309F).contains(&cp)
}

#[inline(always)]
fn is_katakana_cp(cp: u32) -> bool {
    (0x30A0..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

#[inline(always)]
fn is_hangul_cp(cp: u32) -> bool {
    (0xAC00..=0xD7A3).contains(&cp)
        || (0x1100..=0x11FF).contains(&cp)
        || (0x3130..=0x318F).contains(&cp)
        || (0xA960..=0xA97F).contains(&cp)
        || (0xD7B0..=0xD7FF).contains(&cp)
}

#[inline(always)]
fn is_se_asian_continua_cp(cp: u32) -> bool {
    (0x0E00..=0x0EFF).contains(&cp)
        || (0x1000..=0x109F).contains(&cp)
        || (0x1780..=0x17FF).contains(&cp)
        || (0x19E0..=0x19FF).contains(&cp)
}

/// Return `(is_word_base, is_comb, is_mn, is_lower, is_upper_or_lt, script_class)` for `S3_universal_grapheme`.
#[inline]
pub fn s3_cp_props(cp: u32) -> (bool, bool, bool, bool, bool, u8) {
    if cp < 0x80 {
        let is_lo = (0x61..=0x7A).contains(&cp);
        let is_up = (0x41..=0x5A).contains(&cp);
        let is_wb = is_lo || is_up || (0x30..=0x39).contains(&cp);
        let sc = if is_wb { SC_SPACED } else { SC_OTHER };
        return (is_wb, false, false, is_lo, is_up, sc);
    }
    let mn = is_mn_u2(cp);
    let comb = mn || is_mc_u2(cp) || is_me_u2(cp);
    let al = is_alpha_u2(cp);
    let wb = al || is_nd_u2(cp);
    let lo = is_lower_u2(cp);
    let up_lt = is_upper_or_lt_u2(cp);
    let sc = if cp == 0x30FC {
        SC_KANA_PROL
    } else if is_cjk_hanzi_cp(cp) && (al || cp == 0x3007) {
        SC_HAN
    } else if is_hiragana_cp(cp) && al {
        SC_HIRA
    } else if is_katakana_cp(cp) && al {
        SC_KATA
    } else if is_hangul_cp(cp) && al {
        SC_HANGUL
    } else if is_se_asian_continua_cp(cp) && al {
        SC_SE_ASIAN
    } else if wb {
        SC_SPACED
    } else {
        SC_OTHER
    };
    (wb, comb, mn, lo, up_lt, sc)
}

#[inline(always)]
pub fn is_s3_atomic_sc(sc: u8) -> bool {
    matches!(sc, SC_HAN | SC_HANGUL | SC_SE_ASIAN)
}

#[inline(always)]
pub fn compatible_s3_script(cur_sc: u8, next_sc: u8) -> bool {
    cur_sc == next_sc
        || (matches!(cur_sc, SC_HIRA | SC_KATA) && next_sc == SC_KANA_PROL)
        || (cur_sc == SC_KANA_PROL && matches!(next_sc, SC_HIRA | SC_KATA))
}

#[inline(always)]
pub fn hash_key64_utf8_lower_u2(token: &str) -> u64 {
    let mut h = FNV64_OFFSET;
    let mut low_buf = [0u32; 2];
    let mut u8_buf = [0u8; 4];
    for ch in token.chars() {
        let cp = ch as u32;
        if is_bidi_or_bom_cf(cp) {
            continue;
        }
        let n = lowercase_cp_u15(cp, &mut low_buf);
        for &lcp in &low_buf[..n] {
            let nb = encode_utf8_cp(lcp, &mut u8_buf);
            for &b in &u8_buf[..nb] {
                h = (h ^ (b as u64)).wrapping_mul(FNV64_PRIME);
            }
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline(always)]
pub fn fnv1a_ngram32_mod(tag: u8, data: &[u8], ngram_modulo: u32) -> u16 {
    let mut h = (FNV32_OFFSET ^ (tag as u32)).wrapping_mul(FNV32_PRIME);
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(FNV32_PRIME);
    }
    ((h % ngram_modulo) + 1) as u16
}

#[inline(always)]
fn mark_atom_hash8(mut mark_cp: u32) -> u8 {
    if (0x0900..=0x0D7F).contains(&mark_cp) && (mark_cp & 0x7F) == 0x3C {
        mark_cp = 0x093C;
    }
    let bytes = mark_cp.to_le_bytes();
    let mut h = FNV32_OFFSET;
    for &b in &bytes {
        h = (h ^ (b as u32)).wrapping_mul(FNV32_PRIME);
    }
    let v = ((h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) & 0xFF) as u8;
    if v != 0 {
        v
    } else {
        1
    }
}

#[inline(always)]
fn is_non_brahmic_mn(cp: u32) -> bool {
    !(0x0900..=0x0D7F).contains(&cp) && is_mn_u2(cp)
}

#[inline(always)]
fn abjad_canon(cp: u32) -> Option<(u32, u8)> {
    match cp {
        0x0671 => Some((0x0627, 0xA1)),
        0x0649 => Some((0x064A, 0xA2)),
        0x06CC => Some((0x064A, 0xA3)),
        0x06D2 => Some((0x064A, 0xA4)),
        0x06A9 => Some((0x0643, 0xA5)),
        0x0629 => Some((0x0647, 0xA6)),
        0x06C1 => Some((0x0647, 0xA7)),
        0x06BE => Some((0x0647, 0xA8)),
        0x06D5 => Some((0x0647, 0xA9)),
        0x05DA => Some((0x05DB, 0xAA)),
        0x05DD => Some((0x05DE, 0xAB)),
        0x05DF => Some((0x05E0, 0xAC)),
        0x05E3 => Some((0x05E4, 0xAD)),
        0x05E5 => Some((0x05E6, 0xAE)),
        _ => None,
    }
}

#[inline(always)]
fn malayalam_chillu_base(cp: u32) -> Option<u8> {
    match cp {
        0x0D7A => Some(0x23),
        0x0D7B => Some(0x28),
        0x0D7C => Some(0x30),
        0x0D7D => Some(0x32),
        0x0D7E => Some(0x33),
        0x0D7F => Some(0x15),
        _ => None,
    }
}

#[inline(always)]
pub fn punct_subclass_u2(cp: u32) -> u16 {
    match cp {
        0x00AB | 0x201C | 0x201E | 0x0022 | 0x0027 | 0x0060 | 0x2018 | 0x2039 | 0x300C | 0x300E => {
            1
        }
        0x00BB | 0x201D | 0x2019 | 0x203A | 0x300D | 0x300F => 2,
        0x0028 | 0x005B | 0x007B | 0x003C | 0xFF08 | 0xFF3B | 0x3010 | 0x300A | 0x3008 => 3,
        0x0029 | 0x005D | 0x007D | 0x003E | 0xFF09 | 0xFF3D | 0x3011 | 0x300B | 0x3009 => 4,
        0x002E | 0x3002 | 0xFF0E | 0x0964 | 0x0965 | 0x06D4 => 5,
        0x002C | 0x003B | 0x003A | 0x0021 | 0x003F | 0x060C | 0x061B | 0x061F | 0x3001 | 0xFF0C
        | 0xFF1A | 0xFF1B | 0xFF01 | 0xFF1F => 6,
        _ => 7,
    }
}

#[inline(always)]
pub fn mix_mark_u2(mark_sig: &mut u32, val: u32) {
    *mark_sig = mark_sig.wrapping_mul(131) ^ (val & 0xFFFF);
    if *mark_sig == 0 {
        *mark_sig = 1;
    }
}

/// Position-indexed `mark_sig` mixer (`NFC == NFD` invariant within a grapheme cluster).
#[inline(always)]
pub fn mix_mark_pos_v020(mark_sig: &mut u32, val16: u16, atom_idx: usize) {
    let rhs = ((val16 as u32).wrapping_mul(0x9E37)).wrapping_add(((atom_idx as u32) & 0xFFFF) << 8);
    let x = mark_sig.rotate_left(5) ^ rhs;
    *mark_sig = if x != 0 { x } else { 1 };
}

/// Count-Sketch 32-bit FNV-1a returning `(bucket in 1..=ngram_modulo, sign_bit in {0, 1})`.
#[inline(always)]
pub fn fnv1a_ngram32_signed(tag: u8, data: &[u8], ngram_modulo: u32) -> (u16, u16) {
    let mut h = (FNV32_OFFSET ^ (tag as u32)).wrapping_mul(FNV32_PRIME);
    for &b in data {
        h = (h ^ (b as u32)).wrapping_mul(FNV32_PRIME);
    }
    (((h % ngram_modulo) + 1) as u16, ((h >> 31) & 1) as u16)
}

#[inline(always)]
fn pack_signed_ngrams12(pairs: &[(u16, u16); 12]) -> ([u16; 12], u16) {
    let mut ids = [0u16; 12];
    let mut sign_bits = 0u16;
    for (j, &(bid, sbit)) in pairs.iter().enumerate() {
        ids[j] = bid;
        if bid != 0 && (sbit & 1) != 0 {
            sign_bits |= 1u16 << j;
        }
    }
    (ids, sign_bits)
}

trait ByteOffset: Copy {
    fn as_usize(self) -> usize;
}

impl ByteOffset for u16 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl ByteOffset for usize {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self
    }
}

#[inline(always)]
fn u2_finish_ngrams12_core<O: ByteOffset>(
    raw: &[u8],
    offs: &[O],
    m: usize,
    mark_sig: u32,
    atom_kind: u8,
    ngram_modulo: u32,
) -> ([u16; 12], u16) {
    let mark_pair = if mark_sig != 0 {
        fnv1a_ngram32_signed(8, &mark_sig.to_le_bytes(), ngram_modulo)
    } else {
        (0, 0)
    };

    if m == 0 {
        if mark_sig != 0 {
            let mut p = [(0u16, 0u16); 12];
            p[11] = mark_pair;
            return pack_signed_ngrams12(&p);
        }
        return ([0u16; 12], 0);
    }

    if atom_kind == KIND_HANGUL_1SYL && m == 3 {
        let o0 = offs[0].as_usize();
        let o1 = offs[1].as_usize();
        let o2 = offs[2].as_usize();
        let o3 = offs[3].as_usize();
        let u_l = &raw[o0..o1];
        let u_v = &raw[o1..o2];
        let u_t = &raw[o2..o3];
        let u_lv = &raw[o0..o2];
        let u_vt = &raw[o1..o3];
        let u_lvt = &raw[o0..o3];
        let lt_buf = [u_l[0], u_l[1], u_t[0], u_t[1]];
        let bv_buf = [if u_t[1] > 0 { 1u8 } else { 0u8 }, u_v[1]];
        let pairs = [
            fnv1a_ngram32_signed(1, u_lv, ngram_modulo),
            fnv1a_ngram32_signed(2, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(3, u_vt, ngram_modulo),
            fnv1a_ngram32_signed(4, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(9, &lt_buf, ngram_modulo),
            fnv1a_ngram32_signed(6, u_lvt, ngram_modulo),
            fnv1a_ngram32_signed(10, u_l, ngram_modulo),
            fnv1a_ngram32_signed(11, u_v, ngram_modulo),
            fnv1a_ngram32_signed(12, u_t, ngram_modulo),
            fnv1a_ngram32_signed(20, &bv_buf, ngram_modulo),
            (0, 0),
            mark_pair,
        ];
        return pack_signed_ngrams12(&pairs);
    }

    if atom_kind == KIND_CJK_MAIN_1CHAR && m == 3 {
        let o0 = offs[0].as_usize();
        let o1 = offs[1].as_usize();
        let o2 = offs[2].as_usize();
        let o3 = offs[3].as_usize();
        let u_rad = &raw[o0..o1];
        let u_phon = &raw[o1..o2];
        let u_dis = &raw[o2..o3];
        let u_rp = &raw[o0..o2];
        let u_pd = &raw[o1..o3];
        let u_rpd = &raw[o0..o3];
        let rad8 = u_rad[1];
        let phon7 = u_phon[1];
        let dis5 = u_dis[1];
        let phon_base5 = phon7 & 0x1F;
        let rd_buf = [u_rad[0], u_rad[1], u_dis[0], u_dis[1]];
        let pairs = [
            fnv1a_ngram32_signed(1, u_rp, ngram_modulo),
            fnv1a_ngram32_signed(2, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(3, u_pd, ngram_modulo),
            fnv1a_ngram32_signed(4, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(13, &[rad8, phon_base5], ngram_modulo),
            fnv1a_ngram32_signed(6, u_rpd, ngram_modulo),
            fnv1a_ngram32_signed(14, u_rad, ngram_modulo),
            fnv1a_ngram32_signed(15, u_phon, ngram_modulo),
            if phon_base5 != 0 {
                fnv1a_ngram32_signed(16, &[phon_base5], ngram_modulo)
            } else {
                (0, 0)
            },
            fnv1a_ngram32_signed(17, &rd_buf, ngram_modulo),
            fnv1a_ngram32_signed(18, &[rad8, dis5 >> 2], ngram_modulo),
            mark_pair,
        ];
        return pack_signed_ngrams12(&pairs);
    }

    if atom_kind == KIND_CJK_EXTA_1CHAR && m == 3 {
        let o0 = offs[0].as_usize();
        let o1 = offs[1].as_usize();
        let o2 = offs[2].as_usize();
        let o3 = offs[3].as_usize();
        let u_rad = &raw[o0..o1];
        let u_hi = &raw[o1..o2];
        let u_rh = &raw[o0..o2];
        let u_hl = &raw[o1..o3];
        let u_all = &raw[o0..o3];
        let pairs = [
            fnv1a_ngram32_signed(1, u_rh, ngram_modulo),
            fnv1a_ngram32_signed(2, u_all, ngram_modulo),
            fnv1a_ngram32_signed(3, u_hl, ngram_modulo),
            fnv1a_ngram32_signed(4, u_all, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(6, u_all, ngram_modulo),
            fnv1a_ngram32_signed(14, u_rad, ngram_modulo),
            fnv1a_ngram32_signed(19, u_hi, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(17, u_rh, ngram_modulo),
            (0, 0),
            mark_pair,
        ];
        return pack_signed_ngrams12(&pairs);
    }

    if m == 1 {
        let pairs = [
            fnv1a_ngram32_signed(1, raw, ngram_modulo),
            (0, 0),
            fnv1a_ngram32_signed(3, raw, ngram_modulo),
            (0, 0),
            (0, 0),
            fnv1a_ngram32_signed(7, raw, ngram_modulo),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            mark_pair,
        ];
        return pack_signed_ngrams12(&pairs);
    }

    let g0 = fnv1a_ngram32_signed(
        1,
        &raw[offs[0].as_usize()..offs[2].as_usize()],
        ngram_modulo,
    );
    let g2 = fnv1a_ngram32_signed(
        3,
        &raw[offs[m - 2].as_usize()..offs[m].as_usize()],
        ngram_modulo,
    );
    if m == 2 {
        let pairs = [
            g0,
            (0, 0),
            g2,
            (0, 0),
            (0, 0),
            fnv1a_ngram32_signed(7, raw, ngram_modulo),
            fnv1a_ngram32_signed(
                10,
                &raw[offs[0].as_usize()..offs[1].as_usize()],
                ngram_modulo,
            ),
            fnv1a_ngram32_signed(
                11,
                &raw[offs[1].as_usize()..offs[2].as_usize()],
                ngram_modulo,
            ),
            (0, 0),
            (0, 0),
            (0, 0),
            mark_pair,
        ];
        return pack_signed_ngrams12(&pairs);
    }

    let g1 = fnv1a_ngram32_signed(
        2,
        &raw[offs[0].as_usize()..offs[3].as_usize()],
        ngram_modulo,
    );
    let g3 = fnv1a_ngram32_signed(
        4,
        &raw[offs[m - 3].as_usize()..offs[m].as_usize()],
        ngram_modulo,
    );
    let g4 = if m >= 4 {
        fnv1a_ngram32_signed(
            5,
            &raw[offs[m - 4].as_usize()..offs[m].as_usize()],
            ngram_modulo,
        )
    } else {
        (0, 0)
    };
    let mut pairs = [
        g0,
        g1,
        g2,
        g3,
        g4,
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
        (0, 0),
    ];
    let n_tri = m - 2;
    if n_tri <= 7 {
        for j in 0..n_tri {
            pairs[5 + j] = fnv1a_ngram32_signed(
                6,
                &raw[offs[j].as_usize()..offs[j + 3].as_usize()],
                ngram_modulo,
            );
        }
    } else {
        let span = n_tri - 1;
        for j in 0..7 {
            let k = (j * span) / 6;
            pairs[5 + j] = fnv1a_ngram32_signed(
                6,
                &raw[offs[k].as_usize()..offs[k + 3].as_usize()],
                ngram_modulo,
            );
        }
    }
    if mark_sig != 0 {
        pairs[11] = mark_pair;
    }
    pack_signed_ngrams12(&pairs)
}

/// Shared v0.2.0 signed 12-gram slot projector over decomposed `(raw, offs, m, mark_sig, atom_kind)`.
#[inline]
pub fn u2_finish_ngrams12_v020_u16offs(
    raw: &[u8],
    offs: &[u16],
    m: usize,
    mark_sig: u32,
    atom_kind: u8,
    ngram_modulo: u32,
) -> ([u16; 12], u16) {
    u2_finish_ngrams12_core(raw, offs, m, mark_sig, atom_kind, ngram_modulo)
}

fn u2_finish_ngrams12_v020_usizeoffs(
    raw: &[u8],
    offs: &[usize],
    m: usize,
    mark_sig: u32,
    ngram_modulo: u32,
) -> ([u16; 12], u16) {
    u2_finish_ngrams12_core(raw, offs, m, mark_sig, KIND_GENERAL, ngram_modulo)
}

/// Decompose `low_cps` with position-indexed marks, CJK `u16` residual, and Brahmic block residual.
fn u2_decompose_low_cps_v020(
    low_cps: &[u32],
    aux: &U2AuxView<'_>,
    mut push_unit: impl FnMut(&[u8]),
) -> (u32, u8) {
    let mut mark_sig: u32 = 0;
    let mut n_semantic_atoms: usize = 0;
    let mut first_atom_kind: u8 = KIND_GENERAL;
    let n = low_cps.len();
    let mut i = 0usize;

    while i < n {
        let cp = low_cps[i];
        if is_bidi_or_bom_cf(cp) {
            i += 1;
            continue;
        }
        if cp == 0x200C || cp == 0x200D {
            mix_mark_pos_v020(&mut mark_sig, mark_atom_hash8(cp) as u16, n_semantic_atoms);
            i += 1;
            continue;
        }
        if (0xAC00..=0xD7A3).contains(&cp) {
            let s = cp - 0xAC00;
            let l_id = (s / 588) as u8;
            let v_id = ((s % 588) / 28) as u8;
            let t_id = (s % 28) as u8;
            push_unit(&[TAG_HANGUL_L, l_id]);
            push_unit(&[TAG_HANGUL_V, v_id]);
            push_unit(&[TAG_HANGUL_T, t_id]);
            let atom_idx = n_semantic_atoms;
            n_semantic_atoms += 1;
            first_atom_kind = KIND_HANGUL_1SYL;
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_pos_v020(
                    &mut mark_sig,
                    if acc != 0 { acc as u16 } else { 1 },
                    atom_idx,
                );
            }
            continue;
        }
        if (0x1100..=0x1112).contains(&cp)
            && (i + 1) < n
            && (0x1161..=0x1175).contains(&low_cps[i + 1])
        {
            let l_id = (cp - 0x1100) as u8;
            let v_id = (low_cps[i + 1] - 0x1161) as u8;
            i += 2;
            let t_id = if i < n && (0x11A8..=0x11C2).contains(&low_cps[i]) {
                let tv = (low_cps[i] - 0x11A7) as u8;
                i += 1;
                tv
            } else {
                0
            };
            push_unit(&[TAG_HANGUL_L, l_id]);
            push_unit(&[TAG_HANGUL_V, v_id]);
            push_unit(&[TAG_HANGUL_T, t_id]);
            let atom_idx = n_semantic_atoms;
            n_semantic_atoms += 1;
            first_atom_kind = KIND_HANGUL_1SYL;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_pos_v020(
                    &mut mark_sig,
                    if acc != 0 { acc as u16 } else { 1 },
                    atom_idx,
                );
            }
            continue;
        }
        if (CJK_START..=CJK_END).contains(&cp) {
            let (rad8, phon7, dis5) = aux.lookup_cjk(cp);
            push_unit(&[TAG_CJK_RAD, rad8]);
            push_unit(&[TAG_CJK_PHON, phon7]);
            push_unit(&[TAG_CJK_DIS, dis5]);
            let atom_idx = n_semantic_atoms;
            n_semantic_atoms += 1;
            first_atom_kind = KIND_CJK_MAIN_1CHAR;
            mix_mark_pos_v020(&mut mark_sig, (cp & 0xFFFF) as u16, atom_idx);
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_pos_v020(
                    &mut mark_sig,
                    if acc != 0 { acc as u16 } else { 1 },
                    atom_idx,
                );
            }
            continue;
        }
        if (EXTA_START..=EXTA_END).contains(&cp) {
            let rad8 = aux.lookup_exta_rad(cp);
            let off13 = cp - EXTA_START;
            let hi7 = ((off13 >> 6) & 0x7F) as u8;
            let lo6 = (off13 & 0x3F) as u8;
            push_unit(&[TAG_CJK_RAD, rad8]);
            push_unit(&[TAG_CJK_EXTA_HI, hi7]);
            push_unit(&[TAG_CJK_EXTA_LO, lo6]);
            let atom_idx = n_semantic_atoms;
            n_semantic_atoms += 1;
            first_atom_kind = KIND_CJK_EXTA_1CHAR;
            mix_mark_pos_v020(&mut mark_sig, (cp & 0xFFFF) as u16, atom_idx);
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_pos_v020(
                    &mut mark_sig,
                    if acc != 0 { acc as u16 } else { 1 },
                    atom_idx,
                );
            }
            continue;
        }
        if (0x0900..=0x0D7F).contains(&cp) {
            let blk4 = (((cp - 0x0900) >> 7) + 1) as u16;
            if cp == 0x09CE {
                push_unit(&[TAG_BRAHMIC, 0x24]);
                push_unit(&[TAG_BRAHMIC, 0x4D]);
                mix_mark_pos_v020(
                    &mut mark_sig,
                    (blk4 << 8) | (mark_atom_hash8(0x09CE) as u16),
                    n_semantic_atoms,
                );
                n_semantic_atoms += 2;
                i += 1;
                continue;
            }
            if let Some(cb) = malayalam_chillu_base(cp) {
                push_unit(&[TAG_BRAHMIC, cb]);
                push_unit(&[TAG_BRAHMIC, 0x4D]);
                mix_mark_pos_v020(
                    &mut mark_sig,
                    (blk4 << 8) | (mark_atom_hash8(cp) as u16),
                    n_semantic_atoms,
                );
                n_semantic_atoms += 2;
                i += 1;
                continue;
            }
            if (cp & 0x7F) == 0x3C {
                mix_mark_pos_v020(
                    &mut mark_sig,
                    (blk4 << 8) | (mark_atom_hash8(0x093C) as u16),
                    n_semantic_atoms,
                );
                i += 1;
                continue;
            }
            let (base_cp, mut acc, mut had_m) = match aux.lookup_nfd(cp) {
                Some((b, mk)) => (b, mk, true),
                None => (cp, 0u8, false),
            };
            i += 1;
            while i < n && (0x0900..=0x0D7F).contains(&low_cps[i]) && (low_cps[i] & 0x7F) == 0x3C {
                acc = acc.wrapping_add(mark_atom_hash8(0x093C));
                had_m = true;
                i += 1;
            }
            push_unit(&[TAG_BRAHMIC, (base_cp & 0x7F) as u8]);
            let mark_val = (blk4 << 8)
                | (if had_m {
                    if acc != 0 {
                        acc as u16
                    } else {
                        1
                    }
                } else {
                    0
                });
            mix_mark_pos_v020(&mut mark_sig, mark_val, n_semantic_atoms);
            n_semantic_atoms += 1;
            first_atom_kind = KIND_GENERAL;
            continue;
        }
        if cp == 0x0640 {
            mix_mark_pos_v020(
                &mut mark_sig,
                mark_atom_hash8(0x0640) as u16,
                n_semantic_atoms,
            );
            i += 1;
            continue;
        }
        if is_non_brahmic_mn(cp) {
            let mut acc: u8 = 0;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                i += 1;
            }
            mix_mark_pos_v020(
                &mut mark_sig,
                if acc != 0 { acc as u16 } else { 1 },
                n_semantic_atoms,
            );
            continue;
        }

        let (mut base_cp, mut acc, mut had_m) = match aux.lookup_nfd(cp) {
            Some((b, mk)) => (b, mk, true),
            None => (cp, 0u8, false),
        };
        if let Some((ab_b, ab_t)) = abjad_canon(base_cp) {
            base_cp = ab_b;
            acc = acc.wrapping_add(ab_t);
            had_m = true;
        }
        i += 1;
        while i < n && is_non_brahmic_mn(low_cps[i]) {
            acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
            had_m = true;
            i += 1;
        }
        let mut u8_tmp = [0u8; 4];
        let nb = encode_utf8_cp(base_cp, &mut u8_tmp);
        push_unit(&u8_tmp[..nb]);
        if had_m {
            mix_mark_pos_v020(
                &mut mark_sig,
                if acc != 0 { acc as u16 } else { 1 },
                n_semantic_atoms,
            );
        }
        n_semantic_atoms += 1;
        first_atom_kind = KIND_GENERAL;
    }

    let atom_kind = if n_semantic_atoms == 1 {
        first_atom_kind
    } else {
        KIND_GENERAL
    };
    (mark_sig, atom_kind)
}

/// Compute v0.2.0 `(ngrams12, ng_sign12)` matching `u2_compute_ngrams12_v020` bit-for-bit
/// (preserving Bidi/BOM Cf positions during `u2_decompose_low_cps_v020` before skipping them).
pub fn u2_ngrams12_v020(
    token: &str,
    aux: &U2AuxView<'_>,
    ngram_modulo: u32,
    scratch: &mut U2Scratch,
) -> ([u16; 12], u16) {
    let mut low_len = 0usize;
    let mut decomp_overflow = false;
    let mut lb = [0u32; 2];

    for ch in token.chars() {
        let cp = ch as u32;
        let cnt = lowercase_cp_u15(cp, &mut lb);
        if !decomp_overflow && low_len + cnt <= 96 {
            for &lcp in &lb[..cnt] {
                scratch.low_cps[low_len] = lcp;
                low_len += 1;
            }
        } else {
            decomp_overflow = true;
        }
    }

    if !decomp_overflow {
        let mut raw_len = 0usize;
        let mut num_units = 0usize;
        scratch.offs[0] = 0;
        let mut unit_overflow = false;

        let (mark_sig, atom_kind) =
            u2_decompose_low_cps_v020(&scratch.low_cps[..low_len], aux, |sl| {
                if !unit_overflow && raw_len + sl.len() <= scratch.raw.len() && num_units < 384 {
                    scratch.raw[raw_len..raw_len + sl.len()].copy_from_slice(sl);
                    raw_len += sl.len();
                    num_units += 1;
                    scratch.offs[num_units] = raw_len as u16;
                } else {
                    unit_overflow = true;
                }
            });

        if !unit_overflow {
            return u2_finish_ngrams12_v020_u16offs(
                &scratch.raw[..raw_len],
                &scratch.offs[..=num_units],
                num_units,
                mark_sig,
                atom_kind,
                ngram_modulo,
            );
        }
    }

    // Exact unbounded fallback for >96-codepoint tokens
    let mut low_vec = Vec::with_capacity(token.len());
    for ch in token.chars() {
        let cnt = lowercase_cp_u15(ch as u32, &mut lb);
        for &c in &lb[..cnt] {
            low_vec.push(c);
        }
    }
    let mut raw_vec = Vec::with_capacity(low_vec.len() * 3);
    let mut offs_vec = Vec::with_capacity(low_vec.len() * 3 + 1);
    offs_vec.push(0usize);
    let (mark_sig, _) = u2_decompose_low_cps_v020(&low_vec, aux, |sl| {
        raw_vec.extend_from_slice(sl);
        offs_vec.push(raw_vec.len());
    });
    let m = offs_vec.len() - 1;
    u2_finish_ngrams12_v020_usizeoffs(&raw_vec, &offs_vec, m, mark_sig, ngram_modulo)
}

/// Shared 12-gram slot projector over decomposed unit slice `(raw, offs, m, mark_sig, atom_kind)`.
#[inline]
pub fn u2_finish_ngrams12_u16offs(
    raw: &[u8],
    offs: &[u16],
    m: usize,
    mark_sig: u32,
    atom_kind: u8,
    ngram_modulo: u32,
) -> [u16; 12] {
    u2_finish_ngrams12_core(raw, offs, m, mark_sig, atom_kind, ngram_modulo).0
}

fn u2_finish_ngrams12_usizeoffs(
    raw: &[u8],
    offs: &[usize],
    m: usize,
    mark_sig: u32,
    ngram_modulo: u32,
) -> [u16; 12] {
    u2_finish_ngrams12_core(raw, offs, m, mark_sig, KIND_GENERAL, ngram_modulo).0
}

/// Decompose a `low_cps` slice using `U2AuxView` into `push_unit` callbacks, returning `(mark_sig, atom_kind)`.
fn u2_decompose_low_cps(
    low_cps: &[u32],
    aux: &U2AuxView<'_>,
    mut push_unit: impl FnMut(&[u8]),
) -> (u32, u8) {
    let mut mark_sig: u32 = 0;
    let mut n_semantic_atoms: usize = 0;
    let mut first_atom_kind: u8 = KIND_GENERAL;
    let n = low_cps.len();
    let mut i = 0usize;

    while i < n {
        let cp = low_cps[i];
        if is_bidi_or_bom_cf(cp) {
            i += 1;
            continue;
        }
        if cp == 0x200C || cp == 0x200D {
            mix_mark_u2(&mut mark_sig, mark_atom_hash8(cp) as u32);
            i += 1;
            continue;
        }
        if (0xAC00..=0xD7A3).contains(&cp) {
            let s = cp - 0xAC00;
            let l_id = (s / 588) as u8;
            let v_id = ((s % 588) / 28) as u8;
            let t_id = (s % 28) as u8;
            push_unit(&[TAG_HANGUL_L, l_id]);
            push_unit(&[TAG_HANGUL_V, v_id]);
            push_unit(&[TAG_HANGUL_T, t_id]);
            n_semantic_atoms += 1;
            first_atom_kind = KIND_HANGUL_1SYL;
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            }
            continue;
        }
        if (0x1100..=0x1112).contains(&cp)
            && (i + 1) < n
            && (0x1161..=0x1175).contains(&low_cps[i + 1])
        {
            let l_id = (cp - 0x1100) as u8;
            let v_id = (low_cps[i + 1] - 0x1161) as u8;
            i += 2;
            let t_id = if i < n && (0x11A8..=0x11C2).contains(&low_cps[i]) {
                let tv = (low_cps[i] - 0x11A7) as u8;
                i += 1;
                tv
            } else {
                0
            };
            push_unit(&[TAG_HANGUL_L, l_id]);
            push_unit(&[TAG_HANGUL_V, v_id]);
            push_unit(&[TAG_HANGUL_T, t_id]);
            n_semantic_atoms += 1;
            first_atom_kind = KIND_HANGUL_1SYL;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            }
            continue;
        }
        if (CJK_START..=CJK_END).contains(&cp) {
            let (rad8, phon7, dis5) = aux.lookup_cjk(cp);
            push_unit(&[TAG_CJK_RAD, rad8]);
            push_unit(&[TAG_CJK_PHON, phon7]);
            push_unit(&[TAG_CJK_DIS, dis5]);
            n_semantic_atoms += 1;
            first_atom_kind = KIND_CJK_MAIN_1CHAR;
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            }
            continue;
        }
        if (EXTA_START..=EXTA_END).contains(&cp) {
            let rad8 = aux.lookup_exta_rad(cp);
            let off13 = cp - EXTA_START;
            let hi7 = ((off13 >> 6) & 0x7F) as u8;
            let lo6 = (off13 & 0x3F) as u8;
            push_unit(&[TAG_CJK_RAD, rad8]);
            push_unit(&[TAG_CJK_EXTA_HI, hi7]);
            push_unit(&[TAG_CJK_EXTA_LO, lo6]);
            n_semantic_atoms += 1;
            first_atom_kind = KIND_CJK_EXTA_1CHAR;
            i += 1;
            let mut acc: u8 = 0;
            let mut had_m = false;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                had_m = true;
                i += 1;
            }
            if had_m {
                mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            }
            continue;
        }
        if (0x0900..=0x0D7F).contains(&cp) {
            if cp == 0x09CE {
                push_unit(&[TAG_BRAHMIC, 0x24]);
                push_unit(&[TAG_BRAHMIC, 0x4D]);
                mix_mark_u2(&mut mark_sig, mark_atom_hash8(0x09CE) as u32);
                n_semantic_atoms += 2;
                i += 1;
                continue;
            }
            if let Some(cb) = malayalam_chillu_base(cp) {
                push_unit(&[TAG_BRAHMIC, cb]);
                push_unit(&[TAG_BRAHMIC, 0x4D]);
                mix_mark_u2(&mut mark_sig, mark_atom_hash8(cp) as u32);
                n_semantic_atoms += 2;
                i += 1;
                continue;
            }
            if (cp & 0x7F) == 0x3C {
                mix_mark_u2(&mut mark_sig, mark_atom_hash8(0x093C) as u32);
                i += 1;
                continue;
            }
            let (base_cp, mut acc, mut had_m) = match aux.lookup_nfd(cp) {
                Some((b, mk)) => (b, mk, true),
                None => (cp, 0u8, false),
            };
            i += 1;
            while i < n && (0x0900..=0x0D7F).contains(&low_cps[i]) && (low_cps[i] & 0x7F) == 0x3C {
                acc = acc.wrapping_add(mark_atom_hash8(0x093C));
                had_m = true;
                i += 1;
            }
            push_unit(&[TAG_BRAHMIC, (base_cp & 0x7F) as u8]);
            if had_m {
                mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            }
            n_semantic_atoms += 1;
            first_atom_kind = KIND_GENERAL;
            continue;
        }
        if cp == 0x0640 {
            mix_mark_u2(&mut mark_sig, mark_atom_hash8(0x0640) as u32);
            i += 1;
            continue;
        }
        if is_non_brahmic_mn(cp) {
            let mut acc: u8 = 0;
            while i < n && is_non_brahmic_mn(low_cps[i]) {
                acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
                i += 1;
            }
            mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
            continue;
        }

        let (mut base_cp, mut acc, mut had_m) = match aux.lookup_nfd(cp) {
            Some((b, mk)) => (b, mk, true),
            None => (cp, 0u8, false),
        };
        if let Some((ab_b, ab_t)) = abjad_canon(base_cp) {
            base_cp = ab_b;
            acc = acc.wrapping_add(ab_t);
            had_m = true;
        }
        i += 1;
        while i < n && is_non_brahmic_mn(low_cps[i]) {
            acc = acc.wrapping_add(mark_atom_hash8(low_cps[i]));
            had_m = true;
            i += 1;
        }
        let mut u8_tmp = [0u8; 4];
        let nb = encode_utf8_cp(base_cp, &mut u8_tmp);
        push_unit(&u8_tmp[..nb]);
        if had_m {
            mix_mark_u2(&mut mark_sig, if acc != 0 { acc as u32 } else { 1 });
        }
        n_semantic_atoms += 1;
        first_atom_kind = KIND_GENERAL;
    }

    let atom_kind = if n_semantic_atoms == 1 {
        first_atom_kind
    } else {
        KIND_GENERAL
    };
    (mark_sig, atom_kind)
}

/// Compute `h64` AND `12` `U2-Stem v2` n-grams in a single pass with zero heap allocation for `<= 96` codepoints.
pub fn u2_hash_and_ngrams12(
    token: &str,
    aux: &U2AuxView<'_>,
    ngram_modulo: u32,
    scratch: &mut U2Scratch,
) -> (u64, [u16; 12]) {
    let mut h = FNV64_OFFSET;
    let mut low_len = 0usize;
    let mut overflow = false;
    let mut lb = [0u32; 2];
    let mut u8_buf = [0u8; 4];

    for ch in token.chars() {
        let cp = ch as u32;
        let is_cf = is_bidi_or_bom_cf(cp);
        let cnt = lowercase_cp_u15(cp, &mut lb);
        if !is_cf {
            for &lcp in &lb[..cnt] {
                let nb = encode_utf8_cp(lcp, &mut u8_buf);
                for &b in &u8_buf[..nb] {
                    h = (h ^ (b as u64)).wrapping_mul(FNV64_PRIME);
                }
            }
        }
        if !overflow && low_len + cnt <= 96 {
            for &lcp in &lb[..cnt] {
                scratch.low_cps[low_len] = lcp;
                low_len += 1;
            }
        } else {
            overflow = true;
        }
    }

    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    let h64 = h ^ (h >> 31);

    if !overflow {
        let mut raw_len = 0usize;
        let mut num_units = 0usize;
        scratch.offs[0] = 0;
        let mut unit_overflow = false;

        let (mark_sig, atom_kind) = u2_decompose_low_cps(&scratch.low_cps[..low_len], aux, |sl| {
            if !unit_overflow && raw_len + sl.len() <= scratch.raw.len() && num_units < 384 {
                scratch.raw[raw_len..raw_len + sl.len()].copy_from_slice(sl);
                raw_len += sl.len();
                num_units += 1;
                scratch.offs[num_units] = raw_len as u16;
            } else {
                unit_overflow = true;
            }
        });

        if !unit_overflow {
            let ngs = u2_finish_ngrams12_u16offs(
                &scratch.raw[..raw_len],
                &scratch.offs[..=num_units],
                num_units,
                mark_sig,
                atom_kind,
                ngram_modulo,
            );
            return (h64, ngs);
        }
    }

    // Exact unbounded fallback for pathological >96-codepoint tokens
    let mut low_vec = Vec::with_capacity(token.len());
    for ch in token.chars() {
        let cnt = lowercase_cp_u15(ch as u32, &mut lb);
        for &c in &lb[..cnt] {
            low_vec.push(c);
        }
    }
    let mut raw_vec = Vec::with_capacity(low_vec.len() * 3);
    let mut offs_vec = Vec::with_capacity(low_vec.len() * 3 + 1);
    offs_vec.push(0usize);
    let (mark_sig, _) = u2_decompose_low_cps(&low_vec, aux, |sl| {
        raw_vec.extend_from_slice(sl);
        offs_vec.push(raw_vec.len());
    });
    let m = offs_vec.len() - 1;
    let ngs = u2_finish_ngrams12_usizeoffs(&raw_vec, &offs_vec, m, mark_sig, ngram_modulo);
    (h64, ngs)
}

fn first_visible_cp(token: &str) -> u32 {
    for ch in token.chars() {
        let cp = ch as u32;
        if !is_bidi_or_bom_cf(cp) {
            return cp;
        }
    }
    token.chars().next().map(|c| c as u32).unwrap_or(0)
}

pub fn u2_compute_ortho12(
    token: &str,
    has_internal_conn: bool,
    preceded_by_nl_or_colon: bool,
    is_punct: bool,
) -> u16 {
    if is_punct {
        let psub = punct_subclass_u2(first_visible_cp(token));
        return (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
    }

    let mut n_cyr_plain = 0u32;
    let mut n_cyr_ext = 0u32;
    let mut n_lat_ascii = 0u32;
    let mut n_lat_dia = 0u32;
    let mut n_hanzi = 0u32;
    let mut n_hangul = 0u32;
    let mut n_kana = 0u32;
    let mut n_arab = 0u32;
    let mut n_heb = 0u32;
    let mut n_indic_m80 = 0u32;
    let mut n_se_abugida = 0u32;
    let mut n_other_alpha = 0u32;
    let mut n_ascii_digit = 0u32;
    let mut n_uni_digit = 0u32;
    let mut n_upper = 0u32;
    let mut n_lower = 0u32;
    let mut n_base_chars = 0u32;
    let mut has_comb_dia = false;
    let mut has_rtl_mn = false;
    let mut first_alpha_seen = false;
    let mut first_alpha_upper = false;
    let mut upper_after_non_conn = false;
    let mut prev_was_conn = false;

    for ch in token.chars() {
        let cp = ch as u32;
        if is_bidi_or_bom_cf(cp) || cp == 0x200C || cp == 0x200D || cp == 0x0640 {
            continue;
        }
        if !((0x0900..=0x0D7F).contains(&cp)
            || (0x0E00..=0x0EFF).contains(&cp)
            || (0x1000..=0x109F).contains(&cp)
            || (0x1780..=0x17FF).contains(&cp))
            && is_mn_u2(cp)
        {
            if (0x0591..=0x05C7).contains(&cp)
                || (0x0610..=0x061A).contains(&cp)
                || (0x064B..=0x06ED).contains(&cp)
            {
                if !(0x0653..=0x0655).contains(&cp) {
                    has_rtl_mn = true;
                }
            } else {
                has_comb_dia = true;
            }
            continue;
        }
        if (0x0900..=0x0D7F).contains(&cp) && (is_mn_u2(cp) || is_mc_u2(cp)) {
            if is_mc_u2(cp) {
                n_base_chars += 1;
            }
            n_indic_m80 += 1;
            prev_was_conn = false;
            continue;
        }
        if ((0x0E00..=0x0EFF).contains(&cp)
            || (0x1000..=0x109F).contains(&cp)
            || (0x1780..=0x17FF).contains(&cp))
            && (is_mn_u2(cp) || is_mc_u2(cp))
        {
            if is_mc_u2(cp) {
                n_base_chars += 1;
            }
            n_se_abugida += 1;
            prev_was_conn = false;
            continue;
        }
        if (0x1160..=0x11FF).contains(&cp) {
            n_hangul += 1;
            prev_was_conn = false;
            continue;
        }

        n_base_chars += 1;
        if is_cjk_hanzi_cp(cp) {
            n_hanzi += 1;
            first_alpha_seen = true;
            prev_was_conn = false;
            continue;
        }

        let is_al = is_alpha_u2(cp);
        let is_dg = is_nd_u2(cp);
        let is_up = is_upper_u2(cp);
        let is_lo = is_lower_u2(cp);

        if is_al {
            if (0x0410..=0x044F).contains(&cp) {
                n_cyr_plain += 1;
            } else if (0x0400..=0x052F).contains(&cp)
                || (0x2DE0..=0x2DFF).contains(&cp)
                || (0xA640..=0xA69F).contains(&cp)
                || (0x1C80..=0x1C8F).contains(&cp)
            {
                n_cyr_ext += 1;
            } else if (0x41..=0x5A).contains(&cp) || (0x61..=0x7A).contains(&cp) {
                n_lat_ascii += 1;
            } else if (0x00C0..=0x02AF).contains(&cp)
                || (0x1E00..=0x1EFF).contains(&cp)
                || (0x2C60..=0x2C7F).contains(&cp)
                || (0xA720..=0xA7FF).contains(&cp)
            {
                n_lat_dia += 1;
            } else if (0xAC00..=0xD7A3).contains(&cp)
                || (0x1100..=0x115F).contains(&cp)
                || (0x3130..=0x318F).contains(&cp)
                || (0xA960..=0xA97F).contains(&cp)
                || (0xD7B0..=0xD7FF).contains(&cp)
            {
                n_hangul += 1;
            } else if (0x3040..=0x30FF).contains(&cp)
                || (0x31F0..=0x31FF).contains(&cp)
                || (0xFF65..=0xFF9F).contains(&cp)
            {
                n_kana += 1;
            } else if (0x0600..=0x06FF).contains(&cp)
                || (0x0750..=0x077F).contains(&cp)
                || (0x08A0..=0x08FF).contains(&cp)
                || (0xFB50..=0xFDFF).contains(&cp)
                || (0xFE70..=0xFEFF).contains(&cp)
            {
                n_arab += 1;
            } else if (0x0590..=0x05FF).contains(&cp) || (0xFB1D..=0xFB4F).contains(&cp) {
                n_heb += 1;
            } else if (0x0900..=0x0D7F).contains(&cp) {
                n_indic_m80 += 1;
            } else if (0x0E00..=0x0EFF).contains(&cp)
                || (0x1000..=0x109F).contains(&cp)
                || (0x1780..=0x17FF).contains(&cp)
            {
                n_se_abugida += 1;
            } else {
                n_other_alpha += 1;
            }

            if is_up {
                n_upper += 1;
            } else if is_lo {
                n_lower += 1;
            }
            if !first_alpha_seen {
                first_alpha_seen = true;
                first_alpha_upper = is_up;
            } else if is_up && !prev_was_conn {
                upper_after_non_conn = true;
            }
            prev_was_conn = false;
        } else if is_dg {
            if (0x30..=0x39).contains(&cp) {
                n_ascii_digit += 1;
            } else {
                n_uni_digit += 1;
            }
            prev_was_conn = false;
        } else {
            prev_was_conn = matches!(
                cp,
                0x002D | 0x0027 | 0x2011 | 0x2019 | 0x02BC | 0x00B7 | 0x05BE
            );
        }
    }

    let n_cyr = n_cyr_plain + n_cyr_ext;
    let n_lat = n_lat_ascii + n_lat_dia;
    let n_cjk = n_hanzi + n_hangul + n_kana;
    let n_rtl = n_arab + n_heb;
    let n_abug = n_indic_m80 + n_se_abugida + n_other_alpha;
    let total_alpha = n_cyr + n_lat + n_cjk + n_rtl + n_abug;
    let total_digit = n_ascii_digit + n_uni_digit;

    if total_alpha == 0 && total_digit == 0 {
        let psub = punct_subclass_u2(first_visible_cp(token));
        return (psub << 6) | ((preceded_by_nl_or_colon as u16) << 11);
    }

    let (script_major, script_sub): (u16, u16) = if total_alpha == 0 {
        (3, if n_uni_digit == 0 { 0 } else { 1 })
    } else if total_digit > 0 {
        (4, 0)
    } else if n_cyr == total_alpha {
        (1, if n_cyr_ext > 0 || has_comb_dia { 1 } else { 0 })
    } else if n_lat == total_alpha {
        (2, if n_lat_dia > 0 || has_comb_dia { 1 } else { 0 })
    } else if n_cjk == total_alpha {
        let sub = if n_hanzi > 0 && n_kana > 0 {
            3
        } else if n_hangul > 0 && n_hanzi == 0 && n_kana == 0 {
            1
        } else if n_kana > 0 && n_hanzi == 0 && n_hangul == 0 {
            2
        } else if n_hanzi > 0 && n_hangul == 0 {
            0
        } else {
            4
        };
        (5, sub)
    } else if n_rtl == total_alpha {
        let sub = if n_heb > 0 && n_arab == 0 {
            if has_rtl_mn {
                3
            } else {
                1
            }
        } else if has_rtl_mn {
            2
        } else {
            0
        };
        (6, sub)
    } else if n_abug == total_alpha {
        let sub = if n_indic_m80 == total_alpha {
            0
        } else if n_se_abugida == total_alpha {
            1
        } else {
            2
        };
        (7, sub)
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

    let len_ge5 = if n_base_chars >= 5 { 1u16 } else { 0u16 };
    casing
        | (script_major << 3)
        | (script_sub << 6)
        | ((has_internal_conn as u16) << 9)
        | (len_ge5 << 10)
        | ((preceded_by_nl_or_colon as u16) << 11)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngrams12_u16_and_usize_offset_parity() {
        let modulo = 65_535u32;
        for m in [0usize, 1, 2, 3, 4, 8, 15] {
            let mut raw = Vec::new();
            let mut offs_u16 = vec![0u16];
            let mut offs_usize = vec![0usize];
            for k in 0..m {
                raw.push(b'a' + (k % 26) as u8);
                if k % 3 == 1 {
                    raw.push(b'0' + (k % 10) as u8);
                }
                offs_u16.push(raw.len() as u16);
                offs_usize.push(raw.len());
            }
            for mark_sig in [0u32, 0x0102_0304] {
                let (v020_u16, sgn_u16) = u2_finish_ngrams12_v020_u16offs(
                    &raw,
                    &offs_u16,
                    m,
                    mark_sig,
                    KIND_GENERAL,
                    modulo,
                );
                let (v020_us, sgn_us) =
                    u2_finish_ngrams12_v020_usizeoffs(&raw, &offs_usize, m, mark_sig, modulo);
                assert_eq!((v020_u16, sgn_u16), (v020_us, sgn_us));

                let u2_u16 =
                    u2_finish_ngrams12_u16offs(&raw, &offs_u16, m, mark_sig, KIND_GENERAL, modulo);
                let u2_us = u2_finish_ngrams12_usizeoffs(&raw, &offs_usize, m, mark_sig, modulo);
                assert_eq!(u2_u16, u2_us);
                assert_eq!(u2_u16, v020_u16);
            }
        }
    }
}
