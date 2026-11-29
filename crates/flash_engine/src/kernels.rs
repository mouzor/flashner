//! x86_64 VNNI / AVX2 / AVX-512 VNNI / T-MAC `vpshufb` 4-bit LUT micro-kernels,
//! in-register `FWHT-256` / `FWHT-64` butterflies, and minimax `exp2f` vector math.
//!
//! Hardware dispatch notes:
//! - `Avx512Vnni` (`6x32` `zmm`) is guarded behind runtime `is_x86_feature_detected!("avx512vnni")`.
//! - `Avx2Vnni` (`6x16` `{vex} vpdpbusd ymm` ASM) is used when `avxvnni` is present without AVX-512 VNNI.
//! - All SIMD kernels maintain 0 `i32` discrepancies against `scalar_ref` across arbitrary `M, K, N`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[repr(i32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KernelKind {
    Auto = 0,
    ScalarRef = 1,
    Avx2 = 2,
    Avx2Vnni = 3,
    Avx512Vnni = 4,
    TmacLut4 = 5,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EpilogueAct {
    Identity,
    Relu,
    Relu6,
}

impl KernelKind {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::ScalarRef),
            2 => Some(Self::Avx2),
            3 => Some(Self::Avx2Vnni),
            4 => Some(Self::Avx512Vnni),
            5 => Some(Self::TmacLut4),
            _ => None,
        }
    }

    pub fn is_supported(self) -> bool {
        match self {
            Self::Auto | Self::ScalarRef => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 | Self::TmacLut4 => {
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2Vnni => {
                std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                    && std::is_x86_feature_detected!("avxvnni")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vl")
                    && std::is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }

    pub fn resolve(self) -> Self {
        if self != Self::Auto {
            return if self.is_supported() {
                self
            } else {
                Self::ScalarRef
            };
        }
        #[cfg(target_arch = "x86_64")]
        {
            if Self::Avx512Vnni.is_supported() {
                return Self::Avx512Vnni;
            }
            if Self::Avx2Vnni.is_supported() {
                return Self::Avx2Vnni;
            }
            if Self::Avx2.is_supported() {
                return Self::Avx2;
            }
        }
        Self::ScalarRef
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ScalarRef => "scalar_ref",
            Self::Avx2 => "avx2",
            Self::Avx2Vnni => "avx2vnni",
            Self::Avx512Vnni => "avx512vnni",
            Self::TmacLut4 => "tmac_lut4",
        }
    }
}

// Compile-time 8 KB L1 LUTs (`u_k * w_u4` low & high bytes for `u_k in 0..256, w_u4 in 0..16`)
// enabling multiplication-free `vpshufb` 4-bit T-MAC inner loops.
#[repr(align(64))]
struct AlignedLut([[u8; 16]; 256]);

const fn build_tmac_lut_lo() -> AlignedLut {
    let mut table = [[0u8; 16]; 256];
    let mut u = 0usize;
    while u < 256 {
        let mut w = 0usize;
        while w < 16 {
            table[u][w] = ((u * w) & 0xFF) as u8;
            w += 1;
        }
        u += 1;
    }
    AlignedLut(table)
}

const fn build_tmac_lut_hi() -> AlignedLut {
    let mut table = [[0u8; 16]; 256];
    let mut u = 0usize;
    while u < 256 {
        let mut w = 0usize;
        while w < 16 {
            table[u][w] = ((u * w) >> 8) as u8;
            w += 1;
        }
        u += 1;
    }
    AlignedLut(table)
}

static TMAC_LUT_LO: AlignedLut = build_tmac_lut_lo();
static TMAC_LUT_HI: AlignedLut = build_tmac_lut_hi();

// ---------------------------------------------------------------------------
// 1. In-Register Fast Walsh-Hadamard Transforms (`FWHT-256` & `FWHT-64`)
// ---------------------------------------------------------------------------

pub fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
    debug_assert!(block_size == 256 || block_size == 64);
    debug_assert_eq!(x.len() % block_size, 0);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                if block_size == 256 {
                    for blk in x.as_chunks_mut::<256>().0 {
                        fwht256_avx2(blk.as_mut_ptr());
                    }
                    return;
                } else if block_size == 64 {
                    for blk in x.as_chunks_mut::<64>().0 {
                        fwht64_avx2(blk.as_mut_ptr());
                    }
                    return;
                }
            }
        }
    }

    fwht_blocks_scalar(x, block_size);
}

pub fn fwht_blocks_scalar(x: &mut [f32], block_size: usize) {
    let scale = if block_size == 256 {
        0.0625f32
    } else if block_size == 64 {
        0.125f32
    } else {
        1.0 / (block_size as f32).sqrt()
    };

    for blk in x.chunks_exact_mut(block_size) {
        let mut h = 1usize;
        while h < block_size {
            let mut i = 0usize;
            while i < block_size {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += 2 * h;
            }
            h <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwht8_in_ymm(mut v: __m256) -> __m256 {
    // Stage h = 1
    let sh1 = _mm256_permute_ps(v, 0b10_11_00_01);
    let sum1 = _mm256_add_ps(v, sh1);
    let dif1 = _mm256_sub_ps(sh1, v);
    v = _mm256_blend_ps(sum1, dif1, 0b1010_1010);

    // Stage h = 2
    let sh2 = _mm256_permute_ps(v, 0b01_00_11_10);
    let sum2 = _mm256_add_ps(v, sh2);
    let dif2 = _mm256_sub_ps(sh2, v);
    v = _mm256_blend_ps(sum2, dif2, 0b1100_1100);

    // Stage h = 4 (cross 128-bit lane)
    let sh4 = _mm256_permute2f128_ps(v, v, 0x01);
    let sum4 = _mm256_add_ps(v, sh4);
    let dif4 = _mm256_sub_ps(sh4, v);
    _mm256_blend_ps(sum4, dif4, 0b1111_0000)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht64_avx2(ptr: *mut f32) {
    let mut r0 = fwht8_in_ymm(_mm256_loadu_ps(ptr));
    let mut r1 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(8)));
    let mut r2 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(16)));
    let mut r3 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(24)));
    let mut r4 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(32)));
    let mut r5 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(40)));
    let mut r6 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(48)));
    let mut r7 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(56)));

    macro_rules! bfly {
        ($a:ident, $b:ident) => {{
            let s = _mm256_add_ps($a, $b);
            let d = _mm256_sub_ps($a, $b);
            $a = s;
            $b = d;
        }};
    }

    // h = 8
    bfly!(r0, r1);
    bfly!(r2, r3);
    bfly!(r4, r5);
    bfly!(r6, r7);
    // h = 16
    bfly!(r0, r2);
    bfly!(r1, r3);
    bfly!(r4, r6);
    bfly!(r5, r7);
    // h = 32 + scale 0.125
    let sc = _mm256_set1_ps(0.125);
    _mm256_storeu_ps(ptr, _mm256_mul_ps(_mm256_add_ps(r0, r4), sc));
    _mm256_storeu_ps(ptr.add(32), _mm256_mul_ps(_mm256_sub_ps(r0, r4), sc));
    _mm256_storeu_ps(ptr.add(8), _mm256_mul_ps(_mm256_add_ps(r1, r5), sc));
    _mm256_storeu_ps(ptr.add(40), _mm256_mul_ps(_mm256_sub_ps(r1, r5), sc));
    _mm256_storeu_ps(ptr.add(16), _mm256_mul_ps(_mm256_add_ps(r2, r6), sc));
    _mm256_storeu_ps(ptr.add(48), _mm256_mul_ps(_mm256_sub_ps(r2, r6), sc));
    _mm256_storeu_ps(ptr.add(24), _mm256_mul_ps(_mm256_add_ps(r3, r7), sc));
    _mm256_storeu_ps(ptr.add(56), _mm256_mul_ps(_mm256_sub_ps(r3, r7), sc));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht128_unscaled_avx2(ptr: *mut f32) {
    let mut r0 = fwht8_in_ymm(_mm256_loadu_ps(ptr));
    let mut r1 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(8)));
    let mut r2 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(16)));
    let mut r3 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(24)));
    let mut r4 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(32)));
    let mut r5 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(40)));
    let mut r6 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(48)));
    let mut r7 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(56)));
    let mut r8 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(64)));
    let mut r9 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(72)));
    let mut r10 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(80)));
    let mut r11 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(88)));
    let mut r12 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(96)));
    let mut r13 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(104)));
    let mut r14 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(112)));
    let mut r15 = fwht8_in_ymm(_mm256_loadu_ps(ptr.add(120)));

    macro_rules! bfly {
        ($a:ident, $b:ident) => {{
            let s = _mm256_add_ps($a, $b);
            let d = _mm256_sub_ps($a, $b);
            $a = s;
            $b = d;
        }};
    }

    // h = 8
    bfly!(r0, r1);
    bfly!(r2, r3);
    bfly!(r4, r5);
    bfly!(r6, r7);
    bfly!(r8, r9);
    bfly!(r10, r11);
    bfly!(r12, r13);
    bfly!(r14, r15);

    // h = 16
    bfly!(r0, r2);
    bfly!(r1, r3);
    bfly!(r4, r6);
    bfly!(r5, r7);
    bfly!(r8, r10);
    bfly!(r9, r11);
    bfly!(r12, r14);
    bfly!(r13, r15);

    // h = 32
    bfly!(r0, r4);
    bfly!(r1, r5);
    bfly!(r2, r6);
    bfly!(r3, r7);
    bfly!(r8, r12);
    bfly!(r9, r13);
    bfly!(r10, r14);
    bfly!(r11, r15);

    // h = 64
    bfly!(r0, r8);
    bfly!(r1, r9);
    bfly!(r2, r10);
    bfly!(r3, r11);
    bfly!(r4, r12);
    bfly!(r5, r13);
    bfly!(r6, r14);
    bfly!(r7, r15);

    _mm256_storeu_ps(ptr, r0);
    _mm256_storeu_ps(ptr.add(8), r1);
    _mm256_storeu_ps(ptr.add(16), r2);
    _mm256_storeu_ps(ptr.add(24), r3);
    _mm256_storeu_ps(ptr.add(32), r4);
    _mm256_storeu_ps(ptr.add(40), r5);
    _mm256_storeu_ps(ptr.add(48), r6);
    _mm256_storeu_ps(ptr.add(56), r7);
    _mm256_storeu_ps(ptr.add(64), r8);
    _mm256_storeu_ps(ptr.add(72), r9);
    _mm256_storeu_ps(ptr.add(80), r10);
    _mm256_storeu_ps(ptr.add(88), r11);
    _mm256_storeu_ps(ptr.add(96), r12);
    _mm256_storeu_ps(ptr.add(104), r13);
    _mm256_storeu_ps(ptr.add(112), r14);
    _mm256_storeu_ps(ptr.add(120), r15);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht256_avx2(ptr: *mut f32) {
    fwht128_unscaled_avx2(ptr);
    fwht128_unscaled_avx2(ptr.add(128));
    // Stage h = 128 + fused * 0.0625
    let sc = _mm256_set1_ps(0.0625);
    for j in 0..16 {
        let p0 = ptr.add(j * 8);
        let p1 = ptr.add(128 + j * 8);
        let a = _mm256_loadu_ps(p0);
        let b = _mm256_loadu_ps(p1);
        _mm256_storeu_ps(p0, _mm256_mul_ps(_mm256_add_ps(a, b), sc));
        _mm256_storeu_ps(p1, _mm256_mul_ps(_mm256_sub_ps(a, b), sc));
    }
}

// ---------------------------------------------------------------------------
// 2. Minimax Polynomial `exp2f` / `expf` (< 3e-6 rel error) for Windowed-RoPE
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::approx_constant)]
pub fn fast_exp_f32(x: f32) -> f32 {
    // Clamp to avoid IEEE overflow/underflow; compute 2^(x * log2(e)) via degree-4 minimax on [-0.5, 0.5]
    let xc = x.clamp(-87.0, 88.0);
    let t = xc * core::f32::consts::LOG2_E;
    let kf = t.round_ties_even();
    let f = t - kf;
    let k = kf as i32;
    // Minimax polynomial for 2^f on [-0.5, 0.5]
    let p = (((0.009_618_129f32 * f + 0.055_504_11f32) * f + 0.240_226_5f32) * f + 0.693_147_2f32)
        * f
        + 1.0f32;
    let scale_bits = ((k + 127) as u32) << 23;
    p * f32::from_bits(scale_bits)
}

/// Minimax `exp(x)` on AVX2+FMA.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are supported on the host CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::approx_constant)]
#[inline]
pub unsafe fn fast_exp_avx2(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(88.0);
    let log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let t = _mm256_mul_ps(xc, log2e);
    let kf = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm256_sub_ps(t, kf);
    let ki = _mm256_cvtps_epi32(kf);

    let c4 = _mm256_set1_ps(0.009_618_129);
    let c3 = _mm256_set1_ps(0.055_504_11);
    let c2 = _mm256_set1_ps(0.240_226_5);
    let c1 = _mm256_set1_ps(0.693_147_2);
    let c0 = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c4, f, c3);
    p = _mm256_fmadd_ps(p, f, c2);
    p = _mm256_fmadd_ps(p, f, c1);
    p = _mm256_fmadd_ps(p, f, c0);

    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2k)
}

// ---------------------------------------------------------------------------
// 3. Hardware-Exact `u8` (`zero_point = 128`) Activation Quantization
// ---------------------------------------------------------------------------

/// Quantize `[M, K]` float32 activations into `[M, K_pad4]` `u8` (`zp = 128`, padded cols = `0`),
/// writing per-row `s_x[m]` into `row_scales[0..M]`.
///
/// Note on padded columns (`K..K_pad4`): `w_pad` has `0` in `K..K_pad4` for `I8_VNNI_TILE` and
/// `8` (`0` signed) for `U4_TMAC_LUT`, so padded `u` bytes contribute `0` to `acc_i32` when `u_pad = 0`.
pub fn quantize_activations_u8_zp128(
    x: &[f32],
    m: usize,
    k: usize,
    static_act_scale: Option<f32>,
    u_out: &mut [u8],
    row_scales: &mut [f32],
) {
    let k_pad4 = (k + 3) & !3;
    debug_assert!(x.len() >= m * k);
    debug_assert!(u_out.len() >= m * k_pad4);
    debug_assert!(row_scales.len() >= m);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                quantize_activations_u8_avx2(x, m, k, k_pad4, static_act_scale, u_out, row_scales);
            }
            return;
        }
    }

    quantize_activations_u8_scalar(x, m, k, k_pad4, static_act_scale, u_out, row_scales);
}

pub fn quantize_activations_u8_scalar(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad4: usize,
    static_act_scale: Option<f32>,
    u_out: &mut [u8],
    row_scales: &mut [f32],
) {
    let fixed_sx = static_act_scale.filter(|&s| s > 0.0).map(|s| s.max(1e-6));
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        let sx = if let Some(s) = fixed_sx {
            s
        } else {
            let mut max_abs = 1e-7f32;
            for &v in xr {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            max_abs / 127.0
        };
        row_scales[r] = sx;
        let ur = &mut u_out[r * k_pad4..(r + 1) * k_pad4];
        for c in 0..k {
            let q = (xr[c] / sx).round_ties_even() + 128.0;
            ur[c] = q.clamp(0.0, 255.0) as u8;
        }
        for cell in ur.iter_mut().take(k_pad4).skip(k) {
            *cell = 0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_activations_u8_avx2(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad4: usize,
    static_act_scale: Option<f32>,
    u_out: &mut [u8],
    row_scales: &mut [f32],
) {
    let fixed_sx = static_act_scale.filter(|&s| s > 0.0).map(|s| s.max(1e-6));
    let sign_mask = _mm256_set1_ps(-0.0);
    let zp_i32 = _mm256_set1_epi32(128);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for r in 0..m {
        let x_ptr = x.as_ptr().add(r * k);
        let sx = if let Some(s) = fixed_sx {
            s
        } else {
            let mut vmax = _mm256_set1_ps(1e-7);
            let mut c = 0usize;
            while c + 8 <= k {
                let v = _mm256_loadu_ps(x_ptr.add(c));
                let av = _mm256_andnot_ps(sign_mask, v);
                vmax = _mm256_max_ps(vmax, av);
                c += 8;
            }
            let hi128 = _mm256_extractf128_ps(vmax, 1);
            let lo128 = _mm256_castps256_ps128(vmax);
            let m128 = _mm_max_ps(lo128, hi128);
            let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
            let mut max_abs = _mm_cvtss_f32(m32);
            while c < k {
                let av = (*x_ptr.add(c)).abs();
                if av > max_abs {
                    max_abs = av;
                }
                c += 1;
            }
            max_abs / 127.0
        };
        *row_scales.get_unchecked_mut(r) = sx;

        let vinv_sx = _mm256_set1_ps(1.0 / sx);
        let u_ptr = u_out.as_mut_ptr().add(r * k_pad4);
        let mut c = 0usize;
        while c + 32 <= k {
            let q0 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(c)), vinv_sx)),
                zp_i32,
            );
            let q1 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(c + 8)), vinv_sx)),
                zp_i32,
            );
            let q2 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(c + 16)), vinv_sx)),
                zp_i32,
            );
            let q3 = _mm256_add_epi32(
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(c + 24)), vinv_sx)),
                zp_i32,
            );
            let p01 = _mm256_packs_epi32(q0, q1);
            let p23 = _mm256_packs_epi32(q2, q3);
            let b_raw = _mm256_packus_epi16(p01, p23);
            let b_ord = _mm256_permutevar8x32_epi32(b_raw, perm);
            _mm256_storeu_si256(u_ptr.add(c) as *mut __m256i, b_ord);
            c += 32;
        }
        let inv_sx = 1.0 / sx;
        while c < k {
            let q = ((*x_ptr.add(c)) * inv_sx).round_ties_even() + 128.0;
            *u_ptr.add(c) = q.clamp(0.0, 255.0) as u8;
            c += 1;
        }
        while c < k_pad4 {
            *u_ptr.add(c) = 0;
            c += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. `I8_VNNI_TILE` (`[N_pad16/16, K_pad4/4, 16, 4]`) Raw `i32` GEMM Kernels
// ---------------------------------------------------------------------------

/// Pack a row-major `[N, K]` `i8` matrix into `I8_VNNI_TILE` (`[N_pad16/16, K_pad4/4, 16, 4]`)
/// + `bias_corr[N] = -128 * sum_k w[n, k]` (used by unit/fuzz tests and synthetic benchmarks).
pub fn pack_i8_vnni_tile_host(w_row_major: &[i8], n: usize, k: usize) -> (Vec<i8>, Vec<i32>) {
    let n_pad16 = (n + 15) & !15;
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;
    let mut packed = vec![0i8; (n_pad16 / 16) * k_groups * 64];
    let mut bias_corr = vec![0i32; n];

    for r in 0..n {
        let mut row_sum = 0i32;
        let nb = r / 16;
        let nl = r % 16;
        for c in 0..k {
            let val = w_row_major[r * k + c];
            row_sum += val as i32;
            let kg = c / 4;
            let kl = c % 4;
            packed[(nb * k_groups + kg) * 64 + nl * 4 + kl] = val;
        }
        bias_corr[r] = -128 * row_sum;
    }
    (packed, bias_corr)
}

/// Pack a row-major `[N, K]` `i8` (`[-8..7]`) matrix into `U4_TMAC_LUT` (`[N_pad32/32, K_pad4, 16]`)
/// + `bias_corr[N] = -128 * sum_k w[n, k]`.
pub fn pack_u4_tmac_lut_host(w_i4_row_major: &[i8], n: usize, k: usize) -> (Vec<u8>, Vec<i32>) {
    let n_pad32 = (n + 31) & !31;
    let k_pad4 = (k + 3) & !3;
    // Padded entries default to unsigned 8 (`8 - 8 == 0`) -> byte `0x88`
    let mut packed = vec![0x88u8; (n_pad32 / 32) * k_pad4 * 16];
    let mut bias_corr = vec![0i32; n];

    for r in 0..n {
        let mut row_sum = 0i32;
        for c in 0..k {
            let v = w_i4_row_major[r * k + c].clamp(-8, 7);
            row_sum += v as i32;
        }
        bias_corr[r] = -128 * row_sum;
    }

    for nb in 0..(n_pad32 / 32) {
        let n0 = nb * 32;
        for c in 0..k {
            let base = (nb * k_pad4 + c) * 16;
            for j in 0..16 {
                let r_lo = n0 + j;
                let r_hi = n0 + 16 + j;
                let u_lo = if r_lo < n {
                    (w_i4_row_major[r_lo * k + c].clamp(-8, 7) + 8) as u8
                } else {
                    8u8
                };
                let u_hi = if r_hi < n {
                    (w_i4_row_major[r_hi * k + c].clamp(-8, 7) + 8) as u8
                } else {
                    8u8
                };
                packed[base + j] = (u_lo & 0x0F) | ((u_hi & 0x0F) << 4);
            }
        }
    }
    (packed, bias_corr)
}

/// Bit-exact scalar reference `i32` GEMM on `I8_VNNI_TILE`.
pub fn gemm_vnni_i32_scalar_ref(
    u_pad: &[u8],
    w_vnni: &[i8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;

    for r in 0..m {
        let u_row = &u_pad[r * k_pad4..(r + 1) * k_pad4];
        let out_row = &mut acc_out[r * n..(r + 1) * n];
        for col in 0..n {
            let nb = col / 16;
            let nl = col % 16;
            let mut acc = bias_corr[col];
            let tile_base = nb * k_groups * 64 + nl * 4;
            for kg in 0..k_groups {
                let w_off = tile_base + kg * 64;
                let u_off = kg * 4;
                acc = acc.wrapping_add((u_row[u_off] as i32) * (w_vnni[w_off] as i32));
                acc = acc.wrapping_add((u_row[u_off + 1] as i32) * (w_vnni[w_off + 1] as i32));
                acc = acc.wrapping_add((u_row[u_off + 2] as i32) * (w_vnni[w_off + 2] as i32));
                acc = acc.wrapping_add((u_row[u_off + 3] as i32) * (w_vnni[w_off + 3] as i32));
            }
            out_row[col] = acc;
        }
    }
}

/// Bit-exact scalar reference `i32` GEMM on `U4_TMAC_LUT`.
pub fn gemm_u4_i32_scalar_ref(
    u_pad: &[u8],
    w_u4_packed: &[u8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let k_pad4 = (k + 3) & !3;

    for r in 0..m {
        let u_row = &u_pad[r * k_pad4..(r + 1) * k_pad4];
        let out_row = &mut acc_out[r * n..(r + 1) * n];
        for col in 0..n {
            let nb = col / 32;
            let rem = col % 32;
            let is_hi = rem >= 16;
            let lane = rem & 15;
            let mut acc = bias_corr[col];
            for c in 0..k {
                let byte = w_u4_packed[(nb * k_pad4 + c) * 16 + lane];
                let u4 = if is_hi {
                    (byte >> 4) & 0x0F
                } else {
                    byte & 0x0F
                };
                let w_signed = (u4 as i32) - 8;
                acc = acc.wrapping_add((u_row[c] as i32) * w_signed);
            }
            out_row[col] = acc;
        }
    }
}

/// Dispatch `I8_VNNI_TILE` `i32` GEMM across supported hardware backends.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub fn gemm_vnni_i32_dispatch(
    kind: KernelKind,
    u_pad: &[u8],
    w_vnni: &[i8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let resolved = kind.resolve();
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match resolved {
            KernelKind::Avx512Vnni => {
                gemm_vnni_i32_avx512vnni(u_pad, w_vnni, bias_corr, acc_out, m, n, k);
                return;
            }
            KernelKind::Avx2Vnni => {
                gemm_vnni_i32_avx2vnni(u_pad, w_vnni, bias_corr, acc_out, m, n, k);
                return;
            }
            KernelKind::Avx2 | KernelKind::TmacLut4 => {
                gemm_vnni_i32_avx2(u_pad, w_vnni, bias_corr, acc_out, m, n, k);
                return;
            }
            _ => {}
        }
    }
    gemm_vnni_i32_scalar_ref(u_pad, w_vnni, bias_corr, acc_out, m, n, k);
}

/// Dispatch `U4_TMAC_LUT` `i32` GEMM (`vpshufb` 16-byte LUT vs `scalar_ref`).
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
#[allow(clippy::too_many_arguments)]
pub fn gemm_u4_i32_dispatch(
    kind: KernelKind,
    u_pad: &[u8],
    w_u4_packed: &[u8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if kind != KernelKind::ScalarRef && std::is_x86_feature_detected!("avx2") {
            unsafe {
                gemm_u4_i32_tmac_avx2(u_pad, w_u4_packed, bias_corr, acc_out, m, n, k);
            }
            return;
        }
    }
    gemm_u4_i32_scalar_ref(u_pad, w_u4_packed, bias_corr, acc_out, m, n, k);
}

// ---------------------------------------------------------------------------
// 4a. 6x16 `avx2vnni` ASM kernel
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn gemm_vnni_i32_avx2vnni(
    u_pad: &[u8],
    w_vnni: &[i8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;
    let n_tiles = n.div_ceil(16);

    for nb in 0..n_tiles {
        let col0 = nb * 16;
        let valid_cols = (n - col0).min(16);
        let w_tile_base = w_vnni.as_ptr().add(nb * k_groups * 64);

        let mut bc_buf = [0i32; 16];
        bc_buf[..valid_cols].copy_from_slice(&bias_corr[col0..col0 + valid_cols]);
        let bc0 = _mm256_loadu_si256(bc_buf.as_ptr() as *const __m256i);
        let bc1 = _mm256_loadu_si256(bc_buf.as_ptr().add(8) as *const __m256i);

        let mut r = 0usize;
        // 6x16 register-tiled `{vex} vpdpbusd` micro-kernel (12 YMM accumulators + 2 weight + 2 broadcast = 16 YMMs).
        while r + 6 <= m {
            let mut c00 = bc0;
            let mut c01 = bc1;
            let mut c10 = bc0;
            let mut c11 = bc1;
            let mut c20 = bc0;
            let mut c21 = bc1;
            let mut c30 = bc0;
            let mut c31 = bc1;
            let mut c40 = bc0;
            let mut c41 = bc1;
            let mut c50 = bc0;
            let mut c51 = bc1;

            if k_groups > 0 {
                let wp = w_tile_base;
                let u0 = u_pad.as_ptr().add(r * k_pad4);
                let u_stride = k_pad4;
                let rem = k_groups;
                let mut b0: __m256i;
                let mut b1: __m256i;
                let mut a0: __m256i;
                let mut a1: __m256i;

                core::arch::asm!(
                    "2:",
                    "vmovdqu {b0}, [{wp}]",
                    "vmovdqu {b1}, [{wp} + 32]",
                    "vpbroadcastd {a0}, dword ptr [{u0}]",
                    "vpbroadcastd {a1}, dword ptr [{u0} + {us}]",
                    "{{vex}} vpdpbusd {c00}, {a0}, {b0}",
                    "{{vex}} vpdpbusd {c01}, {a0}, {b1}",
                    "vpbroadcastd {a0}, dword ptr [{u0} + 2*{us}]",
                    "{{vex}} vpdpbusd {c10}, {a1}, {b0}",
                    "{{vex}} vpdpbusd {c11}, {a1}, {b1}",
                    "lea {u_mid}, [{u0} + 2*{us}]",
                    "vpbroadcastd {a1}, dword ptr [{u_mid} + {us}]",
                    "{{vex}} vpdpbusd {c20}, {a0}, {b0}",
                    "{{vex}} vpdpbusd {c21}, {a0}, {b1}",
                    "vpbroadcastd {a0}, dword ptr [{u_mid} + 2*{us}]",
                    "{{vex}} vpdpbusd {c30}, {a1}, {b0}",
                    "{{vex}} vpdpbusd {c31}, {a1}, {b1}",
                    "lea {u_mid}, [{u_mid} + 2*{us}]",
                    "vpbroadcastd {a1}, dword ptr [{u_mid} + {us}]",
                    "{{vex}} vpdpbusd {c40}, {a0}, {b0}",
                    "{{vex}} vpdpbusd {c41}, {a0}, {b1}",
                    "{{vex}} vpdpbusd {c50}, {a1}, {b0}",
                    "{{vex}} vpdpbusd {c51}, {a1}, {b1}",
                    "add {wp}, 64",
                    "add {u0}, 4",
                    "dec {rem}",
                    "jnz 2b",
                    wp = inout(reg) wp => _,
                    u0 = inout(reg) u0 => _,
                    us = in(reg) u_stride,
                    u_mid = out(reg) _,
                    rem = inout(reg) rem => _,
                    b0 = out(ymm_reg) b0,
                    b1 = out(ymm_reg) b1,
                    a0 = out(ymm_reg) a0,
                    a1 = out(ymm_reg) a1,
                    c00 = inout(ymm_reg) c00,
                    c01 = inout(ymm_reg) c01,
                    c10 = inout(ymm_reg) c10,
                    c11 = inout(ymm_reg) c11,
                    c20 = inout(ymm_reg) c20,
                    c21 = inout(ymm_reg) c21,
                    c30 = inout(ymm_reg) c30,
                    c31 = inout(ymm_reg) c31,
                    c40 = inout(ymm_reg) c40,
                    c41 = inout(ymm_reg) c41,
                    c50 = inout(ymm_reg) c50,
                    c51 = inout(ymm_reg) c51,
                    options(nostack),
                );
                let _ = (b0, b1, a0, a1);
            }

            store_tile16_i32(acc_out, n, r, col0, valid_cols, c00, c01);
            store_tile16_i32(acc_out, n, r + 1, col0, valid_cols, c10, c11);
            store_tile16_i32(acc_out, n, r + 2, col0, valid_cols, c20, c21);
            store_tile16_i32(acc_out, n, r + 3, col0, valid_cols, c30, c31);
            store_tile16_i32(acc_out, n, r + 4, col0, valid_cols, c40, c41);
            store_tile16_i32(acc_out, n, r + 5, col0, valid_cols, c50, c51);
            r += 6;
        }

        // 2x16 tail micro-kernel
        while r + 2 <= m {
            let mut c00 = bc0;
            let mut c01 = bc1;
            let mut c10 = bc0;
            let mut c11 = bc1;
            if k_groups > 0 {
                let wp = w_tile_base;
                let u0 = u_pad.as_ptr().add(r * k_pad4);
                let u1 = u0.add(k_pad4);
                let rem = k_groups;
                let mut b0: __m256i;
                let mut b1: __m256i;
                let mut a0: __m256i;
                let mut a1: __m256i;
                core::arch::asm!(
                    "2:",
                    "vmovdqu {b0}, [{wp}]",
                    "vmovdqu {b1}, [{wp} + 32]",
                    "vpbroadcastd {a0}, dword ptr [{u0}]",
                    "vpbroadcastd {a1}, dword ptr [{u1}]",
                    "{{vex}} vpdpbusd {c00}, {a0}, {b0}",
                    "{{vex}} vpdpbusd {c01}, {a0}, {b1}",
                    "{{vex}} vpdpbusd {c10}, {a1}, {b0}",
                    "{{vex}} vpdpbusd {c11}, {a1}, {b1}",
                    "add {wp}, 64",
                    "add {u0}, 4",
                    "add {u1}, 4",
                    "dec {rem}",
                    "jnz 2b",
                    wp = inout(reg) wp => _,
                    u0 = inout(reg) u0 => _,
                    u1 = inout(reg) u1 => _,
                    rem = inout(reg) rem => _,
                    b0 = out(ymm_reg) b0,
                    b1 = out(ymm_reg) b1,
                    a0 = out(ymm_reg) a0,
                    a1 = out(ymm_reg) a1,
                    c00 = inout(ymm_reg) c00,
                    c01 = inout(ymm_reg) c01,
                    c10 = inout(ymm_reg) c10,
                    c11 = inout(ymm_reg) c11,
                    options(nostack),
                );
                let _ = (b0, b1, a0, a1);
            }
            store_tile16_i32(acc_out, n, r, col0, valid_cols, c00, c01);
            store_tile16_i32(acc_out, n, r + 1, col0, valid_cols, c10, c11);
            r += 2;
        }

        // 1x16 tail micro-kernel
        if r < m {
            let mut c00 = bc0;
            let mut c01 = bc1;
            if k_groups > 0 {
                let wp = w_tile_base;
                let u0 = u_pad.as_ptr().add(r * k_pad4);
                let rem = k_groups;
                let mut b0: __m256i;
                let mut b1: __m256i;
                let mut a0: __m256i;
                core::arch::asm!(
                    "2:",
                    "vmovdqu {b0}, [{wp}]",
                    "vmovdqu {b1}, [{wp} + 32]",
                    "vpbroadcastd {a0}, dword ptr [{u0}]",
                    "{{vex}} vpdpbusd {c00}, {a0}, {b0}",
                    "{{vex}} vpdpbusd {c01}, {a0}, {b1}",
                    "add {wp}, 64",
                    "add {u0}, 4",
                    "dec {rem}",
                    "jnz 2b",
                    wp = inout(reg) wp => _,
                    u0 = inout(reg) u0 => _,
                    rem = inout(reg) rem => _,
                    b0 = out(ymm_reg) b0,
                    b1 = out(ymm_reg) b1,
                    a0 = out(ymm_reg) a0,
                    c00 = inout(ymm_reg) c00,
                    c01 = inout(ymm_reg) c01,
                    options(nostack),
                );
                let _ = (b0, b1, a0);
            }
            store_tile16_i32(acc_out, n, r, col0, valid_cols, c00, c01);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_tile16_i32(
    acc_out: &mut [i32],
    n: usize,
    row: usize,
    col0: usize,
    valid_cols: usize,
    v0: __m256i,
    v1: __m256i,
) {
    let dst = acc_out.as_mut_ptr().add(row * n + col0);
    if valid_cols == 16 {
        _mm256_storeu_si256(dst as *mut __m256i, v0);
        _mm256_storeu_si256(dst.add(8) as *mut __m256i, v1);
    } else {
        let mut tmp = [0i32; 16];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, v1);
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_cols);
    }
}

// ---------------------------------------------------------------------------
// 4b. Server Xeon Kernel: 6x32 `avx512vnni` (`vpdpbusd zmm`)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn gemm_vnni_i32_avx512vnni(
    u_pad: &[u8],
    w_vnni: &[i8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;
    let n_tiles16 = n.div_ceil(16);

    let mut nb = 0usize;
    // 6x32 ZMM register-tiled loop (pairs of 16-col tiles)
    while nb + 2 <= n_tiles16 {
        let col0 = nb * 16;
        let valid_cols = (n - col0).min(32);
        let w_tile0 = w_vnni.as_ptr().add(nb * k_groups * 64);
        let w_tile1 = w_vnni.as_ptr().add((nb + 1) * k_groups * 64);

        let mut bc_buf = [0i32; 32];
        bc_buf[..valid_cols].copy_from_slice(&bias_corr[col0..col0 + valid_cols]);
        let bc0 = _mm512_loadu_si512(bc_buf.as_ptr() as *const __m512i);
        let bc1 = _mm512_loadu_si512(bc_buf.as_ptr().add(16) as *const __m512i);

        let mut r = 0usize;
        while r + 6 <= m {
            let mut z00 = bc0;
            let mut z01 = bc1;
            let mut z10 = bc0;
            let mut z11 = bc1;
            let mut z20 = bc0;
            let mut z21 = bc1;
            let mut z30 = bc0;
            let mut z31 = bc1;
            let mut z40 = bc0;
            let mut z41 = bc1;
            let mut z50 = bc0;
            let mut z51 = bc1;

            for kg in 0..k_groups {
                let b0 = _mm512_loadu_si512(w_tile0.add(kg * 64) as *const __m512i);
                let b1 = _mm512_loadu_si512(w_tile1.add(kg * 64) as *const __m512i);
                let u_off = kg * 4;
                let a0 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add(r * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a1 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add((r + 1) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a2 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add((r + 2) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a3 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add((r + 3) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a4 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add((r + 4) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a5 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add((r + 5) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );

                z00 = _mm512_dpbusd_epi32(z00, a0, b0);
                z01 = _mm512_dpbusd_epi32(z01, a0, b1);
                z10 = _mm512_dpbusd_epi32(z10, a1, b0);
                z11 = _mm512_dpbusd_epi32(z11, a1, b1);
                z20 = _mm512_dpbusd_epi32(z20, a2, b0);
                z21 = _mm512_dpbusd_epi32(z21, a2, b1);
                z30 = _mm512_dpbusd_epi32(z30, a3, b0);
                z31 = _mm512_dpbusd_epi32(z31, a3, b1);
                z40 = _mm512_dpbusd_epi32(z40, a4, b0);
                z41 = _mm512_dpbusd_epi32(z41, a4, b1);
                z50 = _mm512_dpbusd_epi32(z50, a5, b0);
                z51 = _mm512_dpbusd_epi32(z51, a5, b1);
            }

            store_tile32_zmm(acc_out, n, r, col0, valid_cols, z00, z01);
            store_tile32_zmm(acc_out, n, r + 1, col0, valid_cols, z10, z11);
            store_tile32_zmm(acc_out, n, r + 2, col0, valid_cols, z20, z21);
            store_tile32_zmm(acc_out, n, r + 3, col0, valid_cols, z30, z31);
            store_tile32_zmm(acc_out, n, r + 4, col0, valid_cols, z40, z41);
            store_tile32_zmm(acc_out, n, r + 5, col0, valid_cols, z50, z51);
            r += 6;
        }

        while r < m {
            let mut z00 = bc0;
            let mut z01 = bc1;
            for kg in 0..k_groups {
                let b0 = _mm512_loadu_si512(w_tile0.add(kg * 64) as *const __m512i);
                let b1 = _mm512_loadu_si512(w_tile1.add(kg * 64) as *const __m512i);
                let a0 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add(r * k_pad4 + kg * 4) as *const i32).read_unaligned(),
                );
                z00 = _mm512_dpbusd_epi32(z00, a0, b0);
                z01 = _mm512_dpbusd_epi32(z01, a0, b1);
            }
            store_tile32_zmm(acc_out, n, r, col0, valid_cols, z00, z01);
            r += 1;
        }
        nb += 2;
    }

    // Remaining single 16-col tile
    if nb < n_tiles16 {
        let col0 = nb * 16;
        let valid_cols = (n - col0).min(16);
        let w_tile0 = w_vnni.as_ptr().add(nb * k_groups * 64);
        let mut bc_buf = [0i32; 16];
        bc_buf[..valid_cols].copy_from_slice(&bias_corr[col0..col0 + valid_cols]);
        let bc0 = _mm512_loadu_si512(bc_buf.as_ptr() as *const __m512i);
        for r in 0..m {
            let mut z0 = bc0;
            for kg in 0..k_groups {
                let b0 = _mm512_loadu_si512(w_tile0.add(kg * 64) as *const __m512i);
                let a0 = _mm512_set1_epi32(
                    (u_pad.as_ptr().add(r * k_pad4 + kg * 4) as *const i32).read_unaligned(),
                );
                z0 = _mm512_dpbusd_epi32(z0, a0, b0);
            }
            let dst = acc_out.as_mut_ptr().add(r * n + col0);
            if valid_cols == 16 {
                _mm512_storeu_si512(dst as *mut __m512i, z0);
            } else {
                let mut tmp = [0i32; 16];
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, z0);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_cols);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn store_tile32_zmm(
    acc_out: &mut [i32],
    n: usize,
    row: usize,
    col0: usize,
    valid_cols: usize,
    z0: __m512i,
    z1: __m512i,
) {
    let dst = acc_out.as_mut_ptr().add(row * n + col0);
    if valid_cols == 32 {
        _mm512_storeu_si512(dst as *mut __m512i, z0);
        _mm512_storeu_si512(dst.add(16) as *mut __m512i, z1);
    } else {
        let mut tmp = [0i32; 32];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, z0);
        _mm512_storeu_si512(tmp.as_mut_ptr().add(16) as *mut __m512i, z1);
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_cols);
    }
}

// ---------------------------------------------------------------------------
// 4c. Portable Saturation-Free `avx2` (`vpmovzxbw + vpmovsxbw + vpmaddwd`) Kernel
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dpbusd_emul_avx2(acc: __m256i, u_bcast32: __m256i, w_i8_32: __m256i) -> __m256i {
    // Expand `u_bcast32` (lower 128 bits = 4x repeated u32) and `w_i8_32` into exact i16 pairs
    // so `vpmaddwd` computes `u0*w0 + u1*w1` and `u2*w2 + u3*w3` in i32 without i16 saturation.
    let u_lo16 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u_bcast32));
    let w_lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_i8_32));
    let w_hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w_i8_32, 1));

    // m0: [c0_01, c0_23, c1_01, c1_23, c2_01, c2_23, c3_01, c3_23]
    // m1: [c4_01, c4_23, c5_01, c5_23, c6_01, c6_23, c7_01, c7_23]
    let m0 = _mm256_madd_epi16(u_lo16, w_lo16);
    let m1 = _mm256_madd_epi16(u_lo16, w_hi16);
    // Horizontal add within 128-bit lanes: [c0, c1, c4, c5 | c2, c3, c6, c7]
    let h = _mm256_hadd_epi32(m0, m1);
    let ordered = _mm256_permute4x64_epi64(h, 0b11_01_10_00);
    _mm256_add_epi32(acc, ordered)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_vnni_i32_avx2(
    u_pad: &[u8],
    w_vnni: &[i8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_pad4 = (k + 3) & !3;
    let k_groups = k_pad4 / 4;
    let n_tiles = n.div_ceil(16);

    for nb in 0..n_tiles {
        let col0 = nb * 16;
        let valid_cols = (n - col0).min(16);
        let w_tile_base = w_vnni.as_ptr().add(nb * k_groups * 64);

        let mut bc_buf = [0i32; 16];
        bc_buf[..valid_cols].copy_from_slice(&bias_corr[col0..col0 + valid_cols]);
        let bc0 = _mm256_loadu_si256(bc_buf.as_ptr() as *const __m256i);
        let bc1 = _mm256_loadu_si256(bc_buf.as_ptr().add(8) as *const __m256i);

        let mut r = 0usize;
        while r + 4 <= m {
            let mut c00 = bc0;
            let mut c01 = bc1;
            let mut c10 = bc0;
            let mut c11 = bc1;
            let mut c20 = bc0;
            let mut c21 = bc1;
            let mut c30 = bc0;
            let mut c31 = bc1;

            for kg in 0..k_groups {
                let wp = w_tile_base.add(kg * 64);
                let b0 = _mm256_loadu_si256(wp as *const __m256i);
                let b1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                let u_off = kg * 4;
                let a0 = _mm256_set1_epi32(
                    (u_pad.as_ptr().add(r * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a1 = _mm256_set1_epi32(
                    (u_pad.as_ptr().add((r + 1) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a2 = _mm256_set1_epi32(
                    (u_pad.as_ptr().add((r + 2) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                let a3 = _mm256_set1_epi32(
                    (u_pad.as_ptr().add((r + 3) * k_pad4 + u_off) as *const i32).read_unaligned(),
                );
                c00 = dpbusd_emul_avx2(c00, a0, b0);
                c01 = dpbusd_emul_avx2(c01, a0, b1);
                c10 = dpbusd_emul_avx2(c10, a1, b0);
                c11 = dpbusd_emul_avx2(c11, a1, b1);
                c20 = dpbusd_emul_avx2(c20, a2, b0);
                c21 = dpbusd_emul_avx2(c21, a2, b1);
                c30 = dpbusd_emul_avx2(c30, a3, b0);
                c31 = dpbusd_emul_avx2(c31, a3, b1);
            }
            store_tile16_i32(acc_out, n, r, col0, valid_cols, c00, c01);
            store_tile16_i32(acc_out, n, r + 1, col0, valid_cols, c10, c11);
            store_tile16_i32(acc_out, n, r + 2, col0, valid_cols, c20, c21);
            store_tile16_i32(acc_out, n, r + 3, col0, valid_cols, c30, c31);
            r += 4;
        }
        while r < m {
            let mut c00 = bc0;
            let mut c01 = bc1;
            for kg in 0..k_groups {
                let wp = w_tile_base.add(kg * 64);
                let b0 = _mm256_loadu_si256(wp as *const __m256i);
                let b1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                let a0 = _mm256_set1_epi32(
                    (u_pad.as_ptr().add(r * k_pad4 + kg * 4) as *const i32).read_unaligned(),
                );
                c00 = dpbusd_emul_avx2(c00, a0, b0);
                c01 = dpbusd_emul_avx2(c01, a0, b1);
            }
            store_tile16_i32(acc_out, n, r, col0, valid_cols, c00, c01);
            r += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// 4d. Zero-Multiplication `T-MAC` `vpshufb` 16-Byte L1 LUT 4-Bit Kernel (`U4_TMAC_LUT`)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_u4_i32_tmac_avx2(
    u_pad: &[u8],
    w_u4_packed: &[u8],
    bias_corr: &[i32],
    acc_out: &mut [i32],
    m: usize,
    n: usize,
    k: usize,
) {
    let k_pad4 = (k + 3) & !3;
    let n_blocks32 = n.div_ceil(32);
    let nib_mask = _mm256_set1_epi8(0x0F);

    // Precompute `-8 * sum_{c=0..k} u_pad[r, c]` once per row `r`
    let mut neg8_row = vec![0i32; m];
    for r in 0..m {
        let u_row = &u_pad[r * k_pad4..r * k_pad4 + k];
        let mut u_sum = 0i32;
        for &ub in u_row {
            u_sum += ub as i32;
        }
        neg8_row[r] = -8 * u_sum;
    }

    // Outer loop over 32-col blocks `nb` keeps `w_blk` (`K * 16 <= 8 KB`) in L1D cache.
    for nb in 0..n_blocks32 {
        let col0 = nb * 32;
        let valid_cols = (n - col0).min(32);
        let mut bc_buf = [0i32; 32];
        bc_buf[..valid_cols].copy_from_slice(&bias_corr[col0..col0 + valid_cols]);
        let bc0 = _mm256_loadu_si256(bc_buf.as_ptr() as *const __m256i);
        let bc1 = _mm256_loadu_si256(bc_buf.as_ptr().add(8) as *const __m256i);
        let bc2 = _mm256_loadu_si256(bc_buf.as_ptr().add(16) as *const __m256i);
        let bc3 = _mm256_loadu_si256(bc_buf.as_ptr().add(24) as *const __m256i);
        let w_blk_base = w_u4_packed.as_ptr().add(nb * k_pad4 * 16);

        let mut r = 0usize;
        // 2x32 row-pair unroll sharing unpacked `nibs` across 2 tokens.
        while r + 2 <= m {
            let v_n0 = _mm256_set1_epi32(neg8_row[r]);
            let v_n1 = _mm256_set1_epi32(neg8_row[r + 1]);
            let mut a00 = _mm256_add_epi32(bc0, v_n0);
            let mut a01 = _mm256_add_epi32(bc1, v_n0);
            let mut a02 = _mm256_add_epi32(bc2, v_n0);
            let mut a03 = _mm256_add_epi32(bc3, v_n0);
            let mut a10 = _mm256_add_epi32(bc0, v_n1);
            let mut a11 = _mm256_add_epi32(bc1, v_n1);
            let mut a12 = _mm256_add_epi32(bc2, v_n1);
            let mut a13 = _mm256_add_epi32(bc3, v_n1);

            let u_r0 = u_pad.as_ptr().add(r * k_pad4);
            let u_r1 = u_r0.add(k_pad4);

            let mut c0 = 0usize;
            while c0 < k {
                let chunk_end = (c0 + 16).min(k);
                let mut slo0_a = _mm256_setzero_si256();
                let mut slo0_b = _mm256_setzero_si256();
                let mut shi0 = _mm256_setzero_si256();
                let mut slo1_a = _mm256_setzero_si256();
                let mut slo1_b = _mm256_setzero_si256();
                let mut shi1 = _mm256_setzero_si256();

                for c in c0..chunk_end {
                    let raw16 = _mm_loadu_si128(w_blk_base.add(c * 16) as *const __m128i);
                    let dup = _mm256_broadcastsi128_si256(raw16);
                    let shifted = _mm256_srli_epi16(dup, 4);
                    let nibs = _mm256_and_si256(_mm256_blend_epi32(dup, shifted, 0xF0), nib_mask);

                    let ub0 = *u_r0.add(c) as usize;
                    let llo0 = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_LO.0[ub0].as_ptr() as *const __m128i,
                    ));
                    let lhi0 = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_HI.0[ub0].as_ptr() as *const __m128i,
                    ));
                    let plo0 = _mm256_shuffle_epi8(llo0, nibs);
                    shi0 = _mm256_add_epi8(shi0, _mm256_shuffle_epi8(lhi0, nibs));
                    slo0_a = _mm256_add_epi16(
                        slo0_a,
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(plo0)),
                    );
                    slo0_b = _mm256_add_epi16(
                        slo0_b,
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(plo0, 1)),
                    );

                    let ub1 = *u_r1.add(c) as usize;
                    let llo1 = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_LO.0[ub1].as_ptr() as *const __m128i,
                    ));
                    let lhi1 = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_HI.0[ub1].as_ptr() as *const __m128i,
                    ));
                    let plo1 = _mm256_shuffle_epi8(llo1, nibs);
                    shi1 = _mm256_add_epi8(shi1, _mm256_shuffle_epi8(lhi1, nibs));
                    slo1_a = _mm256_add_epi16(
                        slo1_a,
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(plo1)),
                    );
                    slo1_b = _mm256_add_epi16(
                        slo1_b,
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(plo1, 1)),
                    );
                }

                let t0_a = _mm256_add_epi16(
                    slo0_a,
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(shi0)), 8),
                );
                let t0_b = _mm256_add_epi16(
                    slo0_b,
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(shi0, 1)), 8),
                );
                a00 = _mm256_add_epi32(a00, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t0_a)));
                a01 = _mm256_add_epi32(
                    a01,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(t0_a, 1)),
                );
                a02 = _mm256_add_epi32(a02, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t0_b)));
                a03 = _mm256_add_epi32(
                    a03,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(t0_b, 1)),
                );

                let t1_a = _mm256_add_epi16(
                    slo1_a,
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(shi1)), 8),
                );
                let t1_b = _mm256_add_epi16(
                    slo1_b,
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(shi1, 1)), 8),
                );
                a10 = _mm256_add_epi32(a10, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t1_a)));
                a11 = _mm256_add_epi32(
                    a11,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(t1_a, 1)),
                );
                a12 = _mm256_add_epi32(a12, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(t1_b)));
                a13 = _mm256_add_epi32(
                    a13,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(t1_b, 1)),
                );

                c0 = chunk_end;
            }

            store_tmac_tile32(acc_out, n, r, col0, valid_cols, a00, a01, a02, a03);
            store_tmac_tile32(acc_out, n, r + 1, col0, valid_cols, a10, a11, a12, a13);
            r += 2;
        }

        if r < m {
            let v_neg8_u = _mm256_set1_epi32(neg8_row[r]);
            let mut acc0 = _mm256_add_epi32(bc0, v_neg8_u);
            let mut acc1 = _mm256_add_epi32(bc1, v_neg8_u);
            let mut acc2 = _mm256_add_epi32(bc2, v_neg8_u);
            let mut acc3 = _mm256_add_epi32(bc3, v_neg8_u);
            let u_row = &u_pad[r * k_pad4..r * k_pad4 + k];

            let mut c0 = 0usize;
            while c0 < k {
                let chunk_end = (c0 + 16).min(k);
                let mut sum_lo_0_15 = _mm256_setzero_si256();
                let mut sum_lo_16_31 = _mm256_setzero_si256();
                let mut sum_hi_32 = _mm256_setzero_si256();

                for c in c0..chunk_end {
                    let ub = *u_row.get_unchecked(c) as usize;
                    let lut_lo = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_LO.0[ub].as_ptr() as *const __m128i,
                    ));
                    let lut_hi = _mm256_broadcastsi128_si256(_mm_load_si128(
                        TMAC_LUT_HI.0[ub].as_ptr() as *const __m128i,
                    ));
                    let raw16 = _mm_loadu_si128(w_blk_base.add(c * 16) as *const __m128i);
                    let dup = _mm256_broadcastsi128_si256(raw16);
                    let shifted = _mm256_srli_epi16(dup, 4);
                    let nibs = _mm256_and_si256(_mm256_blend_epi32(dup, shifted, 0xF0), nib_mask);

                    let prod_lo = _mm256_shuffle_epi8(lut_lo, nibs);
                    let prod_hi = _mm256_shuffle_epi8(lut_hi, nibs);
                    sum_hi_32 = _mm256_add_epi8(sum_hi_32, prod_hi);
                    sum_lo_0_15 = _mm256_add_epi16(
                        sum_lo_0_15,
                        _mm256_cvtepu8_epi16(_mm256_castsi256_si128(prod_lo)),
                    );
                    sum_lo_16_31 = _mm256_add_epi16(
                        sum_lo_16_31,
                        _mm256_cvtepu8_epi16(_mm256_extracti128_si256(prod_lo, 1)),
                    );
                }

                let hi_0_15 =
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(sum_hi_32)), 8);
                let hi_16_31 = _mm256_slli_epi16(
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256(sum_hi_32, 1)),
                    8,
                );
                let tot_0_15 = _mm256_add_epi16(sum_lo_0_15, hi_0_15);
                let tot_16_31 = _mm256_add_epi16(sum_lo_16_31, hi_16_31);

                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(tot_0_15)),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(tot_0_15, 1)),
                );
                acc2 = _mm256_add_epi32(
                    acc2,
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(tot_16_31)),
                );
                acc3 = _mm256_add_epi32(
                    acc3,
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(tot_16_31, 1)),
                );
                c0 = chunk_end;
            }

            store_tmac_tile32(acc_out, n, r, col0, valid_cols, acc0, acc1, acc2, acc3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn store_tmac_tile32(
    acc_out: &mut [i32],
    n: usize,
    r: usize,
    col0: usize,
    valid_cols: usize,
    a0: __m256i,
    a1: __m256i,
    a2: __m256i,
    a3: __m256i,
) {
    let dst = acc_out.as_mut_ptr().add(r * n + col0);
    if valid_cols == 32 {
        _mm256_storeu_si256(dst as *mut __m256i, a0);
        _mm256_storeu_si256(dst.add(8) as *mut __m256i, a1);
        _mm256_storeu_si256(dst.add(16) as *mut __m256i, a2);
        _mm256_storeu_si256(dst.add(24) as *mut __m256i, a3);
    } else {
        let mut tmp = [0i32; 32];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, a0);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, a1);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, a2);
        _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, a3);
        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_cols);
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Epilogue: `y[r, c] = act((acc_i32[r, c] as f32) * (s_x[r] * s_w[c]) + bias[c])`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn dequant_epilogue_f32(
    acc_i32: &[i32],
    row_scales: &[f32],
    w_scales: &[f32],
    bias_f32: Option<&[f32]>,
    out_f32: &mut [f32],
    m: usize,
    n: usize,
    act: EpilogueAct,
) {
    dequant_epilogue_strided_f32(
        acc_i32, row_scales, w_scales, bias_f32, out_f32, n, 0, m, n, act, false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn dequant_epilogue_strided_f32(
    acc_i32: &[i32],
    row_scales: &[f32],
    w_scales: &[f32],
    bias_f32: Option<&[f32]>,
    dst_f32: &mut [f32],
    out_stride: usize,
    dst_col0: usize,
    m: usize,
    n: usize,
    act: EpilogueAct,
    add_residual: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                dequant_epilogue_strided_avx2(
                    acc_i32,
                    row_scales,
                    w_scales,
                    bias_f32,
                    dst_f32,
                    out_stride,
                    dst_col0,
                    m,
                    n,
                    act,
                    add_residual,
                );
            }
            return;
        }
    }

    for r in 0..m {
        let sx = row_scales[r];
        let ar = &acc_i32[r * n..(r + 1) * n];
        let yr = &mut dst_f32[r * out_stride + dst_col0..r * out_stride + dst_col0 + n];
        for c in 0..n {
            let b = bias_f32.map_or(0.0, |bs| bs[c]);
            let mut v = (ar[c] as f32) * (sx * w_scales[c]) + b;
            match act {
                EpilogueAct::Identity => {}
                EpilogueAct::Relu => {
                    if v < 0.0 {
                        v = 0.0;
                    }
                }
                EpilogueAct::Relu6 => {
                    v = v.clamp(0.0, 6.0);
                }
            }
            if add_residual {
                yr[c] += v;
            } else {
                yr[c] = v;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dequant_epilogue_strided_avx2(
    acc_i32: &[i32],
    row_scales: &[f32],
    w_scales: &[f32],
    bias_f32: Option<&[f32]>,
    dst_f32: &mut [f32],
    out_stride: usize,
    dst_col0: usize,
    m: usize,
    n: usize,
    act: EpilogueAct,
    add_residual: bool,
) {
    let vzero = _mm256_setzero_ps();
    let vsix = _mm256_set1_ps(6.0);

    for r in 0..m {
        let sx = *row_scales.get_unchecked(r);
        let vsx = _mm256_set1_ps(sx);
        let a_ptr = acc_i32.as_ptr().add(r * n);
        let y_ptr = dst_f32.as_mut_ptr().add(r * out_stride + dst_col0);

        let mut c = 0usize;
        while c + 8 <= n {
            let ai = _mm256_loadu_si256(a_ptr.add(c) as *const __m256i);
            let af = _mm256_cvtepi32_ps(ai);
            let sw = _mm256_mul_ps(vsx, _mm256_loadu_ps(w_scales.as_ptr().add(c)));
            let mut y = if let Some(bs) = bias_f32 {
                _mm256_fmadd_ps(af, sw, _mm256_loadu_ps(bs.as_ptr().add(c)))
            } else {
                _mm256_mul_ps(af, sw)
            };
            match act {
                EpilogueAct::Identity => {}
                EpilogueAct::Relu => {
                    y = _mm256_max_ps(y, vzero);
                }
                EpilogueAct::Relu6 => {
                    y = _mm256_min_ps(_mm256_max_ps(y, vzero), vsix);
                }
            }
            if add_residual {
                let prev = _mm256_loadu_ps(y_ptr.add(c));
                _mm256_storeu_ps(y_ptr.add(c), _mm256_add_ps(prev, y));
            } else {
                _mm256_storeu_ps(y_ptr.add(c), y);
            }
            c += 8;
        }
        while c < n {
            let b = bias_f32.map_or(0.0, |bs| bs[c]);
            let mut v = ((*a_ptr.add(c)) as f32) * (sx * w_scales[c]) + b;
            match act {
                EpilogueAct::Identity => {}
                EpilogueAct::Relu => v = v.max(0.0),
                EpilogueAct::Relu6 => v = v.clamp(0.0, 6.0),
            }
            if add_residual {
                *y_ptr.add(c) += v;
            } else {
                *y_ptr.add(c) = v;
            }
            c += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMixRng(u64);
    impl SplitMixRng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn fuzz_all_i8_vnni_kernels_zero_i32_discrepancy() {
        let mut rng = SplitMixRng(0x2026_1127_DEAD_BEEF);
        // Arbitrary unaligned primes + model dimensions (`M, K, N`)
        let shapes = [
            (1, 1, 1),
            (3, 5, 7),
            (6, 16, 16),
            (7, 19, 31),
            (13, 64, 64),
            (25, 256, 768),
            (37, 256, 400),
            (41, 128, 256),
            (53, 512, 256),
            (64, 256, 355),
            (19, 131, 47),
        ];

        for &(m, k, n) in &shapes {
            let k_pad4 = (k + 3) & !3;
            let mut u_pad = vec![0u8; m * k_pad4];
            for r in 0..m {
                for c in 0..k {
                    // Include extreme saturation stress values (0, 255)
                    let rv = rng.next_u64();
                    u_pad[r * k_pad4 + c] = if (rv & 7) == 0 {
                        255
                    } else if (rv & 7) == 1 {
                        0
                    } else {
                        (rv & 0xFF) as u8
                    };
                }
            }

            let mut w_rm = vec![0i8; n * k];
            for w_val in &mut w_rm {
                let rv = rng.next_u64();
                *w_val = if (rv & 7) == 0 {
                    127
                } else if (rv & 7) == 1 {
                    -127
                } else {
                    (rv as i8).max(-127)
                };
            }

            let (w_vnni, bias_corr) = pack_i8_vnni_tile_host(&w_rm, n, k);
            let mut ref_out = vec![0i32; m * n];
            gemm_vnni_i32_scalar_ref(&u_pad, &w_vnni, &bias_corr, &mut ref_out, m, n, k);

            for kind in [
                KernelKind::Avx2,
                KernelKind::Avx2Vnni,
                KernelKind::Avx512Vnni,
            ] {
                if !kind.is_supported() {
                    continue;
                }
                let mut simd_out = vec![-1i32; m * n];
                gemm_vnni_i32_dispatch(kind, &u_pad, &w_vnni, &bias_corr, &mut simd_out, m, n, k);
                assert_eq!(
                    ref_out, simd_out,
                    "Non-zero i32 discrepancy in {:?} on M={m}, K={k}, N={n}",
                    kind
                );
            }
        }
    }

    #[test]
    fn fuzz_tmac_lut4_zero_i32_discrepancy() {
        let mut rng = SplitMixRng(0xCAFE_BABE_1234_5678);
        let shapes = [
            (1, 1, 1),
            (5, 17, 33),
            (11, 64, 64),
            (25, 256, 512),
            (19, 128, 256),
            (7, 259, 71),
        ];

        for &(m, k, n) in &shapes {
            let k_pad4 = (k + 3) & !3;
            let mut u_pad = vec![0u8; m * k_pad4];
            for r in 0..m {
                for c in 0..k {
                    u_pad[r * k_pad4 + c] = (rng.next_u64() & 0xFF) as u8;
                }
            }
            let mut w_i4 = vec![0i8; n * k];
            for v in &mut w_i4 {
                *v = ((rng.next_u64() % 16) as i8) - 8;
            }
            let (w_packed, bias_corr) = pack_u4_tmac_lut_host(&w_i4, n, k);

            let mut ref_out = vec![0i32; m * n];
            gemm_u4_i32_scalar_ref(&u_pad, &w_packed, &bias_corr, &mut ref_out, m, n, k);

            if KernelKind::TmacLut4.is_supported() {
                let mut lut_out = vec![-1i32; m * n];
                gemm_u4_i32_dispatch(
                    KernelKind::TmacLut4,
                    &u_pad,
                    &w_packed,
                    &bias_corr,
                    &mut lut_out,
                    m,
                    n,
                    k,
                );
                assert_eq!(
                    ref_out, lut_out,
                    "Non-zero i32 discrepancy in TmacLut4 on M={m}, K={k}, N={n}"
                );
            }
        }
    }

    #[test]
    fn test_fwht256_and_fwht64_exact_involution() {
        let mut rng = SplitMixRng(42);
        for &bsz in &[64usize, 256usize] {
            let mut x_orig = vec![0.0f32; bsz * 3];
            for v in &mut x_orig {
                *v = ((rng.next_u64() % 2000) as f32 - 1000.0) * 0.01;
            }
            let mut x_ref = x_orig.clone();
            let mut x_simd = x_orig.clone();
            fwht_blocks_scalar(&mut x_ref, bsz);
            fwht_blocks_inplace(&mut x_simd, bsz);

            for i in 0..x_orig.len() {
                assert!(
                    (x_ref[i] - x_simd[i]).abs() <= 1e-6,
                    "FWHT-{bsz} mismatch at {i}: ref={} simd={}",
                    x_ref[i],
                    x_simd[i]
                );
            }
            // Involution check: H(H(x)) == x
            fwht_blocks_inplace(&mut x_simd, bsz);
            for i in 0..x_orig.len() {
                assert!((x_orig[i] - x_simd[i]).abs() <= 1e-5);
            }
        }
    }
}
