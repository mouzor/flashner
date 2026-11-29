//! `flash_engine`: Rust + x86_64 VNNI / T-MAC LUT inference engine for FlashNER.
//!
//! Zero external ML or array dependencies. Single-file 64-byte aligned `.fln` mmap
//! with a <= 512 KB per-thread workspace.

pub mod ffi;
pub mod fln;
pub mod json_lite;
pub mod kernels;
pub mod layers;
pub mod mmap;
pub mod pool;
#[cfg(feature = "python")]
pub mod py_api;
pub mod tokenizer;
pub mod unicode_tables;

use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

use crate::fln::{EngineConfig, FlnFile};
use crate::kernels::{
    gemm_u4_i32_dispatch, gemm_u4_i32_scalar_ref, gemm_vnni_i32_dispatch, gemm_vnni_i32_scalar_ref,
    pack_i8_vnni_tile_host, pack_u4_tmac_lut_host, KernelKind,
};
use crate::layers::{
    finalize_document_spans, forward_chunk_ragged, stream_infer_slice, DebugChunkPotentials,
    DecodedSpan, InferMode, ModelWeights, MAX_CHUNK_M,
};
use crate::pool::EnginePool;
use crate::tokenizer::{split_long_text_ranges, StreamCursor};

/// Self-contained `.fln` engine owning both the OS `mmap` and zero-copy `ModelWeights`.
pub struct FlashEngine {
    // SAFETY: `weights` borrows slices inside `_fln_box`'s heap-pinned `ReadOnlyMmap`;
    // `weights` is dropped BEFORE `_fln_box` (Rust drops struct fields in declaration order).
    weights: ModelWeights<'static>,
    _fln_box: Box<FlnFile>,
    pool: EnginePool,
    kernel_kind: AtomicI32,
}

unsafe impl Send for FlashEngine {}
unsafe impl Sync for FlashEngine {}

impl FlashEngine {
    pub fn open(model_path: &Path, num_threads: usize) -> Result<Self, String> {
        let fln_box = Box::new(FlnFile::open(model_path)?);
        let fln_static: &'static FlnFile = unsafe { &*(&*fln_box as *const FlnFile) };
        let weights = ModelWeights::from_fln(fln_static)?;
        let eff_threads = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            num_threads
        };
        let pool = EnginePool::new(eff_threads);
        let default_kernel = KernelKind::Auto.resolve();

        Ok(Self {
            weights,
            _fln_box: fln_box,
            pool,
            kernel_kind: AtomicI32::new(default_kernel as i32),
        })
    }

    #[inline(always)]
    pub fn config(&self) -> &EngineConfig {
        &self.weights.cfg
    }

    #[inline(always)]
    pub fn labels(&self) -> &[String] {
        &self.weights.cfg.labels
    }

    #[inline(always)]
    pub fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    #[inline(always)]
    pub fn file_size_bytes(&self) -> usize {
        self._fln_box.file_size_bytes()
    }

    #[inline(always)]
    pub fn active_kernel(&self) -> KernelKind {
        KernelKind::from_i32(self.kernel_kind.load(Ordering::Relaxed))
            .unwrap_or(KernelKind::ScalarRef)
            .resolve()
    }

    pub fn set_kernel(&self, kind: KernelKind) -> Result<(), String> {
        if !kind.is_supported() {
            return Err(format!(
                "Kernel ISA '{}' is not supported on this CPU",
                kind.name()
            ));
        }
        let resolved = kind.resolve();
        self.kernel_kind.store(resolved as i32, Ordering::Relaxed);
        Ok(())
    }

    /// Single-document inference on the caller's thread.
    pub fn predict_text(&self, text: &str, label_mask: u32, mode: InferMode) -> Vec<DecodedSpan> {
        if text.is_empty() || label_mask == 0 {
            return Vec::new();
        }
        if text.len() >= 131_072 && self.pool.num_threads() > 1 {
            return self.predict_long_text(text, label_mask, mode);
        }
        let kernel = self.active_kernel();
        let mut cands = Vec::with_capacity(8);
        self.pool.with_single_ws(|ws| {
            stream_infer_slice(
                &self.weights,
                ws,
                text,
                0,
                text.len(),
                0,
                None,
                label_mask,
                kernel,
                mode,
                false,
                &mut cands,
            );
        });
        finalize_document_spans(&mut cands);
        cands
    }

    /// Parallel multi-document batch inference.
    pub fn predict_batch(
        &self,
        texts: &[&str],
        label_mask: u32,
        mode: InferMode,
    ) -> Vec<Vec<DecodedSpan>> {
        if texts.is_empty() {
            return Vec::new();
        }
        if label_mask == 0 {
            return vec![Vec::new(); texts.len()];
        }
        let kernel = self.active_kernel();
        if texts.len() == 1 || self.pool.num_threads() <= 1 {
            let mut results = Vec::with_capacity(texts.len());
            self.pool.with_single_ws(|ws| {
                for &txt in texts {
                    let mut cands = Vec::new();
                    if !txt.is_empty() {
                        stream_infer_slice(
                            &self.weights,
                            ws,
                            txt,
                            0,
                            txt.len(),
                            0,
                            None,
                            label_mask,
                            kernel,
                            mode,
                            false,
                            &mut cands,
                        );
                        finalize_document_spans(&mut cands);
                    }
                    results.push(cands);
                }
            });
            return results;
        }

        // Dynamic work-stealing granularity: `grain = 1` for >= 384B docs avoids E-core tail
        // stragglers, while `grain = 2` reduces atomic overhead on short inputs.
        let sample_len = texts
            .first()
            .map(|s| s.len())
            .unwrap_or(0)
            .max(texts.last().map(|s| s.len()).unwrap_or(0));
        let grain = if sample_len >= 384 {
            1usize
        } else if texts.len() >= self.pool.num_threads() * 8 {
            2usize
        } else {
            1usize
        };
        let num_tasks = texts.len().div_ceil(grain);
        let mut results: Vec<Vec<DecodedSpan>> = (0..texts.len()).map(|_| Vec::new()).collect();
        let results_ptr = results.as_mut_ptr() as usize;

        self.pool.parallel_for(num_tasks, &|task_idx, ws| {
            let start_i = task_idx * grain;
            let end_i = (start_i + grain).min(texts.len());
            for (doc_i, &txt) in texts.iter().enumerate().take(end_i).skip(start_i) {
                if txt.is_empty() {
                    continue;
                }
                let mut cands = Vec::new();
                stream_infer_slice(
                    &self.weights,
                    ws,
                    txt,
                    0,
                    txt.len(),
                    0,
                    None,
                    label_mask,
                    kernel,
                    mode,
                    false,
                    &mut cands,
                );
                finalize_document_spans(&mut cands);
                // SAFETY: Each `doc_i` belongs to a strictly disjoint `task_idx`.
                unsafe {
                    let slot = (results_ptr as *mut Vec<DecodedSpan>).add(doc_i);
                    *slot = cands;
                }
            }
        });

        results
    }

    /// Parallel bounded-memory streaming inference for multi-megabyte documents.
    pub fn predict_long_text(
        &self,
        text: &str,
        label_mask: u32,
        mode: InferMode,
    ) -> Vec<DecodedSpan> {
        if text.is_empty() || label_mask == 0 {
            return Vec::new();
        }
        let n_threads = self.pool.num_threads();
        if n_threads <= 1 || text.len() < 65_536 {
            return self.predict_text(text, label_mask, mode);
        }

        // Fine-grained dynamic work-stealing across slices balances heterogeneous P/E cores.
        let target_parts = (n_threads * 16).min((text.len() / 32_768).max(2));
        let ranges = split_long_text_ranges(text, target_parts);
        if ranges.len() <= 1 {
            return self.predict_text(text, label_mask, mode);
        }

        let kernel = self.active_kernel();
        let bytes = text.as_bytes();
        let merged = Mutex::new(Vec::<DecodedSpan>::with_capacity(64));

        self.pool.parallel_for(ranges.len(), &|idx, ws| {
            let (s_byte, e_byte, char_base) = ranges[idx];
            let next_char_base = if idx + 1 < ranges.len() {
                Some(ranges[idx + 1].2)
            } else {
                None
            };
            // Extend slice limit by up to 512 UTF-8 safe halo bytes into the next slice so spans
            // straddling a parallel split boundary are scored in full context.
            let mut halo_limit = (e_byte + 512).min(bytes.len());
            while halo_limit < bytes.len() && ((bytes[halo_limit] as i8) < -64) {
                halo_limit += 1;
            }

            let mut local_cands = Vec::new();
            stream_infer_slice(
                &self.weights,
                ws,
                text,
                s_byte,
                halo_limit,
                char_base,
                next_char_base,
                label_mask,
                kernel,
                mode,
                false,
                &mut local_cands,
            );
            if !local_cands.is_empty() {
                let mut g = merged.lock().unwrap();
                g.extend_from_slice(&local_cands);
            }
        });

        let mut cands = merged.into_inner().unwrap();
        finalize_document_spans(&mut cands);
        cands
    }

    /// Compute exact raw chunk potentials (`scout_logit`, `psi_o`, `psi_span_width0`, `spans`)
    /// with Scout bypassed for golden QAT-vs-native parity verification.
    pub fn debug_first_chunk(&self, text: &str, mode: InferMode) -> DebugChunkPotentials {
        let kernel = self.active_kernel();
        let max_w = self.weights.cfg.max_chunk_tokens.min(MAX_CHUNK_M);
        let mut dbg = DebugChunkPotentials {
            valid_len: 0,
            scout_logit: -10.0,
            psi_o: Vec::new(),
            psi_span_width0: Vec::new(),
            spans: Vec::new(),
        };
        let mut spans = Vec::new();
        self.pool.with_single_ws(|ws| {
            let mut cursor = StreamCursor::new(text);
            let wlen = cursor.next_tokens(
                text,
                Some(&self.weights.mphf),
                &mut ws.tok_scratch,
                &mut ws.tok_ring[..max_w],
            );
            if wlen > 0 {
                forward_chunk_ragged(
                    &self.weights,
                    ws,
                    wlen,
                    0x7,
                    kernel,
                    mode,
                    true,
                    &mut spans,
                    Some(&mut dbg),
                );
            }
        });
        dbg
    }
}

pub struct KernelSelfTestReport {
    pub i32_errors: usize,
    pub tested_shapes: usize,
    pub tested_backends: Vec<&'static str>,
}

/// Run exhaustive runtime fuzz test verifying zero `i32` discrepancies across all supported
/// SIMD GEMM micro-kernels (`avx2`, `avx2vnni`, `avx512vnni`, `tmac_lut4`) vs `scalar_ref`.
pub fn verify_all_kernels_self_test() -> KernelSelfTestReport {
    let shapes = [
        (1, 1, 1),
        (2, 3, 5),
        (5, 13, 19),
        (6, 16, 16),
        (7, 31, 47),
        (13, 64, 64),
        (19, 128, 256),
        (25, 256, 768),
        (31, 256, 400),
        (37, 256, 512),
        (43, 512, 256),
        (48, 256, 368),
        (67, 193, 73),
    ];

    let mut seed: u64 = 0x2026_1127_9E37_79B9;
    let mut next_rand = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut backends = vec!["scalar_ref"];
    for k in [
        KernelKind::Avx2,
        KernelKind::Avx2Vnni,
        KernelKind::Avx512Vnni,
        KernelKind::TmacLut4,
    ] {
        if k.is_supported() {
            backends.push(k.name());
        }
    }

    let mut total_errors = 0usize;
    for &(m, k, n) in &shapes {
        let k_pad4 = (k + 3) & !3;
        let mut u_pad = vec![0u8; m * k_pad4];
        for r in 0..m {
            for c in 0..k {
                let rv = next_rand();
                u_pad[r * k_pad4 + c] = match rv & 7 {
                    0 => 255,
                    1 => 0,
                    _ => (rv & 0xFF) as u8,
                };
            }
        }

        let mut w_i8 = vec![0i8; n * k];
        for v in &mut w_i8 {
            let rv = next_rand();
            *v = match rv & 7 {
                0 => 127,
                1 => -127,
                _ => (rv as i8).max(-127),
            };
        }
        let (w_vnni, bc_i8) = pack_i8_vnni_tile_host(&w_i8, n, k);
        let mut ref_i8 = vec![0i32; m * n];
        gemm_vnni_i32_scalar_ref(&u_pad, &w_vnni, &bc_i8, &mut ref_i8, m, n, k);

        for kind in [
            KernelKind::Avx2,
            KernelKind::Avx2Vnni,
            KernelKind::Avx512Vnni,
        ] {
            if !kind.is_supported() {
                continue;
            }
            let mut out = vec![0i32; m * n];
            gemm_vnni_i32_dispatch(kind, &u_pad, &w_vnni, &bc_i8, &mut out, m, n, k);
            for idx in 0..out.len() {
                if out[idx] != ref_i8[idx] {
                    total_errors += 1;
                }
            }
        }

        if KernelKind::TmacLut4.is_supported() {
            let mut w_i4 = vec![0i8; n * k];
            for v in &mut w_i4 {
                *v = ((next_rand() % 16) as i8) - 8;
            }
            let (w_lut, bc_u4) = pack_u4_tmac_lut_host(&w_i4, n, k);
            let mut ref_u4 = vec![0i32; m * n];
            gemm_u4_i32_scalar_ref(&u_pad, &w_lut, &bc_u4, &mut ref_u4, m, n, k);
            let mut out_u4 = vec![0i32; m * n];
            gemm_u4_i32_dispatch(
                KernelKind::TmacLut4,
                &u_pad,
                &w_lut,
                &bc_u4,
                &mut out_u4,
                m,
                n,
                k,
            );
            for idx in 0..out_u4.len() {
                if out_u4[idx] != ref_u4[idx] {
                    total_errors += 1;
                }
            }
        }
    }

    KernelSelfTestReport {
        i32_errors: total_errors,
        tested_shapes: shapes.len(),
        tested_backends: backends,
    }
}
