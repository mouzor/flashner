//! `flash_engine`: Rust + x86_64 VNNI / T-MAC LUT inference engine for FlashNER v0.2.0.
//!
//! Zero external crates (`[dependencies]` is 100% empty). Single-file 64-byte aligned `.fln` mmap
//! with a <= 512 KB per-thread workspace, dual `v1` / `u2` (`S3_universal_grapheme` + 4-Axiom
//! `U2-Stem v2`) stem support, `u8`/`u4` lexical embeddings, and dynamic `W <= 32` (`6L`/`8L`).

pub mod ffi;
pub mod fln;
pub mod json_lite;
pub mod katana_root;
pub mod kernels;
pub mod layers;
pub mod mmap;
pub mod pool;
#[cfg(feature = "python")]
pub mod py_api;
pub mod tokenizer;
pub mod u2_stem;
pub mod u2_unicode_tables;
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
    finalize_document_spans, forward_chunk_ragged, stream_infer_slice, ChunkSpans,
    DebugChunkPotentials, DecodedSpan, InferMode, ModelWeights, MAX_CHUNK_M,
};
use crate::pool::EnginePool;
use crate::tokenizer::{split_long_text_ranges, StreamCursor};

/// Per-token diagnostic record returned by `FlashEngine::tokenize_all` and C ABI `flash_engine_tokenize`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TokenDebugInfo {
    pub char_start: u32,
    pub char_end: u32,
    pub h64: u64,
    pub lex_slot: u32,
    pub ortho_id: u16,
    pub in_vocab: u8,
    pub _pad: u8,
    pub ngrams: [u16; 12],
}

/// Full v0.2.0 per-token diagnostic record (64 bytes, C ABI `flash_engine_tokenize_v020`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TokenV020DebugInfo {
    pub char_start: u32,
    pub char_end: u32,
    pub stem_m61: u64,
    pub lex_slot: u32,
    pub ortho_id: u16,
    pub tok_flags_b0: u8,
    pub tok_flags_b1: u8,
    pub ngrams: [u16; 12],
    pub _reserved: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<TokenV020DebugInfo>() == 64);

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
                let mut g = merged.lock().unwrap_or_else(|e| e.into_inner());
                g.extend_from_slice(&local_cands);
            }
        });

        let mut cands = merged.into_inner().unwrap_or_else(|e| e.into_inner());
        finalize_document_spans(&mut cands);
        cands
    }

    /// Tokenize an entire UTF-8 string using this engine's active `stem_mode` (`"v1"`, `"u2"`, or `"katana_v020"`).
    pub fn tokenize_all(&self, text: &str) -> Vec<TokenDebugInfo> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.weights.katana_root.is_some() {
            let v020 = self.tokenize_all_v020(text);
            return v020
                .into_iter()
                .map(|t| TokenDebugInfo {
                    char_start: t.char_start,
                    char_end: t.char_end,
                    h64: t.stem_m61,
                    lex_slot: t.lex_slot,
                    ortho_id: t.ortho_id,
                    in_vocab: t.tok_flags_b0 & 1,
                    _pad: t.tok_flags_b1,
                    ngrams: t.ngrams,
                })
                .collect();
        }
        let mut out_all = Vec::new();
        let mut h64_buf = [0u64; MAX_CHUNK_M];
        self.pool.with_single_ws(|ws| {
            let mut cursor = StreamCursor::new(text);
            loop {
                let n = cursor.next_tokens_mode(
                    text,
                    Some(&self.weights.mphf),
                    self.weights.u2_aux.as_ref(),
                    self.weights.ngram_modulo,
                    &mut ws.tok_scratch,
                    &mut ws.tok_ring[..MAX_CHUNK_M],
                    Some(&mut h64_buf[..MAX_CHUNK_M]),
                );
                if n == 0 {
                    break;
                }
                out_all.reserve(n);
                for (tf, &h64) in ws.tok_ring[..n].iter().zip(h64_buf[..n].iter()) {
                    out_all.push(TokenDebugInfo {
                        char_start: tf.char_start,
                        char_end: tf.char_end,
                        h64,
                        lex_slot: tf.lex_slot,
                        ortho_id: tf.ortho_id,
                        in_vocab: tf.in_vocab,
                        _pad: tf._pad,
                        ngrams: tf.ngrams,
                    });
                }
            }
        });
        out_all
    }

    /// Tokenize an entire UTF-8 string in `katana_v020` mode.
    pub fn tokenize_all_v020(&self, text: &str) -> Vec<TokenV020DebugInfo> {
        if text.is_empty() {
            return Vec::new();
        }
        let Some(aux) = self.weights.u2_aux.as_ref() else {
            return Vec::new();
        };
        let mut out_all = Vec::new();
        let mut stem_m61_buf = [0u64; MAX_CHUNK_M];
        self.pool.with_single_ws(|ws| {
            let mut cursor = StreamCursor::from_slice_mode(text, 0, text.len(), 0, true);
            loop {
                let n = cursor.next_tokens_v020(
                    text,
                    self.weights.katana_root.as_ref(),
                    aux,
                    self.weights.ngram_modulo,
                    &mut ws.tok_scratch,
                    &mut ws.tok_ring[..MAX_CHUNK_M],
                    None,
                    Some(&mut stem_m61_buf[..MAX_CHUNK_M]),
                );
                if n == 0 {
                    break;
                }
                out_all.reserve(n);
                for (tf, &stem_m61) in ws.tok_ring[..n].iter().zip(stem_m61_buf[..n].iter()) {
                    out_all.push(TokenV020DebugInfo {
                        char_start: tf.char_start,
                        char_end: tf.char_end,
                        stem_m61,
                        lex_slot: tf.lex_slot,
                        ortho_id: tf.ortho_id,
                        tok_flags_b0: tf.in_vocab,
                        tok_flags_b1: tf._pad,
                        ngrams: tf.ngrams,
                        _reserved: [0u8; 16],
                    });
                }
            }
        });
        out_all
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
            psi_span_width1: Vec::new(),
            spans: Vec::new(),
        };
        let mut spans = ChunkSpans::new();
        if self.weights.katana_root.is_some() {
            if let Some(aux) = self.weights.u2_aux.as_ref() {
                self.pool.with_single_ws(|ws| {
                    let mut cursor = StreamCursor::from_slice_mode(text, 0, text.len(), 0, true);
                    let wlen = cursor.next_tokens_v020(
                        text,
                        self.weights.katana_root.as_ref(),
                        aux,
                        self.weights.ngram_modulo,
                        &mut ws.tok_scratch,
                        &mut ws.tok_ring[..max_w],
                        None,
                        None,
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
            }
            return dbg;
        }
        self.pool.with_single_ws(|ws| {
            let mut cursor = StreamCursor::new(text);
            let wlen = cursor.next_tokens_mode(
                text,
                Some(&self.weights.mphf),
                self.weights.u2_aux.as_ref(),
                self.weights.ngram_modulo,
                &mut ws.tok_scratch,
                &mut ws.tok_ring[..max_w],
                None,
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
        (48, 256, 384),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::ThreadWorkspace;
    use crate::tokenizer::{TokFeat, TokenizerScratch};
    use crate::u2_stem::{u2_hash_and_ngrams12, U2AuxView, U2Scratch};

    const U2_NGRAM_MODULO: u32 = 65_535;

    fn read_u16_le(path: &str) -> Vec<u16> {
        let bytes = std::fs::read(path).unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect()
    }

    struct TestU2Tables {
        cjk_lo: Vec<u16>,
        cjk_hi: Vec<u8>,
        exta_start: Vec<u16>,
        exta_rad: Vec<u8>,
        nfd_cp: Vec<u16>,
        nfd_base: Vec<u16>,
        nfd_mark: Vec<u8>,
    }

    fn load_test_u2_tables() -> TestU2Tables {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../src/flashner/training/tables"
        );
        TestU2Tables {
            cjk_lo: read_u16_le(&format!("{base}/u2_cjk_lo.bin")),
            cjk_hi: std::fs::read(format!("{base}/u2_cjk_hi.bin")).unwrap(),
            exta_start: read_u16_le(&format!("{base}/u2_exta_start.bin")),
            exta_rad: std::fs::read(format!("{base}/u2_exta_rad.bin")).unwrap(),
            nfd_cp: read_u16_le(&format!("{base}/u2_nfd_cp.bin")),
            nfd_base: read_u16_le(&format!("{base}/u2_nfd_base.bin")),
            nfd_mark: std::fs::read(format!("{base}/u2_nfd_mark.bin")).unwrap(),
        }
    }

    #[test]
    fn test_kernels_and_workspace_budget() {
        assert!(core::mem::size_of::<ThreadWorkspace>() <= 512 * 1024);
        let rep = verify_all_kernels_self_test();
        assert_eq!(rep.i32_errors, 0);
    }

    #[test]
    fn test_u2_canon_invariance_and_s3_fast_slow_parity() {
        let tbl = load_test_u2_tables();
        let aux = U2AuxView {
            cjk_lo: &tbl.cjk_lo,
            cjk_hi: &tbl.cjk_hi,
            exta_start: &tbl.exta_start,
            exta_rad: &tbl.exta_rad,
            nfd_cp: &tbl.nfd_cp,
            nfd_base: &tbl.nfd_base,
            nfd_mark: &tbl.nfd_mark,
        };
        let mut sc = U2Scratch::new();

        // Axiom 2: Vietnamese Nguyễn NFC vs canonical NFD vs swapped-mark NFD
        let vn_nfc = "Nguy\u{1EC5}n";
        let vn_nfd1 = "Nguye\u{0302}\u{0303}n";
        let vn_nfd2 = "Nguye\u{0303}\u{0302}n";
        let (_, ng_nfc) = u2_hash_and_ngrams12(vn_nfc, &aux, U2_NGRAM_MODULO, &mut sc);
        let (_, ng_nfd1) = u2_hash_and_ngrams12(vn_nfd1, &aux, U2_NGRAM_MODULO, &mut sc);
        let (_, ng_nfd2) = u2_hash_and_ngrams12(vn_nfd2, &aux, U2_NGRAM_MODULO, &mut sc);
        assert_eq!(ng_nfc, ng_nfd1);
        assert_eq!(ng_nfc, ng_nfd2);

        // Hangul syllable NFC vs NFD Jamo
        let ko_nfc = "김";
        let ko_nfd = "\u{1100}\u{1175}\u{11B7}";
        let (_, ng_ko1) = u2_hash_and_ngrams12(ko_nfc, &aux, U2_NGRAM_MODULO, &mut sc);
        let (_, ng_ko2) = u2_hash_and_ngrams12(ko_nfd, &aux, U2_NGRAM_MODULO, &mut sc);
        assert_eq!(ng_ko1, ng_ko2);

        // S3 Romance Ll'Lu split vs O'Brien / м'ясо preservation vs Belgrade's split + CJK + Cyrillic
        let sample = "l'Espagne d'Israël O'Brien Belgrade's м'ясо Йошкар-Ола 北京市 👨‍👩‍👧‍👦";
        let mut tok_sc = TokenizerScratch::new();
        let mut out = [TokFeat::default(); 64];
        let mut h64s = [0u64; 64];
        let mut cur = StreamCursor::new(sample);
        let n = cur.next_tokens_mode(
            sample,
            None,
            Some(&aux),
            U2_NGRAM_MODULO,
            &mut tok_sc,
            &mut out,
            Some(&mut h64s),
        );
        let chars: Vec<char> = sample.chars().collect();
        let pieces: Vec<String> = out[..n]
            .iter()
            .map(|t| {
                chars[t.char_start as usize..t.char_end as usize]
                    .iter()
                    .collect()
            })
            .collect();
        assert_eq!(
            pieces,
            vec![
                "l",
                "'",
                "Espagne",
                "d",
                "'",
                "Israël",
                "O'Brien",
                "Belgrade",
                "'",
                "s",
                "м'ясо",
                "Йошкар-Ола",
                "北",
                "京",
                "市",
                "👨",
                "👩",
                "👧",
                "👦",
            ]
        );

        // Verify Fast Path B matches u2_hash_and_ngrams12 exactly on Russian 'й' ("Йошкар" / "майский")
        let mut cur_ru = StreamCursor::new("майский Иван");
        let n_ru = cur_ru.next_tokens_mode(
            "майский Иван",
            None,
            Some(&aux),
            U2_NGRAM_MODULO,
            &mut tok_sc,
            &mut out,
            Some(&mut h64s),
        );
        assert_eq!(n_ru, 2);
        let (exp_h0, exp_ng0) = u2_hash_and_ngrams12("майский", &aux, U2_NGRAM_MODULO, &mut sc);
        let (exp_h1, exp_ng1) = u2_hash_and_ngrams12("Иван", &aux, U2_NGRAM_MODULO, &mut sc);
        assert_eq!(h64s[0], exp_h0);
        assert_eq!(out[0].ngrams, exp_ng0);
        assert_eq!(h64s[1], exp_h1);
        assert_eq!(out[1].ngrams, exp_ng1);
    }
}
