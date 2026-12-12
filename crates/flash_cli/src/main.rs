//! `flashner-bench`: Zero-dependency native CLI, streaming file runner,
//! kernel parity verifier, golden parity checker, and isolated CPU latency benchmark tool.

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use flash_engine::json_lite::parse_json_bytes;
use flash_engine::kernels::{
    fwht_blocks_inplace, gemm_u4_i32_dispatch, gemm_vnni_i32_dispatch, pack_i8_vnni_tile_host,
    pack_u4_tmac_lut_host, KernelKind,
};
use flash_engine::layers::{finalize_document_spans, DecodedSpan, InferMode};
use flash_engine::tokenizer::count_utf8_chars;
use flash_engine::{verify_all_kernels_self_test, FlashEngine};

#[cfg(windows)]
mod win_os {
    #[repr(C)]
    pub struct ProcessMemoryCounters {
        pub cb: u32,
        pub page_fault_count: u32,
        pub peak_working_set_size: usize,
        pub working_set_size: usize,
        pub quota_peak_paged_pool_usage: usize,
        pub quota_paged_pool_usage: usize,
        pub quota_peak_non_paged_pool_usage: usize,
        pub quota_non_paged_pool_usage: usize,
        pub pagefile_usage: usize,
        pub peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetCurrentProcess() -> isize;
        pub fn SetProcessAffinityMask(hProcess: isize, dwProcessAffinityMask: usize) -> i32;
    }

    #[link(name = "psapi")]
    extern "system" {
        pub fn GetProcessMemoryInfo(
            Process: isize,
            ppsmemCounters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
}

#[cfg(unix)]
mod unix_os {
    use core::ffi::{c_int, c_long};

    pub const RUSAGE_SELF: c_int = 0;

    #[repr(C)]
    #[allow(dead_code)]
    pub struct TimeVal {
        pub tv_sec: c_long,
        #[cfg(target_vendor = "apple")]
        pub tv_usec: i32,
        #[cfg(not(target_vendor = "apple"))]
        pub tv_usec: c_long,
    }

    #[repr(C)]
    #[allow(dead_code)]
    pub struct RUsage {
        pub ru_utime: TimeVal,
        pub ru_stime: TimeVal,
        pub ru_maxrss: c_long,
        pub ru_ixrss: c_long,
        pub ru_idrss: c_long,
        pub ru_isrss: c_long,
        pub ru_minflt: c_long,
        pub ru_majflt: c_long,
        pub ru_nswap: c_long,
        pub ru_inblock: c_long,
        pub ru_oublock: c_long,
        pub ru_msgsnd: c_long,
        pub ru_msgrcv: c_long,
        pub ru_nsignals: c_long,
        pub ru_nvcsw: c_long,
        pub ru_nivcsw: c_long,
    }

    extern "C" {
        pub fn getrusage(who: c_int, usage: *mut RUsage) -> c_int;
    }
}

fn pin_process_affinity_mask(mask: usize) {
    #[cfg(windows)]
    unsafe {
        let h = win_os::GetCurrentProcess();
        let _ = win_os::SetProcessAffinityMask(h, mask);
    }
    let _ = mask;
}

fn current_peak_rss_mb() -> f64 {
    #[cfg(windows)]
    unsafe {
        let mut pmc = core::mem::zeroed::<win_os::ProcessMemoryCounters>();
        pmc.cb = core::mem::size_of::<win_os::ProcessMemoryCounters>() as u32;
        let h = win_os::GetCurrentProcess();
        if win_os::GetProcessMemoryInfo(h, &mut pmc, pmc.cb) != 0 {
            return (pmc.peak_working_set_size as f64) / (1024.0 * 1024.0);
        }
    }
    #[cfg(unix)]
    unsafe {
        let mut ru = core::mem::zeroed::<unix_os::RUsage>();
        if unix_os::getrusage(unix_os::RUSAGE_SELF, &mut ru) == 0 && ru.ru_maxrss > 0 {
            #[cfg(target_vendor = "apple")]
            {
                return (ru.ru_maxrss as f64) / (1024.0 * 1024.0);
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                return (ru.ru_maxrss as f64) / 1024.0;
            }
        }
    }
    0.0
}

fn pearson_r_f64(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 || n != ys.len() {
        return 0.0;
    }
    let mx = xs.iter().sum::<f64>() / (n as f64);
    let my = ys.iter().sum::<f64>() / (n as f64);
    let mut cov = 0.0f64;
    let mut vx = 0.0f64;
    let mut vy = 0.0f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom == 0.0 {
        1.0
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}

fn print_help() {
    println!(
        "flashner-bench v0.2.0 - FlashNER Native Runner & Benchmark CLI\n\
         Usage:\n\
           flashner-bench --verify-kernels\n\
           flashner-bench --bench-kernels [--json]\n\
           flashner-bench --model <path.fln> --verify-golden <golden.json>\n\
           flashner-bench --model <path.fln> [--threads 1] [--mode pii|ner] [--pin-core 0] [--warmup 20] [--iters 200] --bench-jsonl <docs.jsonl>\n\
           flashner-bench --model <path.fln> [--threads 4] [--mode pii|ner] [--kernel auto] [--pin-cores-0-3] [--json] --input <file.txt>\n\
           flashner-bench --model <path.fln> [--threads 4] [--mode pii|ner] --text \"...\""
    );
}

fn run_verify_golden(engine: &FlashEngine, golden_path: &Path) -> Result<i32, String> {
    let raw = std::fs::read(golden_path).map_err(|e| {
        format!(
            "Failed reading golden file '{}': {e}",
            golden_path.display()
        )
    })?;
    let root = parse_json_bytes(&raw)?;
    let obj = root
        .as_obj()
        .ok_or_else(|| "Golden JSON root must be an object".to_string())?;

    let mut qat_vec = Vec::<f64>::new();
    let mut asm_vec = Vec::<f64>::new();
    let mut tok_mismatches = 0usize;
    let max_chunk = engine.config().max_chunk_tokens;

    let cases_opt = obj
        .get("cases")
        .or_else(|| obj.get("vectors"))
        .or_else(|| obj.get("samples"))
        .and_then(|v| v.as_arr());
    if let Some(cases) = cases_opt {
        for cval in cases.iter() {
            let Some(cobj) = cval.as_obj() else { continue };
            let txt = cobj.get("text").and_then(|v| v.as_str()).unwrap_or("");
            let exp_vlen = cobj
                .get("valid_len")
                .or_else(|| cobj.get("num_tokens"))
                .and_then(|v| v.as_usize())
                .unwrap_or(0);

            let toks = engine.tokenize_all(txt);
            let got_vlen = toks.len().min(max_chunk);
            if exp_vlen > 0 && got_vlen != exp_vlen {
                tok_mismatches += 1;
            }
            let orthos_opt = cobj
                .get("ortho_ids")
                .or_else(|| cobj.get("ortho16"))
                .or_else(|| cobj.get("ortho12"))
                .and_then(|v| v.as_arr());
            if let Some(exp_orthos) = orthos_opt {
                let exp_is_12bit = exp_orthos
                    .iter()
                    .take(got_vlen)
                    .all(|ov| ov.as_usize().unwrap_or(0) < 4096);
                for (ti, ov) in exp_orthos.iter().enumerate().take(got_vlen) {
                    if let Some(eo) = ov.as_usize() {
                        let got_o = if exp_is_12bit {
                            (toks[ti].ortho_id & 0x0FFF) as usize
                        } else {
                            toks[ti].ortho_id as usize
                        };
                        if got_o != eo {
                            tok_mismatches += 1;
                        }
                    }
                }
            }
            if let Some(exp_ngs) = cobj.get("ngram_ids").and_then(|v| v.as_arr()) {
                for (ti, ng_row) in exp_ngs.iter().enumerate().take(got_vlen) {
                    if let Some(arr) = ng_row.as_arr() {
                        for (si, sv) in arr.iter().enumerate().take(12) {
                            if let Some(eng) = sv.as_usize() {
                                if toks[ti].ngrams[si] as usize != eng {
                                    tok_mismatches += 1;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(exp_sgns) = cobj.get("ng_sign12").and_then(|v| v.as_arr()) {
                let v020_toks = engine.tokenize_all_v020(txt);
                let v020_len = v020_toks.len().min(got_vlen);
                for (ti, sv) in exp_sgns.iter().enumerate().take(v020_len) {
                    if let Some(es) = sv.as_usize() {
                        let got_s = (((v020_toks[ti].tok_flags_b0 >> 4) as usize)
                            | ((v020_toks[ti].tok_flags_b1 as usize) << 4))
                            & 0xFFF;
                        if got_s != (es & 0xFFF) {
                            tok_mismatches += 1;
                        }
                    }
                }
            }

            let case_mode = cobj
                .get("mode")
                .and_then(|v| v.as_str())
                .and_then(|s| InferMode::from_str_opt(Some(s)).ok())
                .unwrap_or(InferMode::Pii);
            let dbg = engine.debug_first_chunk(txt, case_mode);
            if let Some(sc) = cobj.get("scout_logit").and_then(|v| v.as_f64()) {
                qat_vec.push(sc);
                asm_vec.push(dbg.scout_logit as f64);
            }
            if let Some(po_arr) = cobj.get("psi_o").and_then(|v| v.as_arr()) {
                for (ti, pv) in po_arr.iter().enumerate().take(dbg.psi_o.len()) {
                    if let Some(f) = pv.as_f64() {
                        qat_vec.push(f);
                        asm_vec.push(dbg.psi_o[ti] as f64);
                    }
                }
            }
            if let Some(w0_arr) = cobj.get("psi_span_width0").and_then(|v| v.as_arr()) {
                for (ti, row_v) in w0_arr.iter().enumerate().take(dbg.psi_span_width0.len()) {
                    if let Some(rarr) = row_v.as_arr() {
                        for (ci_l, rv) in rarr.iter().enumerate().take(3) {
                            if let Some(f) = rv.as_f64() {
                                qat_vec.push(f);
                                asm_vec.push(dbg.psi_span_width0[ti][ci_l] as f64);
                            }
                        }
                    }
                }
            }
            if let Some(w1_arr) = cobj.get("psi_span_width1").and_then(|v| v.as_arr()) {
                for (ti, row_v) in w1_arr.iter().enumerate().take(dbg.psi_span_width1.len()) {
                    if let Some(rarr) = row_v.as_arr() {
                        for (ci_l, rv) in rarr.iter().enumerate().take(3) {
                            if let Some(f) = rv.as_f64() {
                                qat_vec.push(f);
                                asm_vec.push(dbg.psi_span_width1[ti][ci_l] as f64);
                            }
                        }
                    }
                }
            }
            if cobj.contains_key("psi_o_ner")
                || cobj.contains_key("psi_span_ner_width0")
                || cobj.contains_key("psi_span_ner_width1")
            {
                let dbg_ner = engine.debug_first_chunk(txt, InferMode::Ner);
                if let Some(po_arr) = cobj.get("psi_o_ner").and_then(|v| v.as_arr()) {
                    for (ti, pv) in po_arr.iter().enumerate().take(dbg_ner.psi_o.len()) {
                        if let Some(f) = pv.as_f64() {
                            qat_vec.push(f);
                            asm_vec.push(dbg_ner.psi_o[ti] as f64);
                        }
                    }
                }
                if let Some(w0_arr) = cobj.get("psi_span_ner_width0").and_then(|v| v.as_arr()) {
                    for (ti, row_v) in w0_arr
                        .iter()
                        .enumerate()
                        .take(dbg_ner.psi_span_width0.len())
                    {
                        if let Some(rarr) = row_v.as_arr() {
                            for (ci_l, rv) in rarr.iter().enumerate().take(3) {
                                if let Some(f) = rv.as_f64() {
                                    qat_vec.push(f);
                                    asm_vec.push(dbg_ner.psi_span_width0[ti][ci_l] as f64);
                                }
                            }
                        }
                    }
                }
                if let Some(w1_arr) = cobj.get("psi_span_ner_width1").and_then(|v| v.as_arr()) {
                    for (ti, row_v) in w1_arr
                        .iter()
                        .enumerate()
                        .take(dbg_ner.psi_span_width1.len())
                    {
                        if let Some(rarr) = row_v.as_arr() {
                            for (ci_l, rv) in rarr.iter().enumerate().take(3) {
                                if let Some(f) = rv.as_f64() {
                                    qat_vec.push(f);
                                    asm_vec.push(dbg_ner.psi_span_width1[ti][ci_l] as f64);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let r = pearson_r_f64(&qat_vec, &asm_vec);
    let max_diff = qat_vec
        .iter()
        .zip(asm_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let passed = tok_mismatches == 0 && !qat_vec.is_empty() && r >= 0.9995;
    println!(
        "{{\"passed\":{},\"pearson_r\":{:.8},\"max_abs_diff\":{:.8},\"num_elements\":{},\"tokenizer_mismatches\":{},\"stem_mode\":\"{}\",\"active_kernel\":\"{}\"}}",
        if passed { "true" } else { "false" },
        r,
        max_diff,
        qat_vec.len(),
        tok_mismatches,
        engine.config().stem_mode,
        engine.active_kernel().name()
    );
    Ok(if passed { 0 } else { 1 })
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx_f = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx_f.floor() as usize;
    let hi = idx_f.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx_f - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn run_bench_jsonl(
    engine: &FlashEngine,
    jsonl_path: &Path,
    mode: InferMode,
    warmup: usize,
    iters: usize,
) -> Result<(), String> {
    let raw = std::fs::read_to_string(jsonl_path)
        .map_err(|e| format!("Cannot read JSONL '{}': {e}", jsonl_path.display()))?;
    let mut texts = Vec::<String>::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json_bytes(trimmed.as_bytes())?;
        if let Some(obj) = val.as_obj() {
            if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                texts.push(t.to_string());
            }
        } else if let Some(t) = val.as_str() {
            texts.push(t.to_string());
        }
    }
    if texts.is_empty() {
        return Err("No texts found in JSONL benchmark input".into());
    }

    let total_bytes_per_pass: usize = texts.iter().map(|s| s.len()).sum();
    let total_chars_per_pass: usize = texts.iter().map(|s| s.chars().count()).sum();

    for _ in 0..warmup {
        for t in &texts {
            let sp = engine.predict_text(t, 0x7, mode);
            core::hint::black_box(&sp);
        }
    }

    let eff_iters = iters.max(1);
    let mut call_ms = Vec::with_capacity(eff_iters * texts.len());
    let mut total_spans = 0usize;
    let t_total = Instant::now();
    for _ in 0..eff_iters {
        for t in &texts {
            let t0 = Instant::now();
            let sp = engine.predict_text(t, 0x7, mode);
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_spans += sp.len();
            core::hint::black_box(&sp);
            call_ms.push(dt_ms);
        }
    }
    let wall_sec = t_total.elapsed().as_secs_f64();
    call_ms.sort_by(|a, b| a.total_cmp(b));

    let n_calls = call_ms.len() as f64;
    let mean_ms = call_ms.iter().sum::<f64>() / n_calls.max(1.0);
    let p50_ms = percentile_sorted(&call_ms, 0.50);
    let p90_ms = percentile_sorted(&call_ms, 0.90);
    let p95_ms = percentile_sorted(&call_ms, 0.95);
    let p99_ms = percentile_sorted(&call_ms, 0.99);
    let min_ms = call_ms.first().copied().unwrap_or(0.0);
    let max_ms = call_ms.last().copied().unwrap_or(0.0);
    let docs_per_sec = if wall_sec > 0.0 {
        n_calls / wall_sec
    } else {
        0.0
    };
    let chars_per_sec = if wall_sec > 0.0 {
        ((total_chars_per_pass * eff_iters) as f64) / wall_sec
    } else {
        0.0
    };
    let mib_per_sec = if wall_sec > 0.0 {
        ((total_bytes_per_pass * eff_iters) as f64) / (1024.0 * 1024.0 * wall_sec)
    } else {
        0.0
    };
    let cfg = engine.config();

    println!(
        "{{\"status\":\"ok\",\"mode\":\"{}\",\"kernel\":\"{}\",\"threads\":{},\"stem_mode\":\"{}\",\"n_layers\":{},\"max_span\":{},\"lex_bits\":{},\"file_size_bytes\":{},\"docs\":{},\"iters\":{},\"total_calls\":{},\"mean_ms\":{:.6},\"p50_ms\":{:.6},\"p90_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"min_ms\":{:.6},\"max_ms\":{:.6},\"docs_per_sec\":{:.2},\"chars_per_sec\":{:.1},\"mib_per_sec\":{:.3},\"total_spans\":{},\"peak_rss_mb\":{:.3}}}",
        if mode == InferMode::Ner { "ner" } else { "pii" },
        engine.active_kernel().name(),
        engine.num_threads(),
        cfg.stem_mode,
        cfg.n_layers,
        cfg.max_span,
        cfg.lex_bits,
        engine.file_size_bytes(),
        texts.len(),
        eff_iters,
        call_ms.len(),
        mean_ms,
        p50_ms,
        p90_ms,
        p95_ms,
        p99_ms,
        min_ms,
        max_ms,
        docs_per_sec,
        chars_per_sec,
        mib_per_sec,
        total_spans,
        current_peak_rss_mb()
    );
    Ok(())
}

/// Stream a large UTF-8 text file in 2 MiB newline-aligned blocks.
fn run_stream_file(
    engine: &FlashEngine,
    file_path: &Path,
    mode: InferMode,
    emit_json: bool,
) -> Result<(), String> {
    const BLOCK_CAP: usize = 2 * 1024 * 1024;
    let mut file = File::open(file_path)
        .map_err(|e| format!("Cannot open input file '{}': {e}", file_path.display()))?;
    let total_file_bytes = file.metadata().map(|m| m.len() as usize).unwrap_or(0);

    let mut buf = vec![0u8; BLOCK_CAP + 4096];
    let mut leftover = 0usize;
    let mut global_char_base = 0u32;
    let mut all_spans = Vec::<DecodedSpan>::with_capacity(64);

    let t0 = Instant::now();
    loop {
        let mut read_total = leftover;
        while read_total < BLOCK_CAP {
            let n = file
                .read(&mut buf[read_total..BLOCK_CAP])
                .map_err(|e| format!("Read error: {e}"))?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        if read_total == 0 {
            break;
        }

        let is_eof = read_total < BLOCK_CAP;
        let split_end = if is_eof {
            read_total
        } else {
            let mut cut = read_total;
            let min_cut = read_total.saturating_sub(65_536);
            while cut > min_cut && buf[cut - 1] != b'\n' {
                cut -= 1;
            }
            if cut == min_cut {
                cut = read_total;
                while cut > min_cut && buf[cut - 1] != b' ' {
                    cut -= 1;
                }
            }
            cut
        };

        let chunk_str = core::str::from_utf8(&buf[..split_end])
            .map_err(|e| format!("Invalid UTF-8 in input file: {e}"))?;
        let mut blk_spans = engine.predict_long_text(chunk_str, 0x7, mode);
        for sp in &mut blk_spans {
            sp.start_char += global_char_base;
            sp.end_char += global_char_base;
        }
        all_spans.extend_from_slice(&blk_spans);

        global_char_base = global_char_base.wrapping_add(count_utf8_chars(chunk_str.as_bytes()));
        leftover = read_total - split_end;
        if leftover > 0 {
            buf.copy_within(split_end..read_total, 0);
        }
        if is_eof && leftover == 0 {
            break;
        }
    }
    finalize_document_spans(&mut all_spans);
    let elapsed_sec = t0.elapsed().as_secs_f64();
    let size_mib = (total_file_bytes as f64) / (1024.0 * 1024.0);
    let mib_per_sec = if elapsed_sec > 0.0 {
        size_mib / elapsed_sec
    } else {
        0.0
    };
    let peak_rss = current_peak_rss_mb();

    if emit_json {
        println!(
            "{{\"status\":\"ok\",\"mode\":\"{}\",\"kernel\":\"{}\",\"threads\":{},\"size_bytes\":{},\"size_mib\":{:.4},\"elapsed_sec\":{:.6},\"throughput_mib_per_sec\":{:.2},\"span_count\":{},\"peak_rss_mb\":{:.3}}}",
            if mode == InferMode::Ner { "ner" } else { "pii" },
            engine.active_kernel().name(),
            engine.num_threads(),
            total_file_bytes,
            size_mib,
            elapsed_sec,
            mib_per_sec,
            all_spans.len(),
            peak_rss
        );
    } else {
        println!(
            "Processed {:.2} MiB in {:.4} s ({:.1} MiB/s) | kernel={} threads={} spans={} peak_rss={:.2} MB",
            size_mib,
            elapsed_sec,
            mib_per_sec,
            engine.active_kernel().name(),
            engine.num_threads(),
            all_spans.len(),
            peak_rss
        );
    }
    Ok(())
}

fn run_bench_kernels(emit_json: bool) {
    let shapes = [
        (
            "short_qkv_25x256x768",
            25usize,
            256usize,
            768usize,
            4000usize,
        ),
        ("short_delta_25x256x400", 25, 256, 400, 5000),
        ("chunk_qkv_160x256x768", 160, 256, 768, 1200),
        ("chunk_ffn_up_160x256x512", 160, 256, 512, 1500),
        ("chunk_ffn_dn_160x512x256", 160, 512, 256, 1500),
    ];

    let mut entries_json = Vec::new();
    for &(label, m, k, n, iters) in &shapes {
        let u_pad = vec![135u8; m * k];
        let w_rm = vec![3i8; n * k];
        let (w_vnni, bc_i8) = pack_i8_vnni_tile_host(&w_rm, n, k);
        let (w_u4, bc_u4) = pack_u4_tmac_lut_host(&w_rm, n, k);
        let mut out = vec![0i32; m * n];
        let macs_per_iter = (m * k * n) as f64;

        for kind in [
            KernelKind::ScalarRef,
            KernelKind::Avx2,
            KernelKind::Avx2Vnni,
            KernelKind::TmacLut4,
        ] {
            if !kind.is_supported() {
                continue;
            }
            let eff_iters = if kind == KernelKind::ScalarRef {
                (iters / 20).max(10)
            } else {
                iters
            };
            for _ in 0..10 {
                if kind == KernelKind::TmacLut4 {
                    gemm_u4_i32_dispatch(kind, &u_pad, &w_u4, &bc_u4, &mut out, m, n, k);
                } else {
                    gemm_vnni_i32_dispatch(kind, &u_pad, &w_vnni, &bc_i8, &mut out, m, n, k);
                }
            }
            let t0 = Instant::now();
            for _ in 0..eff_iters {
                if kind == KernelKind::TmacLut4 {
                    gemm_u4_i32_dispatch(kind, &u_pad, &w_u4, &bc_u4, &mut out, m, n, k);
                } else {
                    gemm_vnni_i32_dispatch(kind, &u_pad, &w_vnni, &bc_i8, &mut out, m, n, k);
                }
                core::hint::black_box(&out);
            }
            let sec = t0.elapsed().as_secs_f64();
            let us_per_call = (sec * 1e6) / (eff_iters as f64);
            let gmac_s = (macs_per_iter * (eff_iters as f64)) / (sec * 1e9);
            if emit_json {
                entries_json.push(format!(
                    "{{\"shape\":\"{label}\",\"m\":{m},\"k\":{k},\"n\":{n},\"kernel\":\"{}\",\"us_per_call\":{us_per_call:.3},\"gmac_per_sec\":{gmac_s:.2}}}",
                    kind.name()
                ));
            } else {
                println!(
                    "{label:28} | {:10} | {:8.3} us | {:7.2} GMAC/s",
                    kind.name(),
                    us_per_call,
                    gmac_s
                );
            }
        }
    }

    let mut x_fwht = vec![0.5f32; 160 * 256];
    for _ in 0..100 {
        fwht_blocks_inplace(&mut x_fwht, 256);
    }
    let t_fw = Instant::now();
    let fw_iters = 10_000usize;
    for _ in 0..fw_iters {
        fwht_blocks_inplace(&mut x_fwht, 256);
        core::hint::black_box(&x_fwht);
    }
    let fw_us = (t_fw.elapsed().as_secs_f64() * 1e6) / (fw_iters as f64);

    if emit_json {
        println!(
            "{{\"kernels\":[{}],\"fwht256_m160_us\":{:.4}}}",
            entries_json.join(","),
            fw_us
        );
    } else {
        println!(
            "FWHT-256 (M=160, D=256): {:.3} us/chunk ({:.2} ns/token)",
            fw_us,
            (fw_us * 1000.0) / 160.0
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }

    let mut verify_kernels = false;
    let mut bench_kernels = false;
    let mut emit_json = false;
    let mut pin_0_3 = false;
    let mut pin_core: Option<usize> = None;
    let mut affinity_mask: Option<usize> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut golden_path: Option<PathBuf> = None;
    let mut bench_jsonl_path: Option<PathBuf> = None;
    let mut input_file: Option<PathBuf> = None;
    let mut single_text: Option<String> = None;
    let mut warmup_iters: usize = 20;
    let mut bench_iters: usize = 100;
    let mut threads: usize = env::var("FLASH_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let mut mode_str = "pii".to_string();
    let mut kernel_str = "auto".to_string();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--verify-kernels" | "--self-test" | "--test-kernels" | "verify-kernels" => {
                verify_kernels = true;
            }
            "--bench-kernels" => bench_kernels = true,
            "--json" => emit_json = true,
            "--pin-cores-0-3" => pin_0_3 = true,
            "--pin-core-0" => pin_core = Some(0),
            "--pin-core" => {
                i += 1;
                if i < args.len() {
                    pin_core = args[i].parse().ok();
                }
            }
            "--affinity-mask" => {
                i += 1;
                if i < args.len() {
                    let s = args[i].trim();
                    affinity_mask =
                        if let Some(hx) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                            usize::from_str_radix(hx, 16).ok()
                        } else {
                            s.parse().ok()
                        };
                }
            }
            "--warmup" => {
                i += 1;
                if i < args.len() {
                    warmup_iters = args[i].parse().unwrap_or(20);
                }
            }
            "--iters" => {
                i += 1;
                if i < args.len() {
                    bench_iters = args[i].parse().unwrap_or(100);
                }
            }
            "--model" | "--checkpoint" => {
                i += 1;
                if i < args.len() {
                    model_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--verify-golden" => {
                i += 1;
                if i < args.len() {
                    golden_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--bench-jsonl" => {
                i += 1;
                if i < args.len() {
                    bench_jsonl_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--input-10mb" | "--long-file" | "--input" | "--file" => {
                i += 1;
                if i < args.len() {
                    input_file = Some(PathBuf::from(&args[i]));
                }
            }
            "--text" => {
                i += 1;
                if i < args.len() {
                    single_text = Some(args[i].clone());
                }
            }
            "--threads" | "-t" => {
                i += 1;
                if i < args.len() {
                    threads = args[i].parse().unwrap_or(4);
                }
            }
            "--mode" => {
                i += 1;
                if i < args.len() {
                    mode_str = args[i].clone();
                }
            }
            "--kernel" => {
                i += 1;
                if i < args.len() {
                    kernel_str = args[i].clone();
                }
            }
            other if !other.starts_with('-') => {
                if model_path.is_none() && other.ends_with(".fln") {
                    model_path = Some(PathBuf::from(other));
                } else if input_file.is_none() {
                    input_file = Some(PathBuf::from(other));
                }
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(mask) = affinity_mask {
        if mask != 0 {
            pin_process_affinity_mask(mask);
        }
    } else if let Some(c) = pin_core {
        pin_process_affinity_mask(1usize << c.min(63));
    } else if pin_0_3 {
        pin_process_affinity_mask(0x0F);
    }

    if verify_kernels {
        let rep = verify_all_kernels_self_test();
        let backends_json: Vec<String> = rep
            .tested_backends
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect();
        println!(
            "{{\"passed\":{},\"i32_errors\":{},\"tested_shapes\":{},\"backends\":[{}]}}",
            if rep.i32_errors == 0 { "true" } else { "false" },
            rep.i32_errors,
            rep.tested_shapes,
            backends_json.join(",")
        );
        std::process::exit(if rep.i32_errors == 0 { 0 } else { 1 });
    }

    if bench_kernels {
        run_bench_kernels(emit_json);
        return;
    }

    let Some(mpath) = model_path else {
        eprintln!("Error: --model <path.fln> is required");
        std::process::exit(2);
    };

    let mode = match InferMode::from_str_opt(Some(&mode_str)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(2);
        }
    };

    let engine = match FlashEngine::open(&mpath, threads) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("Error opening model: {e}");
            std::process::exit(1);
        }
    };

    if kernel_str != "auto" {
        let k = match kernel_str.to_ascii_lowercase().as_str() {
            "scalar" | "scalar_ref" => KernelKind::ScalarRef,
            "avx2" => KernelKind::Avx2,
            "avx2vnni" | "avxvnni" => KernelKind::Avx2Vnni,
            "avx512vnni" => KernelKind::Avx512Vnni,
            "tmac_lut4" | "tmac" => KernelKind::TmacLut4,
            _ => KernelKind::Auto,
        };
        if let Err(e) = engine.set_kernel(k) {
            eprintln!("Error setting kernel: {e}");
            std::process::exit(1);
        }
    }

    if let Some(gp) = golden_path {
        match run_verify_golden(&engine, &gp) {
            Ok(code) => std::process::exit(code),
            Err(e) => {
                eprintln!("Golden verification error: {e}");
                std::process::exit(1);
            }
        }
    }

    if let Some(bjp) = bench_jsonl_path {
        if let Err(e) = run_bench_jsonl(&engine, &bjp, mode, warmup_iters, bench_iters) {
            eprintln!("Benchmark JSONL error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(fp) = input_file {
        if let Err(e) = run_stream_file(&engine, &fp, mode, emit_json) {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(txt) = single_text {
        let spans = engine.predict_text(&txt, 0x7, mode);
        let labels = engine.labels();
        if emit_json {
            let mut items = Vec::with_capacity(spans.len());
            for sp in spans {
                items.push(format!(
                    "{{\"start\":{},\"end\":{},\"label\":\"{}\",\"score\":{:.5}}}",
                    sp.start_char, sp.end_char, labels[sp.label_id as usize], sp.score
                ));
            }
            println!(
                "{{\"spans\":[{}],\"peak_rss_mb\":{:.3}}}",
                items.join(","),
                current_peak_rss_mb()
            );
        } else {
            for sp in spans {
                println!(
                    "[{}] {}..{} score={:.4}",
                    labels[sp.label_id as usize], sp.start_char, sp.end_char, sp.score
                );
            }
        }
    }
}
