//! Zero-copy C ABI (`flash_engine.dll` / `libflash_engine.so`) matching `include/flash_engine.h`,
//! extended with batch prediction, exact token inspection, and debug chunk potentials.

use std::cell::RefCell;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;

use crate::kernels::KernelKind;
use crate::layers::InferMode;
use crate::{FlashEngine, TokenDebugInfo, TokenV020DebugInfo};

thread_local! {
    static LAST_ERR_BUF: RefCell<Vec<u8>> = RefCell::new(vec![0u8]);
}

fn set_last_error(msg: &str) {
    LAST_ERR_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        for &b in msg.as_bytes() {
            if b != 0 {
                buf.push(b);
            }
        }
        buf.push(0);
    });
}

fn parse_mode_id(mode_id: i32) -> Result<InferMode, i64> {
    match mode_id {
        0 => Ok(InferMode::Pii),
        1 => Ok(InferMode::Ner),
        _ => {
            set_last_error("Invalid mode_id: expected 0 (FLASH_MODE_PII) or 1 (FLASH_MODE_NER)");
            Err(-4)
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FlashSpanC {
    pub start_char: u32,
    pub end_char: u32,
    pub label_id: u32,
    pub score: f32,
}

pub struct FlashEngineHandle {
    pub inner: FlashEngine,
}

#[no_mangle]
pub extern "C" fn flash_last_error() -> *const c_char {
    LAST_ERR_BUF.with(|cell| cell.borrow().as_ptr() as *const c_char)
}

/// Open a `.fln` model file and return an opaque engine handle, or NULL on error.
///
/// # Safety
/// `model_path_utf8` must be a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_open(
    model_path_utf8: *const c_char,
    num_threads: usize,
) -> *mut FlashEngineHandle {
    if model_path_utf8.is_null() {
        set_last_error("model_path_utf8 is NULL");
        return core::ptr::null_mut();
    }
    let path_str = match CStr::from_ptr(model_path_utf8).to_str() {
        Ok(s) => s,
        Err(e) => {
            set_last_error(&format!("Invalid UTF-8 path: {e}"));
            return core::ptr::null_mut();
        }
    };
    match FlashEngine::open(Path::new(path_str), num_threads) {
        Ok(inner) => Box::into_raw(Box::new(FlashEngineHandle { inner })),
        Err(e) => {
            set_last_error(&e);
            core::ptr::null_mut()
        }
    }
}

/// Destroy an engine handle previously returned by `flash_engine_open`.
///
/// # Safety
/// `engine` must be NULL or a live pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_free(engine: *mut FlashEngineHandle) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Return mapped `.fln` file size in bytes.
///
/// # Safety
/// `engine` must be NULL or a valid pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_file_size(engine: *const FlashEngineHandle) -> usize {
    if engine.is_null() {
        return 0;
    }
    (*engine).inner.file_size_bytes()
}

/// Return the engine's `stem_mode` (`"katana_v020"`, `"u2"`, or `"v1"`) as a static NUL-terminated ASCII string.
///
/// # Safety
/// `engine` must be NULL or a valid pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_stem_mode(engine: *const FlashEngineHandle) -> *const c_char {
    if engine.is_null() {
        return c"null".as_ptr();
    }
    match (*engine).inner.config().stem_mode.as_str() {
        "katana_v020" => c"katana_v020".as_ptr(),
        "u2" => c"u2".as_ptr(),
        _ => c"v1".as_ptr(),
    }
}

/// Return number of configured entity labels.
///
/// # Safety
/// `engine` must be NULL or a valid pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_num_labels(engine: *const FlashEngineHandle) -> usize {
    if engine.is_null() {
        return 0;
    }
    (*engine).inner.labels().len()
}

/// Copy UTF-8 label name `idx` into `out_buf` (up to `out_cap` bytes) and return full byte length.
///
/// # Safety
/// `engine` must be valid; `out_buf` writable for `out_cap` bytes if non-null.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_label_name(
    engine: *const FlashEngineHandle,
    idx: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if engine.is_null() {
        return -1;
    }
    let labels = (*engine).inner.labels();
    let Some(lbl) = labels.get(idx) else {
        return -2;
    };
    let b = lbl.as_bytes();
    if !out_buf.is_null() && out_cap > 0 {
        let n = b.len().min(out_cap);
        core::ptr::copy_nonoverlapping(b.as_ptr(), out_buf, n);
    }
    b.len() as i64
}

/// Override the active kernel backend for `engine`.
///
/// # Safety
/// `engine` must be a valid pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_set_kernel(
    engine: *mut FlashEngineHandle,
    kernel_kind: i32,
) -> i32 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    let Some(k) = KernelKind::from_i32(kernel_kind) else {
        set_last_error("Invalid FlashKernelKind enum value");
        return -1;
    };
    match (*engine).inner.set_kernel(k) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(&e);
            -1
        }
    }
}

/// Return the active kernel name as a static NUL-terminated ASCII string.
///
/// # Safety
/// `engine` must be NULL or a valid pointer returned by `flash_engine_open`.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_active_kernel_name(
    engine: *const FlashEngineHandle,
) -> *const c_char {
    if engine.is_null() {
        return c"null".as_ptr();
    }
    match (*engine).inner.active_kernel() {
        KernelKind::Auto => c"auto".as_ptr(),
        KernelKind::ScalarRef => c"scalar_ref".as_ptr(),
        KernelKind::Avx2 => c"avx2".as_ptr(),
        KernelKind::Avx2Vnni => c"avx2vnni".as_ptr(),
        KernelKind::Avx512Vnni => c"avx512vnni".as_ptr(),
        KernelKind::TmacLut4 => c"tmac_lut4".as_ptr(),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn predict_common_c(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    label_mask: u32,
    mode_id: i32,
    long_mode: bool,
    out_spans: *mut FlashSpanC,
    out_cap: usize,
) -> i64 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    let mode = match parse_mode_id(mode_id) {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    if text_byte_len == 0 {
        return 0;
    }
    if text_ptr.is_null() {
        set_last_error("text_ptr is NULL with non-zero length");
        return -2;
    }
    let bytes = core::slice::from_raw_parts(text_ptr, text_byte_len);
    let Ok(text) = core::str::from_utf8(bytes) else {
        set_last_error("Input text is not valid UTF-8");
        return -3;
    };
    let spans = if long_mode {
        (*engine).inner.predict_long_text(text, label_mask, mode)
    } else {
        (*engine).inner.predict_text(text, label_mask, mode)
    };
    if !out_spans.is_null() && out_cap > 0 {
        let n_copy = spans.len().min(out_cap);
        for (i, sp) in spans.iter().take(n_copy).enumerate() {
            *out_spans.add(i) = FlashSpanC {
                start_char: sp.start_char,
                end_char: sp.end_char,
                label_id: sp.label_id,
                score: sp.score,
            };
        }
    }
    spans.len() as i64
}

/// Predict entity spans on a UTF-8 buffer.
///
/// # Safety
/// `engine` must be valid, `text_ptr` readable for `text_byte_len` bytes, and `out_spans` writable for `out_cap` elements.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_predict(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    label_mask: u32,
    mode_id: i32,
    out_spans: *mut FlashSpanC,
    out_cap: usize,
) -> i64 {
    predict_common_c(
        engine,
        text_ptr,
        text_byte_len,
        label_mask,
        mode_id,
        false,
        out_spans,
        out_cap,
    )
}

/// Predict entity spans on a long UTF-8 document using parallel window streaming.
///
/// # Safety
/// `engine` must be valid, `text_ptr` readable for `text_byte_len` bytes, and `out_spans` writable for `out_cap` elements.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_predict_long(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    label_mask: u32,
    mode_id: i32,
    out_spans: *mut FlashSpanC,
    out_cap: usize,
) -> i64 {
    predict_common_c(
        engine,
        text_ptr,
        text_byte_len,
        label_mask,
        mode_id,
        true,
        out_spans,
        out_cap,
    )
}

/// Batch predict entity spans across `num_texts` UTF-8 buffers in parallel.
/// Writes `num_texts + 1` cumulative span offsets into `out_doc_offsets` (if non-null) and up to
/// `out_spans_cap` flat `FlashSpanC` records into `out_spans`, returning total emitted spans.
///
/// # Safety
/// All input/output pointers must be valid for their respective counts.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flash_engine_predict_batch(
    engine: *const FlashEngineHandle,
    text_ptrs: *const *const u8,
    text_lens: *const usize,
    num_texts: usize,
    label_mask: u32,
    mode_id: i32,
    out_spans: *mut FlashSpanC,
    out_spans_cap: usize,
    out_doc_offsets: *mut u32,
) -> i64 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    let mode = match parse_mode_id(mode_id) {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    if num_texts == 0 {
        if !out_doc_offsets.is_null() {
            *out_doc_offsets = 0;
        }
        return 0;
    }
    if text_ptrs.is_null() || text_lens.is_null() {
        set_last_error("text_ptrs or text_lens is NULL");
        return -2;
    }
    let ptrs = core::slice::from_raw_parts(text_ptrs, num_texts);
    let lens = core::slice::from_raw_parts(text_lens, num_texts);
    let mut texts = Vec::with_capacity(num_texts);
    for (&p, &l) in ptrs.iter().zip(lens.iter()) {
        if l == 0 {
            texts.push("");
        } else {
            if p.is_null() {
                set_last_error("NULL text pointer in batch");
                return -2;
            }
            let bs = core::slice::from_raw_parts(p, l);
            let Ok(s) = core::str::from_utf8(bs) else {
                set_last_error("Invalid UTF-8 in batch text");
                return -3;
            };
            texts.push(s);
        }
    }
    let batch_res = (*engine).inner.predict_batch(&texts, label_mask, mode);
    let mut total_spans = 0usize;
    if !out_doc_offsets.is_null() {
        *out_doc_offsets = 0;
    }
    for (doc_i, doc_spans) in batch_res.iter().enumerate() {
        if !out_spans.is_null() && total_spans < out_spans_cap {
            let can_write = doc_spans.len().min(out_spans_cap - total_spans);
            for (k, sp) in doc_spans.iter().take(can_write).enumerate() {
                *out_spans.add(total_spans + k) = FlashSpanC {
                    start_char: sp.start_char,
                    end_char: sp.end_char,
                    label_id: sp.label_id,
                    score: sp.score,
                };
            }
        }
        total_spans += doc_spans.len();
        if !out_doc_offsets.is_null() {
            *out_doc_offsets.add(doc_i + 1) = total_spans as u32;
        }
    }
    total_spans as i64
}

/// Tokenize a UTF-8 buffer using the engine's active `stem_mode` (`"katana_v020"`, `"u2"`, or `"v1"`),
/// writing up to `out_cap` `TokenDebugInfo` records into `out_toks` and returning total token count.
///
/// # Safety
/// `engine` must be valid, `text_ptr` readable for `text_byte_len` bytes, and `out_toks` writable for `out_cap` elements.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_tokenize(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    out_toks: *mut TokenDebugInfo,
    out_cap: usize,
) -> i64 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    if text_byte_len == 0 {
        return 0;
    }
    if text_ptr.is_null() {
        set_last_error("text_ptr is NULL with non-zero length");
        return -2;
    }
    let bytes = core::slice::from_raw_parts(text_ptr, text_byte_len);
    let Ok(text) = core::str::from_utf8(bytes) else {
        set_last_error("Input text is not valid UTF-8");
        return -3;
    };
    let toks = (*engine).inner.tokenize_all(text);
    if !out_toks.is_null() && out_cap > 0 {
        let n_copy = toks.len().min(out_cap);
        core::ptr::copy_nonoverlapping(toks.as_ptr(), out_toks, n_copy);
    }
    toks.len() as i64
}

/// Tokenize a UTF-8 buffer in `katana_v020` mode, writing up to `out_cap` `TokenV020DebugInfo`
/// records into `out_toks` and returning total token count.
///
/// # Safety
/// `engine` must be valid, `text_ptr` readable for `text_byte_len` bytes, and `out_toks` writable for `out_cap` elements.
#[no_mangle]
pub unsafe extern "C" fn flash_engine_tokenize_v020(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    out_toks: *mut TokenV020DebugInfo,
    out_cap: usize,
) -> i64 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    if text_byte_len == 0 {
        return 0;
    }
    if text_ptr.is_null() {
        set_last_error("text_ptr is NULL with non-zero length");
        return -2;
    }
    let bytes = core::slice::from_raw_parts(text_ptr, text_byte_len);
    let Ok(text) = core::str::from_utf8(bytes) else {
        set_last_error("Input text is not valid UTF-8");
        return -3;
    };
    let toks = (*engine).inner.tokenize_all_v020(text);
    if !out_toks.is_null() && out_cap > 0 {
        let n_copy = toks.len().min(out_cap);
        core::ptr::copy_nonoverlapping(toks.as_ptr(), out_toks, n_copy);
    }
    toks.len() as i64
}

/// Compute raw first-chunk potentials (`scout_logit`, `psi_o`, `psi_span_width0`, `spans`) with
/// Scout bypassed, mapping decoded spans to Unicode scalar character offsets matching
/// `flash_engine_predict`. Returns `valid_len` (or negative on error).
///
/// # Safety
/// All output buffers must be valid for their respective capacities if non-null.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn flash_engine_debug_chunk(
    engine: *const FlashEngineHandle,
    text_ptr: *const u8,
    text_byte_len: usize,
    mode_id: i32,
    out_scout_logit: *mut f32,
    out_psi_o: *mut f32,
    out_psi_w0: *mut f32,
    out_cap_tokens: usize,
    out_spans: *mut FlashSpanC,
    out_spans_cap: usize,
    out_num_spans: *mut usize,
) -> i64 {
    if engine.is_null() {
        set_last_error("engine handle is NULL");
        return -1;
    }
    let mode = match parse_mode_id(mode_id) {
        Ok(m) => m,
        Err(rc) => return rc,
    };
    let text = if text_byte_len == 0 {
        ""
    } else {
        if text_ptr.is_null() {
            set_last_error("text_ptr is NULL with non-zero length");
            return -2;
        }
        let bytes = core::slice::from_raw_parts(text_ptr, text_byte_len);
        let Ok(s) = core::str::from_utf8(bytes) else {
            set_last_error("Input text is not valid UTF-8");
            return -3;
        };
        s
    };
    let dbg = (*engine).inner.debug_first_chunk(text, mode);
    if !out_scout_logit.is_null() {
        *out_scout_logit = dbg.scout_logit;
    }
    let n_tok = dbg.valid_len.min(out_cap_tokens);
    if !out_psi_o.is_null() && n_tok > 0 {
        core::ptr::copy_nonoverlapping(dbg.psi_o.as_ptr(), out_psi_o, n_tok);
    }
    if !out_psi_w0.is_null() && n_tok > 0 {
        for (i, row) in dbg.psi_span_width0.iter().take(n_tok).enumerate() {
            *out_psi_w0.add(i * 3) = row[0];
            *out_psi_w0.add(i * 3 + 1) = row[1];
            *out_psi_w0.add(i * 3 + 2) = row[2];
        }
    }
    if !out_num_spans.is_null() {
        *out_num_spans = dbg.spans.len();
    }
    if !out_spans.is_null() && out_spans_cap > 0 {
        let toks = if dbg.spans.is_empty() {
            Vec::new()
        } else {
            (*engine).inner.tokenize_all(text)
        };
        let n_sp = dbg.spans.len().min(out_spans_cap);
        for (i, &(s_tok, e_tok, lbl_id, score)) in dbg.spans.iter().take(n_sp).enumerate() {
            let (start_char, end_char) = if s_tok < toks.len() && e_tok < toks.len() {
                (toks[s_tok].char_start, toks[e_tok].char_end)
            } else {
                (s_tok as u32, e_tok as u32)
            };
            *out_spans.add(i) = FlashSpanC {
                start_char,
                end_char,
                label_id: lbl_id as u32,
                score,
            };
        }
    }
    dbg.valid_len as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_c_abi_layouts_and_mode_id_validation() {
        assert_eq!(core::mem::size_of::<FlashSpanC>(), 16);
        assert_eq!(core::mem::size_of::<TokenDebugInfo>(), 48);
        assert_eq!(core::mem::size_of::<TokenV020DebugInfo>(), 64);

        assert_eq!(parse_mode_id(0), Ok(InferMode::Pii));
        assert_eq!(parse_mode_id(1), Ok(InferMode::Ner));
        assert_eq!(parse_mode_id(-1), Err(-4));
        assert_eq!(parse_mode_id(99), Err(-4));

        let err = unsafe { CStr::from_ptr(flash_last_error()) }
            .to_str()
            .unwrap();
        assert!(err.contains("Invalid mode_id"));
    }

    #[test]
    fn test_c_abi_debug_chunk_char_offsets_and_bad_mode() {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flashner.fln");
        if !model_path.exists() {
            return;
        }
        let c_path = std::ffi::CString::new(model_path.to_str().unwrap()).unwrap();
        let handle = unsafe { flash_engine_open(c_path.as_ptr(), 1) };
        assert!(!handle.is_null());

        let sample = "Charles d'Artagnan в Москве.";
        let raw = sample.as_bytes();
        let mut spans = [FlashSpanC {
            start_char: 0,
            end_char: 0,
            label_id: 0,
            score: 0.0,
        }; 16];

        let bad_pred = unsafe {
            flash_engine_predict(
                handle,
                raw.as_ptr(),
                raw.len(),
                0x7,
                99,
                spans.as_mut_ptr(),
                spans.len(),
            )
        };
        assert_eq!(bad_pred, -4);

        let mut scout = 0.0f32;
        let mut psi_o = [0.0f32; 16];
        let mut psi_w0 = [0.0f32; 48];
        let mut n_spans = 0usize;
        let bad_dbg = unsafe {
            flash_engine_debug_chunk(
                handle,
                raw.as_ptr(),
                raw.len(),
                99,
                &mut scout,
                psi_o.as_mut_ptr(),
                psi_w0.as_mut_ptr(),
                16,
                spans.as_mut_ptr(),
                spans.len(),
                &mut n_spans,
            )
        };
        assert_eq!(bad_dbg, -4);

        let valid_len = unsafe {
            flash_engine_debug_chunk(
                handle,
                raw.as_ptr(),
                raw.len(),
                1,
                &mut scout,
                psi_o.as_mut_ptr(),
                psi_w0.as_mut_ptr(),
                16,
                spans.as_mut_ptr(),
                spans.len(),
                &mut n_spans,
            )
        };
        assert_eq!(valid_len, 7);
        assert!(n_spans >= 2);

        let chars: Vec<char> = sample.chars().collect();
        let texts: Vec<String> = spans[..n_spans.min(spans.len())]
            .iter()
            .map(|sp| {
                chars[sp.start_char as usize..sp.end_char as usize]
                    .iter()
                    .collect()
            })
            .collect();
        assert!(texts.iter().any(|s| s == "Charles d'Artagnan"));
        assert!(texts.iter().any(|s| s == "Москве"));

        unsafe { flash_engine_free(handle) };
    }
}
