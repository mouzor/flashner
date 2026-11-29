//! Zero-copy C ABI (`flash_engine.dll` / `libflash_engine.so`) matching `include/flash_engine.h`.

use std::cell::RefCell;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;

use crate::kernels::KernelKind;
use crate::layers::InferMode;
use crate::FlashEngine;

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
    let mode = if mode_id == 1 {
        InferMode::Ner
    } else {
        InferMode::Pii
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
