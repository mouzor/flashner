#ifndef FLASH_ENGINE_H
#define FLASH_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(FLASH_ENGINE_EXPORTS)
#    define FLASH_API __declspec(dllexport)
#  else
#    define FLASH_API __declspec(dllimport)
#  endif
#else
#  define FLASH_API __attribute__((visibility("default")))
#endif

/** Opaque handle to an mmap-backed FlashNER v0.2.0 engine instance. */
typedef struct FlashEngineHandle FlashEngineHandle;

/** Decoded entity span returned over the zero-copy C ABI (16 bytes). */
typedef struct FlashSpanC {
    uint32_t start_char;
    uint32_t end_char;
    uint32_t label_id;   /* 0 = PER, 1 = LOC, 2 = ORG */
    float    score;      /* Calibrated Semi-Markov CRF posterior */
} FlashSpanC;

/** Per-token diagnostic record returned by `flash_engine_tokenize` (48 bytes). */
typedef struct TokenDebugInfo {
    uint32_t char_start;
    uint32_t char_end;
    uint64_t h64;
    uint32_t lex_slot;
    uint16_t ortho_id;
    uint8_t  in_vocab;
    uint8_t  _pad;
    uint16_t ngrams[12];
} TokenDebugInfo;

/** Full Katana v0.2.0 per-token diagnostic record returned by `flash_engine_tokenize_v020` (64 bytes). */
typedef struct TokenV020DebugInfo {
    uint32_t char_start;
    uint32_t char_end;
    uint64_t stem_m61;
    uint32_t lex_slot;
    uint16_t ortho_id;
    uint8_t  tok_flags_b0;
    uint8_t  tok_flags_b1;
    uint16_t ngrams[12];
    uint8_t  _reserved[16];
} TokenV020DebugInfo;

/** Kernel ISA backend selector (0 = auto cpuid dispatch). */
typedef enum FlashKernelKind {
    FLASH_KERNEL_AUTO        = 0,
    FLASH_KERNEL_SCALAR_REF  = 1,
    FLASH_KERNEL_AVX2        = 2,
    FLASH_KERNEL_AVX2_VNNI   = 3,
    FLASH_KERNEL_AVX512_VNNI = 4,
    FLASH_KERNEL_TMAC_LUT4   = 5
} FlashKernelKind;

/** Semi-Markov CRF head selector (0 = PII, 1 = NER). */
typedef enum FlashInferMode {
    FLASH_MODE_PII = 0,
    FLASH_MODE_NER = 1
} FlashInferMode;

/**
 * Open a `.fln` model file via 64-byte aligned read-only mmap and initialize
 * `num_threads` worker threads (each bounded to <= 512 KB ThreadWorkspace).
 * Returns NULL on error (call `flash_last_error()` for details).
 */
FLASH_API FlashEngineHandle* flash_engine_open(
    const char* model_path_utf8,
    size_t      num_threads
);

/** Destroy an engine instance, joining worker threads and unmapping the model. */
FLASH_API void flash_engine_free(FlashEngineHandle* engine);

/** Return mapped `.fln` file size in bytes. */
FLASH_API size_t flash_engine_file_size(const FlashEngineHandle* engine);

/** Return engine `stem_mode` ("katana_v020", "u2", or "v1") as a static ASCII string. */
FLASH_API const char* flash_engine_stem_mode(const FlashEngineHandle* engine);

/** Return number of configured entity labels. */
FLASH_API size_t flash_engine_num_labels(const FlashEngineHandle* engine);

/** Copy UTF-8 label name `idx` into `out_buf` (up to `out_cap` bytes) and return full byte length. */
FLASH_API int64_t flash_engine_label_name(
    const FlashEngineHandle* engine,
    size_t                   idx,
    uint8_t*                 out_buf,
    size_t                   out_cap
);

/** Override kernel ISA backend (returns 0 on success, -1 if unsupported on host CPU). */
FLASH_API int32_t flash_engine_set_kernel(
    FlashEngineHandle* engine,
    int32_t            kernel_kind
);

/** Return active kernel ISA name as a static null-terminated ASCII string. */
FLASH_API const char* flash_engine_active_kernel_name(
    const FlashEngineHandle* engine
);

/**
 * Predict entity spans on a UTF-8 string (`text_ptr`, `text_byte_len`).
 * `label_mask` bitmask: bit 0 = PER, bit 1 = LOC, bit 2 = ORG (`0x7` = all).
 * `mode_id`: `0 = FLASH_MODE_PII`, `1 = FLASH_MODE_NER`.
 * Writes up to `out_cap` spans to `out_spans` and returns total span count
 * (or negative error code: -1 null handle, -2 null buffer, -3 invalid UTF-8, -4 invalid `mode_id`).
 */
FLASH_API int64_t flash_engine_predict(
    const FlashEngineHandle* engine,
    const uint8_t*           text_ptr,
    size_t                   text_byte_len,
    uint32_t                 label_mask,
    int32_t                  mode_id,
    FlashSpanC*              out_spans,
    size_t                   out_cap
);

/**
 * Predict entity spans on a long UTF-8 document using parallel window streaming.
 */
FLASH_API int64_t flash_engine_predict_long(
    const FlashEngineHandle* engine,
    const uint8_t*           text_ptr,
    size_t                   text_byte_len,
    uint32_t                 label_mask,
    int32_t                  mode_id,
    FlashSpanC*              out_spans,
    size_t                   out_cap
);

/**
 * Batch predict entity spans across `num_texts` UTF-8 buffers in parallel.
 * Writes `num_texts + 1` cumulative span offsets into `out_doc_offsets` (if non-null)
 * and up to `out_spans_cap` flat `FlashSpanC` records into `out_spans`.
 */
FLASH_API int64_t flash_engine_predict_batch(
    const FlashEngineHandle* engine,
    const uint8_t* const*    text_ptrs,
    const size_t*            text_lens,
    size_t                   num_texts,
    uint32_t                 label_mask,
    int32_t                  mode_id,
    FlashSpanC*              out_spans,
    size_t                   out_spans_cap,
    uint32_t*                out_doc_offsets
);

/** Tokenize a UTF-8 buffer using the active `stem_mode`, writing up to `out_cap` records. */
FLASH_API int64_t flash_engine_tokenize(
    const FlashEngineHandle* engine,
    const uint8_t*           text_ptr,
    size_t                   text_byte_len,
    TokenDebugInfo*          out_toks,
    size_t                   out_cap
);

/**
 * Tokenize a UTF-8 buffer in `katana_v020` mode, writing up to `out_cap` 64-byte
 * `TokenV020DebugInfo` records and returning total token count (or negative error code).
 */
FLASH_API int64_t flash_engine_tokenize_v020(
    const FlashEngineHandle* engine,
    const uint8_t*           text_ptr,
    size_t                   text_byte_len,
    TokenV020DebugInfo*      out_toks,
    size_t                   out_cap
);

/**
 * Compute raw first-chunk potentials with Scout bypassed for golden verification.
 * When `out_spans` is non-null (`out_spans_cap > 0`), writes decoded spans with Unicode scalar
 * character offsets matching `flash_engine_predict`. Returns `valid_len` (or negative error code).
 */
FLASH_API int64_t flash_engine_debug_chunk(
    const FlashEngineHandle* engine,
    const uint8_t*           text_ptr,
    size_t                   text_byte_len,
    int32_t                  mode_id,
    float*                   out_scout_logit,
    float*                   out_psi_o,
    float*                   out_psi_w0,
    size_t                   out_cap_tokens,
    FlashSpanC*              out_spans,
    size_t                   out_spans_cap,
    size_t*                  out_num_spans
);

/** Return thread-local last error message (null-terminated UTF-8). */
FLASH_API const char* flash_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* FLASH_ENGINE_H */
