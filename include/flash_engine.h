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

/** Opaque handle to an mmap-backed FlashNER engine instance. */
typedef struct FlashEngineHandle FlashEngineHandle;

/** Decoded entity span returned over the zero-copy C ABI (16 bytes). */
typedef struct FlashSpanC {
    uint32_t start_char;
    uint32_t end_char;
    uint32_t label_id;   /* 0 = PER, 1 = LOC, 2 = ORG */
    float    score;      /* Calibrated Semi-Markov CRF posterior */
} FlashSpanC;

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
 * (or negative error code on invalid UTF-8 / null arguments).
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

/** Return thread-local last error message (null-terminated UTF-8). */
FLASH_API const char* flash_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* FLASH_ENGINE_H */
