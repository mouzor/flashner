"""Native Rust + SIMD v0.2.0 engine, 24-language Katana stem, kernel parity, and C ABI tests."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

import flashner


class _FlashSpanC(ctypes.Structure):
    _fields_ = [
        ("start_char", ctypes.c_uint32),
        ("end_char", ctypes.c_uint32),
        ("label_id", ctypes.c_uint32),
        ("score", ctypes.c_float),
    ]


class _TokenV020DebugInfo(ctypes.Structure):
    _fields_ = [
        ("char_start", ctypes.c_uint32),
        ("char_end", ctypes.c_uint32),
        ("stem_m61", ctypes.c_uint64),
        ("lex_slot", ctypes.c_uint32),
        ("ortho_id", ctypes.c_uint16),
        ("tok_flags_b0", ctypes.c_uint8),
        ("tok_flags_b1", ctypes.c_uint8),
        ("ngrams", ctypes.c_uint16 * 12),
        ("_reserved", ctypes.c_uint8 * 16),
    ]


def test_runtime_has_zero_ml_deps_on_import_and_predict() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; import flashner; "
            "bad_pre = [m for m in ('torch','numpy','scipy','transformers','onnxruntime','openvino','regex') if m in sys.modules]; "
            "eng = flashner.load('int8', num_threads=2); "
            "sp = eng.predict('Иван Сергеевич Петров met 王小明 in Berlin.', mode='ner'); "
            "bad_post = [m for m in ('torch','numpy','scipy','transformers','onnxruntime','openvino','regex') if m in sys.modules]; "
            "print(json.dumps({'pre': bad_pre, 'post': bad_post, 'n': len(sp)}))",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    out = eval(res.stdout.strip())  # noqa: S307
    assert out["pre"] == [] and out["post"] == [] and out["n"] >= 2


def test_verify_kernels_zero_i32_errors_and_kernel_parity() -> None:
    rep = flashner.verify_kernels()
    assert rep["passed"] is True
    assert int(rep["i32_errors"]) == 0
    assert int(rep["tested_shapes"]) >= 13

    prod_i8 = REPO_ROOT / "models" / "flashner.fln"
    prod_i4 = REPO_ROOT / "models" / "flashner_int4.fln"
    if not (prod_i8.exists() and prod_i4.exists()):
        pytest.skip("Production models not present")

    probe = "Просим оформить пропуск на Коваленко Наталью Петровну и 김민수 в Берлине."
    backends = rep["tested_backends"]
    for variant_path in (prod_i8, prod_i4):
        eng = flashner.load(variant_path, num_threads=2)
        eng.set_kernel("scalar_ref")
        ref_spans = [(s, e, lbl) for s, e, lbl, _ in eng.predict(probe, mode="ner")]
        for kname in ("avx2", "avx2vnni"):
            if kname in backends:
                eng.set_kernel(kname)
                got_spans = [(s, e, lbl) for s, e, lbl, _ in eng.predict(probe, mode="ner")]
                assert got_spans == ref_spans, f"Kernel {kname} diverged from scalar_ref on {variant_path.name}"
        eng.set_kernel("auto")


def test_smoke_v020_fln_native_and_reference_parity(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from flashner.training import FLN_MAGIC, V020FlnReferenceEngine, build_v020_smoke_test_fln

    for use_int4 in (False, True):
        fln_path = tmp_path / f"smoke_v020_{'int4' if use_int4 else 'int8'}.fln"
        _, _, sz = build_v020_smoke_test_fln(fln_path, use_int4=use_int4)
        assert fln_path.read_bytes()[:8] == FLN_MAGIC

        eng = flashner.load(fln_path, num_threads=2)
        assert eng.file_size_bytes == sz
        assert eng.labels == ["PER", "LOC", "ORG"]

        text = "Иван Петров приехал в Москву и встретил John в Berlin."
        ref = V020FlnReferenceEngine(fln_path)
        r_out = ref.encode_and_forward_text(text, bypass_scout=True, mode="pii")
        n_out = eng.debug_potentials([text], mode="pii")[0]

        assert n_out["valid_len"] == r_out["valid_len"]
        assert abs(float(n_out["scout_logit"]) - float(r_out["scout_logit"])) < 1e-3
        ref_vec = np.concatenate([
            np.asarray([r_out["scout_logit"]], dtype=np.float32),
            r_out["psi_o"],
            r_out["psi_span"][:, 0, :].ravel(),
        ])
        nat_vec = np.concatenate([
            np.asarray([n_out["scout_logit"]], dtype=np.float32),
            np.asarray(n_out["psi_o"], dtype=np.float32),
            np.asarray(n_out["psi_span_width0"], dtype=np.float32).ravel(),
        ])
        assert float(np.corrcoef(ref_vec, nat_vec)[0, 1]) >= 0.99999


def test_c_abi_dll_smoke_and_v020_tokenize() -> None:
    lib_name = (
        "flash_engine.dll"
        if sys.platform == "win32"
        else ("libflash_engine.dylib" if sys.platform == "darwin" else "libflash_engine.so")
    )
    dll_path = REPO_ROOT / "target" / "release" / lib_name
    fln_path = REPO_ROOT / "models" / "flashner.fln"
    if not dll_path.exists() or not fln_path.exists():
        pytest.skip("C ABI shared library or production model not present")

    lib = ctypes.CDLL(str(dll_path))
    lib.flash_engine_open.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.flash_engine_open.restype = ctypes.c_void_p
    lib.flash_engine_free.argtypes = [ctypes.c_void_p]
    lib.flash_engine_stem_mode.argtypes = [ctypes.c_void_p]
    lib.flash_engine_stem_mode.restype = ctypes.c_char_p
    lib.flash_engine_active_kernel_name.argtypes = [ctypes.c_void_p]
    lib.flash_engine_active_kernel_name.restype = ctypes.c_char_p
    lib.flash_engine_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(_FlashSpanC),
        ctypes.c_size_t,
    ]
    lib.flash_engine_predict.restype = ctypes.c_int64
    lib.flash_engine_tokenize_v020.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(_TokenV020DebugInfo),
        ctypes.c_size_t,
    ]
    lib.flash_engine_tokenize_v020.restype = ctypes.c_int64
    lib.flash_engine_debug_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(_FlashSpanC),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.flash_engine_debug_chunk.restype = ctypes.c_int64

    assert ctypes.sizeof(_TokenV020DebugInfo) == 64

    handle = lib.flash_engine_open(str(fln_path).encode("utf-8"), 2)
    assert handle
    try:
        assert lib.flash_engine_stem_mode(handle).decode("ascii") == "katana_v020"
        kname = lib.flash_engine_active_kernel_name(handle).decode("ascii")
        assert kname in ("scalar_ref", "avx2", "avx2vnni", "avx512vnni", "tmac_lut4")

        sample_text = "Charles d'Artagnan в Москве."
        raw = sample_text.encode("utf-8")
        arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        out_sp = (_FlashSpanC * 16)()
        cnt = lib.flash_engine_predict(handle, arr, len(raw), 0x7, 1, out_sp, 16)
        assert cnt >= 2

        bad_mode_rc = lib.flash_engine_predict(handle, arr, len(raw), 0x7, 99, out_sp, 16)
        assert bad_mode_rc == -4

        out_toks = (_TokenV020DebugInfo * 16)()
        ntok = lib.flash_engine_tokenize_v020(handle, arr, len(raw), out_toks, 16)
        # "Charles", "d", "'", "Artagnan", "в", "Москве", "." -> 7 tokens (Romance elision split!)
        assert ntok == 7
        assert all(b == 0 for b in out_toks[0]._reserved)

        scout_logit = ctypes.c_float(0.0)
        psi_o = (ctypes.c_float * 16)()
        psi_w0 = (ctypes.c_float * (16 * 3))()
        dbg_spans = (_FlashSpanC * 16)()
        dbg_num_spans = ctypes.c_size_t(0)
        assert (
            lib.flash_engine_debug_chunk(
                handle, arr, len(raw), 99,
                ctypes.byref(scout_logit), psi_o, psi_w0, 16,
                dbg_spans, 16, ctypes.byref(dbg_num_spans),
            )
            == -4
        )
        dbg_len = lib.flash_engine_debug_chunk(
            handle, arr, len(raw), 1,
            ctypes.byref(scout_logit), psi_o, psi_w0, 16,
            dbg_spans, 16, ctypes.byref(dbg_num_spans),
        )
        assert dbg_len == 7
        assert dbg_num_spans.value >= 2
        dbg_texts = {
            sample_text[dbg_spans[i].start_char : dbg_spans[i].end_char]
            for i in range(min(dbg_num_spans.value, 16))
        }
        assert {"Charles d'Artagnan", "Москве"} <= dbg_texts
    finally:
        lib.flash_engine_free(handle)


def test_production_v020_multilingual_hard_negatives_and_int4() -> None:
    i8_path = REPO_ROOT / "models" / "flashner.fln"
    i4_path = REPO_ROOT / "models" / "flashner_int4.fln"
    if not (i8_path.exists() and i4_path.exists()):
        pytest.skip("Production v0.2.0 models not present")

    assert i8_path.stat().st_size <= int(18.5 * 1024 * 1024)
    assert i4_path.stat().st_size < 16 * 1024 * 1024

    ner8 = flashner.load("int8", num_threads=4)
    ner4 = flashner.load("int4", num_threads=4)

    for eng in (ner8, ner4):
        # 1. Russian nominative, oblique, and lowercase oblique FIO
        ru_nom = eng.extract("Договор подписал Иван Сергеевич Петров в г. Москва. Привет, Алексей!", mode="pii")
        assert any(e.label == "PER" and e.text == "Иван Сергеевич Петров" for e in ru_nom)
        assert not any(e.text == "Алексей" for e in ru_nom)

        # mode="ner" captures names, cities, and organizations
        ru_ner = eng.extract("Елена Петрова приехала в Москву и устроилась в Яндекс.", mode="ner")
        assert {e.label for e in ru_ner} >= {"PER", "LOC", "ORG"}

        ru_obl = eng.extract("Просим оформить пропуск на Коваленко Наталью Петровну в офис.", mode="pii")
        assert any(e.label == "PER" and e.text == "Коваленко Наталью Петровну" for e in ru_obl)

        ru_low_pii = eng.extract("клиент: иванова ивана ивановича, паспорт рф", mode="pii")
        assert any(e.label == "PER" and e.text == "иванова ивана ивановича" for e in ru_low_pii)

        ru_low_ner = eng.extract("фио: иванова ивана ивановича", mode="ner")
        assert any(e.label == "PER" and e.text == "иванова ивана ивановича" for e in ru_low_ner)

        # 2. Multi-script 24-language coverage (EN, DE, FR elision, ZH Simp/Trad, JA, KO+particle, AR, HE, HI)
        multilingual_cases = [
            ("Elena Petrova joined Microsoft in Seattle.", ("PER", "Elena Petrova")),
            ("Hans Müller arbeitet bei Siemens in München.", ("PER", "Hans Müller")),
            ("Charles d'Artagnan est arrivé de l'Espagne à Paris.", ("PER", "Charles d'Artagnan")),
            ("Charles d'Artagnan est arrivé de l'Espagne à Paris.", ("LOC", "Espagne")),
            ("王小明在北京的阿里巴巴工作。", ("PER", "王小明")),
            ("王小明在台北的台積電工作。", ("LOC", "台北")),
            ("田中太郎は東京のソニーで働いています。", ("PER", "田中太郎")),
            ("김민수가 서울에서 삼성전자에 입사했다.", ("PER", "김민수")),
            ("김민수가 서울에서 삼성전자에 입사했다.", ("ORG", "삼성전자")),
            ("التقى محمد العلي في الرياض مع شركة أرامكو.", ("PER", "محمد العلي")),
            ("דוד כהן עובד בחברת אינטל בירושלים.", ("PER", "דוד כהן")),
            ("राहुल शर्मा नई दिल्ली में टाटा समूह में काम करते हैं।", ("PER", "राहुल शर्मा")),
        ]
        for sentence, (exp_lbl, exp_txt) in multilingual_cases:
            ents = eng.extract(sentence, mode="ner")
            assert any(e.label == exp_lbl and e.text == exp_txt for e in ents), (
                f"Missing {(exp_lbl, exp_txt)} in {sentence!r} -> got {[(e.label, e.text) for e in ents]}"
            )

        # 3. Code-switching (Latin + Cyrillic + CJK + Hangul in one ticket)
        cs_ents = eng.extract("Ticket #904: клиент 王小明 и 김민수 оформили заказ у Ивана Петрова.", mode="pii")
        cs_texts = {e.text for e in cs_ents if e.label == "PER"}
        assert {"王小明", "김민수", "Ивана Петрова"} <= cs_texts

        # 4. Hard negatives: JWT tokens, UUIDs, SHA hashes, structured JSON telemetry
        hard_negatives = [
            '{"jwt":"eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"}',
            '{"trace_id":"550e8400-e29b-41d4-a716-446655440000","sha":"9f86d081884c7d659a2feaa0c55ad015","status":"OK"}',
            "POST /v1/embeddings HTTP/1.1 200 0.412ms upstream=10.24.8.19:8080",
        ]
        for neg in hard_negatives:
            assert eng.extract(neg, mode="pii") == [], f"Unexpected PII FP on {neg!r}"
