"""Native Rust + SIMD engine, PyO3 bindings, and C ABI integration tests."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import flashner


class _FlashSpanC(ctypes.Structure):
    _fields_ = [
        ("start_char", ctypes.c_uint32),
        ("end_char", ctypes.c_uint32),
        ("label_id", ctypes.c_uint32),
        ("score", ctypes.c_float),
    ]


def test_runtime_has_zero_ml_deps_on_import() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; sys.path.insert(0, r'src'); import flashner; "
            "bad = [m for m in ('torch','numpy','transformers','onnxruntime','openvino') if m in sys.modules]; "
            "print(json.dumps(bad))",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "[]"


def test_verify_kernels_zero_i32_errors() -> None:
    rep = flashner.verify_kernels()
    assert int(rep["i32_errors"]) == 0
    assert int(rep["tested_shapes"]) > 0


def test_smoke_fln_native_and_reference_parity(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from flashner.training import FLN_MAGIC, FlnReferenceEngine, build_smoke_test_fln, encode_text_with_mphf

    fln_path = tmp_path / "smoke.fln"
    _, _, sz = build_smoke_test_fln(fln_path)
    assert fln_path.read_bytes()[:8] == FLN_MAGIC

    eng = flashner.load(fln_path, num_threads=2)
    assert eng.file_size_bytes == sz
    assert eng.num_threads == 2
    assert eng.labels == ["PER", "LOC", "ORG"]

    text = "Иван Петров приехал в Москва."
    pii_sp = eng.predict(text, mode="pii")
    ner_sp = eng.predict(text, mode="ner")
    assert isinstance(pii_sp, list) and isinstance(ner_sp, list)
    assert eng.predict_texts([text], mode="pii") == [pii_sp]
    assert eng.predict_long_text(text, mode="pii") == pii_sp

    ref = FlnReferenceEngine(fln_path)
    enc = encode_text_with_mphf(text, ref.mphf, max_words=ref.cfg.max_chunk_tokens, stride=ref.cfg.stride_tokens)
    vl = int(enc["valid_lens"][0])
    r_out = ref.forward_chunk(
        enc["lex_slots"][0, :vl],
        enc["in_vocab"][0, :vl],
        enc["ngram_ids"][0, :vl],
        enc["ortho_ids"][0, :vl],
        bypass_scout=True,
        mode="pii",
    )
    n_out = eng.debug_potentials([text], mode="pii")[0]

    assert n_out["valid_len"] == vl
    assert abs(float(n_out["scout_logit"]) - float(r_out["scout_logit"])) < 1e-2


def test_c_abi_dll_smoke(tmp_path: Path) -> None:
    lib_name = (
        "flash_engine.dll"
        if sys.platform == "win32"
        else ("libflash_engine.dylib" if sys.platform == "darwin" else "libflash_engine.so")
    )
    dll_path = REPO_ROOT / "target" / "release" / lib_name
    if not dll_path.exists():
        pytest.skip(f"C ABI shared library not built at {dll_path}")

    prod_fln = REPO_ROOT / "models" / "flashner.fln"
    if prod_fln.exists():
        fln_path = prod_fln
    else:
        pytest.importorskip("torch")
        from flashner.training import build_smoke_test_fln

        fln_path = tmp_path / "smoke.fln"
        build_smoke_test_fln(fln_path)

    lib = ctypes.CDLL(str(dll_path))
    lib.flash_engine_open.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.flash_engine_open.restype = ctypes.c_void_p
    lib.flash_engine_free.argtypes = [ctypes.c_void_p]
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

    handle = lib.flash_engine_open(str(fln_path).encode("utf-8"), 2)
    assert handle
    try:
        kname = lib.flash_engine_active_kernel_name(handle).decode("ascii")
        assert kname in ("scalar_ref", "avx2", "avx2vnni", "avx512vnni", "tmac_lut4")
        raw = "Иван Петров в Москва.".encode("utf-8")
        arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        out = (_FlashSpanC * 32)()
        cnt = lib.flash_engine_predict(handle, arr, len(raw), 0x7, 0, out, 32)
        assert cnt >= 0
    finally:
        lib.flash_engine_free(handle)


def test_production_fln_if_present() -> None:
    model_path = REPO_ROOT / "models" / "flashner.fln"
    if not model_path.exists():
        pytest.skip("Production models/flashner.fln not yet exported")

    assert model_path.stat().st_size <= 12 * 1024 * 1024
    eng = flashner.load(model_path, num_threads=4)
    sp_pii = eng.predict("Клиент Иван Сергеевич Петров приехал в Сбербанк.", mode="pii")
    assert any(lbl == "PER" for _, _, lbl, _ in sp_pii)
    sp_ner = eng.predict("Анна приехала в Москву и устроилась в Яндекс.", mode="ner")
    assert any(lbl in ("PER", "LOC", "ORG") for _, _, lbl, _ in sp_ner)
