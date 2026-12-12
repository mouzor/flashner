"""Tests for FlashNER v0.2.0 distribution: hub specs, SDK, predict_stream, CLI, and HTTP server."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import threading
import urllib.request

import pytest

import flashner
from flashner._hub import MODEL_SPECS, resolve_model_path
from flashner.cli import create_http_server, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_MODEL = REPO_ROOT / "models" / "flashner.fln"
PROD_INT4 = REPO_ROOT / "models" / "flashner_int4.fln"


def test_version_and_model_specs_hash_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert flashner.__version__ == "0.2.0"
    if not (PROD_MODEL.exists() and PROD_INT4.exists()):
        pytest.skip("Production models not present")

    bundled_dir = Path(flashner.__file__).resolve().parent / "_bundled"
    bundled_i8 = bundled_dir / str(MODEL_SPECS["int8"]["filename"])
    bundled_i4 = bundled_dir / str(MODEL_SPECS["int4"]["filename"])
    expected_i8 = bundled_i8 if bundled_i8.is_file() else PROD_MODEL
    expected_i4 = bundled_i4 if bundled_i4.is_file() else PROD_INT4

    assert resolve_model_path(None).resolve() == expected_i8.resolve()
    assert resolve_model_path("int8").resolve() == expected_i8.resolve()
    assert resolve_model_path("default").resolve() == expected_i8.resolve()
    assert resolve_model_path("multi").resolve() == expected_i8.resolve()
    assert resolve_model_path("multi-int8").resolve() == expected_i8.resolve()
    assert resolve_model_path("flashner-multi").resolve() == expected_i8.resolve()
    assert resolve_model_path("int4").resolve() == expected_i4.resolve()
    assert resolve_model_path("multi-int4").resolve() == expected_i4.resolve()
    assert resolve_model_path("flashner-multi-int4").resolve() == expected_i4.resolve()

    for variant, paths in (
        ("int8", {PROD_MODEL.resolve(), expected_i8.resolve()}),
        ("int4", {PROD_INT4.resolve(), expected_i4.resolve()}),
    ):
        spec = MODEL_SPECS[variant]
        for path in paths:
            raw = path.read_bytes()
            assert len(raw) == spec["size_bytes"]
            assert hashlib.sha256(raw).hexdigest() == spec["sha256"]

    monkeypatch.setenv("FLASHNER_MODEL_PATH", str(PROD_MODEL))
    assert resolve_model_path(None).resolve() == PROD_MODEL.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_model_path(tmp_path / "does_not_exist.fln", download=False)


def test_zero_arg_load_redact_anonymize_and_predict_stream(tmp_path: Path) -> None:
    if not PROD_MODEL.exists():
        pytest.skip("Production models/flashner.fln not present")

    with flashner.load() as ner:
        assert "FlashNER(" in repr(ner)

        text = "Договор подписал Иван Сергеевич Петров в г. Москва. Привет, Алексей!"
        ents = ner.extract(text, labels=("PER", "LOC"), mode="pii")
        assert any(e.label == "PER" and e.text == "Иван Сергеевич Петров" for e in ents)
        assert not any(e.text == "Алексей" for e in ents)
        for ent in ents:
            assert text[ent.start : ent.end] == ent.text
            d = ent.to_dict()
            assert d["text"] == ent.text and d["label"] == ent.label

        red_default = ner.redact(text, labels=("PER",), mode="pii")
        assert "[PER]" in red_default and "Иван Сергеевич Петров" not in red_default
        assert "Алексей" in red_default

        red_fixed = ner.redact(text, labels=("PER",), mode="pii", mask="***")
        assert "***" in red_fixed and "Иван Сергеевич Петров" not in red_fixed

        red_fn = ner.redact(text, labels=("PER",), mode="pii", mask=lambda e: f"<{e.label}:{len(e.text)}>")
        assert "<PER:" in red_fn

        # Streaming logs / files via `predict_stream` (Path, BytesIO with multibyte UTF-8 split, and chunk iterable)
        filler = "2026-12-06 14:20:01 INFO [gateway-worker] request_id=4920183 status=200 latency_ms=1.4\n" * 90
        full_log = (
            "Запись #1: клиент Иван Сергеевич Петров подтвердил заявку.\n"
            + filler
            + "Запись #2: клиент 김민수 и Коваленко Наталью Петровну внесли в реестр.\n"
        )
        log_file = tmp_path / "stream_log.txt"
        log_file.write_text(full_log, encoding="utf-8")

        streamed_file = list(ner.predict_stream(log_file, mode="pii", chunk_chars=4096))
        for ent in streamed_file:
            assert full_log[ent.start : ent.end] == ent.text
        found_names = {ent.text for ent in streamed_file}
        assert {"Иван Сергеевич Петров", "김민수", "Коваленко Наталью Петровну"} <= found_names

        # Binary stream split inside multibyte UTF-8 characters
        raw_bytes = full_log.encode("utf-8")
        bio = io.BytesIO(raw_bytes)
        streamed_bio = list(flashner.predict_stream(bio, mode="pii", chunk_chars=4097))
        assert [e.to_dict() for e in streamed_bio] == [e.to_dict() for e in streamed_file]

    # Reversible multilingual anonymization + nested dict/list restoration
    dup_text = "Elena Petrova met 김민수 in Berlin. Elena Petrova confirmed."
    masked, mapping = flashner.anonymize(dup_text, labels=("PER", "LOC"), mode="ner")
    assert "[PER_1]" in masked and masked.count("[PER_1]") == 2
    assert mapping["[PER_1]"] == "Elena Petrova"
    assert flashner.deanonymize(masked, mapping) == dup_text

    batch_red = flashner.load("int4").redact_texts(
        ["Elena Petrova in Berlin", "Clean text without entities"],
        labels=("PER", "LOC"),
        mode="ner",
    )
    assert batch_red[0] == "[PER] in [LOC]"
    assert batch_red[1] == "Clean text without entities"


def test_cli_info_predict_redact_jsonl(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not PROD_MODEL.exists():
        pytest.skip("Production models/flashner.fln not present")

    assert cli_main(["info", "--json"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert "kernel_self_test" not in info_out
    assert info_out["labels"] == ["PER", "LOC", "ORG"]

    assert cli_main(["info", "--json", "--verify-kernels"]) == 0
    info_vk = json.loads(capsys.readouterr().out)
    assert info_vk["kernel_self_test"]["passed"] is True
    assert info_vk["labels"] == ["PER", "LOC", "ORG"]

    assert cli_main(["predict", "Elena Petrova lives in Berlin.", "--mode", "ner", "--json"]) == 0
    pred_out = json.loads(capsys.readouterr().out)
    assert any(e["text"] == "Elena Petrova" and e["label"] == "PER" for e in pred_out["entities"])

    assert cli_main(["redact", "Иван Сергеевич Петров подписал акт.", "--mode", "pii"]) == 0
    assert "[PER]" in capsys.readouterr().out

    jsonl_in = (
        '{"id": 1, "msg": "Elena Petrova lives in Berlin."}\n'
        '{"id": 2, "msg": "System check passed."}\n'
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(jsonl_in))
    assert cli_main(["jsonl", "--field", "msg", "--mode", "ner", "--redact"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["msg"] == "[PER] lives in [LOC]."
    assert lines[1]["msg"] == "System check passed."


def test_http_server_endpoints() -> None:
    if not PROD_MODEL.exists():
        pytest.skip("Production models/flashner.fln not present")

    ner = flashner.load(num_threads=2)
    server = create_http_server(ner, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok" and health["version"] == "0.2.0"

        def _post(route: str, payload: dict) -> dict:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{base}{route}",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                assert r.status == 200
                return json.loads(r.read().decode("utf-8"))

        pred = _post("/predict", {"text": "Elena Petrova works in Berlin.", "mode": "ner"})
        assert any(e["text"] == "Elena Petrova" for e in pred["entities"])

        red = _post("/redact", {"texts": ["Иван Сергеевич Петров", "No PII here"], "mode": "pii"})
        assert red["texts"] == ["[PER]", "No PII here"]

        anon = _post("/anonymize", {"text": "Elena Petrova in Berlin.", "mode": "ner"})
        deanon = _post("/deanonymize", {"text": anon["text"], "mapping": anon["mapping"]})
        assert deanon["text"] == "Elena Petrova in Berlin."

        deanon_obj = _post(
            "/deanonymize",
            {
                "data": {"action": "add_row", "client": "[PER_1]", "city": "[LOC_1]", "sum": 50000},
                "mapping": anon["mapping"],
            },
        )
        assert deanon_obj["data"] == {
            "action": "add_row",
            "client": "Elena Petrova",
            "city": "Berlin",
            "sum": 50000,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
