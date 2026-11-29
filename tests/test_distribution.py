"""Tests for FlashNER product distribution: smart loading, SDK helpers, CLI, HTTP server, and wheel resolver."""

from __future__ import annotations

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


def test_resolve_model_path_variants_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not PROD_MODEL.exists():
        pytest.skip("Production models/flashner.fln not present")

    assert resolve_model_path(None).resolve() == PROD_MODEL.resolve()
    assert resolve_model_path("int8").resolve() == PROD_MODEL.resolve()
    assert resolve_model_path("default").resolve() == PROD_MODEL.resolve()
    int4_path = resolve_model_path("int4")
    assert int4_path.name == "flashner_int4.fln" and int4_path.exists()

    monkeypatch.setenv("FLASHNER_MODEL_PATH", str(PROD_MODEL))
    assert resolve_model_path(None).resolve() == PROD_MODEL.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_model_path(tmp_path / "does_not_exist.fln", download=False)


def test_zero_arg_load_extract_redact_anonymize_roundtrip() -> None:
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

        red_default = ner.redact(text, labels=("PER", "LOC"), mode="pii")
        assert "[PER]" in red_default and "Иван Сергеевич Петров" not in red_default
        assert "Алексей" in red_default

        red_fixed = ner.redact(text, labels=("PER",), mode="pii", mask="***")
        assert "***" in red_fixed and "Иван Сергеевич Петров" not in red_fixed

        red_fn = ner.redact(text, labels=("PER",), mode="pii", mask=lambda e: f"<{e.label}:{len(e.text)}>")
        assert "<PER:" in red_fn

    # Reversible anonymization + repeated entity placeholder reuse
    dup_text = "Elena Petrova met John Miller in Berlin. Elena Petrova confirmed."
    masked, mapping = flashner.anonymize(dup_text, labels=("PER", "LOC"), mode="ner")
    assert "[PER_1]" in masked and masked.count("[PER_1]") == 2
    assert mapping["[PER_1]"] == "Elena Petrova"
    assert flashner.deanonymize(masked, mapping) == dup_text

    # Batch and convenience helpers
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
    assert info_out["kernel_self_test"]["passed"] is True
    assert info_out["labels"] == ["PER", "LOC", "ORG"]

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
            assert health["status"] == "ok" and health["labels"] == ["PER", "LOC", "ORG"]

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

    assert len(MODEL_SPECS["int8"]["sha256"]) == 64
