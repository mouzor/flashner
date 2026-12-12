"""Command-line interface and zero-dependency HTTP server for FlashNER."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from flashner import (
    FlashNER,
    __version__,
    deanonymize,
    load,
    verify_kernels,
)

MAX_BODY_BYTES = 16 * 1024 * 1024
JSONL_BATCH_SIZE = 256
HTTP_SOCKET_TIMEOUT_SEC = 30.0


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to .fln file, or alias: int8 / multi (default), int4 / multi-int4.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Worker threads for inference (default: 4).",
    )


def _add_infer_args(parser: argparse.ArgumentParser) -> None:
    _add_model_args(parser)
    parser.add_argument(
        "--mode",
        choices=("pii", "ner"),
        default="pii",
        help="Semi-Markov CRF head selector: pii (default) or ner.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Entity labels to extract (default: PER LOC ORG).",
    )


def _read_text_input(
    inline_text: str | None,
    input_path: Path | None,
) -> str:
    if inline_text is not None:
        return inline_text
    if input_path is not None:
        return input_path.read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise ValueError("Provide positional TEXT, --input FILE, or pipe UTF-8 text via stdin.")


def _normalize_labels(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, Sequence):
        return tuple(str(x) for x in raw)
    raise ValueError("'labels' must be a list of label strings.")


def create_http_server(
    engine: FlashNER,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    quiet: bool = False,
    request_timeout: float = HTTP_SOCKET_TIMEOUT_SEC,
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server wrapping a loaded FlashNER engine."""

    class FlashRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            if request_timeout > 0:
                self.request.settimeout(request_timeout)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Missing Content-Length header.")
            try:
                content_len = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if content_len < 0:
                raise ValueError("Negative Content-Length.")
            if content_len > MAX_BODY_BYTES:
                raise OverflowError(
                    f"Payload size {content_len} exceeds limit of {MAX_BODY_BYTES} bytes."
                )
            raw = self.rfile.read(content_len)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object.")
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": __version__,
                        "kernel": engine.active_kernel,
                        "threads": engine.num_threads,
                        "labels": engine.labels,
                        "size_mib": round(engine.file_size_bytes / (1024 * 1024), 2),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route '{path}'"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
            except OverflowError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            t0 = time.perf_counter()
            try:
                mode = str(body.get("mode", "pii"))
                labels = _normalize_labels(body.get("labels"))
                long_text = bool(body.get("long_text", False))

                if path == "/predict":
                    if "texts" in body:
                        texts = body["texts"]
                        if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
                            raise ValueError("'texts' must be a list of strings.")
                        batch = engine.extract_texts(texts, labels=labels, mode=mode)
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "results": [[ent.to_dict() for ent in ents] for ents in batch],
                                "elapsed_ms": elapsed,
                            },
                        )
                        return
                    if "text" in body:
                        text = body["text"]
                        if not isinstance(text, str):
                            raise ValueError("'text' must be a string.")
                        ents = engine.extract(
                            text, labels=labels, mode=mode, long_text=long_text
                        )
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "entities": [ent.to_dict() for ent in ents],
                                "elapsed_ms": elapsed,
                            },
                        )
                        return
                    raise ValueError("Provide 'text' or 'texts' in JSON body.")

                if path == "/redact":
                    mask = body.get("mask", "[{label}]")
                    if not isinstance(mask, str):
                        raise ValueError("'mask' must be a string.")
                    if "texts" in body:
                        texts = body["texts"]
                        if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
                            raise ValueError("'texts' must be a list of strings.")
                        redacted = engine.redact_texts(
                            texts, labels=labels, mode=mode, mask=mask
                        )
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                        self._send_json(
                            HTTPStatus.OK,
                            {"texts": redacted, "elapsed_ms": elapsed},
                        )
                        return
                    if "text" in body:
                        text = body["text"]
                        if not isinstance(text, str):
                            raise ValueError("'text' must be a string.")
                        redacted_str = engine.redact(
                            text, labels=labels, mode=mode, mask=mask, long_text=long_text
                        )
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                        self._send_json(
                            HTTPStatus.OK,
                            {"text": redacted_str, "elapsed_ms": elapsed},
                        )
                        return
                    raise ValueError("Provide 'text' or 'texts' in JSON body.")

                if path == "/anonymize":
                    text = body.get("text")
                    if not isinstance(text, str):
                        raise ValueError("Provide string 'text' in JSON body.")
                    masked, mapping = engine.anonymize(
                        text, labels=labels, mode=mode, long_text=long_text
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    self._send_json(
                        HTTPStatus.OK,
                        {"text": masked, "mapping": mapping, "elapsed_ms": elapsed},
                    )
                    return

                if path == "/deanonymize":
                    mapping = body.get("mapping")
                    if not isinstance(mapping, dict):
                        raise ValueError("Provide object 'mapping' in JSON body.")
                    str_map = {str(k): str(v) for k, v in mapping.items()}
                    if "data" in body:
                        restored_data = deanonymize(body["data"], str_map)
                        self._send_json(HTTPStatus.OK, {"data": restored_data})
                        return
                    text = body.get("text")
                    if not isinstance(text, str):
                        raise ValueError("Provide string 'text' or JSON 'data' with object 'mapping'.")
                    restored = deanonymize(text, str_map)
                    self._send_json(HTTPStatus.OK, {"text": restored})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route '{path}'"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), FlashRequestHandler)


def _cmd_info(args: argparse.Namespace) -> int:
    ner = load(args.model, num_threads=args.threads)
    payload: dict[str, Any] = {
        "version": __version__,
        "model_path": ner.model_path,
        "size_mib": round(ner.file_size_bytes / (1024 * 1024), 2),
        "active_kernel": ner.active_kernel,
        "threads": ner.num_threads,
        "labels": ner.labels,
    }
    k_rep: dict[str, Any] | None = None
    if getattr(args, "verify_kernels", False):
        k_rep = verify_kernels()
        payload["kernel_self_test"] = k_rep
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        suffix = f" | kernels_ok={k_rep.get('passed')}" if k_rep is not None else ""
        print(
            f"FlashNER v{payload['version']} | model={payload['model_path']} "
            f"({payload['size_mib']:.2f} MiB) | kernel={payload['active_kernel']} | "
            f"threads={payload['threads']} | labels={payload['labels']}{suffix}"
        )
    if k_rep is not None and not k_rep.get("passed"):
        return 1
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    text = _read_text_input(args.text, args.input)
    ner = load(args.model, num_threads=args.threads)
    labels = tuple(args.labels) if args.labels else None
    t0 = time.perf_counter()
    entities = ner.extract(text, labels=labels, mode=args.mode, long_text=args.long)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    if args.json:
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "kernel": ner.active_kernel,
                    "elapsed_ms": elapsed_ms,
                    "entities": [e.to_dict() for e in entities],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for ent in entities:
            print(f"[{ent.label}] {ent.text!r} ({ent.start}:{ent.end}, score={ent.score:.4f})")
        if not entities:
            print("(no entities detected)")
    return 0


def _cmd_redact(args: argparse.Namespace) -> int:
    ner = load(args.model, num_threads=args.threads)
    labels = tuple(args.labels) if args.labels else None
    if args.text is not None or args.input is not None or args.long:
        text = _read_text_input(args.text, args.input)
        out = ner.redact(text, labels=labels, mode=args.mode, mask=args.mask, long_text=args.long)
        sys.stdout.write(out)
        if out and not out.endswith("\n") and args.text is not None:
            sys.stdout.write("\n")
        return 0

    if sys.stdin.isatty():
        raise ValueError("Provide positional TEXT, --input FILE, or pipe UTF-8 lines via stdin.")

    buf: list[str] = []
    for line in sys.stdin:
        buf.append(line)
        if len(buf) >= JSONL_BATCH_SIZE:
            for red in ner.redact_texts(buf, labels=labels, mode=args.mode, mask=args.mask):
                sys.stdout.write(red)
            buf.clear()
    if buf:
        for red in ner.redact_texts(buf, labels=labels, mode=args.mode, mask=args.mask):
            sys.stdout.write(red)
    sys.stdout.flush()
    return 0


def _flush_jsonl_batch(
    ner: FlashNER,
    objs: list[dict[str, Any]],
    texts: list[str],
    field: str,
    labels: tuple[str, ...] | None,
    mode: str,
    redact_flag: bool,
    mask: str,
) -> None:
    if not objs:
        return
    if redact_flag:
        outputs = ner.redact_texts(texts, labels=labels, mode=mode, mask=mask)
        for obj, val in zip(objs, outputs):
            obj[field] = val
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    else:
        batch_ents = ner.extract_texts(texts, labels=labels, mode=mode)
        for obj, ents in zip(objs, batch_ents):
            obj["entities"] = [e.to_dict() for e in ents]
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _cmd_jsonl(args: argparse.Namespace) -> int:
    ner = load(args.model, num_threads=args.threads)
    labels = tuple(args.labels) if args.labels else None
    in_stream = (
        args.input.open("r", encoding="utf-8") if args.input is not None else sys.stdin
    )
    objs: list[dict[str, Any]] = []
    texts: list[str] = []
    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("Each JSONL line must be a JSON object.")
            val = obj.get(args.field, "")
            objs.append(obj)
            texts.append(val if isinstance(val, str) else str(val))
            if len(objs) >= JSONL_BATCH_SIZE:
                _flush_jsonl_batch(
                    ner, objs, texts, args.field, labels, args.mode, args.redact, args.mask
                )
                objs.clear()
                texts.clear()
        if objs:
            _flush_jsonl_batch(
                ner, objs, texts, args.field, labels, args.mode, args.redact, args.mask
            )
        sys.stdout.flush()
    finally:
        if args.input is not None:
            in_stream.close()
    return 0


def _cmd_anonymize(args: argparse.Namespace) -> int:
    text = _read_text_input(args.text, args.input)
    ner = load(args.model, num_threads=args.threads)
    labels = tuple(args.labels) if args.labels else None
    t0 = time.perf_counter()
    masked, mapping = ner.anonymize(
        text, labels=labels, mode=args.mode, long_text=args.long
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "elapsed_ms": elapsed_ms,
                "text": masked,
                "mapping": mapping,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_deanonymize(args: argparse.Namespace) -> int:
    map_src = args.mapping_json
    map_path = Path(map_src)
    if map_path.is_file():
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
    else:
        mapping = json.loads(map_src)
    if not isinstance(mapping, dict):
        raise ValueError("--mapping-json must be a JSON object or path to a JSON file.")
    str_map = {str(k): str(v) for k, v in mapping.items()}
    if args.json_input is not None:
        payload = json.loads(args.json_input.read_text(encoding="utf-8"))
        print(json.dumps(deanonymize(payload, str_map), ensure_ascii=False, indent=2))
        return 0
    text = _read_text_input(args.text, args.input)
    sys.stdout.write(deanonymize(text, str_map))
    if args.text is not None and not text.endswith("\n"):
        sys.stdout.write("\n")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    ner = load(args.model, num_threads=args.threads)
    server = create_http_server(ner, host=args.host, port=args.port)
    addr, bound_port = server.server_address[:2]
    print(
        f"FlashNER HTTP server listening on http://{addr}:{bound_port} "
        f"(kernel={ner.active_kernel}, threads={ner.num_threads}, mode=pii/ner)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flashner",
        description="FlashNER CLI: sub-millisecond NER, PII redaction, JSONL scrubbing, and HTTP serving.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--verify-kernels",
        action="store_true",
        help="Run SIMD kernel self-tests and exit.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Inspect resolved model and hardware kernel information.",
    )

    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="Show model and kernel status.")
    _add_model_args(p_info)
    p_info.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_info.add_argument(
        "--verify-kernels",
        action="store_true",
        help="Also run SIMD kernel self-tests.",
    )

    p_pred = sub.add_parser("predict", help="Extract PER/LOC/ORG spans from text or file.")
    p_pred.add_argument("text", nargs="?", default=None, help="Inline UTF-8 input text.")
    p_pred.add_argument("--input", type=Path, default=None, help="Read UTF-8 text from file.")
    p_pred.add_argument("--long", action="store_true", help="Use long-document streaming mode.")
    p_pred.add_argument("--json", action="store_true", help="Emit JSON output.")
    _add_infer_args(p_pred)

    p_red = sub.add_parser("redact", help="Redact entities in text, file, or stdin stream.")
    p_red.add_argument("text", nargs="?", default=None, help="Inline UTF-8 input text.")
    p_red.add_argument("--input", type=Path, default=None, help="Read UTF-8 text from file.")
    p_red.add_argument("--long", action="store_true", help="Use long-document streaming mode.")
    p_red.add_argument(
        "--mask",
        type=str,
        default="[{label}]",
        help="Replacement pattern (supports {label}, {text}) or fixed string.",
    )
    _add_infer_args(p_red)

    p_jsonl = sub.add_parser("jsonl", help="Batch-annotate or redact JSONL logs from stdin/file.")
    p_jsonl.add_argument("--input", type=Path, default=None, help="Optional JSONL file path.")
    p_jsonl.add_argument("--field", type=str, default="text", help="JSON field containing text.")
    p_jsonl.add_argument(
        "--redact",
        action="store_true",
        help="Overwrite --field with redacted text instead of adding 'entities'.",
    )
    p_jsonl.add_argument(
        "--mask",
        type=str,
        default="[{label}]",
        help="Redaction mask used with --redact (default: [{label}]).",
    )
    _add_infer_args(p_jsonl)

    p_anon = sub.add_parser("anonymize", help="Replace detected entities with reversible placeholders.")
    p_anon.add_argument("text", nargs="?", default=None, help="Inline UTF-8 input text.")
    p_anon.add_argument("--input", type=Path, default=None, help="Read UTF-8 text from file.")
    p_anon.add_argument("--long", action="store_true", help="Use long-document streaming mode.")
    _add_infer_args(p_anon)

    p_deanon = sub.add_parser("deanonymize", help="Restore anonymized text or JSON object.")
    p_deanon.add_argument("text", nargs="?", default=None, help="Inline anonymized UTF-8 text.")
    p_deanon.add_argument("--input", type=Path, default=None, help="Read UTF-8 text from file.")
    p_deanon.add_argument(
        "--json-input",
        type=Path,
        default=None,
        help="Read arbitrary JSON object/array file (e.g. tool call payload) to restore.",
    )
    p_deanon.add_argument(
        "--mapping-json",
        type=str,
        required=True,
        help="Mapping JSON string or path to mapping .json file.",
    )

    p_srv = sub.add_parser("serve", help="Start a zero-dependency multi-threaded HTTP server.")
    p_srv.add_argument("--host", type=str, default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    _add_model_args(p_srv)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return _cmd_info(args)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "redact":
        return _cmd_redact(args)
    if args.command == "jsonl":
        return _cmd_jsonl(args)
    if args.command == "anonymize":
        return _cmd_anonymize(args)
    if args.command == "deanonymize":
        return _cmd_deanonymize(args)
    if args.command == "serve":
        return _cmd_serve(args)

    if args.verify_kernels:
        report = verify_kernels()
        print(json.dumps(report, indent=2))
        return 0 if report.get("passed") else 1

    if args.info:
        ns = argparse.Namespace(model=None, threads=4, json=False, verify_kernels=False)
        return _cmd_info(ns)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
