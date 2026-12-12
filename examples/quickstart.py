#!/usr/bin/env python3
"""FlashNER quickstart CLI using the zero-dependency Rust runtime.

Usage examples:
    python examples/quickstart.py --verify-kernels
    python examples/quickstart.py --model models/flashner.fln --labels PER LOC ORG
    python examples/quickstart.py --model models/flashner.fln --mode ner --text "Alice works at Acme in Berlin."
    python examples/quickstart.py --model models/flashner.fln --long-file document.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

from flashner import FlashNER, verify_kernels

SAMPLE_TEXTS: tuple[str, ...] = (
    "Sarah Jenkins signed the contract for Acme Systems in London.",
    "Lettre remise à Charles d'Artagnan près de l'Opéra à Paris.",
    "张伟在北京的清华大学工作。",
    "التقى محمد بن سلمان في الرياض.",
    "Договор подписан Алексеем Смирновым от лица компании Вектор в Казани.",
)


def format_spans(text: str, spans: Sequence[tuple[int, int, str, float]]) -> list[str]:
    """Format predicted `(start, end, label, score)` spans with source slices."""
    lines: list[str] = []
    for start, end, label, score in spans:
        snippet = text[start:end]
        lines.append(f"  [{label}] {snippet!r} ({start}:{end}, score={score:.4f})")
    return lines or ["  (no entities detected)"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlashNER quickstart CLI for zero-dependency NER inference."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/flashner.fln"),
        help="Path to a .fln model file (default: models/flashner.fln).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["PER", "LOC", "ORG"],
        choices=["PER", "LOC", "ORG"],
        help="Entity labels to extract (default: PER LOC ORG).",
    )
    parser.add_argument(
        "--mode",
        choices=["pii", "ner"],
        default="pii",
        help="Semi-Markov CRF decoding mode (default: pii).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Worker threads for inference (default: 4).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single input text (defaults to built-in multilingual samples).",
    )
    parser.add_argument(
        "--long-file",
        type=Path,
        default=None,
        help="UTF-8 text file to process via predict_long_text().",
    )
    parser.add_argument(
        "--verify-kernels",
        action="store_true",
        help="Run SIMD micro-kernel self-tests and exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.verify_kernels:
        report = verify_kernels()
        print(json.dumps(report, indent=2))
        return 0 if report.get("passed") else 1

    if not args.model.exists():
        print(f"Model file not found: {args.model}")
        return 2

    ner = FlashNER(args.model, num_threads=args.threads)
    labels = tuple(args.labels)
    print(
        f"Loaded {args.model} ({ner.file_size_bytes / (1024 * 1024):.2f} MiB) | "
        f"kernel={ner.active_kernel} | threads={ner.num_threads}"
    )

    if args.long_file is not None:
        doc = args.long_file.read_text(encoding="utf-8")
        t0 = time.perf_counter()
        spans = ner.predict_long_text(doc, labels=labels, mode=args.mode)
        elapsed = time.perf_counter() - t0
        size_mb = len(doc.encode("utf-8")) / (1024 * 1024)
        speed = size_mb / elapsed if elapsed > 0 else 0.0
        print(
            f"\npredict_long_text({args.long_file.name}): "
            f"{len(spans)} spans in {elapsed:.4f}s ({size_mb:.2f} MiB, {speed:.2f} MiB/s)"
        )
        for line in format_spans(doc, spans[:20]):
            print(line)
        if len(spans) > 20:
            print(f"  ... ({len(spans) - 20} more spans omitted)")
        return 0

    texts = [args.text] if args.text is not None else list(SAMPLE_TEXTS)
    t0 = time.perf_counter()
    results = ner.predict_texts(texts, labels=labels, mode=args.mode)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\npredict_texts(n={len(texts)}, labels={labels}, mode={args.mode!r}) in {elapsed_ms:.2f} ms:")
    for idx, (text, spans) in enumerate(zip(texts, results)):
        print(f"\nDocument #{idx}: {text}")
        for line in format_spans(text, spans):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
