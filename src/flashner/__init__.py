"""FlashNER: Zero-dependency Rust + SIMD NER and PII redaction runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

from flashner._flash_engine import NativeFlashEngine, verify_kernels
from flashner._hub import MODEL_SPECS, default_cache_dir, resolve_model_path

__version__ = "0.1.0"

_DEFAULT_LOCK = threading.Lock()
_DEFAULT_ENGINE: FlashNER | None = None


@dataclass(frozen=True, slots=True)
class Entity:
    """Detected named entity or PII span anchored to exact character offsets."""

    start: int
    end: int
    label: str
    score: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the span to a plain JSON-compatible dictionary."""
        return {
            "start": self.start,
            "end": self.end,
            "label": self.label,
            "score": round(float(self.score), 6),
            "text": self.text,
        }


def _spans_to_entities(
    text: str,
    spans: Sequence[tuple[int, int, str, float]],
) -> list[Entity]:
    return [
        Entity(start=s, end=e, label=lbl, score=float(sc), text=text[s:e])
        for s, e, lbl, sc in spans
    ]


def _apply_redaction(
    text: str,
    entities: Sequence[Entity],
    mask: str | Callable[[Entity], str],
) -> str:
    if not entities:
        return text
    ordered = sorted(entities, key=lambda item: (item.start, item.end))
    parts: list[str] = []
    cursor = 0
    is_callable = callable(mask)
    is_template = (not is_callable) and ("{" in mask)
    for ent in ordered:
        if ent.start < cursor:
            continue
        parts.append(text[cursor : ent.start])
        if is_callable:
            rep = str(mask(ent))
        elif is_template:
            rep = mask.format(
                label=ent.label,
                text=ent.text,
                start=ent.start,
                end=ent.end,
            )
        else:
            rep = str(mask)
        parts.append(rep)
        cursor = ent.end
    parts.append(text[cursor:])
    return "".join(parts)


class FlashNER:
    """Zero-dependency mmap-backed FlashNER predictor."""

    __slots__ = ("_native", "model_path")

    def __init__(
        self,
        model_path: str | Path | None = None,
        num_threads: int = 4,
    ) -> None:
        resolved = resolve_model_path(model_path)
        self.model_path = str(resolved)
        self._native = NativeFlashEngine(resolved, int(num_threads))

    def __enter__(self) -> FlashNER:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    def __repr__(self) -> str:
        mib = self.file_size_bytes / (1024 * 1024)
        return (
            f"FlashNER(model_path={self.model_path!r}, "
            f"size_mib={mib:.2f}, kernel={self.active_kernel!r}, "
            f"threads={self.num_threads})"
        )

    @property
    def active_kernel(self) -> str:
        return str(self._native.active_kernel)

    @property
    def num_threads(self) -> int:
        return int(self._native.num_threads)

    @property
    def labels(self) -> list[str]:
        return list(self._native.labels)

    @property
    def file_size_bytes(self) -> int:
        return int(self._native.file_size_bytes)

    def set_kernel(self, kernel_name: str) -> None:
        self._native.set_kernel(kernel_name)

    def predict(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[tuple[int, int, str, float]]:
        return self._native.predict(text, labels=labels, mode=mode)

    def predict_texts(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[list[tuple[int, int, str, float]]]:
        return self._native.predict_texts(texts, labels=labels, mode=mode)

    def predict_long_text(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[tuple[int, int, str, float]]:
        return self._native.predict_long_text(text, labels=labels, mode=mode)

    def debug_potentials(
        self,
        texts: Sequence[str],
        mode: str = "pii",
    ) -> list[dict[str, Any]]:
        return self._native.debug_potentials(list(texts), mode=mode)

    def extract(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
        *,
        long_text: bool = False,
    ) -> list[Entity]:
        """Extract typed Entity objects with character offsets and surface text."""
        spans = (
            self.predict_long_text(text, labels=labels, mode=mode)
            if long_text
            else self.predict(text, labels=labels, mode=mode)
        )
        return _spans_to_entities(text, spans)

    def extract_texts(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[list[Entity]]:
        """Batch-extract typed Entity objects across a sequence of strings."""
        raw_batch = self.predict_texts(texts, labels=labels, mode=mode)
        return [_spans_to_entities(txt, sp) for txt, sp in zip(texts, raw_batch)]

    def redact(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
        mask: str | Callable[[Entity], str] = "[{label}]",
        *,
        long_text: bool = False,
    ) -> str:
        """Replace detected entities in `text` with `mask` (format string or callable)."""
        entities = self.extract(text, labels=labels, mode=mode, long_text=long_text)
        return _apply_redaction(text, entities, mask)

    def redact_texts(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | None = None,
        mode: str = "pii",
        mask: str | Callable[[Entity], str] = "[{label}]",
    ) -> list[str]:
        """Batch-redact detected entities across a sequence of strings."""
        batch_ents = self.extract_texts(texts, labels=labels, mode=mode)
        return [_apply_redaction(txt, ents, mask) for txt, ents in zip(texts, batch_ents)]

    def anonymize(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
        *,
        long_text: bool = False,
    ) -> tuple[str, dict[str, str]]:
        """Replace entities with reversible placeholders (`[PER_1]`, `[LOC_1]`, ...)."""
        entities = sorted(
            self.extract(text, labels=labels, mode=mode, long_text=long_text),
            key=lambda item: (item.start, item.end),
        )
        if not entities:
            return text, {}

        counters: dict[str, int] = {}
        seen_to_tag: dict[tuple[str, str], str] = {}
        mapping: dict[str, str] = {}
        parts: list[str] = []
        cursor = 0

        for ent in entities:
            if ent.start < cursor:
                continue
            key = (ent.label, ent.text)
            tag = seen_to_tag.get(key)
            if tag is None:
                idx = counters.get(ent.label, 0) + 1
                counters[ent.label] = idx
                tag = f"[{ent.label}_{idx}]"
                seen_to_tag[key] = tag
                mapping[tag] = ent.text
            parts.append(text[cursor : ent.start])
            parts.append(tag)
            cursor = ent.end

        parts.append(text[cursor:])
        return "".join(parts), mapping

    @staticmethod
    def deanonymize(data: Any, mapping: Mapping[str, str]) -> Any:
        """Restore strings, dicts, or lists from reversible placeholder mappings."""
        return deanonymize(data, mapping)


FlashEngine = FlashNER


def _deanonymize_tag_str(text: str, mapping: Mapping[str, str]) -> str:
    out = text
    for placeholder in sorted(mapping.keys(), key=len, reverse=True):
        val = mapping[placeholder]
        if isinstance(val, str):
            out = out.replace(placeholder, val)
    return out


def deanonymize(data: Any, mapping: Mapping[str, str]) -> Any:
    """Restore reversible placeholders across strings or nested dicts/lists."""
    if not mapping:
        return data

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _deanonymize_tag_str(node, mapping)
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return tuple(_walk(item) for item in node)
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        return node

    return _walk(data)


def load(
    model_path: str | Path | None = None,
    num_threads: int = 4,
) -> FlashNER:
    """Open a `.fln` model (defaults to bundled or cached INT8) and return `FlashNER`."""
    return FlashNER(model_path, num_threads=num_threads)


def get_default_engine(num_threads: int = 4) -> FlashNER:
    """Return a lazily initialized thread-safe default `FlashNER` instance."""
    global _DEFAULT_ENGINE
    with _DEFAULT_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = FlashNER(None, num_threads=num_threads)
        return _DEFAULT_ENGINE


def extract(
    text: str,
    labels: Sequence[str] | None = None,
    mode: str = "pii",
    *,
    long_text: bool = False,
) -> list[Entity]:
    """Extract entities using the default cached engine."""
    return get_default_engine().extract(text, labels=labels, mode=mode, long_text=long_text)


def redact(
    text: str,
    labels: Sequence[str] | None = None,
    mode: str = "pii",
    mask: str | Callable[[Entity], str] = "[{label}]",
    *,
    long_text: bool = False,
) -> str:
    """Redact entities in `text` using the default cached engine."""
    return get_default_engine().redact(
        text, labels=labels, mode=mode, mask=mask, long_text=long_text
    )


def anonymize(
    text: str,
    labels: Sequence[str] | None = None,
    mode: str = "pii",
    *,
    long_text: bool = False,
) -> tuple[str, dict[str, str]]:
    """Anonymize entities in `text` into reversible placeholders using the default engine."""
    return get_default_engine().anonymize(
        text, labels=labels, mode=mode, long_text=long_text
    )


__all__ = [
    "Entity",
    "FlashEngine",
    "FlashNER",
    "MODEL_SPECS",
    "NativeFlashEngine",
    "__version__",
    "anonymize",
    "deanonymize",
    "default_cache_dir",
    "extract",
    "get_default_engine",
    "load",
    "redact",
    "resolve_model_path",
    "verify_kernels",
]
