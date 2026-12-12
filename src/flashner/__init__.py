"""FlashNER: Zero-dependency Rust + SIMD 24-language NER and PII redaction runtime."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable, IO, Mapping, Sequence

try:
    from flashner._flash_engine import NativeFlashEngine, verify_kernels
except ModuleNotFoundError:
    # Support running from a source checkout (with `src/` on sys.path) alongside an
    # installed wheel whose compiled `_flash_engine` extension lives in site-packages.
    import importlib.machinery as _machinery
    import importlib.util as _util
    import sys as _sys

    _ext_mod = None
    _this_pkg_dir = Path(__file__).resolve().parent
    for _entry in _sys.path:
        _cand_dir = Path(_entry).resolve() / "flashner"
        if _cand_dir == _this_pkg_dir or not _cand_dir.is_dir():
            continue
        for _sfx in _machinery.EXTENSION_SUFFIXES:
            _cand = _cand_dir / f"_flash_engine{_sfx}"
            if _cand.is_file():
                _spec = _util.spec_from_file_location("flashner._flash_engine", _cand)
                if _spec is not None and _spec.loader is not None:
                    _ext_mod = _util.module_from_spec(_spec)
                    _sys.modules["flashner._flash_engine"] = _ext_mod
                    _spec.loader.exec_module(_ext_mod)
                    break
        if _ext_mod is not None:
            break
    if _ext_mod is None:
        raise
    NativeFlashEngine = _ext_mod.NativeFlashEngine
    verify_kernels = _ext_mod.verify_kernels
from flashner._hub import MODEL_SPECS, default_cache_dir, resolve_model_path

__version__ = "0.2.0"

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
    char_offset: int = 0,
) -> list[Entity]:
    return [
        Entity(
            start=char_offset + s,
            end=char_offset + e,
            label=lbl,
            score=float(sc),
            text=text[s:e],
        )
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


def _iter_text_pieces(
    source: str | Path | IO[str] | IO[bytes] | Iterable[str | bytes],
    read_size: int,
) -> Iterator[str]:
    if isinstance(source, Path):
        with source.open("r", encoding="utf-8") as fh:
            while True:
                chunk = fh.read(read_size)
                if not chunk:
                    break
                yield chunk
        return

    if isinstance(source, str):
        p = Path(source)
        if "\n" not in source and len(source) <= 1024 and p.is_file():
            with p.open("r", encoding="utf-8") as fh:
                while True:
                    chunk = fh.read(read_size)
                    if not chunk:
                        break
                    yield chunk
            return
        yield source
        return

    read_fn = getattr(source, "read", None)
    if callable(read_fn):
        pending_bytes = b""
        while True:
            raw = read_fn(read_size)
            if not raw:
                if pending_bytes:
                    yield pending_bytes.decode("utf-8")
                break
            if isinstance(raw, bytes):
                buf = pending_bytes + raw
                # Keep incomplete trailing UTF-8 multibyte sequence for next read
                cut = len(buf)
                while cut > 0 and (buf[cut - 1] & 0xC0) == 0x80 and (len(buf) - cut) < 4:
                    cut -= 1
                if cut > 0 and buf[cut - 1] >= 0xC0:
                    lead = buf[cut - 1]
                    need = 4 if lead >= 0xF0 else (3 if lead >= 0xE0 else 2)
                    if len(buf) - (cut - 1) < need:
                        cut -= 1
                pending_bytes = buf[cut:]
                if cut > 0:
                    yield buf[:cut].decode("utf-8")
            else:
                yield str(raw)
        return

    for item in source:
        if isinstance(item, bytes):
            yield item.decode("utf-8")
        else:
            yield str(item)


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

    def predict_stream(
        self,
        stream: str | Path | IO[str] | IO[bytes] | Iterable[str | bytes],
        labels: Sequence[str] | None = None,
        mode: str = "pii",
        *,
        chunk_chars: int = 1_048_576,
    ) -> Iterator[Entity]:
        """Stream-extract entities from a file path, IO stream, or iterable of text chunks.

        Splits blocks cleanly on newline/whitespace boundaries in bounded memory and yields
        `Entity` objects with global document character offsets (`start`, `end`).
        """
        step = max(4096, int(chunk_chars))
        buf = ""
        global_char_offset = 0

        for piece in _iter_text_pieces(stream, step):
            if not piece:
                continue
            buf += piece
            while len(buf) >= step:
                cut = buf.rfind("\n", max(0, step - 65_536), step)
                if cut < 0:
                    cut = buf.rfind(" ", max(0, step - 65_536), step)
                if cut < 0:
                    cut = step
                else:
                    cut += 1
                block = buf[:cut]
                buf = buf[cut:]
                spans = self.predict_long_text(block, labels=labels, mode=mode)
                for ent in _spans_to_entities(block, spans, char_offset=global_char_offset):
                    yield ent
                global_char_offset += len(block)

        if buf:
            spans = self.predict_long_text(buf, labels=labels, mode=mode)
            for ent in _spans_to_entities(buf, spans, char_offset=global_char_offset):
                yield ent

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


def predict_stream(
    stream: str | Path | IO[str] | IO[bytes] | Iterable[str | bytes],
    labels: Sequence[str] | None = None,
    mode: str = "pii",
    *,
    chunk_chars: int = 1_048_576,
) -> Iterator[Entity]:
    """Stream-extract entities using the default cached engine."""
    return get_default_engine().predict_stream(
        stream, labels=labels, mode=mode, chunk_chars=chunk_chars
    )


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
    "__version__",
    "anonymize",
    "deanonymize",
    "extract",
    "load",
    "predict_stream",
    "redact",
    "verify_kernels",
]
