"""Type stubs for the compiled Rust extension module `flashner._flash_engine`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

class NativeFlashEngine:
    def __init__(self, model_path: str | Path, num_threads: int = 4) -> None: ...
    @property
    def active_kernel(self) -> str: ...
    @property
    def num_threads(self) -> int: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def file_size_bytes(self) -> int: ...
    def set_kernel(self, name: str) -> None: ...
    def predict(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[tuple[int, int, str, float]]: ...
    def predict_texts(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[list[tuple[int, int, str, float]]]: ...
    def predict_long_text(
        self,
        text: str,
        labels: Sequence[str] | None = None,
        mode: str = "pii",
    ) -> list[tuple[int, int, str, float]]: ...
    def debug_potentials(
        self,
        texts: Sequence[str],
        mode: str = "pii",
    ) -> list[dict[str, Any]]: ...

def verify_kernels() -> dict[str, Any]: ...
