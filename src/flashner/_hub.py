"""Model locator and verified downloader for FlashNER (.fln) artifacts."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.error
import urllib.request

MODEL_SPECS: dict[str, dict[str, object]] = {
    "int8": {
        "filename": "flashner.fln",
        "size_bytes": 18802240,
        "sha256": "31976a7d7180a301320deeb700d6c731501206548befc647f903cc555125dae7",
    },
    "int4": {
        "filename": "flashner_int4.fln",
        "size_bytes": 16410176,
        "sha256": "763980698c0e1146b1e3a7568e1b6b59bad9bf49ed5d462976c4cd610afab92a",
    },
}

DEFAULT_MIRRORS: tuple[str, ...] = (
    "https://github.com/mouzor/flashner/releases/latest/download",
    "https://huggingface.co/mouzor/flashner/resolve/main",
)


def default_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the platform-appropriate FlashNER cache directory."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("FLASHNER_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "flashner"
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "flashner"
    return Path.home() / ".cache" / "flashner"


def _candidate_local_paths(filename: str, cache_dir: Path) -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_bundled" / filename,
        pkg_dir / "models" / filename,
        Path.cwd() / "models" / filename,
        cache_dir / filename,
    ]
    if len(pkg_dir.parents) >= 3:
        candidates.insert(2, pkg_dir.parents[1] / "models" / filename)
    return candidates


def _download_with_sha256(url: str, dest: Path, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "flashner-python/0.2.0"},
    )
    fd, tmp_name = tempfile.mkstemp(prefix=".flashner_", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    hasher = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out_fh:
            with urllib.request.urlopen(req, timeout=60) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    out_fh.write(chunk)
        got = hasher.hexdigest().lower()
        if got != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for '{url}': expected {expected_sha256}, got {got}"
            )
        os.replace(tmp_path, dest)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def resolve_model_path(
    model: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    download: bool = True,
) -> Path:
    """Resolve a local path, variant alias ('default'/'int8'/'multi'/'int4'/'multi-int4'), or cached download."""
    if model is None:
        env_path = os.environ.get("FLASHNER_MODEL_PATH", "").strip()
        if env_path:
            p = Path(env_path).expanduser()
            if not p.exists():
                raise FileNotFoundError(
                    f"FLASHNER_MODEL_PATH points to missing file: {p}"
                )
            return p
        variant = "int8"
    elif isinstance(model, Path):
        p = model.expanduser()
        if not p.exists():
            raise FileNotFoundError(f"FlashNER model file not found: {p}")
        return p
    else:
        raw = str(model).strip()
        low = raw.lower()
        if low in ("", "default", "int8", "multi", "multi-int8", "flashner-multi", "flashner-multi-int8"):
            variant = "int8"
        elif low in ("int4", "multi-int4", "flashner-multi-int4"):
            variant = "int4"
        else:
            p = Path(raw).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"FlashNER model file not found: {p}")
            return p

    spec = MODEL_SPECS[variant]
    filename = str(spec["filename"])
    expected_size = int(spec["size_bytes"])
    expected_sha256 = str(spec["sha256"])
    resolved_cache = default_cache_dir(cache_dir)

    for cand in _candidate_local_paths(filename, resolved_cache):
        if cand.is_file():
            # Cached downloads must match expected size; local dev models pass directly.
            if cand.parent == resolved_cache and cand.stat().st_size != expected_size:
                continue
            return cand

    if not download:
        raise FileNotFoundError(
            f"Model '{filename}' was not found locally and automatic download is disabled."
        )

    bases: list[str] = []
    custom_base = os.environ.get("FLASHNER_MODEL_BASE_URL", "").strip().rstrip("/")
    if custom_base:
        bases.append(custom_base)
    bases.extend(DEFAULT_MIRRORS)

    target = resolved_cache / filename
    errors: list[str] = []
    for base in bases:
        url = f"{base}/{filename}"
        try:
            _download_with_sha256(url, target, expected_sha256)
            return target
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
            errors.append(f"{url}: {exc}")

    # Clean up partial empty directory artifacts if needed
    if shutil.which("curl") is not None:
        hint = f"Download manually into {target} or set FLASHNER_MODEL_PATH."
    else:
        hint = f"Place '{filename}' in {resolved_cache} or set FLASHNER_MODEL_PATH."
    joined = "; ".join(errors)
    raise RuntimeError(
        f"Unable to locate locally or download FlashNER model '{filename}' ({joined}). {hint}"
    )


__all__ = ["MODEL_SPECS", "default_cache_dir", "resolve_model_path"]
