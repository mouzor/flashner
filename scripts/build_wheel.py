#!/usr/bin/env python3
"""Build a self-contained abi3 Python wheel bundling FlashNER weights."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DIR = REPO_ROOT / "src" / "flashner" / "_bundled"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a release abi3 FlashNER wheel with optional bundled .fln weights."
    )
    parser.add_argument(
        "--variant",
        choices=("int8", "int4"),
        default="int8",
        help="Model weights variant to bundle (default: int8).",
    )
    parser.add_argument(
        "--no-bundle",
        action="store_true",
        help="Build a slim wheel without bundling .fln weights (auto-downloads on first load).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory for built wheel artifacts (default: dist/).",
    )
    return parser.parse_args()


def _verify_wheel(wheel_path: Path, expected_bundled: str | None) -> None:
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()
    has_ext = any(n.startswith("flashner/_flash_engine") and (".pyd" in n or ".so" in n) for n in names)
    if not has_ext:
        raise RuntimeError(f"Wheel '{wheel_path}' is missing compiled _flash_engine extension.")
    if expected_bundled is not None:
        target = f"flashner/_bundled/{expected_bundled}"
        if target not in names:
            raise RuntimeError(f"Wheel '{wheel_path}' is missing bundled model '{target}'.")


def main() -> int:
    args = parse_args()
    out_dir = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_file: Path | None = None
    expected_name: str | None = None
    try:
        BUNDLED_DIR.mkdir(parents=True, exist_ok=True)
        for stale in BUNDLED_DIR.glob("*.fln"):
            stale.unlink()

        if not args.no_bundle:
            src_name = "flashner.fln" if args.variant == "int8" else "flashner_int4.fln"
            src_model = REPO_ROOT / "models" / src_name
            if not src_model.is_file():
                raise FileNotFoundError(f"Cannot bundle missing model file: {src_model}")
            staged_file = BUNDLED_DIR / src_name
            shutil.copy2(src_model, staged_file)
            expected_name = src_name

        before = set(out_dir.glob("*.whl"))
        cmd = [
            sys.executable,
            "-m",
            "maturin",
            "build",
            "--manifest-path",
            str(REPO_ROOT / "crates" / "flash_engine" / "Cargo.toml"),
            "--features",
            "python",
            "--release",
            "--out",
            str(out_dir),
        ]
        env = os.environ.copy()
        home_dir = str(Path.home())
        remap_parts = [f"--remap-path-prefix={home_dir}=/build"]
        if sys.platform == "win32":
            remap_parts.append("-C link-arg=/PDBALTPATH:%_PDB%")
        remap_flags = " ".join(remap_parts)
        existing_rf = env.get("RUSTFLAGS", "").strip()
        if remap_parts[0] not in existing_rf:
            env["RUSTFLAGS"] = f"{existing_rf} {remap_flags}".strip()

        print(f"[build_wheel] Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)

        after = set(out_dir.glob("*.whl"))
        new_wheels = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
        if not new_wheels:
            new_wheels = sorted(after, key=lambda p: p.stat().st_mtime, reverse=True)
        if not new_wheels:
            raise RuntimeError(f"No wheel found in {out_dir} after maturin build.")

        built = new_wheels[0]
        _verify_wheel(built, expected_name)
        size_mib = built.stat().st_size / (1024 * 1024)
        print(f"[build_wheel] OK: {built} ({size_mib:.2f} MiB)")
        return 0
    finally:
        if staged_file is not None and staged_file.exists():
            staged_file.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
