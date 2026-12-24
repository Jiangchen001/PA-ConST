"""Extract password-protected HER2ST Zenodo archives (DOI: 10.5281/zenodo.4751624)."""

from __future__ import annotations

import zipfile
from pathlib import Path

try:
    import pyzipper
except ImportError:
    pyzipper = None

ROOT = Path(Path(__file__).resolve().parents[1] / "data" / "raw" / "her2st")

ARCHIVES = [
    ("meta.zip", "meta", b"yUx44SzG6NdB32gY"),
    ("spot-selections.zip", "spot-selections", b"yUx44SzG6NdB32gY"),
    ("count-matrices.zip", "count-matrices", b"zNLXkYk3Q9znUseS"),
    ("images.zip", "images", b"zNLXkYk3Q9znUseS"),
]


def extract_one(zip_path: Path, out_dir: Path, pwd: bytes) -> None:
    if not zip_path.exists() or zip_path.stat().st_size < 10_000:
        raise FileNotFoundError(f"Archive missing or too small: {zip_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Skip if already extracted
    existing = list(out_dir.rglob("*.*"))
    if len(existing) >= 5:
        print(f"[SKIP] {out_dir} already has {len(existing)} files")
        return

    print(f"[EXTRACT] {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB) -> {out_dir}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir, pwd=pwd)
    except (RuntimeError, NotImplementedError):
        if pyzipper is None:
            raise
        with pyzipper.AESZipFile(zip_path, "r") as zf:
            zf.pwd = pwd
            zf.extractall(out_dir)

    n_files = sum(1 for _ in out_dir.rglob("*") if _.is_file())
    print(f"[OK] Extracted {n_files} files into {out_dir}")


def main() -> None:
    for fname, sub, pwd in ARCHIVES:
        extract_one(ROOT / fname, ROOT / sub, pwd)


if __name__ == "__main__":
    main()
