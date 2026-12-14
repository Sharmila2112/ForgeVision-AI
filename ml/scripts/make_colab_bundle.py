"""Package the ML code for Colab/Kaggle when the repository is not on GitHub.

    python ml/scripts/make_colab_bundle.py                  # writes dist/forgevision_colab_bundle.zip
    python ml/scripts/make_colab_bundle.py --out /tmp/b.zip

The zip holds ml/forgevision_ml (Python sources), ml/manifests (YAML), ml/requirements.txt and a generated
ml/BUNDLE_CONTENTS.txt listing every file's SHA-256: no datasets, no weights, no notebook outputs, no secrets.
Any other kind of file under those folders stops the build instead of being shipped silently.

The archive is reproducible: entries are sorted, timestamps and permissions are fixed, so the same sources always
give byte-identical zips (and the same SHA-256, printed at the end).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
REPO = ML.parent
DEFAULT_OUT = REPO / "dist" / "forgevision_colab_bundle.zip"
INCLUDE = ("forgevision_ml", "manifests", "requirements.txt")
ALLOWED_SUFFIXES = {".py", ".yaml", ".yml", ".txt", ".typed"}
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache"}
FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # earliest date a zip can store


class BundleError(RuntimeError):
    pass


def collect(ml_dir: Path = ML) -> list[tuple[str, Path]]:
    """(archive name, source path) for every file that goes in the bundle, sorted by archive name."""
    entries: list[tuple[str, Path]] = []
    for name in INCLUDE:
        root = ml_dir / name
        paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for path in paths:
            rel = path.relative_to(ml_dir)
            if SKIP_DIRS.intersection(rel.parts) or path.suffix == ".pyc":
                continue
            if path.suffix not in ALLOWED_SUFFIXES:
                raise BundleError(f"unexpected file type in the bundle sources: {rel} (allowed: {sorted(ALLOWED_SUFFIXES)})")
            entries.append(("ml/" + rel.as_posix(), path))
    return sorted(entries)


def _info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (0o100644 & 0xFFFF) << 16  # regular file, rw-r--r--
    info.create_system = 3  # unix, so the attributes above are read the same everywhere
    return info


def build_bundle(out: Path, ml_dir: Path = ML) -> tuple[str, int]:
    """Write the bundle to ``out``; return (sha256 of the zip, number of files)."""
    entries = collect(ml_dir)
    contents = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in entries)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for name, path in entries:
            z.writestr(_info(name), path.read_bytes(), compresslevel=9)
        z.writestr(_info("ml/BUNDLE_CONTENTS.txt"), contents.encode(), compresslevel=9)
    return hashlib.sha256(out.read_bytes()).hexdigest(), len(entries) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        digest, count = build_bundle(args.out)
    except BundleError as exc:
        sys.exit(f"error: {exc}")
    print(f"wrote {args.out} ({count} files, {args.out.stat().st_size / 1024:.0f} KB)")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
