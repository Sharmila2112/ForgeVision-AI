"""Import a trained model bundle (zip or folder) into the backend's model directory.

    python backend/scripts/import_model.py ~/Downloads/kolektorsdd2-unet-bundle.zip
    python backend/scripts/import_model.py runs/kolektor-unet --dry-run
    python backend/scripts/import_model.py bundle.zip --replace          # overwrite an existing model folder

Checks, in order, before anything is written:
  1. Zip entries are relative paths inside one folder (no "..", no absolute paths), only expected file
     types, total size under the limit.
  2. metadata.json has the fields the backend needs, a known task and status, and a safe model name.
  3. model.pt matches checkpoint_sha256 recorded at training time (the backend refuses mismatches anyway).
The model is then copied atomically to backend/models/<model_name>/. The running backend discovers it on the
next request; no restart is needed. Standard library only, so it runs without PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = BACKEND / "models"
MAX_BUNDLE_BYTES = 500 * 1024 * 1024
ALLOWED_SUFFIXES = {".pt", ".json", ".csv", ".png", ".txt", ".md"}
TASKS = {"classification", "anomaly_detection", "detection", "segmentation"}
STATUSES = {"real_dataset", "synthetic_smoke"}
REQUIRED = ("model_name", "task", "architecture", "status", "checkpoint_sha256", "image_size", "dataset_id", "dataset_version")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ImportError_(Exception):
    """A bundle that must not be imported. The message says why."""


def _safe_extract(bundle: Path, dest: Path) -> Path:
    with zipfile.ZipFile(bundle) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if sum(i.file_size for i in infos) > MAX_BUNDLE_BYTES:
            raise ImportError_("bundle is larger than the 500 MB limit")
        for info in infos:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                raise ImportError_(f"unsafe path in zip: {info.filename!r}")
            if "__MACOSX" in path.parts or path.name.startswith("._"):
                continue
            if path.suffix.lower() not in ALLOWED_SUFFIXES:
                raise ImportError_(f"unexpected file type in bundle: {info.filename!r}")
            target = dest / Path(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    # The model folder is the one that holds metadata.json (top level or one folder down).
    candidates = [p.parent for p in dest.rglob("metadata.json") if len(p.relative_to(dest).parts) <= 2]
    if len(candidates) != 1:
        raise ImportError_(f"expected exactly one metadata.json in the bundle, found {len(candidates)}")
    return candidates[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(model_dir: Path) -> dict:
    meta_path = model_dir / "metadata.json"
    checkpoint = model_dir / "model.pt"
    if not meta_path.is_file() or not checkpoint.is_file():
        raise ImportError_("bundle must contain metadata.json and model.pt")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ImportError_(f"metadata.json is not valid JSON: {exc}") from None
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ImportError_(f"metadata.json is missing: {', '.join(missing)}")
    if not NAME_RE.match(str(meta["model_name"])):
        raise ImportError_(f"model_name {meta['model_name']!r} is not a safe folder name")
    if meta["task"] not in TASKS:
        raise ImportError_(f"unknown task {meta['task']!r}; expected one of {sorted(TASKS)}")
    if meta["status"] not in STATUSES:
        raise ImportError_(f"unknown status {meta['status']!r}; expected one of {sorted(STATUSES)}")
    actual = _sha256(checkpoint)
    if actual != meta["checkpoint_sha256"]:
        raise ImportError_(f"model.pt SHA-256 {actual[:16]}… does not match metadata ({str(meta['checkpoint_sha256'])[:16]}…)")
    return meta


def install(model_dir: Path, meta: dict, models_root: Path, replace: bool) -> Path:
    target = models_root / meta["model_name"]
    if target.exists() and not replace:
        raise ImportError_(f"{target} already exists; pass --replace to overwrite it")
    models_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{meta['model_name']}-", dir=models_root))
    try:
        for path in model_dir.rglob("*"):
            if path.is_file():
                dest = staging / path.relative_to(model_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)  # same filesystem: atomic, so the backend never sees a half-copied model
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="bundle .zip or a model folder with metadata.json and model.pt")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS, help=f"model directory (default {DEFAULT_MODELS})")
    parser.add_argument("--replace", action="store_true", help="overwrite an existing model with the same name")
    parser.add_argument("--dry-run", action="store_true", help="validate only; write nothing")
    args = parser.parse_args(argv)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            if args.bundle.is_dir():
                model_dir = args.bundle
            elif zipfile.is_zipfile(args.bundle):
                model_dir = _safe_extract(args.bundle, Path(tmp))
            else:
                raise ImportError_(f"{args.bundle} is neither a folder nor a zip file")
            meta = validate(model_dir)
            print(f"model      {meta['model_name']}  ({meta['task']}, {meta['architecture']})")
            print(f"status     {meta['status']}")
            print(f"dataset    {meta['dataset_id']} v{meta['dataset_version']}  licence: {meta.get('extra', {}).get('license', 'not recorded')}")
            print(f"checkpoint sha256 {meta['checkpoint_sha256']}  (verified)")
            test = (meta.get("metrics") or {}).get("test") or {}
            shown = {k: v for k, v in test.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if shown:
                print("test       " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in list(shown.items())[:8]))
            if meta["status"] != "real_dataset":
                print("WARNING    not trained on a real dataset: the interface will label its outputs as synthetic.")
            if args.dry_run:
                print("dry run    nothing written")
                return 0
            target = install(model_dir, meta, args.models, args.replace)
            print(f"installed  {target}")
            print("next       the running backend lists it at GET /api/v1/models on the next request")
            return 0
    except ImportError_ as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
