"""backend/scripts/import_model.py: validation, zip safety, integrity and atomic install."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "import_model.py"
spec = importlib.util.spec_from_file_location("import_model", SCRIPT)
import_model = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(import_model)


def _model_dir(root: Path, name: str = "real-unet", status: str = "real_dataset", corrupt: bool = False) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    weights = b"fake-weights-for-test"
    (folder / "model.pt").write_bytes(weights)
    meta = {
        "model_name": name,
        "task": "segmentation",
        "architecture": "unet",
        "status": status,
        "checkpoint_sha256": hashlib.sha256(weights + (b"x" if corrupt else b"")).hexdigest(),
        "image_size": 232,
        "dataset_id": "kolektorsdd2",
        "dataset_version": "2",
        "extra": {"license": "CC BY-NC-SA 4.0"},
        "metrics": {"test": {"mean_dice": 0.5}},
    }
    (folder / "metadata.json").write_text(json.dumps(meta))
    return folder


def _zip(folder: Path, out: Path, extra: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(out, "w") as z:
        for p in folder.rglob("*"):
            z.write(p, Path(folder.name) / p.relative_to(folder))
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return out


def test_zip_bundle_is_installed(tmp_path):
    bundle = _zip(_model_dir(tmp_path / "src"), tmp_path / "b.zip")
    models = tmp_path / "models"
    assert import_model.main([str(bundle), "--models", str(models)]) == 0
    assert (models / "real-unet" / "model.pt").is_file()
    assert not [p for p in models.iterdir() if p.name.startswith(".")]  # no staging folder left behind


def test_refuses_overwrite_without_replace(tmp_path):
    folder = _model_dir(tmp_path / "src")
    models = tmp_path / "models"
    assert import_model.main([str(folder), "--models", str(models)]) == 0
    assert import_model.main([str(folder), "--models", str(models)]) == 2
    assert import_model.main([str(folder), "--models", str(models), "--replace"]) == 0


def test_checksum_mismatch_is_rejected(tmp_path):
    folder = _model_dir(tmp_path / "src", corrupt=True)
    assert import_model.main([str(folder), "--models", str(tmp_path / "models")]) == 2
    assert not (tmp_path / "models").exists()


def test_dry_run_writes_nothing(tmp_path):
    folder = _model_dir(tmp_path / "src")
    assert import_model.main([str(folder), "--models", str(tmp_path / "models"), "--dry-run"]) == 0
    assert not (tmp_path / "models").exists()


@pytest.mark.parametrize("bad_name", ["../escape.png", "/abs/path.png", "real-unet/run.sh"])
def test_unsafe_or_unexpected_zip_entries_are_rejected(tmp_path, bad_name):
    bundle = _zip(_model_dir(tmp_path / "src"), tmp_path / "b.zip", extra={bad_name: b"x"})
    assert import_model.main([str(bundle), "--models", str(tmp_path / "models")]) == 2
    assert not (tmp_path / "escape.png").exists()


@pytest.mark.parametrize("field,value", [("task", "segmentaton"), ("status", "trusted"), ("model_name", "../evil")])
def test_bad_metadata_is_rejected(tmp_path, field, value):
    folder = _model_dir(tmp_path / "src")
    meta = json.loads((folder / "metadata.json").read_text())
    meta[field] = value
    (folder / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(import_model.ImportError_):
        import_model.validate(folder)
