from pathlib import Path

import pytest
import yaml

from forgevision_ml.data.manifest import ManifestError, load_manifest


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


BASE = {
    "dataset_id": "demo",
    "version": "1",
    "title": "Demo",
    "task": "classification",
    "license": "CC BY-NC-SA 4.0",
    "root": "data",
    "classes": ["a", "b"],
}


def test_valid_manifest_loads_and_resolves_root(tmp_path: Path) -> None:
    manifest = load_manifest(_write(tmp_path, BASE))

    assert manifest.dataset_id == "demo"
    assert manifest.root == (tmp_path / "data").resolve()
    assert manifest.classes == ("a", "b")
    assert len(manifest.sha256) == 64


def test_manifest_hash_changes_when_content_changes(tmp_path: Path) -> None:
    first = load_manifest(_write(tmp_path, BASE))
    second = load_manifest(_write(tmp_path, {**BASE, "version": "2"}))

    assert first.sha256 != second.sha256


def test_non_commercial_license_is_flagged(tmp_path: Path) -> None:
    assert load_manifest(_write(tmp_path, BASE)).is_restricted_license is True
    permissive = load_manifest(_write(tmp_path, {**BASE, "license": "CC BY 4.0"}))
    assert permissive.is_restricted_license is False


@pytest.mark.parametrize("missing", ["dataset_id", "license", "root"])
def test_missing_required_keys_are_rejected(tmp_path: Path, missing: str) -> None:
    data = {k: v for k, v in BASE.items() if k != missing}
    with pytest.raises(ManifestError, match=missing):
        load_manifest(_write(tmp_path, data))


def test_unsupported_task_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="unsupported task"):
        load_manifest(_write(tmp_path, {**BASE, "task": "translation"}))


def test_classification_needs_two_classes(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="at least two"):
        load_manifest(_write(tmp_path, {**BASE, "classes": ["only"]}))


def test_duplicate_classes_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(_write(tmp_path, {**BASE, "classes": ["a", "a"]}))
