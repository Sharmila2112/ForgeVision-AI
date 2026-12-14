from pathlib import Path

import pytest
from PIL import Image

from forgevision_ml.data.manifest import DatasetManifest
from forgevision_ml.data.records import ImageRecord, scan_anomaly_tree, scan_classification_tree
from forgevision_ml.data.validate import validate_records


def _manifest(root: Path, task: str = "classification", classes=("a", "b"), expected=None) -> DatasetManifest:
    return DatasetManifest(
        dataset_id="t", version="1", title="t", task=task, license="CC BY 4.0", root=root,
        classes=tuple(classes), expected_counts=expected or {},
    )


def _png(path: Path, value: int = 128, size: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), color=value).save(path)
    return path


def test_classification_tree_is_scanned_by_split_and_label(tmp_path: Path) -> None:
    _png(tmp_path / "train" / "a" / "1.png")
    _png(tmp_path / "test" / "b" / "2.png")

    records = scan_classification_tree(tmp_path)

    assert {(r.split, r.label) for r in records} == {("train", "a"), ("test", "b")}


def test_valid_dataset_passes(tmp_path: Path) -> None:
    _png(tmp_path / "train" / "a" / "1.png", value=10)
    _png(tmp_path / "test" / "b" / "2.png", value=200)

    report = validate_records(_manifest(tmp_path), scan_classification_tree(tmp_path))

    assert report.ok, report.errors
    assert report.counts_by_split == {"train": 1, "test": 1}


def test_unreadable_file_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "train" / "a" / "bad.png"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not an image at all")

    report = validate_records(_manifest(tmp_path), scan_classification_tree(tmp_path))

    assert not report.ok
    assert any("unreadable" in e for e in report.errors)


def test_label_outside_manifest_is_reported(tmp_path: Path) -> None:
    record = ImageRecord(path=_png(tmp_path / "train" / "zzz" / "1.png"), label="zzz", split="train")

    report = validate_records(_manifest(tmp_path), [record])

    assert any("not in manifest classes" in e for e in report.errors)


def test_identical_images_across_splits_are_leakage(tmp_path: Path) -> None:
    first = _png(tmp_path / "train" / "a" / "1.png", value=50)
    second = _png(tmp_path / "test" / "a" / "2.png", value=50)  # same pixels, different file
    records = [
        ImageRecord(path=first, label="a", split="train"),
        ImageRecord(path=second, label="a", split="test"),
    ]

    report = validate_records(_manifest(tmp_path, classes=("a", "b")), records)

    assert any("leakage" in e for e in report.errors)


def test_expected_count_mismatch_is_reported(tmp_path: Path) -> None:
    _png(tmp_path / "train" / "a" / "1.png")

    report = validate_records(
        _manifest(tmp_path, expected={"train": 5}), scan_classification_tree(tmp_path)
    )

    assert any("expected 5" in e for e in report.errors)


def test_empty_dataset_is_an_error(tmp_path: Path) -> None:
    report = validate_records(_manifest(tmp_path), [])

    assert not report.ok


def test_anomaly_defect_without_mask_is_reported(tmp_path: Path) -> None:
    _png(tmp_path / "cat" / "train" / "good" / "0.png")
    _png(tmp_path / "cat" / "test" / "scratch" / "0.png")  # no ground_truth folder

    manifest = _manifest(tmp_path, task="anomaly_detection", classes=("good", "scratch"))
    report = validate_records(manifest, scan_anomaly_tree(tmp_path))

    assert any("without ground-truth mask" in e for e in report.errors)


def test_anomaly_scan_pairs_masks_and_groups_by_split(tmp_path: Path) -> None:
    # Same file stem in train/good and test/good must NOT share a group, or leakage checks would misfire.
    _png(tmp_path / "cat" / "train" / "good" / "0000.png", value=10)
    _png(tmp_path / "cat" / "test" / "good" / "0000.png", value=20)
    _png(tmp_path / "cat" / "test" / "scratch" / "0001.png", value=30)
    _png(tmp_path / "cat" / "ground_truth" / "scratch" / "0001_mask.png", value=255)

    records = scan_anomaly_tree(tmp_path)
    by_key = {(r.split, r.label, r.path.name): r for r in records}

    assert by_key[("test", "scratch", "0001.png")].mask is not None
    assert by_key[("train", "good", "0000.png")].group != by_key[("test", "good", "0000.png")].group
    report = validate_records(_manifest(tmp_path, task="anomaly_detection", classes=("good", "scratch")), records)
    assert report.ok, report.errors
