"""Scan a dataset directory into image records.

Two layouts are supported. Both are explicit, so a misplaced file is reported
rather than silently ignored.

Classification layout::

    <root>/<split>/<label>/<image>.png

Anomaly-detection layout (MVTec AD style)::

    <root>/<category>/train/good/<image>.png
    <root>/<category>/test/<defect_type>/<image>.png           (defect_type may be "good")
    <root>/<category>/ground_truth/<defect_type>/<image>_mask.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


@dataclass(frozen=True)
class ImageRecord:
    path: Path  # absolute path to the image
    label: str  # class label, or "good" / defect type for anomaly data
    split: str  # "train", "val", "test"
    mask: Path | None = None  # ground-truth mask for anomaly / segmentation data
    group: str | None = None  # records sharing a group are kept in the same split
    category: str | None = None  # object category for anomaly data


def _images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def scan_classification_tree(root: Path, splits: tuple[str, ...] = ("train", "test")) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for label_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for image in _images_in(label_dir):
                records.append(ImageRecord(path=image, label=label_dir.name, split=split))
    return records


def scan_anomaly_tree(root: Path) -> list[ImageRecord]:
    """Scan every category folder under ``root``. Train images are all normal ("good")."""
    records: list[ImageRecord] = []
    for category_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        category = category_dir.name
        for image in _images_in(category_dir / "train" / "good"):
            records.append(
                ImageRecord(path=image, label="good", split="train", category=category, group=f"{category}/train/{image.stem}")
            )
        test_dir = category_dir / "test"
        if not test_dir.is_dir():
            continue
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for image in _images_in(defect_dir):
                mask = None
                if defect != "good":
                    candidate = category_dir / "ground_truth" / defect / f"{image.stem}_mask.png"
                    mask = candidate if candidate.is_file() else None
                records.append(
                    ImageRecord(
                        path=image,
                        label=defect,
                        split="test",
                        mask=mask,
                        category=category,
                        group=f"{category}/test/{image.stem}",
                    )
                )
    return records
