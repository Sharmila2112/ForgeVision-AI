"""Dataset validation: files, decodability, labels, masks, duplicates and expected counts.

Validation never modifies data. It returns a report; callers decide whether
errors stop the pipeline.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from forgevision_ml.data.manifest import DatasetManifest
from forgevision_ml.data.records import ImageRecord


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts_by_split: dict[str, int] = field(default_factory=dict)
    counts_by_label: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_records(manifest: DatasetManifest, records: list[ImageRecord]) -> ValidationReport:
    report = ValidationReport()
    if not records:
        report.errors.append(f"{manifest.dataset_id}: no images found under {manifest.root}")
        return report

    report.counts_by_split = dict(Counter(r.split for r in records))
    report.counts_by_label = dict(Counter(r.label for r in records))
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    hash_to_paths: dict[str, list[Path]] = defaultdict(list)

    for record in records:
        if not record.path.is_file():
            report.errors.append(f"missing image: {record.path}")
            continue

        try:
            with Image.open(record.path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            report.errors.append(f"unreadable image {record.path.name}: {exc.__class__.__name__}")
            continue

        if manifest.task == "classification" and record.label not in manifest.classes:
            report.errors.append(f"label '{record.label}' not in manifest classes: {record.path.name}")

        if record.label != "good" and manifest.task in {"anomaly_detection", "segmentation"}:
            if record.mask is None:
                report.errors.append(f"defect image without ground-truth mask: {record.path}")
            elif not record.mask.is_file():
                report.errors.append(f"mask file missing: {record.mask}")

        digest = sha256_file(record.path)
        hashes_by_split[record.split].add(digest)
        hash_to_paths[digest].append(record.path)

    # Identical files in different splits are leakage: the model would be tested on training data.
    splits = list(hashes_by_split)
    for i, first in enumerate(splits):
        for second in splits[i + 1 :]:
            shared = hashes_by_split[first] & hashes_by_split[second]
            if shared:
                report.errors.append(
                    f"leakage: {len(shared)} identical image(s) appear in both '{first}' and '{second}'"
                )

    for digest, paths in hash_to_paths.items():
        if len(paths) > 1:
            report.warnings.append(f"duplicate content within a split: {', '.join(p.name for p in paths)}")

    for split, expected in manifest.expected_counts.items():
        actual = report.counts_by_split.get(split, 0)
        if actual != expected:
            report.errors.append(f"split '{split}': expected {expected} images, found {actual}")

    return report
