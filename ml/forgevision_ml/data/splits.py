"""Reproducible, stratified, group-aware train/validation/test splits.

Guarantees:
- The same records, fractions and seed always give the same split.
- Records in the same group always land in the same split.
- Each label is spread across splits in proportion to its size.
- The split is written to CSV with a checksum, so any later change is detectable.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from forgevision_ml.data.records import ImageRecord

SPLIT_ORDER = ("train", "val", "test")


def _validate_fractions(fractions: dict[str, float]) -> None:
    if set(fractions) != set(SPLIT_ORDER):
        raise ValueError(f"fractions must have exactly the keys {SPLIT_ORDER}")
    if any(value < 0 for value in fractions.values()):
        raise ValueError("fractions must be non-negative")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1.0, got {total}")


def stratified_group_split(
    records: list[ImageRecord],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, list[ImageRecord]]:
    """Assign every record to a split. Returns a mapping split -> records (sorted by path)."""
    _validate_fractions(fractions)

    # Build groups: each record belongs to one group; ungrouped records are their own group.
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        key = record.group if record.group is not None else str(record.path)
        groups[f"{record.label}::{key}"].append(record)

    by_label: dict[str, list[str]] = defaultdict(list)
    for group_key in groups:
        by_label[group_key.split("::", 1)[0]].append(group_key)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for label in sorted(by_label):
        keys = sorted(by_label[label])
        rng.shuffle(keys)
        n = len(keys)
        train_end = round(n * fractions["train"])
        val_end = train_end + round(n * fractions["val"])
        for index, key in enumerate(keys):
            if index < train_end:
                assignment[key] = "train"
            elif index < val_end:
                assignment[key] = "val"
            else:
                assignment[key] = "test"

    result: dict[str, list[ImageRecord]] = {split: [] for split in SPLIT_ORDER}
    for group_key, members in groups.items():
        result[assignment[group_key]].extend(members)
    for split in result:
        result[split].sort(key=lambda r: str(r.path))
    return result


def find_leakage(split_map: dict[str, list[ImageRecord]]) -> list[str]:
    """Return a description of every group or path that appears in more than one split."""
    seen: dict[str, str] = {}
    problems: list[str] = []
    for split, members in split_map.items():
        for record in members:
            for key in filter(None, [f"path:{record.path}", f"group:{record.group}" if record.group else None]):
                if key in seen and seen[key] != split:
                    problems.append(f"{key} in both '{seen[key]}' and '{split}'")
                seen.setdefault(key, split)
    return problems


def write_split_csv(split_map: dict[str, list[ImageRecord]], path: Path, root: Path) -> str:
    """Write the split to CSV and return its SHA-256. Paths are stored relative to ``root``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str, str]] = []
    for split in SPLIT_ORDER:
        for record in split_map.get(split, []):
            rows.append(
                (
                    split,
                    record.path.relative_to(root).as_posix(),
                    record.label,
                    record.mask.relative_to(root).as_posix() if record.mask else "",
                )
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "image", "label", "mask"])
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()
