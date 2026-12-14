"""Segmentation datasets: image/mask pairs with mask validation.

Layout (per split):
    <root>/<split>/images/<stem>.png|jpg
    <root>/<split>/masks/<stem>.png

A mask must match its image's size and contain only one non-zero value, either {0, 1} or {0, 255}.
Anything else (grey levels, RGB masks, a different size) is reported as an error rather than guessed at.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class MaskRecord:
    image_path: Path
    mask_path: Path
    split: str
    image_sha256: str


def mask_problems(image_size: tuple[int, int], mask: Image.Image) -> list[str]:
    """Return the reasons a mask is unusable (empty list when it is valid)."""
    problems: list[str] = []
    if mask.size != image_size:
        problems.append(f"mask size {mask.size} differs from image size {image_size}")
    if mask.mode not in ("L", "1", "P"):
        problems.append(f"mask mode {mask.mode} is not single-channel")
        return problems
    values = set(np.unique(np.asarray(mask.convert("L"))).tolist())
    if not values.issubset({0, 1}) and not values.issubset({0, 255}):
        problems.append(f"mask values {sorted(values)[:6]} are not binary (expected {{0,1}} or {{0,255}})")
    return problems


def load_binary_mask(path: Path) -> np.ndarray:
    """Boolean mask: True where the defect is marked. Assumes validation has passed."""
    return np.asarray(Image.open(path).convert("L")) > 0


def scan_mask_pairs(root: Path, splits: tuple[str, ...] = ("train", "test")) -> tuple[list[MaskRecord], list[str]]:
    records: list[MaskRecord] = []
    problems: list[str] = []
    for split in splits:
        img_dir, mask_dir = root / split / "images", root / split / "masks"
        if not img_dir.is_dir() or not mask_dir.is_dir():
            problems.append(f"{split}: expected images/ and masks/ folders")
            continue
        images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() == ".png"}
        for stem in sorted(set(images) | set(masks)):
            if stem not in images:
                problems.append(f"{split}/{stem}: mask has no image")
                continue
            if stem not in masks:
                problems.append(f"{split}/{stem}: image has no mask")
                continue
            try:
                with Image.open(images[stem]) as img:
                    img_size = img.size
                with Image.open(masks[stem]) as msk:
                    for problem in mask_problems(img_size, msk):
                        problems.append(f"{split}/{stem}: {problem}")
            except OSError as exc:
                problems.append(f"{split}/{stem}: unreadable file ({exc})")
                continue
            records.append(
                MaskRecord(
                    image_path=images[stem],
                    mask_path=masks[stem],
                    split=split,
                    image_sha256=hashlib.sha256(images[stem].read_bytes()).hexdigest(),
                )
            )
    return records, problems


def leakage_between_splits(records: list[MaskRecord]) -> list[str]:
    seen: dict[str, str] = {}
    leaks = []
    for rec in records:
        if rec.image_sha256 in seen and seen[rec.image_sha256] != rec.split:
            leaks.append(f"{rec.image_path.name} appears in {seen[rec.image_sha256]} and {rec.split}")
        seen.setdefault(rec.image_sha256, rec.split)
    return leaks
