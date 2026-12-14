"""Object-detection datasets in Pascal VOC layout, with annotation validation.

Layout (per split):
    <root>/<split>/images/<stem>.png|jpg
    <root>/<split>/annotations/<stem>.xml

Each XML file lists objects with a class name and an axis-aligned box in pixels:
    <annotation><size><width/><height/></size>
      <object><name/><bndbox><xmin/><ymin/><xmax/><ymax/></bndbox></object>
    </annotation>

Boxes are stored as (x1, y1, x2, y2) in pixels, with x2 > x1 and y2 > y1, inside the image.
Validation reports every problem it finds; training refuses to start while any error remains.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class Box:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class DetectionRecord:
    image_path: Path
    annotation_path: Path
    split: str
    width: int
    height: int
    boxes: list[Box]
    image_sha256: str


@dataclass
class DetectionValidation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_voc_annotation(xml_path: Path) -> tuple[int, int, list[Box]]:
    """Parse one VOC XML file. Raises ValueError with the file name if the XML is malformed."""
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"{xml_path.name}: malformed XML ({exc})") from exc
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path.name}: missing <size>")
    try:
        width = int(float(size.findtext("width", "")))
        height = int(float(size.findtext("height", "")))
    except ValueError as exc:
        raise ValueError(f"{xml_path.name}: width/height are not numbers") from exc

    boxes: list[Box] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not name or bnd is None:
            raise ValueError(f"{xml_path.name}: object without a name or bndbox")
        try:
            x1, y1, x2, y2 = (float(bnd.findtext(k, "")) for k in ("xmin", "ymin", "xmax", "ymax"))
        except ValueError as exc:
            raise ValueError(f"{xml_path.name}: bndbox coordinates are not numbers") from exc
        boxes.append(Box(label=name, x1=x1, y1=y1, x2=x2, y2=y2))
    return width, height, boxes


def _image_for(stem: str, images_dir: Path) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def scan_voc_tree(root: Path, splits: tuple[str, ...] = ("train", "test")) -> tuple[list[DetectionRecord], list[str]]:
    """Pair every annotation with its image. Returns the records and any pairing problems."""
    records: list[DetectionRecord] = []
    problems: list[str] = []
    for split in splits:
        images_dir = root / split / "images"
        ann_dir = root / split / "annotations"
        if not images_dir.is_dir() or not ann_dir.is_dir():
            problems.append(f"{split}: expected {images_dir.name}/ and {ann_dir.name}/ folders")
            continue
        stems = {p.stem for p in ann_dir.glob("*.xml")} | {p.stem for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        for stem in sorted(stems):
            image = _image_for(stem, images_dir)
            annotation = ann_dir / f"{stem}.xml"
            if image is None:
                problems.append(f"{split}/{stem}: annotation has no image")
                continue
            if not annotation.is_file():
                problems.append(f"{split}/{stem}: image has no annotation")
                continue
            try:
                width, height, boxes = parse_voc_annotation(annotation)
                with Image.open(image) as opened:
                    actual = opened.size
            except (ValueError, OSError) as exc:
                problems.append(f"{split}/{stem}: {exc}")
                continue
            records.append(
                DetectionRecord(
                    image_path=image,
                    annotation_path=annotation,
                    split=split,
                    width=width,
                    height=height,
                    boxes=boxes,
                    image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                )
            )
            if actual != (width, height):
                problems.append(f"{split}/{stem}: annotation size {width}x{height} does not match image {actual[0]}x{actual[1]}")
    return records, problems


def validate_detection(records: list[DetectionRecord], classes: tuple[str, ...], scan_problems: list[str]) -> DetectionValidation:
    report = DetectionValidation(errors=list(scan_problems))
    known = set(classes)
    seen_hash: dict[str, str] = {}
    for rec in records:
        name = f"{rec.split}/{rec.image_path.stem}"
        if rec.width <= 0 or rec.height <= 0:
            report.errors.append(f"{name}: non-positive image size")
        for box in rec.boxes:
            if box.label not in known:
                report.errors.append(f"{name}: unknown class '{box.label}'")
            if not (box.x2 > box.x1 and box.y2 > box.y1):
                report.errors.append(f"{name}: degenerate box {box.label} ({box.x1},{box.y1},{box.x2},{box.y2})")
            if box.x1 < 0 or box.y1 < 0 or box.x2 > rec.width or box.y2 > rec.height:
                report.errors.append(f"{name}: box {box.label} lies outside the {rec.width}x{rec.height} image")
        if not rec.boxes:
            report.warnings.append(f"{name}: no objects (kept as a negative example)")
        previous = seen_hash.get(rec.image_sha256)
        if previous and previous.split("/")[0] != rec.split:
            report.errors.append(f"leakage: {name} is identical to {previous}")
        seen_hash.setdefault(rec.image_sha256, name)
    for split in {r.split for r in records}:
        report.counts[f"{split}_images"] = sum(1 for r in records if r.split == split)
        report.counts[f"{split}_boxes"] = sum(len(r.boxes) for r in records if r.split == split)
    return report
