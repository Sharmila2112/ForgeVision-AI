"""Dataset manifests: the single description of where a dataset came from and what it contains.

A manifest is a YAML file committed to the repository. The images it refers
to are NOT committed; they are downloaded by the user from the official source.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_TASKS = frozenset({"classification", "anomaly_detection", "segmentation", "detection"})
REQUIRED_KEYS = ("dataset_id", "version", "title", "task", "license", "root")


class ManifestError(ValueError):
    """The manifest is missing required information or is inconsistent."""


@dataclass(frozen=True)
class DatasetManifest:
    dataset_id: str
    version: str
    title: str
    task: str
    license: str
    root: Path
    classes: tuple[str, ...] = ()
    source_url: str | None = None
    synthetic: bool = False
    expected_counts: dict[str, int] = field(default_factory=dict)
    sha256: str = ""

    @property
    def is_restricted_license(self) -> bool:
        """True when the license contains a non-commercial restriction."""
        return "NC" in self.license.upper() or "NON-COMMERCIAL" in self.license.upper()


def load_manifest(path: Path) -> DatasetManifest:
    """Load and validate a manifest. ``root`` is resolved relative to the manifest file."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    data: Any = yaml.safe_load(raw_bytes)
    if not isinstance(data, dict):
        raise ManifestError(f"{path}: manifest must be a mapping")

    missing = [key for key in REQUIRED_KEYS if not data.get(key)]
    if missing:
        raise ManifestError(f"{path}: missing required keys: {', '.join(missing)}")

    task = str(data["task"])
    if task not in SUPPORTED_TASKS:
        raise ManifestError(f"{path}: unsupported task '{task}'")

    classes = tuple(str(c) for c in data.get("classes", []))
    if task == "classification" and len(classes) < 2:
        raise ManifestError(f"{path}: classification needs at least two classes")
    if len(set(classes)) != len(classes):
        raise ManifestError(f"{path}: duplicate class names")

    expected = {str(k): int(v) for k, v in (data.get("expected_counts") or {}).items()}

    return DatasetManifest(
        dataset_id=str(data["dataset_id"]),
        version=str(data["version"]),
        title=str(data["title"]),
        task=task,
        license=str(data["license"]),
        root=(path.parent / str(data["root"])).resolve(),
        classes=classes,
        source_url=str(data["source_url"]) if data.get("source_url") else None,
        synthetic=bool(data.get("synthetic", False)),
        expected_counts=expected,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
