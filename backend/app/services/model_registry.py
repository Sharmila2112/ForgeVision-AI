"""Discover trained models on disk and decide which ones can serve a task.

A model is offered only when its metadata is readable, its checkpoint matches the
recorded hash, and the ML dependencies are installed. Each unavailable model
carries the reason, so the API and UI can say exactly what is missing.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings

logger = logging.getLogger("forgevision.models")

_STATUS_PREFERENCE = {"real_dataset": 0, "synthetic_smoke": 1}
_predictor_cache: dict[str, Any] = {}
_cache_lock = threading.Lock()


@dataclass(frozen=True)
class ModelEntry:
    directory: str
    model_name: str
    task: str
    architecture: str
    status: str
    dataset_id: str
    dataset_version: str
    checkpoint_sha256: str
    model_dir: Path
    available: bool
    unavailable_reason: str | None
    # Provenance copied verbatim from metadata.json (never recomputed or estimated here).
    class_names: tuple[str, ...] = ()
    image_size: int | None = None
    created_at: str | None = None
    framework_version: str | None = None
    license: str | None = None
    split_sizes: dict[str, int] | None = None
    test_metrics: dict[str, Any] | None = None

    def public(self) -> dict[str, Any]:
        """Client-safe view: everything except the absolute server path."""
        data = asdict(self)
        data.pop("model_dir")
        return data


def ml_dependencies_installed() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "forgevision_ml"))


# File names and hashing mirror forgevision_ml.training.artifacts. They are repeated here so the API can
# list models and explain unavailability WITHOUT importing torch when the ML dependencies are absent.
METADATA_NAME = "metadata.json"
CHECKPOINT_NAME = "model.pt"


def _checkpoint_matches(model_dir: Path, expected_sha256: str) -> bool:
    checkpoint = model_dir / CHECKPOINT_NAME
    if not expected_sha256 or not checkpoint.is_file():
        return False
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected_sha256


def _extra(md: dict[str, Any]) -> dict[str, Any]:
    extra = md.get("extra")
    return extra if isinstance(extra, dict) else {}


def _test_metrics(md: dict[str, Any]) -> dict[str, Any] | None:
    """Scalar held-out test metrics only (confusion matrices and per-image lists stay in metadata.json)."""
    metrics = md.get("metrics")
    test = metrics.get("test") if isinstance(metrics, dict) else None
    if not isinstance(test, dict):
        return None
    return {k: v for k, v in test.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)} or None


def discover_models(settings: Settings) -> list[ModelEntry]:
    root = settings.model_dir
    if not root.is_dir():
        return []

    entries: list[ModelEntry] = []
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metadata_path = model_dir / METADATA_NAME
        if not metadata_path.is_file():
            continue
        try:
            md: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("unreadable model metadata", extra={"model_dir": model_dir.name})
            continue

        reason: str | None = None
        if not _checkpoint_matches(model_dir, str(md.get("checkpoint_sha256", ""))):
            reason = "checkpoint missing or does not match its recorded hash"
        elif not ml_dependencies_installed():
            reason = "ML dependencies are not installed (see backend/requirements-ml.txt)"

        entries.append(
            ModelEntry(
                directory=model_dir.name,
                model_name=str(md.get("model_name", model_dir.name)),
                task=str(md.get("task", "unknown")),
                architecture=str(md.get("architecture", "unknown")),
                status=str(md.get("status", "unknown")),
                dataset_id=str(md.get("dataset_id", "unknown")),
                dataset_version=str(md.get("dataset_version", "unknown")),
                checkpoint_sha256=str(md.get("checkpoint_sha256", "")),
                model_dir=model_dir,
                available=reason is None,
                unavailable_reason=reason,
                class_names=tuple(str(c) for c in md.get("class_names", []) or []),
                image_size=md.get("image_size") if isinstance(md.get("image_size"), int) else None,
                created_at=str(md["created_at"]) if md.get("created_at") else None,
                framework_version=str(md["framework_version"]) if md.get("framework_version") else None,
                license=_extra(md).get("license") if isinstance(_extra(md).get("license"), str) else None,
                split_sizes=_extra(md).get("split_sizes") if isinstance(_extra(md).get("split_sizes"), dict) else None,
                test_metrics=_test_metrics(md),
            )
        )
    return entries


def select_model(settings: Settings, task: str) -> ModelEntry | None:
    """Best available model for an ML task. Real-dataset models beat synthetic ones; ties go to name order."""
    candidates = [e for e in discover_models(settings) if e.task == task and e.available]
    if not candidates:
        return None
    return sorted(candidates, key=lambda e: (_STATUS_PREFERENCE.get(e.status, 9), e.directory))[0]


def unavailability_reason(settings: Settings, task: str) -> str:
    entries = [e for e in discover_models(settings) if e.task == task]
    if not entries:
        return f"No trained model is registered for '{task}'. Train one with the ml/ pipeline and place it under the model directory."
    reasons = sorted({e.unavailable_reason for e in entries if e.unavailable_reason})
    return "; ".join(reasons) if reasons else "No model is available for this task."


def get_predictor(entry: ModelEntry) -> Any:
    """Load (once per checkpoint hash) and return a predictor for the entry."""
    from forgevision_ml.inference.predictors import open_predictor

    with _cache_lock:
        if entry.checkpoint_sha256 not in _predictor_cache:
            _predictor_cache[entry.checkpoint_sha256] = open_predictor(entry.model_dir)
        return _predictor_cache[entry.checkpoint_sha256]


def clear_predictor_cache() -> None:
    with _cache_lock:
        _predictor_cache.clear()
