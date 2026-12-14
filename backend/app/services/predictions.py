"""Run a model task on a stored image, persist the result, and save explanation artifacts.

Results are stored only when a real model produced them. If no model can serve a
task, the outcome says so and nothing is written, so the database never contains
invented predictions.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.db.models import Inspection, ModelVersion, Prediction
from app.services.model_registry import ModelEntry, get_predictor, select_model, unavailability_reason
from app.services.uploads import artifact_dir, stored_path

logger = logging.getLogger("forgevision.predictions")

TASK_TO_ML = {
    "classify": "classification",
    "anomaly": "anomaly_detection",
    "detect": "detection",
    "segment": "segmentation",
}
ARTIFACT_NAME_RE = re.compile(r"^[a-z0-9_-]{1,40}\.png$")


@dataclass
class TaskOutcome:
    task: str
    status: str  # "completed" | "unavailable" | "failed"
    reason: str | None = None
    prediction: Prediction | None = None


def upsert_model_version(session: Session, entry: ModelEntry) -> ModelVersion:
    existing = session.scalar(select(ModelVersion).where(ModelVersion.checkpoint_sha256 == entry.checkpoint_sha256))
    if existing is not None:
        return existing
    from forgevision_ml.training.artifacts import load_metadata

    row = ModelVersion(
        model_name=entry.model_name,
        task=entry.task,
        architecture=entry.architecture,
        status=entry.status,
        dataset_id=entry.dataset_id,
        dataset_version=entry.dataset_version,
        checkpoint_sha256=entry.checkpoint_sha256,
        metadata_json=load_metadata(entry.model_dir),
    )
    session.add(row)
    session.flush()
    return row


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_heatmap_overlay(original: Image.Image, heat: np.ndarray, path: Path) -> None:
    """Blend a [0,1] heatmap over the image in red and save as PNG. The heatmap is resized to the image."""
    rgb = original.convert("RGB")
    heat_img = Image.fromarray((np.clip(heat, 0.0, 1.0) * 255).astype(np.uint8), mode="L")
    heat_full = np.asarray(heat_img.resize(rgb.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    base = np.asarray(rgb, dtype=np.float32)
    alpha = (heat_full * 0.6)[:, :, None]
    red = np.zeros_like(base)
    red[:, :, 0] = 255.0
    blended = base * (1.0 - alpha) + red * alpha
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB").save(path)


def run_task(session: Session, settings: Settings, inspection: Inspection, task: str) -> TaskOutcome:
    if task not in TASK_TO_ML:
        raise AppError("unknown_task", f"Unknown task '{task}'.", status_code=400)
    ml_task = TASK_TO_ML[task]

    entry = select_model(settings, ml_task)
    if entry is None:
        return TaskOutcome(task=task, status="unavailable", reason=unavailability_reason(settings, ml_task))

    try:
        predictor = get_predictor(entry)
    except Exception as exc:  # a model that fails to load must not break the inspection
        logger.exception("model failed to load", extra={"model": entry.model_name})
        return TaskOutcome(task=task, status="failed", reason=f"model failed to load: {exc.__class__.__name__}")

    try:
        with Image.open(stored_path(settings, inspection.image)) as opened:
            image = opened.convert("RGB")
            result = predictor.predict(image)
            artifacts: dict[str, str] = {}
            directory = artifact_dir(settings, inspection.id)
            if ml_task == "classification":
                try:
                    heat, class_index = predictor.explain(image)
                except ValueError as exc:
                    # No Grad-CAM for this architecture (e.g. a ViT): keep the prediction, say why there is no map.
                    result["explanation_note"] = str(exc)
                else:
                    name = "gradcam.png"
                    save_heatmap_overlay(image, heat, directory / name)
                    artifacts["gradcam"] = name
                    result["explained_class"] = predictor.class_names[class_index]
            elif ml_task == "anomaly_detection":
                name = "anomaly_heatmap.png"
                save_heatmap_overlay(image, result["heatmap"], directory / name)
                artifacts["anomaly_heatmap"] = name
            elif ml_task == "detection":
                from forgevision_ml.inference.overlays import draw_detections

                name = "detections.png"
                draw_detections(image, result["detections"], directory / name)
                artifacts["detections"] = name
            elif ml_task == "segmentation":
                from forgevision_ml.inference.overlays import draw_mask

                name = "defect_mask.png"
                draw_mask(image, result["mask"], directory / name)
                artifacts["defect_mask"] = name
    except Exception as exc:
        logger.exception("inference failed", extra={"model": entry.model_name, "task": task})
        return TaskOutcome(task=task, status="failed", reason=f"inference failed: {exc.__class__.__name__}")

    # Arrays are for drawing only; they are not stored in the database.
    for key in ("heatmap", "mask", "probability"):
        result.pop(key, None)
    version = upsert_model_version(session, entry)
    prediction = Prediction(
        inspection_id=inspection.id,
        model_version_id=version.id,
        task=task,
        result_json=_jsonable(result),
        artifacts_json=artifacts,
        inference_ms=float(result["inference_ms"]),
    )
    session.add(prediction)
    session.flush()
    return TaskOutcome(task=task, status="completed", prediction=prediction)


def artifact_path(settings: Settings, inspection_id: int, name: str) -> Path:
    if not ARTIFACT_NAME_RE.match(name):
        raise AppError("invalid_artifact_name", "Artifact name is not valid.", status_code=400)
    path = artifact_dir(settings, inspection_id) / name
    if not path.is_file():
        raise AppError("artifact_not_found", "No such artifact for this inspection.", status_code=404)
    return path
