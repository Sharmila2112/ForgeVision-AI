"""Inference adapters: turn an image into structured, measured predictions.

These classes return plain dictionaries of numbers and labels. Nothing here
describes or interprets a defect; that is the job of the reasoning layer, which
only reads these outputs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from forgevision_ml.data.preprocess import preprocess, to_tensor_array, load_image
from forgevision_ml.inference.anomaly import score_batch
from forgevision_ml.inference.loader import LoadedModel, load_model_dir


@dataclass
class ModelInfo:
    model_name: str
    model_version: str
    task: str
    status: str
    dataset_id: str
    checkpoint_sha256: str


def model_info(loaded: LoadedModel) -> ModelInfo:
    md = loaded.metadata
    return ModelInfo(
        model_name=str(md["model_name"]),
        model_version=str(md["checkpoint_sha256"])[:12],
        task=str(md["task"]),
        status=str(md["status"]),
        dataset_id=str(md["dataset_id"]),
        checkpoint_sha256=str(md["checkpoint_sha256"]),
    )


class ClassifierPredictor:
    def __init__(self, loaded: LoadedModel) -> None:
        if loaded.task != "classification":
            raise ValueError("ClassifierPredictor needs a classification model")
        self.loaded = loaded
        self.info = model_info(loaded)
        self.class_names: list[str] = list(loaded.metadata["class_names"])
        self.size = int(loaded.metadata["image_size"])
        self.channels = int(loaded.metadata["channels"])

    def explain(self, image: Image.Image, class_index: int | None = None) -> tuple[np.ndarray, int]:
        """Grad-CAM heatmap [size, size] in [0, 1] for the predicted (or given) class."""
        from forgevision_ml.explain.gradcam import find_target_layer, grad_cam

        layer = find_target_layer(self.loaded.model)  # raises ExplanationUnavailable for e.g. a ViT
        tensor = preprocess(image, self.size, self.channels).unsqueeze(0)
        return grad_cam(self.loaded.model, tensor, layer, class_index=class_index)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        tensor = preprocess(image, self.size, self.channels).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.loaded.model(tensor), dim=1)[0].numpy()
        best = int(np.argmax(probs))
        return {
            "predicted_class": self.class_names[best],
            "confidence": float(probs[best]),
            "probabilities": {name: float(p) for name, p in zip(self.class_names, probs)},
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "model": self.info.__dict__,
        }


class AnomalyPredictor:
    def __init__(self, loaded: LoadedModel) -> None:
        if loaded.task != "anomaly_detection":
            raise ValueError("AnomalyPredictor needs an anomaly_detection model")
        self.loaded = loaded
        self.info = model_info(loaded)
        self.size = int(loaded.metadata["image_size"])
        self.channels = int(loaded.metadata["channels"])
        self.threshold = float(loaded.metadata["extra"]["threshold"])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        mode = "L" if self.channels == 1 else "RGB"
        tensor = torch.from_numpy(to_tensor_array(load_image(image, mode=mode), self.size)).unsqueeze(0)
        scores, maps = score_batch(self.loaded.model, tensor)
        score = float(scores[0])
        heat = maps[0]
        peak = float(heat.max())
        normalised = (heat / peak) if peak > 0 else heat
        return {
            "anomaly_score": score,
            "threshold": self.threshold,
            "is_anomalous": bool(score > self.threshold),
            "heatmap": normalised.astype(np.float32),
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "model": self.info.__dict__,
        }


def open_predictor(model_dir: Path) -> Any:
    from forgevision_ml.inference.detection import DetectionPredictor
    from forgevision_ml.inference.segmentation import SegmentationPredictor

    loaded = load_model_dir(model_dir)
    if loaded.task == "classification":
        return ClassifierPredictor(loaded)
    if loaded.task == "anomaly_detection":
        return AnomalyPredictor(loaded)
    if loaded.task == "detection":
        return DetectionPredictor(loaded)
    if loaded.task == "segmentation":
        return SegmentationPredictor(loaded)
    raise ValueError(f"no predictor for task '{loaded.task}'")
