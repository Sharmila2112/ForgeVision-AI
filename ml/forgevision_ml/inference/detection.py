"""Detection inference: bounding boxes in the original image's pixel coordinates.

The image is resized to the model's input size, run through the detector, and the boxes are mapped back.
Detections below the score threshold are removed. Nothing is inferred beyond what the detector outputs.
"""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from forgevision_ml.inference.loader import LoadedModel


class DetectionPredictor:
    def __init__(self, loaded: LoadedModel) -> None:
        if loaded.task != "detection":
            raise ValueError("DetectionPredictor needs a detection model")
        self.loaded = loaded
        self.class_names: list[str] = list(loaded.metadata["class_names"])
        self.size = int(loaded.metadata["image_size"])
        self.threshold = float(loaded.metadata["extra"]["score_threshold"])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import torch
        import numpy as np

        started = time.perf_counter()
        width, height = image.size
        rgb = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            result = self.loaded.model([tensor])[0]
        sx, sy = width / self.size, height / self.size
        detections = []
        for box, label, score in zip(result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()):
            if score < self.threshold:
                continue
            idx = int(label) - 1
            if not 0 <= idx < len(self.class_names):
                continue
            detections.append(
                {
                    "label": self.class_names[idx],
                    "score": float(score),
                    "box": [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy],
                }
            )
        return {
            "detections": detections,
            "image_width": width,
            "image_height": height,
            "score_threshold": self.threshold,
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "model": {
                "model_name": str(self.loaded.metadata["model_name"]),
                "model_version": str(self.loaded.metadata["checkpoint_sha256"])[:12],
                "task": "detection",
                "status": str(self.loaded.metadata["status"]),
                "dataset_id": str(self.loaded.metadata["dataset_id"]),
                "checkpoint_sha256": str(self.loaded.metadata["checkpoint_sha256"]),
            },
        }
