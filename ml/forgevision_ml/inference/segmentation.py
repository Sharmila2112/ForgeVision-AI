"""Segmentation inference: a binary mask in the original image's size, plus measured mask statistics."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from forgevision_ml.inference.loader import LoadedModel


class SegmentationPredictor:
    def __init__(self, loaded: LoadedModel) -> None:
        if loaded.task != "segmentation":
            raise ValueError("SegmentationPredictor needs a segmentation model")
        self.loaded = loaded
        self.size = int(loaded.metadata["image_size"])
        self.threshold = float(loaded.metadata["extra"]["mask_threshold"])
        # Rectangular models (e.g. KolektorSDD2) record their input height; older models are square.
        self.height = int(loaded.metadata["extra"].get("input_height") or self.size)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        width, height = image.size
        rgb = image.convert("RGB").resize((self.size, self.height), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None]
        with torch.no_grad():
            prob = torch.sigmoid(self.loaded.model(x))[0, 0].numpy()
        prob_full = np.asarray(Image.fromarray(prob.astype(np.float32), mode="F").resize((width, height), Image.Resampling.BILINEAR))
        mask = prob_full >= self.threshold
        return {
            "mask": mask,
            "probability": prob_full.astype(np.float32),
            "defect_pixel_fraction": float(mask.mean()),
            "max_defect_probability": float(prob.max()),
            "defect_pixel_count": int(mask.sum()),
            "image_width": width,
            "image_height": height,
            "mask_threshold": self.threshold,
            "inference_ms": (time.perf_counter() - started) * 1000.0,
            "model": {
                "model_name": str(self.loaded.metadata["model_name"]),
                "model_version": str(self.loaded.metadata["checkpoint_sha256"])[:12],
                "task": "segmentation",
                "status": str(self.loaded.metadata["status"]),
                "dataset_id": str(self.loaded.metadata["dataset_id"]),
                "checkpoint_sha256": str(self.loaded.metadata["checkpoint_sha256"]),
            },
        }
