"""Autoencoder anomaly scoring shared by training (threshold calibration, evaluation) and serving.

Score definition (fixed, documented):
- Per-pixel error map = mean over channels of squared reconstruction error.
- Image score = mean of the error map.
- Decision: score > threshold, where the threshold is the ``threshold_quantile``
  of scores on held-out defect-free images, calibrated at training time.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def score_batch(model: Any, images: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (image_scores[N], error_maps[N,H,W]) for a batch of CHW tensors in [0, 1]."""
    import torch

    model.eval()
    with torch.no_grad():
        reconstruction = model(images)
        squared_error = (images - reconstruction) ** 2
    maps = squared_error.mean(dim=1).float().cpu().numpy()
    scores = maps.reshape(maps.shape[0], -1).mean(axis=1)
    return scores, maps


def calibrate_threshold(normal_scores: np.ndarray, quantile: float) -> float:
    """Threshold from defect-free scores only. Requires at least one score and 0 < quantile < 1."""
    if normal_scores.size == 0:
        raise ValueError("cannot calibrate a threshold without defect-free validation images")
    if not 0.0 < quantile < 1.0:
        raise ValueError("threshold quantile must be between 0 and 1")
    return float(np.quantile(normal_scores, quantile))
