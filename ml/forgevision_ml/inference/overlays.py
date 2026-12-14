"""Drawing overlays for detections and masks. Used by the API to save inspection artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_PALETTE = ((56, 189, 248), (250, 204, 21), (244, 114, 182), (74, 222, 128), (251, 146, 60))


def draw_detections(image: Image.Image, detections: list[dict[str, Any]], path: Path) -> None:
    """Outline each detection in its class colour, labelled with class and score (score as the model reports it)."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    classes: dict[str, int] = {}
    for det in detections:
        colour = _PALETTE[classes.setdefault(det["label"], len(classes)) % len(_PALETTE)]
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=2)
        draw.text((x1 + 2, max(0, y1 - 11)), f"{det['label']} {det['score']:.2f}", fill=colour)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def draw_mask(image: Image.Image, mask: np.ndarray, path: Path) -> None:
    """Tint the masked pixels red over the image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = (mask.astype(np.float32) * 0.5)[:, :, None]
    red = np.zeros_like(rgb)
    red[:, :, 0] = 255.0
    blended = rgb * (1.0 - alpha) + red * alpha
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB").save(path)
