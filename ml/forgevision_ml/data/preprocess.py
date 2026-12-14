"""Image preprocessing shared by training and inference.

Training and serving MUST use the same transform. Both import it from here, so a
change cannot silently make the two disagree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def load_image(path: Path | Image.Image, mode: str = "RGB") -> Image.Image:
    """Open an image and convert it to ``mode``. Accepts an already-open PIL image."""
    if isinstance(path, Image.Image):
        image = path
    else:
        image = Image.open(path)
    return image.convert(mode)


def to_tensor_array(image: Image.Image, size: int) -> np.ndarray:
    """Resize to ``size``x``size`` and return a float32 array in CHW order scaled to [0, 1]."""
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    if array.ndim == 2:  # grayscale
        array = array[:, :, None]
    return np.transpose(array, (2, 0, 1))


def preprocess(path_or_image: Path | Image.Image, size: int, channels: int) -> Any:
    """Return a (channels, size, size) float32 torch tensor for one image."""
    import torch

    mode = "L" if channels == 1 else "RGB"
    array = to_tensor_array(load_image(path_or_image, mode=mode), size)
    return torch.from_numpy(array)


def load_mask(path: Path, size: int) -> np.ndarray:
    """Load a ground-truth mask as a boolean array resized (nearest) to ``size``x``size``."""
    mask = Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(mask) > 127
