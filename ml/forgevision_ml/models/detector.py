"""Object detector: torchvision Faster R-CNN with a MobileNetV3-Large FPN backbone (BSD-3-Clause).

By default no pretrained weights are loaded: torchvision would download them, and this repository does not
download weights in tests or smoke runs. ``pretrained_backbone=True`` is an explicit opt-in for real-data runs.
"""

from __future__ import annotations

from typing import Any

ARCHITECTURE = "fasterrcnn_mobilenet_v3_fpn"


def build_detector(num_classes: int, image_size: int, pretrained_backbone: bool = False) -> Any:
    """Detector for ``num_classes`` foreground classes. torchvision reserves label 0 for background."""
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

    weights_backbone = MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
    return fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=weights_backbone,
        num_classes=num_classes + 1,
        min_size=image_size,
        max_size=image_size,
    )
