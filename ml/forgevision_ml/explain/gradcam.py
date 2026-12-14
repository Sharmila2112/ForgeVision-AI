"""Grad-CAM for convolutional classifiers.

Grad-CAM weights the target layer's activations by the gradient of the chosen
class score, then keeps only positive evidence. The result is normalised to
[0, 1] and resized to the input resolution. It explains where the model looked;
it is not a measurement of a defect's size or position.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class ExplanationUnavailable(ValueError):
    """The model has no convolutional feature map that Grad-CAM can use (e.g. a Vision Transformer)."""


def find_target_layer(model: Any) -> Any:
    """The layer Grad-CAM should read for each supported architecture.

    - the project's SmallCNN exposes ``target_layer`` (its last convolutional block);
    - torchvision ResNets: ``layer4``, the last convolutional stage (the usual Grad-CAM choice);
    - anything else, including the Vision Transformer, raises ExplanationUnavailable rather than
      silently explaining the wrong layer (a ViT's patch embedding is not a class-specific feature map).
    """
    layer = getattr(model, "target_layer", None)
    if layer is not None:
        return layer
    layer = getattr(model, "layer4", None)
    if layer is not None:
        return layer
    raise ExplanationUnavailable(f"Grad-CAM is not available for {type(model).__name__}")


def grad_cam(model: Any, image: Any, target_layer: Any, class_index: int | None = None) -> tuple[np.ndarray, int]:
    """Return (heatmap[H,W] in [0,1], class_index used). ``image`` is a (1,C,H,W) tensor."""
    import torch
    import torch.nn.functional as F

    if image.dim() != 4 or image.shape[0] != 1:
        raise ValueError("grad_cam expects a single image with shape (1, C, H, W)")

    activations: dict[str, Any] = {}
    gradients: dict[str, Any] = {}

    def forward_hook(_module: Any, _inputs: Any, output: Any) -> None:
        activations["value"] = output

    def backward_hook(_module: Any, _grad_in: Any, grad_out: Any) -> None:
        gradients["value"] = grad_out[0]

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(image.requires_grad_(False))
        index = int(logits.argmax(dim=1).item()) if class_index is None else int(class_index)
        logits[0, index].backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    act = activations["value"].detach()
    grad = gradients["value"].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    peak = cam.max()
    if float(peak) > 0:
        cam = cam / peak
    return cam.cpu().numpy().astype(np.float32), index
