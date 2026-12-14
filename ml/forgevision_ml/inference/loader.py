"""Load a trained model directory: verify the checkpoint hash, rebuild the architecture, load weights.

A model is only loaded if its checkpoint still matches the SHA-256 recorded at
training time. A modified or truncated file is refused rather than served.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forgevision_ml.training.artifacts import CHECKPOINT_NAME, METADATA_NAME, load_metadata, verify_checkpoint


class ModelLoadError(RuntimeError):
    """The model directory is missing files, is incomplete, or fails its integrity check."""


@dataclass
class LoadedModel:
    model_dir: Path
    metadata: dict[str, Any]
    model: Any  # torch.nn.Module in eval mode

    @property
    def task(self) -> str:
        return str(self.metadata["task"])

    @property
    def model_name(self) -> str:
        return str(self.metadata["model_name"])

    @property
    def status(self) -> str:
        return str(self.metadata["status"])


def model_dir_is_complete(model_dir: Path) -> bool:
    return (model_dir / CHECKPOINT_NAME).is_file() and (model_dir / METADATA_NAME).is_file()


def load_model_dir(model_dir: Path) -> LoadedModel:
    import torch

    from forgevision_ml.models.architectures import ConvAutoencoder, SmallCNN, build_resnet18, build_vit_small
    from forgevision_ml.models.detector import build_detector
    from forgevision_ml.models.unet import UNet

    if not model_dir_is_complete(model_dir):
        raise ModelLoadError(f"model directory incomplete: {model_dir}")

    metadata = load_metadata(model_dir)
    if not verify_checkpoint(model_dir, metadata.get("checkpoint_sha256", "")):
        raise ModelLoadError(f"checkpoint integrity check failed: {model_dir}")

    architecture = metadata["architecture"]
    channels = int(metadata["channels"])
    num_classes = len(metadata["class_names"])
    if architecture == "small_cnn":
        model: Any = SmallCNN(num_classes=num_classes, in_channels=channels)
    elif architecture == "resnet18":
        model = build_resnet18(num_classes=num_classes, pretrained=False)
    elif architecture == "vit_small":
        model = build_vit_small(num_classes=num_classes, image_size=int(metadata["image_size"]))
    elif architecture == "conv_autoencoder":
        model = ConvAutoencoder(in_channels=channels)
    elif architecture == "fasterrcnn_mobilenet_v3_fpn":
        model = build_detector(num_classes=num_classes, image_size=int(metadata["image_size"]))
    elif architecture == "unet":
        model = UNet(in_channels=channels, base=int(metadata["training_config"]["base_channels"]))
    else:
        raise ModelLoadError(f"unknown architecture '{architecture}' in {model_dir}")

    state = torch.load(model_dir / CHECKPOINT_NAME, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return LoadedModel(model_dir=model_dir, metadata=metadata, model=model)
