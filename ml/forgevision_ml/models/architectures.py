"""Model architectures: a small CNN, a ResNet-18 classifier and a convolutional autoencoder."""

from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    """Three convolutional blocks followed by a linear classifier.

    The final convolutional block is exposed as ``target_layer`` so Grad-CAM can
    attach to it.
    """

    def __init__(self, num_classes: int, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 16),
            _conv_block(16, 32),
            _conv_block(32, 64),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, num_classes)

    @property
    def target_layer(self) -> nn.Module:
        return self.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def build_resnet18(num_classes: int, pretrained: bool = False) -> nn.Module:
    """ResNet-18 with a new classification head.

    ``pretrained=True`` downloads ImageNet weights from torchvision. That download
    is not performed by this repository's tests or smoke runs.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


class ConvAutoencoder(nn.Module):
    """Encoder-decoder trained only on defect-free images.

    Images with defects reconstruct poorly, so reconstruction error is the anomaly signal.
    Input and output are single- or three-channel images scaled to [0, 1].
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, latent_channels, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, in_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


VIT_ARCHITECTURE = "vit_small"


def build_vit_small(num_classes: int, image_size: int, patch_size: int = 8) -> nn.Module:
    """A deliberately small Vision Transformer trained from scratch (no pretrained weights).

    Two encoder layers, two heads and a 64-dimensional embedding keep it trainable on a CPU. It is a
    comparison baseline for the same protocol as the CNNs, not a stand-in for a pretrained ViT-B/16.
    ``image_size`` must be divisible by ``patch_size``.
    """
    from torchvision.models import VisionTransformer

    if image_size % patch_size != 0:
        raise ValueError("image_size must be divisible by patch_size")
    return VisionTransformer(
        image_size=image_size,
        patch_size=patch_size,
        num_layers=2,
        num_heads=2,
        hidden_dim=64,
        mlp_dim=128,
        num_classes=num_classes,
    )
