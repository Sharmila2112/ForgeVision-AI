"""MLflow tracking is a no-op unless configured; the ViT baseline builds and runs a forward pass."""

import os

import torch

from forgevision_ml.models.architectures import build_vit_small
from forgevision_ml.tracking import TRACKING_ENV, log_training_run


def test_tracking_is_a_noop_without_uri(tmp_path, monkeypatch):
    monkeypatch.delenv(TRACKING_ENV, raising=False)
    assert log_training_run(tmp_path) is None


def test_tracking_is_a_noop_when_mlflow_is_missing(tmp_path, monkeypatch):
    # The URI is set but mlflow is not importable in this environment: skip with None, do not crash.
    monkeypatch.setenv(TRACKING_ENV, "file:///tmp/fv-mlruns-test")
    import importlib.util

    if importlib.util.find_spec("mlflow") is not None:
        return  # mlflow is installed here; the path is covered by the integration run instead
    assert log_training_run(tmp_path) is None


def test_vit_small_forward_pass_shape():
    model = build_vit_small(num_classes=3, image_size=64, patch_size=8)
    out = model(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 3)


def test_vit_rejects_image_size_not_divisible_by_patch():
    import pytest

    with pytest.raises(ValueError):
        build_vit_small(num_classes=2, image_size=60, patch_size=8)
