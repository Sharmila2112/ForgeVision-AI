"""Classifier and anomaly options used by the real-data notebooks: device, early stopping, class weighting,
augmentation. Tiny synthetic data on CPU; checks behaviour and metadata, not accuracy."""

from __future__ import annotations

from PIL import Image

from forgevision_ml.data.synthetic import generate_anomaly_smoke, generate_classification_smoke
from forgevision_ml.inference.predictors import open_predictor
from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder
from forgevision_ml.training.classifier import ClassifierTrainConfig, train_classifier


def test_classifier_with_real_data_options(tmp_path):
    manifest = generate_classification_smoke(tmp_path / "cls", seed=0, per_class_train=8, per_class_test=3, size=32)
    meta = train_classifier(
        ClassifierTrainConfig(
            manifest_path=manifest,
            output_dir=tmp_path / "cls-model",
            model_name="cls-options",
            architecture="small_cnn",
            image_size=32,
            epochs=5,
            batch_size=8,
            device="auto",
            patience=1,
            class_weighting="balanced",
            augment=True,
        )
    )
    cfg = meta.training_config
    assert cfg["class_weighting"] == "balanced" and len(cfg["class_weights"]) == len(meta.class_names)
    assert 1 <= meta.extra["best_epoch"] <= len(meta.training_history) <= 5
    assert "val_balanced_accuracy" in meta.training_history[0]
    result = open_predictor(tmp_path / "cls-model").predict(Image.new("RGB", (40, 30), (128, 128, 128)))
    assert result["predicted_class"] in meta.class_names


def test_autoencoder_with_early_stopping(tmp_path):
    manifest = generate_anomaly_smoke(tmp_path / "ano", seed=0, n_train=20, n_test_good=4, n_test_defect=4, size=32)
    meta = train_autoencoder(
        AutoencoderTrainConfig(
            manifest_path=manifest,
            output_dir=tmp_path / "ano-model",
            model_name="ano-options",
            image_size=32,
            epochs=4,
            batch_size=8,
            device="auto",
            patience=1,
            extra={"notebook": "test"},
        )
    )
    assert "val_normal_mse" in meta.training_history[0]
    assert meta.training_config["notebook"] == "test"
    assert meta.metrics["test"]["num_test_images"] == 8
    result = open_predictor(tmp_path / "ano-model").predict(Image.new("RGB", (40, 30), (128, 128, 128)))
    assert isinstance(result["is_anomalous"], bool)
