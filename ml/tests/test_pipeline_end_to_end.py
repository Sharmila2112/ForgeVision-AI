"""End-to-end pipeline tests on tiny synthetic data.

These prove that training, artifact integrity, loading and inference work together.
They do not measure model quality: the data is generated and the runs are tiny.
"""

from pathlib import Path

import pytest
from PIL import Image

from forgevision_ml.data.manifest import load_manifest
from forgevision_ml.data.synthetic import generate_anomaly_smoke, generate_classification_smoke
from forgevision_ml.explain.gradcam import grad_cam
from forgevision_ml.inference.loader import ModelLoadError, load_model_dir
from forgevision_ml.inference.predictors import AnomalyPredictor, ClassifierPredictor, open_predictor
from forgevision_ml.training.anomaly import AutoencoderTrainConfig, train_autoencoder
from forgevision_ml.training.artifacts import METADATA_NAME, STATUS_SYNTHETIC, load_metadata
from forgevision_ml.training.classifier import ClassifierTrainConfig, DataValidationError, train_classifier


@pytest.fixture(scope="module")
def classification_run(tmp_path_factory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("cls")
    manifest = generate_classification_smoke(base / "data", seed=0, per_class_train=8, per_class_test=3, size=32)
    out = base / "model"
    train_classifier(
        ClassifierTrainConfig(manifest_path=manifest, output_dir=out, model_name="test-cnn", epochs=1, image_size=32)
    )
    return manifest, out


@pytest.fixture(scope="module")
def anomaly_run(tmp_path_factory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("ano")
    manifest = generate_anomaly_smoke(base / "data", seed=0, n_train=12, n_test_good=4, n_test_defect=4, size=32)
    out = base / "model"
    train_autoencoder(
        AutoencoderTrainConfig(manifest_path=manifest, output_dir=out, model_name="test-ae", epochs=1, image_size=32)
    )
    return manifest, out


def test_synthetic_manifests_are_labelled_as_synthetic(classification_run, anomaly_run) -> None:
    for manifest_path in (classification_run[0], anomaly_run[0]):
        manifest = load_manifest(manifest_path)
        assert manifest.synthetic is True
        assert "synthetic" in manifest.license


def test_classifier_metadata_records_provenance(classification_run) -> None:
    _, out = classification_run
    metadata = load_metadata(out)

    assert metadata["status"] == STATUS_SYNTHETIC
    assert metadata["seed"] == 0
    assert metadata["dataset_manifest_sha256"]
    assert metadata["split_csv_sha256"]
    assert metadata["checkpoint_sha256"]
    assert metadata["metrics"]["test"]["num_samples"] == 9  # 3 per class x 3 classes
    assert (out / "split.csv").is_file()


def test_classifier_metrics_are_measured_not_hardcoded(classification_run) -> None:
    _, out = classification_run
    test = load_metadata(out)["metrics"]["test"]

    assert 0.0 <= test["accuracy"] <= 1.0
    assert len(test["confusion_matrix"]) == 3
    assert sum(sum(row) for row in test["confusion_matrix"]) == test["num_samples"]


def test_classifier_predictor_returns_probabilities_that_sum_to_one(classification_run) -> None:
    _, out = classification_run
    predictor = open_predictor(out)
    assert isinstance(predictor, ClassifierPredictor)

    result = predictor.predict(Image.new("L", (48, 48), color=90))

    assert result["predicted_class"] in predictor.class_names
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert result["confidence"] == pytest.approx(max(result["probabilities"].values()))


def test_tampered_checkpoint_is_refused(tmp_path: Path, classification_run) -> None:
    _, source = classification_run
    copy = tmp_path / "tampered"
    copy.mkdir()
    (copy / METADATA_NAME).write_bytes((source / METADATA_NAME).read_bytes())
    (copy / "model.pt").write_bytes((source / "model.pt").read_bytes() + b"\x00tamper")

    with pytest.raises(ModelLoadError, match="integrity"):
        load_model_dir(copy)


def test_incomplete_model_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="incomplete"):
        load_model_dir(tmp_path)


def test_grad_cam_works_on_loaded_classifier(classification_run) -> None:
    import torch

    _, out = classification_run
    loaded = load_model_dir(out)
    heat, _ = grad_cam(loaded.model, torch.rand(1, 1, 32, 32), loaded.model.target_layer)

    assert heat.shape == (32, 32)


def test_autoencoder_training_writes_calibrated_threshold(anomaly_run) -> None:
    _, out = anomaly_run
    metadata = load_metadata(out)

    threshold = metadata["extra"]["threshold"]
    assert threshold > 0
    assert metadata["metrics"]["calibration"]["threshold_quantile"] == pytest.approx(0.99)
    assert metadata["metrics"]["test"]["threshold"] == pytest.approx(threshold)


def test_anomaly_predictor_scores_and_heatmap(anomaly_run) -> None:
    _, out = anomaly_run
    predictor = open_predictor(out)
    assert isinstance(predictor, AnomalyPredictor)

    result = predictor.predict(Image.new("L", (48, 48), color=128))

    assert result["anomaly_score"] >= 0.0
    assert result["heatmap"].shape == (32, 32)
    assert float(result["heatmap"].max()) <= 1.0
    assert result["is_anomalous"] == (result["anomaly_score"] > result["threshold"])


def test_validation_failure_stops_training(tmp_path: Path) -> None:
    manifest = generate_classification_smoke(tmp_path / "data", seed=1, per_class_train=4, per_class_test=2, size=16)
    broken = tmp_path / "data" / "train" / "scratch" / "0000.png"
    broken.write_bytes(b"corrupted")

    with pytest.raises(DataValidationError):
        train_classifier(
            ClassifierTrainConfig(manifest_path=manifest, output_dir=tmp_path / "out", model_name="x", epochs=1, image_size=16)
        )
