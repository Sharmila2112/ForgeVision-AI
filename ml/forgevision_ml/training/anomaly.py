"""Convolutional-autoencoder anomaly detection: training on defect-free images and evaluation.

Protocol:
1. Train only on defect-free ("good") training images. Defective images are never used for fitting.
2. Hold out part of the defect-free training images as calibration data. The decision
   threshold is the chosen quantile of their scores, so it never sees the test set.
3. Evaluate once on the dataset's test split:
   - image-level AUROC (defect vs. good),
   - pixel-level AUROC against ground-truth masks, when masks exist,
   - false-positive rate of the calibrated threshold on good test images,
   - detection rate of the threshold on defective test images.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from forgevision_ml.data.manifest import DatasetManifest, load_manifest
from forgevision_ml.data.preprocess import load_image, load_mask, to_tensor_array
from forgevision_ml.data.records import ImageRecord, scan_anomaly_tree
from forgevision_ml.data.splits import find_leakage, stratified_group_split, write_split_csv
from forgevision_ml.data.validate import validate_records
from forgevision_ml.evaluation.metrics import binary_auroc
from forgevision_ml.inference.anomaly import calibrate_threshold, score_batch
from forgevision_ml.seeding import set_seed
from forgevision_ml.training.artifacts import ModelMetadata, save_artifacts, status_for
from forgevision_ml.training.classifier import DataValidationError

ARCHITECTURE = "conv_autoencoder"


@dataclass
class AutoencoderTrainConfig:
    manifest_path: Path
    output_dir: Path
    model_name: str
    image_size: int = 64
    channels: int = 1
    epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 1e-3
    seed: int = 0
    calibration_fraction: float = 0.2
    threshold_quantile: float = 0.99
    # Options for real datasets; defaults keep the original behaviour.
    device: str = "cpu"  # "auto" uses CUDA when available
    patience: int | None = None  # early stopping on reconstruction loss of held-out NORMAL images
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 or 3")
        if not 0.0 < self.calibration_fraction < 1.0:
            raise ValueError("calibration_fraction must be between 0 and 1")


def _tensor(records: list[ImageRecord], size: int, channels: int) -> Any:
    import torch

    mode = "L" if channels == 1 else "RGB"
    array = np.stack([to_tensor_array(load_image(r.path, mode=mode), size) for r in records])
    return torch.from_numpy(array)


def _score_chunked(model: Any, records: list[ImageRecord], size: int, channels: int, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """score_batch in chunks of 64, so a large test split never runs as one batch."""
    scores, maps = [], []
    for start in range(0, len(records), 64):
        images = _tensor(records[start : start + 64], size, channels).to(device)
        s, m = score_batch(model, images)
        scores.append(s)
        maps.append(m)
    return np.concatenate(scores), np.concatenate(maps)


def _evaluate(
    model: Any,
    manifest: DatasetManifest,
    test_records: list[ImageRecord],
    threshold: float,
    size: int,
    channels: int,
    device: str = "cpu",
) -> dict[str, Any]:
    if not test_records:
        return {"note": "no test records"}
    scores, maps = _score_chunked(model, test_records, size, channels, device)
    is_defect = np.array([r.label != "good" for r in test_records], dtype=int)

    image_auroc, image_note = binary_auroc(is_defect, scores)

    pixel_truth = []
    for record in test_records:
        if record.label == "good":
            pixel_truth.append(np.zeros((size, size), dtype=bool))
        elif record.mask is not None:
            pixel_truth.append(load_mask(record.mask, size))
        else:
            pixel_truth.append(None)
    pixel_ready = all(mask is not None for mask in pixel_truth)
    pixel_auroc, pixel_note = (None, "ground-truth masks not available for every defective test image")
    if pixel_ready:
        flat_truth = np.concatenate([m.reshape(-1) for m in pixel_truth]).astype(int)
        flat_scores = maps.reshape(-1)
        pixel_auroc, pixel_note = binary_auroc(flat_truth, flat_scores)

    good_mask = is_defect == 0
    defect_mask = is_defect == 1
    fpr = float((scores[good_mask] > threshold).mean()) if good_mask.any() else None
    detection_rate = float((scores[defect_mask] > threshold).mean()) if defect_mask.any() else None

    return {
        "num_test_images": len(test_records),
        "num_defect_test_images": int(defect_mask.sum()),
        "num_good_test_images": int(good_mask.sum()),
        "image_auroc": image_auroc,
        "image_auroc_note": image_note,
        "pixel_auroc": pixel_auroc,
        "pixel_auroc_note": pixel_note,
        "threshold": threshold,
        "false_positive_rate_on_good": fpr,
        "detection_rate_on_defects": detection_rate,
        "dataset_id": manifest.dataset_id,
    }


def train_autoencoder(config: AutoencoderTrainConfig) -> ModelMetadata:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from forgevision_ml.models.architectures import ConvAutoencoder

    manifest = load_manifest(config.manifest_path)
    if manifest.task != "anomaly_detection":
        raise ValueError(f"{manifest.dataset_id} is a {manifest.task} dataset, not anomaly_detection")

    records = scan_anomaly_tree(manifest.root)
    report = validate_records(manifest, records)
    if not report.ok:
        raise DataValidationError(report)

    set_seed(config.seed)
    train_records = [r for r in records if r.split == "train" and r.label == "good"]
    test_records = [r for r in records if r.split == "test"]
    if not train_records:
        raise RuntimeError("no defect-free training images found")

    split_map = stratified_group_split(
        train_records,
        {"train": 1.0 - config.calibration_fraction, "val": config.calibration_fraction, "test": 0.0},
        seed=config.seed,
    )
    split_map["test"] = test_records
    leakage = find_leakage(split_map)
    if leakage:
        raise RuntimeError("split leakage detected: " + "; ".join(leakage[:5]))

    config.output_dir.mkdir(parents=True, exist_ok=True)
    split_hash = write_split_csv(split_map, config.output_dir / "split.csv", manifest.root)

    torch.manual_seed(config.seed)
    train_tensor = _tensor(split_map["train"], config.image_size, config.channels)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=config.batch_size, shuffle=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    model = ConvAutoencoder(in_channels=config.channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = torch.nn.MSELoss()

    history: list[dict[str, float]] = []
    best_loss, best_epoch, best_state, stopped_early = float("inf"), 0, None, False
    for epoch in range(1, config.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch)
            count += len(batch)
        entry = {"epoch": float(epoch), "train_loss": total / max(count, 1)}
        if config.patience is not None:
            # Held-out normal images only: no defective or test image influences training or model choice.
            val_scores, _ = _score_chunked(model, split_map["val"], config.image_size, config.channels, device)
            entry["val_normal_mse"] = float(val_scores.mean())
            if entry["val_normal_mse"] < best_loss:
                best_loss, best_epoch = entry["val_normal_mse"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(entry)
        print("  ".join(f"{k} {v:.5f}" if k != "epoch" else f"epoch {int(v)}/{config.epochs}" for k, v in entry.items()), flush=True)
        if config.patience is not None and epoch - best_epoch >= config.patience:
            stopped_early = True
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    calibration_scores, _ = _score_chunked(model, split_map["val"], config.image_size, config.channels, device)
    threshold = calibrate_threshold(calibration_scores, config.threshold_quantile)

    metrics = {
        "test": _evaluate(model, manifest, test_records, threshold, config.image_size, config.channels, device),
        "calibration": {
            "num_defect_free_images": int(calibration_scores.size),
            "score_mean": float(calibration_scores.mean()),
            "score_max": float(calibration_scores.max()),
            "threshold_quantile": config.threshold_quantile,
        },
        "note": "test metrics are computed once on the dataset's held-out test split",
    }

    metadata = ModelMetadata(
        model_name=config.model_name,
        task="anomaly_detection",
        architecture=ARCHITECTURE,
        framework="pytorch",
        framework_version=torch.__version__,
        package_version="",
        class_names=["good", "defect"],
        image_size=config.image_size,
        channels=config.channels,
        seed=config.seed,
        dataset_id=manifest.dataset_id,
        dataset_version=manifest.version,
        dataset_manifest_sha256=manifest.sha256,
        split_csv_sha256=split_hash,
        status=status_for(manifest.synthetic),
        training_config={
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "optimizer": "Adam",
            "loss": "MSELoss",
            "image_size": config.image_size,
            "channels": config.channels,
            "threshold_quantile": config.threshold_quantile,
            "patience": config.patience,
            "device": device,
            **config.extra,
        },
        metrics=metrics,
        training_history=history,
        extra={
            "threshold": threshold,
            "score_definition": "mean squared reconstruction error over the image",
            "split_sizes": {k: len(v) for k, v in split_map.items()},
            "license": manifest.license,
            "best_epoch": best_epoch or len(history),
            "stopped_early": stopped_early,
        },
    )
    model = model.cpu()
    save_artifacts(config.output_dir, model.state_dict(), metadata)
    return metadata

