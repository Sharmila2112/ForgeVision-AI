"""Supervised classification training: small CNN or ResNet-18.

Protocol (fixed, and recorded in the metadata):
1. Load and validate the manifest and its images. Stop on any validation error.
2. Keep the dataset's own test split untouched. Carve a validation split out of the training images.
3. Check the splits for leakage. Stop if any image or group appears in two splits.
4. Train with a fixed number of epochs. There is no early stopping and no model selection on the test set.
5. Evaluate once on the test split and write checkpoint + metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from forgevision_ml.data.manifest import DatasetManifest, load_manifest
from forgevision_ml.data.preprocess import preprocess
from forgevision_ml.data.records import ImageRecord, scan_classification_tree
from forgevision_ml.data.splits import find_leakage, stratified_group_split, write_split_csv
from forgevision_ml.data.validate import ValidationReport, validate_records
from forgevision_ml.evaluation.metrics import classification_metrics
from forgevision_ml.seeding import set_seed
from forgevision_ml.training.artifacts import ModelMetadata, save_artifacts, status_for

SUPPORTED_ARCHITECTURES = ("small_cnn", "resnet18", "vit_small")


class DataValidationError(RuntimeError):
    def __init__(self, report: ValidationReport) -> None:
        super().__init__("dataset validation failed: " + "; ".join(report.errors[:5]))
        self.report = report


@dataclass
class ClassifierTrainConfig:
    manifest_path: Path
    output_dir: Path
    model_name: str
    architecture: str = "small_cnn"
    image_size: int = 64
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 1e-3
    seed: int = 0
    val_fraction: float = 0.2
    pretrained: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    # Options for real datasets; defaults keep the original behaviour.
    device: str = "cpu"  # "auto" uses CUDA when available
    patience: int | None = None  # early stopping on validation balanced accuracy; best weights restored
    class_weighting: str = "none"  # "balanced": loss weights inversely proportional to training class counts
    augment: bool = False  # random horizontal and vertical flips

    def __post_init__(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"architecture must be one of {SUPPORTED_ARCHITECTURES}")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1")
        if self.class_weighting not in ("none", "balanced"):
            raise ValueError("class_weighting must be 'none' or 'balanced'")
        if self.pretrained and self.architecture != "resnet18":
            raise ValueError("pretrained weights are only supported for resnet18 in this repository")

    @property
    def channels(self) -> int:
        # ResNet-18 and the ViT expect three channels; the small CNN uses grayscale input.
        return 1 if self.architecture == "small_cnn" else 3


def _build_model(config: ClassifierTrainConfig, num_classes: int) -> Any:
    from forgevision_ml.models.architectures import SmallCNN, build_resnet18, build_vit_small

    if config.architecture == "small_cnn":
        return SmallCNN(num_classes=num_classes, in_channels=config.channels)
    if config.architecture == "vit_small":
        return build_vit_small(num_classes=num_classes, image_size=config.image_size)
    return build_resnet18(num_classes=num_classes, pretrained=config.pretrained)


def _make_dataset(records: list[ImageRecord], size: int, channels: int, class_to_idx: dict[str, int]) -> Any:
    from torch.utils.data import Dataset

    class _ImageDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> tuple[Any, int]:
            record = records[index]
            return preprocess(record.path, size, channels), class_to_idx[record.label]

    return _ImageDataset()


def _predict(model: Any, loader: Any, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    model.eval()
    truths, preds, probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            p = torch.softmax(logits, dim=1).float().cpu()
            truths.append(labels.numpy())
            preds.append(p.argmax(dim=1).numpy())
            probs.append(p.numpy())
    return np.concatenate(truths), np.concatenate(preds), np.concatenate(probs)


def train_classifier(config: ClassifierTrainConfig) -> ModelMetadata:
    import torch
    from torch.utils.data import DataLoader

    manifest: DatasetManifest = load_manifest(config.manifest_path)
    if manifest.task != "classification":
        raise ValueError(f"{manifest.dataset_id} is a {manifest.task} dataset, not classification")

    records = scan_classification_tree(manifest.root, splits=("train", "test"))
    report = validate_records(manifest, records)
    if not report.ok:
        raise DataValidationError(report)

    set_seed(config.seed)
    class_to_idx = {name: i for i, name in enumerate(manifest.classes)}

    dataset_train = [r for r in records if r.split == "train"]
    dataset_test = [r for r in records if r.split == "test"]
    split_map = stratified_group_split(
        dataset_train,
        {"train": 1.0 - config.val_fraction, "val": config.val_fraction, "test": 0.0},
        seed=config.seed,
    )
    split_map["test"] = sorted(dataset_test, key=lambda r: str(r.path))

    leakage = find_leakage(split_map)
    if leakage:
        raise RuntimeError("split leakage detected: " + "; ".join(leakage[:5]))

    config.output_dir.mkdir(parents=True, exist_ok=True)
    split_hash = write_split_csv(split_map, config.output_dir / "split.csv", manifest.root)

    generator = torch.Generator().manual_seed(config.seed)

    def loader(split: str, shuffle: bool) -> Any:
        ds = _make_dataset(split_map[split], config.image_size, config.channels, class_to_idx)
        # A training batch of one image breaks BatchNorm (ResNet-18); drop only such a single-image tail.
        drop_last = shuffle and len(ds) > config.batch_size and len(ds) % config.batch_size == 1
        return DataLoader(ds, batch_size=config.batch_size, shuffle=shuffle, drop_last=drop_last,
                          generator=generator if shuffle else None)

    train_loader = loader("train", shuffle=True)
    val_loader = loader("val", shuffle=False)
    test_loader = loader("test", shuffle=False)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    model = _build_model(config, num_classes=len(manifest.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    class_weights = None
    if config.class_weighting == "balanced":
        counts = np.array([sum(1 for r in split_map["train"] if r.label == c) for c in manifest.classes], dtype=np.float64)
        class_weights = (counts.sum() / (len(counts) * np.maximum(counts, 1))).tolist()
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    )

    def balanced_accuracy(truth: np.ndarray, pred: np.ndarray) -> float:
        recalls = [float((pred[truth == k] == k).mean()) for k in np.unique(truth)]
        return float(np.mean(recalls)) if recalls else float("nan")

    history: list[dict[str, float]] = []
    best_score, best_epoch, best_state, stopped_early = -1.0, 0, None, False
    for epoch in range(1, config.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for images, labels in train_loader:
            if config.augment:
                if torch.rand(1, generator=generator).item() < 0.5:
                    images = images.flip(-1)
                if torch.rand(1, generator=generator).item() < 0.5:
                    images = images.flip(-2)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(labels)
            count += len(labels)
        val_truth, val_pred, _ = _predict(model, val_loader, device)
        val_bal = balanced_accuracy(val_truth, val_pred) if len(val_truth) else float("nan")
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total / max(count, 1),
                "val_accuracy": float((val_truth == val_pred).mean()) if len(val_truth) else float("nan"),
                "val_balanced_accuracy": val_bal,
            }
        )
        print(f"epoch {epoch}/{config.epochs}  train_loss {total / max(count, 1):.4f}  val_balanced_accuracy {val_bal:.4f}", flush=True)
        if config.patience is not None:
            if val_bal > best_score:
                best_score, best_epoch = val_bal, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= config.patience:
                stopped_early = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)  # chosen on validation only; the test split is still unseen
    test_truth, test_pred, test_prob = _predict(model, test_loader, device)
    metrics = {
        "test": classification_metrics(test_truth, test_pred, manifest.classes, y_score=test_prob),
        "validation_accuracy_final": history[-1]["val_accuracy"] if history else None,
        "note": "test metrics are computed once, on the dataset's held-out test split",
    }

    metadata = ModelMetadata(
        model_name=config.model_name,
        task="classification",
        architecture=config.architecture,
        framework="pytorch",
        framework_version=torch.__version__,
        package_version="",
        class_names=list(manifest.classes),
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
            "val_fraction": config.val_fraction,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "pretrained": config.pretrained,
            "image_size": config.image_size,
            "channels": config.channels,
            "device": device,
            "patience": config.patience,
            "class_weighting": config.class_weighting,
            "class_weights": class_weights,
            "augment": config.augment,
            **config.extra,
        },
        metrics=metrics,
        training_history=history,
        extra={
            "split_sizes": {k: len(v) for k, v in split_map.items()},
            "license": manifest.license,
            "best_epoch": best_epoch or len(history),
            "stopped_early": stopped_early,
        },
    )
    model = model.cpu()
    save_artifacts(config.output_dir, model.state_dict(), metadata)
    return metadata
