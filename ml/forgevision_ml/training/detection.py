"""Object-detection training and evaluation (Faster R-CNN, MobileNetV3-FPN).

Protocol (fixed and recorded in metadata):
1. Scan and validate every annotation and image. Stop on any error (including cross-split duplicates).
2. Carve a validation split from the training images. Validation mAP is logged per epoch for monitoring only.
3. Train for a fixed number of epochs. No early stopping and no model selection.
4. Evaluate once on the held-out test split and write checkpoint + metadata.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from forgevision_ml.data.detection import DetectionRecord, scan_voc_tree, validate_detection
from forgevision_ml.data.manifest import load_manifest
from forgevision_ml.evaluation.detection_metrics import Detection, detection_metrics
from forgevision_ml.models.detector import ARCHITECTURE, build_detector
from forgevision_ml.seeding import set_seed
from forgevision_ml.training.artifacts import ModelMetadata, save_artifacts, status_for
from forgevision_ml.training.classifier import DataValidationError


@dataclass
class DetectionTrainConfig:
    manifest_path: Path
    output_dir: Path
    model_name: str
    image_size: int = 128
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 0.01
    seed: int = 0
    val_fraction: float = 0.2
    score_threshold: float = 0.5
    pretrained_backbone: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image_size % 32 != 0:
            raise ValueError("image_size must be a multiple of 32 for the FPN backbone")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1")


def _to_tensor(record: DetectionRecord, size: int) -> tuple[Any, Any, Any]:
    import torch

    with Image.open(record.image_path) as opened:
        rgb = opened.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    image = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1)
    sx, sy = size / record.width, size / record.height
    boxes = torch.tensor(
        [[b.x1 * sx, b.y1 * sy, b.x2 * sx, b.y2 * sy] for b in record.boxes], dtype=torch.float32
    ).reshape(-1, 4)
    return image, boxes, record


def _targets(record: DetectionRecord, size: int, class_to_idx: dict[str, int]) -> dict[str, Any]:
    import torch

    _, boxes, _ = _to_tensor(record, size)
    labels = torch.tensor([class_to_idx[b.label] + 1 for b in record.boxes], dtype=torch.int64)
    return {"boxes": boxes, "labels": labels}


def predict_records(model: Any, records: list[DetectionRecord], size: int, class_names: list[str], threshold: float) -> list[Detection]:
    """Run the detector on records and return detections in original pixel coordinates."""
    import torch

    model.eval()
    out: list[Detection] = []
    with torch.no_grad():
        for start in range(0, len(records), 8):
            chunk = records[start : start + 8]
            images = [_to_tensor(r, size)[0] for r in chunk]
            results = model(images)
            for rec, res in zip(chunk, results):
                sx, sy = rec.width / size, rec.height / size
                image_id = f"{rec.split}/{rec.image_path.stem}"
                for box, label, score in zip(res["boxes"].tolist(), res["labels"].tolist(), res["scores"].tolist()):
                    if score < threshold:
                        continue
                    idx = int(label) - 1
                    if not 0 <= idx < len(class_names):
                        continue
                    out.append(Detection(image_id, class_names[idx], float(score), (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)))
    return out


def _ground_truth(records: list[DetectionRecord]) -> list[Detection]:
    return [
        Detection(f"{r.split}/{r.image_path.stem}", b.label, 1.0, (b.x1, b.y1, b.x2, b.y2))
        for r in records
        for b in r.boxes
    ]


def train_detector(config: DetectionTrainConfig) -> ModelMetadata:
    import torch
    from torch.utils.data import DataLoader

    started = time.perf_counter()
    manifest = load_manifest(config.manifest_path)
    if manifest.task != "detection":
        raise ValueError(f"{manifest.dataset_id} is a {manifest.task} dataset, not detection")

    records, problems = scan_voc_tree(manifest.root)
    report = validate_detection(records, manifest.classes, problems)
    if not report.ok:
        raise DataValidationError(report)  # type: ignore[arg-type]

    set_seed(config.seed)
    train_all = [r for r in records if r.split == "train"]
    test = [r for r in records if r.split == "test"]
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(train_all))
    n_val = max(1, int(round(len(train_all) * config.val_fraction)))
    val = [train_all[i] for i in order[:n_val]]
    train = [train_all[i] for i in order[n_val:]]
    if not train or not test:
        raise ValueError("detection training needs non-empty train and test splits")

    class_to_idx = {name: i for i, name in enumerate(manifest.classes)}
    config.output_dir.mkdir(parents=True, exist_ok=True)

    model = build_detector(len(manifest.classes), config.image_size, config.pretrained_backbone)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=config.learning_rate, momentum=0.9, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        list(range(len(train))),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=lambda idx: idx,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            images = [_to_tensor(train[i], config.image_size)[0] for i in batch]
            targets = [_targets(train[i], config.image_size, class_to_idx) for i in batch]
            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch)
            count += len(batch)
        # Keep every prediction for AP (ranked by score); the threshold applies to precision/recall only.
        val_preds = predict_records(model, val, config.image_size, list(manifest.classes), 0.0)
        val_metrics = detection_metrics(val_preds, _ground_truth(val), manifest.classes, config.score_threshold)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total / max(count, 1),
                "val_map50": float(val_metrics["map50"]) if val_metrics["map50"] is not None else float("nan"),
            }
        )

    test_preds = predict_records(model, test, config.image_size, list(manifest.classes), 0.0)
    test_metrics = detection_metrics(test_preds, _ground_truth(test), manifest.classes, config.score_threshold)
    duration = time.perf_counter() - started

    split_sizes = {"train": len(train), "val": len(val), "test": len(test)}
    metadata = ModelMetadata(
        model_name=config.model_name,
        task="detection",
        architecture=ARCHITECTURE,
        framework="pytorch",
        framework_version=torch.__version__,
        package_version="",
        class_names=list(manifest.classes),
        image_size=config.image_size,
        channels=3,
        seed=config.seed,
        dataset_id=manifest.dataset_id,
        dataset_version=manifest.version,
        dataset_manifest_sha256=manifest.sha256,
        split_csv_sha256="",
        status=status_for(manifest.synthetic),
        training_config={
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "optimizer": "SGD(momentum=0.9, weight_decay=1e-4)",
            "val_fraction": config.val_fraction,
            "score_threshold": config.score_threshold,
            "pretrained_backbone": config.pretrained_backbone,
            "image_size": config.image_size,
            **config.extra,
        },
        metrics={
            "test": test_metrics,
            "note": "test metrics are computed once, on the dataset's held-out test split",
        },
        training_history=history,
        extra={
            "split_sizes": split_sizes,
            "license": manifest.license,
            "score_threshold": config.score_threshold,
            "duration_seconds": round(duration, 2),
        },
    )
    save_artifacts(config.output_dir, model.state_dict(), metadata)
    return metadata
