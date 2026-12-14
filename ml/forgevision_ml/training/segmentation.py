"""U-Net defect segmentation: training, and evaluation with Dice and IoU.

Loss: binary cross-entropy plus soft Dice. A validation split is carved from the training images (optionally
stratified by defect presence) and the test split is evaluated exactly once, after training.

Options for real datasets (all off by default, so the synthetic smoke run is unchanged):
- ``device="auto"`` trains on CUDA when available.
- ``image_height`` gives a rectangular input (``image_size`` is then the width), e.g. 232 x 640 for KolektorSDD2.
- ``augment`` applies random horizontal and vertical flips to image and mask together.
- ``patience`` stops when validation Dice has not improved for that many epochs and restores the best weights.
Image-level metrics use the maximum defect probability in each image as its score.
Dice and IoU are computed per image (two empty masks score 1.0, as documented in evaluation/metrics.py)
and averaged over images. Pixel precision and recall are computed over the whole test set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from forgevision_ml.data.manifest import load_manifest
from forgevision_ml.data.segmentation import MaskRecord, leakage_between_splits, load_binary_mask, scan_mask_pairs
from forgevision_ml.evaluation.metrics import binary_auroc, dice_score, iou_score, pixel_precision_recall
from forgevision_ml.models.unet import UNet
from forgevision_ml.seeding import set_seed
from forgevision_ml.training.artifacts import ModelMetadata, save_artifacts, status_for
from forgevision_ml.training.classifier import DataValidationError


@dataclass
class SegmentationTrainConfig:
    manifest_path: Path
    output_dir: Path
    model_name: str
    image_size: int = 128
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 1e-3
    base_channels: int = 8
    seed: int = 0
    val_fraction: float = 0.2
    mask_threshold: float = 0.5
    image_height: int | None = None
    device: str = "cpu"
    augment: bool = False
    patience: int | None = None
    stratify_val: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def input_wh(self) -> tuple[int, int]:
        return self.image_size, self.image_height or self.image_size

    def __post_init__(self) -> None:
        if self.image_size % 8 != 0 or (self.image_height is not None and self.image_height % 8 != 0):
            raise ValueError("image_size and image_height must be divisible by 8 for the U-Net")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be at least 1")
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be between 0 and 1")


Size = int | tuple[int, int]


def _wh(size: Size) -> tuple[int, int]:
    return (size, size) if isinstance(size, int) else size


def _load_pair(rec: MaskRecord, size: Size) -> tuple[np.ndarray, np.ndarray]:
    wh = _wh(size)
    with Image.open(rec.image_path) as img:
        rgb = np.asarray(img.convert("RGB").resize(wh, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    with Image.open(rec.mask_path) as msk:
        mask = np.asarray(msk.convert("L").resize(wh, Image.Resampling.NEAREST)) > 0
    return rgb.transpose(2, 0, 1), mask.astype(np.float32)[None]


def _batch(records: list[MaskRecord], size: Size) -> tuple[Any, Any]:
    import torch

    pairs = [_load_pair(r, size) for r in records]
    x = torch.from_numpy(np.stack([p[0] for p in pairs]))
    y = torch.from_numpy(np.stack([p[1] for p in pairs]))
    return x, y


def _dice_loss(logits: Any, target: Any) -> Any:
    import torch

    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()


def predict_probabilities(model: Any, records: list[MaskRecord], size: Size, device: str = "cpu") -> list[np.ndarray]:
    import torch

    model.eval()
    out: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(records), 8):
            x, _ = _batch(records[start : start + 8], size)
            out.extend(torch.sigmoid(model(x.to(device)))[:, 0].float().cpu().numpy())
    return out


def predict_masks(model: Any, records: list[MaskRecord], size: Size, threshold: float, device: str = "cpu") -> list[np.ndarray]:
    return [p >= threshold for p in predict_probabilities(model, records, size, device)]


def image_level_metrics(probabilities: list[np.ndarray], records: list[MaskRecord], threshold: float) -> dict[str, Any]:
    """Defect/no-defect per image. Score = max pixel probability; decision = any pixel at or above the threshold."""
    labels = []
    for rec in records:
        with Image.open(rec.mask_path) as m:
            labels.append(int(np.asarray(m.convert("L")).any()))
    scores = [float(p.max()) for p in probabilities]
    auroc, note = binary_auroc(labels, scores)
    decided = [s >= threshold for s in scores]
    tp = sum(1 for d, y in zip(decided, labels) if d and y)
    fp = sum(1 for d, y in zip(decided, labels) if d and not y)
    fn = sum(1 for d, y in zip(decided, labels) if not d and y)
    negatives = labels.count(0)
    return {
        "image_auroc": auroc,
        "image_auroc_note": note,
        "image_decision_precision": tp / (tp + fp) if tp + fp else None,
        "image_decision_recall": tp / (tp + fn) if tp + fn else None,
        "image_decision_false_positive_rate": fp / negatives if negatives else None,
        "image_decision_rule": f"defective if max defect probability >= {threshold}",
    }


def evaluate_masks(predictions: list[np.ndarray], records: list[MaskRecord], size: Size) -> dict[str, Any]:
    ious, dices = [], []
    all_pred, all_true = [], []
    for pred, rec in zip(predictions, records):
        target = np.asarray(Image.open(rec.mask_path).convert("L").resize(_wh(size), Image.Resampling.NEAREST)) > 0
        ious.append(iou_score(pred, target))
        dices.append(dice_score(pred, target))
        all_pred.append(pred)
        all_true.append(target)
    precision, recall = pixel_precision_recall(np.concatenate([p.ravel() for p in all_pred]), np.concatenate([t.ravel() for t in all_true]))
    return {
        "mean_dice": float(np.mean(dices)) if dices else None,
        "mean_iou": float(np.mean(ious)) if ious else None,
        "pixel_precision": precision,
        "pixel_recall": recall,
        "num_images": len(records),
        "num_images_with_defect": int(sum(1 for t in all_true if t.any())),
    }


def train_segmentation(config: SegmentationTrainConfig) -> ModelMetadata:
    import torch
    from torch.utils.data import DataLoader

    started = time.perf_counter()
    manifest = load_manifest(config.manifest_path)
    if manifest.task != "segmentation":
        raise ValueError(f"{manifest.dataset_id} is a {manifest.task} dataset, not segmentation")

    records, problems = scan_mask_pairs(manifest.root)
    problems += leakage_between_splits(records)
    if problems:
        class _Report:
            errors = problems

        raise DataValidationError(_Report())  # type: ignore[arg-type]

    set_seed(config.seed)
    train_all = [r for r in records if r.split == "train"]
    test = [r for r in records if r.split == "test"]
    rng = np.random.default_rng(config.seed)
    if config.stratify_val:
        # Same validation fraction within defective and defect-free images, so a rare class is never absent.
        def has_defect(r: MaskRecord) -> bool:
            with Image.open(r.mask_path) as m:
                return bool(np.asarray(m.convert("L")).any())

        groups = [[i for i, r in enumerate(train_all) if has_defect(r) == flag] for flag in (True, False)]
        val_idx: set[int] = set()
        for group in groups:
            if group:
                perm = [group[j] for j in rng.permutation(len(group))]
                val_idx.update(perm[: max(1, int(round(len(group) * config.val_fraction)))])
        val = [r for i, r in enumerate(train_all) if i in val_idx]
        train = [r for i, r in enumerate(train_all) if i not in val_idx]
    else:
        order = rng.permutation(len(train_all))
        n_val = max(1, int(round(len(train_all) * config.val_fraction)))
        val = [train_all[i] for i in order[:n_val]]
        train = [train_all[i] for i in order[n_val:]]
    if not train or not test:
        raise ValueError("segmentation training needs non-empty train and test splits")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    size = config.input_wh
    model = UNet(in_channels=3, base=config.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    bce = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(list(range(len(train))), batch_size=config.batch_size, shuffle=True, generator=generator, collate_fn=lambda idx: idx)

    history: list[dict[str, float]] = []
    best_dice, best_epoch, best_state = -1.0, 0, None
    stopped_early = False
    for epoch in range(1, config.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch_idx in loader:
            x, y = _batch([train[i] for i in batch_idx], size)
            if config.augment:
                if torch.rand(1, generator=generator).item() < 0.5:
                    x, y = x.flip(-1), y.flip(-1)
                if torch.rand(1, generator=generator).item() < 0.5:
                    x, y = x.flip(-2), y.flip(-2)
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = bce(logits, y) + _dice_loss(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch_idx)
            count += len(batch_idx)
        val_metrics = evaluate_masks(predict_masks(model, val, size, config.mask_threshold, device), val, size)
        val_dice = float(val_metrics["mean_dice"] or 0.0)
        history.append({"epoch": float(epoch), "train_loss": total / max(count, 1), "val_mean_dice": val_dice})
        print(f"epoch {epoch}/{config.epochs}  train_loss {total / max(count, 1):.4f}  val_mean_dice {val_dice:.4f}", flush=True)
        if config.patience is not None:
            if val_dice > best_dice:
                best_dice, best_epoch = val_dice, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= config.patience:
                stopped_early = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)  # weights chosen on validation Dice only; test is still unseen
    test_probs = predict_probabilities(model, test, size, device)
    test_metrics = evaluate_masks([p >= config.mask_threshold for p in test_probs], test, size)
    test_metrics.update(image_level_metrics(test_probs, test, config.mask_threshold))
    model = model.cpu()
    metadata = ModelMetadata(
        model_name=config.model_name,
        task="segmentation",
        architecture="unet",
        framework="pytorch",
        framework_version=torch.__version__,
        package_version="",
        class_names=list(manifest.classes) or ["defect"],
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
            "optimizer": "Adam",
            "loss": "BCEWithLogits + soft Dice",
            "base_channels": config.base_channels,
            "val_fraction": config.val_fraction,
            "mask_threshold": config.mask_threshold,
            "image_size": config.image_size,
            "image_height": config.image_height,
            "augment": config.augment,
            "patience": config.patience,
            "stratify_val": config.stratify_val,
            "device": device,
            **config.extra,
        },
        metrics={"test": test_metrics, "note": "test metrics are computed once, on the dataset's held-out test split"},
        training_history=history,
        extra={
            "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
            "license": manifest.license,
            "mask_threshold": config.mask_threshold,
            "input_height": config.input_wh[1],
            "best_epoch": best_epoch or len(history),
            "stopped_early": stopped_early,
            "duration_seconds": round(time.perf_counter() - started, 2),
        },
    )
    save_artifacts(config.output_dir, model.state_dict(), metadata)
    return metadata
