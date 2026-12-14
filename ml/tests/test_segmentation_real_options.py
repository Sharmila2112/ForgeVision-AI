"""Options used for real-dataset segmentation (KolektorSDD2): rectangular input, stratified validation,
augmentation, early stopping and image-level metrics. Runs on tiny synthetic data, on CPU."""

from __future__ import annotations

import numpy as np
from PIL import Image

from forgevision_ml.data.synthetic_tasks import generate_segmentation_smoke
from forgevision_ml.inference.predictors import open_predictor
from forgevision_ml.training.segmentation import SegmentationTrainConfig, image_level_metrics, train_segmentation


def test_rectangular_early_stopping_run_and_inference(tmp_path):
    manifest = tmp_path / "seg.yaml"
    generate_segmentation_smoke(tmp_path / "data", manifest, seed=0, n_train=16, n_test=8, size=64)
    meta = train_segmentation(
        SegmentationTrainConfig(
            manifest_path=manifest,
            output_dir=tmp_path / "model",
            model_name="rect-unet",
            image_size=32,
            image_height=64,
            epochs=6,
            batch_size=4,
            base_channels=4,
            device="auto",
            augment=True,
            patience=1,
            stratify_val=True,
        )
    )
    assert meta.extra["input_height"] == 64
    assert 1 <= meta.extra["best_epoch"] <= len(meta.training_history) <= 6
    assert meta.training_config["stratify_val"] is True
    test = meta.metrics["test"]
    for key in ("mean_dice", "image_auroc", "image_decision_rule"):
        assert key in test

    predictor = open_predictor(tmp_path / "model")
    result = predictor.predict(Image.new("RGB", (50, 90), (120, 120, 120)))
    assert result["mask"].shape == (90, 50)  # back in the original image's size
    assert 0.0 <= result["max_defect_probability"] <= 1.0


def test_image_level_metrics_counts(tmp_path):
    from forgevision_ml.data.segmentation import MaskRecord

    records, probs = [], []
    for i, (has_defect, peak) in enumerate([(1, 0.9), (1, 0.2), (0, 0.6), (0, 0.1)]):
        mask = np.zeros((4, 4), np.uint8)
        if has_defect:
            mask[1, 1] = 255
        path = tmp_path / f"m{i}.png"
        Image.fromarray(mask).save(path)
        records.append(MaskRecord(image_path=path, mask_path=path, split="test", image_sha256=str(i)))
        p = np.zeros((4, 4), np.float32)
        p[0, 0] = peak
        probs.append(p)
    m = image_level_metrics(probs, records, threshold=0.5)
    assert m["image_decision_precision"] == 0.5  # one true positive (0.9), one false positive (0.6)
    assert m["image_decision_recall"] == 0.5
    assert m["image_decision_false_positive_rate"] == 0.5
    assert m["image_auroc"] == 0.75
