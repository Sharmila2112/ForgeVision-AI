"""Unit tests for detection metrics, VOC validation, mask validation and the U-Net."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from forgevision_ml.data.detection import parse_voc_annotation, scan_voc_tree, validate_detection
from forgevision_ml.data.segmentation import mask_problems, scan_mask_pairs
from forgevision_ml.evaluation.detection_metrics import Detection, detection_metrics, iou
from forgevision_ml.models.unet import UNet


def test_iou_identical_and_disjoint_boxes():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_partial_overlap():
    # 10x10 boxes offset by 5 pixels: intersection 50, union 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_perfect_detection_gives_map_one():
    gt = [Detection("img1", "crack", 1.0, (0, 0, 10, 10))]
    pred = [Detection("img1", "crack", 0.9, (0, 0, 10, 10))]
    m = detection_metrics(pred, gt, ["crack"], score_threshold=0.5)
    assert m["map50"] == pytest.approx(1.0)
    assert m["true_positives"] == 1 and m["false_positives"] == 0 and m["false_negatives"] == 0


def test_duplicate_prediction_is_false_positive():
    gt = [Detection("img1", "crack", 1.0, (0, 0, 10, 10))]
    pred = [
        Detection("img1", "crack", 0.9, (0, 0, 10, 10)),
        Detection("img1", "crack", 0.8, (0, 0, 10, 10)),
    ]
    m = detection_metrics(pred, gt, ["crack"], score_threshold=0.5)
    assert m["true_positives"] == 1 and m["false_positives"] == 1


def test_class_without_ground_truth_is_none_not_zero():
    gt = [Detection("img1", "crack", 1.0, (0, 0, 10, 10))]
    m = detection_metrics([], gt, ["crack", "scratch"], score_threshold=0.5)
    assert m["per_class_ap50"]["scratch"] is None


def test_predictions_below_threshold_are_ignored():
    gt = [Detection("img1", "crack", 1.0, (0, 0, 10, 10))]
    pred = [Detection("img1", "crack", 0.3, (0, 0, 10, 10))]
    m = detection_metrics(pred, gt, ["crack"], score_threshold=0.5)
    # The low-score box still counts for AP, but precision/recall only count confident predictions.
    assert m["true_positives"] == 0 and m["false_negatives"] == 1


def _write_voc(split_dir, stem, w, h, objects):
    (split_dir / "images").mkdir(parents=True, exist_ok=True)
    (split_dir / "annotations").mkdir(parents=True, exist_ok=True)
    shade = 60 + (len(stem) * 0) + sum(map(ord, stem)) % 120  # distinct pixels per stem: no false leakage
    Image.new("RGB", (w, h), (shade, shade, shade)).save(split_dir / "images" / f"{stem}.png")
    parts = [f"<annotation><size><width>{w}</width><height>{h}</height></size>"]
    for name, x1, y1, x2, y2 in objects:
        parts.append(f"<object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>")
    parts.append("</annotation>")
    (split_dir / "annotations" / f"{stem}.xml").write_text("".join(parts))


def test_voc_scan_and_validate_ok(tmp_path):
    _write_voc(tmp_path / "train", "a", 100, 100, [("crack", 10, 10, 40, 40)])
    _write_voc(tmp_path / "test", "b", 100, 100, [("scratch", 5, 5, 20, 20)])
    records, problems = scan_voc_tree(tmp_path)
    report = validate_detection(records, ("crack", "scratch"), problems)
    assert report.ok, report.errors


def test_voc_box_outside_image_is_rejected(tmp_path):
    _write_voc(tmp_path / "train", "a", 100, 100, [("crack", 10, 10, 150, 40)])
    _write_voc(tmp_path / "test", "b", 100, 100, [("crack", 5, 5, 20, 20)])
    records, problems = scan_voc_tree(tmp_path)
    report = validate_detection(records, ("crack",), problems)
    assert not report.ok


def test_voc_unknown_class_is_rejected(tmp_path):
    _write_voc(tmp_path / "train", "a", 100, 100, [("dent", 10, 10, 40, 40)])
    _write_voc(tmp_path / "test", "b", 100, 100, [("crack", 5, 5, 20, 20)])
    records, problems = scan_voc_tree(tmp_path)
    report = validate_detection(records, ("crack",), problems)
    assert not report.ok


def test_mask_must_be_binary_and_same_size():
    size = (16, 16)
    binary = Image.fromarray(np.where(np.arange(256).reshape(16, 16) % 2 == 0, 255, 0).astype(np.uint8), "L")
    assert mask_problems(size, binary) == []
    grey = Image.fromarray(np.full((16, 16), 77, dtype=np.uint8), "L")
    assert any("not binary" in p for p in mask_problems(size, grey))
    small = Image.new("L", (8, 8), 0)
    assert any("differs" in p for p in mask_problems(size, small))


def test_scan_mask_pairs_reports_missing_mask(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "masks").mkdir(parents=True)
    (tmp_path / "test" / "images").mkdir(parents=True)
    (tmp_path / "test" / "masks").mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(tmp_path / "train" / "images" / "x.png")
    _, problems = scan_mask_pairs(tmp_path)
    assert any("image has no mask" in p for p in problems)


def test_unet_output_shape_and_divisibility():
    net = UNet(in_channels=3, base=4)
    out = net(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)
