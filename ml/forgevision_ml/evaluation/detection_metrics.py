"""Object-detection metrics: IoU, average precision (VOC all-point), mAP, precision and recall.

Definitions (stated so results can be checked by hand):
- A prediction is a true positive when its class matches an unmatched ground-truth box of the
  same image with IoU at or above the threshold. Predictions are matched in order of decreasing score,
  each to the best-overlapping unmatched ground-truth box.
- AP per class is the area under the precision-recall curve after making precision monotonically decreasing
  (the VOC 2010+ all-point rule). mAP is the mean AP over classes that have ground truth.
- mAP@[.5:.95] is the mean of mAP over IoU thresholds 0.50, 0.55, ..., 0.95.
- Precision and recall at a score threshold use IoU 0.5 and count only predictions scoring at or above the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


@dataclass(frozen=True)
class Detection:
    image_id: str
    label: str
    score: float
    box: tuple[float, float, float, float]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _match(
    predictions: list[Detection],
    ground_truth: list[Detection],
    label: str,
    threshold: float,
) -> tuple[np.ndarray, int]:
    """Return (true-positive flags in score order, number of ground-truth boxes) for one class."""
    preds = sorted((p for p in predictions if p.label == label), key=lambda p: -p.score)
    gts = [g for g in ground_truth if g.label == label]
    used: set[int] = set()
    flags = np.zeros(len(preds), dtype=bool)
    for i, pred in enumerate(preds):
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if j in used or gt.image_id != pred.image_id:
                continue
            overlap = iou(pred.box, gt.box)
            if overlap >= threshold and overlap > best_iou:
                best_iou, best_j = overlap, j
        if best_j >= 0:
            used.add(best_j)
            flags[i] = True
    return flags, len(gts)


def average_precision(tp_flags: np.ndarray, num_gt: int) -> float:
    if num_gt == 0:
        return float("nan")
    if tp_flags.size == 0:
        return 0.0
    tp = np.cumsum(tp_flags)
    fp = np.cumsum(~tp_flags)
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_metrics(
    predictions: list[Detection],
    ground_truth: list[Detection],
    classes: Sequence[str],
    score_threshold: float = 0.5,
) -> dict:
    per_class_ap50: dict[str, float | None] = {}
    maps: dict[float, float] = {}
    for threshold in IOU_THRESHOLDS:
        aps = []
        for label in classes:
            flags, num_gt = _match(predictions, ground_truth, label, threshold)
            ap = average_precision(flags, num_gt)
            if threshold == 0.5:
                per_class_ap50[label] = None if np.isnan(ap) else ap
            if not np.isnan(ap):
                aps.append(ap)
        maps[threshold] = float(np.mean(aps)) if aps else float("nan")

    confident = [p for p in predictions if p.score >= score_threshold]
    tp = fp = 0
    fn = 0
    for label in classes:
        flags, num_gt = _match(confident, ground_truth, label, 0.5)
        tp += int(flags.sum())
        fp += int((~flags).sum())
        fn += num_gt - int(flags.sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    def _clean(value: float) -> float | None:
        return None if np.isnan(value) else float(value)

    return {
        "map50": _clean(maps[0.5]),
        "map50_95": _clean(float(np.nanmean([maps[t] for t in IOU_THRESHOLDS])) if any(not np.isnan(maps[t]) for t in IOU_THRESHOLDS) else float("nan")),
        "per_class_ap50": per_class_ap50,
        "score_threshold": score_threshold,
        "iou_threshold_for_precision_recall": 0.5,
        "precision": precision,
        "recall": recall,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "num_ground_truth_boxes": len(ground_truth),
        "num_predictions": len(predictions),
    }
