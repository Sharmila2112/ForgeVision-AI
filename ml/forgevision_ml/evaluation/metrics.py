"""Evaluation metrics. Each function returns plain Python values so results can be serialised to JSON.

Metrics that are undefined for the data at hand (for example ROC-AUC when only one
class is present) return ``None`` with a reason, never a made-up number.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }

    result: dict[str, Any] = {
        "num_samples": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(precision_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist(),
        "class_names": list(class_names),
    }

    if y_score is None:
        result["roc_auc_ovr_macro"] = None
        result["roc_auc_note"] = "no probability scores supplied"
    elif len(np.unique(y_true_arr)) < len(class_names):
        result["roc_auc_ovr_macro"] = None
        result["roc_auc_note"] = "at least one class is absent from the evaluated labels"
    else:
        scores = np.asarray(y_score)
        if len(class_names) == 2:
            # Binary case: scikit-learn wants the positive-class column as a 1-D array.
            value = roc_auc_score(y_true_arr, scores[:, 1])
        else:
            value = roc_auc_score(y_true_arr, scores, multi_class="ovr", average="macro", labels=labels)
        result["roc_auc_ovr_macro"] = float(value)
        result["roc_auc_note"] = None
    return result


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> tuple[float | None, str | None]:
    """AUROC for anomaly scores. Returns (value, note); value is None if undefined."""
    y = np.asarray(labels)
    if len(np.unique(y)) < 2:
        return None, "only one class present; AUROC is undefined"
    return float(roc_auc_score(y, np.asarray(scores))), None


def iou_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """Intersection over union of two binary masks. Two empty masks give 1.0."""
    pred = prediction.astype(bool)
    true = target.astype(bool)
    union = np.logical_or(pred, true).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, true).sum() / union)


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    """Dice coefficient of two binary masks. Two empty masks give 1.0."""
    pred = prediction.astype(bool)
    true = target.astype(bool)
    denominator = pred.sum() + true.sum()
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, true).sum() / denominator)


def pixel_precision_recall(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Pixel-level precision and recall. Undefined ratios are reported as 0.0."""
    pred = prediction.astype(bool)
    true = target.astype(bool)
    tp = np.logical_and(pred, true).sum()
    precision = float(tp / pred.sum()) if pred.sum() else 0.0
    recall = float(tp / true.sum()) if true.sum() else 0.0
    return precision, recall
