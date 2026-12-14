import numpy as np
import pytest

from forgevision_ml.evaluation.metrics import (
    binary_auroc,
    classification_metrics,
    dice_score,
    iou_score,
    pixel_precision_recall,
)


def test_perfect_classification_has_perfect_scores() -> None:
    metrics = classification_metrics([0, 1, 2, 2], [0, 1, 2, 2], ["a", "b", "c"])

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["f1_macro"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]
    assert metrics["per_class"]["c"]["support"] == 2


def test_known_confusion_matrix_values() -> None:
    truth = [0, 0, 1, 1]
    pred = [0, 1, 1, 1]

    metrics = classification_metrics(truth, pred, ["a", "b"])

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["per_class"]["a"]["precision"] == pytest.approx(1.0)
    assert metrics["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert metrics["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]


def test_roc_auc_is_none_without_scores() -> None:
    metrics = classification_metrics([0, 1], [0, 1], ["a", "b"])

    assert metrics["roc_auc_ovr_macro"] is None
    assert "no probability" in metrics["roc_auc_note"]


def test_roc_auc_is_none_when_a_class_is_absent() -> None:
    scores = np.array([[0.9, 0.1], [0.8, 0.2]])
    metrics = classification_metrics([0, 0], [0, 0], ["a", "b"], y_score=scores)

    assert metrics["roc_auc_ovr_macro"] is None


def test_roc_auc_computed_when_all_classes_present() -> None:
    scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    metrics = classification_metrics([0, 1, 0, 1], [0, 1, 0, 1], ["a", "b"], y_score=scores)

    assert metrics["roc_auc_ovr_macro"] == pytest.approx(1.0)


def test_binary_auroc_undefined_for_single_class() -> None:
    value, note = binary_auroc([0, 0, 0], [0.1, 0.2, 0.3])

    assert value is None
    assert "undefined" in note


def test_binary_auroc_separates_classes() -> None:
    value, note = binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])

    assert value == pytest.approx(1.0)
    assert note is None


def test_iou_and_dice_on_known_overlap() -> None:
    pred = np.array([[1, 1, 0, 0]], dtype=bool)
    true = np.array([[1, 0, 0, 0]], dtype=bool)

    assert iou_score(pred, true) == pytest.approx(0.5)
    assert dice_score(pred, true) == pytest.approx(2 / 3)


def test_empty_masks_are_defined_as_perfect_agreement() -> None:
    empty = np.zeros((4, 4), dtype=bool)

    assert iou_score(empty, empty) == 1.0
    assert dice_score(empty, empty) == 1.0


def test_pixel_precision_recall_reports_zero_for_undefined_ratios() -> None:
    empty = np.zeros((2, 2), dtype=bool)
    full = np.ones((2, 2), dtype=bool)

    assert pixel_precision_recall(empty, full) == (0.0, 0.0)
    assert pixel_precision_recall(full, empty) == (0.0, 0.0)
