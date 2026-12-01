"""Evaluation metrics. Each call evaluates exactly the rows it is given; callers pass
each split separately so training performance can never be reported as test performance.
"""

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

CLASSIFICATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "log_loss",
)
REGRESSION_METRICS = ("mae", "rmse", "r2")
LOWER_IS_BETTER = frozenset({"log_loss", "mae", "rmse"})


def _clean(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return round(value, 10) if math.isfinite(value) else None


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    n_classes: int,
    positive_index: int | None,
) -> dict[str, Any]:
    """Metrics for integer-encoded labels ``0..n_classes-1``.

    Binary problems report precision/recall/F1 for ``positive_index``; multiclass problems
    report macro averages. ROC-AUC and average precision need both classes present.
    """
    labels = list(range(n_classes))
    present = np.unique(y_true)
    binary = n_classes == 2
    average = "binary" if binary else "macro"
    kwargs: dict[str, Any] = {"zero_division": 0}
    if binary:
        kwargs["pos_label"] = positive_index
    else:
        kwargs["labels"] = labels

    result: dict[str, Any] = {
        "rows": int(y_true.size),
        "averaging": average,
        "accuracy": _clean(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": _clean(balanced_accuracy_score(y_true, y_pred))
        if present.size > 1
        else None,
        "precision": _clean(precision_score(y_true, y_pred, average=average, **kwargs)),
        "recall": _clean(recall_score(y_true, y_pred, average=average, **kwargs)),
        "f1": _clean(f1_score(y_true, y_pred, average=average, **kwargs)),
        "roc_auc": None,
        "average_precision": None,
        "log_loss": None,
    }
    if not binary:
        result["f1_weighted"] = _clean(
            f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
        )
    if proba is not None:
        clipped = np.clip(proba, 1e-15, 1 - 1e-15)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        result["log_loss"] = _clean(log_loss(y_true, clipped, labels=labels))
        if binary and present.size == 2:
            scores = proba[:, positive_index]
            positives = (y_true == positive_index).astype(int)
            result["roc_auc"] = _clean(roc_auc_score(positives, scores))
            result["average_precision"] = _clean(average_precision_score(positives, scores))
        elif not binary and present.size == n_classes:
            result["roc_auc"] = _clean(
                roc_auc_score(y_true, clipped, multi_class="ovr", average="macro", labels=labels)
            )
    return result


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "rows": int(y_true.size),
        "mae": _clean(mean_absolute_error(y_true, y_pred)),
        "rmse": _clean(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": _clean(r2_score(y_true, y_pred)) if y_true.size > 1 else None,
    }


def classification_baseline(
    y_train: np.ndarray, y_test: np.ndarray, n_classes: int, positive_index: int | None
) -> dict[str, Any]:
    """Always predict the most frequent training class, with training class frequencies as
    probabilities. Shows what accuracy is achievable with no model at all."""
    counts = np.bincount(y_train, minlength=n_classes)
    majority = int(counts.argmax())
    prior = counts / counts.sum()
    predictions = np.full(y_test.size, majority)
    proba = np.tile(prior, (y_test.size, 1))
    metrics = classification_metrics(y_test, predictions, proba, n_classes, positive_index)
    metrics["strategy"] = "most_frequent"
    return metrics


def regression_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    """Always predict the training mean."""
    metrics = regression_metrics(y_test, np.full(y_test.size, float(np.mean(y_train))))
    metrics["strategy"] = "train_mean"
    return metrics
