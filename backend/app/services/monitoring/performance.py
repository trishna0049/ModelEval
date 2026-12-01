"""Performance monitoring on labelled production data.

Metrics are only ever computed from real ground-truth labels. Without labels the
performance status is ``unavailable``; it is never estimated from drift scores.

Status rule, for the primary metric (binary: ROC-AUC, multiclass: macro F1,
regression: RMSE) compared with the version's held-out *test* metric:

* tolerance = ``ratio_tolerance`` (absolute) for 0-1 scores, ``error_tolerance x reference``
  (relative) for error metrics;
* ``degraded``  when the production value is worse than reference by more than the
  tolerance *and* the bootstrap 95 % interval lies entirely on the worse side of the
  reference value (so sampling noise alone is unlikely);
* ``improved``  symmetrically; otherwise ``stable``.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error, roc_auc_score

from app.schemas.monitoring import PerformanceConfig
from app.services.models import metrics as model_metrics

_BOOTSTRAP_MAX_ROWS = 50_000


def _primary(task_type: str, n_classes: int) -> str:
    if task_type == "regression":
        return "rmse"
    return "roc_auc" if n_classes == 2 else "f1"


def _metric_fn(name: str, positive_index: int | None, n_classes: int):  # type: ignore[no-untyped-def]
    if name == "roc_auc":
        return lambda y, scores, pred: roc_auc_score((y == positive_index).astype(int), scores[:, positive_index])
    if name == "f1":
        return lambda y, scores, pred: f1_score(y, pred, average="macro", labels=list(range(n_classes)), zero_division=0)
    return lambda y, scores, pred: float(np.sqrt(mean_squared_error(y, pred)))


def _bootstrap(fn, y, scores, pred, resamples: int, seed: int) -> tuple[float, float] | None:  # type: ignore[no-untyped-def]
    if resamples <= 0:
        return None
    rng = np.random.default_rng(seed)
    n = y.size
    if n > _BOOTSTRAP_MAX_ROWS:
        keep = rng.choice(n, _BOOTSTRAP_MAX_ROWS, replace=False)
        y, pred = y[keep], pred[keep]
        scores = scores[keep] if scores is not None else None
        n = _BOOTSTRAP_MAX_ROWS
    values = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        try:
            values.append(fn(y[idx], None if scores is None else scores[idx], pred[idx]))
        except ValueError:  # e.g. a resample with a single class for ROC-AUC
            continue
    if len(values) < max(10, resamples // 2):
        return None
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def evaluate(
    *,
    task_type: str,
    pipeline: Any,
    X: pd.DataFrame,
    labels: pd.Series,
    label_classes: list[str] | None,
    positive_class: str | None,
    reference_metrics: dict[str, Any] | None,
    config: PerformanceConfig,
    seed: int,
) -> dict[str, Any]:
    present = labels.notna().to_numpy()
    notes: list[str] = []
    if task_type == "classification":
        mapping = {label: i for i, label in enumerate(label_classes or [])}
        encoded = labels.astype(object).map(lambda v: mapping.get(str(v)) if pd.notna(v) else None)
        unknown = int((present & encoded.isna().to_numpy()).sum())
        if unknown:
            notes.append(f"{unknown:,} labelled row(s) have classes the model never saw and were excluded.")
        keep = encoded.notna().to_numpy()
        y = encoded[keep].to_numpy(dtype=np.int64)
    else:
        numeric = pd.to_numeric(labels, errors="coerce")
        keep = numeric.notna().to_numpy()
        y = numeric[keep].to_numpy(dtype=float)
    n = int(keep.sum())
    base: dict[str, Any] = {"labelled_rows": n, "unlabelled_rows": int((~present).sum()), "notes": notes}
    if n < config.min_labelled_rows:
        return {**base, "status": "insufficient_data",
                "message": f"{n} labelled rows; at least {config.min_labelled_rows} are needed."}  # fmt: skip

    X_labelled = X.loc[keep]
    n_classes = len(label_classes or [])
    positive_index = (label_classes or []).index(positive_class) if positive_class in (label_classes or []) else None
    if task_type == "classification":
        scores = pipeline.predict_proba(X_labelled)
        predicted = scores.argmax(axis=1)
        measured = model_metrics.classification_metrics(y, predicted, scores, n_classes, positive_index)
    else:
        scores = None
        predicted = np.asarray(pipeline.predict(X_labelled), dtype=float)
        measured = model_metrics.regression_metrics(y, predicted)

    primary = _primary(task_type, n_classes)
    if measured.get(primary) is None and primary == "roc_auc":
        primary = "f1"
        notes.append("ROC-AUC is undefined (one class present); F1 is used as the primary metric.")
    reference = (reference_metrics or {}).get(primary)
    interval = _bootstrap(_metric_fn(primary, positive_index, n_classes), y, scores, predicted,
                          config.bootstrap_resamples, seed)  # fmt: skip
    value = measured.get(primary)
    lower_is_better = primary in model_metrics.LOWER_IS_BETTER

    comparison = []
    for name, ref_value in (reference_metrics or {}).items():
        if name in measured and isinstance(ref_value, (int, float)) and isinstance(measured[name], (int, float)) and name != "rows":
            comparison.append({"metric": name, "reference": ref_value, "production": measured[name],
                               "change": round(measured[name] - ref_value, 10)})  # fmt: skip

    status = "stable"
    reason = "No reference test metric to compare with."
    if reference is not None and value is not None:
        tolerance = reference * config.error_tolerance if lower_is_better else config.ratio_tolerance
        worse = value > reference + tolerance if lower_is_better else value < reference - tolerance
        better = value < reference - tolerance if lower_is_better else value > reference + tolerance
        if interval is None:
            confident_worse = confident_better = True
            notes.append("No bootstrap interval; the status uses the point estimate only.")
        else:
            confident_worse = interval[0] > reference if lower_is_better else interval[1] < reference
            confident_better = interval[1] < reference if lower_is_better else interval[0] > reference
        if worse and confident_worse:
            status = "degraded"
        elif better and confident_better:
            status = "improved"
        reason = (
            f"{primary} {value:.4f} on {n:,} labelled rows vs {reference:.4f} at evaluation "
            f"(tolerance {tolerance:.4f}"
            + (f", 95% bootstrap interval {interval[0]:.4f}–{interval[1]:.4f}" if interval else "")
            + ")."
        )
    return {
        **base,
        "status": status,
        "primary_metric": primary,
        "primary_value": value,
        "reference_value": reference,
        "confidence_interval": list(interval) if interval else None,
        "lower_is_better": lower_is_better,
        "metrics": measured,
        "comparison": comparison,
        "reason": reason,
    }
