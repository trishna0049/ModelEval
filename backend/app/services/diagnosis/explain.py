"""SHAP explanations for registered pipelines.

* Tree models (random forest, gradient boosting, XGBoost) use ``shap.TreeExplainer`` with
  path-dependent feature perturbation (exact TreeSHAP; no background data needed).
* Linear models (logistic/linear regression) use ``shap.LinearExplainer`` with a
  reference background sample (interventional: contribution = coef x (x - background
  mean) on the model's standardised inputs).

Explanations are computed on the pipeline's *transformed* inputs and then summed back to
the original columns (all one-hot levels of a categorical feature are added together),
which preserves additivity: ``base_value + sum(shap values) == model output``. Every
explanation states its output space (log-odds, probability or target units) and, for
classification, the class it explains.

SHAP describes how the fixed model maps inputs to outputs. It is not a statement about
causes in the real world, and a change in SHAP values between datasets reflects changed
inputs (the model itself has not changed).
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


@dataclass
class Explanation:
    values: np.ndarray  # (n_rows, n_features) in original feature space
    base_values: np.ndarray  # (n_rows,)
    feature_names: list[str]
    output_space: str
    explained_class: str | None  # None for regression / per-row predicted class (multiclass)
    explained_classes: list[str] | None = None  # multiclass: class explained for each row


def _dense(matrix: Any) -> np.ndarray:
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=float)


def original_columns(transformed_names: list[str], categorical: list[str]) -> list[str]:
    """Map ColumnTransformer output names (num__x, cat__city_rome) to original columns."""
    by_length = sorted(categorical, key=len, reverse=True)
    mapped = []
    for name in transformed_names:
        prefix, _, rest = name.partition("__")
        if prefix == "cat":
            rest = next((c for c in by_length if rest.startswith(f"{c}_")), rest)
        mapped.append(rest)
    return mapped


def output_space(model: Any, task_type: str) -> str:
    if task_type == "regression":
        return "target units"
    if type(model).__name__ == "RandomForestClassifier":
        return "probability"
    return "log-odds"


class PipelineExplainer:
    """Builds the right SHAP explainer once and explains batches of rows."""

    def __init__(self, pipeline: Pipeline, *, task_type: str, label_classes: list[str] | None,
                 positive_class: str | None, background: pd.DataFrame, feature_columns: list[str]) -> None:  # fmt: skip
        self.pipeline = pipeline
        self.preprocess = pipeline.named_steps["preprocess"]
        self.model = pipeline.named_steps["model"]
        self.task_type = task_type
        self.label_classes = label_classes or []
        self.positive_index = self.label_classes.index(positive_class) if positive_class in self.label_classes else None
        self.feature_columns = feature_columns
        categorical = [c for name, _, cols in self.preprocess.transformers_ if name == "cat" for c in cols]
        names = list(self.preprocess.get_feature_names_out())
        self.mapped = original_columns(names, categorical)
        self.original = list(dict.fromkeys(self.mapped))
        self.output_space = output_space(self.model, task_type)
        self.linear = hasattr(self.model, "coef_")
        if self.linear:
            data = _dense(self.preprocess.transform(background))
            self.explainer = shap.LinearExplainer(self.model, shap.maskers.Independent(data, max_samples=len(data)))
        else:
            self.explainer = shap.TreeExplainer(self.model)
        # Aggregation matrix: transformed column j -> original feature i.
        self._aggregate = np.zeros((len(names), len(self.original)))
        for j, column in enumerate(self.mapped):
            self._aggregate[j, self.original.index(column)] = 1.0

    def _raw(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        transformed = _dense(self.preprocess.transform(X))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = self.explainer(transformed)
        return np.asarray(result.values, dtype=float), np.asarray(result.base_values, dtype=float)

    def explain(self, X: pd.DataFrame) -> Explanation:
        values, base = self._raw(X)
        n = values.shape[0]
        explained_classes = None
        explained_class = None
        if self.task_type == "classification" and values.ndim == 3:
            k = values.shape[2]
            if k == 2 or (len(self.label_classes) == 2 and self.positive_index is not None):
                index = self.positive_index if self.positive_index is not None else 1
                values, base = values[:, :, index], base[:, index]
                explained_class = self.label_classes[index]
            else:
                # Multiclass: explain the class each row is predicted to be.
                predicted = self.pipeline.predict_proba(X).argmax(axis=1)
                values = values[np.arange(n), :, predicted]
                base = base[np.arange(n), predicted]
                explained_classes = [self.label_classes[i] for i in predicted]
        elif self.task_type == "classification":
            # Single-output binary model: SHAP explains class index 1.
            sign = -1.0 if self.positive_index == 0 else 1.0
            values, base = values * sign, np.broadcast_to(base, (n,)) * sign
            explained_class = self.label_classes[self.positive_index if self.positive_index is not None else 1]
        base = np.broadcast_to(np.asarray(base, dtype=float).reshape(-1) if np.ndim(base) else base, (n,)).copy()
        return Explanation(
            values=values @ self._aggregate,
            base_values=base,
            feature_names=self.original,
            output_space=self.output_space,
            explained_class=explained_class,
            explained_classes=explained_classes,
        )

    def model_output(self, X: pd.DataFrame, explanation: Explanation) -> np.ndarray:
        """The model output in the explained space, computed independently of SHAP."""
        transformed = _dense(self.preprocess.transform(X))
        model = self.model
        if self.task_type == "regression":
            return np.asarray(model.predict(transformed), dtype=float)
        if self.output_space == "probability":
            proba = model.predict_proba(transformed)
        elif type(model).__name__.startswith("XGB"):
            proba = np.asarray(model.predict(transformed, output_margin=True), dtype=float)
        else:
            proba = np.asarray(model.decision_function(transformed), dtype=float)
        if proba.ndim == 1:
            sign = -1.0 if self.positive_index == 0 else 1.0
            return proba * sign
        if explanation.explained_classes is not None:
            indices = [self.label_classes.index(c) for c in explanation.explained_classes]
            return proba[np.arange(len(indices)), indices]
        index = self.positive_index if self.positive_index is not None else 1
        return proba[:, index]


def global_importance(explanation: Explanation) -> list[dict[str, Any]]:
    """Mean |SHAP| per feature (and its share), plus mean signed SHAP."""
    mean_abs = np.abs(explanation.values).mean(axis=0)
    total = mean_abs.sum() or 1.0
    signed = explanation.values.mean(axis=0)
    order = np.argsort(-mean_abs)
    return [
        {"feature": explanation.feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 8),
         "share": round(float(mean_abs[i] / total), 6), "mean_shap": round(float(signed[i]), 8), "rank": rank + 1}  # fmt: skip
        for rank, i in enumerate(order)
    ]


def summary_points(explanation: Explanation, X: pd.DataFrame, features: list[str], max_points: int,
                   numeric: set[str], seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """Per-feature (shap value, feature value position) pairs for a SHAP summary plot.

    The colour position is the feature value's percentile within the explained sample
    (numerical) or ``None`` (categorical, where order is meaningless).
    """
    rng = np.random.default_rng(seed)
    n = explanation.values.shape[0]
    rows = rng.choice(n, size=min(n, max_points), replace=False) if n > max_points else np.arange(n)
    out = []
    for feature in features:
        j = explanation.feature_names.index(feature)
        values = explanation.values[rows, j]
        raw = X[feature].iloc[rows]
        if feature in numeric:
            numeric_values = pd.to_numeric(raw, errors="coerce")
            ranks = numeric_values.rank(pct=True).to_numpy()
            positions = [None if np.isnan(r) else round(float(r), 4) for r in ranks]
        else:
            positions = [None] * len(rows)
        out.append({"feature": feature, "shap": [round(float(v), 6) for v in values], "position": positions})
    return out


def local_explanation(explanation: Explanation, row: int, X: pd.DataFrame, output: float, top: int = 15) -> dict[str, Any]:
    values = explanation.values[row]
    order = np.argsort(-np.abs(values))
    contributions = []
    for j in order[:top]:
        feature = explanation.feature_names[j]
        raw = X[feature].iloc[row]
        contributions.append({"feature": feature, "value": None if pd.isna(raw) else (float(raw) if isinstance(raw, (int, float, np.floating)) else str(raw)),
                              "shap": round(float(values[j]), 8)})  # fmt: skip
    rest = values[order[top:]].sum() if len(order) > top else 0.0
    base = float(explanation.base_values[row])
    return {
        "base_value": round(base, 8),
        "output": round(float(output), 8),
        "shap_sum": round(float(values.sum()), 8),
        "additivity_error": round(abs(base + float(values.sum()) - float(output)), 10),
        "contributions": contributions,
        "other_features_shap": round(float(rest), 8),
        "other_features_count": max(0, len(order) - top),
        "output_space": explanation.output_space,
        "explained_class": explanation.explained_class
        if explanation.explained_classes is None
        else explanation.explained_classes[row],
    }
