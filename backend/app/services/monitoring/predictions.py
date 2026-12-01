"""Predictions with the registered pipeline, and prediction-drift analysis.

Predictions always go through the model version's saved ``Pipeline`` (its own fitted
imputers, scalers and encoders), loaded only after its SHA-256 has been verified.
Prediction drift describes the *outputs* of the model; it is reported separately from
input drift and says nothing on its own about whether the model got worse.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.schemas.monitoring import DriftConfig
from app.services.monitoring.drift import FeatureSpec, analyze_features
from app.services.monitoring.severity import rank

PREDICTED_CLASS = "predicted_class"
POSITIVE_PROBABILITY = "positive_class_probability"
PREDICTED_VALUE = "predicted_value"


def pipeline_input_types(pipeline: Pipeline) -> tuple[list[str], list[str]]:
    """Numerical and categorical input columns exactly as the pipeline was fitted."""
    numeric: list[str] = []
    categorical: list[str] = []
    for name, _, cols in pipeline.named_steps["preprocess"].transformers_:
        if name == "num":
            numeric.extend(cols)
        elif name == "cat":
            categorical.extend(cols)
    return numeric, categorical


def model_inputs(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    data = pd.DataFrame(index=frame.index)
    for column in numeric:
        data[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in categorical:
        values = frame[column].astype(object)
        data[column] = values.where(values.notna(), np.nan)
    return data[[*numeric, *categorical]] if numeric or categorical else data


def predict(pipeline: Pipeline, X: pd.DataFrame, task_type: str) -> dict[str, np.ndarray]:
    if task_type == "classification":
        proba = pipeline.predict_proba(X)
        return {"proba": proba, "classes": proba.argmax(axis=1)}
    return {"values": np.asarray(pipeline.predict(X), dtype=float)}


def prediction_drift(
    *,
    task_type: str,
    label_classes: list[str] | None,
    positive_class: str | None,
    reference: dict[str, np.ndarray],
    production: dict[str, np.ndarray],
    config: DriftConfig,
) -> dict[str, Any]:
    if task_type == "classification":
        labels = np.asarray(label_classes or [], dtype=object)
        ref_frame = pd.DataFrame({PREDICTED_CLASS: labels[reference["classes"]]})
        prod_frame = pd.DataFrame({PREDICTED_CLASS: labels[production["classes"]]})
        specs = [FeatureSpec(PREDICTED_CLASS, "categorical", "string")]
        if len(labels) == 2 and positive_class in label_classes:
            index = label_classes.index(positive_class)
            ref_frame[POSITIVE_PROBABILITY] = reference["proba"][:, index]
            prod_frame[POSITIVE_PROBABILITY] = production["proba"][:, index]
            specs.append(FeatureSpec(POSITIVE_PROBABILITY, "numerical", "float"))
        results = analyze_features(specs, ref_frame, prod_frame, config)
        ref_share = np.bincount(reference["classes"], minlength=len(labels)) / max(1, reference["classes"].size)
        prod_share = np.bincount(production["classes"], minlength=len(labels)) / max(1, production["classes"].size)
        class_changes = [
            {
                "class": str(label),
                "reference_share": round(float(ref_share[i]), 6),
                "production_share": round(float(prod_share[i]), 6),
                "change": round(float(prod_share[i] - ref_share[i]), 6),
                "reference_mean_probability": round(float(reference["proba"][:, i].mean()), 6),
                "production_mean_probability": round(float(production["proba"][:, i].mean()), 6),
            }
            for i, label in enumerate(labels)
        ]
        summary_extra: dict[str, Any] = {"class_changes": class_changes, "positive_class": positive_class}
    else:
        ref_frame = pd.DataFrame({PREDICTED_VALUE: reference["values"]})
        prod_frame = pd.DataFrame({PREDICTED_VALUE: production["values"]})
        results = analyze_features([FeatureSpec(PREDICTED_VALUE, "numerical", "float")], ref_frame, prod_frame, config)
        ref_values, prod_values = reference["values"], production["values"]
        summary_extra = {
            "mean_change": round(float(prod_values.mean() - ref_values.mean()), 6),
            "variance_ratio": round(float(prod_values.var() / ref_values.var()), 6) if ref_values.var() > 0 else None,
        }

    severities = [r["severity"] for r in results if r["severity"] is not None]
    highest = max(severities, key=rank) if severities else None
    status = (
        "insufficient_data"
        if highest is None
        else "drift"
        if rank(highest) >= rank("low")
        else "no_drift"
    )
    return {
        "status": status,
        "severity": highest,
        "reference_rows": int(next(iter(reference.values())).shape[0]),
        "production_rows": int(next(iter(production.values())).shape[0]),
        "outputs": results,
        **summary_extra,
        "note": (
            "Prediction drift compares model outputs only. It can occur with unchanged "
            "performance (e.g. a real change in the base rate) and does not by itself show "
            "that the model is wrong."
        ),
    }
