"""Diagnostic engine: orchestration of explanations, analyses and issue rules.

``diagnose`` is a pure function of a model payload and two typed data frames, so it can
be exercised directly by tests and the controlled failure experiments. It reuses the
Phase-4 drift, prediction-drift and performance engines rather than re-implementing them.
"""

from typing import Any

import numpy as np
import pandas as pd

from app.schemas.diagnosis import DiagnosisConfig
from app.schemas.monitoring import SchemaReport
from app.services.diagnosis import analysis
from app.services.diagnosis.explain import PipelineExplainer, global_importance, local_explanation, summary_points
from app.services.diagnosis.issues import build_issues
from app.services.monitoring import severity as sev
from app.services.monitoring.drift import FeatureSpec, analyze_features, summary_row
from app.services.monitoring.performance import evaluate
from app.services.monitoring.predictions import model_inputs, pipeline_input_types, predict, prediction_drift

NOTES = [
    "SHAP values explain how this fixed model maps inputs to its output; they are not real-world causes.",
    "Changes in SHAP attribution between datasets come from changed inputs; the model itself is unchanged.",
    "Correlations and error slices are associations. They point to where to look, not to proven causes.",
    "A possible feature-target relationship change is only raised when degradation is measured on labelled data "
    "while inputs are stable. Statistical drift alone is never treated as concept drift.",
    "Issues are only listed when supported by a significant test (Benjamini-Hochberg corrected) or a direct observation.",
]


def _sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    return frame.sample(n=n, random_state=seed)


def _errors(task: str, labels: pd.Series, predictions: dict[str, np.ndarray], label_classes: list[str] | None) -> np.ndarray:
    if task == "classification":
        mapping = {c: i for i, c in enumerate(label_classes or [])}
        encoded = labels.map(lambda v: mapping.get(str(v)) if pd.notna(v) else None).to_numpy(dtype=float)
        return np.where(np.isnan(encoded), np.nan, (encoded != predictions["classes"]).astype(float))
    actual = pd.to_numeric(labels, errors="coerce").to_numpy(dtype=float)
    return np.abs(actual - predictions["values"])


MIN_ATTRIBUTION_ROWS = 100


def _attribution_shift(ref: np.ndarray, prod: np.ndarray, names: list[str], resamples: int, min_change: float, seed: int,
                       alpha: float) -> list[dict[str, Any]]:  # fmt: skip
    """Change in each feature's share of mean |SHAP|, with a bootstrap interval.

    The interval is Bonferroni-adjusted across features (level 1 - alpha/m) because one
    interval is formed per feature; a change is only significant when that interval
    excludes zero, the change is at least ``min_change`` and both samples have at least
    ``MIN_ATTRIBUTION_ROWS`` explained rows.
    """
    m = max(1, len(names))
    tail = alpha / (2 * m)
    enough_rows = min(len(ref), len(prod)) >= MIN_ATTRIBUTION_ROWS

    def shares(values: np.ndarray) -> np.ndarray:
        means = np.abs(values).mean(axis=0)
        return means / (means.sum() or 1.0)

    ref_share, prod_share = shares(ref), shares(prod)
    change = prod_share - ref_share
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(resamples):
        samples.append(shares(prod[rng.integers(0, len(prod), len(prod))]) - shares(ref[rng.integers(0, len(ref), len(ref))]))
    samples = np.asarray(samples) if samples else None
    rows = []
    for j, name in enumerate(names):
        ci = (float(np.quantile(samples[:, j], tail)), float(np.quantile(samples[:, j], 1 - tail))) if samples is not None else (np.nan, np.nan)
        excludes_zero = samples is not None and enough_rows and (ci[0] > 0 or ci[1] < 0)
        rows.append({"feature": name, "reference_share": round(float(ref_share[j]), 6), "production_share": round(float(prod_share[j]), 6),
                     "change": round(float(change[j]), 6), "ci": [round(ci[0], 6), round(ci[1], 6)],
                     "significant": bool(excludes_zero and abs(change[j]) >= min_change), "resamples": resamples,
                     "interval_level": round(1 - 2 * tail, 6),
                     "rows": int(min(len(ref), len(prod)))})  # fmt: skip
    return sorted(rows, key=lambda r: -abs(r["change"]))


def _local_examples(task: str, explanation, X: pd.DataFrame, outputs: np.ndarray, errors: np.ndarray | None, count: int) -> list[dict[str, Any]]:  # type: ignore[no-untyped-def]
    order = np.argsort(outputs)
    picks: list[tuple[str, int]] = [("Highest model output", int(order[-1])), ("Lowest model output", int(order[0])),
                                    ("Median model output", int(order[len(order) // 2]))]  # fmt: skip
    if errors is not None:
        valid = np.where(np.isfinite(errors))[0]
        if valid.size:
            if task == "classification":
                wrong = valid[errors[valid] > 0]
                if wrong.size:
                    distance = np.abs(outputs[wrong] - np.median(outputs))
                    picks.append(("Most confident error", int(wrong[np.argmax(distance)])))
            else:
                picks.append(("Largest error", int(valid[np.argmax(errors[valid])])))
    if len(picks) < count:
        rng = np.random.default_rng(0)
        for index in rng.choice(len(outputs), size=min(len(outputs), count - len(picks)), replace=False):
            picks.append(("Random row", int(index)))
    examples, seen = [], set()
    for reason, index in picks:
        if index in seen or len(examples) >= count:
            continue
        seen.add(index)
        example = local_explanation(explanation, index, X, float(outputs[index]))
        example.update(reason=reason, row_in_sample=index, row_label=str(X.index[index]),
                       error=None if errors is None or not np.isfinite(errors[index]) else float(errors[index]))  # fmt: skip
        examples.append(example)
    return examples


def diagnose(
    *,
    payload: dict[str, Any],
    task_type: str,
    target_column: str,
    reference: pd.DataFrame,
    production: pd.DataFrame,
    schema: SchemaReport,
    kinds: dict[str, tuple[str, str]],
    test_metrics: dict[str, Any],
    config: DiagnosisConfig,
    progress=lambda stage: None,  # type: ignore[no-untyped-def]
) -> dict[str, Any]:
    pipeline = payload["pipeline"]
    label_classes, positive_class = payload.get("label_classes"), payload.get("positive_class")
    drift_cfg = config.drift
    numeric_in, categorical_in = pipeline_input_types(pipeline)
    model_features = [*numeric_in, *categorical_in]
    features = schema.features_to_analyse
    numeric = [f for f in features if kinds[f][0] == "numerical"]

    # -- reference vs production comparison (Phase-4 engine) -------------------------------
    progress("comparison")
    specs = [FeatureSpec(f, "numerical" if kinds[f][0] == "numerical" else "categorical", kinds[f][1]) for f in features]
    drift = analyze_features(specs, reference, production, drift_cfg)
    data_overall = sev.overall([d["severity"] for d in drift], drift_cfg.overall_drift_share)

    # -- predictions, performance, errors ------------------------------------------------------
    progress("predictions")
    X_ref, X_prod = model_inputs(reference, numeric_in, categorical_in), model_inputs(production, numeric_in, categorical_in)
    ref_pred, prod_pred = predict(pipeline, X_ref, task_type), predict(pipeline, X_prod, task_type)
    prediction = prediction_drift(task_type=task_type, label_classes=label_classes, positive_class=positive_class,
                                  reference=ref_pred, production=prod_pred, config=drift_cfg)  # fmt: skip
    performance = errors = None
    if schema.labels_available and target_column in production:
        performance = evaluate(task_type=task_type, pipeline=pipeline, X=X_prod, labels=production[target_column],
                               label_classes=label_classes, positive_class=positive_class, reference_metrics=test_metrics,
                               config=drift_cfg.performance, seed=config.random_seed)  # fmt: skip
        errors = _errors(task_type, production[target_column], prod_pred, label_classes)
        if performance.get("status") == "insufficient_data":
            errors = None

    # -- SHAP ------------------------------------------------------------------------------------
    progress("explanations")
    seed = config.random_seed
    ref_rows, prod_rows = _sample(X_ref, config.shap_sample_rows, seed), _sample(X_prod, config.shap_sample_rows, seed + 1)
    explainer = PipelineExplainer(pipeline, task_type=task_type, label_classes=label_classes, positive_class=positive_class,
                                  background=_sample(X_ref, 200, seed + 2), feature_columns=model_features)  # fmt: skip
    ref_exp, prod_exp = explainer.explain(ref_rows), explainer.explain(prod_rows)
    ref_out, prod_out = explainer.model_output(ref_rows, ref_exp), explainer.model_output(prod_rows, prod_exp)
    additivity = float(max(np.max(np.abs(ref_exp.base_values + ref_exp.values.sum(axis=1) - ref_out)),
                           np.max(np.abs(prod_exp.base_values + prod_exp.values.sum(axis=1) - prod_out))))  # fmt: skip
    ref_importance, prod_importance = global_importance(ref_exp), global_importance(prod_exp)
    shares = {row["feature"]: row["share"] for row in ref_importance}
    for row in prod_importance:
        shares[row["feature"]] = max(shares.get(row["feature"], 0.0), row["share"])
    top = [row["feature"] for row in ref_importance[: config.summary_features]]
    numeric_set = set(numeric_in)
    prod_positions = production.index.get_indexer(prod_rows.index)
    prod_errors = errors[prod_positions] if errors is not None else None
    attribution = _attribution_shift(ref_exp.values, prod_exp.values, ref_exp.feature_names, config.attribution_bootstrap,
                                     config.attribution_min_change, seed, drift_cfg.significance_level)  # fmt: skip
    explanations = {
        "output_space": ref_exp.output_space,
        "explained_class": ref_exp.explained_class,
        "method": "LinearExplainer (interventional)" if explainer.linear else "TreeExplainer (path-dependent TreeSHAP)",
        "reference_rows": len(ref_rows), "production_rows": len(prod_rows),
        "reference_base_value": round(float(np.mean(ref_exp.base_values)), 8),
        "max_additivity_error": additivity,
        "global": {"reference": ref_importance, "production": prod_importance},
        "attribution_shift": attribution,
        "summary": {"reference": summary_points(ref_exp, ref_rows, top, config.summary_points, numeric_set, seed),
                    "production": summary_points(prod_exp, prod_rows, top, config.summary_points, numeric_set, seed)},  # fmt: skip
        "local": _local_examples(task_type, prod_exp, prod_rows, prod_out, prod_errors, config.local_examples),
    }

    # -- analyses --------------------------------------------------------------------------------
    progress("analysis")
    alpha = drift_cfg.significance_level
    missing = analysis.missingness(reference, production, features, errors, alpha)
    outliers = analysis.outliers(reference, production, numeric, config.outlier_iqr_multiplier, alpha)
    ranked_numeric = [f for f in (r["feature"] for r in ref_importance) if f in numeric][: config.correlation_max_features]
    correlations = analysis.correlations(reference, production, ranked_numeric, alpha, config.correlation_change_threshold)
    slices = None
    if errors is not None:
        expected = 1 - prod_pred["proba"].max(axis=1) if task_type == "classification" else None
        slices = analysis.error_slices(production, reference, features, set(numeric), errors, expected=expected,
                                       degraded=bool(performance and performance.get("status") == "degraded"),
                                       bins=config.slice_bins,
                                       min_support=config.slice_min_support, alpha=alpha,
                                       lift_threshold=config.slice_lift_threshold)  # fmt: skip

    # -- issues -----------------------------------------------------------------------------------
    progress("issues")
    issues = build_issues(drift=drift, data_drift_status=data_overall["status"], missing=missing, outliers=outliers,
                          correlations=correlations, slices=slices, attribution=attribution, prediction=prediction,
                          performance=performance, shares=shares, alpha=alpha, high_share=config.high_importance_share,
                          low_share=config.low_importance_share, missing_threshold=drift_cfg.missing_rate_threshold,
                          new_category_threshold=drift_cfg.new_category_share_threshold)  # fmt: skip

    # -- feature-level reports ---------------------------------------------------------------------
    by_feature: dict[str, dict[str, Any]] = {}
    imp_ref = {r["feature"]: r for r in ref_importance}
    imp_prod = {r["feature"]: r for r in prod_importance}
    for row in drift:
        name = row["name"]
        by_feature[name] = {
            "feature": name, "kind": row["kind"], "data_type": row["data_type"],
            "importance": {"reference": imp_ref.get(name), "production": imp_prod.get(name)},
            "attribution_shift": next((a for a in attribution if a["feature"] == name), None),
            "drift": row,
            "missingness": next((m for m in missing["features"] if m["feature"] == name), None),
            "outliers": next((o for o in outliers if o["feature"] == name), None),
            "correlation_changes": [c for c in correlations.get("changes", []) if name in c["features"]][:10],
            "error_slices": [s for s in (slices or {}).get("slices", []) if s["feature"] == name][:15],
            "issues": [i["id"] for i in issues if name in i["features"]],
        }  # fmt: skip

    counts = {level: sum(i["severity"] == level for i in issues) for level in ("critical", "high", "moderate", "low")}
    summary = {
        "issues": len(issues), "by_severity": counts,
        "by_category": {c: sum(i["category"] == c for i in issues) for c in
                        ("data_quality", "distribution_shift", "model_behaviour", "relationship", "performance")},  # fmt: skip
        "top_issues": [{"id": i["id"], "title": i["title"], "severity": i["severity"], "evidence_strength": i["evidence_strength"]} for i in issues[:5]],
        "features_analysed": len(features), "data_drift": data_overall["status"],
        "prediction_drift": prediction["status"],
        "performance": performance["status"] if performance else "unavailable",
        "labels_available": performance is not None,
        "top_features": [r["feature"] for r in ref_importance[:5]],
        "output_space": ref_exp.output_space,
        "reference_rows": len(reference), "production_rows": len(production),
        "notes": NOTES,
    }  # fmt: skip
    return {
        "summary": summary,
        "issues": issues,
        "explanations": explanations,
        "analysis": {
            "drift": [summary_row(d) for d in drift],
            "missingness": missing, "outliers": outliers, "correlations": correlations, "error_slices": slices,
            "prediction": prediction, "performance": performance,
        },  # fmt: skip
        "feature_reports": by_feature,
        "model_features": model_features,
    }
