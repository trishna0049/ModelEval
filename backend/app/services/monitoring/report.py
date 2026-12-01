"""Sequential streams, the four model-health statuses, and the overall report.

The four health dimensions are kept separate on purpose:

* data drift        - input feature distributions changed (reference vs production);
* prediction drift  - the distribution of model outputs changed;
* concept drift     - *evidence* that the feature-target relationship changed. Needs
                      labelled production data. Evidence is (a) a Page-Hinkley alarm on
                      the per-batch error of time-ordered labelled data, or (b) measured
                      degradation while inputs show no drift. Never inferred from feature
                      or prediction drift alone;
* performance       - measured on labelled production data only.

Recommendations are generated from these observations by explicit rules; retraining is
only suggested when performance degradation has actually been measured.
"""

from typing import Any

import numpy as np
import pandas as pd

from app.schemas.monitoring import DriftConfig
from app.services.monitoring.sequential import PageHinkleyConfig, batch_means, page_hinkley
from app.services.monitoring.severity import rank


def order_production(frame: pd.DataFrame, order_column: str | None, numeric: bool) -> tuple[pd.DataFrame, pd.Series | None]:
    if not order_column:
        return frame.reset_index(drop=True), None
    if numeric:
        key = pd.to_numeric(frame[order_column], errors="coerce")
    else:
        key = pd.to_datetime(frame[order_column], errors="coerce", utc=True, format="mixed")
    ordered = frame.assign(__order__=key).sort_values("__order__", kind="stable", na_position="last")
    return ordered.drop(columns="__order__").reset_index(drop=True), ordered["__order__"].reset_index(drop=True)


def _stream(
    name: str,
    values: np.ndarray,
    reference_mean: float,
    reference_sd: float,
    config: DriftConfig,
    order_values: pd.Series | None,
) -> dict[str, Any] | None:
    if not np.isfinite(reference_sd) or reference_sd <= 0:
        return None
    seq = config.sequential
    means, bounds = batch_means(values, seq.batch_size)
    standardised = (means - reference_mean) / reference_sd
    result = page_hinkley(standardised, PageHinkleyConfig(seq.delta, seq.threshold, seq.min_batches))
    detections = []
    for batch, direction in zip(result.detections, result.directions, strict=True):
        start, end = bounds[batch]
        marker = None
        if order_values is not None:
            value = order_values.iloc[end - 1]
            marker = None if pd.isna(value) else str(value)
        detections.append({"batch": batch, "start_row": start, "end_row": end, "order_value": marker,
                           "direction": direction})  # fmt: skip
    return {
        "name": name,
        "batch_values": [None if not np.isfinite(v) else round(float(v), 5) for v in standardised],
        "statistic": [round(max(u, d), 5) for u, d in zip(result.statistic_up, result.statistic_down, strict=True)],
        "detections": detections,
        "sufficient": result.sufficient,
    }


def sequential_analysis(
    *,
    production: pd.DataFrame,
    order_values: pd.Series | None,
    numeric_features: list[str],
    reference: pd.DataFrame,
    extra_streams: dict[str, tuple[np.ndarray, float, float]],
    config: DriftConfig,
) -> dict[str, Any]:
    seq = config.sequential
    n_batches = len(batch_means(np.zeros(len(production)), seq.batch_size)[1]) if len(production) else 0
    streams = []
    for name in numeric_features:
        ref = pd.to_numeric(reference[name], errors="coerce").to_numpy(dtype=float)
        ref = ref[np.isfinite(ref)]
        if ref.size < 2:
            continue
        values = pd.to_numeric(production[name], errors="coerce").to_numpy(dtype=float)
        stream = _stream(name, values, float(ref.mean()), float(ref.std(ddof=1)), config, order_values)
        if stream:
            streams.append(stream)
    for name, (values, mean, sd) in extra_streams.items():
        stream = _stream(name, values, mean, sd, config, order_values)
        if stream:
            stream["kind"] = "model"
            streams.append(stream)
    sufficient = n_batches >= seq.min_batches
    return {
        "enabled": True,
        "order": f"column '{seq.order_column}'" if seq.order_column else "file row order (confirmed by user)",
        "batch_size": seq.batch_size,
        "batches": n_batches,
        "sufficient": sufficient,
        "noise_sd": round(1 / np.sqrt(seq.batch_size), 5),
        "config": seq.model_dump(),
        "streams": streams,
        "affected": [s["name"] for s in streams if s["detections"]],
        "note": (
            "Page-Hinkley looks for changes in the batch mean within the ordered production "
            "data (in reference standard deviations). It does not compare against the "
            "reference dataset and assumes rows are in time order."
            + ("" if sufficient else f" Only {n_batches} batches; at least {seq.min_batches} are needed.")
        ),
    }


# ---------------------------------------------------------------------------
# Health and report
# ---------------------------------------------------------------------------


def concept_drift(
    performance: dict[str, Any] | None,
    data_status: str,
    sequential: dict[str, Any] | None,
) -> dict[str, Any]:
    if not performance:
        return {"status": "unavailable",
                "reason": "No ground-truth labels: the feature-target relationship cannot be assessed."}  # fmt: skip
    if performance.get("status") == "insufficient_data":
        return {"status": "insufficient_data", "reason": performance.get("message")}
    evidence: list[str] = []
    error_stream = next((s for s in (sequential or {}).get("streams", []) if s["name"] == "prediction_error"), None)
    if error_stream and error_stream["sufficient"] and error_stream["detections"]:
        first = error_stream["detections"][0]
        evidence.append(
            f"Page-Hinkley detected a change in the per-batch prediction error at batch {first['batch']} "
            f"(rows {first['start_row']}-{first['end_row']})."
        )
    degraded = performance.get("status") == "degraded"
    if degraded and data_status in ("no_drift",):
        evidence.append("Performance degraded although the input features show no drift.")
    if evidence:
        return {"status": "evidence", "reason": " ".join(evidence)}
    if degraded:
        return {"status": "inconclusive",
                "reason": "Performance degraded together with input drift; covariate shift alone could explain it."}  # fmt: skip
    if error_stream is None:
        return {"status": "no_evidence",
                "reason": "Labelled performance is not worse. Enable sequential detection with time-ordered labelled data to look for changes over time."}  # fmt: skip
    return {"status": "no_evidence", "reason": "No change detected in labelled performance or its per-batch error."}


def build_report(
    *,
    model: dict[str, Any],
    schema: dict[str, Any],
    features: list[dict[str, Any]],
    data_overall: dict[str, Any],
    prediction: dict[str, Any] | None,
    prediction_unavailable_reason: str | None,
    performance: dict[str, Any] | None,
    sequential: dict[str, Any] | None,
    config: DriftConfig,
) -> dict[str, Any]:
    drifted = [f for f in features if f.get("practical_drift")]
    significant = [f for f in features if f.get("significant")]
    high = [f["name"] for f in features if rank(f.get("severity")) >= rank("high")]
    negligible = [f["name"] for f in features if f.get("status") == "significant_negligible"]
    insufficient = [f["name"] for f in features if f.get("status") == "insufficient_data"]
    new_categories = [f["name"] for f in features if f.get("new_category_flag")]
    missing_shift = [f["name"] for f in features if f.get("missing_rate_flag")]
    sequential_hits = [s for s in (sequential or {}).get("streams", []) if s["detections"] and s["sufficient"]]

    data_health = {
        "status": data_overall["status"],
        "severity": data_overall["severity"],
        "evidence": (
            f"{len(drifted)} of {data_overall['analysed']} analysed features drifted"
            + (f"; high or critical: {', '.join(high)}" if high else "")
            + "."
            if data_overall["analysed"]
            else "No feature had enough data to analyse."
        ),
    }
    if prediction is None:
        prediction_health = {"status": "unavailable", "severity": None, "evidence": prediction_unavailable_reason}
    else:
        outputs = ", ".join(f"{o['name']} ({o['severity'] or 'n/a'})" for o in prediction["outputs"])
        prediction_health = {"status": prediction["status"], "severity": prediction["severity"],
                             "evidence": f"Model outputs compared: {outputs}."}  # fmt: skip
    if performance is None:
        performance_health = {"status": "unavailable",
                              "evidence": "No ground-truth labels in the production data. Performance is not estimated from drift."}  # fmt: skip
    elif performance["status"] == "insufficient_data":
        performance_health = {"status": "insufficient_data", "evidence": performance.get("message")}
    else:
        performance_health = {"status": performance["status"], "evidence": performance.get("reason")}
    concept = concept_drift(performance, data_overall["status"], sequential)

    recommendations: list[dict[str, str]] = []

    def recommend(kind: str, text: str) -> None:
        recommendations.append({"kind": kind, "text": text})

    if schema.get("status") == "incompatible":
        recommend("schema", "Resolve the schema issues (" + "; ".join(schema.get("issues", [])[:3])
                  + ") before relying on this report; only compatible features were analysed.")  # fmt: skip
    if missing_shift:
        recommend("data_quality", f"Missing values changed noticeably in {', '.join(missing_shift[:8])}; check the upstream data pipeline.")
    if new_categories:
        recommend("data_quality", f"New categories appeared in {', '.join(new_categories[:8])}. The model treats unseen "
                  "categories as infrequent/unknown; confirm they are valid values.")  # fmt: skip
    if insufficient:
        recommend("sample_size", f"{len(insufficient)} feature(s) had too little data for a reliable comparison; "
                  "collect more production data before drawing conclusions.")  # fmt: skip
    if performance_health["status"] == "degraded":
        recommend("performance", "Measured performance has degraded. Investigate the drifted features"
                  + (f" ({', '.join(f['name'] for f in drifted[:6])})" if drifted else "")
                  + " and the labelled errors; retraining on recent labelled data is a candidate remedy once the cause is understood.")  # fmt: skip
    elif data_health["status"] == "drift" and performance_health["status"] == "unavailable":
        recommend("labels", "Inputs have drifted but performance cannot be measured. Collect ground-truth labels for "
                  "recent production data; drift alone does not show that the model got worse.")  # fmt: skip
    elif data_health["status"] in ("drift", "minor_drift") and performance_health["status"] == "stable":
        recommend("monitor", "Inputs changed but labelled performance is stable; keep monitoring and review the drifted features.")
    if prediction_health["status"] == "drift" and data_health["status"] == "no_drift":
        recommend("investigate", "Predictions shifted without detected input drift. Check excluded/identifier features and "
                  "differences in how production data is prepared.")  # fmt: skip
    if concept["status"] == "evidence":
        recommend("concept", "There is evidence the feature-target relationship changed: " + concept["reason"])
    if sequential_hits:
        first = min((d for s in sequential_hits for d in s["detections"]), key=lambda d: d["batch"])
        where = f" around {first['order_value']}" if first.get("order_value") else f" around rows {first['start_row']}-{first['end_row']}"
        recommend("sequential", f"Sequential detection found changes within the production period{where} in "
                  f"{', '.join(s['name'] for s in sequential_hits[:6])}; review what changed at that time.")  # fmt: skip
    if negligible and len(negligible) >= 3:
        recommend("info", f"{len(negligible)} feature(s) differ statistically but negligibly in practice; no action needed.")
    if not recommendations:
        recommend("ok", "No meaningful drift or degradation was detected. Continue monitoring on a regular schedule.")

    assessment = {
        "no_drift": "No meaningful input drift.",
        "minor_drift": "Minor input drift in a few features.",
        "drift": "Material input drift.",
        "insufficient_data": "Not enough data to assess input drift.",
    }[data_health["status"]]
    if performance_health["status"] == "degraded":
        assessment += " Measured performance has degraded."
    elif performance_health["status"] == "unavailable":
        assessment += " Performance not measured (no labels)."
    else:
        assessment += f" Performance {performance_health['status'].replace('_', ' ')}."

    return {
        "model": model,
        "features_analysed": data_overall["analysed"],
        "features_with_drift": len(drifted),
        "features_significant": len(significant),
        "high_severity_features": high,
        "insufficient_features": insufficient,
        "new_category_features": new_categories,
        "missing_rate_features": missing_shift,
        "schema_status": schema.get("status"),
        "data_drift": data_health,
        "prediction_drift": prediction_health,
        "concept_drift": concept,
        "performance": performance_health,
        "overall_severity": data_overall["severity"],
        "overall_assessment": assessment,
        "recommendations": recommendations,
        "methods": {
            "numerical": [m for m in ("ks" if config.methods.ks else None, "psi",
                                      "jensen_shannon" if config.methods.jensen_shannon else None) if m],
            "categorical": [m for m in ("chi_square" if config.methods.chi_square else None, "psi",
                                        "jensen_shannon" if config.methods.jensen_shannon else None) if m],
            "multiple_testing": config.multiple_testing,
            "sequential": "page_hinkley" if config.sequential.enabled else None,
        },
    }
