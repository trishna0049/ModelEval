"""Suspected-issue rules.

Every issue is derived from a specific, recorded measurement and carries:
description, affected features, evidence, severity (+ the rule that produced it), evidence
strength (+ its basis), a recommended investigation and caveats.

Evidence strength (never a probability or "confidence %")
* ``strong``   - directly observed facts with at least 30 affected rows (e.g. values never
                 seen in the reference data), or a test significant at BH-adjusted
                 q < alpha / 10 with at least 500 rows on each side;
* ``moderate`` - a test significant at q < alpha, or an inference combining two measured
                 facts (e.g. degradation measured while inputs are stable);
* candidates without statistical support (q >= alpha, too few rows) are *not* reported.

Severity
1. A magnitude band per issue type (thresholds listed in ``BANDS``) gives low, moderate,
   high or critical.
2. Model reliance adjusts it: if the feature's SHAP share (max of reference/production) is
   >= ``high_share`` the severity rises one level; if it is < ``low_share`` it drops one
   level (never below low). Issues not tied to a feature are not adjusted.

Attribution (SHAP share) shifts are only reported alongside detected input drift: for a
fixed model, attributions are a deterministic function of the inputs.

Nothing here infers concept drift from distribution changes: a possible change in the
feature-target relationship is only raised when degradation has been *measured* on
labelled data while inputs show no material drift.
"""

from typing import Any

import numpy as np

from app.services.monitoring.severity import rank

LEVELS = ("low", "moderate", "high", "critical")

# Lower bounds of low / moderate / high / critical for each issue type's magnitude.
BANDS: dict[str, tuple[float, float, float, float]] = {
    "missingness_increase": (0.05, 0.10, 0.20, 0.40),  # absolute change in missing fraction
    "new_categories": (0.01, 0.05, 0.15, 0.30),  # production share of unseen categories
    "out_of_range": (0.01, 0.05, 0.20, 0.50),  # production share outside reference min/max
    "outlier_increase": (0.02, 0.05, 0.10, 0.25),  # absolute change in Tukey-outlier fraction
    "attribution_shift": (0.05, 0.10, 0.20, 0.35),  # absolute change in SHAP share
    "correlation_change": (0.30, 0.50, 0.70, 0.90),  # absolute change in Pearson r
    "error_concentration": (1.5, 2.0, 3.0, 5.0),  # error lift inside the slice vs elsewhere
    "performance_degradation": (0.02, 0.05, 0.10, 0.20),  # drop in a 0-1 score / relative error increase
}


def band(issue_type: str, magnitude: float) -> str | None:
    thresholds = BANDS[issue_type]
    level = None
    for name, bound in zip(LEVELS, thresholds, strict=True):
        if magnitude >= bound:
            level = name
    return level


def adjust(level: str, share: float | None, high_share: float, low_share: float) -> tuple[str, str]:
    index = LEVELS.index(level)
    if share is None:
        return level, f"{level} by magnitude"
    if share >= high_share:
        new = LEVELS[min(index + 1, len(LEVELS) - 1)]
        return new, f"{level} by magnitude, raised to {new}: the model relies heavily on it (SHAP share {share:.1%})"
    if share < low_share:
        new = LEVELS[max(index - 1, 0)]
        return new, f"{level} by magnitude, lowered to {new}: the model barely uses it (SHAP share {share:.1%})"
    return level, f"{level} by magnitude (SHAP share {share:.1%})"


def strength(q: float | None, n_min: int, alpha: float) -> tuple[str | None, str]:
    if q is None:
        return None, "no valid test"
    if q < alpha / 10 and n_min >= 500:
        return "strong", f"BH-adjusted p = {q:.2g} (< {alpha / 10:g}) with ≥ 500 rows per side"
    if q < alpha:
        return "moderate", f"BH-adjusted p = {q:.2g} (< {alpha:g})"
    return None, f"not significant (BH-adjusted p = {q:.2g})"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


class IssueBuilder:
    def __init__(self, shares: dict[str, float], alpha: float, high_share: float, low_share: float) -> None:
        self.shares = shares
        self.alpha = alpha
        self.high_share = high_share
        self.low_share = low_share
        self.issues: list[dict[str, Any]] = []

    def share(self, features: list[str]) -> float | None:
        values = [self.shares[f] for f in features if f in self.shares]
        return max(values) if values else None

    def add(self, *, issue_type: str, category: str, title: str, description: str, features: list[str],
            evidence: list[dict[str, Any]], magnitude: float | None, level: str | None, strength_level: str,
            strength_basis: str, recommendation: str, caveats: list[str], statistics: dict[str, Any] | None = None,
            adjust_by_importance: bool = True) -> None:  # fmt: skip
        if level is None and magnitude is not None:
            level = band(issue_type, magnitude)
        if level is None:
            return
        basis = f"{level} by magnitude"
        if adjust_by_importance and features:
            level, basis = adjust(level, self.share(features), self.high_share, self.low_share)
        self.issues.append({
            "id": f"{issue_type}:{'|'.join(features) or 'model'}",
            "type": issue_type, "category": category, "title": title, "description": description,
            "features": features, "evidence": evidence, "statistics": statistics or {},
            "severity": level, "severity_basis": basis,
            "evidence_strength": strength_level, "evidence_basis": strength_basis,
            "recommendation": recommendation, "caveats": caveats,
            "model_reliance": self.share(features) if features else None,
        })  # fmt: skip

    def sorted(self) -> list[dict[str, Any]]:
        order = {"strong": 0, "moderate": 1}
        return sorted(self.issues, key=lambda i: (-rank(i["severity"]), order.get(i["evidence_strength"], 2), i["type"]))


def build_issues(*, drift: list[dict[str, Any]], data_drift_status: str, missing: dict[str, Any], outliers: list[dict[str, Any]],
                 correlations: dict[str, Any], slices: dict[str, Any] | None, attribution: list[dict[str, Any]],
                 prediction: dict[str, Any] | None, performance: dict[str, Any] | None, shares: dict[str, float],
                 alpha: float, high_share: float, low_share: float, missing_threshold: float,
                 new_category_threshold: float) -> list[dict[str, Any]]:  # fmt: skip
    b = IssueBuilder(shares, alpha, high_share, low_share)

    # -- Data quality: missingness -----------------------------------------------------
    co_missing = missing.get("co_missing", [])
    error_assoc = {e["feature"]: e for e in missing.get("error_association", [])}
    for row in missing["features"]:
        change = row["change"] or 0
        if change < missing_threshold:
            continue
        level_strength, basis = strength(row["adjusted_p_value"], min(row["reference_rows"], row["production_rows"]), alpha)
        if level_strength is None:
            continue
        feature = row["feature"]
        evidence = [{"label": "Missing values", "reference": _pct(row["reference_rate"]), "production": _pct(row["production_rate"]),
                     "detail": f"{row['production_missing']:,} of {row['production_rows']:,} production rows"}]  # fmt: skip
        partners = [p for p in co_missing if feature in p["features"]]
        for pair in partners[:3]:
            other = next(f for f in pair["features"] if f != feature)
            evidence.append({"label": f"Missing together with {other}", "reference": None, "production": f"phi {pair['phi']}",
                             "detail": f"{pair['rows_missing_both']:,} rows missing both"})  # fmt: skip
        if feature in error_assoc:
            e = error_assoc[feature]
            evidence.append({"label": "Model error", "reference": None,
                             "production": f"{e['error_when_missing']:.3g} when missing vs {e['error_when_present']:.3g} when present",
                             "detail": f"{e['rows_missing']:,} labelled rows with the value missing"})  # fmt: skip
        b.add(
            issue_type="missingness_increase", category="data_quality",
            title=f"Missing values increased in {feature}",
            description=f"An observed data-quality change: {feature} is missing in {_pct(row['production_rate'])} of production rows "
                        f"versus {_pct(row['reference_rate'])} in the reference data.",
            features=[feature], evidence=evidence, magnitude=change, level=None,
            strength_level=level_strength, strength_basis=basis,
            statistics={"test": "two-proportion" , "p_value": row["p_value"], "adjusted_p_value": row["adjusted_p_value"]},
            recommendation=f"Investigate the upstream pipeline that produces {feature}: recent ETL or schema changes, failed joins, "
                           "optional form fields or a source outage. Check whether the missing rows cluster in time or in a segment"
                           + (" — it is missing together with other features, which points to a shared source." if partners else "."),
            caveats=["The model fills missing values with the training median/most frequent value, so these rows are scored on an imputed value."],
        )  # fmt: skip

    # -- Data quality: new categories & out-of-range values ------------------------------
    for row in drift:
        share = row.get("new_category_share") or 0
        if row.get("new_category_count") and share >= new_category_threshold:
            count = round(share * row["production_size"])
            b.add(
                issue_type="new_categories", category="data_quality",
                title=f"Unseen categories in {row['name']}",
                description=f"{row['new_category_count']} categor{'y' if row['new_category_count'] == 1 else 'ies'} of {row['name']} appear in production "
                            f"but never in the reference data ({_pct(share)} of production values).",
                features=[row["name"]],
                evidence=[{"label": "Share of production values unseen in reference", "reference": "0%", "production": _pct(share),
                           "detail": f"≈ {count:,} rows"}],  # fmt: skip
                magnitude=share, level=None,
                strength_level="strong" if count >= 30 else "moderate", strength_basis=f"directly observed in ≈ {count:,} rows",
                recommendation="Confirm whether the new values are legitimate (new product, renamed code, typo or encoding change) "
                               "and whether they should map onto existing categories.",
                caveats=["The model has no learned effect for unseen categories; it treats them as infrequent/unknown."],
            )  # fmt: skip
    for row in outliers:
        share = row.get("out_of_range_share") or 0
        if share >= BANDS["out_of_range"][0] and row["out_of_range_count"] >= 5:
            ratio = row.get("scale_ratio")
            unit_hint = ratio is not None and ratio > 0 and abs(np.log10(ratio)) >= 1.5
            b.add(
                issue_type="out_of_range", category="data_quality",
                title=f"Values outside the reference range in {row['feature']}",
                description=f"{_pct(share)} of production values of {row['feature']} fall outside the reference range "
                            f"[{row['reference_min']:.4g}, {row['reference_max']:.4g}]"
                            + (f"; the typical magnitude changed by a factor of about {ratio:.3g}, which may indicate a unit or scale change." if unit_hint else "."),
                features=[row["feature"]],
                evidence=[{"label": "Outside reference range", "reference": "0%", "production": _pct(share),
                           "detail": f"{row['out_of_range_count']:,} rows; production range [{row['production_min']:.4g}, {row['production_max']:.4g}]"},
                          {"label": "Median", "reference": f"{row['reference_median']:.4g}", "production": f"{row['production_median']:.4g}", "detail": None}],  # fmt: skip
                magnitude=share, level=None,
                strength_level="strong" if row["out_of_range_count"] >= 30 else "moderate",
                strength_basis=f"directly observed in {row['out_of_range_count']:,} rows",
                recommendation=("Check for a unit, currency or scaling change in the source of this feature. " if unit_hint else "")
                               + "Review the out-of-range rows; tree models extrapolate flat beyond the training range.",
                caveats=["A value outside the reference range is not necessarily wrong; the population may have genuinely widened."],
            )  # fmt: skip
        change = row.get("change") or 0
        ref_rate = row.get("reference_rate") or 0
        if change >= BANDS["outlier_increase"][0] and row.get("production_rate", 0) >= 2 * ref_rate:
            level_strength, basis = strength(row.get("adjusted_p_value"), min(row["reference_rows"], row["production_rows"]), alpha)
            if level_strength:
                b.add(
                    issue_type="outlier_increase", category="data_quality",
                    title=f"More outliers in {row['feature']}",
                    description=f"{_pct(row['production_rate'])} of production values of {row['feature']} lie outside the reference "
                                f"Tukey fences [{row['fence_low']:.4g}, {row['fence_high']:.4g}] versus {_pct(ref_rate)} in the reference data.",
                    features=[row["feature"]],
                    evidence=[{"label": "Outlier rate (reference fences)", "reference": _pct(ref_rate), "production": _pct(row["production_rate"]),
                               "detail": f"{row['production_outliers']:,} production rows"}],  # fmt: skip
                    magnitude=change, level=None, strength_level=level_strength, strength_basis=basis,
                    statistics={"test": "two-proportion", "p_value": row["p_value"], "adjusted_p_value": row["adjusted_p_value"]},
                    recommendation="Inspect the extreme rows for data-entry, sensor or parsing errors before treating them as real.",
                    caveats=["Outliers can be valid extreme observations."],
                )  # fmt: skip

    # -- Distribution shift (from the drift engine) ----------------------------------------
    for row in drift:
        if row.get("status") != "drift" or rank(row.get("severity")) < rank("low"):
            continue
        level_strength, basis = strength(row.get("adjusted_p_value"), min(row["reference_size"], row["production_size"]), alpha)
        if level_strength is None:
            continue
        evidence = [{"label": "PSI", "reference": None, "production": f"{row['psi']:.3f}", "detail": f"Phase-4 severity {row['severity']}"}]
        if row.get("ks_statistic") is not None:
            evidence.append({"label": "KS statistic", "reference": None, "production": f"{row['ks_statistic']:.3f}", "detail": None})
        if row.get("js_divergence") is not None:
            evidence.append({"label": "Jensen-Shannon divergence", "reference": None, "production": f"{row['js_divergence']:.3f}", "detail": None})
        if row.get("mean_shift_sd") is not None:
            evidence.append({"label": "Mean shift", "reference": None, "production": f"{row['mean_shift_sd']:+.2f} SD",
                             "detail": f"SD ratio {row.get('std_ratio')}"})  # fmt: skip
        b.add(
            issue_type="distribution_shift", category="distribution_shift",
            title=f"Distribution of {row['name']} shifted",
            description=f"The production distribution of {row['name']} differs from the reference data ({row['explanation']})",
            features=[row["name"]], evidence=evidence, magnitude=None, level=row["severity"],
            strength_level=level_strength, strength_basis=basis,
            statistics={"test": row.get("primary_test"), "p_value": row.get("p_value"), "adjusted_p_value": row.get("adjusted_p_value")},
            recommendation=f"Investigate whether the population or the way {row['name']} is collected changed (new segments, seasonality, "
                           "instrumentation). Measure performance on labelled production data before acting.",
            caveats=["Input drift does not by itself show that predictions are wrong or that the feature-target relationship changed."],
        )  # fmt: skip

    # -- Model behaviour: attribution and prediction shift ----------------------------------
    # For a fixed model, SHAP values are a deterministic function of the inputs, so the
    # attribution distribution can only change if the input distribution did. Without
    # detected input drift an apparent attribution change is treated as sampling noise.
    attribution_supported = data_drift_status in ("drift", "minor_drift")
    for row in attribution:
        if not row.get("significant") or not attribution_supported:
            continue
        b.add(
            issue_type="attribution_shift", category="model_behaviour",
            title=f"The model's reliance on {row['feature']} changed",
            description=f"{row['feature']} accounts for {_pct(row['production_share'])} of the mean |SHAP| attribution in production "
                        f"versus {_pct(row['reference_share'])} in the reference data.",
            features=[row["feature"]],
            evidence=[{"label": "SHAP share", "reference": _pct(row["reference_share"]), "production": _pct(row["production_share"]),
                       "detail": f"{row['interval_level']:.2%} bootstrap interval of the change (Bonferroni across features): "
                                 f"{row['ci'][0] * 100:+.1f} to {row['ci'][1] * 100:+.1f} pp"}],  # fmt: skip
            magnitude=abs(row["change"]), level=None, strength_level="moderate",
            strength_basis=f"bootstrap interval of the change excludes zero ({row['resamples']} resamples, {row['rows']} rows per side)",
            recommendation=f"Look at how the values of {row['feature']} changed (see its distribution) — the model is fixed, so a "
                           "change in attribution follows from changed inputs.",
            caveats=["SHAP explains the model's output, not real-world causes.", "The model itself did not change; only its inputs did."],
            adjust_by_importance=False,
        )  # fmt: skip
    if prediction and prediction.get("status") == "drift":
        b.add(
            issue_type="prediction_shift", category="model_behaviour", title="Prediction distribution shifted",
            description="The distribution of the model's outputs on production data differs from the reference data.",
            features=[],
            evidence=[{"label": o["name"], "reference": None, "production": f"PSI {o['psi']:.3f}" if o.get("psi") is not None else "—",
                       "detail": f"severity {o.get('severity')}"} for o in prediction.get("outputs", [])],  # fmt: skip
            magnitude=None, level=prediction.get("severity") if prediction.get("severity") in LEVELS else None,
            strength_level="moderate", strength_basis="significant change in the model-output distribution (BH-adjusted)",
            recommendation="Check whether the shift is explained by the drifted inputs or by a genuine change in base rates; "
                           "confirm with labels before concluding the model is wrong.",
            caveats=["A prediction shift can happen with unchanged accuracy (e.g. the true positive rate changed)."],
        )  # fmt: skip

    # -- Correlation structure ----------------------------------------------------------------
    for pair in correlations.get("changes", []):
        if not pair.get("flagged"):
            continue
        level_strength, basis = strength(pair["adjusted_p_value"], min(pair["reference_n"], pair["production_n"]), alpha)
        if level_strength is None:
            continue
        a, c = pair["features"]
        b.add(
            issue_type="correlation_change", category="relationship",
            title=f"Correlation between {a} and {c} changed",
            description=f"The Pearson correlation of {a} and {c} is {pair['production_r']:+.2f} in production versus "
                        f"{pair['reference_r']:+.2f} in the reference data.",
            features=[a, c],
            evidence=[{"label": "Pearson r", "reference": f"{pair['reference_r']:+.3f}", "production": f"{pair['production_r']:+.3f}",
                       "detail": f"n = {pair['reference_n']:,} / {pair['production_n']:,}"}],  # fmt: skip
            magnitude=abs(pair["change"]), level=None, strength_level=level_strength, strength_basis=basis,
            statistics={"test": "Fisher z (independent correlations)", "p_value": pair["p_value"], "adjusted_p_value": pair["adjusted_p_value"]},
            recommendation=f"Check whether {a} or {c} is now produced differently (a broken derivation, a changed definition, or a new "
                           "data source for one of them).",
            caveats=["Correlation is association, not causation.", "A change in correlation does not show the target relationship changed."],
        )  # fmt: skip

    # -- Performance, error concentration, possible concept change ---------------------------
    if performance and performance.get("status") == "degraded":
        reference, value = performance.get("reference_value"), performance.get("primary_value")
        lower_better = performance.get("lower_is_better")
        drop = ((value - reference) / reference if reference else 0) if lower_better else (reference - value)
        b.add(
            issue_type="performance_degradation", category="performance",
            title=f"Measured performance degraded ({performance['primary_metric']})",
            description=f"On {performance['labelled_rows']:,} labelled production rows, {performance['primary_metric']} is {value:.4f} "
                        f"versus {reference:.4f} on the held-out test split at training time.",
            features=[],
            evidence=[{"label": c["metric"], "reference": f"{c['reference']:.4g}", "production": f"{c['production']:.4g}", "detail": None}
                      for c in performance.get("comparison", [])[:6]],  # fmt: skip
            magnitude=drop, level=None,
            strength_level="strong" if performance["labelled_rows"] >= 1000 else "moderate",
            strength_basis="measured on labelled data; the 95% bootstrap interval lies on the worse side of the reference",
            recommendation="Review the error slices below to see where errors concentrate, then the drifted features. Retraining on recent "
                           "labelled data is a candidate remedy once the cause is understood.",
            caveats=["Label quality problems can also lower measured performance."],
        )  # fmt: skip
        if data_drift_status in ("no_drift", "minor_drift"):
            b.add(
                issue_type="possible_concept_change", category="relationship",
                title="Possible change in the feature-target relationship",
                description="Performance degraded on labelled production data although the model's inputs show no material drift. "
                            "This pattern is consistent with a change in how the target relates to the features.",
                features=[],
                evidence=[{"label": "Input drift", "reference": None, "production": data_drift_status.replace("_", " "), "detail": None},
                          {"label": performance["primary_metric"], "reference": f"{reference:.4f}", "production": f"{value:.4f}", "detail": None}],  # fmt: skip
                magnitude=None, level="high", strength_level="moderate",
                strength_basis="inferred from two measurements: degraded labelled performance and stable inputs",
                recommendation="Verify label quality and definition changes first; then compare recent labelled data with the training "
                               "data in the segments where errors concentrate.",
                caveats=["This is evidence, not proof: unmonitored features or label errors can produce the same pattern."],
                adjust_by_importance=False,
            )  # fmt: skip
    if slices:
        seen: set[str] = set()
        for row in slices.get("slices", []):
            if not row.get("flagged") or row["feature"] in seen:
                continue
            seen.add(row["feature"])
            level_strength, basis = strength(row["adjusted_p_value"], row["rows"], alpha)
            if level_strength is None:
                continue
            expected_kind = row["baseline_kind"]
            b.add(
                issue_type="error_concentration", category="performance",
                title=f"Errors concentrate where {row['feature']} {row['slice']}",
                description=f"Among labelled production rows with {row['feature']} {row['slice']} ({_pct(row['share'])} of rows), the "
                            f"{slices['metric']} is {row['error']:.3g} versus {row['baseline']:.3g} ({expected_kind}), {row['lift']:.2f}x.",
                features=[row["feature"]],
                evidence=[{"label": slices["metric"].capitalize(), "reference": f"{row['baseline']:.3g} ({expected_kind})",
                           "production": f"{row['error']:.3g} (observed)", "detail": f"{row['rows']:,} rows"}],  # fmt: skip
                magnitude=row["lift"], level=None, strength_level=level_strength, strength_basis=basis,
                statistics={"test": "observed vs model-expected errors (one-sided)" if slices["metric"] == "error rate" else "Welch t-test",
                            "p_value": row["p_value"], "adjusted_p_value": row["adjusted_p_value"]},  # fmt: skip
                recommendation=f"Review labelled rows where {row['feature']} {row['slice']}: check their labels, whether this segment is "
                               "represented in the training data, and features correlated with it.",
                caveats=["An association between a segment and errors does not show the feature causes them; correlated features may be responsible.",
                         *(["The expected error comes from the model's own probabilities, so a poorly calibrated model can distort this comparison."]
                           if slices["metric"] == "error rate" else [])],
            )  # fmt: skip
    return b.sorted()
