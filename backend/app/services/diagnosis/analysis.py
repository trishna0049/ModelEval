"""Diagnostic analyses: missingness, outliers, correlation structure and error slices.

All comparisons are reference vs production on the same features. Every family of tests
in a run is corrected with Benjamini-Hochberg. Results describe associations observed in
the data; none of them establishes a cause.

* Missingness: two-proportion z-test of the missing rate (Fisher's exact test when any
  expected count is below 5); co-missingness = phi correlation of missing indicators in
  production; association of missingness with model error (labelled data only).
* Outliers: Tukey fences from the *reference* quartiles (Q1 - k*IQR, Q3 + k*IQR) applied to
  both samples; out-of-range = production values outside the reference min/max.
* Correlation: Pearson correlation per numerical feature pair in each sample; the change
  is tested with Fisher's z for independent correlations,
  ``z = (atanh r_ref - atanh r_prod) / sqrt(1/(n_ref-3) + 1/(n_prod-3))``.
* Error slices (labelled production data): rows grouped by reference-quantile bins
  (numerical) or categories.
  - Classification: each slice's observed errors are compared with the errors the model
    itself expects from its probabilities (1 - p(predicted class)), rescaled so that the
    expected total equals the observed total over all labelled rows; one-sided normal
    approximation to the Poisson-binomial. Every model has naturally hard regions, so
    comparing slices with each other would flag those even when nothing is wrong; the
    model's own per-row expectation accounts for them. The global rescaling removes
    overall miscalibration and uniform degradation (reported separately), so only errors
    *concentrated* in a slice are flagged.
  - Regression (no per-row uncertainty): slice mean absolute error vs the rest of the
    rows (Welch's t-test); slices are only flagged when degradation was measured.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.services.monitoring.stats import benjamini_hochberg


def _r(value: float | None, digits: int = 6) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def proportion_test(x1: int, n1: int, x2: int, n2: int) -> float | None:
    """Two-sided p-value for equal proportions (Fisher exact when counts are small)."""
    if n1 == 0 or n2 == 0:
        return None
    pooled = (x1 + x2) / (n1 + n2)
    expected = [n1 * pooled, n1 * (1 - pooled), n2 * pooled, n2 * (1 - pooled)]
    if min(expected) < 5:
        return float(scipy_stats.fisher_exact([[x1, n1 - x1], [x2, n2 - x2]])[1])
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (x1 / n1 - x2 / n2) / se
    return float(2 * scipy_stats.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# Missingness
# ---------------------------------------------------------------------------


def missingness(reference: pd.DataFrame, production: pd.DataFrame, features: list[str],
                errors: np.ndarray | None, alpha: float) -> dict[str, Any]:  # fmt: skip
    rows = []
    for feature in features:
        ref_missing, prod_missing = int(reference[feature].isna().sum()), int(production[feature].isna().sum())
        n_ref, n_prod = len(reference), len(production)
        rows.append({
            "feature": feature,
            "reference_missing": ref_missing, "reference_rows": n_ref,
            "production_missing": prod_missing, "production_rows": n_prod,
            "reference_rate": _r(ref_missing / n_ref if n_ref else 0),
            "production_rate": _r(prod_missing / n_prod if n_prod else 0),
            "change": _r((prod_missing / n_prod if n_prod else 0) - (ref_missing / n_ref if n_ref else 0)),
            "p_value": proportion_test(ref_missing, n_ref, prod_missing, n_prod),
        })  # fmt: skip
    for row, q in zip(rows, benjamini_hochberg([r["p_value"] for r in rows]), strict=True):
        row["adjusted_p_value"] = q
        row["significant"] = q is not None and q < alpha

    # Co-missingness: features that tend to be missing together in production.
    missing_cols = [r["feature"] for r in rows if r["production_missing"] > 0]
    pairs = []
    if len(missing_cols) >= 2:
        indicators = production[missing_cols].isna().astype(float)
        phi = indicators.corr().to_numpy()
        for i in range(len(missing_cols)):
            for j in range(i + 1, len(missing_cols)):
                if np.isfinite(phi[i, j]) and phi[i, j] >= 0.5:
                    both = int((indicators.iloc[:, i] * indicators.iloc[:, j]).sum())
                    pairs.append({"features": [missing_cols[i], missing_cols[j]], "phi": _r(phi[i, j], 4), "rows_missing_both": both})
    # Missingness vs model error (labelled data only).
    error_association = []
    if errors is not None:
        valid = np.isfinite(errors)
        for row in rows:
            mask = production[row["feature"]].isna().to_numpy() & valid
            other = ~production[row["feature"]].isna().to_numpy() & valid
            if mask.sum() >= 20 and other.sum() >= 20:
                error_association.append({"feature": row["feature"], "rows_missing": int(mask.sum()),
                                          "error_when_missing": _r(errors[mask].mean()),
                                          "error_when_present": _r(errors[other].mean())})  # fmt: skip
    return {"features": rows, "co_missing": sorted(pairs, key=lambda p: -p["phi"]), "error_association": error_association}


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------


def outliers(reference: pd.DataFrame, production: pd.DataFrame, numeric: list[str], k: float, alpha: float) -> list[dict[str, Any]]:
    rows = []
    for feature in numeric:
        ref = pd.to_numeric(reference[feature], errors="coerce").to_numpy(dtype=float)
        prod = pd.to_numeric(production[feature], errors="coerce").to_numpy(dtype=float)
        ref, prod = ref[np.isfinite(ref)], prod[np.isfinite(prod)]
        if ref.size < 20 or prod.size < 20:
            continue
        q1, q3 = np.percentile(ref, [25, 75])
        iqr = q3 - q1
        lo, hi = float(ref.min()), float(ref.max())
        out_of_range = int(((prod < lo) | (prod > hi)).sum())
        row: dict[str, Any] = {
            "feature": feature, "reference_rows": int(ref.size), "production_rows": int(prod.size),
            "reference_min": _r(lo), "reference_max": _r(hi),
            "production_min": _r(prod.min()), "production_max": _r(prod.max()),
            "out_of_range_count": out_of_range, "out_of_range_share": _r(out_of_range / prod.size),
            "reference_median": _r(np.median(ref)), "production_median": _r(np.median(prod)),
        }  # fmt: skip
        ref_median, prod_median = np.median(np.abs(ref)), np.median(np.abs(prod))
        row["scale_ratio"] = _r(prod_median / ref_median, 4) if ref_median > 0 else None
        if iqr > 0:
            fence_lo, fence_hi = q1 - k * iqr, q3 + k * iqr
            ref_out = int(((ref < fence_lo) | (ref > fence_hi)).sum())
            prod_out = int(((prod < fence_lo) | (prod > fence_hi)).sum())
            row.update(fence_low=_r(fence_lo), fence_high=_r(fence_hi), reference_outliers=ref_out,
                       production_outliers=prod_out, reference_rate=_r(ref_out / ref.size),
                       production_rate=_r(prod_out / prod.size),
                       change=_r(prod_out / prod.size - ref_out / ref.size),
                       p_value=proportion_test(ref_out, ref.size, prod_out, prod.size))  # fmt: skip
        else:
            row.update(p_value=None, note="IQR is zero in the reference data; Tukey fences are not informative.")
        rows.append(row)
    for row, q in zip(rows, benjamini_hochberg([r.get("p_value") for r in rows]), strict=True):
        row["adjusted_p_value"] = q
        row["significant"] = q is not None and q < alpha
    return rows


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------


def correlations(reference: pd.DataFrame, production: pd.DataFrame, numeric: list[str], alpha: float,
                 change_threshold: float) -> dict[str, Any]:  # fmt: skip
    if len(numeric) < 2:
        return {"features": numeric, "reference": [], "production": [], "changes": []}
    ref = reference[numeric].apply(pd.to_numeric, errors="coerce")
    prod = production[numeric].apply(pd.to_numeric, errors="coerce")
    ref_corr, prod_corr = ref.corr(method="pearson"), prod.corr(method="pearson")
    ref_n = ref.notna().astype(int).T @ ref.notna().astype(int)
    prod_n = prod.notna().astype(int).T @ prod.notna().astype(int)
    pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            r1, r2 = ref_corr.loc[a, b], prod_corr.loc[a, b]
            n1, n2 = int(ref_n.loc[a, b]), int(prod_n.loc[a, b])
            if not (np.isfinite(r1) and np.isfinite(r2)) or n1 < 10 or n2 < 10:
                continue
            z = (np.arctanh(np.clip(r1, -0.999999, 0.999999)) - np.arctanh(np.clip(r2, -0.999999, 0.999999))) / np.sqrt(
                1 / (n1 - 3) + 1 / (n2 - 3)
            )
            pairs.append({"features": [a, b], "reference_r": _r(r1, 4), "production_r": _r(r2, 4), "change": _r(r2 - r1, 4),
                          "reference_n": n1, "production_n": n2, "p_value": float(2 * scipy_stats.norm.sf(abs(z)))})  # fmt: skip
    for pair, q in zip(pairs, benjamini_hochberg([p["p_value"] for p in pairs]), strict=True):
        pair["adjusted_p_value"] = q
        pair["significant"] = q is not None and q < alpha
        pair["flagged"] = pair["significant"] and abs(pair["change"]) >= change_threshold
    matrix = lambda corr: [[_r(corr.loc[a, b], 4) for b in numeric] for a in numeric]  # noqa: E731
    return {
        "features": numeric,
        "reference": matrix(ref_corr),
        "production": matrix(prod_corr),
        "changes": sorted(pairs, key=lambda p: -abs(p["change"] or 0)),
    }


# ---------------------------------------------------------------------------
# Error slices
# ---------------------------------------------------------------------------


def error_slices(production: pd.DataFrame, reference: pd.DataFrame, features: list[str], numeric: set[str],
                 errors: np.ndarray, *, expected: np.ndarray | None, degraded: bool, bins: int, min_support: int,
                 alpha: float, lift_threshold: float) -> dict[str, Any]:  # fmt: skip
    classification = expected is not None
    valid = np.isfinite(errors)
    overall = float(errors[valid].mean()) if valid.any() else None
    scale = None
    if classification and valid.any() and expected[valid].sum() > 0:
        scale = float(errors[valid].sum() / expected[valid].sum())
        expected = np.minimum(expected * scale, 1.0)
    slices = []
    for feature in features:
        column = production[feature]
        groups: list[tuple[str, np.ndarray]] = []
        if feature in numeric:
            values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
            ref_values = pd.to_numeric(reference[feature], errors="coerce").to_numpy(dtype=float)
            ref_values = ref_values[np.isfinite(ref_values)]
            if ref_values.size < bins:
                continue
            edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, bins + 1)[1:-1], method="inverted_cdf"))
            index = np.searchsorted(edges, values, side="left")
            for b in range(edges.size + 1):
                lo = "-inf" if b == 0 else f"{edges[b - 1]:.4g}"
                hi = "inf" if b == edges.size else f"{edges[b]:.4g}"
                groups.append((f"({lo}, {hi}]", np.isfinite(values) & (index == b)))
            groups.append(("missing", ~np.isfinite(values)))
        else:
            text = column.astype(object)
            top = text.dropna().astype(str).value_counts().index[:10]
            for value in top:
                groups.append((f"= {value}", (text.astype(str) == value).to_numpy() & text.notna().to_numpy()))
            groups.append(("missing", text.isna().to_numpy()))
        for label, mask in groups:
            inside, outside = mask & valid, ~mask & valid
            n_in, n_out = int(inside.sum()), int(outside.sum())
            if n_in < min_support or n_out < min_support:
                continue
            in_err, out_err = float(errors[inside].mean()), float(errors[outside].mean())
            if classification:
                observed = float(errors[inside].sum())
                mean = float(expected[inside].sum())
                variance = float((expected[inside] * (1 - expected[inside])).sum())
                p = float(scipy_stats.norm.sf((observed - mean) / np.sqrt(variance))) if variance > 0 else None
                baseline = mean / n_in
                lift = observed / mean if mean > 0 else None
            else:
                p = float(scipy_stats.ttest_ind(errors[inside], errors[outside], equal_var=False).pvalue)
                baseline = out_err
                lift = in_err / out_err if out_err > 0 else None
            slices.append({"feature": feature, "slice": label, "rows": n_in, "share": _r(n_in / valid.sum()),
                           "error": _r(in_err), "error_elsewhere": _r(out_err), "baseline": _r(baseline),
                           "baseline_kind": "model-expected error, rescaled" if classification else "error in other rows",
                           "lift": _r(lift, 4), "p_value": p})  # fmt: skip
    for row, q in zip(slices, benjamini_hochberg([s["p_value"] for s in slices]), strict=True):
        row["adjusted_p_value"] = q
        row["significant"] = q is not None and q < alpha
        row["flagged"] = row["significant"] and (row["lift"] or 0) >= lift_threshold and (classification or degraded)
    slices.sort(key=lambda s: (not s["flagged"], -(s["lift"] or 0)))
    return {"metric": "error rate" if classification else "mean absolute error", "overall": _r(overall),
            "baseline": "model-expected error, rescaled to the overall error level" if classification else "error in the other rows",
            "calibration_scale": _r(scale, 4),
            "overall_expected": _r(float(expected[valid].mean())) if classification and valid.any() else None,
            "slices": slices[:200], "tested": len(slices)}  # fmt: skip
