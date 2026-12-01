"""Unit tests for diagnostic analyses and issue rules (no database)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from app.services.diagnosis import analysis
from app.services.diagnosis.issues import adjust, band, build_issues, strength


def test_proportion_test_matches_scipy() -> None:
    p = analysis.proportion_test(20, 1000, 180, 1000)
    table = np.array([[20, 980], [180, 820]])
    expected = scipy_stats.chi2_contingency(table, correction=False)[1]
    assert p == pytest.approx(expected, rel=1e-6)
    assert analysis.proportion_test(1, 10, 3, 10) == pytest.approx(scipy_stats.fisher_exact([[1, 9], [3, 7]])[1])


def test_missingness_detects_increase_and_co_missing_pairs() -> None:
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    prod = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    rows = rng.choice(2000, 300, replace=False)
    prod.loc[rows, ["a", "b"]] = np.nan
    result = analysis.missingness(ref, prod, ["a", "b"], None, 0.05)
    a = next(r for r in result["features"] if r["feature"] == "a")
    assert a["production_rate"] == pytest.approx(0.15) and a["significant"]
    assert result["co_missing"][0]["features"] == ["a", "b"] and result["co_missing"][0]["phi"] == pytest.approx(1.0)


def test_outliers_use_reference_fences_and_out_of_range() -> None:
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 3000)})
    prod_values = rng.normal(0, 1, 3000)
    prod_values[:300] = 50.0
    rows = analysis.outliers(ref, pd.DataFrame({"x": prod_values}), ["x"], 1.5, 0.05)
    row = rows[0]
    q1, q3 = np.percentile(ref["x"], [25, 75])
    assert row["fence_high"] == pytest.approx(q3 + 1.5 * (q3 - q1), rel=1e-5)
    assert row["production_rate"] > 0.1 and row["significant"]
    assert row["out_of_range_count"] >= 300


def test_correlation_change_uses_fisher_z() -> None:
    rng = np.random.default_rng(3)
    base = rng.normal(size=2000)
    ref = pd.DataFrame({"a": base, "b": 0.8 * base + 0.6 * rng.normal(size=2000)})
    prod = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    result = analysis.correlations(ref, prod, ["a", "b"], 0.05, 0.3)
    pair = result["changes"][0]
    z = (np.arctanh(pair["reference_r"]) - np.arctanh(pair["production_r"])) / np.sqrt(1 / 1997 + 1 / 1997)
    assert pair["p_value"] == pytest.approx(2 * scipy_stats.norm.sf(abs(z)), rel=1e-2)
    assert pair["flagged"] and len(result["reference"]) == 2


def test_error_slices_rescale_expected_errors() -> None:
    rng = np.random.default_rng(4)
    n = 4000
    city = rng.choice(["a", "b"], n)
    expected = np.full(n, 0.1)
    errors = (rng.random(n) < 0.15).astype(float)  # uniformly 1.5x more errors than expected
    frame = pd.DataFrame({"city": city})
    uniform = analysis.error_slices(frame, frame, ["city"], set(), errors, expected=expected, degraded=False,
                                    bins=5, min_support=30, alpha=0.05, lift_threshold=1.5)  # fmt: skip
    assert not any(s["flagged"] for s in uniform["slices"])  # global miscalibration is not a slice issue
    errors[city == "a"] = (rng.random((city == "a").sum()) < 0.5).astype(float)
    concentrated = analysis.error_slices(frame, frame, ["city"], set(), errors, expected=expected, degraded=False,
                                         bins=5, min_support=30, alpha=0.05, lift_threshold=1.5)  # fmt: skip
    assert concentrated["slices"][0]["slice"] == "= a" and concentrated["slices"][0]["flagged"]


@pytest.mark.parametrize(("magnitude", "expected"), [(0.04, None), (0.05, "low"), (0.16, "moderate"), (0.25, "high"), (0.5, "critical")])
def test_missingness_bands(magnitude: float, expected: str | None) -> None:
    assert band("missingness_increase", magnitude) == expected


def test_importance_adjustment_and_strength_rules() -> None:
    assert adjust("moderate", 0.4, 0.10, 0.01)[0] == "high"
    assert adjust("moderate", 0.005, 0.10, 0.01)[0] == "low"
    assert adjust("low", 0.001, 0.10, 0.01)[0] == "low"  # never below low
    assert adjust("critical", 0.9, 0.10, 0.01)[0] == "critical"
    assert strength(1e-6, 1000, 0.05)[0] == "strong"
    assert strength(1e-6, 100, 0.05)[0] == "moderate"
    assert strength(0.03, 5000, 0.05)[0] == "moderate"
    assert strength(0.2, 5000, 0.05)[0] is None and strength(None, 10, 0.05)[0] is None


def _empty_inputs() -> dict:
    return {"drift": [], "data_drift_status": "no_drift", "missing": {"features": [], "co_missing": [], "error_association": []},
            "outliers": [], "correlations": {"changes": []}, "slices": None, "attribution": [], "prediction": None,
            "performance": None, "shares": {}, "alpha": 0.05, "high_share": 0.1, "low_share": 0.01,
            "missing_threshold": 0.05, "new_category_threshold": 0.01}  # fmt: skip


def test_missingness_issue_matches_the_documented_example() -> None:
    inputs = _empty_inputs()
    inputs["shares"] = {"income": 0.3}
    inputs["missing"]["features"] = [{"feature": "income", "change": 0.16, "reference_rate": 0.02, "production_rate": 0.18,
                                      "reference_rows": 5000, "production_rows": 5000, "production_missing": 900,
                                      "p_value": 1e-90, "adjusted_p_value": 1e-90}]  # fmt: skip
    issue = build_issues(**inputs)[0]
    assert issue["type"] == "missingness_increase" and issue["category"] == "data_quality"
    assert issue["features"] == ["income"] and issue["severity"] == "high" and issue["evidence_strength"] == "strong"
    assert "2.0%" in issue["description"] and "18.0%" in issue["description"]
    assert "upstream pipeline" in issue["recommendation"]
    assert issue["severity_basis"].startswith("moderate by magnitude, raised to high")


def test_no_concept_claim_from_drift_and_no_issue_without_support() -> None:
    inputs = _empty_inputs()
    inputs["data_drift_status"] = "drift"
    inputs["drift"] = [{"name": "x", "status": "drift", "severity": "high", "adjusted_p_value": 1e-12, "p_value": 1e-12,
                        "reference_size": 5000, "production_size": 5000, "psi": 0.4, "explanation": "x shifted.",
                        "primary_test": "ks"}]  # fmt: skip
    inputs["missing"]["features"] = [{"feature": "y", "change": 0.2, "reference_rate": 0.0, "production_rate": 0.2,
                                      "reference_rows": 40, "production_rows": 40, "production_missing": 8,
                                      "p_value": 0.2, "adjusted_p_value": 0.2}]  # not significant -> not reported
    issues = build_issues(**inputs)
    assert [i["type"] for i in issues] == ["distribution_shift"]
    assert "does not by itself show" in issues[0]["caveats"][0]
    inputs["performance"] = {"status": "degraded", "primary_metric": "roc_auc", "primary_value": 0.7, "reference_value": 0.9,
                             "lower_is_better": False, "labelled_rows": 3000, "comparison": []}  # fmt: skip
    types = [i["type"] for i in build_issues(**inputs)]
    assert "performance_degradation" in types and "possible_concept_change" not in types  # drift could explain it
    inputs["data_drift_status"] = "no_drift"
    assert "possible_concept_change" in [i["type"] for i in build_issues(**inputs)]
