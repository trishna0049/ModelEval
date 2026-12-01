"""Controlled drift experiments.

Synthetic reference/production datasets with known properties are generated from fixed
seeds and passed through the *real* drift engine (``app.services.monitoring``). Nothing
is mocked and no expected score is hard-coded: each experiment states the outcome a
correct detector should produce (e.g. "significant after BH correction and PSI above
the configured 'low' threshold") and checks the computed result against it.

These experiments never touch the database or the monitoring history.

Run:  python -m experiments.drift_experiments        (from backend/)
Writes experiments/results/drift_experiments.{json,md}.
"""

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.monitoring import DriftConfig
from app.services.datasets.inference import infer_schema
from app.services.datasets.processing import profile_options
from app.services.datasets.profiling import profile_columns
from app.services.datasets.validation import validate_csv
from app.services.monitoring.drift import FeatureSpec, analyze_features
from app.services.monitoring.schema import validate_schema
from app.services.monitoring.sequential import PageHinkleyConfig, batch_means, page_hinkley
from app.services.monitoring.severity import rank

CONFIG = DriftConfig()
METHODS = ("UPI", "Card", "Cash")
SPECS = [FeatureSpec("amount", "numerical", "float"), FeatureSpec("payment_method", "categorical", "string")]


@dataclass
class ExperimentResult:
    experiment: str
    scenario: str
    reference_size: int
    production_size: int
    detector: str
    score: float | None
    p_value: float | None
    threshold: str
    expected: str
    actual: str
    severity: str | None
    passed: bool
    explanation: str

    def __post_init__(self) -> None:
        self.passed = bool(self.passed)
        self.score = None if self.score is None else float(self.score)
        self.p_value = None if self.p_value is None else float(self.p_value)


def _frame(rng: np.random.Generator, n: int, mean: float = 100, sd: float = 15,
           shares: tuple[float, ...] = (0.7, 0.2, 0.1), categories: tuple[str, ...] = METHODS) -> pd.DataFrame:  # fmt: skip
    return pd.DataFrame(
        {
            "amount": rng.normal(mean, sd, n),
            "payment_method": rng.choice(np.asarray(categories, dtype=object), size=n, p=shares),
        }
    )


def _by_name(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["name"]: r for r in results}


def population_js(p: list[float], q: list[float]) -> float:
    """Exact Jensen-Shannon divergence (base 2) of two known generating distributions."""
    from scipy.spatial.distance import jensenshannon

    return float(jensenshannon(p, q, base=2) ** 2)


def _detector_rows(exp: str, scenario: str, feature: dict[str, Any], expect_drift: bool, config: DriftConfig,
                   overrides: dict[str, tuple[bool, str]] | None = None) -> list[ExperimentResult]:  # fmt: skip
    """One row per detector for a feature, judged against the configured thresholds.

    ``overrides`` sets a detector's expected outcome from first principles (e.g. the
    population divergence of the generating distributions), with the reason recorded.
    """
    rows = []
    alpha = config.significance_level
    low = config.thresholds_for(feature["name"]).low
    test = feature.get("primary_test")
    q = feature.get("adjusted_p_value")
    detectors: list[tuple[str, float | None, float | None, str, bool | None]] = []
    if test:
        detectors.append((
            "KS test" if test == "ks" else "Chi-square test",
            feature.get("statistic"), q, f"BH-adjusted p < {alpha}",
            None if q is None or not feature.get("test_valid") else q < alpha,
        ))  # fmt: skip
    detectors.append(("PSI", feature.get("psi"), None, f"PSI ≥ {low} (low band)",
                      None if feature.get("psi") is None else feature["psi"] >= low))  # fmt: skip
    detectors.append(("Jensen-Shannon", feature.get("js_divergence"), None, f"JS ≥ {config.js_threshold}",
                      None if feature.get("js_divergence") is None else feature["js_divergence"] >= config.js_threshold))  # fmt: skip
    for name, score, p, threshold, detected in detectors:
        expect, reason = (overrides or {}).get(name, (expect_drift, ""))
        expected = ("drift detected" if expect else "no drift") + (f" ({reason})" if reason else "")
        actual = "unavailable" if detected is None else "drift detected" if detected else "no drift"
        passed = detected is not None and detected == expect
        rows.append(ExperimentResult(
            experiment=exp, scenario=scenario, reference_size=feature["reference_size"],
            production_size=feature["production_size"], detector=f"{name} [{feature['name']}]",
            score=None if score is None else round(score, 6), p_value=None if p is None else float(f"{p:.4g}"),
            threshold=threshold, expected=expected, actual=actual, severity=feature.get("severity"),
            passed=passed, explanation="" if passed else feature.get("explanation", ""),
        ))  # fmt: skip
    return rows


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def exp1_no_drift(repeats: int = 200, n: int = 2000) -> list[ExperimentResult]:
    rng = np.random.default_rng(101)
    single = _by_name(analyze_features(SPECS, _frame(rng, n), _frame(rng, n), CONFIG))
    rows: list[ExperimentResult] = []
    scenario = "Same distributions: amount ~ N(100, 15); payment 70/20/10."
    for feature in single.values():
        rows.extend(_detector_rows("1. No drift", scenario, feature, False, CONFIG))

    # False-positive behaviour over repeated independent draws.
    raw_ks = raw_chi = practical = any_bh = 0
    for seed in range(repeats):
        r = np.random.default_rng(10_000 + seed)
        res = _by_name(analyze_features(SPECS, _frame(r, n), _frame(r, n), CONFIG))
        raw_ks += res["amount"]["p_value"] < CONFIG.significance_level
        raw_chi += res["payment_method"]["p_value"] < CONFIG.significance_level
        practical += any(f["practical_drift"] for f in res.values())
        any_bh += any(f["significant"] for f in res.values())
    alpha = CONFIG.significance_level
    rates = {"raw KS": raw_ks / repeats, "raw chi-square": raw_chi / repeats}
    # A calibrated test rejects about alpha of the time under the null; allow binomial noise.
    tolerance = 3 * np.sqrt(alpha * (1 - alpha) / repeats)
    for name, rate in rates.items():
        ok = abs(rate - alpha) <= tolerance
        rows.append(ExperimentResult(
            "1. No drift (repeated)", f"{repeats} independent no-drift draws, n={n} each.", n, n,
            f"{name} false-positive rate", round(rate, 4), None, f"≈ alpha = {alpha} (± {tolerance:.3f})",
            f"rate within alpha ± {tolerance:.3f}", f"rate {rate:.3f}", None, ok,
            "" if ok else "Test is mis-calibrated under the null.",
        ))  # fmt: skip
    fp_practical = practical / repeats
    rows.append(ExperimentResult(
        "1. No drift (repeated)", f"{repeats} independent no-drift draws.", n, n,
        "Practical drift flag (any feature, severity ≥ low)", round(fp_practical, 4), None, "≤ 0.01",
        "≈ 0 false alarms", f"rate {fp_practical:.3f}", None, fp_practical <= 0.01, "",
    ))  # fmt: skip
    fwer = any_bh / repeats
    rows.append(ExperimentResult(
        "1. No drift (repeated)", "Run-level: any feature BH-significant.", n, n,
        "BH-corrected significance (any of 2 features)", round(fwer, 4), None, f"≤ alpha + noise ({alpha + tolerance:.3f})",
        "≤ alpha", f"rate {fwer:.3f}", None, fwer <= alpha + tolerance, "",
    ))  # fmt: skip
    return rows


def exp2_mean_shift(n: int = 2000) -> list[ExperimentResult]:
    rng = np.random.default_rng(202)
    ref, prod = _frame(rng, n), _frame(rng, n, mean=200)
    res = _by_name(analyze_features([SPECS[0]], ref, prod, CONFIG))
    rows = _detector_rows("2. Mean shift", "amount N(100,15) -> N(200,15).", res["amount"], True, CONFIG)
    sev_ok = rank(res["amount"]["severity"]) >= rank("high")
    rows.append(ExperimentResult("2. Mean shift", "Severity for a ~6.7 SD shift.", n, n, "Severity rules",
                                 res["amount"]["psi"], None, "band ≥ high", "high or critical",
                                 str(res["amount"]["severity"]), res["amount"]["severity"], sev_ok, ""))  # fmt: skip
    # Statistical vs practical: a tiny shift with a large sample.
    rng = np.random.default_rng(203)
    ref, prod = _frame(rng, 20_000), _frame(rng, 20_000, mean=101.5)
    small = _by_name(analyze_features([SPECS[0]], ref, prod, CONFIG))["amount"]
    ok = small["severity"] == "none" and small["status"] in ("significant_negligible", "no_drift")
    rows.append(ExperimentResult(
        "2b. Tiny mean shift, large n", "amount N(100,15) -> N(101.5,15), n=20,000 (0.1 SD).", 20_000, 20_000,
        "KS + PSI (statistical vs practical)", small["psi"], small["adjusted_p_value"], f"PSI < {CONFIG.psi_thresholds.low}",
        "no practical drift (may be statistically significant)", f"{small['status']}, severity {small['severity']}",
        small["severity"], ok, "" if ok else small["explanation"],
    ))  # fmt: skip
    return rows


def exp3_variance_shift(n: int = 2000) -> list[ExperimentResult]:
    rng = np.random.default_rng(303)
    ref, prod = _frame(rng, n, sd=15), _frame(rng, n, sd=45)
    res = _by_name(analyze_features([SPECS[0]], ref, prod, CONFIG))["amount"]
    rows = _detector_rows("3. Variance shift", "amount N(100,15) -> N(100,45) (same mean).", res, True, CONFIG)
    mean_ok = abs(res["mean_shift_sd"]) < 0.2
    rows.append(ExperimentResult("3. Variance shift", "Mean stays put.", n, n, "Mean shift (SD units)",
                                 res["mean_shift_sd"], None, "|shift| < 0.2 SD", "means equal",
                                 f"shift {res['mean_shift_sd']}, SD ratio {res['std_ratio']}", None, mean_ok, ""))  # fmt: skip
    return rows


def exp4_categorical_shift(n: int = 2000) -> list[ExperimentResult]:
    rng = np.random.default_rng(404)
    ref, prod = _frame(rng, n), _frame(rng, n, shares=(0.2, 0.6, 0.2))
    res = _by_name(analyze_features([SPECS[1]], ref, prod, CONFIG))["payment_method"]
    true_js = population_js([0.7, 0.2, 0.1], [0.2, 0.6, 0.2])
    rows = _detector_rows(
        "4. Categorical shift", "UPI/Card/Cash 70/20/10 -> 20/60/20.", res, True, CONFIG,
        overrides={"Jensen-Shannon": (true_js >= CONFIG.js_threshold, f"population JS = {true_js:.3f}")},
    )
    rows.append(ExperimentResult(
        "4. Categorical shift", "JS estimate vs the exact population value.", n, n, "Jensen-Shannon accuracy",
        res["js_divergence"], None, "|estimate - population| < 0.02", f"≈ {true_js:.3f}", f"{res['js_divergence']:.3f}",
        res["severity"], abs(res["js_divergence"] - true_js) < 0.02, "",
    ))  # fmt: skip
    return rows


def exp5_new_category(n: int = 2000) -> list[ExperimentResult]:
    rng = np.random.default_rng(505)
    ref = _frame(rng, n)
    prod = _frame(rng, n, shares=(0.6, 0.2, 0.1, 0.1), categories=(*METHODS, "Cryptocurrency"))
    res = _by_name(analyze_features([SPECS[1]], ref, prod, CONFIG))["payment_method"]
    true_js = population_js([0.7, 0.2, 0.1, 0.0], [0.6, 0.2, 0.1, 0.1])
    js_expected = true_js >= CONFIG.js_threshold
    rows = _detector_rows(
        "5. New category", "Production adds 'Cryptocurrency' (~10%).", res, True, CONFIG,
        overrides={"Jensen-Shannon": (js_expected, f"population JS = {true_js:.3f} vs threshold {CONFIG.js_threshold}")},
    )
    accurate = abs(res["js_divergence"] - true_js) < 0.02
    rows.append(ExperimentResult(
        "5. New category", "JS estimate vs the exact population value.", n, n, "Jensen-Shannon accuracy",
        res["js_divergence"], None, "|estimate - population| < 0.02", f"≈ {true_js:.3f}",
        f"{res['js_divergence']:.3f}", res["severity"], accurate,
        "JS is bounded and weights a 10% new category lightly; PSI and chi-square are the sensitive detectors here.",
    ))  # fmt: skip
    new = {c["value"]: c["production_share"] for c in res["new_categories"]}
    in_chart = "Cryptocurrency" in res["categories"]["values"] and res["categories"]["is_new"][res["categories"]["values"].index("Cryptocurrency")]
    ok = list(new) == ["Cryptocurrency"] and in_chart and res["new_category_flag"]
    rows.append(ExperimentResult("5. New category", "New value identified and part of the comparison.", n, n,
                                 "New-category detection", new.get("Cryptocurrency"), None,
                                 f"share ≥ {CONFIG.new_category_share_threshold}",
                                 "'Cryptocurrency' reported as new and included in the distributions",
                                 f"new={list(new)}, in distribution={in_chart}", res["severity"], ok, ""))  # fmt: skip
    return rows


def _ph(values: np.ndarray, batch: int = 500) -> tuple[list[int], int]:
    means, bounds = batch_means(values, batch)
    z = (means - 0.0) / 1.0
    cfg = CONFIG.sequential
    result = page_hinkley(z, PageHinkleyConfig(cfg.delta, cfg.threshold, cfg.min_batches))
    return result.detections, len(bounds)


def exp6_gradual(stable_batches: int = 15, drift_batches: int = 25, batch: int = 500, step: float = 0.04) -> list[ExperimentResult]:
    rng = np.random.default_rng(606)
    parts = [rng.normal(0, 1, batch) for _ in range(stable_batches)]
    parts += [rng.normal(step * (i + 1), 1, batch) for i in range(drift_batches)]
    detections, n_batches = _ph(np.concatenate(parts), batch)
    first = detections[0] if detections else None
    ok = first is not None and first >= stable_batches
    rows = [ExperimentResult(
        "6. Gradual sequential drift", f"{stable_batches} stable batches, then mean +{step} SD per batch.",
        batch * stable_batches, batch * (stable_batches + drift_batches), "Page-Hinkley",
        None if first is None else float(first), None,
        f"delta={CONFIG.sequential.delta}, lambda={CONFIG.sequential.threshold}",
        f"detection after batch {stable_batches - 1} (drift onset), none before",
        f"first detection at batch {first} (mean then ≈ {step * (first - stable_batches + 1):.2f} SD)" if first is not None else "no detection",
        None, ok, "" if ok else "Detector fired before the drift began or not at all.",
    )]  # fmt: skip
    # False alarms on purely stable sequences.
    alarms = 0
    trials = 100
    for seed in range(trials):
        r = np.random.default_rng(6_000 + seed)
        d, _ = _ph(r.normal(0, 1, batch * 40), batch)
        alarms += bool(d)
    rate = alarms / trials
    rows.append(ExperimentResult(
        "6. Gradual sequential drift (null)", f"{trials} stable sequences of 40 batches.", batch * 40, batch * 40,
        "Page-Hinkley false-alarm rate", rate, None, "≤ 0.05 of sequences", "≈ no alarms",
        f"{alarms}/{trials} sequences alarmed", None, rate <= 0.05, "",
    ))  # fmt: skip
    return rows


def exp7_abrupt(stable_batches: int = 20, after: int = 20, batch: int = 500, jump: float = 1.0) -> list[ExperimentResult]:
    rng = np.random.default_rng(707)
    values = np.concatenate([rng.normal(0, 1, batch * stable_batches), rng.normal(jump, 1, batch * after)])
    detections, _ = _ph(values, batch)
    first = detections[0] if detections else None
    delay = None if first is None else first - stable_batches
    ok = first is not None and 0 <= delay <= 2
    return [ExperimentResult(
        "7. Abrupt sequential drift", f"{stable_batches} stable batches, then a {jump} SD jump.",
        batch * stable_batches, batch * (stable_batches + after), "Page-Hinkley",
        None if first is None else float(first), None,
        f"delta={CONFIG.sequential.delta}, lambda={CONFIG.sequential.threshold}",
        "detection within 2 batches of the change", f"first detection at batch {first} (delay {delay})",
        None, ok, "" if ok else "Detection missing or too late.",
    )]  # fmt: skip


def _schema_for(frame: pd.DataFrame, directory: Path, name: str):  # type: ignore[no-untyped-def]
    path = directory / f"{name}.csv"
    frame.to_csv(path, index=False)
    result = validate_csv(path, max_columns=100, row_index_interval=100, max_hashed_cells=10**7)
    from app.core.config import Settings

    options = profile_options(Settings(postgres_user="x", postgres_password="x", postgres_db="x"))  # type: ignore[call-arg]
    columns, _ = profile_columns(path, result.dialect, result.columns, profiled_rows=result.row_count, options=options)
    return infer_schema(columns), result.row_count


def exp8_schema(n: int = 1000) -> list[ExperimentResult]:
    rng = np.random.default_rng(808)
    ref = _frame(rng, n)
    ref["age"] = rng.integers(18, 80, n)
    ref["region"] = rng.choice(["north", "south"], n)
    prod = _frame(rng, n)
    prod["age"] = rng.choice(["young", "old"], n)  # numeric -> text
    prod["channel"] = "web"  # additional column
    prod.loc[rng.choice(n, int(0.3 * n), replace=False), "amount"] = np.nan  # 0% -> 30% missing
    # 'region' is missing from production.
    rows: list[ExperimentResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        ref_schema, ref_rows = _schema_for(ref, Path(tmp), "ref")
        prod_schema, prod_rows = _schema_for(prod, Path(tmp), "prod")
    report = validate_schema(model_features=["amount", "payment_method", "age", "region"], target_column="label",
                             reference=ref_schema, production=prod_schema, reference_rows=ref_rows,
                             production_rows=prod_rows, config=CONFIG)  # fmt: skip
    checks = [
        ("Missing production column", "region" in report.missing_features, "'region' listed as missing", str(report.missing_features)),
        ("Additional production column", "channel" in report.extra_columns, "'channel' listed as extra", str(report.extra_columns)),
        ("Incompatible type", "age" in report.type_mismatches, "'age' numeric vs text mismatch", str(report.type_mismatches)),
        ("Overall status", report.status == "incompatible" and not report.predictions_possible,
         "incompatible, predictions blocked", f"{report.status}, predictions_possible={report.predictions_possible}"),
        ("Missing-value increase", any("amount" in w and "missing" in w for w in report.warnings),
         "amount missing 0% -> 30% warned", "; ".join(w for w in report.warnings if "amount" in w)),
        ("Only compatible features analysed", sorted(report.features_to_analyse) == ["amount", "payment_method"],
         "amount, payment_method", str(report.features_to_analyse)),
    ]  # fmt: skip
    for detector, ok, expected, actual in checks:
        rows.append(ExperimentResult("8. Schema issues", "Missing, extra, mistyped columns; more missing values.",
                                     n, n, detector, None, None, "schema rules", expected, actual, None, ok, ""))  # fmt: skip
    feature = _by_name(analyze_features([SPECS[0]], ref, prod, CONFIG))["amount"]
    ok = feature["missing_rate_flag"] and abs(feature["missing_rate_change"] - 0.3) < 0.01
    rows.append(ExperimentResult("8. Schema issues", "Feature-level missing-rate change.", n, n,
                                 "Missing-rate change", feature["missing_rate_change"], None,
                                 f"|change| ≥ {CONFIG.missing_rate_threshold}", "+30 pp flagged",
                                 f"{feature['missing_rate_change']:+.3f}, flag={feature['missing_rate_flag']}",
                                 feature["severity"], ok, ""))  # fmt: skip
    return rows


def exp9_small_samples(repeats: int = 200) -> list[ExperimentResult]:
    rng = np.random.default_rng(909)
    tiny = _by_name(analyze_features(SPECS, _frame(rng, 20), _frame(rng, 20, mean=130), CONFIG))
    rows = []
    for feature in tiny.values():
        ok = feature["status"] == "insufficient_data" and feature["severity"] is None
        rows.append(ExperimentResult(
            "9. Small samples", "n=20 per side (below min_sample_size).", 20, 20, f"Sample-size gate [{feature['name']}]",
            None, None, f"n ≥ {CONFIG.min_sample_size}", "insufficient data, no severity",
            f"{feature['status']}, severity {feature['severity']}", feature["severity"], ok, "",
        ))  # fmt: skip
    # Just above the minimum: PSI is noisy, so the significance gate must prevent false alarms.
    high_psi = flagged = 0
    for seed in range(repeats):
        r = np.random.default_rng(9_000 + seed)
        res = _by_name(analyze_features([SPECS[0]], _frame(r, 60), _frame(r, 60), CONFIG))["amount"]
        high_psi += res["psi"] >= CONFIG.psi_thresholds.low
        flagged += res["practical_drift"]
    rate = flagged / repeats
    rows.append(ExperimentResult(
        "9. Small samples (null)", f"{repeats} no-drift draws, n=60 per side.", 60, 60,
        "Severity gate (PSI + BH-adjusted KS)", round(rate, 4), None, f"≤ alpha ({CONFIG.significance_level}) + noise",
        "PSI alone would often exceed 0.1, but drift is rarely declared",
        f"PSI ≥ 0.1 in {high_psi}/{repeats} draws; drift declared in {flagged}/{repeats}",
        None, rate <= CONFIG.significance_level + 0.03, "",
    ))  # fmt: skip
    # Power at small n: a genuine 1 SD shift should still be found most of the time.
    found = 0
    for seed in range(repeats):
        r = np.random.default_rng(9_500 + seed)
        res = _by_name(analyze_features([SPECS[0]], _frame(r, 60), _frame(r, 60, mean=115), CONFIG))["amount"]
        found += res["practical_drift"]
    power = found / repeats
    rows.append(ExperimentResult(
        "9. Small samples (power)", f"{repeats} draws with a 1 SD shift, n=60 per side.", 60, 60,
        "Detection rate (false-negative check)", round(power, 4), None, "≥ 0.8", "most shifts found",
        f"detected in {found}/{repeats} draws (false-negative rate {1 - power:.2f})", None, power >= 0.8, "",
    ))  # fmt: skip
    return rows


EXPERIMENTS = (exp1_no_drift, exp2_mean_shift, exp3_variance_shift, exp4_categorical_shift,
               exp5_new_category, exp6_gradual, exp7_abrupt, exp8_schema, exp9_small_samples)  # fmt: skip


def run_all() -> list[ExperimentResult]:
    rows: list[ExperimentResult] = []
    for experiment in EXPERIMENTS:
        rows.extend(experiment())
    return rows


def _markdown(rows: list[ExperimentResult]) -> str:
    lines = ["| Experiment | Detector | n ref / prod | Score | p (adj.) | Threshold | Expected | Actual | Severity | Result |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        lines.append(
            f"| {r.experiment} | {r.detector} | {r.reference_size:,} / {r.production_size:,} | "
            f"{'' if r.score is None else r.score} | {'' if r.p_value is None else r.p_value} | {r.threshold} | "
            f"{r.expected} | {r.actual} | {r.severity or ''} | {'PASS' if r.passed else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    rows = run_all()
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "drift_experiments.json").write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    (out / "drift_experiments.md").write_text(_markdown(rows), encoding="utf-8")
    failed = [r for r in rows if not r.passed]
    for r in rows:
        print(("PASS" if r.passed else "FAIL"), r.experiment, "|", r.detector, "|", r.actual)
    print(f"{len(rows) - len(failed)} passed, {len(failed)} failed")


if __name__ == "__main__":
    main()
