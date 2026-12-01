"""Controlled failure scenarios for the diagnostic engine.

Each scenario trains a real model (Phase-3 pipeline) on synthetic reference data with a
known structure, injects one known failure into production data, profiles both through
the real dataset pipeline, and runs the real diagnostic engine. The checks compare the
reported issues with the injected failure; the control scenario checks that nothing is
fabricated. Nothing here touches the database.

Run:  python -m experiments.diagnosis_experiments        (from backend/)
"""

import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.schemas.diagnosis import DiagnosisConfig
from app.services.datasets.inference import infer_schema
from app.services.datasets.processing import profile_options
from app.services.datasets.profiling import profile_columns
from app.services.datasets.validation import validate_csv
from app.services.diagnosis.engine import diagnose
from app.services.models.catalog import get_algorithm, validate_hyperparameters
from app.services.models.training import TrainingConfig, load_frame, train_and_evaluate
from app.services.monitoring.data import load_columns
from app.services.monitoring.schema import validate_schema
from app.services.monitoring.severity import rank

FEATURES = ["x1", "x2", "noise", "city"]
CONFIG = DiagnosisConfig(shap_sample_rows=300)
_SETTINGS = Settings(postgres_user="x", postgres_password="x", postgres_db="x")  # type: ignore[call-arg]


@dataclass
class ScenarioResult:
    scenario: str
    description: str
    expected: str
    actual: str
    issues: list[str]
    passed: bool
    explanation: str = ""


def generate(n: int, seed: int, *, shift: float = 0.0, corr: float = 0.0, x2_scale: float = 1.0, missing_x1: float = 0.0,
             missing_noise: float = 0.0, new_city: float = 0.0, concept: bool = False, corrupt_rome: bool = False,
             outlier_fraction: float = 0.0, labels: bool = True) -> pd.DataFrame:  # fmt: skip
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    x1 = base + shift
    x2 = corr * base + np.sqrt(1 - corr**2) * rng.normal(0, 1, n)
    noise = rng.normal(0, 1, n)
    city = rng.choice(np.array(["oslo", "rome", "lima"], dtype=object), size=n, p=[0.5, 0.3, 0.2])
    coefficient = -2.0 if concept else 2.0
    logit = coefficient * x1 + 1.0 * x2 + 0.8 * (city == "rome") - 0.3
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no").astype(object)
    if corrupt_rome:
        y = np.where(city == "rome", np.where(y == "yes", "no", "yes"), y)
    frame = pd.DataFrame({"x1": x1, "x2": x2 * x2_scale, "noise": noise, "city": city, "label": y})
    if outlier_fraction:
        idx = rng.choice(n, int(outlier_fraction * n), replace=False)
        frame.loc[idx, "x2"] = rng.choice([-1, 1], idx.size) * rng.uniform(6, 9, idx.size)
    if new_city:
        idx = rng.choice(n, int(new_city * n), replace=False)
        frame.loc[idx, "city"] = "paris"
    for column, rate in (("x1", missing_x1), ("noise", missing_noise)):
        if rate:
            frame.loc[rng.choice(n, int(rate * n), replace=False), column] = np.nan
    return frame if labels else frame.drop(columns="label")


def _profile(frame: pd.DataFrame, path: Path):  # type: ignore[no-untyped-def]
    frame.to_csv(path, index=False)
    result = validate_csv(path, max_columns=100, row_index_interval=1000, max_hashed_cells=10**7)
    columns, _ = profile_columns(path, result.dialect, result.columns, profiled_rows=result.row_count, options=profile_options(_SETTINGS))
    return result, infer_schema(columns)


def run_case(reference: pd.DataFrame, production: pd.DataFrame, *, algorithm: str = "xgboost_classifier",
             config: DiagnosisConfig = CONFIG) -> dict[str, Any]:  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        ref_csv, prod_csv = Path(tmp) / "ref.csv", Path(tmp) / "prod.csv"
        ref_result, ref_schema = _profile(reference, ref_csv)
        prod_result, prod_schema = _profile(production, prod_csv)
        kinds = {c.name: (c.kind, c.data_type) for c in ref_schema.columns}
        spec = get_algorithm(algorithm, "classification")
        params = {"n_estimators": 100} if "xgboost" in algorithm else {}
        training = TrainingConfig(
            task_type="classification", algorithm=spec, hyperparameters=validate_hyperparameters(spec, params),
            target_column="label", numeric_features=["x1", "x2", "noise"], categorical_features=["city"],
            split_strategy="random", train_fraction=0.7, validation_fraction=0.15, test_fraction=0.15, stratify=True,
            time_column=None, time_is_numeric=False, class_weighting="none", positive_class="yes", random_seed=7,
            n_jobs=1, max_classes=50, onehot_max_categories=50,
        )  # fmt: skip
        trained = train_and_evaluate(load_frame(ref_csv, ref_result.dialect, ref_result.columns, training, 10**7), training)
        payload = {"pipeline": trained.pipeline, "label_classes": trained.label_classes, "positive_class": trained.positive_class}
        schema = validate_schema(model_features=FEATURES, target_column="label", reference=ref_schema, production=prod_schema,
                                 reference_rows=ref_result.row_count, production_rows=prod_result.row_count, config=config.drift)  # fmt: skip
        text = {"city", "label"}
        prod_cols = [*FEATURES, *(["label"] if "label" in production else [])]
        ref_frame, _ = load_columns(ref_csv, ref_result.dialect, ref_result.columns, FEATURES, text, row_count=ref_result.row_count, max_rows=10**7, seed=1)
        prod_frame, _ = load_columns(prod_csv, prod_result.dialect, prod_result.columns, prod_cols, text, row_count=prod_result.row_count, max_rows=10**7, seed=2)
        return diagnose(payload=payload, task_type="classification", target_column="label", reference=ref_frame,
                        production=prod_frame, schema=schema, kinds=kinds, test_metrics=trained.metrics["test"], config=config)  # fmt: skip


def _issue_labels(result: dict[str, Any]) -> list[str]:
    return [f"{i['type']}[{','.join(i['features']) or 'model'}] {i['severity']}/{i['evidence_strength']}" for i in result["issues"]]


def _find(result: dict[str, Any], issue_type: str, feature: str | None = None) -> dict[str, Any] | None:
    return next((i for i in result["issues"] if i["type"] == issue_type and (feature is None or feature in i["features"])), None)


def _result(name: str, description: str, expected: str, result: dict[str, Any], ok: bool, actual: str) -> ScenarioResult:
    return ScenarioResult(name, description, expected, actual, _issue_labels(result), bool(ok), "" if ok else "; ".join(_issue_labels(result)))


REF = 5000
PROD = 4000


def s1_control(repeats: int = 8) -> list[ScenarioResult]:
    """No failure: repeated with independent production samples to measure false positives."""
    rows, false_positives = [], []
    for seed in range(repeats):
        result = run_case(generate(REF, 1), generate(PROD, 100 + seed))
        false_positives.append(_issue_labels(result))
        if seed == 0:
            rows.append(_result("1. Control (no failure)", "Production drawn from the reference distribution, labelled.",
                                "no suspected issues", result, len(result["issues"]) == 0, f"{len(result['issues'])} issue(s)"))  # fmt: skip
    with_issues = sum(bool(f) for f in false_positives)
    rows.append(ScenarioResult(
        "1b. Control repeated", f"{repeats} independent no-failure production samples.",
        "issues in at most 1 run (BH controls the false-discovery rate, not every false alarm)",
        f"issues in {with_issues}/{repeats} runs", sorted({i for f in false_positives for i in f}), with_issues <= 1,
    ))  # fmt: skip
    return rows


def s2_missingness() -> list[ScenarioResult]:
    important = run_case(generate(REF, 1, missing_x1=0.02), generate(PROD, 3, missing_x1=0.18))
    unimportant = run_case(generate(REF, 1, missing_noise=0.02), generate(PROD, 3, missing_noise=0.18))
    hit, low = _find(important, "missingness_increase", "x1"), _find(unimportant, "missingness_increase", "noise")
    rows = [
        _result("2a. Missingness 2% -> 18% (important feature x1)", "x1 missing in 2% of reference and 18% of production rows.",
                "missingness issue on x1, strong evidence, upstream-pipeline recommendation", important,
                bool(hit and hit["evidence_strength"] == "strong" and "upstream pipeline" in hit["recommendation"]),
                f"{hit['severity']}/{hit['evidence_strength']}: {hit['evidence'][0]['reference']} -> {hit['evidence'][0]['production']}" if hit else "not detected"),
        _result("2b. Same missingness on an unused feature (noise)", "noise missing 2% -> 18%; the model barely uses noise.",
                "missingness issue on noise, lower severity than 2a", unimportant,
                bool(low and hit and rank(low["severity"]) < rank(hit["severity"])),
                f"noise {low['severity']} vs x1 {hit['severity'] if hit else '?'} ({low['severity_basis']})" if low else "not detected"),
    ]  # fmt: skip
    return rows


def s3_unit_change() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 4, x2_scale=1000))
    hit = _find(result, "out_of_range", "x2")
    ok = bool(hit and "unit or scale" in hit["description"] and _find(result, "distribution_shift", "x2"))
    return [_result("3. Unit change (x2 x 1000)", "x2 recorded in different units in production.",
                    "out-of-range issue on x2 mentioning a unit/scale change, plus a distribution shift", result, ok,
                    f"{hit['severity']}: {hit['description'][:110]}" if hit else "not detected")]  # fmt: skip


def s4_new_category() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 5, new_city=0.15))
    hit = _find(result, "new_categories", "city")
    return [_result("4. New category", "15% of production rows have city = 'paris' (never seen).",
                    "new-category issue on city, strong evidence", result,
                    bool(hit and hit["evidence_strength"] == "strong"), f"{hit['severity']}/{hit['evidence_strength']}" if hit else "not detected")]  # fmt: skip


def s5_covariate_shift() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 6, shift=1.0))
    hit = _find(result, "distribution_shift", "x1")
    concept = _find(result, "possible_concept_change")
    ok = bool(hit and rank(hit["severity"]) >= rank("high") and concept is None)
    return [_result("5. Covariate shift, same P(y|x)", "x1 mean +1 SD; labels follow the same relationship.",
                    "distribution shift on x1 (high+), and NO concept-change claim", result, ok,
                    f"x1 {hit['severity'] if hit else 'missing'}; concept issue {'present' if concept else 'absent'}")]  # fmt: skip


def s6_concept_change() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 7, concept=True))
    degraded, concept = _find(result, "performance_degradation"), _find(result, "possible_concept_change")
    shifts = [i for i in result["issues"] if i["type"] == "distribution_shift"]
    ok = bool(degraded and concept and not shifts)
    return [_result("6. Concept change", "Same inputs; the effect of x1 on the label is reversed.",
                    "measured degradation + possible concept change, no input-shift issues", result, ok,
                    f"degradation {'yes' if degraded else 'no'}, concept {'yes' if concept else 'no'}, shifts {len(shifts)}")]  # fmt: skip


def s7_error_slice() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 8, corrupt_rome=True))
    hit = _find(result, "error_concentration", "city")
    ok = bool(hit and "rome" in hit["title"])
    return [_result("7. Errors concentrated in a segment", "Labels inverted only for city = 'rome' in production.",
                    "error-concentration issue identifying city = rome", result, ok, hit["title"] if hit else "not detected")]  # fmt: skip


def s8_outliers() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 9, outlier_fraction=0.06))
    hit = _find(result, "outlier_increase", "x2")
    return [_result("8. Outlier injection", "6% of production x2 values replaced by values 6-9 SD from the mean.",
                    "outlier-increase issue on x2", result, bool(hit), f"{hit['severity']}: {hit['evidence'][0]}" if hit else "not detected")]  # fmt: skip


def s9_correlation() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1, corr=0.8), generate(PROD, 10, corr=0.0))
    hit = _find(result, "correlation_change")
    ok = bool(hit and set(hit["features"]) == {"x1", "x2"} and any("not causation" in c for c in hit["caveats"]))
    return [_result("9. Correlation structure change", "x1-x2 correlation 0.8 in reference, 0 in production.",
                    "correlation-change issue on (x1, x2) with a no-causation caveat", result, ok,
                    f"{hit['title']}: {hit['evidence'][0]['reference']} -> {hit['evidence'][0]['production']}" if hit else "not detected")]  # fmt: skip


def s10_no_labels() -> list[ScenarioResult]:
    result = run_case(generate(REF, 1), generate(PROD, 11, shift=1.0, labels=False))
    claims = [i for i in result["issues"] if i["category"] in ("performance",) or i["type"] == "possible_concept_change"]
    ok = not claims and _find(result, "distribution_shift", "x1") is not None and result["summary"]["performance"] == "unavailable"
    return [_result("10. Shift without labels", "x1 shifted; production has no labels.",
                    "shift reported; no performance, error or concept claims", result, ok,
                    f"performance={result['summary']['performance']}, unsupported claims={len(claims)}")]  # fmt: skip


def s11_shap_ground_truth() -> list[ScenarioResult]:
    rows = []
    for algorithm in ("xgboost_classifier", "logistic_regression", "random_forest_classifier"):
        result = run_case(generate(REF, 1), generate(PROD, 2), algorithm=algorithm,
                          config=CONFIG.model_copy(update={"shap_sample_rows": 150}))  # fmt: skip
        importance = {r["feature"]: r["share"] for r in result["explanations"]["global"]["reference"]}
        ranked = [r["feature"] for r in result["explanations"]["global"]["reference"]]
        error = result["explanations"]["max_additivity_error"]
        # Ground truth is the ordering. Tree models genuinely split on noise when they overfit,
        # so SHAP faithfully gives it a small non-zero share; it must stay far below x1.
        ok = ranked[0] == "x1" and ranked[-1] == "noise" and importance["noise"] < 0.25 * importance["x1"] and error < 1e-4
        rows.append(ScenarioResult(
            f"11. SHAP ground truth ({algorithm})", "label depends on x1 (strong), x2, city; 'noise' is unrelated.",
            "x1 ranked first, noise last with < 1/4 of x1's share, additivity error < 1e-4",
            f"ranking {ranked}, shares x1 {importance['x1']:.3f} / noise {importance['noise']:.3f}, additivity error {error:.1e}", [], ok,
        ))  # fmt: skip
    return rows


SCENARIOS = (s1_control, s2_missingness, s3_unit_change, s4_new_category, s5_covariate_shift, s6_concept_change,
             s7_error_slice, s8_outliers, s9_correlation, s10_no_labels, s11_shap_ground_truth)  # fmt: skip


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    rows = [row for scenario in SCENARIOS for row in scenario()]
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "diagnosis_experiments.json").write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    lines = ["| Scenario | Expected | Actual | Issues reported | Result |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.scenario} | {r.expected} | {r.actual} | {'; '.join(r.issues) or '—'} | {'PASS' if r.passed else 'FAIL'} |")
    (out / "diagnosis_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in rows:
        print("PASS" if r.passed else "FAIL", r.scenario, "|", r.actual, "|", "; ".join(r.issues))
    print(f"{sum(r.passed for r in rows)} passed, {sum(not r.passed for r in rows)} failed")


if __name__ == "__main__":
    main()
