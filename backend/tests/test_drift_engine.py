"""Unit tests for the drift engine: statistics, severity, schema, predictions, performance."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from app.schemas.dataset import ColumnSchema, SchemaInference
from app.schemas.monitoring import DriftConfig, PerformanceConfig, PsiThresholds
from app.services.monitoring import severity as sev
from app.services.monitoring import stats
from app.services.monitoring.drift import FeatureSpec, analyze_features
from app.services.monitoring.performance import evaluate
from app.services.monitoring.predictions import pipeline_input_types, predict, prediction_drift
from app.services.monitoring.schema import validate_schema
from app.services.monitoring.sequential import PageHinkleyConfig, batch_means, page_hinkley
from tests.test_model_training import classification_frame, make_config, regression_frame
from app.services.models.training import train_and_evaluate

RNG = np.random.default_rng


# -- KS / PSI / JS / chi-square -----------------------------------------------------------


def test_ks_matches_scipy_and_detects_mean_shift() -> None:
    rng = RNG(1)
    a, b = rng.normal(0, 1, 1000), rng.normal(0.5, 1, 1000)
    result = stats.ks_test(a, b)
    expected = scipy_stats.ks_2samp(a, b)
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.p_value < 1e-10


def test_numeric_psi_uses_reference_quantile_bins() -> None:
    rng = RNG(2)
    ref = rng.normal(100, 15, 5000)
    edges = stats.quantile_edges(ref, 10)
    assert edges.size == 9
    counts = stats.bin_counts(ref, edges)
    assert counts.sum() == 5000 and np.all(np.abs(counts - 500) <= 2)  # ~equal-mass bins
    same = stats.psi(counts.astype(float), stats.bin_counts(rng.normal(100, 15, 5000), edges).astype(float))
    shifted = stats.psi(counts.astype(float), stats.bin_counts(rng.normal(130, 15, 5000), edges).astype(float))
    assert same < 0.02 < 0.25 < shifted


def test_psi_hand_computed_and_zero_bins_are_finite() -> None:
    ref, prod = np.array([50.0, 50.0]), np.array([80.0, 20.0])
    q = (ref + 0.5) / (100 + 1.0)
    p = (prod + 0.5) / (100 + 1.0)
    assert stats.psi(ref, prod) == pytest.approx(np.sum((p - q) * np.log(p / q)))
    assert np.isfinite(stats.psi(np.array([100.0, 0.0]), np.array([0.0, 100.0])))


def test_tied_values_share_a_bin() -> None:
    ref = np.array([1.0] * 80 + [2.0] * 20)
    edges = stats.quantile_edges(ref, 10)
    assert edges.tolist() == [1.0, 2.0] or edges.tolist() == [1.0]
    assert stats.bin_counts(np.array([1.0, 1.0, 2.0]), edges).sum() == 3


def test_js_divergence_bounds_and_symmetry() -> None:
    a, b = np.array([70.0, 20.0, 10.0]), np.array([20.0, 60.0, 20.0])
    assert stats.js_divergence(a, a) == pytest.approx(0.0, abs=1e-12)
    assert stats.js_divergence(a, b) == pytest.approx(stats.js_divergence(b, a))
    assert stats.js_divergence(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)


def test_categorical_vocabulary_new_and_missing_categories() -> None:
    vocab, ref, prod, new, missing = stats.category_counts(["a", "a", "b", "c"], ["a", "b", "d", "d"], 50)
    assert set(vocab) == {"a", "b", "c", "d"} and new == ["d"] and missing == ["c"]
    assert ref[vocab.index("d")] == 0 and prod[vocab.index("d")] == 2


def test_rare_categories_are_pooled_beyond_max_categories() -> None:
    ref = ["a"] * 50 + ["b"] * 30 + [f"r{i}" for i in range(20)]
    vocab, ref_counts, prod_counts, _, _ = stats.category_counts(ref, ref, 5)
    assert len(vocab) == 5 and vocab[-1] == stats.OTHER and ref_counts.sum() == 100


def test_chi_square_detects_shift_and_reports_effect_size() -> None:
    result = stats.chi_square_test(np.array([700.0, 200.0, 100.0]), np.array([200.0, 600.0, 200.0]))
    expected = scipy_stats.chi2_contingency(np.array([[700, 200, 100], [200, 600, 200]]), correction=False)
    assert result.statistic == pytest.approx(expected[0]) and result.valid
    assert 0.4 < result.effect_size < 1


def test_chi_square_pools_sparse_categories_and_flags_invalid_tests() -> None:
    pooled = stats.chi_square_test(np.array([500.0, 480.0, 2.0, 1.0]), np.array([490.0, 500.0, 1.0, 3.0]))
    assert pooled.valid and "pooled" in pooled.note
    tiny = stats.chi_square_test(np.array([3.0, 1.0]), np.array([1.0, 3.0]))
    assert not tiny.valid and "not reliable" in tiny.note


def test_benjamini_hochberg_matches_reference_values() -> None:
    p = [0.01, 0.04, 0.03, 0.005, None, 0.5]
    adjusted = stats.benjamini_hochberg(p)
    # Reference: R p.adjust(c(.01,.04,.03,.005,.5), "BH") = .025 .05 .05 .025 .5
    assert adjusted == pytest.approx([0.025, 0.05, 0.05, 0.025, None, 0.5])


# -- severity ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("psi", "significant", "expected"),
    [
        (0.05, True, ("none", "significant_negligible")),
        (0.05, False, ("none", "no_drift")),
        (0.15, True, ("low", "drift")),
        (0.6, True, ("critical", "drift")),
        (0.6, False, ("none", "not_significant")),
        (0.6, None, ("moderate", "drift_unconfirmed")),
        (0.15, None, ("low", "drift_unconfirmed")),
    ],
)
def test_severity_rules(psi: float, significant: bool | None, expected: tuple[str, str]) -> None:
    assert sev.classify(sev.psi_band(psi, PsiThresholds()), significant) == expected


def test_overall_rules() -> None:
    assert sev.overall([None, None], 0.3)["status"] == "insufficient_data"
    assert sev.overall(["none", "none", "low", "none", "none"], 0.3)["status"] == "minor_drift"
    assert sev.overall(["none", "low", "low"], 0.3)["status"] == "drift"
    assert sev.overall(["none"] * 9 + ["high"], 0.3) == {"status": "drift", "severity": "high", "analysed": 10,
                                                         "drifted": 1, "drift_share": 0.1}  # fmt: skip


def test_feature_threshold_override_changes_severity() -> None:
    rng = RNG(4)
    ref, prod = pd.DataFrame({"x": rng.normal(0, 1, 3000)}), pd.DataFrame({"x": rng.normal(0.35, 1, 3000)})
    specs = [FeatureSpec("x", "numerical", "float")]
    default = analyze_features(specs, ref, prod, DriftConfig())[0]
    strict = analyze_features(specs, ref, prod, DriftConfig(feature_thresholds={
        "x": PsiThresholds(low=0.01, moderate=0.02, high=0.05, critical=0.08)}))[0]  # fmt: skip
    assert sev.rank(strict["severity"]) > sev.rank(default["severity"])
    assert strict["thresholds"]["low"] == 0.01


def test_multiple_testing_correction_is_applied_across_features() -> None:
    rng = RNG(5)
    n = 300
    ref = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(20)})
    prod = pd.DataFrame({f"f{i}": rng.normal(0, 1, n) for i in range(20)})
    specs = [FeatureSpec(f"f{i}", "numerical", "float") for i in range(20)]
    bh = analyze_features(specs, ref, prod, DriftConfig())
    raw = analyze_features(specs, ref, prod, DriftConfig(multiple_testing="none"))
    assert all(b["adjusted_p_value"] >= b["p_value"] for b in bh)
    assert all(r["adjusted_p_value"] == r["p_value"] for r in raw)
    assert sum(b["significant"] for b in bh) <= sum(r["significant"] for r in raw)


def test_missing_rate_change_and_insufficient_samples() -> None:
    rng = RNG(6)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 500)})
    prod_values = rng.normal(0, 1, 500)
    prod_values[:150] = np.nan
    result = analyze_features([FeatureSpec("x", "numerical", "float")], ref, pd.DataFrame({"x": prod_values}), DriftConfig())[0]
    assert result["missing_rate_flag"] and result["missing_rate_change"] == pytest.approx(0.3)
    tiny = analyze_features([FeatureSpec("x", "numerical", "float")], ref.head(10), ref.head(10), DriftConfig())[0]
    assert tiny["status"] == "insufficient_data" and tiny["severity"] is None


def test_disabling_ks_gives_unconfirmed_drift() -> None:
    rng = RNG(7)
    ref, prod = pd.DataFrame({"x": rng.normal(0, 1, 2000)}), pd.DataFrame({"x": rng.normal(2, 1, 2000)})
    config = DriftConfig(methods={"ks": False, "chi_square": True, "jensen_shannon": True})
    result = analyze_features([FeatureSpec("x", "numerical", "float")], ref, prod, config)[0]
    assert result["status"] == "drift_unconfirmed" and result["severity"] == "moderate" and result["p_value"] is None


# -- sequential ---------------------------------------------------------------------------------------


def test_page_hinkley_needs_enough_batches_and_detects_both_directions() -> None:
    config = PageHinkleyConfig(delta=0.05, threshold=1.0, min_batches=10)
    assert not page_hinkley(np.zeros(5), config).sufficient
    up = page_hinkley(np.r_[np.zeros(15), np.full(10, 1.0)], config)
    down = page_hinkley(np.r_[np.zeros(15), np.full(10, -1.0)], config)
    assert up.detections and up.directions[0] == "increase" and up.detections[0] >= 15
    assert down.detections and down.directions[0] == "decrease"
    assert not page_hinkley(np.zeros(40), config).detections


def test_batch_means_merges_small_tail() -> None:
    means, bounds = batch_means(np.arange(1050, dtype=float), 500)
    assert bounds == [(0, 500), (500, 1050)] and means[0] == pytest.approx(249.5)


# -- schema ---------------------------------------------------------------------------------------------


def _column(name: str, kind: str, data_type: str, missing_pct: float = 0.0) -> ColumnSchema:
    return ColumnSchema(name=name, position=0, kind=kind, data_type=data_type, non_missing_count=100,
                        missing_count=0, missing_pct=missing_pct, unique_count=10, unique_count_exact=True,
                        is_constant=False, is_identifier_candidate=False, kind_reason="")  # fmt: skip


def _schema(columns: list[ColumnSchema], identifiers: tuple[str, ...] = ()) -> SchemaInference:
    return SchemaInference(columns=columns, target_suggestions=[], identifier_columns=list(identifiers),
                           recommended_feature_columns=[])  # fmt: skip


def test_schema_validation_reports_every_kind_of_issue() -> None:
    reference = _schema([_column("a", "numerical", "float"), _column("b", "categorical", "string"),
                         _column("id", "numerical", "integer"), _column("y", "categorical", "string"),
                         _column("c", "numerical", "float")], identifiers=("id",))  # fmt: skip
    production = _schema([_column("a", "numerical", "float", missing_pct=20), _column("b", "numerical", "float"),
                          _column("id", "numerical", "integer"), _column("extra", "categorical", "string"),
                          _column("y", "categorical", "string")])  # fmt: skip
    report = validate_schema(model_features=["a", "b", "id", "c"], target_column="y", reference=reference,
                             production=production, reference_rows=1000, production_rows=30, config=DriftConfig())  # fmt: skip
    assert report.status == "incompatible"
    assert report.type_mismatches == ["b"] and report.missing_features == ["c"]
    assert report.excluded_features == ["id"] and report.extra_columns == ["extra"]
    assert report.features_to_analyse == ["a"] and report.labels_available
    assert not report.predictions_possible
    assert any("missing values changed" in w for w in report.warnings)
    assert any("fewer than the minimum sample size" in w for w in report.warnings)
    included = validate_schema(model_features=["a"], target_column="y", reference=reference, production=production,
                               reference_rows=1000, production_rows=1000,
                               config=DriftConfig(include_target=True, include_identifiers=True))  # fmt: skip
    assert included.features_to_analyse == ["a", "y"] and included.status == "compatible_with_warnings"


# -- predictions and performance --------------------------------------------------------------------------------


def _trained_classifier():  # type: ignore[no-untyped-def]
    frame = classification_frame(n=800)
    config = make_config("classification", "logistic_regression", numeric=["x1", "x2"], categorical=["city"])
    return frame, train_and_evaluate(frame, config)


def test_prediction_drift_classification_and_regression() -> None:
    frame, result = _trained_classifier()
    numeric, categorical = pipeline_input_types(result.pipeline)
    assert (numeric, categorical) == (["x1", "x2"], ["city"])
    X = frame[["x1", "x2", "city"]]
    shifted = X.assign(x1=X["x1"] + 2.0)
    same = prediction_drift(task_type="classification", label_classes=result.label_classes, positive_class="yes",
                            reference=predict(result.pipeline, X, "classification"),
                            production=predict(result.pipeline, X.sample(frac=1, random_state=1), "classification"),
                            config=DriftConfig())  # fmt: skip
    drifted = prediction_drift(task_type="classification", label_classes=result.label_classes, positive_class="yes",
                               reference=predict(result.pipeline, X, "classification"),
                               production=predict(result.pipeline, shifted, "classification"), config=DriftConfig())  # fmt: skip
    assert same["status"] == "no_drift" and drifted["status"] == "drift"
    assert {o["name"] for o in drifted["outputs"]} == {"predicted_class", "positive_class_probability"}
    yes = next(c for c in drifted["class_changes"] if c["class"] == "yes")
    assert yes["change"] > 0.2

    reg_frame = regression_frame()
    reg = train_and_evaluate(reg_frame, make_config("regression", "linear_regression", numeric=["x1", "x2"],
                                                    categorical=["city"], hyperparameters={"fit_intercept": True}))  # fmt: skip
    Xr = reg_frame[["x1", "x2", "city"]]
    out = prediction_drift(task_type="regression", label_classes=None, positive_class=None,
                           reference=predict(reg.pipeline, Xr, "regression"),
                           production=predict(reg.pipeline, Xr.assign(x1=Xr["x1"] + 1), "regression"),
                           config=DriftConfig())  # fmt: skip
    assert out["status"] == "drift" and out["mean_change"] == pytest.approx(3.0, abs=0.3)


def test_performance_with_and_without_enough_labels() -> None:
    frame, result = _trained_classifier()
    X, labels = frame[["x1", "x2", "city"]], frame["y"]
    reference = result.metrics["test"]
    stable = evaluate(task_type="classification", pipeline=result.pipeline, X=X, labels=labels,
                      label_classes=result.label_classes, positive_class=result.positive_class,
                      reference_metrics=reference, config=PerformanceConfig(), seed=1)  # fmt: skip
    assert stable["status"] in ("stable", "improved") and stable["labelled_rows"] == 800
    assert stable["primary_metric"] == "roc_auc" and len(stable["confidence_interval"]) == 2

    flipped = labels.map({"yes": "no", "no": "yes"})  # the relationship is inverted
    degraded = evaluate(task_type="classification", pipeline=result.pipeline, X=X, labels=flipped,
                        label_classes=result.label_classes, positive_class=result.positive_class,
                        reference_metrics=reference, config=PerformanceConfig(), seed=1)  # fmt: skip
    assert degraded["status"] == "degraded" and degraded["primary_value"] < 0.5

    few = evaluate(task_type="classification", pipeline=result.pipeline, X=X.head(20), labels=labels.head(20),
                   label_classes=result.label_classes, positive_class=result.positive_class,
                   reference_metrics=reference, config=PerformanceConfig(), seed=1)  # fmt: skip
    assert few["status"] == "insufficient_data" and "metrics" not in few

    unseen = labels.copy()
    unseen.iloc[:5] = "maybe"
    partial = evaluate(task_type="classification", pipeline=result.pipeline, X=X, labels=unseen,
                       label_classes=result.label_classes, positive_class=result.positive_class,
                       reference_metrics=reference, config=PerformanceConfig(bootstrap_resamples=0), seed=1)  # fmt: skip
    assert partial["labelled_rows"] == 795 and any("never saw" in n for n in partial["notes"])
