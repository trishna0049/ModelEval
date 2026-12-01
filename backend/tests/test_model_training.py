"""Unit tests for model training, evaluation, leakage safeguards and artifacts (no database)."""

import os
import stat
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import UnprocessableError
from app.services.datasets.validation import CsvDialect
from app.services.models.artifacts import (
    ArtifactError,
    ArtifactIntegrityError,
    ModelArtifactStore,
)
from app.services.models.catalog import ALGORITHMS, get_algorithm, validate_hyperparameters
from app.services.models.training import (
    TrainingConfig,
    TrainingError,
    find_target_leaks,
    load_frame,
    split_indices,
    train_and_evaluate,
)

FAST = {
    "random_forest_classifier": {"n_estimators": 25},
    "gradient_boosting_classifier": {"n_estimators": 25},
    "xgboost_classifier": {"n_estimators": 25},
    "random_forest_regressor": {"n_estimators": 25},
    "gradient_boosting_regressor": {"n_estimators": 25},
    "xgboost_regressor": {"n_estimators": 25},
}


def make_config(
    task: str,
    algorithm: str,
    *,
    numeric: list[str],
    categorical: list[str] = (),  # type: ignore[assignment]
    target: str = "y",
    **overrides,
) -> TrainingConfig:
    spec = get_algorithm(algorithm, task)
    base = TrainingConfig(
        task_type=task,
        algorithm=spec,
        hyperparameters=validate_hyperparameters(spec, FAST.get(algorithm, {})),
        target_column=target,
        numeric_features=list(numeric),
        categorical_features=list(categorical),
        split_strategy="random",
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        stratify=True,
        time_column=None,
        time_is_numeric=False,
        class_weighting="none",
        positive_class=None,
        random_seed=7,
        n_jobs=1,
        max_classes=50,
        onehot_max_categories=20,
    )
    return replace(base, **overrides)


def classification_frame(n: int = 600, seed: int = 0, classes: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    city = rng.choice(["oslo", "rome", "lima"], size=n)
    score = x1 + 0.5 * x2 + (city == "rome") * 0.8 + rng.normal(scale=0.5, size=n)
    if classes == 2:
        y = np.where(score > 0.3, "yes", "no")
    else:
        y = np.select([score < -0.5, score < 0.7], ["low", "mid"], "high")
    frame = pd.DataFrame({"x1": x1, "x2": x2, "city": city.astype(object), "y": y.astype(object)})
    frame.loc[rng.choice(n, 30, replace=False), "x1"] = np.nan  # missing values
    frame.loc[rng.choice(n, 20, replace=False), "city"] = np.nan
    return frame


def regression_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    city = rng.choice(["oslo", "rome"], size=n)
    y = 3 * x1 - 2 * x2 + (city == "rome") * 1.5 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "city": city.astype(object), "y": y})


# -- every supported algorithm --------------------------------------------------


@pytest.mark.parametrize(
    "algorithm", [a for a, spec in ALGORITHMS.items() if spec.task_type == "classification"]
)
def test_each_classifier_trains_and_reports_all_metrics(algorithm: str) -> None:
    config = make_config("classification", algorithm, numeric=["x1", "x2"], categorical=["city"])
    result = train_and_evaluate(classification_frame(), config)
    sizes = result.split_sizes
    assert sizes["train"] + sizes["validation"] + sizes["test"] == 600
    for split in ("train", "validation", "test"):
        metrics = result.metrics[split]
        assert metrics["rows"] == sizes[split]
        for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
            assert 0.0 <= metrics[name] <= 1.0, (split, name)
        assert metrics["log_loss"] > 0
    assert result.metrics["test"]["roc_auc"] > 0.75  # learnable signal
    assert sum(map(sum, result.details["confusion_matrices"]["test"])) == sizes["test"]
    assert result.metrics["baseline_test"]["strategy"] == "most_frequent"
    assert result.label_classes == ["no", "yes"]
    assert {i["feature"] for i in result.details["feature_importances"]} == {"x1", "x2", "city"}


@pytest.mark.parametrize(
    "algorithm", [a for a, spec in ALGORITHMS.items() if spec.task_type == "regression"]
)
def test_each_regressor_trains_and_reports_metrics(algorithm: str) -> None:
    config = make_config("regression", algorithm, numeric=["x1", "x2"], categorical=["city"])
    result = train_and_evaluate(regression_frame(), config)
    test = result.metrics["test"]
    assert set(test) >= {"rows", "mae", "rmse", "r2"}
    assert test["rmse"] >= test["mae"] > 0
    assert test["r2"] > 0.6
    baseline = result.metrics["baseline_test"]
    assert baseline["strategy"] == "train_mean" and baseline["rmse"] > test["rmse"]


def test_multiclass_uses_macro_averages_and_ovr_auc() -> None:
    config = make_config("classification", "logistic_regression", numeric=["x1", "x2"],
                         categorical=["city"])  # fmt: skip
    result = train_and_evaluate(classification_frame(classes=3), config)
    test = result.metrics["test"]
    assert test["averaging"] == "macro"
    assert test["roc_auc"] is not None and "f1_weighted" in test
    assert len(result.details["confusion_matrices"]["test"]) == 3
    assert result.positive_class is None


# -- splits -----------------------------------------------------------------------


def test_random_split_is_disjoint_exhaustive_and_stratified() -> None:
    labels = np.array([0] * 900 + [1] * 100)
    parts, _ = split_indices(1000, strategy="random", fractions=(0.7, 0.15, 0.15), seed=1,
                             stratify_labels=labels)  # fmt: skip
    train, val, test = parts["train"], parts["validation"], parts["test"]
    assert len(set(train) | set(val) | set(test)) == 1000
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    assert (len(val), len(test)) == (150, 150)
    for idx in (train, val, test):
        assert labels[idx].mean() == pytest.approx(0.1, abs=0.01)


def test_chronological_split_trains_on_the_past_only(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n = 400
    days = pd.date_range("2024-01-01", periods=n, freq="D")
    order = rng.permutation(n)  # rows are shuffled in the file
    frame = pd.DataFrame(
        {
            "when": days[order].strftime("%Y-%m-%d").astype(object),
            "x1": rng.normal(size=n),
            "y": rng.choice(["a", "b"], size=n).astype(object),
        }
    )
    config = make_config("classification", "logistic_regression", numeric=["x1"],
                         split_strategy="chronological", time_column="when",
                         time_is_numeric=False)  # fmt: skip
    result = train_and_evaluate(frame, config)
    when = pd.to_datetime(frame["when"])
    train, val, test = (result.indices[k] for k in ("train", "validation", "test"))
    assert when.iloc[train].max() < when.iloc[val].min()
    assert when.iloc[val].max() < when.iloc[test].min()


# -- leakage safeguards ---------------------------------------------------------------


def test_preprocessing_is_fitted_on_training_rows_only() -> None:
    frame = classification_frame()
    # Make non-training rows very different, so full-data statistics would be detectable.
    config = make_config("classification", "logistic_regression", numeric=["x1", "x2"],
                         categorical=["city"])  # fmt: skip
    result = train_and_evaluate(frame, config)
    train = result.indices["train"]
    numeric = result.pipeline.named_steps["preprocess"].named_transformers_["num"]
    imputer, scaler = numeric.named_steps["impute"], numeric.named_steps["scale"]

    expected_median = np.nanmedian(frame[["x1", "x2"]].to_numpy()[train], axis=0)
    assert imputer.statistics_ == pytest.approx(expected_median)
    full_median = np.nanmedian(frame[["x1", "x2"]].to_numpy(), axis=0)
    assert not np.allclose(imputer.statistics_, full_median)

    imputed_train = frame[["x1", "x2"]].iloc[train].fillna(dict(zip(["x1", "x2"], expected_median)))
    assert scaler.mean_ == pytest.approx(imputed_train.mean().to_numpy())
    encoder = result.pipeline.named_steps["preprocess"].named_transformers_["cat"]["encode"]
    assert encoder.n_features_in_ == 1


def test_feature_that_copies_the_target_is_rejected() -> None:
    frame = classification_frame()
    frame["answer"] = frame["y"].map({"yes": "Y", "no": "N"})
    config = make_config("classification", "logistic_regression", numeric=["x1"],
                         categorical=["answer"])  # fmt: skip
    with pytest.raises(TrainingError, match="Target leakage.*answer"):
        train_and_evaluate(frame, config)


def test_regression_feature_linear_in_target_is_rejected() -> None:
    frame = regression_frame()
    frame["leak"] = frame["y"] * 2 + 1
    assert find_target_leaks(frame[["x1", "leak"]], frame["y"].to_numpy(), "regression") == ["leak"]


def test_held_out_metrics_are_not_training_metrics() -> None:
    rng = np.random.default_rng(11)
    n = 800
    frame = pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n),
         "y": rng.choice(["a", "b"], size=n).astype(object)}  # pure noise labels
    )  # fmt: skip
    config = make_config("classification", "random_forest_classifier", numeric=["x1", "x2"],
                         hyperparameters={"n_estimators": 50, "max_depth": None,
                                          "min_samples_leaf": 1, "max_features": "sqrt"})  # fmt: skip
    result = train_and_evaluate(frame, config)
    assert result.metrics["train"]["accuracy"] > 0.95  # memorised
    assert result.metrics["test"]["accuracy"] < 0.65  # honest held-out estimate

    test_idx = result.indices["test"]
    labels = frame["y"].iloc[test_idx].map({"a": 0, "b": 1}).to_numpy()
    predicted = result.pipeline.predict(frame[["x1", "x2"]].iloc[test_idx])
    assert result.metrics["test"]["accuracy"] == pytest.approx((predicted == labels).mean())


def test_duplicate_rows_across_splits_are_reported() -> None:
    frame = classification_frame(n=300)
    frame = pd.concat([frame, frame.iloc[:150]], ignore_index=True)
    config = make_config("classification", "logistic_regression", numeric=["x1", "x2"])
    result = train_and_evaluate(frame, config)
    assert any("exactly duplicate a training row" in w for w in result.warnings)


def test_identifier_features_are_flagged() -> None:
    frame = classification_frame()
    frame["row_id"] = np.arange(len(frame), dtype=float)
    config = make_config("classification", "logistic_regression", numeric=["x1", "row_id"],
                         identifier_columns=("row_id",))  # fmt: skip
    result = train_and_evaluate(frame, config)
    assert any("row_id" in w and "Identifier" in w for w in result.warnings)


# -- class imbalance ---------------------------------------------------------------------


def test_balanced_class_weights_raise_minority_recall() -> None:
    rng = np.random.default_rng(5)
    n = 3000
    x = rng.normal(size=(n, 2))
    y = np.where(x[:, 0] + rng.normal(scale=0.8, size=n) > 2.0, "fraud", "ok")
    frame = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y.astype(object)})
    common = {"numeric": ["x1", "x2"]}
    plain = train_and_evaluate(frame, make_config("classification", "logistic_regression", **common))
    balanced = train_and_evaluate(
        frame, make_config("classification", "logistic_regression", class_weighting="balanced",
                           **common)  # fmt: skip
    )
    assert plain.positive_class == "fraud"  # minority class by default
    assert balanced.metrics["test"]["recall"] > plain.metrics["test"]["recall"]


def test_explicit_positive_class_and_invalid_positive_class() -> None:
    frame = classification_frame()
    config = make_config("classification", "logistic_regression", numeric=["x1"],
                         positive_class="no")  # fmt: skip
    assert train_and_evaluate(frame, config).positive_class == "no"
    with pytest.raises(TrainingError, match="Positive class"):
        train_and_evaluate(frame, replace(config, positive_class="maybe"))


# -- reproducibility ---------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["random_forest_classifier", "xgboost_classifier"])
def test_same_seed_reproduces_results(algorithm: str) -> None:
    frame = classification_frame()
    config = make_config("classification", algorithm, numeric=["x1", "x2"], categorical=["city"])
    first, second = train_and_evaluate(frame, config), train_and_evaluate(frame, config)
    assert first.metrics == second.metrics
    np.testing.assert_array_equal(first.indices["test"], second.indices["test"])
    other = train_and_evaluate(frame, replace(config, random_seed=8))
    assert not np.array_equal(first.indices["test"], other.indices["test"])


# -- robustness ----------------------------------------------------------------------------


def test_unseen_categories_and_missing_targets() -> None:
    frame = classification_frame()
    frame.loc[frame.index[-5:], "city"] = "never-seen"
    frame.loc[frame.index[:7], "y"] = np.nan
    config = make_config("classification", "xgboost_classifier", numeric=["x1"],
                         categorical=["city"])  # fmt: skip
    result = train_and_evaluate(frame, config)
    assert result.split_sizes["rows_dropped_missing_target"] == 7
    assert any("missing target" in w for w in result.warnings)


def test_single_class_and_too_few_rows_are_rejected() -> None:
    frame = classification_frame()
    frame["y"] = "same"
    config = make_config("classification", "logistic_regression", numeric=["x1"])
    with pytest.raises(TrainingError, match="2 to 50 classes"):
        train_and_evaluate(frame, config)
    with pytest.raises(TrainingError, match="At least 20 rows"):
        train_and_evaluate(classification_frame().head(10), config)


def test_load_frame_types_columns_and_missing_tokens(tmp_path: Path) -> None:
    path = tmp_path / "d.csv"
    path.write_text("id,x1,city,y\n1,1.5,oslo,1\n2,NA,,0\n3,2.5,null,1\n")
    config = make_config("classification", "logistic_regression", numeric=["x1"],
                         categorical=["city"])  # fmt: skip
    frame = load_frame(path, CsvDialect("utf-8", ","), ["id", "x1", "city", "y"], config, 100)
    assert list(frame.columns) == ["x1", "city", "y"]  # only the needed columns
    assert frame["x1"].isna().sum() == 1 and frame["city"].isna().sum() == 2
    assert frame["y"].tolist() == ["1", "0", "1"]  # class labels kept as text


# -- hyperparameters ----------------------------------------------------------------------------


def test_hyperparameter_validation() -> None:
    rf = get_algorithm("random_forest_classifier", "classification")
    params = validate_hyperparameters(rf, {"n_estimators": 50})
    assert params == {"n_estimators": 50, "max_depth": None, "min_samples_leaf": 1,
                      "max_features": "sqrt"}  # fmt: skip
    for bad in ({"n_estimators": 5}, {"n_estimators": 1.5}, {"max_features": "most"},
                {"learning_rate": 0.1}, {"n_estimators": True}):  # fmt: skip
        with pytest.raises(UnprocessableError):
            validate_hyperparameters(rf, bad)
    with pytest.raises(UnprocessableError, match="classification algorithm"):
        get_algorithm("xgboost_classifier", "regression")
    with pytest.raises(UnprocessableError, match="Unknown algorithm"):
        get_algorithm("svm", "classification")


# -- artifacts ------------------------------------------------------------------------------------


def test_artifact_round_trip_is_read_only_and_verified(tmp_path: Path) -> None:
    frame = classification_frame()
    config = make_config("classification", "xgboost_classifier", numeric=["x1", "x2"],
                         categorical=["city"])  # fmt: skip
    result = train_and_evaluate(frame, config)
    store = ModelArtifactStore(tmp_path / "models")
    store.ensure_ready()
    run_id = uuid.uuid4()
    saved = store.save(run_id, {"pipeline": result.pipeline, "label_classes": result.label_classes})
    path = store.path_for_key(saved.key)
    assert path.is_file() and saved.size_bytes == path.stat().st_size
    assert not os.stat(path).st_mode & stat.S_IWRITE

    loaded = store.load(saved.key, saved.sha256)
    X = frame[["x1", "x2", "city"]]
    np.testing.assert_array_equal(loaded["pipeline"].predict_proba(X), result.pipeline.predict_proba(X))
    assert loaded["label_classes"] == ["no", "yes"]

    with pytest.raises(ArtifactIntegrityError):
        store.load(saved.key, "0" * 64)
    with pytest.raises(ArtifactError):
        store.path_for_key("../../etc/passwd")
    store.delete(run_id)
    assert not path.exists()
