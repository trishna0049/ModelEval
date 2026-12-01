"""Model training and evaluation.

Leakage safeguards, in order of application:

1. The target can never be a feature (rejected at request validation).
2. Rows are split into disjoint train / validation / test index sets *before* anything
   is fitted. Chronological splits order rows by time so the model never trains on the
   future of the rows it is evaluated on.
3. All preprocessing (imputation, scaling, one-hot encoding) lives inside one sklearn
   ``Pipeline`` fitted on the training split only; validation and test rows are only
   ever transformed with statistics learned from training rows.
4. Class weights for imbalance are computed from training labels only.
5. Features that reproduce the target exactly on the training split are rejected, and
   identifier-like features and test rows duplicating training rows are reported.
6. Metrics are computed separately per split and stored under explicit keys; the
   training-set score is labelled as such and never presented as test performance.
"""

import logging
import platform
import warnings as py_warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from app.services.datasets.profiling import _PANDAS_NA_VALUES
from app.services.datasets.validation import MISSING_TOKENS, CsvDialect
from app.services.models import metrics as m
from app.services.models.catalog import Algorithm

logger = logging.getLogger(__name__)

MIN_ROWS = 20
MAX_IMPORTANCES = 50
_MISSING_CATEGORY = "__missing__"


class TrainingError(Exception):
    """Training cannot proceed; the message is safe to show to users."""


@dataclass(frozen=True)
class TrainingConfig:
    task_type: str
    algorithm: Algorithm
    hyperparameters: dict[str, Any]
    target_column: str
    numeric_features: list[str]
    categorical_features: list[str]
    split_strategy: str
    train_fraction: float
    validation_fraction: float
    test_fraction: float
    stratify: bool
    time_column: str | None
    time_is_numeric: bool
    class_weighting: str
    positive_class: str | None
    random_seed: int
    n_jobs: int
    max_classes: int
    onehot_max_categories: int
    identifier_columns: tuple[str, ...] = ()

    @property
    def feature_columns(self) -> list[str]:
        return [*self.numeric_features, *self.categorical_features]


@dataclass
class TrainingResult:
    pipeline: Pipeline
    label_classes: list[str] | None
    positive_class: str | None
    split_sizes: dict[str, int]
    metrics: dict[str, Any]
    details: dict[str, Any]
    warnings: list[str]
    environment: dict[str, str]
    indices: dict[str, np.ndarray] = field(repr=False)


Progress = Callable[[str], None]


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _clean_text(series: pd.Series) -> pd.Series:
    values = series.astype(object)
    missing = values.isna() | values.map(
        lambda v: isinstance(v, str) and v.strip().lower() in MISSING_TOKENS
    )
    return values.where(~missing, np.nan)


def load_frame(
    path: Path,
    dialect: CsvDialect,
    all_columns: list[str],
    config: TrainingConfig,
    max_rows: int,
) -> pd.DataFrame:
    """Read only the columns needed for training, typed for the pipeline."""
    needed = list(dict.fromkeys([*config.feature_columns, config.target_column]))
    if config.time_column and config.time_column not in needed:
        needed.append(config.time_column)
    as_text = set(config.categorical_features)
    if config.task_type == "classification":
        as_text.add(config.target_column)
    if config.time_column and not config.time_is_numeric:
        as_text.add(config.time_column)

    frame = pd.read_csv(
        path,
        sep=dialect.delimiter,
        quotechar=dialect.quotechar,
        header=0,
        names=all_columns,
        usecols=needed,
        encoding=dialect.encoding,
        na_values=_PANDAS_NA_VALUES,
        keep_default_na=False,
        skip_blank_lines=True,
        dtype={name: str for name in as_text},
        nrows=max_rows,
        engine="c",
    )
    for name in needed:
        if name in as_text:
            frame[name] = _clean_text(frame[name])
        else:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
    return frame


# ---------------------------------------------------------------------------
# Target and splits
# ---------------------------------------------------------------------------


def _sorted_labels(values: pd.Series) -> list[str]:
    labels = [str(v) for v in values.unique()]
    try:
        return sorted(labels, key=float)
    except ValueError:
        return sorted(labels)


def _time_order_values(series: pd.Series, numeric: bool) -> pd.Series:
    if numeric:
        return series.astype("float64")
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    unparsed = int(series.notna().sum() - parsed.notna().sum())
    if series.notna().sum() and unparsed / series.notna().sum() > 0.05:
        raise TrainingError(
            f"The time column '{series.name}' could not be read as dates or numbers "
            f"for {unparsed:,} rows."
        )
    # Seconds since the epoch; NaT becomes NaN.
    return (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def split_indices(
    n_rows: int,
    *,
    strategy: str,
    fractions: tuple[float, float, float],
    seed: int,
    stratify_labels: np.ndarray | None = None,
    order_values: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Disjoint, exhaustive train/validation/test index sets."""
    notes: list[str] = []
    _, validation_fraction, test_fraction = fractions
    n_test = max(1, round(n_rows * test_fraction))
    n_validation = max(1, round(n_rows * validation_fraction))
    n_train = n_rows - n_test - n_validation
    if n_train < 2:
        raise TrainingError("Not enough rows for the requested split.")

    if strategy == "chronological":
        assert order_values is not None
        order = np.argsort(order_values, kind="stable")
        parts = {
            "train": order[:n_train],
            "validation": order[n_train : n_train + n_validation],
            "test": order[n_train + n_validation :],
        }
        boundaries = (
            (order_values[parts["train"]].max(), order_values[parts["validation"]].min()),
            (order_values[parts["validation"]].max(), order_values[parts["test"]].min()),
        )
        if any(left == right for left, right in boundaries):
            notes.append(
                "Some rows share a timestamp across a split boundary; rows with equal "
                "timestamps may fall on either side."
            )
    else:
        index = np.arange(n_rows)
        try:
            rest, test = train_test_split(
                index, test_size=n_test, random_state=seed, stratify=stratify_labels
            )
            train, validation = train_test_split(
                rest,
                test_size=n_validation,
                random_state=seed,
                stratify=None if stratify_labels is None else stratify_labels[rest],
            )
        except ValueError:
            notes.append(
                "Stratified splitting was not possible (a class has too few rows); a plain "
                "random split was used."
            )
            rest, test = train_test_split(index, test_size=n_test, random_state=seed)
            train, validation = train_test_split(rest, test_size=n_validation, random_state=seed)
        parts = {"train": train, "validation": validation, "test": test}
    return {name: np.sort(values) for name, values in parts.items()}, notes


# ---------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------


def find_target_leaks(X: pd.DataFrame, y: np.ndarray, task_type: str) -> list[str]:
    """Features that reproduce the target exactly on the given (training) rows."""
    leaks: list[str] = []
    target = pd.Series(y, index=X.index)
    for column in X.columns:
        pair = pd.DataFrame({"f": X[column], "y": target}).dropna()
        if len(pair) < 2:
            continue
        if task_type == "classification":
            if (
                pair["f"].nunique() == pair["y"].nunique()
                and pair.groupby("f")["y"].nunique().max() == 1
                and pair.groupby("y")["f"].nunique().max() == 1
            ):
                leaks.append(column)
        elif pd.api.types.is_numeric_dtype(pair["f"]):
            f = pair["f"].to_numpy(dtype=float)
            t = pair["y"].to_numpy(dtype=float)
            if np.allclose(f, t) or (
                f.std() > 0 and t.std() > 0 and abs(np.corrcoef(f, t)[0, 1]) > 0.999999
            ):
                leaks.append(column)
    return leaks


def _row_hashes(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    frame = X.copy()
    frame["__target__"] = y
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_pipeline(config: TrainingConfig, n_classes: int) -> Pipeline:
    transformers = []
    if config.numeric_features:
        steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if config.algorithm.scale_numeric:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), config.numeric_features))
    if config.categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="constant", fill_value=_MISSING_CATEGORY),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                max_categories=config.onehot_max_categories,
                            ),
                        ),
                    ]
                ),
                config.categorical_features,
            )
        )
    preprocess = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    estimator = config.algorithm.build(
        config.hyperparameters, config.random_seed, config.n_jobs, n_classes
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def feature_importances(pipeline: Pipeline, config: TrainingConfig) -> tuple[list[dict], str]:
    """Importances aggregated back to the original columns (one-hot levels summed)."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
        method = "gain" if "xgboost" in type(model).__module__ else "impurity decrease"
    elif hasattr(model, "coef_"):
        coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
        raw = np.abs(coef).mean(axis=0)
        method = "|coefficient| on standardised inputs"
    else:
        return [], "unavailable"

    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    categorical = sorted(config.categorical_features, key=len, reverse=True)
    totals: dict[str, float] = {}
    for name, value in zip(names, raw, strict=True):
        prefix, _, rest = name.partition("__")
        original = rest
        if prefix == "cat":
            original = next((c for c in categorical if rest.startswith(f"{c}_")), rest)
        totals[original] = totals.get(original, 0.0) + float(value)
    total = sum(totals.values()) or 1.0
    ranked = sorted(totals.items(), key=lambda item: -item[1])[:MAX_IMPORTANCES]
    return [{"feature": k, "importance": round(v / total, 6)} for k, v in ranked], method


# ---------------------------------------------------------------------------
# Train + evaluate
# ---------------------------------------------------------------------------


def train_and_evaluate(
    frame: pd.DataFrame, config: TrainingConfig, progress: Progress | None = None
) -> TrainingResult:
    report = progress or (lambda stage: None)
    run_warnings: list[str] = []
    classification = config.task_type == "classification"

    # -- target ---------------------------------------------------------------
    target = frame[config.target_column]
    keep = target.notna().to_numpy().copy()  # pandas copy-on-write arrays are read-only
    dropped_target = int((~keep).sum())
    dropped_time = 0
    if config.time_column:
        order_all = _time_order_values(frame[config.time_column], config.time_is_numeric)
        time_ok = order_all.notna().to_numpy()
        dropped_time = int((keep & ~time_ok).sum())
        keep &= time_ok
    if dropped_target:
        run_warnings.append(f"{dropped_target:,} row(s) with a missing target were excluded.")
    if dropped_time:
        run_warnings.append(f"{dropped_time:,} row(s) with a missing or unreadable time were excluded.")

    data = frame.loc[keep].reset_index(drop=True)
    if len(data) < MIN_ROWS:
        raise TrainingError(f"At least {MIN_ROWS} rows with a target value are required.")
    X = data[config.feature_columns]

    label_classes: list[str] | None = None
    if classification:
        label_classes = _sorted_labels(data[config.target_column])
        if not 2 <= len(label_classes) <= config.max_classes:
            raise TrainingError(
                f"Classification needs 2 to {config.max_classes} classes; the target has "
                f"{len(label_classes)}. Choose regression for continuous targets."
            )
        mapping = {label: index for index, label in enumerate(label_classes)}
        y = data[config.target_column].astype(str).map(mapping).to_numpy(dtype=np.int64)
    else:
        y = data[config.target_column].to_numpy(dtype=np.float64)
    n_classes = len(label_classes) if label_classes else 0

    # -- split (before any fitting) ------------------------------------------
    report("splitting")
    order_values = None
    if config.split_strategy == "chronological":
        order_values = _time_order_values(data[config.time_column], config.time_is_numeric).to_numpy()
    indices, notes = split_indices(
        len(data),
        strategy=config.split_strategy,
        fractions=(config.train_fraction, config.validation_fraction, config.test_fraction),
        seed=config.random_seed,
        stratify_labels=y if classification and config.stratify and config.split_strategy == "random" else None,
        order_values=order_values,
    )
    run_warnings.extend(notes)
    train_idx, val_idx, test_idx = indices["train"], indices["validation"], indices["test"]
    X_train, y_train = X.iloc[train_idx], y[train_idx]

    positive_index: int | None = None
    positive_class: str | None = None
    if classification:
        train_counts = np.bincount(y_train, minlength=n_classes)
        if (train_counts > 0).sum() < 2:
            raise TrainingError("The training split contains only one class.")
        for split_name, idx in (("validation", val_idx), ("test", test_idx)):
            missing = [label_classes[i] for i in range(n_classes) if not (y[idx] == i).any()]
            if missing:
                run_warnings.append(
                    f"The {split_name} split has no rows of class(es) {', '.join(missing)}; "
                    "some metrics are unavailable for it."
                )
        if n_classes == 2:
            if config.positive_class is not None:
                if config.positive_class not in label_classes:
                    raise TrainingError(
                        f"Positive class '{config.positive_class}' is not a target value "
                        f"({', '.join(label_classes)})."
                    )
                positive_index = label_classes.index(config.positive_class)
            else:
                positive_index = int(train_counts.argmin())  # minority class
            positive_class = label_classes[positive_index]
        elif config.positive_class is not None:
            run_warnings.append("positive_class is ignored for multiclass targets (macro averages).")

    # -- leakage checks on training rows -------------------------------------
    report("checking_leakage")
    leaks = find_target_leaks(X_train, y_train, config.task_type)
    if leaks:
        raise TrainingError(
            f"Target leakage: feature(s) {', '.join(leaks)} reproduce the target exactly on the "
            "training data. Remove them and train again."
        )
    identifiers = [c for c in config.feature_columns if c in config.identifier_columns]
    if identifiers:
        run_warnings.append(
            f"Identifier-like feature(s) {', '.join(identifiers)} may let the model memorise rows."
        )
    train_hashes = np.unique(_row_hashes(X_train, y_train))
    for split_name, idx in (("validation", val_idx), ("test", test_idx)):
        repeated = int(np.isin(_row_hashes(X.iloc[idx], y[idx]), train_hashes).sum())
        if repeated:
            run_warnings.append(
                f"{repeated:,} {split_name} row(s) ({100 * repeated / len(idx):.2f}%) exactly "
                f"duplicate a training row; {split_name} scores may be slightly optimistic."
            )

    # -- fit (training rows only) --------------------------------------------
    report("fitting")
    pipeline = build_pipeline(config, n_classes)
    fit_params: dict[str, Any] = {}
    if classification and config.class_weighting == "balanced":
        fit_params["model__sample_weight"] = compute_sample_weight("balanced", y_train)
    with py_warnings.catch_warnings(record=True) as caught:
        py_warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X_train, y_train, **fit_params)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        run_warnings.append(
            "The solver did not fully converge; consider more iterations or stronger "
            "regularisation."
        )

    # -- evaluate each split separately ---------------------------------------
    report("evaluating")
    split_metrics: dict[str, Any] = {}
    details: dict[str, Any] = {"label_classes": label_classes, "positive_class": positive_class}
    if classification:
        details["confusion_matrices"] = {}
        details["class_distribution"] = {}
    for split_name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        X_split, y_split = X.iloc[idx], y[idx]
        if classification:
            proba = pipeline.predict_proba(X_split)
            predicted = proba.argmax(axis=1)
            split_metrics[split_name] = m.classification_metrics(
                y_split, predicted, proba, n_classes, positive_index
            )
            details["confusion_matrices"][split_name] = m.confusion(y_split, predicted, n_classes)
            details["class_distribution"][split_name] = np.bincount(
                y_split, minlength=n_classes
            ).tolist()
        else:
            split_metrics[split_name] = m.regression_metrics(y_split, pipeline.predict(X_split))
    split_metrics["baseline_test"] = (
        m.classification_baseline(y_train, y[test_idx], n_classes, positive_index)
        if classification
        else m.regression_baseline(y_train, y[test_idx])
    )
    importances, method = feature_importances(pipeline, config)
    details["feature_importances"] = importances
    details["importance_method"] = method

    return TrainingResult(
        pipeline=pipeline,
        label_classes=label_classes,
        positive_class=positive_class,
        split_sizes={
            "train": int(train_idx.size),
            "validation": int(val_idx.size),
            "test": int(test_idx.size),
            "rows_used": int(len(data)),
            "rows_dropped_missing_target": dropped_target,
            "rows_dropped_missing_time": dropped_time,
        },
        metrics=split_metrics,
        details=details,
        warnings=run_warnings,
        environment=environment(),
        indices=indices,
    )
