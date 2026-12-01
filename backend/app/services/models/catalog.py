"""Algorithm catalog: supported estimators, their hyperparameters and validation.

Every hyperparameter has explicit bounds so a request cannot ask for unbounded work
(e.g. a million trees). The frontend renders its form from this catalog.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from xgboost import XGBClassifier, XGBRegressor

from app.core.exceptions import UnprocessableError
from app.schemas.model import AlgorithmSpec, HyperparameterSpec


@dataclass(frozen=True)
class Algorithm:
    id: str
    name: str
    task_type: str
    description: str
    params: tuple[HyperparameterSpec, ...]
    # (validated params, seed, n_jobs, n_classes) -> estimator
    build: Callable[[dict[str, Any], int, int, int], Any]
    # Linear models need standardised inputs; trees do not.
    scale_numeric: bool
    supports_class_weighting: bool = True


def _int(name: str, label: str, default: int | None, lo: int, hi: int, description: str,
         nullable: bool = False) -> HyperparameterSpec:  # fmt: skip
    return HyperparameterSpec(
        name=name, label=label, type="int", default=default, minimum=lo, maximum=hi,
        nullable=nullable, description=description,
    )  # fmt: skip


def _float(name: str, label: str, default: float, lo: float, hi: float,
           description: str) -> HyperparameterSpec:  # fmt: skip
    return HyperparameterSpec(
        name=name, label=label, type="float", default=default, minimum=lo, maximum=hi,
        description=description,
    )  # fmt: skip


def _choice(name: str, label: str, default: str, choices: list[str],
            description: str) -> HyperparameterSpec:  # fmt: skip
    return HyperparameterSpec(
        name=name, label=label, type="choice", default=default, choices=choices,
        description=description,
    )  # fmt: skip


_MAX_FEATURES = {"sqrt": "sqrt", "log2": "log2", "all": 1.0}


def _forest_params(default_max_features: str) -> tuple[HyperparameterSpec, ...]:
    return (
        _int("n_estimators", "Trees", 200, 10, 1000, "Number of trees in the forest."),
        _int("max_depth", "Max depth", None, 1, 100,
             "Maximum tree depth; empty grows trees until leaves are pure.", nullable=True),
        _int("min_samples_leaf", "Min samples per leaf", 1, 1, 1000,
             "Minimum training rows in a leaf; larger values regularise."),
        _choice("max_features", "Features per split", default_max_features,
                list(_MAX_FEATURES), "Features considered at each split."),
    )  # fmt: skip


def _gb_params() -> tuple[HyperparameterSpec, ...]:
    return (
        _int("n_estimators", "Boosting stages", 100, 10, 1000, "Number of boosting stages."),
        _float("learning_rate", "Learning rate", 0.1, 0.001, 1.0,
               "Shrinks each tree's contribution."),
        _int("max_depth", "Max depth", 3, 1, 20, "Depth of each tree."),
        _float("subsample", "Row subsample", 1.0, 0.1, 1.0,
               "Fraction of rows per stage (< 1 is stochastic gradient boosting)."),
    )  # fmt: skip


def _xgb_params() -> tuple[HyperparameterSpec, ...]:
    return (
        _int("n_estimators", "Boosting rounds", 300, 10, 2000, "Number of boosting rounds."),
        _float("learning_rate", "Learning rate", 0.1, 0.001, 1.0, "Step size shrinkage (eta)."),
        _int("max_depth", "Max depth", 6, 1, 20, "Depth of each tree."),
        _float("subsample", "Row subsample", 1.0, 0.1, 1.0, "Fraction of rows per round."),
        _float("colsample_bytree", "Column subsample", 1.0, 0.1, 1.0,
               "Fraction of features per tree."),
        _float("min_child_weight", "Min child weight", 1.0, 0.0, 100.0,
               "Minimum sum of instance weight in a child."),
        _float("reg_lambda", "L2 regularisation", 1.0, 0.0, 100.0, "L2 penalty on leaf weights."),
    )  # fmt: skip


def _forest_kwargs(p: dict[str, Any]) -> dict[str, Any]:
    return {**p, "max_features": _MAX_FEATURES[p["max_features"]]}


def _xgb_common(p: dict[str, Any], seed: int, n_jobs: int) -> dict[str, Any]:
    return {**p, "tree_method": "hist", "random_state": seed, "n_jobs": n_jobs, "verbosity": 0}


def _xgb_classifier(p: dict[str, Any], seed: int, n_jobs: int, n_classes: int) -> Any:
    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    return XGBClassifier(**_xgb_common(p, seed, n_jobs), objective=objective)


ALGORITHMS: dict[str, Algorithm] = {
    algorithm.id: algorithm
    for algorithm in (
        Algorithm(
            id="logistic_regression",
            name="Logistic Regression",
            task_type="classification",
            description="Linear model of class log-odds; fast, well calibrated baseline.",
            params=(
                _float("C", "Inverse regularisation (C)", 1.0, 1e-4, 1e4,
                       "Smaller values mean stronger L2 regularisation."),
                _int("max_iter", "Max iterations", 1000, 50, 10000, "Solver iteration limit."),
            ),  # fmt: skip
            build=lambda p, seed, n_jobs, k: LogisticRegression(**p, random_state=seed),
            scale_numeric=True,
        ),
        Algorithm(
            id="random_forest_classifier",
            name="Random Forest Classifier",
            task_type="classification",
            description="Bagged decision trees; robust to scaling and non-linear effects.",
            params=_forest_params("sqrt"),
            build=lambda p, seed, n_jobs, k: RandomForestClassifier(
                **_forest_kwargs(p), random_state=seed, n_jobs=n_jobs
            ),
            scale_numeric=False,
        ),
        Algorithm(
            id="gradient_boosting_classifier",
            name="Gradient Boosting Classifier",
            task_type="classification",
            description="scikit-learn gradient boosted trees (single-threaded; slower on large data).",
            params=_gb_params(),
            build=lambda p, seed, n_jobs, k: GradientBoostingClassifier(**p, random_state=seed),
            scale_numeric=False,
        ),
        Algorithm(
            id="xgboost_classifier",
            name="XGBoost Classifier",
            task_type="classification",
            description="Regularised gradient boosting with histogram splits; fast on large data.",
            params=_xgb_params(),
            build=_xgb_classifier,
            scale_numeric=False,
        ),
        Algorithm(
            id="linear_regression",
            name="Linear Regression",
            task_type="regression",
            description="Ordinary least squares baseline.",
            params=(
                HyperparameterSpec(name="fit_intercept", label="Fit intercept", type="bool",
                                   default=True, description="Estimate an intercept term."),
            ),  # fmt: skip
            build=lambda p, seed, n_jobs, k: LinearRegression(**p),
            scale_numeric=True,
            supports_class_weighting=False,
        ),
        Algorithm(
            id="random_forest_regressor",
            name="Random Forest Regressor",
            task_type="regression",
            description="Bagged regression trees; robust to scaling and non-linear effects.",
            params=_forest_params("all"),
            build=lambda p, seed, n_jobs, k: RandomForestRegressor(
                **_forest_kwargs(p), random_state=seed, n_jobs=n_jobs
            ),
            scale_numeric=False,
            supports_class_weighting=False,
        ),
        Algorithm(
            id="gradient_boosting_regressor",
            name="Gradient Boosting Regressor",
            task_type="regression",
            description="scikit-learn gradient boosted trees (single-threaded; slower on large data).",
            params=_gb_params(),
            build=lambda p, seed, n_jobs, k: GradientBoostingRegressor(**p, random_state=seed),
            scale_numeric=False,
            supports_class_weighting=False,
        ),
        Algorithm(
            id="xgboost_regressor",
            name="XGBoost Regressor",
            task_type="regression",
            description="Regularised gradient boosting with histogram splits; fast on large data.",
            params=_xgb_params(),
            build=lambda p, seed, n_jobs, k: XGBRegressor(
                **_xgb_common(p, seed, n_jobs), objective="reg:squarederror"
            ),
            scale_numeric=False,
            supports_class_weighting=False,
        ),
    )
}


def get_algorithm(algorithm_id: str, task_type: str) -> Algorithm:
    algorithm = ALGORITHMS.get(algorithm_id)
    if algorithm is None:
        raise UnprocessableError(
            f"Unknown algorithm '{algorithm_id}'.",
            code="unknown_algorithm",
            details={"available": sorted(ALGORITHMS)},
        )
    if algorithm.task_type != task_type:
        raise UnprocessableError(
            f"{algorithm.name} is a {algorithm.task_type} algorithm, not {task_type}.",
            code="algorithm_task_mismatch",
        )
    return algorithm


def validate_hyperparameters(algorithm: Algorithm, values: dict[str, Any]) -> dict[str, Any]:
    """Return a complete, type-checked parameter set (defaults filled in)."""
    specs = {spec.name: spec for spec in algorithm.params}
    unknown = sorted(set(values) - set(specs))
    if unknown:
        raise UnprocessableError(
            f"Unknown hyperparameter(s) for {algorithm.name}: {', '.join(unknown)}.",
            code="invalid_hyperparameters",
            details={"allowed": sorted(specs)},
        )
    result: dict[str, Any] = {}
    errors: list[str] = []
    for name, spec in specs.items():
        value = values.get(name, spec.default)
        if value is None:
            if not spec.nullable and spec.default is not None:
                errors.append(f"{name} is required.")
            result[name] = None
            continue
        try:
            if spec.type == "bool":
                if not isinstance(value, bool):
                    raise TypeError
            elif spec.type == "int":
                if isinstance(value, bool) or not float(value).is_integer():
                    raise TypeError
                value = int(value)
            elif spec.type == "float":
                if isinstance(value, bool):
                    raise TypeError
                value = float(value)
            elif spec.type == "choice" and value not in (spec.choices or []):
                raise TypeError
        except (TypeError, ValueError):
            expected = f"one of {spec.choices}" if spec.type == "choice" else f"a {spec.type}"
            errors.append(f"{name} must be {expected}.")
            continue
        if spec.minimum is not None and value < spec.minimum:
            errors.append(f"{name} must be at least {spec.minimum:g}.")
        if spec.maximum is not None and value > spec.maximum:
            errors.append(f"{name} must be at most {spec.maximum:g}.")
        result[name] = value
    if errors:
        raise UnprocessableError(
            " ".join(errors), code="invalid_hyperparameters", details={"errors": errors}
        )
    return result


def catalog() -> list[AlgorithmSpec]:
    return [
        AlgorithmSpec(
            id=a.id,
            name=a.name,
            task_type=a.task_type,  # type: ignore[arg-type]
            description=a.description,
            supports_class_weighting=a.supports_class_weighting,
            hyperparameters=list(a.params),
        )
        for a in ALGORITHMS.values()
    ]
