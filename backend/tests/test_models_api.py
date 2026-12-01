"""Integration tests for the model API (real PostgreSQL test database, temp storage)."""

import hashlib
import os
import stat
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.main import create_app
from app.models.dataset import Dataset
from app.models.model_registry import ModelVersion, RegisteredModel, TrainingRun
from app.services.datasets.processing import DatasetProcessor
from app.services.models.artifacts import ModelArtifactStore

pytestmark = pytest.mark.integration

DATASETS = "/api/v1/datasets"
MODELS = "/api/v1/models"


def _csv(n: int = 400, seed: int = 0, leak: bool = False) -> str:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    city = rng.choice(["oslo", "rome", "lima"], size=n)
    score = x1 + 0.5 * x2 + (city == "rome") * 0.8 + rng.normal(scale=0.5, size=n)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "x1": x1.round(5),
            "x2": x2.round(5),
            "city": city,
            "price": (50 + 10 * x1 - 4 * x2 + rng.normal(scale=2, size=n)).round(3),
            "label": np.where(score > 0.3, "yes", "no"),
        }
    )
    if leak:
        frame["label_copy"] = frame["label"].map({"yes": 1, "no": 0})
    return frame.sample(frac=1, random_state=seed).to_csv(index=False)  # shuffled rows


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return get_settings().model_copy(
        update={
            "dataset_storage_dir": tmp_path / "storage",
            "model_storage_dir": tmp_path / "storage" / "models",
            "model_training_n_jobs": 1,
        }
    )


@pytest.fixture(autouse=True)
def clean_tables() -> Iterator[None]:
    with get_session_factory()() as session:
        for table in (ModelVersion, RegisteredModel, TrainingRun, Dataset):
            session.execute(delete(table))
        session.commit()
    yield


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


def wait_for(client: TestClient, url: str, done, timeout: float = 120) -> dict:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(url).json()
        if done(body):
            return body
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {url}: {body}")


def upload_dataset(client: TestClient, content: str, name: str = "customers.csv") -> str:
    response = client.post(
        DATASETS, params={"filename": name}, content=content.encode(),
        headers={"Content-Type": "text/csv"},
    )  # fmt: skip
    assert response.status_code == 201, response.text
    dataset_id = response.json()["id"]
    wait_for(client, f"{DATASETS}/{dataset_id}", lambda b: b["status"] != "processing")
    return dataset_id


@pytest.fixture
def dataset_id(api: TestClient) -> str:
    return upload_dataset(api, _csv())


def train_request(dataset_id: str, **overrides) -> dict:  # type: ignore[no-untyped-def]
    body = {
        "dataset_id": dataset_id,
        "task_type": "classification",
        "algorithm": "random_forest_classifier",
        "target_column": "label",
        "feature_columns": ["x1", "x2", "city"],
        "hyperparameters": {"n_estimators": 30},
        "random_seed": 42,
    }
    body.update(overrides)
    return body


def train(client: TestClient, body: dict, expect: str = "completed") -> dict:
    response = client.post(f"{MODELS}/runs", json=body)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"
    run = wait_for(
        client, f"{MODELS}/runs/{response.json()['id']}",
        lambda b: b["status"] in ("completed", "failed"),
    )  # fmt: skip
    assert run["status"] == expect, run.get("error_message")
    return run


def artifacts_of(client: TestClient) -> ModelArtifactStore:
    return client.app.state.model_artifacts  # type: ignore[attr-defined]


# -- catalog & options -----------------------------------------------------------------


def test_algorithm_catalog(api: TestClient) -> None:
    algorithms = api.get(f"{MODELS}/algorithms").json()
    ids = {a["id"]: a for a in algorithms}
    assert set(ids) == {
        "logistic_regression", "random_forest_classifier", "gradient_boosting_classifier",
        "xgboost_classifier", "linear_regression", "random_forest_regressor",
        "gradient_boosting_regressor", "xgboost_regressor",
    }  # fmt: skip
    n_estimators = next(p for p in ids["xgboost_classifier"]["hyperparameters"] if p["name"] == "n_estimators")
    assert (n_estimators["minimum"], n_estimators["maximum"]) == (10, 2000)


def test_training_options_suggest_task_and_time_columns(api: TestClient, dataset_id: str) -> None:
    options = api.get(f"{MODELS}/training-options", params={"dataset_id": dataset_id}).json()
    assert options["target_column"] == "label"
    assert options["suggested_task_type"] == "classification"
    assert "label" not in options["feature_columns"]
    assert [c["name"] for c in options["time_column_candidates"]] == ["date"]


# -- training --------------------------------------------------------------------------


def test_classification_run_trains_evaluates_and_stores_artifact(
    api: TestClient, dataset_id: str
) -> None:
    run = train(api, train_request(dataset_id, class_weighting="balanced"))
    sizes = run["split_sizes"]
    assert (sizes["train"], sizes["validation"], sizes["test"]) == (280, 60, 60)
    metrics = run["metrics"]
    assert set(metrics) == {"train", "validation", "test", "baseline_test"}
    assert metrics["test"]["rows"] == 60
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
        assert metrics["test"][name] is not None
    assert run["test_metrics"] == metrics["test"]  # summaries expose held-out metrics only
    assert sum(map(sum, run["details"]["confusion_matrices"]["test"])) == 60
    assert run["details"]["feature_importances"]
    assert run["environment"]["scikit_learn"]
    assert run["hyperparameters"]["n_estimators"] == 30
    assert run["hyperparameters"]["max_features"] == "sqrt"  # defaults recorded

    path = artifacts_of(api).path_for_key(run["artifact_key"])
    assert path.is_file() and not os.stat(path).st_mode & stat.S_IWRITE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == run["artifact_sha256"]
    payload = artifacts_of(api).load(run["artifact_key"], run["artifact_sha256"])
    sample = pd.read_csv(pd.io.common.StringIO(_csv()))[["x1", "x2", "city"]].head(5)
    proba = payload["pipeline"].predict_proba(sample)
    assert proba.shape == (5, 2) and payload["label_classes"] == ["no", "yes"]
    assert payload["feature_columns"] == ["x1", "x2", "city"]


def test_regression_run(api: TestClient, dataset_id: str) -> None:
    run = train(
        api,
        train_request(dataset_id, task_type="regression", algorithm="xgboost_regressor",
                      target_column="price", feature_columns=["x1", "x2", "city"],
                      hyperparameters={"n_estimators": 50}),
    )  # fmt: skip
    test = run["metrics"]["test"]
    assert test["r2"] > 0.5 and test["rmse"] < run["metrics"]["baseline_test"]["rmse"]
    assert "confusion_matrices" not in run["details"]


def test_chronological_run(api: TestClient, dataset_id: str) -> None:
    split = {"strategy": "chronological", "time_column": "date", "train_fraction": 0.6,
             "validation_fraction": 0.2, "test_fraction": 0.2}  # fmt: skip
    run = train(api, train_request(dataset_id, algorithm="logistic_regression",
                                   hyperparameters={}, split=split))  # fmt: skip
    assert run["split_config"]["strategy"] == "chronological"
    assert (run["split_sizes"]["train"], run["split_sizes"]["test"]) == (240, 80)


def test_same_seed_is_reproducible_through_the_api(api: TestClient, dataset_id: str) -> None:
    first = train(api, train_request(dataset_id, algorithm="xgboost_classifier"))
    second = train(api, train_request(dataset_id, algorithm="xgboost_classifier"))
    assert first["metrics"] == second["metrics"]


def test_leaky_feature_fails_the_run(api: TestClient) -> None:
    dataset_id = upload_dataset(api, _csv(leak=True), "leaky.csv")
    run = train(api, train_request(dataset_id, feature_columns=["x1", "label_copy"]), "failed")
    assert "Target leakage" in run["error_message"] and "label_copy" in run["error_message"]
    assert run["artifact_key"] is None


def test_unexpected_training_error_is_not_leaked(api: TestClient, dataset_id: str) -> None:
    with patch("app.services.models.runner.train_and_evaluate", side_effect=RuntimeError("secret")):
        run = train(api, train_request(dataset_id), "failed")
    assert "secret" not in run["error_message"]


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"feature_columns": ["x1", "label"]}, "validation_error"),
        ({"feature_columns": ["x1", "nope"]}, "unknown_columns"),
        ({"algorithm": "svm"}, "unknown_algorithm"),
        ({"algorithm": "xgboost_regressor"}, "algorithm_task_mismatch"),
        ({"hyperparameters": {"n_estimators": 100000}}, "invalid_hyperparameters"),
        ({"hyperparameters": {"depth": 3}}, "invalid_hyperparameters"),
        ({"split": {"train_fraction": 0.8, "validation_fraction": 0.15, "test_fraction": 0.15}},
         "validation_error"),
        ({"split": {"strategy": "chronological"}}, "validation_error"),
        ({"task_type": "regression", "algorithm": "linear_regression", "hyperparameters": {}},
         "target_incompatible"),
        ({"target_column": "price"}, "target_incompatible"),
        ({"task_type": "regression", "algorithm": "linear_regression", "hyperparameters": {},
          "target_column": "price", "class_weighting": "balanced"}, "validation_error"),
    ],
)  # fmt: skip
def test_invalid_training_requests_are_rejected(
    api: TestClient, dataset_id: str, overrides: dict, code: str
) -> None:
    response = api.post(f"{MODELS}/runs", json=train_request(dataset_id, **overrides))
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code
    assert api.get(f"{MODELS}/runs").json()["total"] == 0


def test_training_requires_existing_ready_dataset(api: TestClient) -> None:
    missing = api.post(f"{MODELS}/runs", json=train_request(str(uuid.uuid4())))
    assert missing.status_code == 404
    with patch.object(DatasetProcessor, "submit"):
        response = api.post(DATASETS, params={"filename": "p.csv"}, content=_csv().encode(),
                            headers={"Content-Type": "text/csv"})  # fmt: skip
    pending = api.post(f"{MODELS}/runs", json=train_request(response.json()["id"]))
    assert (pending.status_code, pending.json()["error"]["code"]) == (409, "dataset_processing")


# -- listing, comparison, overview --------------------------------------------------------


def test_listing_filters_comparison_and_overview(api: TestClient, dataset_id: str) -> None:
    rf = train(api, train_request(dataset_id))
    lr = train(api, train_request(dataset_id, algorithm="logistic_regression", hyperparameters={}))
    reg = train(api, train_request(dataset_id, task_type="regression", algorithm="linear_regression",
                                   target_column="price", hyperparameters={}))  # fmt: skip

    page = api.get(f"{MODELS}/runs", params={"page_size": 2}).json()
    assert (page["total"], page["pages"], len(page["items"])) == (3, 2, 2)
    assert page["items"][0]["id"] == reg["id"]  # newest first
    assert "details" not in page["items"][0]
    filtered = api.get(f"{MODELS}/runs", params={"task_type": "classification"}).json()
    assert {item["id"] for item in filtered["items"]} == {rf["id"], lr["id"]}

    comparison = api.get(f"{MODELS}/runs/compare", params={"run_id": [rf["id"], lr["id"]]}).json()
    assert comparison["task_type"] == "classification"
    assert "log_loss" in comparison["lower_is_better"]
    assert [r["id"] for r in comparison["runs"]] == [rf["id"], lr["id"]]
    assert comparison["runs"][0]["metrics"]["test"] == rf["metrics"]["test"]

    mixed = api.get(f"{MODELS}/runs/compare", params={"run_id": [rf["id"], reg["id"]]})
    assert (mixed.status_code, mixed.json()["error"]["code"]) == (422, "mixed_task_types")
    assert api.get(f"{MODELS}/runs/compare", params={"run_id": [rf["id"]]}).status_code == 422

    overview = api.get(f"{MODELS}/overview").json()
    assert (overview["total_runs"], overview["completed_runs"]) == (3, 3)


# -- registry -------------------------------------------------------------------------------


def test_register_versions_and_deletion_rules(api: TestClient, dataset_id: str) -> None:
    first = train(api, train_request(dataset_id))
    second = train(api, train_request(dataset_id, algorithm="xgboost_classifier"))
    reg_run = train(api, train_request(dataset_id, task_type="regression", algorithm="linear_regression",
                                       target_column="price", hyperparameters={}))  # fmt: skip

    v1 = api.post(f"{MODELS}/registry", json={"run_id": first["id"], "model_name": "churn-model"})
    assert v1.status_code == 201, v1.text
    assert v1.json()["version"] == 1
    v2 = api.post(f"{MODELS}/registry", json={"run_id": second["id"], "model_name": "Churn-Model",
                                              "description": "XGBoost"})  # fmt: skip
    assert v2.json()["version"] == 2  # same model (names are case-insensitive)

    again = api.post(f"{MODELS}/registry", json={"run_id": first["id"], "model_name": "other"})
    assert (again.status_code, again.json()["error"]["code"]) == (409, "run_already_registered")
    mismatch = api.post(f"{MODELS}/registry", json={"run_id": reg_run["id"], "model_name": "churn-model"})
    assert (mismatch.status_code, mismatch.json()["error"]["code"]) == (409, "task_type_mismatch")
    bad_name = api.post(f"{MODELS}/registry", json={"run_id": reg_run["id"], "model_name": "../x"})
    assert bad_name.status_code == 422

    registry = api.get(f"{MODELS}/registry").json()
    model = registry["items"][0]
    assert (model["name"], model["version_count"], model["latest_version"]) == ("churn-model", 2, 2)
    assert [v["version"] for v in model["versions"]] == [2, 1]
    assert model["versions"][1]["run"]["id"] == first["id"]
    assert api.get(f"{MODELS}/runs/{first['id']}").json()["registered_as"] == "churn-model v1"

    blocked = api.delete(f"{MODELS}/runs/{first['id']}")
    assert (blocked.status_code, blocked.json()["error"]["code"]) == (409, "run_registered")
    assert api.delete(f"{MODELS}/registry/{model['id']}/versions/1").status_code == 204
    assert api.delete(f"{MODELS}/runs/{first['id']}").status_code == 204
    assert not artifacts_of(api).path_for_key(first["artifact_key"]).exists()
    assert api.get(f"{MODELS}/runs/{first['id']}").status_code == 404

    v3 = api.post(f"{MODELS}/registry", json={"run_id": reg_run["id"], "model_name": "price-model"})
    assert v3.json()["version"] == 1
    assert api.delete(f"{MODELS}/registry/{model['id']}").status_code == 204
    assert api.get(f"{MODELS}/runs/{second['id']}").status_code == 200  # runs outlive the registry


def test_failed_run_cannot_be_registered(api: TestClient) -> None:
    dataset_id = upload_dataset(api, _csv(leak=True), "leaky.csv")
    run = train(api, train_request(dataset_id, feature_columns=["label_copy"]), "failed")
    response = api.post(f"{MODELS}/registry", json={"run_id": run["id"], "model_name": "m"})
    assert (response.status_code, response.json()["error"]["code"]) == (409, "run_not_completed")


def test_runs_survive_dataset_deletion(api: TestClient, dataset_id: str) -> None:
    run = train(api, train_request(dataset_id))
    assert api.delete(f"{DATASETS}/{dataset_id}").status_code == 204
    kept = api.get(f"{MODELS}/runs/{run['id']}").json()
    assert kept["dataset_id"] is None and kept["dataset_name"] == "customers"
    assert kept["metrics"] == run["metrics"]
    assert artifacts_of(api).path_for_key(run["artifact_key"]).is_file()


def test_interrupted_runs_are_requeued(api: TestClient, dataset_id: str) -> None:
    from app.services.models.runner import ModelTrainer

    with patch.object(ModelTrainer, "submit"):
        queued = api.post(f"{MODELS}/runs", json=train_request(dataset_id)).json()
    assert api.get(f"{MODELS}/runs/{queued['id']}").json()["status"] == "queued"
    api.app.state.model_trainer.recover()  # type: ignore[attr-defined]  # as on restart
    done = wait_for(api, f"{MODELS}/runs/{queued['id']}", lambda b: b["status"] == "completed")
    assert done["artifact_key"]
