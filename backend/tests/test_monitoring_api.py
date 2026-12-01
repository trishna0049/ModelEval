"""Integration tests for the monitoring API (real PostgreSQL test database, temp storage)."""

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
from app.models.monitoring import MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings
from app.services.monitoring.runner import MonitoringRunner

pytestmark = pytest.mark.integration

API = "/api/v1"


def make_csv(n: int, seed: int, *, shift: float = 0.0, cities=("oslo", "rome", "lima"), shares=(0.5, 0.3, 0.2),
             labels: bool = True, flip: bool = False, drop: tuple[str, ...] = ()) -> str:  # fmt: skip
    rng = np.random.default_rng(seed)
    x1 = rng.normal(shift, 1, n)
    x2 = rng.normal(5, 2, n)
    city = rng.choice(list(cities), size=n, p=list(shares))
    score = x1 + 0.4 * (x2 - 5) + (city == "rome") * 0.8 + rng.normal(0, 0.6, n)
    label = np.where(score > 0.3, "yes", "no")
    if flip:
        label = np.where(label == "yes", "no", "yes")
    frame = pd.DataFrame({"row_key": np.arange(n), "day": np.arange(n), "x1": x1.round(5), "x2": x2.round(5),
                          "city": city, "label": label})  # fmt: skip
    if not labels:
        frame = frame.drop(columns="label")
    return frame.drop(columns=list(drop)).to_csv(index=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return get_settings().model_copy(update={
        "dataset_storage_dir": tmp_path / "storage", "model_storage_dir": tmp_path / "storage" / "models",
        "model_training_n_jobs": 1,
    })  # fmt: skip


@pytest.fixture(autouse=True)
def clean_tables() -> Iterator[None]:
    with get_session_factory()() as session:
        for table in (MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings, ModelVersion, RegisteredModel,
                      TrainingRun, Dataset):  # fmt: skip
            session.execute(delete(table))
        session.commit()
    yield


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


def wait_for(client: TestClient, url: str, done, timeout: float = 120) -> dict:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    body: dict = {}
    while time.monotonic() < deadline:
        body = client.get(url).json()
        if done(body):
            return body
        time.sleep(0.1)
    raise AssertionError(f"timed out: {body}")


def upload(client: TestClient, content: str, name: str) -> str:
    response = client.post(f"{API}/datasets", params={"filename": name}, content=content.encode(),
                           headers={"Content-Type": "text/csv"})  # fmt: skip
    assert response.status_code == 201, response.text
    dataset_id = response.json()["id"]
    wait_for(client, f"{API}/datasets/{dataset_id}", lambda b: b["status"] == "ready")
    return dataset_id


@pytest.fixture
def setup(api: TestClient) -> dict:
    reference = upload(api, make_csv(1500, 1), "reference.csv")
    run = api.post(f"{API}/models/runs", json={
        "dataset_id": reference, "task_type": "classification", "algorithm": "logistic_regression",
        "target_column": "label", "feature_columns": ["x1", "x2", "city"], "hyperparameters": {}, "random_seed": 3,
    }).json()  # fmt: skip
    wait_for(api, f"{API}/models/runs/{run['id']}", lambda b: b["status"] == "completed")
    version = api.post(f"{API}/models/registry", json={"run_id": run["id"], "model_name": "churn"}).json()
    model_id = api.get(f"{API}/models/registry").json()["items"][0]["id"]
    return {"reference": reference, "run": run["id"], "model_id": model_id, "version": version["version"]}


def monitor(client: TestClient, setup: dict, production: str, expect: str = "completed", **extra) -> dict:  # type: ignore[no-untyped-def]
    body = {"registered_model_id": setup["model_id"], "version": setup["version"], "production_dataset_id": production, **extra}
    response = client.post(f"{API}/monitoring/runs", json=body)
    assert response.status_code == 202, response.text
    run = wait_for(client, f"{API}/monitoring/runs/{response.json()['id']}", lambda b: b["status"] in ("completed", "failed"))
    assert run["status"] == expect, run.get("error_message")
    return run


# -- validation ----------------------------------------------------------------------------------


def test_validate_reports_schema_before_running(api: TestClient, setup: dict) -> None:
    good = upload(api, make_csv(800, 2), "good.csv")
    bad = upload(api, make_csv(800, 3, drop=("x2",)).replace("oslo", "1").replace("rome", "2").replace("lima", "3"), "bad.csv")
    target = {"registered_model_id": setup["model_id"], "version": setup["version"]}
    ok = api.post(f"{API}/monitoring/validate", json={**target, "production_dataset_id": good}).json()
    assert ok["schema"]["status"] == "compatible" and ok["reference_dataset"]["is_training_dataset"]
    assert ok["schema"]["features_to_analyse"] == ["x1", "x2", "city"] and ok["schema"]["labels_available"]
    assert set(ok["schema"]["extra_columns"]) == {"row_key", "day"}

    report = api.post(f"{API}/monitoring/validate", json={**target, "production_dataset_id": bad}).json()["schema"]
    assert report["status"] == "incompatible"
    assert report["missing_features"] == ["x2"] and report["type_mismatches"] == ["city"]
    assert not report["predictions_possible"]

    refused = api.post(f"{API}/monitoring/runs", json={**target, "production_dataset_id": bad})
    assert (refused.status_code, refused.json()["error"]["code"]) == (422, "schema_incompatible")
    assert api.get(f"{API}/monitoring/runs").json()["total"] == 0


def test_partial_schema_run_analyses_only_compatible_features(api: TestClient, setup: dict) -> None:
    bad = upload(api, make_csv(800, 3, drop=("x2",)), "partial.csv")
    run = monitor(api, setup, bad, allow_partial_schema=True)
    features = api.get(f"{API}/monitoring/runs/{run['id']}/features").json()["features"]
    assert {f["name"] for f in features} == {"x1", "city"}
    assert run["prediction_drift"] is None
    assert run["summary"]["prediction_drift"]["status"] == "unavailable"
    assert run["summary"]["performance"]["status"] == "unavailable"
    assert any(r["kind"] == "schema" for r in run["summary"]["recommendations"])


# -- a full monitoring run ----------------------------------------------------------------------------


def test_drifted_labelled_production_full_report(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(1500, 4, shift=1.5, cities=("oslo", "rome", "lima", "paris"),
                                      shares=(0.2, 0.3, 0.2, 0.3)), "production.csv")  # fmt: skip
    run = monitor(api, setup, production, config={"sequential": {"enabled": True, "order_column": "day", "batch_size": 100}})
    assert run["reference_dataset_id"] == setup["reference"] and run["model_version"] == 1
    assert len(run["reference_dataset_sha256"]) == len(run["production_dataset_sha256"]) == 64
    assert run["config"]["multiple_testing"] == "benjamini_hochberg"

    rows = {f["name"]: f for f in api.get(f"{API}/monitoring/runs/{run['id']}/features").json()["features"]}
    assert set(rows) == {"x1", "x2", "city"}  # target and identifier-like columns excluded
    assert rows["x1"]["primary_test"] == "ks" and rows["x1"]["status"] == "drift"
    assert rows["x1"]["adjusted_p_value"] >= rows["x1"]["p_value"]
    assert rows["x2"]["severity"] == "none"
    assert rows["city"]["primary_test"] == "chi_square" and rows["city"]["new_category_count"] == 1

    city = api.get(f"{API}/monitoring/runs/{run['id']}/features/city").json()
    assert city["new_categories"][0]["value"] == "paris"
    assert "paris" in city["categories"]["values"]
    x1 = api.get(f"{API}/monitoring/runs/{run['id']}/features/x1").json()
    assert len(x1["histogram"]["reference"]) == 30 and len(x1["psi_bins"]["labels"]) == 10
    assert x1["mean_shift_sd"] > 1 and "shifted" in x1["explanation"]

    prediction = run["prediction_drift"]
    assert prediction["status"] == "drift"
    assert {o["name"] for o in prediction["outputs"]} == {"predicted_class", "positive_class_probability"}

    performance = run["performance"]
    assert performance["labelled_rows"] == 1500 and performance["primary_metric"] == "roc_auc"
    assert performance["status"] in ("stable", "improved", "degraded")
    assert {c["metric"] for c in performance["comparison"]} >= {"accuracy", "f1", "roc_auc", "log_loss"}

    sequential = run["sequential"]
    assert sequential["batches"] == 15 and sequential["order"] == "column 'day'"
    assert {s["name"] for s in sequential["streams"]} >= {"x1", "x2", "predicted_probability", "prediction_error"}

    health = api.get(f"{API}/monitoring/runs/{run['id']}/health").json()
    assert health["data_drift"]["status"] == "drift"
    assert health["prediction_drift"]["status"] == "drift"
    assert health["performance"]["status"] == performance["status"]
    assert health["concept_drift"]["status"] in ("no_evidence", "inconclusive", "evidence")
    summary = run["summary"]
    assert summary["features_analysed"] == 3 and summary["features_with_drift"] >= 2
    assert summary["model"] == {"name": "churn", "version": 1}
    assert summary["recommendations"]


def test_no_labels_means_no_performance_claims(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(1200, 5, shift=1.5, labels=False), "unlabelled.csv")
    run = monitor(api, setup, production)
    assert run["performance"] is None
    health = run["summary"]
    assert health["performance"]["status"] == "unavailable"
    assert health["concept_drift"]["status"] == "unavailable"
    assert health["data_drift"]["status"] == "drift"
    texts = " ".join(r["text"] for r in health["recommendations"])
    assert "labels" in texts and "retrain" not in texts.lower()


def test_concept_drift_evidence_when_relationship_inverts(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(1500, 6, flip=True), "flipped.csv")  # same inputs, inverted labels
    run = monitor(api, setup, production)
    summary = run["summary"]
    assert summary["data_drift"]["status"] in ("no_drift", "minor_drift")
    assert summary["performance"]["status"] == "degraded"
    assert summary["concept_drift"]["status"] in ("evidence", "inconclusive")
    if summary["data_drift"]["status"] == "no_drift":
        assert summary["concept_drift"]["status"] == "evidence"


def test_same_distribution_shows_no_drift(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(1500, 7), "same.csv")
    run = monitor(api, setup, production)
    assert run["summary"]["data_drift"]["status"] == "no_drift"
    assert run["summary"]["prediction_drift"]["status"] == "no_drift"
    assert run["summary"]["performance"]["status"] in ("stable", "improved")


# -- history, comparison, config, labels -------------------------------------------------------------------


def test_history_is_append_only_filterable_and_comparable(api: TestClient, setup: dict) -> None:
    same = upload(api, make_csv(1000, 8), "same.csv")
    drifted = upload(api, make_csv(1000, 9, shift=2.0), "drifted.csv")
    first = monitor(api, setup, same)
    second = monitor(api, setup, drifted)
    third = monitor(api, setup, same)

    again = api.get(f"{API}/monitoring/runs/{first['id']}").json()
    assert again["summary"] == first["summary"] and again["completed_at"] == first["completed_at"]  # unchanged

    page = api.get(f"{API}/monitoring/runs", params={"page_size": 2}).json()
    assert (page["total"], page["pages"], page["items"][0]["id"]) == (3, 2, third["id"])
    filtered = api.get(f"{API}/monitoring/runs", params={"registered_model_id": setup["model_id"], "version": 1})
    assert filtered.json()["total"] == 3
    assert api.get(f"{API}/monitoring/runs", params={"version": 2}).json()["total"] == 0

    comparison = api.get(f"{API}/monitoring/runs/compare", params={"run_id": [second["id"], first["id"]]}).json()
    assert [r["id"] for r in comparison["runs"]] == [first["id"], second["id"]]  # chronological
    x1 = next(f for f in comparison["features"] if f["name"] == "x1")
    assert x1["values"][1]["psi"] > x1["values"][0]["psi"]

    overview = api.get(f"{API}/monitoring/overview").json()
    assert (overview["total_runs"], overview["completed_runs"], overview["models_monitored"]) == (3, 3, 1)
    assert overview["latest"]["id"] == third["id"]
    assert overview["features_analysed"] == 3  # latest run per model version


def test_threshold_config_is_saved_and_snapshotted(api: TestClient, setup: dict) -> None:
    assert api.get(f"{API}/monitoring/config").json()["source"] == "defaults"
    bad = api.put(f"{API}/monitoring/config", json={"psi_thresholds": {"low": 0.3, "moderate": 0.2, "high": 0.4, "critical": 0.5}})
    assert bad.status_code == 422
    saved = api.put(f"{API}/monitoring/config", json={"significance_level": 0.01, "psi_bins": 8}).json()
    assert saved["source"] == "saved" and saved["config"]["significance_level"] == 0.01
    production = upload(api, make_csv(800, 10), "p.csv")
    run = monitor(api, setup, production)
    assert run["config"]["significance_level"] == 0.01 and run["config"]["psi_bins"] == 8
    api.put(f"{API}/monitoring/config", json={"significance_level": 0.05})
    assert api.get(f"{API}/monitoring/runs/{run['id']}").json()["config"]["significance_level"] == 0.01


def test_labels_submitted_after_the_run(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(1000, 11, labels=False), "unlabelled.csv")
    run = monitor(api, setup, production)
    labels_csv = pd.read_csv(pd.io.common.StringIO(make_csv(1000, 11)))[["row_key", "label"]]
    by_position = upload(api, labels_csv.to_csv(index=False), "labels.csv")
    shuffled = upload(api, labels_csv.sample(frac=1, random_state=3).to_csv(index=False), "labels_shuffled.csv")

    aligned = api.post(f"{API}/monitoring/runs/{run['id']}/labels", json={"labels_dataset_id": by_position})
    assert aligned.status_code == 201, aligned.text
    joined = api.post(f"{API}/monitoring/runs/{run['id']}/labels",
                      json={"labels_dataset_id": shuffled, "join_column": "row_key"})  # fmt: skip
    assert joined.status_code == 201, joined.text
    assert aligned.json()["result"]["metrics"] == joined.json()["result"]["metrics"]  # same rows matched
    assert aligned.json()["result"]["labelled_rows"] == 1000

    detail = api.get(f"{API}/monitoring/runs/{run['id']}").json()
    assert len(detail["label_evaluations"]) == 2 and detail["performance"] is None  # run itself unchanged

    wrong = upload(api, labels_csv.head(500).to_csv(index=False), "short.csv")
    response = api.post(f"{API}/monitoring/runs/{run['id']}/labels", json={"labels_dataset_id": wrong})
    assert (response.status_code, response.json()["error"]["code"]) == (422, "row_count_mismatch")


def test_custom_reference_and_errors(api: TestClient, setup: dict) -> None:
    other_reference = upload(api, make_csv(900, 12), "other_ref.csv")
    production = upload(api, make_csv(900, 13), "prod.csv")
    run = monitor(api, setup, production, reference_dataset_id=other_reference)
    assert run["reference_dataset_id"] == other_reference

    base = {"registered_model_id": setup["model_id"], "production_dataset_id": production}
    assert api.post(f"{API}/monitoring/runs", json={**base, "version": 9}).json()["error"]["code"] == "version_not_found"
    missing_model = {**base, "registered_model_id": str(uuid.uuid4()), "version": 1}
    assert api.post(f"{API}/monitoring/runs", json=missing_model).status_code == 404
    seq = api.post(f"{API}/monitoring/runs", json={**base, "version": 1, "config": {"sequential": {"enabled": True}}})
    assert seq.status_code == 422  # needs an order column or confirmed file order
    assert api.get(f"{API}/monitoring/runs/{run['id']}/features/nope").status_code == 404


def test_tampered_artifact_fails_safely(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(800, 14), "p.csv")
    run_detail = api.get(f"{API}/models/runs/{setup['run']}").json()
    path = api.app.state.model_artifacts.path_for_key(run_detail["artifact_key"])  # type: ignore[attr-defined]
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"tampered")
    run = monitor(api, setup, production, expect="failed")
    assert "checksum" in run["error_message"]
    features = api.get(f"{API}/monitoring/runs/{run['id']}/features")
    assert (features.status_code, features.json()["error"]["code"]) == (409, "monitoring_not_completed")


def test_interrupted_runs_are_recovered(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(800, 15), "p.csv")
    with patch.object(MonitoringRunner, "submit"):
        queued = api.post(f"{API}/monitoring/runs", json={"registered_model_id": setup["model_id"], "version": 1,
                                                          "production_dataset_id": production}).json()  # fmt: skip
    assert api.get(f"{API}/monitoring/runs/{queued['id']}").json()["status"] == "queued"
    api.app.state.monitoring_runner.recover()  # type: ignore[attr-defined]
    done = wait_for(api, f"{API}/monitoring/runs/{queued['id']}", lambda b: b["status"] == "completed")
    assert done["summary"]["features_analysed"] == 3


def test_history_survives_model_and_dataset_deletion(api: TestClient, setup: dict) -> None:
    production = upload(api, make_csv(800, 16), "p.csv")
    run = monitor(api, setup, production)
    assert api.delete(f"{API}/models/registry/{setup['model_id']}").status_code == 204
    assert api.delete(f"{API}/datasets/{production}").status_code == 204
    kept = api.get(f"{API}/monitoring/runs/{run['id']}").json()
    assert kept["registered_model_id"] is None and kept["production_dataset_id"] is None
    assert kept["model_name"] == "churn" and kept["summary"] == run["summary"]
