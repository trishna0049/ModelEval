"""Integration tests for the diagnosis API (real PostgreSQL test database, trained models)."""

import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.main import create_app
from app.models.dataset import Dataset
from app.models.diagnosis import DiagnosisRun
from app.models.model_registry import ModelVersion, RegisteredModel, TrainingRun
from app.models.monitoring import MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings
from app.services.diagnosis.runner import DiagnosisRunner
from experiments.diagnosis_experiments import generate

pytestmark = pytest.mark.integration
API = "/api/v1"
FEATURES = ["x1", "x2", "noise", "city"]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return get_settings().model_copy(update={"dataset_storage_dir": tmp_path / "s", "model_storage_dir": tmp_path / "s" / "models",
                                             "model_training_n_jobs": 1})  # fmt: skip


@pytest.fixture(autouse=True)
def clean() -> Iterator[None]:
    with get_session_factory()() as session:
        for table in (DiagnosisRun, MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings, ModelVersion,
                      RegisteredModel, TrainingRun, Dataset):  # fmt: skip
            session.execute(delete(table))
        session.commit()
    yield


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


def wait_for(client: TestClient, url: str, done, timeout: float = 180) -> dict:  # type: ignore[no-untyped-def]
    deadline, body = time.monotonic() + timeout, {}
    while time.monotonic() < deadline:
        body = client.get(url).json()
        if done(body):
            return body
        time.sleep(0.1)
    raise AssertionError(f"timed out: {body}")


def upload(client: TestClient, frame, name: str) -> str:  # type: ignore[no-untyped-def]
    response = client.post(f"{API}/datasets", params={"filename": name}, content=frame.to_csv(index=False).encode(),
                           headers={"Content-Type": "text/csv"})  # fmt: skip
    assert response.status_code == 201, response.text
    dataset_id = response.json()["id"]
    wait_for(client, f"{API}/datasets/{dataset_id}", lambda b: b["status"] == "ready")
    return dataset_id


@pytest.fixture
def setup(api: TestClient) -> dict:
    reference = upload(api, generate(3000, 1, missing_x1=0.02), "reference.csv")
    run = api.post(f"{API}/models/runs", json={"dataset_id": reference, "task_type": "classification", "algorithm": "xgboost_classifier",
                                               "target_column": "label", "feature_columns": FEATURES,
                                               "hyperparameters": {"n_estimators": 80}, "random_seed": 3}).json()  # fmt: skip
    wait_for(api, f"{API}/models/runs/{run['id']}", lambda b: b["status"] == "completed")
    api.post(f"{API}/models/registry", json={"run_id": run["id"], "model_name": "scorer"})
    model_id = api.get(f"{API}/models/registry").json()["items"][0]["id"]
    return {"reference": reference, "model_id": model_id, "run": run["id"]}


def diagnose(client: TestClient, setup: dict, production: str, expect: str = "completed") -> dict:
    response = client.post(f"{API}/diagnosis/runs", json={"registered_model_id": setup["model_id"], "version": 1,
                                                          "production_dataset_id": production,
                                                          "config": {"shap_sample_rows": 150}})  # fmt: skip
    assert response.status_code == 202, response.text
    run = wait_for(client, f"{API}/diagnosis/runs/{response.json()['id']}", lambda b: b["status"] in ("completed", "failed"))
    assert run["status"] == expect, run.get("error_message")
    return run


def test_diagnosis_of_a_degraded_feature(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(2500, 5, missing_x1=0.18, new_city=0.1), "production.csv")
    run = diagnose(api, setup, production)
    assert run["reference_dataset_id"] == setup["reference"] and run["model_version"] == 1
    issues = {(i["type"], tuple(i["features"])): i for i in run["issues"]}
    missing = issues[("missingness_increase", ("x1",))]
    assert missing["evidence_strength"] == "strong" and "upstream pipeline" in missing["recommendation"]
    assert ("new_categories", ("city",)) in issues
    for issue in run["issues"]:
        assert issue["severity"] in ("low", "moderate", "high", "critical")
        assert issue["evidence_strength"] in ("strong", "moderate") and issue["evidence_basis"]
        assert issue["description"] and issue["evidence"] and issue["recommendation"]
    assert run["summary"]["labels_available"] and run["summary"]["notes"]

    explanations = api.get(f"{API}/diagnosis/runs/{run['id']}/explanations").json()
    assert explanations["output_space"] == "log-odds" and explanations["max_additivity_error"] < 1e-4
    assert explanations["global"]["reference"][0]["feature"] == "x1"
    assert len(explanations["summary"]["reference"]) == 4 and explanations["local"]
    assert all(example["additivity_error"] < 1e-4 for example in explanations["local"])

    analysis = api.get(f"{API}/diagnosis/runs/{run['id']}/analysis").json()
    assert {"drift", "missingness", "outliers", "correlations", "error_slices", "prediction", "performance"} <= set(analysis)
    report = api.get(f"{API}/diagnosis/runs/{run['id']}/features/x1").json()
    assert report["missingness"]["production_rate"] == pytest.approx(0.18, abs=0.005)
    assert report["importance"]["reference"]["rank"] == 1 and report["issue_details"]

    row = api.post(f"{API}/diagnosis/runs/{run['id']}/explain", json={"dataset": "production", "row": 7}).json()
    assert row["additivity_error"] < 1e-4 and row["actual"] in ("yes", "no") and set(row["probabilities"]) == {"no", "yes"}
    ref_row = api.post(f"{API}/diagnosis/runs/{run['id']}/explain", json={"dataset": "reference", "row": 0}).json()
    assert ref_row["dataset"] == "reference" and len(ref_row["contributions"]) == 4
    beyond = api.post(f"{API}/diagnosis/runs/{run['id']}/explain", json={"dataset": "production", "row": 10**6})
    assert (beyond.status_code, beyond.json()["error"]["code"]) == (422, "row_out_of_range")


def test_healthy_production_produces_no_issues(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(2500, 6, missing_x1=0.02), "same.csv")
    run = diagnose(api, setup, production)
    assert run["issues"] == [] and run["summary"]["issues"] == 0


def test_unlabelled_production_makes_no_performance_claims(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(2500, 7, shift=1.0, missing_x1=0.02, labels=False), "unlabelled.csv")
    run = diagnose(api, setup, production)
    types = {i["type"] for i in run["issues"]}
    assert "distribution_shift" in types
    assert not types & {"performance_degradation", "error_concentration", "possible_concept_change"}
    assert run["summary"]["performance"] == "unavailable"
    assert api.get(f"{API}/diagnosis/runs/{run['id']}/analysis").json()["error_slices"] is None


def test_incompatible_schema_is_refused(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(500, 8).drop(columns=["x2"]), "broken.csv")
    response = api.post(f"{API}/diagnosis/runs", json={"registered_model_id": setup["model_id"], "version": 1,
                                                       "production_dataset_id": production})  # fmt: skip
    assert (response.status_code, response.json()["error"]["code"]) == (422, "schema_incompatible")


def test_tampered_artifact_fails_safely(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(800, 9, missing_x1=0.02), "p.csv")
    key = api.get(f"{API}/models/runs/{setup['run']}").json()["artifact_key"]
    path = api.app.state.model_artifacts.path_for_key(key)  # type: ignore[attr-defined]
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b"x")
    run = diagnose(api, setup, production, expect="failed")
    assert "checksum" in run["error_message"]
    blocked = api.get(f"{API}/diagnosis/runs/{run['id']}/explanations")
    assert (blocked.status_code, blocked.json()["error"]["code"]) == (409, "diagnosis_not_completed")


def test_history_overview_and_recovery(api: TestClient, setup: dict) -> None:
    production = upload(api, generate(800, 10, missing_x1=0.02), "p.csv")
    first = diagnose(api, setup, production)
    with patch.object(DiagnosisRunner, "submit"):
        queued = api.post(f"{API}/diagnosis/runs", json={"registered_model_id": setup["model_id"], "version": 1,
                                                         "production_dataset_id": production}).json()  # fmt: skip
    assert api.get(f"{API}/diagnosis/runs/{queued['id']}").json()["status"] == "queued"
    api.app.state.diagnosis_runner.recover()  # type: ignore[attr-defined]
    wait_for(api, f"{API}/diagnosis/runs/{queued['id']}", lambda b: b["status"] == "completed")
    page = api.get(f"{API}/diagnosis/runs", params={"registered_model_id": setup["model_id"], "page_size": 1}).json()
    assert (page["total"], page["pages"]) == (2, 2)
    assert api.get(f"{API}/diagnosis/runs", params={"version": 2}).json()["total"] == 0
    overview = api.get(f"{API}/diagnosis/overview").json()
    assert overview["completed_runs"] == 2 and overview["latest"]["id"] == queued["id"]
    assert api.get(f"{API}/diagnosis/runs/{uuid.uuid4()}").status_code == 404
    assert api.get(f"{API}/diagnosis/runs/{first['id']}/features/nope").status_code == 404
