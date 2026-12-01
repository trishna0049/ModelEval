"""Integration tests for the dataset API (real PostgreSQL test database, temp storage)."""

import hashlib
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from app.core.config import Settings, get_settings
from app.db.session import get_session_factory
from app.main import create_app
from app.models.dataset import Dataset
from app.services.datasets.processing import DatasetProcessor
from app.services.datasets.storage import DatasetStorage, StorageError

pytestmark = pytest.mark.integration

API = "/api/v1/datasets"

VALID_CSV = (
    "customer_id,age,income,city,churned\n"
    "1,34,52000.5,Oslo,0\n"
    "2,,61000,Rome,1\n"
    "3,45,58000.25,Oslo,0\n"
    "4,29,NA,Lima,0\n"
    "5,52,250000,Rome,1\n"
    "3,45,58000.25,Oslo,0\n"
    "7,41,57000,Oslo,0\n"
    "8,38,59500,Lima,0\n"
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return get_settings().model_copy(
        update={
            "dataset_storage_dir": tmp_path / "storage",
            "dataset_max_upload_mb": 0.05,  # ~51 KB
            "dataset_preview_default_rows": 3,
            "dataset_preview_max_rows": 5,
            "dataset_preview_max_columns": 3,
            "dataset_preview_max_cell_chars": 20,
            "dataset_list_max_page_size": 5,
            "dataset_row_index_interval": 2,
        }
    )


@pytest.fixture(autouse=True)
def clean_table() -> Iterator[None]:
    with get_session_factory()() as session:
        session.execute(delete(Dataset))
        session.commit()
    yield


@pytest.fixture
def api(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        yield client


def storage_of(client: TestClient) -> DatasetStorage:
    return client.app.state.dataset_storage  # type: ignore[attr-defined]


def upload(
    client: TestClient,
    content: bytes | str,
    filename: str = "customers.csv",
    content_type: str = "text/csv",
):
    body = content.encode() if isinstance(content, str) else content
    return client.post(
        API, params={"filename": filename}, content=body, headers={"Content-Type": content_type}
    )


def wait_ready(client: TestClient, dataset_id: str, timeout: float = 30) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"{API}/{dataset_id}").json()
        if body["status"] != "processing":
            return body
        time.sleep(0.05)
    raise AssertionError("dataset did not finish processing")


def stored_files(client: TestClient) -> list[Path]:
    return [p for p in storage_of(client).root.rglob("*") if p.is_file()]


def db_count() -> int:
    with get_session_factory()() as session:
        return len(session.scalars(select(Dataset.id)).all())


def assert_nothing_stored(client: TestClient) -> None:
    assert db_count() == 0
    assert stored_files(client) == []


# -- upload ------------------------------------------------------------------


def test_valid_upload_is_stored_unchanged_and_processed(api: TestClient) -> None:
    response = upload(api, VALID_CSV)
    assert response.status_code == 201, response.text
    created = response.json()
    assert created["status"] == "processing"
    assert created["name"] == "customers"
    assert created["original_filename"] == "customers.csv"
    assert (created["row_count"], created["column_count"]) == (8, 5)
    assert created["file_size_bytes"] == len(VALID_CSV.encode())
    assert created["sha256"] == hashlib.sha256(VALID_CSV.encode()).hexdigest()
    assert created["target_column"] is None

    ready = wait_ready(api, created["id"])
    assert ready["status"] == "ready", ready
    assert ready["processed_at"] is not None

    files = stored_files(api)
    assert len(files) == 1
    assert files[0].read_bytes() == VALID_CSV.encode()  # original kept byte-for-byte
    assert created["id"] in str(files[0])  # stored under the dataset id, not the name


def test_upload_with_spoofed_name_is_stored_safely(api: TestClient) -> None:
    response = upload(api, VALID_CSV, filename="../../etc/evil.csv")
    assert response.status_code == 201
    assert response.json()["original_filename"] == "evil.csv"
    assert all(storage_of(api).root in f.parents for f in stored_files(api))


@pytest.mark.parametrize(
    ("filename", "content_type", "content", "code"),
    [
        ("data.txt", "text/csv", VALID_CSV, "unsupported_file_type"),
        ("data.json", "application/json", '{"a": 1}', "unsupported_file_type"),
        ("data.csv", "application/json", VALID_CSV, "unsupported_media_type"),
        ("data.csv", "text/csv", b"PK\x03\x04\x14\x00" + b"\x00" * 64, "unsupported_file_type"),
        ("data.csv", "text/csv", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "unsupported_file_type"),
    ],
)
def test_rejects_invalid_file_types(
    api: TestClient, filename: str, content_type: str, content: str | bytes, code: str
) -> None:
    response = upload(api, content, filename=filename, content_type=content_type)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == code
    assert_nothing_stored(api)


@pytest.mark.parametrize("content", ["", "   \n", "a,b,c\n"])
def test_rejects_empty_files(api: TestClient, content: str) -> None:
    response = upload(api, content)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_file"
    assert_nothing_stored(api)


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("a,b,c\n1,2,3\n4,5\n", "invalid_csv"),
        ('a,b\n1,"never closed\n2,3\n', "invalid_csv"),
        ("a,a\n1,2\n", "invalid_csv"),
        ("name\nJos\xe9\n".encode("latin-1"), "invalid_encoding"),
    ],
)
def test_rejects_malformed_files(api: TestClient, content: str | bytes, code: str) -> None:
    response = upload(api, content)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert_nothing_stored(api)


def test_rejects_oversized_upload_by_content_length(api: TestClient) -> None:
    big = "a,b\n" + "1234567890,1234567890\n" * 3000  # ~66 KB > 51 KB limit
    response = upload(api, big)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"
    assert_nothing_stored(api)


def test_rejects_oversized_streamed_upload_without_content_length(api: TestClient) -> None:
    def body() -> Iterator[bytes]:
        yield b"a,b\n"
        for _ in range(100):
            yield b"1234567890,1234567890\n" * 40

    response = api.post(
        API, params={"filename": "big.csv"}, content=body(), headers={"Content-Type": "text/csv"}
    )
    assert response.status_code == 413
    assert_nothing_stored(api)


def test_database_failure_during_upload_leaves_no_file(api: TestClient) -> None:
    error = OperationalError("INSERT", {}, Exception("connection lost"))
    with patch("sqlalchemy.orm.Session.commit", side_effect=error):
        response = upload(api, VALID_CSV)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "database_unavailable"
    assert "connection lost" not in response.text
    assert_nothing_stored(api)


def test_identical_file_reuses_stored_profile(api: TestClient) -> None:
    first = upload(api, VALID_CSV).json()
    wait_ready(api, first["id"])
    with patch(
        "app.services.datasets.processing.profile_columns",
        side_effect=AssertionError("should reuse"),
    ):
        second = upload(api, VALID_CSV, filename="copy.csv").json()
        assert wait_ready(api, second["id"])["status"] == "ready"
    schema_a = api.get(f"{API}/{first['id']}/schema").json()
    schema_b = api.get(f"{API}/{second['id']}/schema").json()
    assert schema_a["columns"] == schema_b["columns"]
    assert len(stored_files(api)) == 2  # each upload keeps its own immutable file


# -- schema, profile, preview ------------------------------------------------


def test_schema_inference_and_target_is_only_suggested(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    schema = api.get(f"{API}/{dataset_id}/schema").json()
    columns = {c["name"]: c for c in schema["columns"]}
    assert (columns["age"]["kind"], columns["age"]["data_type"]) == ("numerical", "integer")
    assert (columns["income"]["kind"], columns["income"]["data_type"]) == ("numerical", "float")
    assert (columns["city"]["kind"], columns["city"]["data_type"]) == ("categorical", "string")
    assert columns["churned"]["kind"] == "categorical"
    assert columns["age"]["missing_count"] == 1
    assert columns["income"]["missing_count"] == 1
    assert schema["target_suggestions"][0]["column"] == "churned"
    assert schema["selection"] == {"target_column": None, "feature_columns": None}


def test_profile_reports_missing_duplicates_and_outliers(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    profile = api.get(f"{API}/{dataset_id}/profile").json()
    assert profile["summary"]["total_rows"] == 8
    assert profile["summary"]["missing_cells"] == 2
    assert profile["duplicates"]["count"] == 1
    assert profile["duplicates"]["example_rows"] == [6]
    income = next(c for c in profile["columns"] if c["name"] == "income")
    assert income["outliers"]["high_count"] == 1  # 250000
    assert income["numeric"]["median"] == pytest.approx(58000.25)
    codes = {alert["code"] for alert in profile["alerts"]}
    assert {"duplicate_rows", "missing_values", "outliers"} <= codes

    window = api.get(f"{API}/{dataset_id}/profile", params={"column_offset": 3, "column_limit": 1})
    assert [c["name"] for c in window.json()["columns"]] == ["city"]
    assert window.json()["total_columns"] == 5


def test_preview_is_bounded_and_paged(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    default = api.get(f"{API}/{dataset_id}/preview").json()
    assert default["limit"] == 3 and len(default["rows"]) == 3
    assert default["column_limit"] == 3 and len(default["columns"]) == 3
    assert default["total_rows"] == 8 and default["total_columns"] == 5

    capped = api.get(f"{API}/{dataset_id}/preview", params={"limit": 1000}).json()
    assert capped["limit"] == 5 and len(capped["rows"]) == 5

    page = api.get(
        f"{API}/{dataset_id}/preview",
        params={"offset": 3, "limit": 2, "column_offset": 2, "column_limit": 2},
    ).json()
    assert [c["name"] for c in page["columns"]] == ["income", "city"]
    assert page["rows"] == [[None, "Lima"], ["250000", "Rome"]]  # "NA" -> null

    beyond = api.get(f"{API}/{dataset_id}/preview", params={"offset": 100}).json()
    assert beyond["rows"] == []
    assert api.get(f"{API}/{dataset_id}/preview", params={"limit": 0}).status_code == 422


def test_preview_of_wide_and_long_cells_is_truncated(api: TestClient) -> None:
    content = "a,b\n" + "x" * 300 + ",1\n"
    dataset_id = upload(api, content).json()["id"]
    cell = api.get(f"{API}/{dataset_id}/preview").json()["rows"][0][0]
    assert len(cell) == 20 and cell.endswith("…")


# -- listing -----------------------------------------------------------------


def test_listing_pagination_and_overview(api: TestClient) -> None:
    ids = []
    for index in range(3):
        ids.append(upload(api, VALID_CSV, filename=f"file{index}.csv").json()["id"])
    for dataset_id in ids:
        wait_ready(api, dataset_id)

    first = api.get(API, params={"page": 1, "page_size": 2}).json()
    assert (first["total"], first["pages"], first["page_size"]) == (3, 2, 2)
    assert [item["id"] for item in first["items"]] == [ids[2], ids[1]]  # newest first
    second = api.get(API, params={"page": 2, "page_size": 2}).json()
    assert [item["id"] for item in second["items"]] == [ids[0]]
    assert api.get(API, params={"page": 3, "page_size": 2}).json()["items"] == []
    assert api.get(API, params={"page_size": 500}).json()["page_size"] == 5  # capped
    assert api.get(API, params={"page": 0}).status_code == 422
    assert "column_schema" not in first["items"][0]  # listing stays small

    overview = api.get(f"{API}/overview").json()
    assert overview["total_datasets"] == 3
    assert overview["ready_datasets"] == 3
    assert overview["total_rows"] == 24
    assert len(overview["recent"]) == 3


def test_limits_endpoint(api: TestClient, settings: Settings) -> None:
    limits = api.get(f"{API}/limits").json()
    assert limits["max_upload_bytes"] == settings.dataset_max_upload_bytes
    assert limits["preview_max_rows"] == 5
    assert ".csv" in limits["allowed_extensions"]


# -- selection ---------------------------------------------------------------


def test_target_and_feature_selection(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    url = f"{API}/{dataset_id}/selection"

    response = api.put(url, json={"target_column": "churned", "feature_columns": ["city", "age"]})
    assert response.status_code == 200
    assert response.json() == {"target_column": "churned", "feature_columns": ["age", "city"]}
    detail = api.get(f"{API}/{dataset_id}").json()
    assert detail["target_column"] == "churned"
    assert api.get(f"{API}/{dataset_id}/schema").json()["selection"]["feature_columns"] == [
        "age",
        "city",
    ]

    # Change the target; features only (no target) is also allowed.
    assert api.put(url, json={"target_column": "city", "feature_columns": ["age"]}).status_code == 200
    assert api.put(url, json={"target_column": None, "feature_columns": ["age"]}).status_code == 200

    def error(body: dict) -> tuple[int, str]:
        r = api.put(url, json=body)
        return r.status_code, r.json()["error"]["code"]

    assert error({"target_column": "nope", "feature_columns": ["age"]}) == (422, "unknown_columns")
    assert error({"target_column": "age", "feature_columns": ["age"]}) == (
        422,
        "target_in_features",
    )
    assert error({"feature_columns": []})[0] == 422
    assert error({"feature_columns": ["age", "age"]})[0] == 422

    assert api.delete(url).status_code == 204
    assert api.get(f"{API}/{dataset_id}").json()["feature_columns"] is None


def test_processing_dataset_conflicts_then_recovers(api: TestClient) -> None:
    with patch.object(DatasetProcessor, "submit"):
        dataset_id = upload(api, VALID_CSV).json()["id"]
    assert api.get(f"{API}/{dataset_id}/schema").status_code == 409
    response = api.put(f"{API}/{dataset_id}/selection", json={"feature_columns": ["age"]})
    assert (response.status_code, response.json()["error"]["code"]) == (409, "dataset_processing")
    assert api.get(f"{API}/{dataset_id}/preview").status_code == 200  # preview needs no profile

    # Simulates a restart: interrupted datasets are re-queued and completed.
    api.app.state.dataset_processor.recover()  # type: ignore[attr-defined]
    assert wait_ready(api, dataset_id)["status"] == "ready"


def test_profiling_failure_marks_dataset_failed(api: TestClient) -> None:
    with patch(
        "app.services.datasets.processing.profile_columns", side_effect=ValueError("internal")
    ):
        dataset_id = upload(api, VALID_CSV).json()["id"]
        failed = wait_ready(api, dataset_id)
    assert failed["status"] == "failed"
    assert failed["error_message"] and "internal" not in failed["error_message"]
    response = api.get(f"{API}/{dataset_id}/profile")
    assert (response.status_code, response.json()["error"]["code"]) == (409, "dataset_failed")


# -- deletion ----------------------------------------------------------------


def test_delete_removes_metadata_and_file(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    assert api.delete(f"{API}/{dataset_id}").status_code == 204
    assert api.get(f"{API}/{dataset_id}").status_code == 404
    assert_nothing_stored(api)
    assert api.delete(f"{API}/{dataset_id}").status_code == 404


def test_delete_unknown_and_invalid_ids(api: TestClient) -> None:
    assert api.delete(f"{API}/{uuid.uuid4()}").json()["error"]["code"] == "dataset_not_found"
    assert api.get(f"{API}/not-a-uuid").status_code == 422


def test_delete_succeeds_when_file_already_missing(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    storage = storage_of(api)
    storage.remove_dataset_dir(storage.key_for(uuid.UUID(dataset_id)))
    assert api.delete(f"{API}/{dataset_id}").status_code == 204
    assert db_count() == 0


def test_delete_keeps_everything_when_file_removal_fails(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    with patch.object(DatasetStorage, "move_to_trash", side_effect=StorageError("locked")):
        response = api.delete(f"{API}/{dataset_id}")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "storage_unavailable"
    assert db_count() == 1 and len(stored_files(api)) == 1


def test_delete_restores_file_when_database_commit_fails(api: TestClient) -> None:
    dataset_id = upload(api, VALID_CSV).json()["id"]
    wait_ready(api, dataset_id)
    error = OperationalError("DELETE", {}, Exception("connection lost"))
    with patch("sqlalchemy.orm.Session.commit", side_effect=error):
        response = api.delete(f"{API}/{dataset_id}")
    assert response.status_code == 503
    assert db_count() == 1
    files = stored_files(api)
    assert len(files) == 1 and files[0].read_bytes() == VALID_CSV.encode()
    assert api.get(f"{API}/{dataset_id}/preview").status_code == 200


def test_dataset_deleted_during_processing_is_not_resurrected(api: TestClient) -> None:
    with patch.object(DatasetProcessor, "submit"):
        dataset_id = upload(api, VALID_CSV).json()["id"]
    assert api.delete(f"{API}/{dataset_id}").status_code == 204
    api.app.state.dataset_processor.process(uuid.UUID(dataset_id))  # type: ignore[attr-defined]
    assert db_count() == 0


def test_status_constraint_enforced_by_database() -> None:
    with get_session_factory()() as session:
        with pytest.raises(IntegrityError):
            session.execute(
                text(
                    "INSERT INTO datasets (id, name, original_filename, storage_key, content_type,"
                    " file_size_bytes, sha256, encoding, delimiter, quotechar, row_count,"
                    " column_count, columns, status, validation_report, row_offsets,"
                    " row_index_interval) VALUES (:id, 'x', 'x.csv', :key, 'text/csv', 1, 'h',"
                    " 'utf-8', ',', '\"', 1, 1, '[]', 'bogus', '{}', '[]', 1)"
                ),
                {"id": uuid.uuid4(), "key": f"k-{uuid.uuid4()}"},
            )
        session.rollback()
