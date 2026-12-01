from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

HEALTH = "/api/v1/health"


def test_liveness_returns_ok(client: TestClient) -> None:
    response = client.get(HEALTH)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"]
    assert body["version"]


def test_response_carries_request_id(client: TestClient) -> None:
    response = client.get(HEALTH, headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"


def test_readiness_reports_503_when_database_down(client: TestClient) -> None:
    error = OperationalError("SELECT 1", {}, Exception("connection refused"))
    with patch("app.api.v1.endpoints.health.check_database", side_effect=error):
        response = client.get(f"{HEALTH}/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["dependencies"]["database"]["status"] == "unavailable"
    # Internal error details must not leak to clients.
    assert "connection refused" not in response.text


def test_cors_allows_configured_origin(client: TestClient) -> None:
    response = client.options(
        HEALTH,
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client: TestClient) -> None:
    response = client.get(HEALTH, headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_unknown_route_uses_error_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["request_id"]


def test_unhandled_exception_returns_generic_500(client: TestClient) -> None:
    @client.app.get("/boom")  # type: ignore[attr-defined]
    def boom() -> None:
        raise RuntimeError("secret internals")

    response = client.get("/boom", headers={"X-Request-ID": "req-500"})
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "An unexpected error occurred.",
        "request_id": "req-500",
    }
    assert "secret internals" not in response.text


@pytest.mark.integration
def test_readiness_with_real_database(client: TestClient) -> None:
    response = client.get(f"{HEALTH}/ready")
    assert response.status_code == 200
    database = response.json()["dependencies"]["database"]
    assert database["status"] == "ok"
    assert database["latency_ms"] >= 0
