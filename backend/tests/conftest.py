"""Test configuration.

Tests that need a real database are marked ``integration`` and are skipped
automatically when PostgreSQL is unreachable.
"""

import os

# Provide required settings before the app is imported. Real values from the
# environment (e.g. CI or docker compose) take precedence.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("POSTGRES_USER", "modeleval")
os.environ.setdefault("POSTGRES_PASSWORD", "test-only-password")
os.environ.setdefault("POSTGRES_DB", "modeleval")
os.environ.setdefault("CORS_ORIGINS", "http://localhost:5173")

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from app.db.session import check_database  # noqa: E402
from app.main import create_app  # noqa: E402


def _database_available() -> bool:
    try:
        check_database()
    except SQLAlchemyError:
        return False
    return True


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: requires a running PostgreSQL")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    integration = [item for item in items if "integration" in item.keywords]
    if integration and not _database_available():
        skip = pytest.mark.skip(reason="PostgreSQL is not reachable")
        for item in integration:
            item.add_marker(skip)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client
