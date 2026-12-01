"""Test configuration.

Tests that need a real database are marked ``integration`` and are skipped
automatically when PostgreSQL is unreachable.

Integration tests never touch the development database: they run against a separate
database (``TEST_POSTGRES_DB``, default ``<POSTGRES_DB>_test``) that is created if
missing and migrated with Alembic, and dataset storage points at a temporary folder.
Connection settings come from the real environment first, then the repo-root
``.env``, then test defaults.
"""

import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_ENV_FILE = _BACKEND_DIR.parent / ".env"
_FILE_VALUES = {k: v for k, v in dotenv_values(_ENV_FILE).items() if v} if _ENV_FILE.exists() else {}


def _default(key: str, fallback: str) -> None:
    if key not in os.environ:
        os.environ[key] = _FILE_VALUES.get(key, fallback)


os.environ["APP_ENV"] = "test"
_default("POSTGRES_USER", "modeleval")
_default("POSTGRES_PASSWORD", "test-only-password")
_default("POSTGRES_HOST", "127.0.0.1")
_default("POSTGRES_PORT", "5432")
_default("CORS_ORIGINS", "http://localhost:5173")
MAINTENANCE_DB = os.environ.get("POSTGRES_DB") or _FILE_VALUES.get("POSTGRES_DB", "modeleval")
TEST_DB = os.environ.get("TEST_POSTGRES_DB", f"{MAINTENANCE_DB}_test")
os.environ["POSTGRES_DB"] = TEST_DB
_STORAGE_ROOT = Path(tempfile.mkdtemp(prefix="modeleval-test-storage-"))
os.environ["DATASET_STORAGE_DIR"] = str(_STORAGE_ROOT)

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.session import check_database  # noqa: E402
from app.main import create_app  # noqa: E402


def _ensure_test_database() -> None:
    settings = get_settings()
    url = settings.database_url.set(database=MAINTENANCE_DB)
    engine = create_engine(
        url, isolation_level="AUTOCOMMIT", connect_args={"connect_timeout": 3}
    )
    try:
        with engine.connect() as connection:
            exists = connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": TEST_DB}
            )
            if not exists:
                connection.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    finally:
        engine.dispose()


def run_migrations(revision: str = "head", *, downgrade: bool = False) -> None:
    from alembic import command
    from alembic.config import Config

    config = Config(str(_BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(_BACKEND_DIR / "alembic"))
    if downgrade:
        command.downgrade(config, revision)
    else:
        command.upgrade(config, revision)


@lru_cache
def database_available() -> bool:
    try:
        _ensure_test_database()
        check_database()
        run_migrations("head")
    except SQLAlchemyError:
        return False
    return True


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: requires a running PostgreSQL")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    integration = [item for item in items if "integration" in item.keywords]
    if integration and not database_available():
        skip = pytest.mark.skip(reason="PostgreSQL is not reachable")
        for item in integration:
            item.add_marker(skip)


def pytest_sessionfinish() -> None:
    from app.services.datasets.storage import _make_writable_and_retry

    shutil.rmtree(_STORAGE_ROOT, onexc=_make_writable_and_retry)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client
