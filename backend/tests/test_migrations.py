"""Migrations apply cleanly in both directions (on the isolated test database)."""

import pytest
from sqlalchemy import inspect

from app.db.session import get_engine
from tests.conftest import run_migrations

pytestmark = pytest.mark.integration


def test_downgrade_and_upgrade_round_trip() -> None:
    run_migrations("0001", downgrade=True)
    assert "datasets" not in inspect(get_engine()).get_table_names()
    run_migrations("head")
    inspector = inspect(get_engine())
    assert "datasets" in inspector.get_table_names()
    indexes = {index["name"] for index in inspector.get_indexes("datasets")}
    assert {"ix_datasets_created_at", "ix_datasets_sha256"} <= indexes
