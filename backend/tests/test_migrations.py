"""Migrations apply cleanly in both directions (on the isolated test database)."""

import pytest
from sqlalchemy import inspect

from app.db.session import get_engine
from tests.conftest import run_migrations

pytestmark = pytest.mark.integration

PHASE_3_TABLES = {"training_runs", "registered_models", "model_versions"}
PHASE_4_TABLES = {"monitoring_runs", "monitoring_label_evaluations", "monitoring_settings"}
PHASE_5_TABLES = {"diagnosis_runs"}


def _tables() -> set[str]:
    return set(inspect(get_engine()).get_table_names())


def test_downgrade_and_upgrade_round_trip() -> None:
    run_migrations("0004", downgrade=True)
    assert not PHASE_5_TABLES & _tables() and PHASE_4_TABLES <= _tables()
    run_migrations("0003", downgrade=True)
    assert not PHASE_4_TABLES & _tables() and PHASE_3_TABLES <= _tables()
    run_migrations("0002", downgrade=True)
    assert not PHASE_3_TABLES & _tables() and "datasets" in _tables()
    run_migrations("0001", downgrade=True)
    assert "datasets" not in _tables()
    run_migrations("head")
    assert {"datasets", *PHASE_3_TABLES, *PHASE_4_TABLES, *PHASE_5_TABLES} <= _tables()
    inspector = inspect(get_engine())
    indexes = {index["name"] for index in inspector.get_indexes("datasets")}
    assert {"ix_datasets_created_at", "ix_datasets_sha256"} <= indexes
    run_indexes = {index["name"] for index in inspector.get_indexes("training_runs")}
    assert {"ix_training_runs_created_at", "ix_training_runs_status"} <= run_indexes
    foreign_keys = {fk["referred_table"]: fk for fk in inspector.get_foreign_keys("training_runs")}
    assert foreign_keys["datasets"]["options"].get("ondelete") == "SET NULL"
