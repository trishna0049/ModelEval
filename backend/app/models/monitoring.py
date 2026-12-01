"""Monitoring history.

Every monitoring run is a new row and is never updated after it completes; later label
submissions are stored as separate ``MonitoringLabelEvaluation`` rows. Foreign keys to
the registry and datasets use ``SET NULL`` and the run keeps name/SHA-256 snapshots, so
history stays readable after models or datasets are removed.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="status_valid"),
        Index("ix_monitoring_runs_created_at", "created_at"),
        Index("ix_monitoring_runs_model_version", "registered_model_id", "model_version"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    progress_stage: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)

    registered_model_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("registered_models.id", ondelete="SET NULL")
    )
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[int] = mapped_column(Integer)
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL")
    )
    training_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("training_runs.id", ondelete="SET NULL")
    )

    reference_dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL")
    )
    reference_dataset_name: Mapped[str] = mapped_column(String(255))
    reference_dataset_sha256: Mapped[str] = mapped_column(String(64))
    production_dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL")
    )
    production_dataset_name: Mapped[str] = mapped_column(String(255))
    production_dataset_sha256: Mapped[str] = mapped_column(String(64))

    # Snapshot of the full DriftConfig used (methods, thresholds, sequential settings).
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    allow_partial_schema: Mapped[bool] = mapped_column(default=False)
    schema_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    feature_results: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, deferred=True)
    prediction_drift: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    performance: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    sequential: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    label_evaluations: Mapped[list["MonitoringLabelEvaluation"]] = relationship(
        back_populates="monitoring_run",
        order_by="MonitoringLabelEvaluation.created_at",
        cascade="all, delete-orphan",
    )


class MonitoringLabelEvaluation(Base):
    """Performance measured from ground-truth labels submitted after a run."""

    __tablename__ = "monitoring_label_evaluations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    monitoring_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("monitoring_runs.id", ondelete="CASCADE"), index=True
    )
    labels_dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL")
    )
    labels_dataset_name: Mapped[str] = mapped_column(String(255))
    labels_dataset_sha256: Mapped[str] = mapped_column(String(64))
    label_column: Mapped[str] = mapped_column(String(255))
    join_column: Mapped[str | None] = mapped_column(String(255))
    result: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    monitoring_run: Mapped[MonitoringRun] = relationship(back_populates="label_evaluations")


class MonitoringSettings(Base):
    """Saved default drift configuration (single row, id = 1)."""

    __tablename__ = "monitoring_settings"
    __table_args__ = (CheckConstraint("id = 1", name="singleton"),)

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
