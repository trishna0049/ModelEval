"""Diagnosis runs: explanations, analyses and suspected issues for a model version.

Like monitoring runs, diagnosis runs are written once when they complete and keep
name/SHA-256 snapshots of the model and datasets, so they stay readable after deletions.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DiagnosisRun(Base):
    __tablename__ = "diagnosis_runs"
    __table_args__ = (
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="status_valid"),
        Index("ix_diagnosis_runs_created_at", "created_at"),
        Index("ix_diagnosis_runs_model_version", "registered_model_id", "model_version"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    progress_stage: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)

    registered_model_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("registered_models.id", ondelete="SET NULL"))
    model_name: Mapped[str] = mapped_column(String(100))
    model_version: Mapped[int] = mapped_column(Integer)
    model_version_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_versions.id", ondelete="SET NULL"))
    training_run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("training_runs.id", ondelete="SET NULL"))

    reference_dataset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"))
    reference_dataset_name: Mapped[str] = mapped_column(String(255))
    reference_dataset_sha256: Mapped[str] = mapped_column(String(64))
    production_dataset_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"))
    production_dataset_name: Mapped[str] = mapped_column(String(255))
    production_dataset_sha256: Mapped[str] = mapped_column(String(64))

    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    schema_report: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    issues: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    explanations: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    analysis: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    feature_reports: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
