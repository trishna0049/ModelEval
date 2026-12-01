"""Training runs and the model registry.

- ``TrainingRun``: one training job: configuration, status, metrics per split and the
  location of its serialised pipeline. Artifacts are files on disk, never stored in
  the database.
- ``RegisteredModel``: a named model in the registry (one task type).
- ``ModelVersion``: a completed run registered under a model, numbered 1, 2, 3, ...
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class TaskType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TrainingRun(Base):
    __tablename__ = "training_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed')", name="status_valid"
        ),
        CheckConstraint("task_type IN ('classification', 'regression')", name="task_type_valid"),
        CheckConstraint("class_weighting IN ('none', 'balanced')", name="class_weighting_valid"),
        Index("ix_training_runs_created_at", "created_at"),
        Index("ix_training_runs_dataset_id", "dataset_id"),
        Index("ix_training_runs_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))

    # The dataset may later be deleted; the snapshot fields keep the run interpretable.
    dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL")
    )
    dataset_name: Mapped[str] = mapped_column(String(255))
    dataset_sha256: Mapped[str] = mapped_column(String(64))

    task_type: Mapped[str] = mapped_column(String(16))
    algorithm: Mapped[str] = mapped_column(String(64))
    target_column: Mapped[str] = mapped_column(String(255))
    feature_columns: Mapped[list[str]] = mapped_column(JSONB)
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(JSONB)
    split_config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    class_weighting: Mapped[str] = mapped_column(String(16), default="none")
    positive_class: Mapped[str | None] = mapped_column(String(255))
    random_seed: Mapped[int] = mapped_column(BigInteger)

    status: Mapped[str] = mapped_column(String(16), default=RunStatus.QUEUED)
    progress_stage: Mapped[str | None] = mapped_column(String(32))
    error_message: Mapped[str | None] = mapped_column(Text)
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list)

    # Row counts per split, plus rows dropped before splitting.
    split_sizes: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # {"train": {...}, "validation": {...}, "test": {...}, "baseline_test": {...}}
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Confusion matrices, class distributions, feature importances, label classes.
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)

    artifact_key: Mapped[str | None] = mapped_column(String(512), unique=True)
    artifact_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64))
    # Library versions used for training (reproducibility).
    environment: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    training_ms: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    version: Mapped["ModelVersion | None"] = relationship(back_populates="training_run")


class RegisteredModel(Base):
    __tablename__ = "registered_models"
    __table_args__ = (
        CheckConstraint("task_type IN ('classification', 'regression')", name="task_type_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    task_type: Mapped[str] = mapped_column(String(16))
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    versions: Mapped[list["ModelVersion"]] = relationship(
        back_populates="registered_model",
        order_by="ModelVersion.version.desc()",
        cascade="all, delete-orphan",
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("registered_model_id", "version", name="uq_model_versions_model_version"),
        CheckConstraint("version > 0", name="version_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    registered_model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("registered_models.id", ondelete="CASCADE")
    )
    version: Mapped[int] = mapped_column(Integer)
    # A run can be registered once; a registered run cannot be deleted.
    training_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("training_runs.id", ondelete="RESTRICT"), unique=True
    )
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    registered_model: Mapped[RegisteredModel] = relationship(back_populates="versions")
    training_run: Mapped[TrainingRun] = relationship(back_populates="version")
