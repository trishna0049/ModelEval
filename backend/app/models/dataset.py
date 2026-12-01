"""Dataset metadata.

The uploaded file itself lives in dataset storage (see ``app.services.datasets.storage``)
and is never modified; this table records where it is, what it contains and the
results of validation, schema inference and profiling.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DatasetStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        CheckConstraint(
            "status IN ('processing', 'ready', 'failed')", name="status_valid"
        ),
        CheckConstraint("file_size_bytes > 0", name="file_size_positive"),
        CheckConstraint("row_count >= 0", name="row_count_non_negative"),
        CheckConstraint("column_count > 0", name="column_count_positive"),
        Index("ix_datasets_created_at", "created_at"),
        Index("ix_datasets_sha256", "sha256"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    # Path relative to the storage root (never absolute), e.g. "datasets/<id>/original.csv".
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    content_type: Mapped[str] = mapped_column(String(100))
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))

    # CSV dialect detected during validation.
    encoding: Mapped[str] = mapped_column(String(16))
    delimiter: Mapped[str] = mapped_column(String(1))
    quotechar: Mapped[str] = mapped_column(String(1), default='"')

    row_count: Mapped[int] = mapped_column(BigInteger)
    column_count: Mapped[int] = mapped_column(Integer)
    # Column names in file order (as resolved during validation).
    columns: Mapped[list[str]] = mapped_column(JSONB, deferred=True)

    status: Mapped[str] = mapped_column(String(16), default=DatasetStatus.PROCESSING)
    error_message: Mapped[str | None] = mapped_column(Text)

    # Validation results: warnings and exact duplicate-row statistics.
    validation_report: Mapped[dict[str, Any]] = mapped_column(JSONB, deferred=True)
    # Byte offset of every Nth data row, so previews can seek instead of scanning.
    row_offsets: Mapped[list[int]] = mapped_column(JSONB, deferred=True)
    row_index_interval: Mapped[int] = mapped_column(Integer)

    column_schema: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    profile: Mapped[dict[str, Any] | None] = mapped_column(JSONB, deferred=True)
    # Hash of the profiler version and the settings that shape its output; a profile is
    # only reused for an identical file when this matches.
    profile_fingerprint: Mapped[str | None] = mapped_column(String(64))
    processing_ms: Mapped[int | None] = mapped_column(Integer)

    # User-confirmed modelling selection. Never set automatically.
    target_column: Mapped[str | None] = mapped_column(String(255))
    feature_columns: Mapped[list[str] | None] = mapped_column(JSONB)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
