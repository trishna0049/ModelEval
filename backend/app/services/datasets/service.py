"""Dataset metadata management: ingestion, queries, column selection and deletion."""

import logging
import math
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, undefer

from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    ServiceUnavailableError,
    UnprocessableError,
)
from app.models.dataset import Dataset, DatasetStatus
from app.schemas.dataset import (
    ColumnSelection,
    ColumnSelectionUpdate,
    DatasetDetail,
    DatasetOverview,
    DatasetPage,
    DatasetSummary,
    SchemaInference,
)
from app.services.datasets.storage import DatasetStorage, StorageError
from app.services.datasets.validation import (
    check_content_type,
    check_extension,
    display_name,
    sanitize_filename,
    sniff_content,
    validate_csv,
)

logger = logging.getLogger(__name__)

_RECENT_LIMIT = 5


def to_detail(dataset: Dataset, warnings: list[str] | None = None) -> DatasetDetail:
    summary = DatasetSummary.model_validate(dataset).model_dump()
    return DatasetDetail(
        **summary,
        content_type=dataset.content_type,
        sha256=dataset.sha256,
        encoding=dataset.encoding,
        delimiter=dataset.delimiter,
        feature_columns=dataset.feature_columns,
        processing_ms=dataset.processing_ms,
        updated_at=dataset.updated_at,
        warnings=warnings or [],
    )


def get_dataset(session: Session, dataset_id: uuid.UUID, *undeferred: Any) -> Dataset:
    options = [undefer(column) for column in undeferred]
    dataset = session.get(Dataset, dataset_id, options=options)
    if dataset is None:
        raise NotFoundError("Dataset not found.", code="dataset_not_found")
    return dataset


def require_ready(dataset: Dataset) -> None:
    if dataset.status == DatasetStatus.PROCESSING:
        raise ConflictError(
            "The dataset is still being processed. Try again shortly.",
            code="dataset_processing",
        )
    if dataset.status == DatasetStatus.FAILED:
        raise ConflictError(
            dataset.error_message or "Processing failed for this dataset.",
            code="dataset_failed",
        )


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


async def ingest_upload(
    *,
    chunks: AsyncIterator[bytes],
    filename: str,
    content_type: str | None,
    content_length: int | None,
    settings: Settings,
    storage: DatasetStorage,
    session: Session,
) -> Dataset:
    """Receive, validate, store and register an uploaded CSV.

    Every failure path leaves neither a stored file nor a database row behind.
    """
    clean_name = sanitize_filename(filename)
    check_extension(clean_name)
    media_type = check_content_type(content_type)
    max_bytes = settings.dataset_max_upload_bytes
    if content_length is not None and content_length > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds the maximum upload size of {settings.dataset_max_upload_mb:g} MB.",
            code="file_too_large",
            details={"max_bytes": max_bytes},
        )
    if content_length == 0:
        raise UnprocessableError("The file is empty.", code="empty_file")

    upload = await storage.receive(chunks, max_bytes=max_bytes)
    promoted_key: str | None = None
    try:
        if upload.size_bytes == 0:
            raise UnprocessableError("The file is empty.", code="empty_file")
        sniff_content(upload.head)
        result = await run_in_threadpool(
            validate_csv,
            upload.path,
            max_columns=settings.dataset_max_columns,
            row_index_interval=settings.dataset_row_index_interval,
            max_hashed_cells=settings.dataset_profile_max_cells,
        )

        dataset_id = uuid.uuid4()
        try:
            promoted_key = await run_in_threadpool(storage.promote, upload.path, dataset_id)
        except StorageError as exc:
            raise ServiceUnavailableError("Dataset storage is unavailable.") from exc

        now = datetime.now(UTC)
        dataset = Dataset(
            id=dataset_id,
            created_at=now,
            updated_at=now,
            name=display_name(clean_name)[:255],
            original_filename=clean_name,
            storage_key=promoted_key,
            content_type=media_type,
            file_size_bytes=upload.size_bytes,
            sha256=upload.sha256,
            encoding=result.dialect.encoding,
            delimiter=result.dialect.delimiter,
            quotechar=result.dialect.quotechar,
            row_count=result.row_count,
            column_count=len(result.columns),
            columns=result.columns,
            status=DatasetStatus.PROCESSING,
            validation_report=result.report(),
            row_offsets=result.row_offsets,
            row_index_interval=result.row_index_interval,
        )

        def _save() -> None:
            session.add(dataset)
            session.commit()

        try:
            await run_in_threadpool(_save)
        except SQLAlchemyError:
            await run_in_threadpool(session.rollback)
            raise
        # Committed: from here on the file belongs to the database row.
        promoted_key = None
        logger.info(
            "Dataset %s stored (%d rows x %d columns, %d bytes)",
            dataset_id,
            result.row_count,
            len(result.columns),
            upload.size_bytes,
        )
        return dataset
    except BaseException:
        # Roll back the filesystem side of a failed upload.
        if promoted_key is not None:
            storage.remove_dataset_dir(promoted_key)
        storage.discard(upload.path)
        raise


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def list_datasets(session: Session, *, page: int, page_size: int) -> DatasetPage:
    total = session.scalar(select(func.count()).select_from(Dataset)) or 0
    items = session.scalars(
        select(Dataset)
        .order_by(Dataset.created_at.desc(), Dataset.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return DatasetPage(
        items=[DatasetSummary.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
        pages=math.ceil(total / page_size) if total else 0,
    )


def overview(session: Session) -> DatasetOverview:
    row = session.execute(
        select(
            func.count(),
            func.count().filter(Dataset.status == DatasetStatus.READY),
            func.count().filter(Dataset.status == DatasetStatus.PROCESSING),
            func.count().filter(Dataset.status == DatasetStatus.FAILED),
            func.coalesce(func.sum(Dataset.row_count), 0),
            func.coalesce(func.sum(Dataset.file_size_bytes), 0),
        )
    ).one()
    recent = session.scalars(
        select(Dataset).order_by(Dataset.created_at.desc(), Dataset.id).limit(_RECENT_LIMIT)
    ).all()
    return DatasetOverview(
        total_datasets=row[0],
        ready_datasets=row[1],
        processing_datasets=row[2],
        failed_datasets=row[3],
        total_rows=int(row[4]),
        total_size_bytes=int(row[5]),
        recent=[DatasetSummary.model_validate(item) for item in recent],
    )


def detail(session: Session, dataset_id: uuid.UUID) -> DatasetDetail:
    dataset = get_dataset(session, dataset_id, Dataset.validation_report)
    return to_detail(dataset, list(dataset.validation_report.get("warnings", [])))


# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------


def update_selection(
    session: Session, dataset_id: uuid.UUID, update: ColumnSelectionUpdate
) -> ColumnSelection:
    dataset = session.get(
        Dataset,
        dataset_id,
        options=[undefer(Dataset.columns), undefer(Dataset.column_schema)],
        with_for_update=True,
    )
    if dataset is None:
        raise NotFoundError("Dataset not found.", code="dataset_not_found")
    require_ready(dataset)

    known = set(dataset.columns)
    requested = [*update.feature_columns]
    if update.target_column is not None:
        requested.append(update.target_column)
    unknown = sorted({name for name in requested if name not in known})
    if unknown:
        raise UnprocessableError(
            f"Unknown column(s): {', '.join(unknown[:10])}.",
            code="unknown_columns",
            details={"unknown_columns": unknown},
        )
    if update.target_column is not None and update.target_column in update.feature_columns:
        raise UnprocessableError(
            "The target column cannot also be a feature.", code="target_in_features"
        )
    if update.target_column is not None and dataset.column_schema:
        schema = SchemaInference.model_validate(dataset.column_schema)
        target = next(c for c in schema.columns if c.name == update.target_column)
        if target.kind == "empty":
            raise UnprocessableError(
                "The target column has no values.", code="empty_target_column"
            )

    # Keep features in file order for deterministic downstream use.
    order = {name: index for index, name in enumerate(dataset.columns)}
    dataset.target_column = update.target_column
    dataset.feature_columns = sorted(update.feature_columns, key=order.__getitem__)
    session.commit()
    return ColumnSelection(
        target_column=dataset.target_column, feature_columns=dataset.feature_columns
    )


def clear_selection(session: Session, dataset_id: uuid.UUID) -> None:
    dataset = session.get(Dataset, dataset_id, with_for_update=True)
    if dataset is None:
        raise NotFoundError("Dataset not found.", code="dataset_not_found")
    dataset.target_column = None
    dataset.feature_columns = None
    session.commit()


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


def delete_dataset(session: Session, storage: DatasetStorage, dataset_id: uuid.UUID) -> None:
    """Delete the metadata row and the stored file without leaving them inconsistent.

    Order: lock row -> delete row (flushed, uncommitted) -> move file directory to trash
    -> commit -> purge trash. If moving the file fails the transaction is rolled back;
    if the commit fails the directory is moved back. A file that is already missing does
    not block deleting its metadata.
    """
    dataset = session.get(Dataset, dataset_id, with_for_update=True)
    if dataset is None:
        raise NotFoundError("Dataset not found.", code="dataset_not_found")
    key = dataset.storage_key
    session.delete(dataset)
    session.flush()

    try:
        trashed = storage.move_to_trash(key)
    except StorageError as exc:
        session.rollback()
        raise ServiceUnavailableError(
            "The dataset file could not be removed; nothing was deleted. Try again later.",
            code="storage_unavailable",
        ) from exc
    if trashed is None:
        logger.warning("Stored file for dataset %s was already missing", dataset_id)

    try:
        session.commit()
    except SQLAlchemyError:
        session.rollback()
        if trashed is not None:
            try:
                storage.restore_from_trash(trashed, key)
            except OSError:
                logger.exception("Could not restore file for dataset %s", dataset_id)
        raise
    if trashed is not None:
        storage.purge(trashed)
    logger.info("Dataset %s deleted", dataset_id)
