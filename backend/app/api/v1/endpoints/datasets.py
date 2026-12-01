"""Dataset management endpoints.

Upload is a streaming raw-body request (``POST /datasets?filename=data.csv`` with the
file bytes as the body and ``Content-Type: text/csv``). Streaming the body straight
to storage keeps memory bounded and lets oversized uploads be rejected as soon as the
limit is crossed, without buffering the whole file first.
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session
from starlette.requests import ClientDisconnect

from app.core.config import Settings
from app.core.exceptions import AppError, ServiceUnavailableError
from app.db.session import get_db
from app.models.dataset import Dataset
from app.schemas.dataset import (
    ColumnSelection,
    ColumnSelectionUpdate,
    DatasetDetail,
    DatasetLimits,
    DatasetOverview,
    DatasetPage,
    DatasetPreview,
    DatasetProfile,
    DatasetProfileResponse,
    DatasetSchemaResponse,
    PreviewColumn,
    SchemaInference,
)
from app.services.datasets import service
from app.services.datasets.preview import read_rows
from app.services.datasets.processing import DatasetProcessor
from app.services.datasets.storage import DatasetStorage, StorageError
from app.services.datasets.validation import (
    ACCEPTED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    CsvDialect,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["datasets"])

DbDep = Annotated[Session, Depends(get_db)]


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def _storage(request: Request) -> DatasetStorage:
    storage: DatasetStorage | None = getattr(request.app.state, "dataset_storage", None)
    if storage is None:
        raise ServiceUnavailableError("Dataset storage is unavailable.", code="storage_unavailable")
    return storage


def get_storage(request: Request) -> DatasetStorage:
    """Storage for operations that write (upload, delete)."""
    storage = _storage(request)
    if not storage.is_writable():
        raise ServiceUnavailableError("Dataset storage is unavailable.", code="storage_unavailable")
    return storage


def get_processor(request: Request) -> DatasetProcessor:
    processor: DatasetProcessor | None = getattr(request.app.state, "dataset_processor", None)
    if processor is None:
        raise ServiceUnavailableError("Dataset processing is unavailable.")
    return processor


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
StorageDep = Annotated[DatasetStorage, Depends(get_storage)]
ProcessorDep = Annotated[DatasetProcessor, Depends(get_processor)]
DatasetId = Annotated[uuid.UUID, "Dataset id"]


@router.get("/limits", response_model=DatasetLimits)
def limits(settings: SettingsDep) -> DatasetLimits:
    """Upload, preview and paging limits, so clients can validate before uploading."""
    return DatasetLimits(
        max_upload_bytes=settings.dataset_max_upload_bytes,
        allowed_extensions=list(ALLOWED_EXTENSIONS),
        accepted_content_types=list(ACCEPTED_CONTENT_TYPES),
        max_columns=settings.dataset_max_columns,
        preview_default_rows=min(
            settings.dataset_preview_default_rows, settings.dataset_preview_max_rows
        ),
        preview_max_rows=settings.dataset_preview_max_rows,
        preview_max_columns=settings.dataset_preview_max_columns,
        list_max_page_size=settings.dataset_list_max_page_size,
        profile_max_cells=settings.dataset_profile_max_cells,
        profile_column_page_max=settings.dataset_profile_column_page_max,
    )


@router.get("/overview", response_model=DatasetOverview)
def dataset_overview(db: DbDep) -> DatasetOverview:
    return service.overview(db)


@router.post(
    "",
    response_model=DatasetDetail,
    status_code=status.HTTP_201_CREATED,
    responses={
        413: {"description": "File exceeds the configured size limit"},
        415: {"description": "Not a CSV file"},
        422: {"description": "Empty, malformed or wrongly encoded CSV"},
    },
)
async def upload_dataset(
    request: Request,
    filename: Annotated[str, Query(min_length=1, max_length=512, description="Original file name")],
    settings: SettingsDep,
    storage: StorageDep,
    processor: ProcessorDep,
    db: DbDep,
) -> DatasetDetail:
    raw_length = request.headers.get("content-length")
    try:
        content_length = int(raw_length) if raw_length is not None else None
    except ValueError:
        content_length = None
    try:
        dataset = await service.ingest_upload(
            chunks=request.stream(),
            filename=filename,
            content_type=request.headers.get("content-type"),
            content_length=content_length,
            settings=settings,
            storage=storage,
            session=db,
        )
    except ClientDisconnect:
        logger.info("Upload of %r aborted by the client", filename)
        raise AppError("The upload was interrupted.", code="upload_interrupted") from None
    processor.submit(dataset.id)
    return service.to_detail(dataset, list(dataset.validation_report.get("warnings", [])))


@router.get("", response_model=DatasetPage)
def list_datasets(
    db: DbDep,
    settings: SettingsDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1)] = 20,
) -> DatasetPage:
    page_size = min(page_size, settings.dataset_list_max_page_size)
    return service.list_datasets(db, page=page, page_size=page_size)


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: DatasetId, db: DbDep) -> DatasetDetail:
    return service.detail(db, dataset_id)


@router.get("/{dataset_id}/schema", response_model=DatasetSchemaResponse)
def get_schema(dataset_id: DatasetId, db: DbDep) -> DatasetSchemaResponse:
    dataset = service.get_dataset(db, dataset_id, Dataset.column_schema, Dataset.profile)
    service.require_ready(dataset)
    inference = SchemaInference.model_validate(dataset.column_schema)
    profiled_rows = (dataset.profile or {}).get("summary", {}).get("profiled_rows", 0)
    return DatasetSchemaResponse(
        **inference.model_dump(),
        dataset_id=dataset.id,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        profiled_rows=profiled_rows,
        selection=ColumnSelection(
            target_column=dataset.target_column, feature_columns=dataset.feature_columns
        ),
    )


@router.get("/{dataset_id}/profile", response_model=DatasetProfileResponse)
def get_profile(
    dataset_id: DatasetId,
    db: DbDep,
    settings: SettingsDep,
    column_offset: Annotated[int, Query(ge=0)] = 0,
    column_limit: Annotated[int | None, Query(ge=1)] = None,
) -> DatasetProfileResponse:
    """Data-quality report. Per-column statistics are windowed to bound response size."""
    dataset = service.get_dataset(db, dataset_id, Dataset.profile)
    service.require_ready(dataset)
    profile = DatasetProfile.model_validate(dataset.profile)
    limit = min(column_limit or settings.dataset_profile_column_page_max,
                settings.dataset_profile_column_page_max)
    return DatasetProfileResponse(
        dataset_id=dataset.id,
        summary=profile.summary,
        duplicates=profile.duplicates,
        alerts=profile.alerts,
        notes=profile.notes,
        columns=profile.columns[column_offset : column_offset + limit],
        column_offset=column_offset,
        column_limit=limit,
        total_columns=len(profile.columns),
    )


@router.get("/{dataset_id}/preview", response_model=DatasetPreview)
def get_preview(
    dataset_id: DatasetId,
    db: DbDep,
    settings: SettingsDep,
    request: Request,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int | None, Query(ge=1)] = None,
    column_offset: Annotated[int, Query(ge=0)] = 0,
    column_limit: Annotated[int | None, Query(ge=1)] = None,
) -> DatasetPreview:
    """A bounded window of rows and columns, read directly from the stored file."""
    dataset = service.get_dataset(
        db, dataset_id, Dataset.columns, Dataset.row_offsets, Dataset.column_schema
    )
    storage = _storage(request)
    row_limit = min(
        limit or settings.dataset_preview_default_rows, settings.dataset_preview_max_rows
    )
    col_limit = min(
        column_limit or settings.dataset_preview_max_columns, settings.dataset_preview_max_columns
    )
    column_end = min(column_offset + col_limit, dataset.column_count)

    kinds: dict[str, tuple[str, str]] = {}
    if dataset.column_schema:
        inference = SchemaInference.model_validate(dataset.column_schema)
        kinds = {c.name: (c.kind, c.data_type) for c in inference.columns}
    columns = [
        PreviewColumn(
            name=name,
            position=position,
            kind=kinds.get(name, (None, None))[0],  # type: ignore[arg-type]
            data_type=kinds.get(name, (None, None))[1],  # type: ignore[arg-type]
        )
        for position, name in enumerate(dataset.columns)
        if column_offset <= position < column_end
    ]

    rows: list[list[str | None]] = []
    if offset < dataset.row_count and columns:
        try:
            path = storage.path_for_key(dataset.storage_key)
            rows = read_rows(
                path,
                CsvDialect(dataset.encoding, dataset.delimiter, dataset.quotechar),
                row_offsets=dataset.row_offsets,
                interval=dataset.row_index_interval,
                offset=offset,
                limit=row_limit,
                column_start=column_offset,
                column_end=column_end,
                max_cell_chars=settings.dataset_preview_max_cell_chars,
            )
        except (FileNotFoundError, StorageError):
            logger.error("Stored file missing for dataset %s", dataset_id)
            raise ServiceUnavailableError(
                "The stored file for this dataset is missing.", code="dataset_file_missing"
            ) from None

    return DatasetPreview(
        dataset_id=dataset.id,
        columns=columns,
        rows=rows,
        offset=offset,
        limit=row_limit,
        total_rows=dataset.row_count,
        column_offset=column_offset,
        column_limit=col_limit,
        total_columns=dataset.column_count,
        max_cell_chars=settings.dataset_preview_max_cell_chars,
    )


@router.put("/{dataset_id}/selection", response_model=ColumnSelection)
def update_selection(
    dataset_id: DatasetId, update: ColumnSelectionUpdate, db: DbDep
) -> ColumnSelection:
    """Confirm the target column (optional) and feature columns chosen by the user."""
    return service.update_selection(db, dataset_id, update)


@router.delete("/{dataset_id}/selection", status_code=status.HTTP_204_NO_CONTENT)
def clear_selection(dataset_id: DatasetId, db: DbDep) -> Response:
    service.clear_selection(db, dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: DatasetId, db: DbDep, storage: StorageDep) -> Response:
    service.delete_dataset(db, storage, dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
