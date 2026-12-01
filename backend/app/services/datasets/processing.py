"""Background profiling of validated uploads.

Uploads are validated synchronously (so bad files are rejected in the request) and then
profiled here on a small, bounded thread pool so at most ``dataset_processing_workers``
profiles are held in memory at once.

Reliability rules:
- Jobs are idempotent: they read the immutable original file and only write results
  while the dataset is still ``processing`` (row locked), so a dataset deleted or
  re-queued meanwhile is never resurrected or double-written.
- Datasets left ``processing`` by a restart are re-queued at startup.
- An identical file (same SHA-256) that was already profiled with the same profiler
  version and settings reuses the stored results instead of being re-profiled.
"""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, undefer

from app.core.config import Settings
from app.models.dataset import Dataset, DatasetStatus
from app.schemas.dataset import DuplicateStats
from app.services.datasets.inference import infer_schema
from app.services.datasets.profiling import (
    ProfileOptions,
    build_profile,
    profile_columns,
    profiled_row_limit,
)
from app.services.datasets.storage import DatasetStorage
from app.services.datasets.validation import CsvDialect

logger = logging.getLogger(__name__)

_WRITE_ATTEMPTS = 3
_WRITE_RETRY_SECONDS = 2.0


class ProfilingFailure(Exception):
    """Profiling failed with a message that is safe to show to users."""


def profile_options(settings: Settings) -> ProfileOptions:
    return ProfileOptions(
        chunk_rows=settings.dataset_profile_chunk_rows,
        top_values=settings.dataset_profile_top_values,
        max_tracked_categories=settings.dataset_profile_max_tracked_categories,
        histogram_bins=settings.dataset_profile_histogram_bins,
        categorical_max_int_levels=settings.dataset_categorical_max_int_levels,
        iqr_multiplier=settings.dataset_outlier_iqr_multiplier,
        max_cells=settings.dataset_profile_max_cells,
    )


class DatasetProcessor:
    def __init__(
        self,
        settings: Settings,
        storage: DatasetStorage,
        session_factory: Callable[[], Session],
    ) -> None:
        self._options = profile_options(settings)
        self._storage = storage
        self._session_factory = session_factory
        self._executor = ThreadPoolExecutor(
            max_workers=settings.dataset_processing_workers,
            thread_name_prefix="dataset-processor",
        )
        self._queued: set[uuid.UUID] = set()
        self._lock = threading.Lock()

    def submit(self, dataset_id: uuid.UUID) -> None:
        with self._lock:
            if dataset_id in self._queued:
                return
            self._queued.add(dataset_id)
        self._executor.submit(self._run, dataset_id)

    def recover(self) -> None:
        """Re-queue datasets left in ``processing`` (e.g. by a restart). Non-blocking."""
        self._executor.submit(self._recover)

    def shutdown(self) -> None:
        # Unfinished jobs stay ``processing`` in the database and are recovered next start.
        self._executor.shutdown(wait=False, cancel_futures=True)

    # -- jobs ----------------------------------------------------------------

    def _recover(self) -> None:
        try:
            with self._session_factory() as session:
                ids = session.scalars(
                    select(Dataset.id).where(Dataset.status == DatasetStatus.PROCESSING)
                ).all()
        except SQLAlchemyError as exc:
            logger.warning("Could not check for interrupted datasets: %s", exc.__class__.__name__)
            return
        for dataset_id in ids:
            logger.info("Re-queuing interrupted dataset %s", dataset_id)
            self.submit(dataset_id)

    def _run(self, dataset_id: uuid.UUID) -> None:
        try:
            self.process(dataset_id)
        except Exception:
            logger.exception("Dataset processing crashed for %s", dataset_id)
        finally:
            with self._lock:
                self._queued.discard(dataset_id)

    def process(self, dataset_id: uuid.UUID) -> None:
        started = time.perf_counter()
        fingerprint = self._options.fingerprint()

        with self._session_factory() as session:
            dataset = session.get(
                Dataset,
                dataset_id,
                options=[undefer(Dataset.columns), undefer(Dataset.validation_report)],
            )
            if dataset is None or dataset.status != DatasetStatus.PROCESSING:
                return
            job = {
                "key": dataset.storage_key,
                "dialect": CsvDialect(dataset.encoding, dataset.delimiter, dataset.quotechar),
                "columns": list(dataset.columns),
                "row_count": dataset.row_count,
                "report": dict(dataset.validation_report),
            }
            reusable = session.execute(
                select(Dataset.column_schema, Dataset.profile)
                .where(
                    Dataset.sha256 == dataset.sha256,
                    Dataset.status == DatasetStatus.READY,
                    Dataset.profile_fingerprint == fingerprint,
                    Dataset.id != dataset.id,
                )
                .limit(1)
            ).first()

        if reusable is not None and reusable.column_schema and reusable.profile:
            logger.info("Reusing profile of an identical file for dataset %s", dataset_id)
            results: dict[str, Any] = {
                "column_schema": reusable.column_schema,
                "profile": reusable.profile,
            }
        else:
            try:
                results = self._profile(job)
            except ProfilingFailure as failure:
                self._finish(dataset_id, error=str(failure), started=started)
                return
        self._finish(dataset_id, results=results, fingerprint=fingerprint, started=started)

    def _profile(self, job: dict[str, Any]) -> dict[str, Any]:
        options = self._options
        path = self._storage.path_for_key(job["key"])
        if not path.is_file():
            raise ProfilingFailure("The stored dataset file is missing.")
        columns: list[str] = job["columns"]
        limit = profiled_row_limit(job["row_count"], len(columns), options.max_cells)
        try:
            profiles, rows_read = profile_columns(
                path, job["dialect"], columns, profiled_rows=limit, options=options
            )
        except MemoryError:
            raise ProfilingFailure(
                "Not enough memory to profile this dataset with the current limits."
            ) from None
        except Exception as exc:
            logger.exception("Profiling failed")
            raise ProfilingFailure(
                "The dataset passed validation but could not be profiled."
            ) from exc
        if rows_read != limit:
            logger.warning("Profiler read %d rows, validation expected %d", rows_read, limit)

        inference = infer_schema(profiles)
        duplicate_report = job["report"].get("duplicates", {})
        rows_checked = int(duplicate_report.get("rows_checked", 0))
        duplicate_count = int(duplicate_report.get("count", 0))
        duplicates = DuplicateStats(
            count=duplicate_count,
            pct=round(100.0 * duplicate_count / rows_checked, 4) if rows_checked else 0.0,
            rows_checked=rows_checked,
            example_rows=list(duplicate_report.get("example_rows", [])),
        )
        profile = build_profile(
            profiles,
            total_rows=job["row_count"],
            profiled_rows=rows_read,
            duplicates=duplicates,
            identifier_columns=inference.identifier_columns,
        )
        return {
            "column_schema": inference.model_dump(mode="json"),
            "profile": profile.model_dump(mode="json"),
        }

    def _finish(
        self,
        dataset_id: uuid.UUID,
        *,
        started: float,
        results: dict[str, Any] | None = None,
        fingerprint: str | None = None,
        error: str | None = None,
    ) -> None:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        for attempt in range(1, _WRITE_ATTEMPTS + 1):
            try:
                with self._session_factory() as session, session.begin():
                    dataset = session.get(Dataset, dataset_id, with_for_update=True)
                    if dataset is None:
                        logger.info("Dataset %s was deleted during processing", dataset_id)
                        return
                    if dataset.status != DatasetStatus.PROCESSING:
                        return
                    dataset.processing_ms = elapsed_ms
                    dataset.processed_at = datetime.now(UTC)
                    if results is not None:
                        dataset.column_schema = results["column_schema"]
                        dataset.profile = results["profile"]
                        dataset.profile_fingerprint = fingerprint
                        dataset.status = DatasetStatus.READY
                        dataset.error_message = None
                    else:
                        dataset.status = DatasetStatus.FAILED
                        dataset.error_message = error
                logger.info(
                    "Dataset %s processed (%s) in %d ms",
                    dataset_id,
                    "ready" if results is not None else "failed",
                    elapsed_ms,
                )
                return
            except OperationalError:
                logger.warning(
                    "Database unavailable while saving dataset %s (attempt %d/%d)",
                    dataset_id,
                    attempt,
                    _WRITE_ATTEMPTS,
                )
                if attempt < _WRITE_ATTEMPTS:
                    time.sleep(_WRITE_RETRY_SECONDS * attempt)
        logger.error("Giving up saving results for %s; it will be re-queued on restart", dataset_id)
