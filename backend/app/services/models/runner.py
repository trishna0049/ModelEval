"""Background training jobs.

Runs are trained on a bounded thread pool (``model_training_workers``). Each job reads
the immutable dataset file, trains and evaluates via ``training.train_and_evaluate``,
writes the artifact to disk and then records results. Jobs left queued or running by a
restart are re-queued at startup; training is deterministic for a given seed, so a
re-run produces the same model.
"""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, undefer

from app.core.config import Settings
from app.core.exceptions import UnprocessableError
from app.models.dataset import Dataset, DatasetStatus
from app.models.model_registry import RunStatus, TrainingRun
from app.schemas.dataset import SchemaInference
from app.services.datasets.storage import DatasetStorage
from app.services.datasets.validation import CsvDialect
from app.services.models.artifacts import ModelArtifactStore
from app.services.models.catalog import get_algorithm, validate_hyperparameters
from app.services.models.training import (
    TrainingConfig,
    TrainingError,
    load_frame,
    train_and_evaluate,
)

logger = logging.getLogger(__name__)


def build_config(
    *,
    schema: SchemaInference,
    settings: Settings,
    task_type: str,
    algorithm_id: str,
    hyperparameters: dict[str, Any],
    target_column: str,
    feature_columns: list[str],
    split: dict[str, Any],
    class_weighting: str,
    positive_class: str | None,
    random_seed: int,
) -> TrainingConfig:
    """Validate a training request against the dataset schema and build its config.

    Raises ``UnprocessableError`` with a user-facing message; used both when a run is
    requested (to reject bad requests early) and when the job starts.
    """
    algorithm = get_algorithm(algorithm_id, task_type)
    params = validate_hyperparameters(algorithm, hyperparameters)
    columns = {column.name: column for column in schema.columns}

    requested = [target_column, *feature_columns]
    if split.get("time_column"):
        requested.append(split["time_column"])
    unknown = sorted({name for name in requested if name not in columns})
    if unknown:
        raise UnprocessableError(
            f"Unknown column(s): {', '.join(unknown)}.",
            code="unknown_columns",
            details={"unknown_columns": unknown},
        )
    if target_column in feature_columns:
        raise UnprocessableError(
            "The target column cannot also be a feature.", code="target_in_features"
        )
    empty = [name for name in requested if columns[name].kind == "empty"]
    if empty:
        raise UnprocessableError(
            f"Column(s) {', '.join(empty)} contain no values.", code="empty_columns"
        )

    target = columns[target_column]
    if task_type == "classification":
        if not 2 <= target.unique_count <= settings.model_max_classes:
            raise UnprocessableError(
                f"'{target_column}' has {target.unique_count:,} distinct values; classification "
                f"supports 2 to {settings.model_max_classes}. Use regression for continuous "
                "targets.",
                code="target_incompatible",
            )
    elif target.data_type not in ("integer", "float"):
        raise UnprocessableError(
            f"Regression needs a numeric target; '{target_column}' is {target.data_type}.",
            code="target_incompatible",
        )
    if class_weighting != "none" and not algorithm.supports_class_weighting:
        raise UnprocessableError(
            f"{algorithm.name} does not support class weighting.", code="invalid_class_weighting"
        )

    time_column = split.get("time_column")
    return TrainingConfig(
        task_type=task_type,
        algorithm=algorithm,
        hyperparameters=params,
        target_column=target_column,
        numeric_features=[n for n in feature_columns if columns[n].kind == "numerical"],
        categorical_features=[n for n in feature_columns if columns[n].kind != "numerical"],
        split_strategy=split.get("strategy", "random"),
        train_fraction=float(split["train_fraction"]),
        validation_fraction=float(split["validation_fraction"]),
        test_fraction=float(split["test_fraction"]),
        stratify=bool(split.get("stratify", True)),
        time_column=time_column,
        time_is_numeric=bool(time_column) and columns[time_column].kind == "numerical",
        class_weighting=class_weighting,
        positive_class=positive_class,
        random_seed=random_seed,
        n_jobs=settings.model_training_n_jobs,
        max_classes=settings.model_max_classes,
        onehot_max_categories=settings.model_onehot_max_categories,
        identifier_columns=tuple(schema.identifier_columns),
    )


class ModelTrainer:
    def __init__(
        self,
        settings: Settings,
        dataset_storage: DatasetStorage,
        artifacts: ModelArtifactStore,
        session_factory: Callable[[], Session],
    ) -> None:
        self._settings = settings
        self._datasets = dataset_storage
        self._artifacts = artifacts
        self._session_factory = session_factory
        self._executor = ThreadPoolExecutor(
            max_workers=settings.model_training_workers, thread_name_prefix="model-trainer"
        )
        self._queued: set[uuid.UUID] = set()
        self._lock = threading.Lock()

    def submit(self, run_id: uuid.UUID) -> None:
        with self._lock:
            if run_id in self._queued:
                return
            self._queued.add(run_id)
        self._executor.submit(self._run, run_id)

    def recover(self) -> None:
        self._executor.submit(self._recover)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # -- jobs ----------------------------------------------------------------

    def _recover(self) -> None:
        try:
            with self._session_factory() as session, session.begin():
                ids = session.scalars(
                    select(TrainingRun.id).where(
                        TrainingRun.status.in_([RunStatus.QUEUED, RunStatus.RUNNING])
                    )
                ).all()
                if ids:
                    session.execute(
                        update(TrainingRun)
                        .where(TrainingRun.id.in_(ids))
                        .values(status=RunStatus.QUEUED, progress_stage=None)
                    )
        except SQLAlchemyError as exc:
            logger.warning("Could not check for interrupted training runs: %s", type(exc).__name__)
            return
        for run_id in ids:
            logger.info("Re-queuing interrupted training run %s", run_id)
            self.submit(run_id)

    def _run(self, run_id: uuid.UUID) -> None:
        try:
            self.process(run_id)
        except Exception:
            logger.exception("Training job crashed for %s", run_id)
        finally:
            with self._lock:
                self._queued.discard(run_id)

    def _set_stage(self, run_id: uuid.UUID, stage: str) -> None:
        try:
            with self._session_factory() as session, session.begin():
                session.execute(
                    update(TrainingRun)
                    .where(TrainingRun.id == run_id, TrainingRun.status == RunStatus.RUNNING)
                    .values(progress_stage=stage)
                )
        except SQLAlchemyError:
            logger.warning("Could not update progress for run %s", run_id)

    def process(self, run_id: uuid.UUID) -> None:
        started = time.perf_counter()
        with self._session_factory() as session, session.begin():
            run = session.get(TrainingRun, run_id, with_for_update=True)
            if run is None or run.status not in (RunStatus.QUEUED, RunStatus.RUNNING):
                return
            run.status = RunStatus.RUNNING
            run.progress_stage = "loading_data"
            run.started_at = datetime.now(UTC)
            run.error_message = None
            job = {
                "dataset_id": run.dataset_id,
                "task_type": run.task_type,
                "algorithm": run.algorithm,
                "hyperparameters": dict(run.hyperparameters),
                "target_column": run.target_column,
                "feature_columns": list(run.feature_columns),
                "split": dict(run.split_config),
                "class_weighting": run.class_weighting,
                "positive_class": run.positive_class,
                "random_seed": run.random_seed,
            }
            dataset = (
                session.get(
                    Dataset,
                    run.dataset_id,
                    options=[undefer(Dataset.columns), undefer(Dataset.column_schema)],
                )
                if run.dataset_id
                else None
            )
            if dataset is None or dataset.status != DatasetStatus.READY or not dataset.column_schema:
                dataset_info = None
            else:
                dataset_info = {
                    "key": dataset.storage_key,
                    "dialect": CsvDialect(dataset.encoding, dataset.delimiter, dataset.quotechar),
                    "columns": list(dataset.columns),
                    "schema": SchemaInference.model_validate(dataset.column_schema),
                }

        if dataset_info is None:
            self._fail(run_id, "The dataset is no longer available for training.", started)
            return

        try:
            config = build_config(
                schema=dataset_info["schema"],
                settings=self._settings,
                task_type=job["task_type"],
                algorithm_id=job["algorithm"],
                hyperparameters=job["hyperparameters"],
                target_column=job["target_column"],
                feature_columns=job["feature_columns"],
                split=job["split"],
                class_weighting=job["class_weighting"],
                positive_class=job["positive_class"],
                random_seed=job["random_seed"],
            )
            frame = load_frame(
                self._datasets.path_for_key(dataset_info["key"]),
                dataset_info["dialect"],
                dataset_info["columns"],
                config,
                self._settings.model_training_max_rows,
            )
            result = train_and_evaluate(frame, config, lambda stage: self._set_stage(run_id, stage))
            truncated = len(frame) >= self._settings.model_training_max_rows
            if truncated:
                result.warnings.append(
                    f"Only the first {self._settings.model_training_max_rows:,} rows were used "
                    "(training row limit)."
                )
            self._set_stage(run_id, "saving_artifact")
            artifact = self._artifacts.save(
                run_id,
                {
                    "pipeline": result.pipeline,
                    "task_type": config.task_type,
                    "target_column": config.target_column,
                    "feature_columns": config.feature_columns,
                    "label_classes": result.label_classes,
                    "positive_class": result.positive_class,
                    "random_seed": config.random_seed,
                    "run_id": str(run_id),
                    "environment": result.environment,
                },
            )
        except (TrainingError, UnprocessableError) as exc:
            message = exc.message if isinstance(exc, UnprocessableError) else str(exc)
            self._fail(run_id, message, started)
            return
        except MemoryError:
            self._fail(run_id, "Not enough memory to train on this dataset.", started)
            return
        except Exception:
            logger.exception("Training failed for run %s", run_id)
            self._fail(run_id, "Training failed unexpectedly. See server logs for details.", started)
            return

        try:
            with self._session_factory() as session, session.begin():
                run = session.get(TrainingRun, run_id, with_for_update=True)
                if run is None:
                    logger.info("Run %s was deleted during training", run_id)
                    self._artifacts.delete(run_id)
                    return
                run.status = RunStatus.COMPLETED
                run.progress_stage = None
                run.completed_at = datetime.now(UTC)
                run.training_ms = int((time.perf_counter() - started) * 1000)
                run.split_sizes = result.split_sizes
                run.metrics = result.metrics
                run.details = result.details
                run.warnings = result.warnings
                run.positive_class = result.positive_class
                run.environment = result.environment
                run.artifact_key = artifact.key
                run.artifact_size_bytes = artifact.size_bytes
                run.artifact_sha256 = artifact.sha256
        except SQLAlchemyError:
            # Leave the run queued/running so it is retried on restart; the artifact is
            # rewritten then.
            logger.exception("Could not save results for run %s", run_id)
            return
        logger.info("Training run %s completed", run_id)

    def _fail(self, run_id: uuid.UUID, message: str, started: float) -> None:
        self._artifacts.delete(run_id)
        try:
            with self._session_factory() as session, session.begin():
                run = session.get(TrainingRun, run_id, with_for_update=True)
                if run is None:
                    return
                run.status = RunStatus.FAILED
                run.progress_stage = None
                run.error_message = message
                run.completed_at = datetime.now(UTC)
                run.training_ms = int((time.perf_counter() - started) * 1000)
        except SQLAlchemyError:
            logger.exception("Could not record failure for run %s", run_id)
        logger.info("Training run %s failed: %s", run_id, message)
