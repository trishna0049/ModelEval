"""Background diagnosis jobs (bounded thread pool, restart recovery)."""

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
from app.models.dataset import Dataset, DatasetStatus
from app.models.diagnosis import DiagnosisRun
from app.models.model_registry import TrainingRun
from app.schemas.diagnosis import DiagnosisConfig
from app.services.datasets.storage import DatasetStorage
from app.services.diagnosis.engine import diagnose
from app.services.models.artifacts import ModelArtifactStore
from app.services.monitoring.data import load_columns
from app.services.monitoring.predictions import pipeline_input_types
from app.services.monitoring.runner import MonitoringError, dataset_info, load_model
from app.services.monitoring.schema import validate_schema

logger = logging.getLogger(__name__)


class DiagnosisRunner:
    def __init__(self, settings: Settings, storage: DatasetStorage, artifacts: ModelArtifactStore,
                 session_factory: Callable[[], Session]) -> None:  # fmt: skip
        self._settings = settings
        self._storage = storage
        self._artifacts = artifacts
        self._session_factory = session_factory
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diagnosis")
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

    def _recover(self) -> None:
        try:
            with self._session_factory() as session, session.begin():
                ids = session.scalars(select(DiagnosisRun.id).where(DiagnosisRun.status.in_(["queued", "running"]))).all()
                if ids:
                    session.execute(update(DiagnosisRun).where(DiagnosisRun.id.in_(ids)).values(status="queued", progress_stage=None))
        except SQLAlchemyError as exc:
            logger.warning("Could not check for interrupted diagnosis runs: %s", type(exc).__name__)
            return
        for run_id in ids:
            self.submit(run_id)

    def _run(self, run_id: uuid.UUID) -> None:
        try:
            self.process(run_id)
        except Exception:
            logger.exception("Diagnosis job crashed for %s", run_id)
        finally:
            with self._lock:
                self._queued.discard(run_id)

    def _stage(self, run_id: uuid.UUID, stage: str) -> None:
        try:
            with self._session_factory() as session, session.begin():
                session.execute(update(DiagnosisRun).where(DiagnosisRun.id == run_id, DiagnosisRun.status == "running")
                                .values(progress_stage=stage))  # fmt: skip
        except SQLAlchemyError:
            logger.warning("Could not update progress for diagnosis run %s", run_id)

    def process(self, run_id: uuid.UUID) -> None:
        started = time.perf_counter()
        with self._session_factory() as session, session.begin():
            run = session.get(DiagnosisRun, run_id, with_for_update=True)
            if run is None or run.status not in ("queued", "running"):
                return
            run.status, run.progress_stage, run.started_at = "running", "loading", datetime.now(UTC)
            config = DiagnosisConfig.model_validate(run.config)
            training = session.get(TrainingRun, run.training_run_id) if run.training_run_id else None
            infos = {}
            for role, dataset_id in (("reference", run.reference_dataset_id), ("production", run.production_dataset_id)):
                dataset = session.get(Dataset, dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.column_schema)]) if dataset_id else None
                infos[role] = dataset_info(dataset) if dataset and dataset.status == DatasetStatus.READY and dataset.column_schema else None
            meta = None
            payload = None
            error = None
            if training is not None:
                meta = {"task": training.task_type, "target": training.target_column, "features": list(training.feature_columns),
                        "test": dict((training.metrics or {}).get("test") or {})}  # fmt: skip
                try:
                    payload = load_model(self._artifacts, training)
                except MonitoringError as exc:
                    error = str(exc)
        try:
            if meta is None:
                raise MonitoringError("The model version or its training run no longer exists.")
            if payload is None:
                raise MonitoringError(error or "The model artifact could not be loaded.")
            if infos["reference"] is None or infos["production"] is None:
                raise MonitoringError("The reference or production dataset is no longer available.")
            results = self._analyse(run_id, config, meta, payload, infos)
        except MonitoringError as exc:
            self._finish(run_id, started, error=str(exc))
            return
        except MemoryError:
            self._finish(run_id, started, error="Not enough memory; lower MONITORING_MAX_ROWS or the SHAP sample size.")
            return
        except Exception:
            logger.exception("Diagnosis failed for run %s", run_id)
            self._finish(run_id, started, error="Diagnosis failed unexpectedly. See server logs for details.")
            return
        self._finish(run_id, started, results=results)

    def _analyse(self, run_id, config, meta, payload, infos):  # type: ignore[no-untyped-def]
        ref_info, prod_info = infos["reference"], infos["production"]
        schema = validate_schema(model_features=meta["features"], target_column=meta["target"], reference=ref_info["schema"],
                                 production=prod_info["schema"], reference_rows=ref_info["rows"],
                                 production_rows=prod_info["rows"], config=config.drift)  # fmt: skip
        if not schema.predictions_possible or schema.status == "incompatible":
            raise MonitoringError("The datasets are not compatible with the model: " + "; ".join(schema.issues[:5]))
        numeric_in, categorical_in = pipeline_input_types(payload["pipeline"])
        kinds = {c.name: (c.kind, c.data_type) for c in ref_info["schema"].columns}
        features = schema.features_to_analyse
        text = {f for f in features if kinds[f][0] != "numerical"} | set(categorical_in)
        if meta["task"] == "classification":
            text.add(meta["target"])
        columns = list(dict.fromkeys([*features, *numeric_in, *categorical_in]))
        limit = self._settings.monitoring_max_rows
        reference, _ = load_columns(self._storage.path_for_key(ref_info["key"]), ref_info["dialect"], ref_info["columns"],
                                    columns, text, row_count=ref_info["rows"], max_rows=limit, seed=config.random_seed)  # fmt: skip
        production, _ = load_columns(self._storage.path_for_key(prod_info["key"]), prod_info["dialect"], prod_info["columns"],
                                     [*columns, *([meta["target"]] if schema.labels_available else [])], text,
                                     row_count=prod_info["rows"], max_rows=limit, seed=config.random_seed + 1)  # fmt: skip
        results = diagnose(payload=payload, task_type=meta["task"], target_column=meta["target"], reference=reference,
                           production=production, schema=schema, kinds=kinds, test_metrics=meta["test"], config=config,
                           progress=lambda stage: self._stage(run_id, stage))  # fmt: skip
        results["summary"]["sampled"] = len(reference) < ref_info["rows"] or len(production) < prod_info["rows"]
        results["feature_reports"]["__model_features__"] = results.pop("model_features")
        return {"schema_report": schema.model_dump(), **results}

    def _finish(self, run_id: uuid.UUID, started: float, *, results: dict[str, Any] | None = None, error: str | None = None) -> None:
        try:
            with self._session_factory() as session, session.begin():
                run = session.get(DiagnosisRun, run_id, with_for_update=True)
                if run is None or run.status != "running":
                    return
                run.progress_stage = None
                run.completed_at = datetime.now(UTC)
                run.duration_ms = int((time.perf_counter() - started) * 1000)
                if results is None:
                    run.status, run.error_message = "failed", error
                else:
                    for key, value in results.items():
                        setattr(run, key, value)
                    run.status = "completed"
        except SQLAlchemyError:
            logger.exception("Could not save diagnosis run %s", run_id)
