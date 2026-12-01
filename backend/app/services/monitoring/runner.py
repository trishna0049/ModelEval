"""Background monitoring jobs (bounded thread pool, restart recovery).

A job loads the model version's verified artifact and both datasets, then runs, in
order: schema validation -> feature drift -> prediction drift -> performance (if
labels) -> sequential detection (if enabled) -> report. Results are written once, when
the job completes; a run is never modified afterwards.
"""

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, undefer

from app.core.config import Settings
from app.models.dataset import Dataset, DatasetStatus
from app.models.model_registry import RunStatus, TrainingRun
from app.models.monitoring import MonitoringRun
from app.schemas.dataset import SchemaInference
from app.schemas.monitoring import DriftConfig
from app.services.datasets.storage import DatasetStorage
from app.services.datasets.validation import CsvDialect
from app.services.models.artifacts import ArtifactError, ModelArtifactStore
from app.services.monitoring import severity as sev
from app.services.monitoring.data import load_columns
from app.services.monitoring.drift import FeatureSpec, analyze_features
from app.services.monitoring.performance import evaluate
from app.services.monitoring.predictions import (
    model_inputs,
    pipeline_input_types,
    predict,
    prediction_drift,
)
from app.services.monitoring.report import build_report, order_production, sequential_analysis
from app.services.monitoring.schema import validate_schema

logger = logging.getLogger(__name__)


class MonitoringError(Exception):
    """Monitoring cannot proceed; the message is safe to show to users."""


def dataset_info(dataset: Dataset) -> dict[str, Any]:
    return {
        "key": dataset.storage_key,
        "dialect": CsvDialect(dataset.encoding, dataset.delimiter, dataset.quotechar),
        "columns": list(dataset.columns),
        "rows": dataset.row_count,
        "schema": SchemaInference.model_validate(dataset.column_schema),
    }


def load_model(artifacts: ModelArtifactStore, run: TrainingRun) -> dict[str, Any]:
    if run.status != RunStatus.COMPLETED or not run.artifact_key or not run.artifact_sha256:
        raise MonitoringError("The model version has no completed training artifact.")
    try:
        # load() verifies the SHA-256 recorded at training time before unpickling.
        return artifacts.load(run.artifact_key, run.artifact_sha256)
    except ArtifactError as exc:
        raise MonitoringError(f"The model artifact cannot be used: {exc}") from None


class MonitoringRunner:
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
            max_workers=settings.monitoring_workers, thread_name_prefix="monitoring"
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

    def _recover(self) -> None:
        try:
            with self._session_factory() as session, session.begin():
                ids = session.scalars(
                    select(MonitoringRun.id).where(MonitoringRun.status.in_(["queued", "running"]))
                ).all()
                if ids:
                    session.execute(update(MonitoringRun).where(MonitoringRun.id.in_(ids))
                                    .values(status="queued", progress_stage=None))  # fmt: skip
        except SQLAlchemyError as exc:
            logger.warning("Could not check for interrupted monitoring runs: %s", type(exc).__name__)
            return
        for run_id in ids:
            logger.info("Re-queuing interrupted monitoring run %s", run_id)
            self.submit(run_id)

    def _run(self, run_id: uuid.UUID) -> None:
        try:
            self.process(run_id)
        except Exception:
            logger.exception("Monitoring job crashed for %s", run_id)
        finally:
            with self._lock:
                self._queued.discard(run_id)

    def _stage(self, run_id: uuid.UUID, stage: str) -> None:
        try:
            with self._session_factory() as session, session.begin():
                session.execute(update(MonitoringRun)
                                .where(MonitoringRun.id == run_id, MonitoringRun.status == "running")
                                .values(progress_stage=stage))  # fmt: skip
        except SQLAlchemyError:
            logger.warning("Could not update progress for monitoring run %s", run_id)

    def process(self, run_id: uuid.UUID) -> None:
        started = time.perf_counter()
        with self._session_factory() as session, session.begin():
            run = session.get(MonitoringRun, run_id, with_for_update=True)
            if run is None or run.status not in ("queued", "running"):
                return
            run.status, run.progress_stage, run.started_at = "running", "loading", datetime.now(UTC)
            config = DriftConfig.model_validate(run.config)
            allow_partial = run.allow_partial_schema
            training = session.get(TrainingRun, run.training_run_id) if run.training_run_id else None
            datasets = {}
            for role, dataset_id in (("reference", run.reference_dataset_id), ("production", run.production_dataset_id)):
                dataset = session.get(Dataset, dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.column_schema)]) if dataset_id else None
                if dataset is None or dataset.status != DatasetStatus.READY or not dataset.column_schema:
                    datasets[role] = None
                else:
                    datasets[role] = dataset_info(dataset)
            model_meta = None
            if training is not None:
                model_meta = {
                    "task_type": training.task_type,
                    "target_column": training.target_column,
                    "feature_columns": list(training.feature_columns),
                    "test_metrics": dict((training.metrics or {}).get("test") or {}),
                    "artifact_key": training.artifact_key,
                }
                try:
                    payload = load_model(self._artifacts, training)
                except MonitoringError as exc:
                    payload, model_meta["error"] = None, str(exc)
            else:
                payload = None
            model_summary = {"name": run.model_name, "version": run.model_version}

        try:
            if model_meta is None:
                raise MonitoringError("The model version or its training run no longer exists.")
            if payload is None:
                raise MonitoringError(model_meta.get("error", "The model artifact could not be loaded."))
            if datasets["reference"] is None or datasets["production"] is None:
                raise MonitoringError("The reference or production dataset is no longer available.")
            results = self._analyse(run_id, config, allow_partial, model_meta, payload, datasets, model_summary)
        except MonitoringError as exc:
            self._finish(run_id, started, error=str(exc))
            return
        except MemoryError:
            self._finish(run_id, started, error="Not enough memory; lower MONITORING_MAX_ROWS.")
            return
        except Exception:
            logger.exception("Monitoring failed for run %s", run_id)
            self._finish(run_id, started, error="Monitoring failed unexpectedly. See server logs for details.")
            return
        self._finish(run_id, started, results=results)

    def _analyse(self, run_id, config, allow_partial, model, payload, datasets, model_summary):  # type: ignore[no-untyped-def]
        ref_info, prod_info = datasets["reference"], datasets["production"]
        schema = validate_schema(
            model_features=model["feature_columns"], target_column=model["target_column"],
            reference=ref_info["schema"], production=prod_info["schema"],
            reference_rows=ref_info["rows"], production_rows=prod_info["rows"], config=config,
        )  # fmt: skip
        if schema.status == "incompatible" and not allow_partial:
            raise MonitoringError("Schemas are incompatible: " + "; ".join(schema.issues[:5]))
        pipeline = payload["pipeline"]
        task = model["task_type"]
        numeric_in, categorical_in = pipeline_input_types(pipeline)
        ref_kinds = {c.name: c for c in ref_info["schema"].columns}
        prod_kinds = {c.name: c for c in prod_info["schema"].columns}
        analyse = schema.features_to_analyse
        text = {n for n in analyse if ref_kinds[n].kind != "numerical"} | set(categorical_in)
        target = model["target_column"]
        if task == "classification":
            text.add(target)
        order_column = config.sequential.order_column if config.sequential.enabled else None
        order_numeric = bool(order_column) and prod_kinds.get(order_column) is not None and prod_kinds[order_column].kind == "numerical"
        if order_column and not order_numeric:
            text.add(order_column)
        model_columns = [*numeric_in, *categorical_in] if schema.predictions_possible else []
        ref_cols = [*analyse, *model_columns]
        prod_cols = [*ref_cols, *([target] if schema.labels_available else []), *([order_column] if order_column else [])]

        limit = self._settings.monitoring_max_rows
        reference, ref_sampled = load_columns(self._datasets.path_for_key(ref_info["key"]), ref_info["dialect"],
                                              ref_info["columns"], ref_cols, text, row_count=ref_info["rows"],
                                              max_rows=limit, seed=config.random_seed)  # fmt: skip
        production, prod_sampled = load_columns(self._datasets.path_for_key(prod_info["key"]), prod_info["dialect"],
                                                prod_info["columns"], prod_cols, text, row_count=prod_info["rows"],
                                                max_rows=limit, seed=config.random_seed + 1)  # fmt: skip
        order_values = None
        if config.sequential.enabled:
            production, order_values = order_production(production, order_column, order_numeric)

        self._stage(run_id, "feature_drift")
        specs = [FeatureSpec(n, "numerical" if ref_kinds[n].kind == "numerical" else "categorical", ref_kinds[n].data_type)
                 for n in analyse]  # fmt: skip
        features = analyze_features(specs, reference, production, config)
        data_overall = sev.overall([f["severity"] for f in features], config.overall_drift_share)

        prediction = performance = None
        unavailable = None
        extra_streams: dict[str, tuple[np.ndarray, float, float]] = {}
        if schema.predictions_possible:
            self._stage(run_id, "prediction_drift")
            X_ref = model_inputs(reference, numeric_in, categorical_in)
            X_prod = model_inputs(production, numeric_in, categorical_in)
            ref_pred, prod_pred = predict(pipeline, X_ref, task), predict(pipeline, X_prod, task)
            prediction = prediction_drift(task_type=task, label_classes=payload.get("label_classes"),
                                          positive_class=payload.get("positive_class"), reference=ref_pred,
                                          production=prod_pred, config=config)  # fmt: skip
            if task == "classification" and payload.get("positive_class") in (payload.get("label_classes") or []):
                index = payload["label_classes"].index(payload["positive_class"])
                ref_scores = ref_pred["proba"][:, index]
                extra_streams["predicted_probability"] = (prod_pred["proba"][:, index], float(ref_scores.mean()), float(ref_scores.std()))
            elif task == "regression":
                extra_streams["predicted_value"] = (prod_pred["values"], float(ref_pred["values"].mean()), float(ref_pred["values"].std()))
            if schema.labels_available:
                self._stage(run_id, "performance")
                performance = evaluate(task_type=task, pipeline=pipeline, X=X_prod, labels=production[target],
                                       label_classes=payload.get("label_classes"), positive_class=payload.get("positive_class"),
                                       reference_metrics=model["test_metrics"], config=config.performance,
                                       seed=config.random_seed)  # fmt: skip
                error_stream = self._error_stream(task, payload, production[target], prod_pred, model["test_metrics"])
                if error_stream is not None:
                    extra_streams["prediction_error"] = error_stream
        else:
            unavailable = "Predictions need every model input in the production data; " + (
                ", ".join(schema.missing_features + schema.type_mismatches) or "inputs"
            ) + " missing or incompatible."

        sequential = None
        if config.sequential.enabled:
            self._stage(run_id, "sequential")
            numeric_features = [s.name for s in specs if s.kind == "numerical"]
            sequential = sequential_analysis(production=production, order_values=order_values,
                                             numeric_features=numeric_features, reference=reference,
                                             extra_streams=extra_streams, config=config)  # fmt: skip

        self._stage(run_id, "report")
        summary = build_report(model=model_summary, schema=schema.model_dump(), features=features,
                               data_overall=data_overall, prediction=prediction,
                               prediction_unavailable_reason=unavailable, performance=performance,
                               sequential=sequential, config=config)  # fmt: skip
        summary["sampling"] = {
            "reference_rows_used": len(reference), "production_rows_used": len(production),
            "reference_sampled": ref_sampled, "production_sampled": prod_sampled, "max_rows": limit,
        }  # fmt: skip
        return {"schema_report": schema.model_dump(), "feature_results": features, "prediction_drift": prediction,
                "performance": performance, "sequential": sequential, "summary": summary}  # fmt: skip

    @staticmethod
    def _error_stream(task, payload, labels, predictions, test_metrics):  # type: ignore[no-untyped-def]
        """Per-row error for concept-drift evidence, standardised by the test-set error."""
        if task == "classification":
            classes = payload.get("label_classes") or []
            mapping = {c: i for i, c in enumerate(classes)}
            encoded = labels.map(lambda v: mapping.get(str(v)) if v == v else None).to_numpy(dtype=float)
            errors = np.where(np.isnan(encoded), np.nan, (encoded != predictions["classes"]).astype(float))
            accuracy = test_metrics.get("accuracy")
            if accuracy is None:
                return None
            rate = 1 - accuracy
            return errors, rate, max(float(np.sqrt(rate * (1 - rate))), 0.01)
        actual = labels.to_numpy(dtype=float)
        errors = np.abs(actual - predictions["values"])
        mae, rmse = test_metrics.get("mae"), test_metrics.get("rmse")
        if mae is None or not rmse:
            return None
        return errors, float(mae), float(rmse)

    def _finish(self, run_id: uuid.UUID, started: float, *, results: dict[str, Any] | None = None,
                error: str | None = None) -> None:  # fmt: skip
        try:
            with self._session_factory() as session, session.begin():
                run = session.get(MonitoringRun, run_id, with_for_update=True)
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
            logger.exception("Could not save monitoring run %s; it will be re-queued on restart", run_id)
            return
        logger.info("Monitoring run %s %s", run_id, "failed: " + error if error else "completed")
