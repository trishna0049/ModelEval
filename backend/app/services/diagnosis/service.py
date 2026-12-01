"""Diagnosis runs: creation, queries and on-demand row explanations."""

import math
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session, undefer

from app.core.exceptions import ConflictError, NotFoundError, UnprocessableError
from app.models.dataset import Dataset
from app.models.diagnosis import DiagnosisRun
from app.models.model_registry import TrainingRun
from app.schemas.dataset import SchemaInference
from app.schemas.diagnosis import DiagnosisConfig, DiagnosisRequest, DiagnosisRunDetail, DiagnosisRunPage, DiagnosisRunSummary, ExplainRowRequest
from app.services.datasets.preview import read_rows
from app.services.datasets.storage import DatasetStorage
from app.services.datasets.validation import CsvDialect
from app.services.diagnosis.explain import PipelineExplainer, local_explanation
from app.services.diagnosis.runner import DiagnosisRunner
from app.services.models.artifacts import ModelArtifactStore
from app.services.monitoring import service as monitoring_service
from app.services.monitoring.data import load_columns
from app.services.monitoring.predictions import model_inputs, pipeline_input_types
from app.services.monitoring.runner import MonitoringError, load_model
from app.services.monitoring.schema import validate_schema


def default_config(session: Session) -> DiagnosisConfig:
    return DiagnosisConfig(drift=monitoring_service.get_config(session).config)


def create_run(session: Session, request: DiagnosisRequest, runner: DiagnosisRunner) -> DiagnosisRun:
    config = request.config or default_config(session)
    resolved = monitoring_service._resolve(session, request)
    run: TrainingRun = resolved["run"]
    ref: Dataset = resolved["reference"]
    prod: Dataset = resolved["production"]
    report = validate_schema(model_features=list(run.feature_columns), target_column=run.target_column,
                             reference=SchemaInference.model_validate(ref.column_schema),
                             production=SchemaInference.model_validate(prod.column_schema),
                             reference_rows=ref.row_count, production_rows=prod.row_count, config=config.drift)  # fmt: skip
    if report.status == "incompatible" or not report.predictions_possible:
        raise UnprocessableError("Diagnosis needs every model input in both datasets: " + "; ".join(report.issues[:5]),
                                 code="schema_incompatible", details={"schema": report.model_dump()})  # fmt: skip
    model, version = resolved["model"], resolved["version"]
    diagnosis = DiagnosisRun(
        id=uuid.uuid4(), name=(request.name or f"{model.name} v{version.version} · {prod.name}").strip()[:255], status="queued",
        registered_model_id=model.id, model_name=model.name, model_version=version.version, model_version_id=version.id,
        training_run_id=run.id, reference_dataset_id=ref.id, reference_dataset_name=ref.name, reference_dataset_sha256=ref.sha256,
        production_dataset_id=prod.id, production_dataset_name=prod.name, production_dataset_sha256=prod.sha256,
        config=config.model_dump(mode="json"), schema_report=report.model_dump(), created_at=datetime.now(UTC),
    )  # fmt: skip
    session.add(diagnosis)
    session.commit()
    runner.submit(diagnosis.id)
    return diagnosis


def to_summary(run: DiagnosisRun) -> DiagnosisRunSummary:
    summary = None
    if run.summary:
        summary = {k: run.summary.get(k) for k in ("issues", "by_severity", "by_category", "top_issues", "data_drift",
                                                    "prediction_drift", "performance", "labels_available", "top_features",
                                                    "output_space", "features_analysed")}  # fmt: skip
    return DiagnosisRunSummary(
        id=run.id, name=run.name, status=run.status, progress_stage=run.progress_stage, error_message=run.error_message,  # type: ignore[arg-type]
        registered_model_id=run.registered_model_id, model_name=run.model_name, model_version=run.model_version,
        reference_dataset_id=run.reference_dataset_id, reference_dataset_name=run.reference_dataset_name,
        production_dataset_id=run.production_dataset_id, production_dataset_name=run.production_dataset_name,
        created_at=run.created_at, completed_at=run.completed_at, duration_ms=run.duration_ms, summary=summary,
    )  # fmt: skip


def get_run(session: Session, run_id: uuid.UUID, *deferred: Any) -> DiagnosisRun:
    run = session.get(DiagnosisRun, run_id, options=[undefer(c) for c in deferred])
    if run is None:
        raise NotFoundError("Diagnosis run not found.", code="diagnosis_not_found")
    return run


def _completed(run: DiagnosisRun) -> None:
    if run.status != "completed":
        raise ConflictError(run.error_message if run.status == "failed" else "The diagnosis has not completed.",
                            code="diagnosis_not_completed")  # fmt: skip


def detail(session: Session, run_id: uuid.UUID) -> DiagnosisRunDetail:
    run = get_run(session, run_id)
    base = to_summary(run).model_dump()
    base["summary"] = run.summary
    return DiagnosisRunDetail(**base, reference_dataset_sha256=run.reference_dataset_sha256,
                              production_dataset_sha256=run.production_dataset_sha256, training_run_id=run.training_run_id,
                              config=run.config, schema_report=run.schema_report, issues=run.issues, started_at=run.started_at)  # fmt: skip


def section(session: Session, run_id: uuid.UUID, name: str) -> dict[str, Any]:
    column = {"explanations": DiagnosisRun.explanations, "analysis": DiagnosisRun.analysis}[name]
    run = get_run(session, run_id, column)
    _completed(run)
    return getattr(run, name) or {}


def feature(session: Session, run_id: uuid.UUID, name: str) -> dict[str, Any]:
    run = get_run(session, run_id, DiagnosisRun.feature_reports)
    _completed(run)
    report = (run.feature_reports or {}).get(name)
    if report is None or name == "__model_features__":
        raise NotFoundError(f"Feature '{name}' was not analysed in this diagnosis.", code="feature_not_found")
    report = dict(report)
    report["issue_details"] = [i for i in run.issues or [] if i["id"] in report.get("issues", [])]
    return report


def list_runs(session: Session, *, page: int, page_size: int, model_id: uuid.UUID | None, version: int | None) -> DiagnosisRunPage:
    filters = []
    if model_id:
        filters.append(DiagnosisRun.registered_model_id == model_id)
    if version:
        filters.append(DiagnosisRun.model_version == version)
    total = session.scalar(select(func.count()).select_from(DiagnosisRun).where(*filters)) or 0
    runs = session.scalars(select(DiagnosisRun).where(*filters).order_by(DiagnosisRun.created_at.desc(), DiagnosisRun.id)
                           .offset((page - 1) * page_size).limit(page_size)).all()  # fmt: skip
    return DiagnosisRunPage(items=[to_summary(r) for r in runs], total=total, page=page, page_size=page_size,
                            pages=math.ceil(total / page_size) if total else 0)  # fmt: skip


def _parse_row(raw: list[str | None], names: list[str], numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    values = dict(zip(names, raw, strict=True))
    data: dict[str, Any] = {}
    for column in numeric:
        try:
            data[column] = [float(values[column])] if values.get(column) is not None else [np.nan]
        except ValueError:
            data[column] = [np.nan]
    for column in categorical:
        data[column] = [values[column] if values.get(column) is not None else np.nan]
    frame = pd.DataFrame(data)
    for column in categorical:
        frame[column] = frame[column].astype(object)
    return frame


def explain_row(session: Session, run_id: uuid.UUID, request: ExplainRowRequest, storage: DatasetStorage,
                artifacts: ModelArtifactStore) -> dict[str, Any]:  # fmt: skip
    """SHAP explanation of one dataset row, read directly from the stored file."""
    run = get_run(session, run_id)
    _completed(run)
    dataset_id = run.production_dataset_id if request.dataset == "production" else run.reference_dataset_id
    dataset = session.get(Dataset, dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.row_offsets),
                                                          undefer(Dataset.column_schema)]) if dataset_id else None  # fmt: skip
    training = session.get(TrainingRun, run.training_run_id) if run.training_run_id else None
    reference = session.get(Dataset, run.reference_dataset_id, options=[undefer(Dataset.columns)]) if run.reference_dataset_id else None
    if dataset is None or training is None or reference is None:
        raise ConflictError("The model or datasets of this diagnosis are no longer available.", code="inputs_missing")
    if request.row >= dataset.row_count:
        raise UnprocessableError(f"Row {request.row} does not exist; the dataset has {dataset.row_count:,} rows.", code="row_out_of_range")
    try:
        payload = load_model(artifacts, training)
    except MonitoringError as exc:
        raise ConflictError(str(exc), code="model_not_ready") from None
    pipeline = payload["pipeline"]
    numeric, categorical = pipeline_input_types(pipeline)
    rows = read_rows(storage.path_for_key(dataset.storage_key), CsvDialect(dataset.encoding, dataset.delimiter, dataset.quotechar),
                     row_offsets=dataset.row_offsets, interval=dataset.row_index_interval, offset=request.row, limit=1,
                     column_start=0, column_end=dataset.column_count, max_cell_chars=10**6)  # fmt: skip
    X = _parse_row(rows[0], list(dataset.columns), numeric, categorical)
    # Background for linear models: a seeded reference sample (same construction as the run).
    background = pd.DataFrame()
    if hasattr(pipeline.named_steps["model"], "coef_"):
        ref_frame, _ = load_columns(storage.path_for_key(reference.storage_key),
                                    CsvDialect(reference.encoding, reference.delimiter, reference.quotechar),
                                    list(reference.columns), [*numeric, *categorical], set(categorical),
                                    row_count=reference.row_count, max_rows=2000, seed=3)  # fmt: skip
        background = model_inputs(ref_frame, numeric, categorical).sample(n=min(200, len(ref_frame)), random_state=3)
    explainer = PipelineExplainer(pipeline, task_type=training.task_type, label_classes=payload.get("label_classes"),
                                  positive_class=payload.get("positive_class"), background=background,
                                  feature_columns=[*numeric, *categorical])  # fmt: skip
    explanation = explainer.explain(X)
    output = float(explainer.model_output(X, explanation)[0])
    result = local_explanation(explanation, 0, X, output, top=25)
    result.update(dataset=request.dataset, row=request.row, dataset_name=dataset.name)
    if training.task_type == "classification":
        proba = pipeline.predict_proba(X)[0]
        result["predicted_class"] = payload["label_classes"][int(np.argmax(proba))]
        result["probabilities"] = {c: round(float(p), 6) for c, p in zip(payload["label_classes"], proba, strict=True)}
    else:
        result["prediction"] = float(pipeline.predict(X)[0])
    target = training.target_column
    if target in dataset.columns:
        result["actual"] = rows[0][list(dataset.columns).index(target)]
    return result


def overview(session: Session) -> dict[str, Any]:
    counts = session.execute(select(func.count(), func.count().filter(DiagnosisRun.status == "completed"),
                                    func.count().filter(DiagnosisRun.status.in_(["queued", "running"])),
                                    func.count().filter(DiagnosisRun.status == "failed"))).one()  # fmt: skip
    latest = session.scalars(select(DiagnosisRun).order_by(DiagnosisRun.created_at.desc()).limit(1)).first()
    return {"total_runs": counts[0], "completed_runs": counts[1], "active_runs": counts[2], "failed_runs": counts[3],
            "latest": to_summary(latest).model_dump(mode="json") if latest else None}  # fmt: skip
