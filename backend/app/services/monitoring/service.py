"""Monitoring runs: validation, creation, history, comparison and label submission."""

import math
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload, undefer

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, UnprocessableError
from app.models.dataset import Dataset
from app.models.model_registry import ModelVersion, RegisteredModel, RunStatus, TrainingRun
from app.models.monitoring import MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings
from app.schemas.dataset import SchemaInference
from app.schemas.monitoring import (
    DriftConfig,
    LabelSubmission,
    MonitoringOverview,
    MonitoringRequest,
    MonitoringRunDetail,
    MonitoringRunPage,
    MonitoringRunSummary,
    MonitoringTarget,
    SchemaReport,
    StoredConfig,
)
from app.services.datasets.service import require_ready
from app.services.datasets.storage import DatasetStorage
from app.services.models.artifacts import ModelArtifactStore
from app.services.monitoring.data import load_columns
from app.services.monitoring.drift import summary_row
from app.services.monitoring.performance import evaluate
from app.services.monitoring.predictions import model_inputs, pipeline_input_types
from app.services.monitoring.runner import MonitoringError, MonitoringRunner, dataset_info, load_model
from app.services.monitoring.schema import validate_schema
from app.services.monitoring.severity import rank

_MAX_COMPARE = 10


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def get_config(session: Session) -> StoredConfig:
    row = session.get(MonitoringSettings, 1)
    if row is None:
        return StoredConfig(config=DriftConfig(), source="defaults", updated_at=None)
    return StoredConfig(config=DriftConfig.model_validate(row.config), source="saved", updated_at=row.updated_at)


def save_config(session: Session, config: DriftConfig) -> StoredConfig:
    row = session.get(MonitoringSettings, 1)
    now = datetime.now(UTC)
    if row is None:
        session.add(MonitoringSettings(id=1, config=config.model_dump(mode="json"), updated_at=now))
    else:
        row.config, row.updated_at = config.model_dump(mode="json"), now
    session.commit()
    return get_config(session)


# ---------------------------------------------------------------------------
# Resolution and validation
# ---------------------------------------------------------------------------


def _resolve(session: Session, target: MonitoringTarget) -> dict[str, Any]:
    model = session.get(RegisteredModel, target.registered_model_id)
    if model is None:
        raise NotFoundError("Registered model not found.", code="model_not_found")
    version = session.scalar(
        select(ModelVersion)
        .where(ModelVersion.registered_model_id == model.id, ModelVersion.version == target.version)
        .options(selectinload(ModelVersion.training_run))
    )
    if version is None:
        raise NotFoundError(f"{model.name} has no version {target.version}.", code="version_not_found")
    run = version.training_run
    if run.status != RunStatus.COMPLETED or not run.artifact_key:
        raise ConflictError("The model version has no completed training artifact.", code="model_not_ready")
    reference_id = target.reference_dataset_id or run.dataset_id
    if reference_id is None:
        raise UnprocessableError(
            "The model's training dataset was deleted; choose a reference dataset.", code="reference_required"
        )
    loaded = {}
    for role, dataset_id in (("reference", reference_id), ("production", target.production_dataset_id)):
        dataset = session.get(Dataset, dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.column_schema)])
        if dataset is None:
            raise NotFoundError(f"The {role} dataset was not found.", code="dataset_not_found")
        require_ready(dataset)
        loaded[role] = dataset
    return {"model": model, "version": version, "run": run, **loaded}


def _schema(resolved: dict[str, Any], config: DriftConfig) -> SchemaReport:
    run: TrainingRun = resolved["run"]
    ref: Dataset = resolved["reference"]
    prod: Dataset = resolved["production"]
    report = validate_schema(
        model_features=list(run.feature_columns), target_column=run.target_column,
        reference=SchemaInference.model_validate(ref.column_schema),
        production=SchemaInference.model_validate(prod.column_schema),
        reference_rows=ref.row_count, production_rows=prod.row_count, config=config,
    )  # fmt: skip
    if config.sequential.enabled and config.sequential.order_column:
        columns = {c.name for c in SchemaInference.model_validate(prod.column_schema).columns}
        if config.sequential.order_column not in columns:
            raise UnprocessableError(
                f"The order column '{config.sequential.order_column}' is not in the production dataset.",
                code="unknown_order_column",
            )
    return report


def validate(session: Session, target: MonitoringTarget, config: DriftConfig) -> dict[str, Any]:
    resolved = _resolve(session, target)
    report = _schema(resolved, config)
    return {
        "schema": report.model_dump(),
        "reference_dataset": {"id": resolved["reference"].id, "name": resolved["reference"].name,
                              "is_training_dataset": resolved["reference"].id == resolved["run"].dataset_id},  # fmt: skip
        "production_dataset": {"id": resolved["production"].id, "name": resolved["production"].name},
        "model": {"name": resolved["model"].name, "version": resolved["version"].version,
                  "task_type": resolved["run"].task_type, "target_column": resolved["run"].target_column,
                  "feature_columns": resolved["run"].feature_columns},  # fmt: skip
    }


def create_run(session: Session, request: MonitoringRequest, runner: MonitoringRunner) -> MonitoringRun:
    config = request.config or get_config(session).config
    resolved = _resolve(session, request)
    report = _schema(resolved, config)
    if report.status == "incompatible" and not request.allow_partial_schema:
        raise UnprocessableError(
            "The datasets are not compatible with the model: " + "; ".join(report.issues[:5]),
            code="schema_incompatible",
            details={"schema": report.model_dump()},
        )
    model, version, ref, prod = resolved["model"], resolved["version"], resolved["reference"], resolved["production"]
    now = datetime.now(UTC)
    run = MonitoringRun(
        id=uuid.uuid4(),
        name=(request.name or f"{model.name} v{version.version} · {prod.name}").strip()[:255],
        status="queued",
        registered_model_id=model.id,
        model_name=model.name,
        model_version=version.version,
        model_version_id=version.id,
        training_run_id=resolved["run"].id,
        reference_dataset_id=ref.id,
        reference_dataset_name=ref.name,
        reference_dataset_sha256=ref.sha256,
        production_dataset_id=prod.id,
        production_dataset_name=prod.name,
        production_dataset_sha256=prod.sha256,
        config=config.model_dump(mode="json"),
        allow_partial_schema=request.allow_partial_schema,
        schema_report=report.model_dump(),
        created_at=now,
    )
    session.add(run)
    session.commit()
    runner.submit(run.id)
    return run


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def to_summary(run: MonitoringRun) -> MonitoringRunSummary:
    return MonitoringRunSummary(
        id=run.id, name=run.name, status=run.status, progress_stage=run.progress_stage,  # type: ignore[arg-type]
        error_message=run.error_message, registered_model_id=run.registered_model_id,
        model_name=run.model_name, model_version=run.model_version,
        reference_dataset_id=run.reference_dataset_id, reference_dataset_name=run.reference_dataset_name,
        production_dataset_id=run.production_dataset_id, production_dataset_name=run.production_dataset_name,
        created_at=run.created_at, completed_at=run.completed_at, duration_ms=run.duration_ms,
        summary=_compact_summary(run.summary),
    )  # fmt: skip


def _compact_summary(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if not summary:
        return None
    keys = ("features_analysed", "features_with_drift", "features_significant", "high_severity_features",
            "overall_severity", "overall_assessment", "schema_status")  # fmt: skip
    compact = {key: summary.get(key) for key in keys}
    for health in ("data_drift", "prediction_drift", "concept_drift", "performance"):
        compact[health] = {"status": (summary.get(health) or {}).get("status"),
                           "severity": (summary.get(health) or {}).get("severity")}  # fmt: skip
    return compact


def get_run(session: Session, run_id: uuid.UUID, *deferred: Any) -> MonitoringRun:
    run = session.get(MonitoringRun, run_id, options=[undefer(c) for c in deferred])
    if run is None:
        raise NotFoundError("Monitoring run not found.", code="monitoring_run_not_found")
    return run


def detail(session: Session, run_id: uuid.UUID) -> MonitoringRunDetail:
    run = get_run(session, run_id, MonitoringRun.prediction_drift, MonitoringRun.sequential)
    summary = to_summary(run).model_dump()
    summary["summary"] = run.summary
    return MonitoringRunDetail(
        **summary,
        training_run_id=run.training_run_id,
        reference_dataset_sha256=run.reference_dataset_sha256,
        production_dataset_sha256=run.production_dataset_sha256,
        config=run.config,
        schema_report=run.schema_report,
        prediction_drift=run.prediction_drift,
        performance=run.performance,
        sequential=run.sequential,
        label_evaluations=[
            {"id": str(e.id), "labels_dataset_id": str(e.labels_dataset_id) if e.labels_dataset_id else None,
             "labels_dataset_name": e.labels_dataset_name, "labels_dataset_sha256": e.labels_dataset_sha256,
             "label_column": e.label_column, "join_column": e.join_column, "created_at": e.created_at.isoformat(),
             "result": e.result}  # fmt: skip
            for e in run.label_evaluations
        ],
        started_at=run.started_at,
    )


def _completed(run: MonitoringRun) -> None:
    if run.status != "completed":
        raise ConflictError(
            "The monitoring run has not completed." if run.status != "failed" else (run.error_message or "The run failed."),
            code="monitoring_not_completed",
        )


def features(session: Session, run_id: uuid.UUID, *, severity: str | None, sort: str) -> dict[str, Any]:
    run = get_run(session, run_id, MonitoringRun.feature_results)
    _completed(run)
    rows = [summary_row(f) for f in run.feature_results or []]
    if severity:
        rows = [r for r in rows if r["severity"] == severity]
    if sort == "psi":
        rows.sort(key=lambda r: -(r["psi"] or -1))
    elif sort == "severity":
        rows.sort(key=lambda r: (-rank(r["severity"]), -(r["psi"] or -1)))
    return {"run_id": run.id, "features": rows, "total": len(rows)}


def feature(session: Session, run_id: uuid.UUID, name: str) -> dict[str, Any]:
    run = get_run(session, run_id, MonitoringRun.feature_results)
    _completed(run)
    for result in run.feature_results or []:
        if result["name"] == name:
            return result
    raise NotFoundError(f"Feature '{name}' was not analysed in this run.", code="feature_not_found")


def health(session: Session, run_id: uuid.UUID) -> dict[str, Any]:
    run = get_run(session, run_id)
    _completed(run)
    summary = run.summary or {}
    return {"run_id": run.id, "model": summary.get("model"), "created_at": run.created_at,
            **{key: summary.get(key) for key in ("data_drift", "prediction_drift", "concept_drift", "performance")}}  # fmt: skip


def list_runs(session: Session, *, page: int, page_size: int, model_id: uuid.UUID | None,
              version: int | None, status: str | None) -> MonitoringRunPage:  # fmt: skip
    filters = []
    if model_id:
        filters.append(MonitoringRun.registered_model_id == model_id)
    if version:
        filters.append(MonitoringRun.model_version == version)
    if status:
        filters.append(MonitoringRun.status == status)
    total = session.scalar(select(func.count()).select_from(MonitoringRun).where(*filters)) or 0
    runs = session.scalars(select(MonitoringRun).where(*filters)
                           .order_by(MonitoringRun.created_at.desc(), MonitoringRun.id)
                           .offset((page - 1) * page_size).limit(page_size)).all()  # fmt: skip
    return MonitoringRunPage(items=[to_summary(r) for r in runs], total=total, page=page, page_size=page_size,
                             pages=math.ceil(total / page_size) if total else 0)  # fmt: skip


def overview(session: Session) -> MonitoringOverview:
    counts = session.execute(select(
        func.count(),
        func.count().filter(MonitoringRun.status == "completed"),
        func.count().filter(MonitoringRun.status.in_(["queued", "running"])),
        func.count().filter(MonitoringRun.status == "failed"),
        func.count(func.distinct(MonitoringRun.model_name)),
    )).one()  # fmt: skip
    # Latest completed run per (model, version) represents the current state.
    latest_ids = select(MonitoringRun.id).where(MonitoringRun.status == "completed").distinct(
        MonitoringRun.model_name, MonitoringRun.model_version
    ).order_by(MonitoringRun.model_name, MonitoringRun.model_version, MonitoringRun.created_at.desc())
    latest_runs = session.scalars(select(MonitoringRun).where(MonitoringRun.id.in_(latest_ids))).all()
    analysed = sum((r.summary or {}).get("features_analysed") or 0 for r in latest_runs)
    drifted = sum((r.summary or {}).get("features_with_drift") or 0 for r in latest_runs)
    high = sum(len((r.summary or {}).get("high_severity_features") or []) for r in latest_runs)
    newest = session.scalars(select(MonitoringRun).order_by(MonitoringRun.created_at.desc()).limit(1)).first()
    return MonitoringOverview(
        total_runs=counts[0], completed_runs=counts[1], active_runs=counts[2], failed_runs=counts[3],
        models_monitored=counts[4], features_analysed=analysed, features_with_drift=drifted,
        high_severity_alerts=high, latest=to_summary(newest) if newest else None,
    )  # fmt: skip


def compare(session: Session, run_ids: list[uuid.UUID]) -> dict[str, Any]:
    unique = list(dict.fromkeys(run_ids))
    if not 2 <= len(unique) <= _MAX_COMPARE:
        raise UnprocessableError(f"Compare between 2 and {_MAX_COMPARE} runs.", code="invalid_comparison")
    runs = {r.id: r for r in session.scalars(
        select(MonitoringRun).where(MonitoringRun.id.in_(unique)).options(undefer(MonitoringRun.feature_results)))}  # fmt: skip
    missing = [str(i) for i in unique if i not in runs]
    if missing:
        raise NotFoundError(f"Monitoring run(s) not found: {', '.join(missing)}.", code="monitoring_run_not_found")
    ordered = sorted((runs[i] for i in unique), key=lambda r: r.created_at)
    for run in ordered:
        _completed(run)
    names = list(dict.fromkeys(f["name"] for r in ordered for f in r.feature_results or []))
    by_run = {r.id: {f["name"]: f for f in r.feature_results or []} for r in ordered}
    notes = ["Runs are ordered by time. A feature missing from a run was not analysed in it."]
    if len({(r.model_name, r.model_version) for r in ordered}) > 1:
        notes.append("These runs monitor different models or versions.")
    if len({r.reference_dataset_sha256 for r in ordered}) > 1:
        notes.append("These runs use different reference datasets, so scores are relative to different baselines.")
    return {
        "runs": [{**to_summary(r).model_dump(mode="json"), "config_alpha": r.config.get("significance_level")} for r in ordered],
        "features": [
            {"name": name, "values": [
                None if name not in by_run[r.id] else {k: by_run[r.id][name].get(k) for k in
                                                       ("psi", "js_divergence", "ks_statistic", "adjusted_p_value", "severity", "status")}
                for r in ordered]}  # fmt: skip
            for name in names
        ],
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Ground-truth labels submitted after a run
# ---------------------------------------------------------------------------


def submit_labels(session: Session, run_id: uuid.UUID, submission: LabelSubmission, settings: Settings,
                  storage: DatasetStorage, artifacts: ModelArtifactStore) -> dict[str, Any]:  # fmt: skip
    run = get_run(session, run_id)
    _completed(run)
    training = session.get(TrainingRun, run.training_run_id) if run.training_run_id else None
    production = session.get(Dataset, run.production_dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.column_schema)]) if run.production_dataset_id else None
    labels = session.get(Dataset, submission.labels_dataset_id, options=[undefer(Dataset.columns), undefer(Dataset.column_schema)])
    if training is None or production is None:
        raise ConflictError("The model version or production dataset of this run no longer exists.", code="run_inputs_missing")
    if labels is None:
        raise NotFoundError("The labels dataset was not found.", code="dataset_not_found")
    require_ready(labels)
    label_column = submission.label_column or training.target_column
    if label_column not in labels.columns:
        raise UnprocessableError(f"The labels dataset has no column '{label_column}'.", code="unknown_columns")
    join = submission.join_column
    if join and (join not in labels.columns or join not in production.columns):
        raise UnprocessableError(f"The join column '{join}' must exist in both datasets.", code="unknown_columns")
    if not join and labels.row_count != production.row_count:
        raise UnprocessableError(
            f"Without a join column, rows are matched by position: the labels dataset has {labels.row_count:,} rows "
            f"but production has {production.row_count:,}.", code="row_count_mismatch")  # fmt: skip
    if not join and production.row_count > settings.monitoring_max_rows:
        raise UnprocessableError("Production is too large to match labels by position; use a join column.",
                                 code="join_required")  # fmt: skip
    try:
        payload = load_model(artifacts, training)
    except MonitoringError as exc:
        raise ConflictError(str(exc), code="model_not_ready") from None

    pipeline = payload["pipeline"]
    numeric_in, categorical_in = pipeline_input_types(pipeline)
    prod_info, label_info = dataset_info(production), dataset_info(labels)
    text = set(categorical_in) | ({join} if join else set())
    columns = [*numeric_in, *categorical_in, *([join] if join else [])]
    missing = [c for c in [*numeric_in, *categorical_in] if c not in prod_info["columns"]]
    if missing:
        raise UnprocessableError(f"Production lacks model inputs: {', '.join(missing)}.", code="schema_incompatible")
    limit = 10**12 if not join else settings.monitoring_max_rows
    frame, _ = load_columns(storage.path_for_key(prod_info["key"]), prod_info["dialect"], prod_info["columns"],
                            columns, text, row_count=prod_info["rows"], max_rows=limit, seed=7)  # fmt: skip
    label_text = {label_column} if training.task_type == "classification" else set()
    label_frame, _ = load_columns(storage.path_for_key(label_info["key"]), label_info["dialect"], label_info["columns"],
                                  [label_column, *([join] if join else [])], label_text | ({join} if join else set()),
                                  row_count=label_info["rows"], max_rows=10**12, seed=7)  # fmt: skip
    if join:
        if label_frame[join].duplicated().any():
            raise UnprocessableError(f"Join column '{join}' has duplicate values in the labels dataset.", code="duplicate_keys")
        merged = frame.merge(label_frame.rename(columns={label_column: "__label__"}), on=join, how="inner")
        matched = len(merged)
    else:
        merged = frame.assign(__label__=label_frame[label_column].to_numpy())
        matched = len(merged)
    if not matched:
        raise UnprocessableError("No production rows matched the labels.", code="no_matches")
    X = model_inputs(merged, numeric_in, categorical_in)
    config = DriftConfig.model_validate(run.config)
    result = evaluate(task_type=training.task_type, pipeline=pipeline, X=X, labels=merged["__label__"],
                      label_classes=payload.get("label_classes"), positive_class=payload.get("positive_class"),
                      reference_metrics=dict((training.metrics or {}).get("test") or {}),
                      config=config.performance, seed=config.random_seed)  # fmt: skip
    result["matched_rows"] = matched
    result["evaluated_at"] = datetime.now(UTC).isoformat()
    evaluation = MonitoringLabelEvaluation(
        id=uuid.uuid4(), monitoring_run_id=run.id, labels_dataset_id=labels.id, labels_dataset_name=labels.name,
        labels_dataset_sha256=labels.sha256, label_column=label_column, join_column=join, result=result,
        created_at=datetime.now(UTC),
    )  # fmt: skip
    session.add(evaluation)
    session.commit()
    return {"id": str(evaluation.id), "monitoring_run_id": str(run.id), "label_column": label_column,
            "join_column": join, "created_at": evaluation.created_at.isoformat(), "result": result}  # fmt: skip

