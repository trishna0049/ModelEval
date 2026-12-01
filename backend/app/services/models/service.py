"""Training-run management, comparison and the model registry."""

import logging
import math
import re
import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload, undefer

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, UnprocessableError
from app.models.dataset import Dataset
from app.models.model_registry import ModelVersion, RegisteredModel, RunStatus, TrainingRun
from app.schemas.dataset import SchemaInference
from app.schemas.model import (
    ComparedRun,
    ModelsOverview,
    ModelVersionOut,
    RegisteredModelOut,
    RegisteredModelPage,
    RegisterRequest,
    RunComparison,
    RunDetail,
    RunPage,
    RunSummary,
    TimeColumnCandidate,
    TrainingOptions,
    TrainingRequest,
)
from app.services.datasets.service import get_dataset, require_ready
from app.services.models.artifacts import ModelArtifactStore
from app.services.models.metrics import (
    CLASSIFICATION_METRICS,
    LOWER_IS_BETTER,
    REGRESSION_METRICS,
)
from app.services.models.runner import ModelTrainer, build_config

logger = logging.getLogger(__name__)

_TIME_NAME = re.compile(
    r"(^|[_\s-])(time|date|datetime|timestamp|ts|year|month|day|week|period|created|updated)"
    r"($|[_\s-])|(Date|Time|At)$",
)
_MAX_COMPARE = 10


def _registered_label(run: TrainingRun) -> str | None:
    version = run.version
    if version is None:
        return None
    return f"{version.registered_model.name} v{version.version}"


def to_summary(run: TrainingRun) -> RunSummary:
    summary = RunSummary.model_validate(run)
    summary.test_metrics = (run.metrics or {}).get("test")
    summary.registered_as = _registered_label(run)
    return summary


def to_detail(run: TrainingRun) -> RunDetail:
    summary = to_summary(run).model_dump()
    return RunDetail(
        **summary,
        dataset_sha256=run.dataset_sha256,
        feature_columns=run.feature_columns,
        hyperparameters=run.hyperparameters,
        split_config=run.split_config,
        class_weighting=run.class_weighting,  # type: ignore[arg-type]
        positive_class=run.positive_class,
        warnings=run.warnings or [],
        split_sizes=run.split_sizes,  # type: ignore[arg-type]
        metrics=run.metrics,
        details=run.details,
        artifact_key=run.artifact_key,
        artifact_size_bytes=run.artifact_size_bytes,
        artifact_sha256=run.artifact_sha256,
        environment=run.environment,
        updated_at=run.updated_at,
    )


def _run_query():  # type: ignore[no-untyped-def]
    return select(TrainingRun).options(
        selectinload(TrainingRun.version).selectinload(ModelVersion.registered_model)
    )


def get_run(session: Session, run_id: uuid.UUID, *, details: bool = False) -> TrainingRun:
    query = _run_query().where(TrainingRun.id == run_id)
    if details:
        query = query.options(undefer(TrainingRun.details))
    run = session.scalars(query).first()
    if run is None:
        raise NotFoundError("Training run not found.", code="run_not_found")
    return run


# ---------------------------------------------------------------------------
# Training options & runs
# ---------------------------------------------------------------------------


def training_options(session: Session, dataset_id: uuid.UUID) -> TrainingOptions:
    dataset = get_dataset(session, dataset_id, Dataset.column_schema)
    require_ready(dataset)
    schema = SchemaInference.model_validate(dataset.column_schema)
    columns = {c.name: c for c in schema.columns}

    saved = dataset.feature_columns is not None
    target = dataset.target_column or (
        schema.target_suggestions[0].column if schema.target_suggestions else None
    )
    features = (
        list(dataset.feature_columns)
        if saved
        else [c for c in schema.recommended_feature_columns if c != target]
    )

    task: str | None = None
    reason = "Choose a target column to get a task suggestion."
    if target and target in columns:
        column = columns[target]
        if column.kind == "categorical":
            task, reason = "classification", f"'{target}' is categorical ({column.unique_count} classes)."
        elif column.data_type == "float":
            task, reason = "regression", f"'{target}' is a continuous numeric column."
        elif column.unique_count <= 20:
            task = "classification"
            reason = f"'{target}' is an integer with only {column.unique_count} distinct values."
        else:
            task, reason = "regression", f"'{target}' is numeric with many distinct values."

    candidates = [
        TimeColumnCandidate(
            name=c.name,
            reason="numeric column with a time-like name"
            if c.kind == "numerical"
            else "text column with a date-like name",
        )
        for c in schema.columns
        if c.kind != "empty" and c.name != target and _TIME_NAME.search(c.name)
    ]
    return TrainingOptions(
        dataset_id=dataset.id,
        suggested_task_type=task,  # type: ignore[arg-type]
        task_type_reason=reason,
        target_column=target,
        feature_columns=features,
        time_column_candidates=candidates,
        selection_saved=saved,
    )


def create_run(
    session: Session, request: TrainingRequest, settings: Settings, trainer: ModelTrainer
) -> TrainingRun:
    dataset = get_dataset(session, request.dataset_id, Dataset.column_schema)
    require_ready(dataset)
    schema = SchemaInference.model_validate(dataset.column_schema)
    split = request.split.model_dump()
    config = build_config(
        schema=schema,
        settings=settings,
        task_type=request.task_type,
        algorithm_id=request.algorithm,
        hyperparameters=request.hyperparameters,
        target_column=request.target_column,
        feature_columns=request.feature_columns,
        split=split,
        class_weighting=request.class_weighting,
        positive_class=request.positive_class,
        random_seed=request.random_seed,
    )
    now = datetime.now(UTC)
    run = TrainingRun(
        id=uuid.uuid4(),
        name=(request.name or f"{config.algorithm.name} · {dataset.name}").strip()[:255],
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        dataset_sha256=dataset.sha256,
        task_type=request.task_type,
        algorithm=request.algorithm,
        target_column=request.target_column,
        feature_columns=request.feature_columns,
        hyperparameters=config.hyperparameters,
        split_config=split,
        class_weighting=request.class_weighting,
        positive_class=request.positive_class,
        random_seed=request.random_seed,
        status=RunStatus.QUEUED,
        warnings=[],
        created_at=now,
        updated_at=now,
    )
    session.add(run)
    session.commit()
    trainer.submit(run.id)
    return get_run(session, run.id)


def list_runs(
    session: Session,
    *,
    page: int,
    page_size: int,
    dataset_id: uuid.UUID | None = None,
    status: str | None = None,
    task_type: str | None = None,
) -> RunPage:
    filters = []
    if dataset_id:
        filters.append(TrainingRun.dataset_id == dataset_id)
    if status:
        filters.append(TrainingRun.status == status)
    if task_type:
        filters.append(TrainingRun.task_type == task_type)
    total = session.scalar(select(func.count()).select_from(TrainingRun).where(*filters)) or 0
    runs = session.scalars(
        _run_query()
        .where(*filters)
        .order_by(TrainingRun.created_at.desc(), TrainingRun.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return RunPage(
        items=[to_summary(run) for run in runs],
        total=total,
        page=page,
        page_size=page_size,
        pages=math.ceil(total / page_size) if total else 0,
    )


def overview(session: Session) -> ModelsOverview:
    row = session.execute(
        select(
            func.count(),
            func.count().filter(TrainingRun.status == RunStatus.QUEUED),
            func.count().filter(TrainingRun.status == RunStatus.RUNNING),
            func.count().filter(TrainingRun.status == RunStatus.COMPLETED),
            func.count().filter(TrainingRun.status == RunStatus.FAILED),
        )
    ).one()
    return ModelsOverview(
        total_runs=row[0],
        queued_runs=row[1],
        running_runs=row[2],
        completed_runs=row[3],
        failed_runs=row[4],
        registered_models=session.scalar(select(func.count()).select_from(RegisteredModel)) or 0,
        model_versions=session.scalar(select(func.count()).select_from(ModelVersion)) or 0,
    )


def delete_run(session: Session, artifacts: ModelArtifactStore, run_id: uuid.UUID) -> None:
    run = session.scalars(
        _run_query().where(TrainingRun.id == run_id).with_for_update(of=TrainingRun)
    ).first()
    if run is None:
        raise NotFoundError("Training run not found.", code="run_not_found")
    if run.status == RunStatus.RUNNING:
        raise ConflictError("The run is training; wait for it to finish.", code="run_in_progress")
    if run.version is not None:
        raise ConflictError(
            f"The run is registered as {_registered_label(run)}; delete that version first.",
            code="run_registered",
        )
    session.delete(run)
    session.commit()
    try:
        artifacts.delete(run_id)
    except OSError:
        logger.warning("Could not remove artifact for deleted run %s", run_id)


def compare_runs(session: Session, run_ids: list[uuid.UUID]) -> RunComparison:
    unique = list(dict.fromkeys(run_ids))
    if not 2 <= len(unique) <= _MAX_COMPARE:
        raise UnprocessableError(
            f"Compare between 2 and {_MAX_COMPARE} distinct runs.", code="invalid_comparison"
        )
    runs = {run.id: run for run in session.scalars(_run_query().where(TrainingRun.id.in_(unique)))}
    missing = [str(run_id) for run_id in unique if run_id not in runs]
    if missing:
        raise NotFoundError(f"Run(s) not found: {', '.join(missing)}.", code="run_not_found")
    ordered = [runs[run_id] for run_id in unique]
    incomplete = [run.name for run in ordered if run.status != RunStatus.COMPLETED]
    if incomplete:
        raise ConflictError(
            f"Only completed runs can be compared: {', '.join(incomplete)}.",
            code="run_not_completed",
        )
    tasks = {run.task_type for run in ordered}
    if len(tasks) > 1:
        raise UnprocessableError(
            "Classification and regression runs cannot be compared.", code="mixed_task_types"
        )
    task = tasks.pop()
    names = list(CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS)
    notes = [
        "Compare models on the validation split; the test split is the final, held-out estimate.",
        "Scores are only directly comparable for runs on the same dataset, target and split.",
    ]
    if len({(r.dataset_sha256, r.target_column, str(r.split_config), r.random_seed) for r in ordered}) > 1:
        notes.append(
            "These runs differ in dataset, target, split or seed, so they were evaluated on "
            "different rows."
        )
    return RunComparison(
        task_type=task,  # type: ignore[arg-type]
        metric_names=names,
        lower_is_better=[n for n in names if n in LOWER_IS_BETTER],
        runs=[
            ComparedRun(
                id=run.id,
                name=run.name,
                algorithm=run.algorithm,
                dataset_name=run.dataset_name,
                target_column=run.target_column,
                feature_count=len(run.feature_columns),
                class_weighting=run.class_weighting,  # type: ignore[arg-type]
                split_strategy=run.split_config.get("strategy", "random"),
                random_seed=run.random_seed,
                metrics={
                    split: (run.metrics or {}).get(split)
                    for split in ("validation", "test", "train", "baseline_test")
                },
                registered_as=_registered_label(run),
            )
            for run in ordered
        ],
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def _model_out(model: RegisteredModel, *, with_versions: bool) -> RegisteredModelOut:
    versions = sorted(model.versions, key=lambda v: -v.version)
    return RegisteredModelOut(
        id=model.id,
        name=model.name,
        task_type=model.task_type,  # type: ignore[arg-type]
        description=model.description,
        created_at=model.created_at,
        updated_at=model.updated_at,
        version_count=len(versions),
        latest_version=versions[0].version if versions else None,
        versions=[
            ModelVersionOut(
                id=v.id,
                version=v.version,
                description=v.description,
                created_at=v.created_at,
                run=to_summary(v.training_run),
            )
            for v in versions
        ]
        if with_versions
        else [],
    )


def _model_query():  # type: ignore[no-untyped-def]
    return select(RegisteredModel).options(
        selectinload(RegisteredModel.versions)
        .selectinload(ModelVersion.training_run)
        .selectinload(TrainingRun.version)
        .selectinload(ModelVersion.registered_model)
    )


def register(session: Session, request: RegisterRequest) -> ModelVersionOut:
    run = session.get(TrainingRun, request.run_id, with_for_update=True)
    if run is None:
        raise NotFoundError("Training run not found.", code="run_not_found")
    if run.status != RunStatus.COMPLETED or not run.artifact_key:
        raise ConflictError("Only completed runs with an artifact can be registered.",
                            code="run_not_completed")  # fmt: skip
    existing = session.scalar(select(ModelVersion).where(ModelVersion.training_run_id == run.id))
    if existing is not None:
        raise ConflictError("This run is already registered.", code="run_already_registered")

    now = datetime.now(UTC)
    model = session.scalar(
        select(RegisteredModel)
        .where(func.lower(RegisteredModel.name) == request.model_name.lower())
        .with_for_update()
    )
    if model is None:
        model = RegisteredModel(
            id=uuid.uuid4(),
            name=request.model_name,
            task_type=run.task_type,
            description=request.description,
            created_at=now,
            updated_at=now,
        )
        session.add(model)
        session.flush()
    elif model.task_type != run.task_type:
        raise ConflictError(
            f"'{model.name}' is a {model.task_type} model; this run is {run.task_type}.",
            code="task_type_mismatch",
        )
    next_version = (
        session.scalar(
            select(func.max(ModelVersion.version)).where(
                ModelVersion.registered_model_id == model.id
            )
        )
        or 0
    ) + 1
    version = ModelVersion(
        id=uuid.uuid4(),
        registered_model_id=model.id,
        version=next_version,
        training_run_id=run.id,
        description=request.description,
        created_at=now,
    )
    session.add(version)
    model.updated_at = now
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise ConflictError(
            "The model was registered concurrently; try again.", code="registration_conflict"
        ) from None
    session.expire_all()
    stored = session.scalars(
        select(ModelVersion)
        .where(ModelVersion.id == version.id)
        .options(
            selectinload(ModelVersion.training_run)
            .selectinload(TrainingRun.version)
            .selectinload(ModelVersion.registered_model)
        )
    ).one()
    return ModelVersionOut(
        id=stored.id,
        version=stored.version,
        description=stored.description,
        created_at=stored.created_at,
        run=to_summary(stored.training_run),
    )


def list_models(session: Session) -> RegisteredModelPage:
    models = session.scalars(_model_query().order_by(RegisteredModel.updated_at.desc())).all()
    return RegisteredModelPage(
        items=[_model_out(m, with_versions=True) for m in models], total=len(models)
    )


def get_model(session: Session, model_id: uuid.UUID) -> RegisteredModelOut:
    model = session.scalars(_model_query().where(RegisteredModel.id == model_id)).first()
    if model is None:
        raise NotFoundError("Registered model not found.", code="model_not_found")
    return _model_out(model, with_versions=True)


def delete_version(session: Session, model_id: uuid.UUID, version: int) -> None:
    item = session.scalar(
        select(ModelVersion).where(
            ModelVersion.registered_model_id == model_id, ModelVersion.version == version
        )
    )
    if item is None:
        raise NotFoundError("Model version not found.", code="version_not_found")
    session.delete(item)
    session.commit()


def delete_model(session: Session, model_id: uuid.UUID) -> None:
    model = session.get(RegisteredModel, model_id)
    if model is None:
        raise NotFoundError("Registered model not found.", code="model_not_found")
    session.delete(model)  # versions cascade; training runs and artifacts are kept
    session.commit()
