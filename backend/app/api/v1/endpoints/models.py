"""Model training, evaluation, comparison and registry endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.db.session import get_db
from app.schemas.model import (
    AlgorithmSpec,
    ModelsOverview,
    ModelVersionOut,
    RegisteredModelOut,
    RegisteredModelPage,
    RegisterRequest,
    RunComparison,
    RunDetail,
    RunPage,
    RunStatusLiteral,
    TaskTypeLiteral,
    TrainingOptions,
    TrainingRequest,
)
from app.services.models import service
from app.services.models.artifacts import ModelArtifactStore
from app.services.models.catalog import catalog
from app.services.models.runner import ModelTrainer

router = APIRouter(prefix="/models", tags=["models"])

DbDep = Annotated[Session, Depends(get_db)]


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_trainer(request: Request) -> ModelTrainer:
    trainer: ModelTrainer | None = getattr(request.app.state, "model_trainer", None)
    if trainer is None:
        raise ServiceUnavailableError("Model training is unavailable.")
    return trainer


def get_artifacts(request: Request) -> ModelArtifactStore:
    store: ModelArtifactStore | None = getattr(request.app.state, "model_artifacts", None)
    if store is None or not store.is_writable():
        raise ServiceUnavailableError("Model storage is unavailable.", code="storage_unavailable")
    return store


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
TrainerDep = Annotated[ModelTrainer, Depends(get_trainer)]
ArtifactsDep = Annotated[ModelArtifactStore, Depends(get_artifacts)]


@router.get("/algorithms", response_model=list[AlgorithmSpec])
def algorithms() -> list[AlgorithmSpec]:
    """Supported algorithms and their bounded hyperparameters."""
    return catalog()


@router.get("/training-options", response_model=TrainingOptions)
def training_options(dataset_id: uuid.UUID, db: DbDep) -> TrainingOptions:
    """Defaults for the training form: suggested task, target, features, time columns."""
    return service.training_options(db, dataset_id)


@router.get("/overview", response_model=ModelsOverview)
def overview(db: DbDep) -> ModelsOverview:
    return service.overview(db)


@router.post("/runs", response_model=RunDetail, status_code=status.HTTP_202_ACCEPTED)
def create_run(
    request: TrainingRequest,
    db: DbDep,
    settings: SettingsDep,
    trainer: TrainerDep,
    _: ArtifactsDep,
) -> RunDetail:
    """Queue a training run. Training happens in the background; poll the run."""
    return service.to_detail(service.create_run(db, request, settings, trainer))


@router.get("/runs", response_model=RunPage)
def list_runs(
    db: DbDep,
    settings: SettingsDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1)] = 20,
    dataset_id: uuid.UUID | None = None,
    status_filter: Annotated[RunStatusLiteral | None, Query(alias="status")] = None,
    task_type: TaskTypeLiteral | None = None,
) -> RunPage:
    return service.list_runs(
        db,
        page=page,
        page_size=min(page_size, settings.model_list_max_page_size),
        dataset_id=dataset_id,
        status=status_filter,
        task_type=task_type,
    )


@router.get("/runs/compare", response_model=RunComparison)
def compare(
    db: DbDep, run_ids: Annotated[list[uuid.UUID], Query(alias="run_id")]
) -> RunComparison:
    """Side-by-side metrics for 2-10 completed runs of the same task type."""
    return service.compare_runs(db, run_ids)


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: uuid.UUID, db: DbDep) -> RunDetail:
    return service.to_detail(service.get_run(db, run_id, details=True))


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_run(run_id: uuid.UUID, db: DbDep, artifacts: ArtifactsDep) -> Response:
    service.delete_run(db, artifacts, run_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/registry", response_model=RegisteredModelPage)
def list_registered(db: DbDep) -> RegisteredModelPage:
    return service.list_models(db)


@router.post("/registry", response_model=ModelVersionOut, status_code=status.HTTP_201_CREATED)
def register(request: RegisterRequest, db: DbDep) -> ModelVersionOut:
    """Register a completed run as the next version of a (new or existing) model."""
    return service.register(db, request)


@router.get("/registry/{model_id}", response_model=RegisteredModelOut)
def get_registered(model_id: uuid.UUID, db: DbDep) -> RegisteredModelOut:
    return service.get_model(db, model_id)


@router.delete("/registry/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_registered(model_id: uuid.UUID, db: DbDep) -> Response:
    service.delete_model(db, model_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/registry/{model_id}/versions/{version}", status_code=status.HTTP_204_NO_CONTENT
)
def delete_version(
    model_id: uuid.UUID, version: Annotated[int, "Version number"], db: DbDep
) -> Response:
    service.delete_version(db, model_id, version)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
