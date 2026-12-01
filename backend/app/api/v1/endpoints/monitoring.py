"""Drift detection and model monitoring endpoints."""

import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError
from app.db.session import get_db
from app.schemas.monitoring import (
    DriftConfig,
    LabelSubmission,
    MonitoringOverview,
    MonitoringRequest,
    MonitoringRunDetail,
    MonitoringRunPage,
    MonitoringStatus,
    Severity,
    StoredConfig,
    ValidationRequest,
)
from app.services.datasets.storage import DatasetStorage
from app.services.models.artifacts import ModelArtifactStore
from app.services.monitoring import service
from app.services.monitoring.runner import MonitoringRunner

router = APIRouter(prefix="/monitoring", tags=["monitoring"])
DbDep = Annotated[Session, Depends(get_db)]


def _state(request: Request, name: str) -> Any:
    value = getattr(request.app.state, name, None)
    if value is None:
        raise ServiceUnavailableError("Monitoring is unavailable.")
    return value


def get_runner(request: Request) -> MonitoringRunner:
    return _state(request, "monitoring_runner")


RunnerDep = Annotated[MonitoringRunner, Depends(get_runner)]


@router.get("/config", response_model=StoredConfig)
def get_config(db: DbDep) -> StoredConfig:
    """Default drift configuration for new runs (saved values, or built-in defaults)."""
    return service.get_config(db)


@router.put("/config", response_model=StoredConfig)
def put_config(config: DriftConfig, db: DbDep) -> StoredConfig:
    """Save default thresholds. Existing runs keep the configuration they ran with."""
    return service.save_config(db, config)


@router.post("/validate")
def validate(request: ValidationRequest, db: DbDep) -> dict[str, Any]:
    """Schema compatibility check, without starting a run."""
    return service.validate(db, request, request.config)


@router.get("/overview", response_model=MonitoringOverview)
def overview(db: DbDep) -> MonitoringOverview:
    return service.overview(db)


@router.post("/runs", response_model=MonitoringRunDetail, status_code=status.HTTP_202_ACCEPTED)
def create_run(request: MonitoringRequest, db: DbDep, runner: RunnerDep) -> MonitoringRunDetail:
    """Queue a monitoring run; it is processed in the background."""
    run = service.create_run(db, request, runner)
    return service.detail(db, run.id)


@router.get("/runs", response_model=MonitoringRunPage)
def list_runs(
    request: Request,
    db: DbDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1)] = 20,
    registered_model_id: uuid.UUID | None = None,
    version: Annotated[int | None, Query(ge=1)] = None,
    status_filter: Annotated[MonitoringStatus | None, Query(alias="status")] = None,
) -> MonitoringRunPage:
    settings: Settings = request.app.state.settings
    return service.list_runs(db, page=page, page_size=min(page_size, settings.monitoring_list_max_page_size),
                             model_id=registered_model_id, version=version, status=status_filter)  # fmt: skip


@router.get("/runs/compare")
def compare(db: DbDep, run_ids: Annotated[list[uuid.UUID], Query(alias="run_id")]) -> dict[str, Any]:
    return service.compare(db, run_ids)


@router.get("/runs/{run_id}", response_model=MonitoringRunDetail)
def get_run(run_id: uuid.UUID, db: DbDep) -> MonitoringRunDetail:
    return service.detail(db, run_id)


@router.get("/runs/{run_id}/features")
def features(
    run_id: uuid.UUID,
    db: DbDep,
    severity: Severity | None = None,
    sort: Literal["severity", "psi", "name"] = "severity",
) -> dict[str, Any]:
    """Feature-level results (without distributions)."""
    return service.features(db, run_id, severity=severity, sort=sort)


@router.get("/runs/{run_id}/features/{name}")
def feature(run_id: uuid.UUID, name: str, db: DbDep) -> dict[str, Any]:
    """Full report for one feature, including the distributions behind its scores."""
    return service.feature(db, run_id, name)


@router.get("/runs/{run_id}/health")
def health(run_id: uuid.UUID, db: DbDep) -> dict[str, Any]:
    """Data drift, prediction drift, concept-drift evidence and performance, separately."""
    return service.health(db, run_id)


@router.post("/runs/{run_id}/labels", status_code=status.HTTP_201_CREATED)
def submit_labels(run_id: uuid.UUID, submission: LabelSubmission, request: Request, db: DbDep) -> dict[str, Any]:
    """Evaluate the model on ground-truth labels supplied after the run (stored separately)."""
    storage: DatasetStorage = _state(request, "dataset_storage")
    artifacts: ModelArtifactStore = _state(request, "model_artifacts")
    return service.submit_labels(db, run_id, submission, request.app.state.settings, storage, artifacts)
