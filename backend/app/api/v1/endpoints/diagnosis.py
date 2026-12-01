"""Explainability and root-cause diagnosis endpoints."""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.exceptions import ServiceUnavailableError
from app.db.session import get_db
from app.schemas.diagnosis import DiagnosisConfig, DiagnosisRequest, DiagnosisRunDetail, DiagnosisRunPage, ExplainRowRequest
from app.services.diagnosis import service

router = APIRouter(prefix="/diagnosis", tags=["diagnosis"])
DbDep = Annotated[Session, Depends(get_db)]


def _state(request: Request, name: str) -> Any:
    value = getattr(request.app.state, name, None)
    if value is None:
        raise ServiceUnavailableError("Diagnosis is unavailable.")
    return value


@router.get("/config", response_model=DiagnosisConfig)
def config(db: DbDep) -> DiagnosisConfig:
    """Defaults for new runs (drift thresholds come from the saved monitoring config)."""
    return service.default_config(db)


@router.get("/overview")
def overview(db: DbDep) -> dict[str, Any]:
    return service.overview(db)


@router.post("/runs", response_model=DiagnosisRunDetail, status_code=status.HTTP_202_ACCEPTED)
def create_run(body: DiagnosisRequest, request: Request, db: DbDep) -> DiagnosisRunDetail:
    run = service.create_run(db, body, _state(request, "diagnosis_runner"))
    return service.detail(db, run.id)


@router.get("/runs", response_model=DiagnosisRunPage)
def list_runs(db: DbDep, page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=100)] = 20,
              registered_model_id: uuid.UUID | None = None, version: Annotated[int | None, Query(ge=1)] = None) -> DiagnosisRunPage:  # fmt: skip
    return service.list_runs(db, page=page, page_size=page_size, model_id=registered_model_id, version=version)


@router.get("/runs/{run_id}", response_model=DiagnosisRunDetail)
def get_run(run_id: uuid.UUID, db: DbDep) -> DiagnosisRunDetail:
    """Summary, suspected issues, schema and configuration."""
    return service.detail(db, run_id)


@router.get("/runs/{run_id}/explanations")
def explanations(run_id: uuid.UUID, db: DbDep) -> dict[str, Any]:
    """Global SHAP importance (reference and production), summary points and local examples."""
    return service.section(db, run_id, "explanations")


@router.get("/runs/{run_id}/analysis")
def analysis(run_id: uuid.UUID, db: DbDep) -> dict[str, Any]:
    """Drift, missingness, outliers, correlations, error slices, prediction drift and performance."""
    return service.section(db, run_id, "analysis")


@router.get("/runs/{run_id}/features/{name}")
def feature(run_id: uuid.UUID, name: str, db: DbDep) -> dict[str, Any]:
    return service.feature(db, run_id, name)


@router.post("/runs/{run_id}/explain")
async def explain_row(run_id: uuid.UUID, body: ExplainRowRequest, request: Request, db: DbDep) -> dict[str, Any]:
    """SHAP explanation for any single row of the reference or production dataset."""
    storage, artifacts = _state(request, "dataset_storage"), _state(request, "model_artifacts")
    return await run_in_threadpool(service.explain_row, db, run_id, body, storage, artifacts)
