"""Health endpoints.

- GET /health        liveness: the process is up (no dependency checks).
- GET /health/ready  readiness: dependencies (PostgreSQL, dataset storage) are usable; 503 if not.
"""

import logging
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import Settings, get_settings
from app.db.session import check_database
from app.schemas.health import DependencyStatus, LivenessResponse, ReadinessResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])

SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("", response_model=LivenessResponse)
def liveness(settings: SettingsDep) -> LivenessResponse:
    return LivenessResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def readiness(
    request: Request, response: Response, settings: SettingsDep
) -> ReadinessResponse:
    try:
        latency_ms = await run_in_threadpool(check_database)
        database = DependencyStatus(status="ok", latency_ms=round(latency_ms, 2))
    except SQLAlchemyError as exc:
        logger.error("Database readiness check failed: %s", exc.__class__.__name__)
        database = DependencyStatus(status="unavailable", error="Database is unreachable.")

    dependencies = {"database": database}
    storage = getattr(request.app.state, "dataset_storage", None)
    if storage is not None:
        writable = await run_in_threadpool(storage.is_writable)
        dependencies["storage"] = (
            DependencyStatus(status="ok")
            if writable
            else DependencyStatus(status="unavailable", error="Dataset storage is not writable.")
        )

    healthy = all(dependency.status == "ok" for dependency in dependencies.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ok" if healthy else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(UTC),
        dependencies=dependencies,
    )
