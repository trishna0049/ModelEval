"""FastAPI application factory and ASGI entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import REQUEST_ID_HEADER, RequestContextMiddleware
from app.db.session import dispose_engine, get_session_factory
from app.services.datasets.processing import DatasetProcessor
from app.services.datasets.storage import DatasetStorage
from app.services.diagnosis.runner import DiagnosisRunner
from app.services.models.artifacts import ModelArtifactStore
from app.services.models.runner import ModelTrainer
from app.services.monitoring.runner import MonitoringRunner

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    logger.info(
        "Starting %s v%s (env=%s)", settings.app_name, settings.app_version, settings.app_env
    )
    # Fail fast on a misconfigured storage directory rather than on the first upload.
    storage = DatasetStorage(settings.dataset_storage_dir)
    storage.ensure_ready()
    storage.cleanup()
    processor = DatasetProcessor(settings, storage, get_session_factory())
    app.state.dataset_storage = storage
    app.state.dataset_processor = processor
    processor.recover()
    artifacts = ModelArtifactStore(settings.model_storage_dir)
    artifacts.ensure_ready()
    trainer = ModelTrainer(settings, storage, artifacts, get_session_factory())
    app.state.model_artifacts = artifacts
    app.state.model_trainer = trainer
    trainer.recover()
    monitor = MonitoringRunner(settings, storage, artifacts, get_session_factory())
    app.state.monitoring_runner = monitor
    monitor.recover()
    diagnoser = DiagnosisRunner(settings, storage, artifacts, get_session_factory())
    app.state.diagnosis_runner = diagnoser
    diagnoser.recover()
    logger.info("Dataset storage at %s; model artifacts at %s", storage.root, artifacts.root)
    yield
    diagnoser.shutdown()
    monitor.shutdown()
    trainer.shutdown()
    processor.shutdown()
    dispose_engine()
    logger.info("Shutdown complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        openapi_url=None if settings.is_production else "/openapi.json",
    )
    app.state.settings = settings

    # Middleware order: the last added is the outermost. CORS must be outermost so
    # that even error responses carry CORS headers.
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    return app


app = create_app()
