from fastapi import APIRouter

from app.api.v1.endpoints import datasets, diagnosis, health, models, monitoring

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(datasets.router)
api_router.include_router(models.router)
api_router.include_router(monitoring.router)
api_router.include_router(diagnosis.router)
