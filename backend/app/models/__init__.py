"""ORM models.

Import every model module here so that ``Base.metadata`` is fully populated for
Alembic autogenerate.
"""

from app.db.base import Base
from app.models.dataset import Dataset, DatasetStatus
from app.models.diagnosis import DiagnosisRun
from app.models.monitoring import MonitoringLabelEvaluation, MonitoringRun, MonitoringSettings
from app.models.model_registry import (
    ModelVersion,
    RegisteredModel,
    RunStatus,
    TaskType,
    TrainingRun,
)

__all__ = [
    "Base",
    "Dataset",
    "DatasetStatus",
    "DiagnosisRun",
    "ModelVersion",
    "MonitoringLabelEvaluation",
    "MonitoringRun",
    "MonitoringSettings",
    "RegisteredModel",
    "RunStatus",
    "TaskType",
    "TrainingRun",
]
