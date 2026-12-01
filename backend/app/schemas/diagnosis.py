"""Diagnosis configuration and requests."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.monitoring import DriftConfig


class DiagnosisConfig(BaseModel):
    drift: DriftConfig = Field(default_factory=DriftConfig)
    # Rows per side explained with SHAP (bounded because TreeSHAP cost grows with tree size).
    shap_sample_rows: int = Field(default=300, ge=20, le=5000)
    summary_points: int = Field(default=200, ge=10, le=2000)
    summary_features: int = Field(default=12, ge=1, le=50)
    local_examples: int = Field(default=6, ge=1, le=20)
    attribution_bootstrap: int = Field(default=1000, ge=200, le=5000)
    attribution_min_change: float = Field(default=0.05, gt=0, le=1)
    correlation_max_features: int = Field(default=25, ge=2, le=100)
    correlation_change_threshold: float = Field(default=0.3, gt=0, le=2)
    outlier_iqr_multiplier: float = Field(default=1.5, gt=0)
    slice_bins: int = Field(default=5, ge=2, le=20)
    slice_min_support: int = Field(default=30, ge=5)
    slice_lift_threshold: float = Field(default=1.5, gt=1)
    # SHAP share thresholds that raise / lower an issue's severity by one level.
    high_importance_share: float = Field(default=0.10, gt=0, le=1)
    low_importance_share: float = Field(default=0.01, ge=0, le=1)
    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)


class DiagnosisRequest(BaseModel):
    registered_model_id: uuid.UUID
    version: int = Field(ge=1)
    reference_dataset_id: uuid.UUID | None = None
    production_dataset_id: uuid.UUID
    name: str | None = Field(default=None, max_length=255)
    config: DiagnosisConfig | None = None


class ExplainRowRequest(BaseModel):
    dataset: Literal["reference", "production"] = "production"
    # 0-based data-row number in the dataset file.
    row: int = Field(ge=0)


class DiagnosisRunSummary(BaseModel):
    id: uuid.UUID
    name: str
    status: Literal["queued", "running", "completed", "failed"]
    progress_stage: str | None
    error_message: str | None
    registered_model_id: uuid.UUID | None
    model_name: str
    model_version: int
    reference_dataset_id: uuid.UUID | None
    reference_dataset_name: str
    production_dataset_id: uuid.UUID | None
    production_dataset_name: str
    created_at: datetime
    completed_at: datetime | None
    duration_ms: int | None
    summary: dict[str, Any] | None


class DiagnosisRunDetail(DiagnosisRunSummary):
    reference_dataset_sha256: str
    production_dataset_sha256: str
    training_run_id: uuid.UUID | None
    config: dict[str, Any]
    schema_report: dict[str, Any] | None
    issues: list[dict[str, Any]] | None
    started_at: datetime | None


class DiagnosisRunPage(BaseModel):
    items: list[DiagnosisRunSummary]
    total: int
    page: int
    page_size: int
    pages: int
