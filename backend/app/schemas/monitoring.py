"""Monitoring configuration, requests and responses."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Severity = Literal["none", "low", "moderate", "high", "critical"]
MonitoringStatus = Literal["queued", "running", "completed", "failed"]
SEVERITY_ORDER: tuple[str, ...] = ("none", "low", "moderate", "high", "critical")


class PsiThresholds(BaseModel):
    """Lower PSI bound of each severity band (strictly increasing)."""

    low: float = Field(default=0.10, gt=0)
    moderate: float = Field(default=0.20, gt=0)
    high: float = Field(default=0.30, gt=0)
    critical: float = Field(default=0.50, gt=0)

    @model_validator(mode="after")
    def _increasing(self) -> "PsiThresholds":
        if not self.low < self.moderate < self.high < self.critical:
            raise ValueError("PSI thresholds must increase: low < moderate < high < critical.")
        return self


class DriftMethods(BaseModel):
    """PSI is always computed: it is the effect size behind every severity label."""

    ks: bool = True
    chi_square: bool = True
    jensen_shannon: bool = True


class SequentialConfig(BaseModel):
    enabled: bool = False
    # Column defining time order; None means "rows are already in time order", which the
    # user must confirm explicitly.
    order_column: str | None = Field(default=None, max_length=255)
    confirm_file_order: bool = False
    batch_size: int = Field(default=500, ge=10, le=100_000)
    delta: float = Field(default=0.05, ge=0, le=5)
    threshold: float = Field(default=1.0, gt=0, le=100)
    min_batches: int = Field(default=10, ge=3, le=10_000)

    @model_validator(mode="after")
    def _ordering(self) -> "SequentialConfig":
        if self.enabled and not self.order_column and not self.confirm_file_order:
            raise ValueError(
                "Sequential detection needs an order column, or confirmation that the file's "
                "rows are already in time order."
            )
        return self


class PerformanceConfig(BaseModel):
    # Allowed drop in 0-1 scores (accuracy, F1, ROC-AUC, ...) before "degraded".
    ratio_tolerance: float = Field(default=0.05, ge=0, le=1)
    # Allowed relative increase in error metrics (MAE, RMSE, log loss).
    error_tolerance: float = Field(default=0.10, ge=0, le=10)
    min_labelled_rows: int = Field(default=100, ge=10)
    bootstrap_resamples: int = Field(default=200, ge=0, le=2000)


class DriftConfig(BaseModel):
    methods: DriftMethods = Field(default_factory=DriftMethods)
    significance_level: float = Field(default=0.05, gt=0, lt=0.5)
    multiple_testing: Literal["benjamini_hochberg", "none"] = "benjamini_hochberg"
    psi_bins: int = Field(default=10, ge=2, le=50)
    psi_thresholds: PsiThresholds = Field(default_factory=PsiThresholds)
    # Secondary indicator: a feature is also flagged when its Jensen-Shannon divergence
    # reaches this value. Severity is still assigned from PSI.
    js_threshold: float = Field(default=0.1, gt=0, le=1)
    # Per-feature overrides of the PSI bands.
    feature_thresholds: dict[str, PsiThresholds] = Field(default_factory=dict)
    min_sample_size: int = Field(default=50, ge=5)
    # Share of analysed features with drift at which overall data drift is declared.
    overall_drift_share: float = Field(default=0.3, gt=0, le=1)
    # Absolute change in missing fraction that is flagged (0.05 = 5 percentage points).
    missing_rate_threshold: float = Field(default=0.05, gt=0, le=1)
    new_category_share_threshold: float = Field(default=0.01, ge=0, le=1)
    max_categories: int = Field(default=50, ge=2, le=1000)
    histogram_bins: int = Field(default=30, ge=5, le=100)
    include_target: bool = False
    include_identifiers: bool = False
    sequential: SequentialConfig = Field(default_factory=SequentialConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)

    def thresholds_for(self, feature: str) -> PsiThresholds:
        return self.feature_thresholds.get(feature, self.psi_thresholds)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class MonitoringTarget(BaseModel):
    registered_model_id: uuid.UUID
    version: int = Field(ge=1)
    # Defaults to the training dataset of the model version.
    reference_dataset_id: uuid.UUID | None = None
    production_dataset_id: uuid.UUID


class ValidationRequest(MonitoringTarget):
    config: DriftConfig = Field(default_factory=DriftConfig)


class MonitoringRequest(MonitoringTarget):
    name: str | None = Field(default=None, max_length=255)
    config: DriftConfig | None = None
    # Analyse only the compatible features when some are missing or mistyped. The excluded
    # features are listed in the report; predictions need every model input.
    allow_partial_schema: bool = False


class LabelSubmission(BaseModel):
    labels_dataset_id: uuid.UUID
    label_column: str | None = Field(default=None, max_length=255)
    # Join labels to production rows on this key column; without it rows are matched by
    # position and both datasets must have the same number of rows.
    join_column: str | None = Field(default=None, max_length=255)


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class SchemaColumnReport(BaseModel):
    name: str
    role: Literal["feature", "target", "identifier", "order", "extra"]
    reference_type: str | None
    production_type: str | None
    status: Literal["compatible", "warning", "missing_in_production", "missing_in_reference",
                    "type_mismatch", "excluded", "extra"]  # fmt: skip
    reference_missing_rate: float | None = None
    production_missing_rate: float | None = None
    message: str | None = None


class SchemaReport(BaseModel):
    status: Literal["compatible", "compatible_with_warnings", "incompatible"]
    columns: list[SchemaColumnReport]
    features_to_analyse: list[str]
    excluded_features: list[str]
    missing_features: list[str]
    extra_columns: list[str]
    type_mismatches: list[str]
    labels_available: bool
    predictions_possible: bool
    reference_rows: int
    production_rows: int
    issues: list[str]
    warnings: list[str]


class MonitoringRunSummary(BaseModel):
    id: uuid.UUID
    name: str
    status: MonitoringStatus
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


class MonitoringRunDetail(MonitoringRunSummary):
    training_run_id: uuid.UUID | None
    reference_dataset_sha256: str
    production_dataset_sha256: str
    config: dict[str, Any]
    schema_report: dict[str, Any] | None
    prediction_drift: dict[str, Any] | None
    performance: dict[str, Any] | None
    sequential: dict[str, Any] | None
    label_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    started_at: datetime | None


class MonitoringRunPage(BaseModel):
    items: list[MonitoringRunSummary]
    total: int
    page: int
    page_size: int
    pages: int


class FeatureList(BaseModel):
    run_id: uuid.UUID
    features: list[dict[str, Any]]
    total: int


class MonitoringOverview(BaseModel):
    total_runs: int
    completed_runs: int
    active_runs: int
    failed_runs: int
    models_monitored: int
    features_analysed: int
    features_with_drift: int
    high_severity_alerts: int
    latest: MonitoringRunSummary | None


class StoredConfig(BaseModel):
    config: DriftConfig
    source: Literal["defaults", "saved"]
    updated_at: datetime | None
