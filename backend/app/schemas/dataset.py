"""Request/response models for dataset management.

Schema and profile models double as the persisted JSONB structure, so stored
documents are always validated against the same definitions the API exposes.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DatasetStatusLiteral = Literal["processing", "ready", "failed"]
ColumnKind = Literal["numerical", "categorical", "empty"]
ColumnDataType = Literal["integer", "float", "boolean", "string", "empty"]
Confidence = Literal["high", "medium", "low"]
Severity = Literal["info", "warning"]


# ---------------------------------------------------------------------------
# Dataset metadata
# ---------------------------------------------------------------------------


class DatasetSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    original_filename: str
    file_size_bytes: int
    row_count: int
    column_count: int
    status: DatasetStatusLiteral
    error_message: str | None
    target_column: str | None
    created_at: datetime
    processed_at: datetime | None


class DatasetDetail(DatasetSummary):
    content_type: str
    sha256: str
    encoding: str
    delimiter: str
    feature_columns: list[str] | None
    processing_ms: int | None
    updated_at: datetime
    warnings: list[str] = Field(default_factory=list)


class DatasetPage(BaseModel):
    items: list[DatasetSummary]
    total: int
    page: int
    page_size: int
    pages: int


class DatasetOverview(BaseModel):
    total_datasets: int
    ready_datasets: int
    processing_datasets: int
    failed_datasets: int
    total_rows: int
    total_size_bytes: int
    recent: list[DatasetSummary]


class DatasetLimits(BaseModel):
    max_upload_bytes: int
    allowed_extensions: list[str]
    accepted_content_types: list[str]
    max_columns: int
    preview_default_rows: int
    preview_max_rows: int
    preview_max_columns: int
    list_max_page_size: int
    profile_max_cells: int
    profile_column_page_max: int


# ---------------------------------------------------------------------------
# Schema inference
# ---------------------------------------------------------------------------


class ColumnSchema(BaseModel):
    name: str
    position: int
    kind: ColumnKind
    data_type: ColumnDataType
    non_missing_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_count_exact: bool
    is_constant: bool
    is_identifier_candidate: bool
    identifier_reason: str | None = None
    # Why the kind was chosen, e.g. "Integer codes with 2 distinct values".
    kind_reason: str


class TargetSuggestion(BaseModel):
    column: str
    confidence: Confidence
    score: int
    reasons: list[str]


class SchemaInference(BaseModel):
    """Persisted inference result (stored in ``datasets.column_schema``)."""

    columns: list[ColumnSchema]
    target_suggestions: list[TargetSuggestion]
    identifier_columns: list[str]
    recommended_feature_columns: list[str]


class ColumnSelection(BaseModel):
    target_column: str | None
    feature_columns: list[str] | None


class DatasetSchemaResponse(SchemaInference):
    dataset_id: uuid.UUID
    row_count: int
    column_count: int
    profiled_rows: int
    selection: ColumnSelection


class ColumnSelectionUpdate(BaseModel):
    target_column: str | None = Field(default=None, max_length=255)
    feature_columns: list[str] = Field(min_length=1)

    @field_validator("feature_columns")
    @classmethod
    def _no_duplicates(cls, value: list[str]) -> list[str]:
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            raise ValueError(f"Duplicate feature columns: {', '.join(duplicates)}")
        return value


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


class NumericStats(BaseModel):
    count: int
    mean: float | None
    std: float | None
    min: float | None
    q1: float | None
    median: float | None
    q3: float | None
    max: float | None
    zero_count: int
    negative_count: int
    non_finite_count: int


class OutlierStats(BaseModel):
    method: Literal["iqr"] = "iqr"
    applicable: bool
    multiplier: float
    lower_fence: float | None = None
    upper_fence: float | None = None
    count: int | None = None
    pct: float | None = None
    low_count: int | None = None
    high_count: int | None = None
    note: str | None = None


class Histogram(BaseModel):
    bin_edges: list[float]
    counts: list[int]


class ValueCount(BaseModel):
    value: str
    count: int
    pct: float


class CategoricalStats(BaseModel):
    unique_count: int
    unique_count_exact: bool
    mode: str | None
    mode_count: int | None
    mode_pct: float | None
    top_values: list[ValueCount]
    # Count of non-missing values outside ``top_values``.
    other_count: int
    top_values_exact: bool
    # Balance across levels (informational, not a data-quality issue).
    minority_pct: float | None = None
    imbalance_ratio: float | None = None


class ColumnProfile(BaseModel):
    name: str
    kind: ColumnKind
    kind_reason: str
    data_type: ColumnDataType
    count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_count_exact: bool
    numeric: NumericStats | None = None
    outliers: OutlierStats | None = None
    histogram: Histogram | None = None
    categorical: CategoricalStats | None = None


class DuplicateStats(BaseModel):
    count: int
    pct: float
    rows_checked: int
    # 1-based data-row numbers of the first rows that repeat an earlier row.
    example_rows: list[int]


class QualityAlert(BaseModel):
    code: str
    severity: Severity
    message: str
    columns: list[str] = Field(default_factory=list)


class ProfileSummary(BaseModel):
    total_rows: int
    total_columns: int
    profiled_rows: int
    is_sample: bool
    numerical_columns: int
    categorical_columns: int
    empty_columns: int
    total_cells: int
    missing_cells: int
    missing_cells_pct: float
    columns_with_missing: int
    columns_with_outliers: int
    outlier_values: int


class DatasetProfile(BaseModel):
    """Persisted profile (stored in ``datasets.profile``)."""

    summary: ProfileSummary
    duplicates: DuplicateStats
    alerts: list[QualityAlert]
    columns: list[ColumnProfile]
    notes: list[str]


class DatasetProfileResponse(BaseModel):
    dataset_id: uuid.UUID
    summary: ProfileSummary
    duplicates: DuplicateStats
    alerts: list[QualityAlert]
    notes: list[str]
    columns: list[ColumnProfile]
    column_offset: int
    column_limit: int
    total_columns: int


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


class PreviewColumn(BaseModel):
    name: str
    position: int
    kind: ColumnKind | None
    data_type: ColumnDataType | None


class DatasetPreview(BaseModel):
    dataset_id: uuid.UUID
    columns: list[PreviewColumn]
    # Cell values as stored in the file; ``null`` marks a missing value.
    rows: list[list[str | None]]
    offset: int
    limit: int
    total_rows: int
    column_offset: int
    column_limit: int
    total_columns: int
    max_cell_chars: int
