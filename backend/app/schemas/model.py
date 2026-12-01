"""Request/response models for model training, evaluation and the registry."""

import re
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TaskTypeLiteral = Literal["classification", "regression"]
RunStatusLiteral = Literal["queued", "running", "completed", "failed"]
SplitStrategy = Literal["random", "chronological"]
ClassWeighting = Literal["none", "balanced"]

_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,99}$")


# ---------------------------------------------------------------------------
# Algorithm catalog
# ---------------------------------------------------------------------------


class HyperparameterSpec(BaseModel):
    name: str
    label: str
    type: Literal["int", "float", "bool", "choice"]
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    choices: list[str] | None = None
    nullable: bool = False
    description: str


class AlgorithmSpec(BaseModel):
    id: str
    name: str
    task_type: TaskTypeLiteral
    description: str
    supports_class_weighting: bool
    hyperparameters: list[HyperparameterSpec]


class TimeColumnCandidate(BaseModel):
    name: str
    reason: str


class TrainingOptions(BaseModel):
    dataset_id: uuid.UUID
    suggested_task_type: TaskTypeLiteral | None
    task_type_reason: str
    target_column: str | None
    feature_columns: list[str]
    time_column_candidates: list[TimeColumnCandidate]
    selection_saved: bool


# ---------------------------------------------------------------------------
# Training requests
# ---------------------------------------------------------------------------


class SplitConfig(BaseModel):
    strategy: SplitStrategy = "random"
    train_fraction: float = Field(default=0.7, ge=0.1, le=0.9)
    validation_fraction: float = Field(default=0.15, ge=0.05, le=0.45)
    test_fraction: float = Field(default=0.15, ge=0.05, le=0.45)
    # Random splits only: preserve class proportions in every split (classification).
    stratify: bool = True
    # Chronological splits only: rows are ordered by this column; the earliest rows
    # train, later rows validate and the latest rows test.
    time_column: str | None = Field(default=None, max_length=255)

    @model_validator(mode="after")
    def _check(self) -> "SplitConfig":
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1 (got {total:.4f}).")
        if self.strategy == "chronological" and not self.time_column:
            raise ValueError("A chronological split requires a time column.")
        if self.strategy == "random" and self.time_column:
            raise ValueError("time_column is only used by chronological splits.")
        return self


class TrainingRequest(BaseModel):
    dataset_id: uuid.UUID
    name: str | None = Field(default=None, max_length=255)
    task_type: TaskTypeLiteral
    algorithm: str = Field(max_length=64)
    target_column: str = Field(min_length=1, max_length=255)
    feature_columns: list[str] = Field(min_length=1)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    split: SplitConfig = Field(default_factory=SplitConfig)
    class_weighting: ClassWeighting = "none"
    positive_class: str | None = Field(default=None, max_length=255)
    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @field_validator("feature_columns")
    @classmethod
    def _unique_features(cls, value: list[str]) -> list[str]:
        duplicates = sorted({name for name in value if value.count(name) > 1})
        if duplicates:
            raise ValueError(f"Duplicate feature columns: {', '.join(duplicates)}")
        return value

    @model_validator(mode="after")
    def _check(self) -> "TrainingRequest":
        if self.target_column in self.feature_columns:
            raise ValueError(
                "The target column cannot also be a feature (that would leak the answer)."
            )
        if self.task_type == "regression" and self.class_weighting != "none":
            raise ValueError("Class weighting only applies to classification.")
        if self.task_type == "regression" and self.positive_class is not None:
            raise ValueError("positive_class only applies to classification.")
        if self.split.time_column == self.target_column:
            raise ValueError("The time column cannot be the target.")
        return self


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class SplitSizes(BaseModel):
    train: int
    validation: int
    test: int
    rows_used: int
    rows_dropped_missing_target: int
    rows_dropped_missing_time: int = 0


class RunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    dataset_id: uuid.UUID | None
    dataset_name: str
    task_type: TaskTypeLiteral
    algorithm: str
    target_column: str
    status: RunStatusLiteral
    progress_stage: str | None
    error_message: str | None
    random_seed: int
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    training_ms: int | None
    # Held-out test metrics only (never training-set performance).
    test_metrics: dict[str, Any] | None = None
    registered_as: str | None = None


class RunDetail(RunSummary):
    dataset_sha256: str
    feature_columns: list[str]
    hyperparameters: dict[str, Any]
    split_config: dict[str, Any]
    class_weighting: ClassWeighting
    positive_class: str | None
    warnings: list[str]
    split_sizes: SplitSizes | None
    metrics: dict[str, Any] | None
    details: dict[str, Any] | None
    artifact_key: str | None
    artifact_size_bytes: int | None
    artifact_sha256: str | None
    environment: dict[str, Any] | None
    updated_at: datetime


class RunPage(BaseModel):
    items: list[RunSummary]
    total: int
    page: int
    page_size: int
    pages: int


class ModelsOverview(BaseModel):
    total_runs: int
    queued_runs: int
    running_runs: int
    completed_runs: int
    failed_runs: int
    registered_models: int
    model_versions: int


class ComparedRun(BaseModel):
    id: uuid.UUID
    name: str
    algorithm: str
    dataset_name: str
    target_column: str
    feature_count: int
    class_weighting: ClassWeighting
    split_strategy: SplitStrategy
    random_seed: int
    metrics: dict[str, Any]
    registered_as: str | None


class RunComparison(BaseModel):
    task_type: TaskTypeLiteral
    metric_names: list[str]
    lower_is_better: list[str]
    runs: list[ComparedRun]
    notes: list[str]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    run_id: uuid.UUID
    model_name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("model_name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        value = value.strip()
        if not _MODEL_NAME.fullmatch(value):
            raise ValueError(
                "Model names use letters, digits, spaces, '.', '_' or '-' and start with a "
                "letter or digit."
            )
        return value


class ModelVersionOut(BaseModel):
    id: uuid.UUID
    version: int
    description: str | None
    created_at: datetime
    run: RunSummary


class RegisteredModelOut(BaseModel):
    id: uuid.UUID
    name: str
    task_type: TaskTypeLiteral
    description: str | None
    created_at: datetime
    updated_at: datetime
    version_count: int
    latest_version: int | None
    versions: list[ModelVersionOut] = Field(default_factory=list)


class RegisteredModelPage(BaseModel):
    items: list[RegisteredModelOut]
    total: int
