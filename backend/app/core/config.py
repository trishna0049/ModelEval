"""Application configuration loaded from environment variables.

All secrets (e.g. database password) are required and have no defaults, so the
application fails fast at startup if they are missing.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, computed_field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Local development reads the repo-root .env (or backend/.env if present).
        # In Docker, values are injected as real environment variables.
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "ModelEval API"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_v1_prefix: str = "/api/v1"

    # CORS: comma-separated list of allowed origins.
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # Database
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout_seconds: int = 30
    db_connect_timeout_seconds: int = 3
    db_echo: bool = False

    # Dataset storage. Relative paths resolve against the working directory.
    dataset_storage_dir: Path = Path("storage")
    # Upload limits.
    dataset_max_upload_mb: float = Field(default=250, gt=0)
    dataset_max_columns: int = Field(default=1000, ge=1)
    # Preview limits.
    dataset_preview_default_rows: int = Field(default=25, ge=1)
    dataset_preview_max_rows: int = Field(default=100, ge=1)
    dataset_preview_max_columns: int = Field(default=100, ge=1)
    dataset_preview_max_cell_chars: int = Field(default=200, ge=16)
    # A byte offset is recorded every N rows so any preview page is a direct seek.
    dataset_row_index_interval: int = Field(default=1000, ge=1)
    # Listing limits.
    dataset_list_max_page_size: int = Field(default=100, ge=1)
    # Profiling limits. Profiling covers at most this many cells (rows x columns);
    # larger files are profiled on their leading rows and the report says so.
    dataset_profile_max_cells: int = Field(default=30_000_000, ge=1)
    dataset_profile_chunk_rows: int = Field(default=50_000, ge=100)
    dataset_profile_top_values: int = Field(default=10, ge=1, le=100)
    dataset_profile_max_tracked_categories: int = Field(default=50_000, ge=10)
    dataset_profile_histogram_bins: int = Field(default=20, ge=2, le=200)
    dataset_profile_column_page_max: int = Field(default=200, ge=1)
    # Integer columns with at most this many distinct values are treated as
    # categorical codes (e.g. 0/1 labels) rather than continuous measurements.
    dataset_categorical_max_int_levels: int = Field(default=5, ge=1)
    dataset_outlier_iqr_multiplier: float = Field(default=1.5, gt=0)
    # Background profiling workers (each holds one dataset's profile in memory).
    dataset_processing_workers: int = Field(default=1, ge=1, le=8)

    # Model artifacts (serialised pipelines) live on disk, never in the database.
    model_storage_dir: Path = Path("storage/models")
    # Concurrent training jobs; each holds one training set in memory.
    model_training_workers: int = Field(default=1, ge=1, le=8)
    # CPU threads per model for estimators that support it (random forest, XGBoost).
    model_training_n_jobs: int = Field(default=2, ge=1, le=64)
    # Datasets with more rows are trained on their leading rows (reported as a warning).
    model_training_max_rows: int = Field(default=2_000_000, ge=100)
    model_max_classes: int = Field(default=50, ge=2)
    # One-hot encoding keeps at most this many categories per column (rest -> "infrequent").
    model_onehot_max_categories: int = Field(default=50, ge=2)
    model_list_max_page_size: int = Field(default=100, ge=1)

    # Monitoring: datasets with more rows are randomly down-sampled (order preserved) to
    # this many rows per side, which bounds memory and keeps tests fast to compute.
    monitoring_max_rows: int = Field(default=500_000, ge=100)
    monitoring_workers: int = Field(default=1, ge=1, le=8)
    monitoring_list_max_page_size: int = Field(default=100, ge=1)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def dataset_max_upload_bytes(self) -> int:
        return int(self.dataset_max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (one per process)."""
    return Settings()  # type: ignore[call-arg]
