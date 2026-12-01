"""Chunked data profiling.

The file is read once with pandas in chunks of ``chunk_rows`` rows, so parsing memory
is bounded by the chunk size. Per column the profiler keeps:

- numeric columns: the parsed float64 values (8 bytes per value), giving exact
  quantiles, distinct counts and IQR outliers;
- text columns: a 64-bit hash per distinct value per chunk (exact distinct counts)
  and value frequencies for at most ``max_tracked_categories`` distinct values.

The number of profiled rows is capped by ``max_cells`` (rows x columns), which bounds
total memory; when a file is larger the report states that it covers a leading
sample. Profiling never modifies the source file.
"""

import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from app.schemas.dataset import (
    CategoricalStats,
    ColumnProfile,
    DatasetProfile,
    DuplicateStats,
    Histogram,
    NumericStats,
    OutlierStats,
    ProfileSummary,
    QualityAlert,
    ValueCount,
)
from app.services.datasets.validation import MISSING_TOKENS, CsvDialect

PROFILER_VERSION = "1"
_MAX_VALUE_CHARS = 100
_MAX_BALANCE_LEVELS = 50
_PANDAS_NA_VALUES = sorted(
    {variant for token in MISSING_TOKENS for variant in (token, token.upper(), token.title())}
)


@dataclass(frozen=True)
class ProfileOptions:
    chunk_rows: int
    top_values: int
    max_tracked_categories: int
    histogram_bins: int
    categorical_max_int_levels: int
    iqr_multiplier: float
    max_cells: int

    def fingerprint(self) -> str:
        payload = json.dumps({"version": PROFILER_VERSION, **asdict(self)}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


def profiled_row_limit(row_count: int, column_count: int, max_cells: int) -> int:
    return min(row_count, max(1, max_cells // max(1, column_count)))


def _pct(part: int | float, whole: int | float) -> float:
    return round(100.0 * part / whole, 4) if whole else 0.0


def _num(value: float | np.floating | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _format_number(value: float) -> str:
    if math.isfinite(value) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return repr(float(value))


def _clip(text: str) -> str:
    return text if len(text) <= _MAX_VALUE_CHARS else text[: _MAX_VALUE_CHARS - 1] + "…"


class _ColumnAccumulator:
    """Streaming state for one column."""

    def __init__(self, name: str, max_tracked: int) -> None:
        self.name = name
        self.max_tracked = max_tracked
        self.count = 0
        self.missing = 0
        self.numeric = True
        self.numeric_parts: list[np.ndarray] = []
        self.hash_parts: list[np.ndarray] = []
        self.counts: dict[str, int] = {}
        self.counts_exact = True

    def add_numeric(self, values: np.ndarray) -> None:
        if not values.size:
            return
        self.count += int(values.size)
        if self.numeric:
            self.numeric_parts.append(values)
        else:
            self._track_text(np.array([_format_number(v) for v in values], dtype=object))

    def add_text(self, values: np.ndarray) -> None:
        if not values.size:
            return
        if self.numeric:
            # Text chunks can still be numeric (e.g. stray whitespace defeated pandas'
            # inference); only demote the column when a value really is not a number.
            parsed = pd.to_numeric(
                pd.Series(values, dtype=object).str.strip(), errors="coerce"
            ).to_numpy(dtype=np.float64, na_value=np.nan)
            if not np.isnan(parsed).any():
                self.add_numeric(parsed)
                return
            self._demote_to_text()
        self.count += int(values.size)
        self._track_text(values)

    def _demote_to_text(self) -> None:
        self.numeric = False
        parts, self.numeric_parts = self.numeric_parts, []
        for part in parts:
            self._track_text(np.array([_format_number(v) for v in part], dtype=object))

    def _track_text(self, values: np.ndarray) -> None:
        self.hash_parts.append(np.unique(pd.util.hash_array(values)))
        frequencies = pd.Series(values, dtype=object).value_counts(sort=False)
        counts = self.counts
        for value, count in zip(frequencies.index, frequencies.to_numpy(), strict=True):
            key = str(value)
            if key in counts:
                counts[key] += int(count)
            elif len(counts) < self.max_tracked:
                counts[key] = int(count)
            else:
                self.counts_exact = False


def _iter_chunks(
    path: Path, dialect: CsvDialect, columns: list[str], nrows: int, chunk_rows: int
) -> Iterable[pd.DataFrame]:
    return pd.read_csv(
        path,
        sep=dialect.delimiter,
        quotechar=dialect.quotechar,
        doublequote=True,
        header=0,
        names=columns,
        encoding=dialect.encoding,
        na_values=_PANDAS_NA_VALUES,
        keep_default_na=False,
        skip_blank_lines=True,
        chunksize=chunk_rows,
        nrows=nrows,
        engine="c",
    )


def _consume(chunk: pd.DataFrame, accumulators: list[_ColumnAccumulator]) -> None:
    for position, accumulator in enumerate(accumulators):
        series = chunk.iloc[:, position]
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            values = series.to_numpy(dtype=np.float64, na_value=np.nan)
            missing = np.isnan(values)
            accumulator.missing += int(missing.sum())
            accumulator.add_numeric(values[~missing])
            continue

        present = series.notna().to_numpy()
        raw = series.to_numpy(dtype=object)[present]
        raw = np.array([str(value) for value in raw], dtype=object) if raw.size else raw
        if raw.size:
            tokens = pd.Series(raw, dtype=object).str.strip().str.lower()
            token_missing = tokens.isin(MISSING_TOKENS).to_numpy()
        else:
            token_missing = np.zeros(0, dtype=bool)
        accumulator.missing += int((~present).sum() + token_missing.sum())
        accumulator.add_text(raw[~token_missing])


def _iqr_outliers(finite: np.ndarray, q1: float, q3: float, multiplier: float) -> OutlierStats:
    if finite.size < 4:
        return OutlierStats(
            applicable=False, multiplier=multiplier, note="Too few values for the IQR rule."
        )
    iqr = q3 - q1
    if iqr <= 0:
        return OutlierStats(
            applicable=False,
            multiplier=multiplier,
            note=(
                "The interquartile range is zero (at least half of the values are identical), "
                "so the IQR rule cannot separate outliers for this column."
            ),
        )
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    low = int((finite < lower).sum())
    high = int((finite > upper).sum())
    return OutlierStats(
        applicable=True,
        multiplier=multiplier,
        lower_fence=_num(lower),
        upper_fence=_num(upper),
        count=low + high,
        pct=_pct(low + high, finite.size),
        low_count=low,
        high_count=high,
    )


def _categorical_stats(
    items: list[tuple[str, int]],
    *,
    total: int,
    unique_count: int,
    unique_exact: bool,
    counts_exact: bool,
    top_n: int,
) -> CategoricalStats:
    ordered = sorted(items, key=lambda item: (-item[1], item[0]))
    top = ordered[:top_n]
    top_values = [ValueCount(value=_clip(v), count=c, pct=_pct(c, total)) for v, c in top]
    mode = top[0] if top else None

    minority_pct = imbalance_ratio = None
    if counts_exact and unique_exact and 2 <= unique_count <= _MAX_BALANCE_LEVELS:
        smallest = min(count for _, count in ordered)
        largest = ordered[0][1]
        minority_pct = _pct(smallest, total)
        imbalance_ratio = round(largest / smallest, 4)

    return CategoricalStats(
        unique_count=unique_count,
        unique_count_exact=unique_exact,
        mode=_clip(mode[0]) if mode else None,
        mode_count=mode[1] if mode else None,
        mode_pct=_pct(mode[1], total) if mode else None,
        top_values=top_values,
        other_count=max(0, total - sum(c for _, c in top)),
        top_values_exact=counts_exact,
        minority_pct=minority_pct,
        imbalance_ratio=imbalance_ratio,
    )


def _finalize(acc: _ColumnAccumulator, rows: int, options: ProfileOptions) -> ColumnProfile:
    base = {
        "name": acc.name,
        "count": acc.count,
        "missing_count": acc.missing,
        "missing_pct": _pct(acc.missing, rows),
    }
    if acc.count == 0:
        return ColumnProfile(
            **base,
            kind="empty",
            kind_reason="Every value is missing.",
            data_type="empty",
            unique_count=0,
            unique_count_exact=True,
        )

    if acc.numeric:
        values = np.concatenate(acc.numeric_parts)
        acc.numeric_parts = []
        finite = values[np.isfinite(values)]
        distinct, distinct_counts = np.unique(values, return_counts=True)
        unique_count = int(distinct.size)
        integral = bool(finite.size) and bool(np.all(finite == np.floor(finite)))
        data_type = "integer" if integral else "float"

        if integral and unique_count <= options.categorical_max_int_levels:
            kind = "categorical"
            kind_reason = (
                f"Integer codes with {unique_count} distinct value(s) are treated as categories "
                f"(threshold: at most {options.categorical_max_int_levels})."
            )
        else:
            kind = "numerical"
            kind_reason = (
                "All non-missing values are integers."
                if integral
                else "All non-missing values are numbers with a fractional part."
            )

        if finite.size:
            minimum, q1, median, q3, maximum = (
                float(v) for v in np.percentile(finite, [0, 25, 50, 75, 100])
            )
            mean = float(finite.mean())
            std = float(finite.std(ddof=1)) if finite.size > 1 else None
        else:
            minimum = q1 = median = q3 = maximum = mean = math.nan
            std = None
        numeric = NumericStats(
            count=acc.count,
            mean=_num(mean),
            std=_num(std),
            min=_num(minimum),
            q1=_num(q1),
            median=_num(median),
            q3=_num(q3),
            max=_num(maximum),
            zero_count=int((finite == 0).sum()),
            negative_count=int((finite < 0).sum()),
            non_finite_count=int(values.size - finite.size),
        )

        outliers = histogram = categorical = None
        if kind == "numerical" and finite.size:
            outliers = _iqr_outliers(finite, q1, q3, options.iqr_multiplier)
            counts, edges = np.histogram(finite, bins=options.histogram_bins)
            histogram = Histogram(
                bin_edges=[float(e) for e in edges], counts=[int(c) for c in counts]
            )
        if kind == "categorical":
            items = [
                (_format_number(float(v)), int(c))
                for v, c in zip(distinct, distinct_counts, strict=True)
            ]
            categorical = _categorical_stats(
                items,
                total=acc.count,
                unique_count=unique_count,
                unique_exact=True,
                counts_exact=True,
                top_n=options.top_values,
            )
        return ColumnProfile(
            **base,
            kind=kind,
            kind_reason=kind_reason,
            data_type=data_type,
            unique_count=unique_count,
            unique_count_exact=True,
            numeric=numeric,
            outliers=outliers,
            histogram=histogram,
            categorical=categorical,
        )

    unique_count = int(np.unique(np.concatenate(acc.hash_parts)).size)
    acc.hash_parts = []
    is_boolean = acc.counts_exact and {key.strip().lower() for key in acc.counts} <= {
        "true",
        "false",
    }
    if is_boolean:
        kind_reason = "Values are true/false."
    elif unique_count > 0.5 * acc.count and unique_count > 50:
        kind_reason = (
            "Contains non-numeric values; high cardinality suggests free text or identifiers."
        )
    else:
        kind_reason = "Contains non-numeric values."
    categorical = _categorical_stats(
        list(acc.counts.items()),
        total=acc.count,
        unique_count=unique_count,
        unique_exact=True,
        counts_exact=acc.counts_exact,
        top_n=options.top_values,
    )
    return ColumnProfile(
        **base,
        kind="categorical",
        kind_reason=kind_reason,
        data_type="boolean" if is_boolean else "string",
        unique_count=unique_count,
        unique_count_exact=True,
        categorical=categorical,
    )


def profile_columns(
    path: Path,
    dialect: CsvDialect,
    columns: list[str],
    *,
    profiled_rows: int,
    options: ProfileOptions,
) -> tuple[list[ColumnProfile], int]:
    """Profile each column. Returns (column profiles, rows actually read)."""
    accumulators = [_ColumnAccumulator(name, options.max_tracked_categories) for name in columns]
    rows_read = 0
    for chunk in _iter_chunks(path, dialect, columns, profiled_rows, options.chunk_rows):
        rows_read += len(chunk)
        _consume(chunk, accumulators)
    profiles = []
    for accumulator in accumulators:
        profiles.append(_finalize(accumulator, rows_read, options))
    return profiles, rows_read


def build_profile(
    columns: list[ColumnProfile],
    *,
    total_rows: int,
    profiled_rows: int,
    duplicates: DuplicateStats,
    identifier_columns: list[str],
) -> DatasetProfile:
    total_columns = len(columns)
    total_cells = profiled_rows * total_columns
    missing_cells = sum(column.missing_count for column in columns)
    with_missing = [column for column in columns if column.missing_count]
    with_outliers = [
        column for column in columns if column.outliers and (column.outliers.count or 0) > 0
    ]
    outlier_values = sum(column.outliers.count or 0 for column in with_outliers if column.outliers)
    empty = [column.name for column in columns if column.kind == "empty"]
    constant = [
        column.name for column in columns if column.kind != "empty" and column.unique_count == 1
    ]
    non_finite = [
        column.name
        for column in columns
        if column.numeric is not None and column.numeric.non_finite_count
    ]
    mostly_missing = [column.name for column in columns if column.missing_pct >= 50]

    alerts: list[QualityAlert] = []
    is_sample = profiled_rows < total_rows
    if is_sample:
        alerts.append(
            QualityAlert(
                code="profile_sampled",
                severity="info",
                message=(
                    f"Column statistics cover the first {profiled_rows:,} of {total_rows:,} rows "
                    "(profiling cell limit)."
                ),
            )
        )
    if duplicates.count:
        alerts.append(
            QualityAlert(
                code="duplicate_rows",
                severity="warning",
                message=(
                    f"{duplicates.count:,} row(s) ({duplicates.pct:.2f}%) exactly repeat an "
                    "earlier row."
                ),
            )
        )
    if with_missing:
        worst = max(column.missing_pct for column in with_missing)
        alerts.append(
            QualityAlert(
                code="missing_values",
                severity="warning" if worst >= 5 else "info",
                message=(
                    f"{len(with_missing)} column(s) contain missing values "
                    f"({missing_cells:,} cells, {_pct(missing_cells, total_cells):.2f}% of all cells)."
                ),
                columns=[column.name for column in with_missing],
            )
        )
    if mostly_missing:
        alerts.append(
            QualityAlert(
                code="mostly_missing",
                severity="warning",
                message=f"{len(mostly_missing)} column(s) are at least 50% missing.",
                columns=mostly_missing,
            )
        )
    if empty:
        alerts.append(
            QualityAlert(
                code="empty_columns",
                severity="warning",
                message=f"{len(empty)} column(s) contain no values at all.",
                columns=empty,
            )
        )
    if constant:
        alerts.append(
            QualityAlert(
                code="constant_columns",
                severity="warning",
                message=f"{len(constant)} column(s) hold a single value and carry no information.",
                columns=constant,
            )
        )
    if non_finite:
        alerts.append(
            QualityAlert(
                code="non_finite_values",
                severity="warning",
                message=(
                    f"{len(non_finite)} numerical column(s) contain infinite values, which are "
                    "excluded from their statistics."
                ),
                columns=non_finite,
            )
        )
    if with_outliers:
        alerts.append(
            QualityAlert(
                code="outliers",
                severity="info",
                message=(
                    f"{len(with_outliers)} numerical column(s) have values outside the IQR fences "
                    f"({outlier_values:,} values in total). Outliers are flagged, not removed; "
                    "they may be valid extreme observations."
                ),
                columns=[column.name for column in with_outliers],
            )
        )
    if identifier_columns:
        alerts.append(
            QualityAlert(
                code="identifier_columns",
                severity="info",
                message=(
                    f"{len(identifier_columns)} column(s) look like identifiers and are excluded "
                    "from the recommended features."
                ),
                columns=identifier_columns,
            )
        )

    summary = ProfileSummary(
        total_rows=total_rows,
        total_columns=total_columns,
        profiled_rows=profiled_rows,
        is_sample=is_sample,
        numerical_columns=sum(column.kind == "numerical" for column in columns),
        categorical_columns=sum(column.kind == "categorical" for column in columns),
        empty_columns=len(empty),
        total_cells=total_cells,
        missing_cells=missing_cells,
        missing_cells_pct=_pct(missing_cells, total_cells),
        columns_with_missing=len(with_missing),
        columns_with_outliers=len(with_outliers),
        outlier_values=outlier_values,
    )
    notes = [
        "Missing values, duplicate rows and outliers are measured independently; one row "
        "can contribute to more than one of them.",
        "Duplicate rows are exact matches across all columns, compared as written in the file.",
        "Outliers use the IQR rule (values below Q1 - k*IQR or above Q3 + k*IQR) and are only "
        "computed for numerical columns, not for categorical codes such as 0/1 labels.",
        "Class balance of categorical columns is reported as distribution information, not "
        "as a data-quality issue: imbalanced targets are common and valid.",
        "Profiling reads the stored file and never modifies it.",
    ]
    return DatasetProfile(
        summary=summary, duplicates=duplicates, alerts=alerts, columns=columns, notes=notes
    )
