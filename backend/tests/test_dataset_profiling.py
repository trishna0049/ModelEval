"""Unit tests for profiling and schema inference (no database)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.schemas.dataset import ColumnProfile, DuplicateStats
from app.services.datasets.inference import infer_schema, looks_like_identifier_name
from app.services.datasets.profiling import (
    ProfileOptions,
    build_profile,
    profile_columns,
    profiled_row_limit,
)
from app.services.datasets.validation import validate_csv

OPTIONS = ProfileOptions(
    chunk_rows=100,
    top_values=5,
    max_tracked_categories=1000,
    histogram_bins=10,
    categorical_max_int_levels=5,
    iqr_multiplier=1.5,
    max_cells=1_000_000,
)


def _profile(
    tmp_path: Path, content: str, options: ProfileOptions = OPTIONS
) -> dict[str, ColumnProfile]:
    path = tmp_path / "data.csv"
    path.write_text(content, encoding="utf-8")
    result = validate_csv(path, max_columns=100, row_index_interval=10, max_hashed_cells=10**6)
    limit = profiled_row_limit(result.row_count, len(result.columns), options.max_cells)
    columns, _ = profile_columns(
        path, result.dialect, result.columns, profiled_rows=limit, options=options
    )
    return {column.name: column for column in columns}


def _csv(**columns: list[object]) -> str:
    frame = pd.DataFrame(columns)
    return frame.to_csv(index=False)


# -- missing values ----------------------------------------------------------


def test_counts_missing_values_including_common_tokens(tmp_path: Path) -> None:
    content = "num,text\n1.5,a\n,b\nNA,\nnull,N/A\n5.25, \nNaN,None\n"
    profile = _profile(tmp_path, content)
    assert profile["num"].missing_count == 4
    assert profile["num"].missing_pct == pytest.approx(100 * 4 / 6, abs=1e-3)
    assert profile["text"].missing_count == 4  # "", "N/A", " ", "None"
    assert profile["num"].kind == "numerical"  # missing tokens do not make it text


# -- type inference ----------------------------------------------------------


def test_integer_float_and_categorical_columns(tmp_path: Path) -> None:
    content = _csv(
        age=[23, 35, 41, 52, 19, 33, 60],
        score=[0.5, 1.25, 3.0, 2.75, 9.5, 4.0, 1.0],
        city=["Oslo", "Rome", "Oslo", "Lima", "Rome", "Oslo", "Lima"],
        flag=["true", "false", "true", "true", "false", "false", "true"],
    )
    profile = _profile(tmp_path, content)
    assert (profile["age"].kind, profile["age"].data_type) == ("numerical", "integer")
    assert (profile["score"].kind, profile["score"].data_type) == ("numerical", "float")
    assert (profile["city"].kind, profile["city"].data_type) == ("categorical", "string")
    assert profile["flag"].data_type == "boolean"
    city = profile["city"].categorical
    assert city is not None
    assert city.unique_count == 3
    assert (city.mode, city.mode_count) == ("Oslo", 3)
    assert [v.value for v in city.top_values] == ["Oslo", "Lima", "Rome"]


def test_integer_with_missing_values_stays_integer(tmp_path: Path) -> None:
    profile = _profile(tmp_path, "n\n1\n\n3\n4\n5\n6\n7\n")
    assert profile["n"].data_type == "integer"


def test_low_cardinality_integer_codes_are_categorical(tmp_path: Path) -> None:
    profile = _profile(tmp_path, _csv(label=[0, 1, 0, 0, 1, 0, 0, 0]))
    label = profile["label"]
    assert (label.kind, label.data_type) == ("categorical", "integer")
    assert label.outliers is None  # never run outlier detection on class codes
    assert label.numeric is not None and label.numeric.mean == pytest.approx(0.25)
    assert label.categorical is not None and label.categorical.minority_pct == pytest.approx(25.0)


def test_column_switching_to_text_in_a_later_chunk(tmp_path: Path) -> None:
    values = [str(i) for i in range(150)] + ["unknown"] * 5
    profile = _profile(tmp_path, "mixed\n" + "\n".join(values) + "\n")
    mixed = profile["mixed"]
    assert mixed.kind == "categorical"
    assert mixed.unique_count == 151
    assert mixed.count == 155
    assert mixed.categorical is not None and mixed.categorical.mode == "unknown"


def test_empty_and_constant_columns(tmp_path: Path) -> None:
    profile = _profile(tmp_path, "e,c,x\n,7,1\n,7,2\n,7,3\n")
    assert profile["e"].kind == "empty" and profile["e"].missing_count == 3
    assert profile["c"].unique_count == 1


# -- statistics ---------------------------------------------------------------


def test_numeric_statistics_match_reference(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    values = np.round(rng.normal(50, 12, size=1234), 4)
    profile = _profile(tmp_path, _csv(x=values.tolist()))
    stats = profile["x"].numeric
    assert stats is not None
    assert stats.count == 1234
    assert stats.mean == pytest.approx(values.mean())
    assert stats.std == pytest.approx(values.std(ddof=1))
    assert stats.median == pytest.approx(np.median(values))
    assert stats.q1 == pytest.approx(np.percentile(values, 25))
    assert stats.q3 == pytest.approx(np.percentile(values, 75))
    assert (stats.min, stats.max) == (pytest.approx(values.min()), pytest.approx(values.max()))
    histogram = profile["x"].histogram
    assert histogram is not None and sum(histogram.counts) == 1234


def test_iqr_outliers(tmp_path: Path) -> None:
    values = list(range(1, 21)) + [1000, -500]
    profile = _profile(tmp_path, _csv(v=values))
    outliers = profile["v"].outliers
    assert outliers is not None and outliers.applicable
    q1, q3 = np.percentile(values, [25, 75])
    assert outliers.lower_fence == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert outliers.upper_fence == pytest.approx(q3 + 1.5 * (q3 - q1))
    assert (outliers.count, outliers.low_count, outliers.high_count) == (2, 1, 1)
    assert outliers.pct == pytest.approx(100 * 2 / 22, abs=1e-3)


def test_iqr_not_applicable_when_iqr_is_zero(tmp_path: Path) -> None:
    values = [0.0] * 30 + [5.5, 7.25]
    outliers = _profile(tmp_path, _csv(v=values))["v"].outliers
    assert outliers is not None and not outliers.applicable and outliers.count is None


def test_sampling_limits_profiled_rows(tmp_path: Path) -> None:
    content = _csv(a=list(range(500)), b=list(range(500)))
    options = ProfileOptions(**{**OPTIONS.__dict__, "max_cells": 400})
    path = tmp_path / "data.csv"
    path.write_text(content)
    result = validate_csv(path, max_columns=10, row_index_interval=10, max_hashed_cells=400)
    limit = profiled_row_limit(result.row_count, 2, options.max_cells)
    columns, rows_read = profile_columns(
        path, result.dialect, result.columns, profiled_rows=limit, options=options
    )
    assert limit == rows_read == 200
    report = build_profile(
        columns,
        total_rows=500,
        profiled_rows=rows_read,
        duplicates=DuplicateStats(count=0, pct=0, rows_checked=200, example_rows=[]),
        identifier_columns=[],
    )
    assert report.summary.is_sample
    assert any(alert.code == "profile_sampled" for alert in report.alerts)


# -- schema inference ---------------------------------------------------------


def test_identifier_detection(tmp_path: Path) -> None:
    n = 40
    content = _csv(
        customerId=[f"C{i:04d}" for i in range(n)],
        row=list(range(n)),
        amount=[round(i * 1.37, 2) for i in range(n)],
        group=[i % 4 for i in range(n)],
    )
    schema = infer_schema(list(_profile(tmp_path, content).values()))
    assert set(schema.identifier_columns) == {"customerId", "row"}
    assert "amount" not in schema.identifier_columns  # unique floats are measurements
    assert schema.recommended_feature_columns == ["amount", "group"]


@pytest.mark.parametrize("name", ["id", "user_id", "customerID", "orderId", "UUID", "Unnamed: 0"])
def test_identifier_names(name: str) -> None:
    assert looks_like_identifier_name(name)


@pytest.mark.parametrize("name", ["paid", "valid", "PAID", "width", "Amount"])
def test_non_identifier_names(name: str) -> None:
    assert not looks_like_identifier_name(name)


def test_target_is_suggested_but_never_selected(tmp_path: Path) -> None:
    n = 200
    content = _csv(
        f1=[i * 0.5 for i in range(n)],
        f2=[(i * 7) % 13 for i in range(n)],
        Class=[1 if i % 50 == 0 else 0 for i in range(n)],
    )
    schema = infer_schema(list(_profile(tmp_path, content).values()))
    top = schema.target_suggestions[0]
    assert top.column == "Class" and top.confidence == "high"
    assert "Class" in schema.recommended_feature_columns  # not silently removed
    assert all(s.column != "f1" for s in schema.target_suggestions)


def test_no_target_suggestion_for_purely_continuous_data(tmp_path: Path) -> None:
    content = _csv(a=[i * 0.1 for i in range(50)], b=[i * 0.7 for i in range(50)])
    assert infer_schema(list(_profile(tmp_path, content).values())).target_suggestions == []


def test_class_imbalance_is_not_a_quality_alert(tmp_path: Path) -> None:
    n = 1000
    content = _csv(x=[i * 0.37 for i in range(n)], Class=[1 if i < 3 else 0 for i in range(n)])
    columns = list(_profile(tmp_path, content).values())
    schema = infer_schema(columns)
    report = build_profile(
        columns,
        total_rows=n,
        profiled_rows=n,
        duplicates=DuplicateStats(count=0, pct=0, rows_checked=n, example_rows=[]),
        identifier_columns=schema.identifier_columns,
    )
    codes = {alert.code for alert in report.alerts}
    assert not any("imbalance" in code or "class" in code for code in codes)
    assert all("Class" not in alert.columns for alert in report.alerts)
    label = next(c for c in report.columns if c.name == "Class")
    assert label.categorical is not None and label.categorical.minority_pct == pytest.approx(0.3)
