"""Bounded-memory loading of reference/production data for monitoring.

Only the needed columns are read, in chunks. Datasets larger than ``max_rows`` are
down-sampled with a seeded Bernoulli draw per chunk, which keeps the original row order
(required for sequential detection) and bounds memory. Original files are never changed.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from app.services.datasets.profiling import _PANDAS_NA_VALUES
from app.services.datasets.validation import CsvDialect
from app.services.models.training import _clean_text

_CHUNK_ROWS = 100_000


def load_columns(
    path: Path,
    dialect: CsvDialect,
    all_columns: list[str],
    columns: list[str],
    text_columns: set[str],
    *,
    row_count: int,
    max_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, bool]:
    """Return (frame, sampled). Text columns keep strings (NaN = missing); others are float."""
    needed = [c for c in dict.fromkeys(columns) if c in all_columns]
    sampled = row_count > max_rows
    fraction = max_rows / row_count if sampled else 1.0
    rng = np.random.default_rng(seed)
    parts = []
    reader = pd.read_csv(
        path,
        sep=dialect.delimiter,
        quotechar=dialect.quotechar,
        header=0,
        names=all_columns,
        usecols=needed,
        encoding=dialect.encoding,
        na_values=_PANDAS_NA_VALUES,
        keep_default_na=False,
        skip_blank_lines=True,
        dtype={name: str for name in needed if name in text_columns},
        chunksize=_CHUNK_ROWS,
        engine="c",
    )
    for chunk in reader:
        if sampled:
            chunk = chunk.loc[rng.random(len(chunk)) < fraction]
        parts.append(chunk)
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=needed)
    for name in needed:
        if name in text_columns:
            frame[name] = _clean_text(frame[name])
        else:
            frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float64")
    return frame[needed], sampled
