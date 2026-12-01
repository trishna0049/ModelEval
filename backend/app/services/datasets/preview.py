"""Paged previews read straight from the stored file.

Validation recorded the byte offset of every ``interval``-th data row, so a page at any
offset costs one seek plus at most ``interval + limit`` parsed rows, independent of the
file size. Only the requested column window is returned and long cells are truncated.
"""

import csv
from pathlib import Path

from app.services.datasets.validation import CsvDialect, is_missing, open_text


def read_rows(
    path: Path,
    dialect: CsvDialect,
    *,
    row_offsets: list[int],
    interval: int,
    offset: int,
    limit: int,
    column_start: int,
    column_end: int,
    max_cell_chars: int,
) -> list[list[str | None]]:
    if not row_offsets or limit <= 0:
        return []
    checkpoint = min(offset // interval, len(row_offsets) - 1)
    skip = offset - checkpoint * interval

    rows: list[list[str | None]] = []
    with open_text(path, dialect, row_offsets[checkpoint]) as text:
        reader = csv.reader(text, delimiter=dialect.delimiter, quotechar=dialect.quotechar)
        for row in reader:
            if not row:
                continue
            if skip:
                skip -= 1
                continue
            rows.append(
                [
                    None
                    if is_missing(cell)
                    else cell if len(cell) <= max_cell_chars else cell[: max_cell_chars - 1] + "…"
                    for cell in row[column_start:column_end]
                ]
            )
            if len(rows) >= limit:
                break
    return rows
