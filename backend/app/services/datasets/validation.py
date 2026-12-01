"""Upload validation: file name, declared type, content sniffing and CSV structure.

``validate_csv`` makes a single streaming pass over the file with bounded memory
(one line at a time plus an 8-byte hash per checked row). Besides rejecting
malformed input, the pass records everything later stages need without re-reading
the file: the dialect, column names, exact row count, a sparse byte-offset index
for paged previews and exact duplicate-row statistics.
"""

import codecs
import csv
import io
import re
import unicodedata
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import UnprocessableError, UnsupportedMediaTypeError

ALLOWED_EXTENSIONS = (".csv",)
ACCEPTED_CONTENT_TYPES = (
    "text/csv",
    "application/csv",
    "text/x-csv",
    "application/x-csv",
    "text/comma-separated-values",
    "text/x-comma-separated-values",
    "text/plain",
    # Windows browsers report .csv as an Excel type when Excel is installed.
    "application/vnd.ms-excel",
)
CANDIDATE_DELIMITERS = ",;\t|"
# Tokens treated as missing values (compared case-insensitively after stripping).
MISSING_TOKENS = frozenset(
    {"", "na", "n/a", "nan", "null", "none", "#n/a", "-nan", "<na>", "nat"}
)
MAX_LINE_BYTES = 8 * 1024 * 1024
MAX_FIELD_CHARS = 1024 * 1024
_SNIFF_BYTES = 64 * 1024
_DUPLICATE_EXAMPLES = 10

# Only signatures containing non-text bytes, so a CSV whose header happens to start
# with similar letters is never rejected. Other binary formats are caught by the NUL
# byte check or by UTF-8 validation.
_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "a ZIP archive or Excel workbook (.xlsx)"),
    (b"\xd0\xcf\x11\xe0", "a legacy Office document (.xls)"),
    (b"%PDF-", "a PDF document"),
    (b"\x89PNG", "a PNG image"),
    (b"\xff\xd8\xff", "a JPEG image"),
    (b"\x1f\x8b", "a gzip archive"),
    (b"7z\xbc\xaf", "a 7-Zip archive"),
    (b"Rar!\x1a\x07", "a RAR archive"),
    (b"SQLite format 3\x00", "an SQLite database"),
    (b"\x7fELF", "an executable"),
)

csv.field_size_limit(MAX_FIELD_CHARS)


def is_missing(value: str) -> bool:
    return value.strip().lower() in MISSING_TOKENS


# ---------------------------------------------------------------------------
# Request-level checks (before the body is read)
# ---------------------------------------------------------------------------


def sanitize_filename(raw: str) -> str:
    """Return a display-safe base name. The name is never used to build a path."""
    name = unicodedata.normalize("NFC", raw).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip()
    if not name or name in {".", ".."}:
        raise UnprocessableError("A file name is required.", code="invalid_filename")
    return name[:255]


def check_extension(filename: str) -> None:
    if not filename.lower().endswith(ALLOWED_EXTENSIONS):
        raise UnsupportedMediaTypeError(
            "Only .csv files are supported.",
            code="unsupported_file_type",
            details={"allowed_extensions": list(ALLOWED_EXTENSIONS)},
        )


def check_content_type(content_type: str | None) -> str:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type not in ACCEPTED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"Unsupported content type '{media_type or 'none'}'. Send the file as text/csv.",
            code="unsupported_media_type",
            details={"accepted_content_types": list(ACCEPTED_CONTENT_TYPES)},
        )
    return media_type


def display_name(filename: str) -> str:
    stem = re.sub(r"\.csv$", "", filename, flags=re.IGNORECASE).strip()
    return stem or filename


# ---------------------------------------------------------------------------
# Content checks
# ---------------------------------------------------------------------------


def sniff_content(head: bytes) -> None:
    """Reject files whose leading bytes show they are not text."""
    for signature, description in _BINARY_SIGNATURES:
        if head.startswith(signature):
            raise UnsupportedMediaTypeError(
                f"The file content is {description}, not a CSV text file.",
                code="unsupported_file_type",
            )
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE)):
        raise UnprocessableError(
            "UTF-16/UTF-32 encoded files are not supported. Save the file as UTF-8 CSV.",
            code="invalid_encoding",
        )
    if b"\x00" in head:
        raise UnsupportedMediaTypeError(
            "The file contains binary data (NUL bytes) and is not a valid CSV text file.",
            code="unsupported_file_type",
        )


@dataclass(frozen=True)
class CsvDialect:
    encoding: str  # "utf-8" or "utf-8-sig"
    delimiter: str
    quotechar: str = '"'


@dataclass
class CsvValidationResult:
    dialect: CsvDialect
    columns: list[str]
    row_count: int
    row_offsets: list[int]
    row_index_interval: int
    duplicate_count: int
    duplicate_rows_checked: int
    duplicate_examples: list[int]
    warnings: list[str] = field(default_factory=list)

    def report(self) -> dict[str, Any]:
        return {
            "warnings": self.warnings,
            "duplicates": {
                "count": self.duplicate_count,
                "rows_checked": self.duplicate_rows_checked,
                "example_rows": self.duplicate_examples,
            },
        }


def _invalid_csv(message: str, **details: Any) -> UnprocessableError:
    return UnprocessableError(message, code="invalid_csv", details=details or None)


def _detect_delimiter(sample: str) -> str:
    # Use only complete lines so a truncated final line cannot skew detection.
    if "\n" in sample:
        sample = sample[: sample.rfind("\n")]
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _resolve_header(header: list[str], max_columns: int) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    if len(header) > max_columns:
        raise _invalid_csv(
            f"The file has {len(header)} columns; the maximum supported is {max_columns}.",
            column_count=len(header),
            max_columns=max_columns,
        )
    names = [name.strip() for name in header]
    if all(not name for name in names):
        raise _invalid_csv("The header row is empty. The first row must contain column names.")

    unnamed = [index for index, name in enumerate(names) if not name]
    for index in unnamed:
        names[index] = f"column_{index + 1}"
    if unnamed:
        warnings.append(
            f"{len(unnamed)} column(s) had no name in the header and were named "
            f"column_<position> (e.g. {names[unnamed[0]]})."
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise _invalid_csv(
            f"Column names must be unique. Duplicated: {', '.join(duplicates[:10])}.",
            duplicate_columns=duplicates,
        )
    too_long = [name for name in names if len(name) > 255]
    if too_long:
        raise _invalid_csv("Column names must be at most 255 characters long.")
    return names, warnings


def validate_csv(
    path: Path,
    *,
    max_columns: int,
    row_index_interval: int,
    max_hashed_cells: int,
) -> CsvValidationResult:
    """Validate structure and encoding of the CSV at ``path`` in one streaming pass.

    Raises ``UnprocessableError`` (422) or ``UnsupportedMediaTypeError`` (415) with a
    message suitable for end users.
    """
    with path.open("rb") as handle:
        head = handle.read(_SNIFF_BYTES)
        if not head.strip():
            raise UnprocessableError("The file is empty.", code="empty_file")
        sniff_content(head)

        has_bom = head.startswith(codecs.BOM_UTF8)
        body_head = head[len(codecs.BOM_UTF8) :] if has_bom else head
        sample = codecs.getincrementaldecoder("utf-8")("replace").decode(body_head)
        delimiter = _detect_delimiter(sample)
        dialect = CsvDialect(encoding="utf-8-sig" if has_bom else "utf-8", delimiter=delimiter)

        handle.seek(0)
        state = {"consumed": 0, "line": 0}

        def lines():  # type: ignore[no-untyped-def]
            first = True
            while True:
                raw = handle.readline(MAX_LINE_BYTES + 1)
                if not raw:
                    return
                if len(raw) > MAX_LINE_BYTES and not raw.endswith(b"\n"):
                    raise _invalid_csv(
                        f"Line {state['line'] + 1} is longer than "
                        f"{MAX_LINE_BYTES // (1024 * 1024)} MB.",
                        line=state["line"] + 1,
                    )
                state["consumed"] += len(raw)
                state["line"] += 1
                if first and has_bom:
                    raw = raw[len(codecs.BOM_UTF8) :]
                first = False
                try:
                    yield raw.decode("utf-8")
                except UnicodeDecodeError:
                    raise UnprocessableError(
                        f"Line {state['line']} is not valid UTF-8 text. "
                        "Save the file with UTF-8 encoding and upload it again.",
                        code="invalid_encoding",
                        details={"line": state["line"]},
                    ) from None

        reader = csv.reader(lines(), delimiter=delimiter, quotechar='"', doublequote=True, strict=True)
        try:
            header: list[str] = []
            for candidate in reader:
                if candidate:
                    header = candidate
                    break
            if not header:
                raise UnprocessableError("The file contains no CSV content.", code="empty_file")
            columns, warnings = _resolve_header(header, max_columns)
            expected = len(columns)

            hash_limit = max(1, max_hashed_cells // expected)
            hashes = array("q")
            offsets: list[int] = []
            rows = 0
            previous_end = state["consumed"]
            for row in reader:
                start, previous_end = previous_end, state["consumed"]
                if not row:
                    continue  # blank line
                if len(row) != expected:
                    raise _invalid_csv(
                        f"Row {rows + 1} (line {reader.line_num}) has {len(row)} field(s); "
                        f"expected {expected} to match the header.",
                        row=rows + 1,
                        line=reader.line_num,
                        fields=len(row),
                        expected=expected,
                    )
                if rows % row_index_interval == 0:
                    offsets.append(start)
                if rows < hash_limit:
                    hashes.append(hash(tuple(row)))
                rows += 1
        except csv.Error as exc:
            raise _invalid_csv(
                f"Malformed CSV near line {reader.line_num}: {exc}.", line=reader.line_num
            ) from None

    if rows == 0:
        raise UnprocessableError(
            "The file has a header row but no data rows.", code="empty_file"
        )

    duplicate_count, examples = _duplicates(hashes)
    return CsvValidationResult(
        dialect=dialect,
        columns=columns,
        row_count=rows,
        row_offsets=offsets,
        row_index_interval=row_index_interval,
        duplicate_count=duplicate_count,
        duplicate_rows_checked=len(hashes),
        duplicate_examples=examples,
        warnings=warnings,
    )


def _duplicates(hashes: array) -> tuple[int, list[int]]:
    """Exact-text duplicate rows (a row identical to an earlier row counts once)."""
    if not hashes:
        return 0, []
    values = np.frombuffer(hashes, dtype=np.int64)
    _, first_index = np.unique(values, return_index=True)
    duplicate_count = int(values.size - first_index.size)
    if not duplicate_count:
        return 0, []
    is_first = np.zeros(values.size, dtype=bool)
    is_first[first_index] = True
    examples = (np.flatnonzero(~is_first)[:_DUPLICATE_EXAMPLES] + 1).tolist()
    return duplicate_count, examples


def open_text(path: Path, dialect: CsvDialect, offset: int) -> io.TextIOWrapper:
    """Open the file positioned at a byte offset recorded during validation."""
    handle = path.open("rb")
    handle.seek(offset)
    return io.TextIOWrapper(handle, encoding="utf-8", newline="")
