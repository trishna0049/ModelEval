"""Unit tests for upload validation, preview paging and storage (no database)."""

import os
import stat
from pathlib import Path

import anyio
import pytest

from app.core.exceptions import (
    PayloadTooLargeError,
    UnprocessableError,
    UnsupportedMediaTypeError,
)
from app.services.datasets.preview import read_rows
from app.services.datasets.storage import DatasetStorage
from app.services.datasets.validation import (
    check_content_type,
    check_extension,
    sanitize_filename,
    validate_csv,
)


def _write(tmp_path: Path, content: bytes | str, name: str = "data.csv") -> Path:
    path = tmp_path / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return path


def _validate(path: Path, **overrides: int):
    options = {"max_columns": 100, "row_index_interval": 2, "max_hashed_cells": 10_000}
    options.update(overrides)
    return validate_csv(path, **options)


# -- valid input -------------------------------------------------------------


def test_valid_csv_records_structure(tmp_path: Path) -> None:
    result = _validate(_write(tmp_path, "a,b,c\n1,x,2.5\n2,y,3.5\n3,z,\n"))
    assert result.columns == ["a", "b", "c"]
    assert result.row_count == 3
    assert result.dialect.delimiter == ","
    assert result.dialect.encoding == "utf-8"
    assert result.duplicate_count == 0
    # One offset every `row_index_interval` (2) rows.
    assert len(result.row_offsets) == 2


@pytest.mark.parametrize("delimiter", [";", "\t", "|"])
def test_detects_alternative_delimiters(tmp_path: Path, delimiter: str) -> None:
    lines = [delimiter.join(row) for row in (["a", "b"], ["1", "2"], ["3", "4"])]
    result = _validate(_write(tmp_path, "\n".join(lines) + "\n"))
    assert result.dialect.delimiter == delimiter
    assert result.columns == ["a", "b"]


def test_handles_utf8_bom_crlf_and_quoted_newlines(tmp_path: Path) -> None:
    content = '\ufeff"name","note"\r\n"Ana","line one\r\nline two"\r\n"Bo","ok"\r\n'
    result = _validate(_write(tmp_path, content))
    assert result.dialect.encoding == "utf-8-sig"
    assert result.columns == ["name", "note"]
    assert result.row_count == 2


def test_unnamed_header_columns_are_named_with_warning(tmp_path: Path) -> None:
    result = _validate(_write(tmp_path, ",value\n0,1\n1,2\n"))
    assert result.columns == ["column_1", "value"]
    assert result.warnings and "column_1" in result.warnings[0]


def test_blank_lines_are_ignored(tmp_path: Path) -> None:
    result = _validate(_write(tmp_path, "a,b\n1,2\n\n3,4\n\n"))
    assert result.row_count == 2


# -- duplicates --------------------------------------------------------------


def test_counts_exact_duplicate_rows(tmp_path: Path) -> None:
    content = "a,b\n1,x\n2,y\n1,x\n1,x\n2,y\n3,z\n"
    result = _validate(_write(tmp_path, content))
    assert result.duplicate_count == 3
    assert result.duplicate_examples == [3, 4, 5]
    assert result.duplicate_rows_checked == 6


def test_duplicate_check_respects_cell_budget(tmp_path: Path) -> None:
    content = "a,b\n" + "1,1\n" * 10
    result = _validate(_write(tmp_path, content), max_hashed_cells=8)  # 4 rows x 2 cols
    assert result.duplicate_rows_checked == 4
    assert result.duplicate_count == 3
    assert result.row_count == 10


# -- empty / malformed / unsupported -----------------------------------------


@pytest.mark.parametrize("content", [b"", b"   \n\n", "a,b\n", "a,b\n\n\n"])
def test_rejects_empty_files(tmp_path: Path, content: bytes | str) -> None:
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, content))
    assert error.value.code == "empty_file"


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("a,b,c\n1,2,3\n4,5\n", "Row 2"),
        ("a,b\n1,2,3\n", "Row 1"),
        ('a,b\n1,"unterminated\n', "Malformed CSV"),
        ('a,b\n1,"x"y\n', "Malformed CSV"),
    ],
)
def test_rejects_malformed_csv(tmp_path: Path, content: str, fragment: str) -> None:
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, content))
    assert error.value.code == "invalid_csv"
    assert fragment in error.value.message


def test_rejects_duplicate_column_names(tmp_path: Path) -> None:
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, "a,b,a\n1,2,3\n"))
    assert error.value.code == "invalid_csv"
    assert error.value.details["duplicate_columns"] == ["a"]


def test_rejects_too_many_columns(tmp_path: Path) -> None:
    header = ",".join(f"c{i}" for i in range(6))
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, f"{header}\n{','.join('1' * 6)}\n"), max_columns=5)
    assert "maximum supported is 5" in error.value.message


def test_rejects_invalid_utf8(tmp_path: Path) -> None:
    content = "name,city\nJosé,Köln\n".encode("latin-1")
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, content))
    assert error.value.code == "invalid_encoding"
    assert "Line 2" in error.value.message


def test_rejects_utf16(tmp_path: Path) -> None:
    with pytest.raises(UnprocessableError) as error:
        _validate(_write(tmp_path, "a,b\n1,2\n".encode("utf-16")))
    assert error.value.code == "invalid_encoding"


@pytest.mark.parametrize(
    "content",
    [
        b"PK\x03\x04\x14\x00\x06\x00" + b"\x00" * 32,  # xlsx / zip
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 16,
        b"%PDF-1.7\n",
        b"a,b\n1,\x002\n",  # embedded NUL byte
    ],
)
def test_rejects_binary_content(tmp_path: Path, content: bytes) -> None:
    with pytest.raises(UnsupportedMediaTypeError) as error:
        _validate(_write(tmp_path, content))
    assert error.value.code == "unsupported_file_type"


def test_header_resembling_a_signature_is_still_valid(tmp_path: Path) -> None:
    result = _validate(_write(tmp_path, "MZ_score,PAR1\n1,2\n"))
    assert result.columns == ["MZ_score", "PAR1"]


# -- request-level checks ----------------------------------------------------


@pytest.mark.parametrize("name", ["data.txt", "data.xlsx", "data.csv.exe", "csv"])
def test_rejects_non_csv_extensions(name: str) -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        check_extension(name)


def test_accepts_csv_extension_case_insensitively() -> None:
    check_extension("DATA.CSV")


@pytest.mark.parametrize("content_type", [None, "", "application/json", "image/png"])
def test_rejects_unsupported_content_types(content_type: str | None) -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        check_content_type(content_type)


@pytest.mark.parametrize(
    "content_type", ["text/csv", "text/csv; charset=utf-8", "application/vnd.ms-excel"]
)
def test_accepts_csv_content_types(content_type: str) -> None:
    assert check_content_type(content_type)


def test_sanitize_filename_strips_directories_and_control_chars() -> None:
    assert sanitize_filename("../../etc/pass\x00wd.csv") == "passwd.csv"
    assert sanitize_filename("C:\\Users\\me\\data.csv") == "data.csv"
    with pytest.raises(UnprocessableError):
        sanitize_filename("../")


# -- preview paging ----------------------------------------------------------


def test_preview_reads_any_page_via_offsets(tmp_path: Path) -> None:
    rows = [f'{i},"text {i}\nwith newline",{"" if i % 3 == 0 else i * 10}' for i in range(25)]
    path = _write(tmp_path, "id,note,value\n" + "\n".join(rows) + "\n")
    result = _validate(path, row_index_interval=4)

    def page(offset: int, limit: int, start: int = 0, end: int = 3):
        return read_rows(
            path,
            result.dialect,
            row_offsets=result.row_offsets,
            interval=result.row_index_interval,
            offset=offset,
            limit=limit,
            column_start=start,
            column_end=end,
            max_cell_chars=50,
        )

    assert [row[0] for row in page(0, 3)] == ["0", "1", "2"]
    assert [row[0] for row in page(13, 4)] == ["13", "14", "15", "16"]
    assert [row[0] for row in page(23, 10)] == ["23", "24"]  # bounded by end of file
    assert page(9, 1, 1, 3) == [["text 9\nwith newline", None]]  # missing -> None
    assert page(0, 1)[0][2] is None


def test_preview_truncates_long_cells(tmp_path: Path) -> None:
    path = _write(tmp_path, "a\n" + "x" * 500 + "\n")
    result = _validate(path)
    rows = read_rows(
        path,
        result.dialect,
        row_offsets=result.row_offsets,
        interval=result.row_index_interval,
        offset=0,
        limit=5,
        column_start=0,
        column_end=1,
        max_cell_chars=20,
    )
    assert len(rows[0][0]) == 20 and rows[0][0].endswith("…")


# -- storage -----------------------------------------------------------------


async def _chunks(*parts: bytes, fail_after: int | None = None):
    for index, part in enumerate(parts):
        if fail_after is not None and index == fail_after:
            raise ConnectionError("client went away")
        yield part


def test_storage_receive_promote_is_read_only_and_intact(tmp_path: Path) -> None:
    storage = DatasetStorage(tmp_path)
    storage.ensure_ready()
    upload = anyio.run(lambda: storage.receive(_chunks(b"a,b\n", b"1,2\n"), max_bytes=100))
    assert upload.size_bytes == 8
    import uuid

    key = storage.promote(upload.path, uuid.uuid4())
    path = storage.path_for_key(key)
    assert path.read_bytes() == b"a,b\n1,2\n"
    assert not os.stat(path).st_mode & stat.S_IWRITE
    assert not list(storage.tmp_dir.iterdir())


def test_storage_removes_partial_upload_when_too_large(tmp_path: Path) -> None:
    storage = DatasetStorage(tmp_path)
    storage.ensure_ready()
    with pytest.raises(PayloadTooLargeError):
        anyio.run(lambda: storage.receive(_chunks(b"x" * 60, b"x" * 60), max_bytes=100))
    assert not list(storage.tmp_dir.iterdir())


def test_storage_removes_partial_upload_on_interruption(tmp_path: Path) -> None:
    storage = DatasetStorage(tmp_path)
    storage.ensure_ready()
    with pytest.raises(ConnectionError):
        anyio.run(
            lambda: storage.receive(_chunks(b"a,b\n", b"1,2\n", fail_after=1), max_bytes=100)
        )
    assert not list(storage.tmp_dir.iterdir())


def test_storage_rejects_keys_outside_root(tmp_path: Path) -> None:
    from app.services.datasets.storage import StorageError

    storage = DatasetStorage(tmp_path)
    for key in ("../outside.csv", "/etc/passwd", "datasets/../../x"):
        with pytest.raises(StorageError):
            storage.path_for_key(key)


def test_trash_round_trip(tmp_path: Path) -> None:
    import uuid

    storage = DatasetStorage(tmp_path)
    storage.ensure_ready()
    upload = anyio.run(lambda: storage.receive(_chunks(b"a\n1\n"), max_bytes=100))
    key = storage.promote(upload.path, uuid.uuid4())
    trashed = storage.move_to_trash(key)
    assert trashed is not None and not storage.path_for_key(key).exists()
    storage.restore_from_trash(trashed, key)
    assert storage.path_for_key(key).read_bytes() == b"a\n1\n"
    trashed = storage.move_to_trash(key)
    storage.purge(trashed)  # read-only file must still be removable
    assert not trashed.exists()
    assert storage.move_to_trash(key) is None  # already gone
