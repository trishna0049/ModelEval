"""Dataset file storage.

Layout under the configured root::

    tmp/<random>.part             uploads in flight (never referenced by the database)
    datasets/<dataset id>/original.csv
    trash/<dataset id>-<random>/  datasets being deleted

Invariants:
- A file under ``datasets/`` is only created by an atomic rename from ``tmp/`` after it
  has been fully received and validated, so partially written files are never visible.
- Original files are made read-only and never modified.
- Deletion first moves the dataset directory to ``trash/`` (atomic rename) so the
  database transaction can still be rolled back by moving it back.
"""

import hashlib
import logging
import os
import shutil
import stat
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import anyio

from app.core.exceptions import PayloadTooLargeError, ServiceUnavailableError

logger = logging.getLogger(__name__)

ORIGINAL_FILENAME = "original.csv"
_WRITE_BUFFER_BYTES = 1024 * 1024
_STALE_TEMP_SECONDS = 6 * 60 * 60


class StorageError(Exception):
    """Unexpected filesystem failure."""


@dataclass(frozen=True)
class ReceivedUpload:
    path: Path
    size_bytes: int
    sha256: str
    head: bytes


def _make_writable_and_retry(func, path, _exc):  # type: ignore[no-untyped-def]
    # Originals are read-only; on Windows that blocks deletion.
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


class DatasetStorage:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.tmp_dir = self.root / "tmp"
        self.datasets_dir = self.root / "datasets"
        self.trash_dir = self.root / "trash"

    # -- lifecycle -----------------------------------------------------------

    def ensure_ready(self) -> None:
        for directory in (self.tmp_dir, self.datasets_dir, self.trash_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def is_writable(self) -> bool:
        return self.datasets_dir.is_dir() and os.access(self.datasets_dir, os.W_OK)

    def cleanup(self) -> None:
        """Remove stale partial uploads and leftovers of interrupted deletions."""
        now = time.time()
        for part in self.tmp_dir.glob("*.part"):
            try:
                if now - part.stat().st_mtime > _STALE_TEMP_SECONDS:
                    part.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove stale upload %s", part.name)
        for entry in self.trash_dir.iterdir():
            self._remove_tree(entry)

    # -- paths ---------------------------------------------------------------

    @staticmethod
    def key_for(dataset_id: uuid.UUID) -> str:
        return f"datasets/{dataset_id}/{ORIGINAL_FILENAME}"

    def path_for_key(self, key: str) -> Path:
        relative = PurePosixPath(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise StorageError("Invalid storage key.")
        path = (self.root / Path(*relative.parts)).resolve()
        if not path.is_relative_to(self.root):
            raise StorageError("Storage key escapes the storage root.")
        return path

    # -- upload --------------------------------------------------------------

    async def receive(self, chunks: AsyncIterator[bytes], *, max_bytes: int) -> ReceivedUpload:
        """Stream ``chunks`` into a temporary file, enforcing ``max_bytes``.

        Memory use is bounded by the write buffer; the temporary file is removed on
        any failure, including client disconnects.
        """
        try:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ServiceUnavailableError("Dataset storage is unavailable.") from exc

        path = self.tmp_dir / f"{uuid.uuid4().hex}.part"
        hasher = hashlib.sha256()
        size = 0
        head = b""
        buffer = bytearray()

        def flush(handle, data: bytes) -> None:  # type: ignore[no-untyped-def]
            hasher.update(data)
            handle.write(data)

        try:
            handle = await anyio.to_thread.run_sync(lambda: open(path, "wb"))  # noqa: SIM115
            try:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    size += len(chunk)
                    if size > max_bytes:
                        raise PayloadTooLargeError(
                            f"File exceeds the maximum upload size of {_format_bytes(max_bytes)}.",
                            code="file_too_large",
                            details={"max_bytes": max_bytes},
                        )
                    if len(head) < 64 * 1024:
                        head += chunk[: 64 * 1024 - len(head)]
                    buffer += chunk
                    if len(buffer) >= _WRITE_BUFFER_BYTES:
                        data = bytes(buffer)
                        buffer.clear()
                        await anyio.to_thread.run_sync(flush, handle, data)
                if buffer:
                    await anyio.to_thread.run_sync(flush, handle, bytes(buffer))
                await anyio.to_thread.run_sync(lambda: (handle.flush(), os.fsync(handle.fileno())))
            finally:
                await anyio.to_thread.run_sync(handle.close)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return ReceivedUpload(path=path, size_bytes=size, sha256=hasher.hexdigest(), head=head)

    def promote(self, temp_path: Path, dataset_id: uuid.UUID) -> str:
        """Atomically move a validated upload into place and make it read-only."""
        key = self.key_for(dataset_id)
        final_path = self.path_for_key(key)
        try:
            final_path.parent.mkdir(parents=True, exist_ok=False)
            os.replace(temp_path, final_path)
            os.chmod(final_path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        except OSError as exc:
            self._remove_tree(final_path.parent)
            raise StorageError("Could not store the uploaded file.") from exc
        return key

    def discard(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary upload %s", path.name)

    # -- deletion ------------------------------------------------------------

    def move_to_trash(self, key: str) -> Path | None:
        """Move a dataset's directory to trash. Returns None if it was already gone."""
        directory = self.path_for_key(key).parent
        if not directory.exists():
            return None
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        target = self.trash_dir / f"{directory.name}-{uuid.uuid4().hex[:8]}"
        try:
            os.replace(directory, target)
        except OSError as exc:
            raise StorageError("Could not remove the dataset file.") from exc
        return target

    def restore_from_trash(self, trashed: Path, key: str) -> None:
        directory = self.path_for_key(key).parent
        os.replace(trashed, directory)

    def purge(self, trashed: Path) -> None:
        self._remove_tree(trashed)

    def remove_dataset_dir(self, key: str) -> None:
        self._remove_tree(self.path_for_key(key).parent)

    @staticmethod
    def _remove_tree(path: Path) -> None:
        if not path.exists():
            return
        try:
            if path.is_dir():
                shutil.rmtree(path, onexc=_make_writable_and_retry)
            else:
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
                path.unlink()
        except OSError:
            # Leftovers in trash/ are retried by cleanup() on the next start.
            logger.warning("Could not remove %s; it will be retried later", path.name)


def _format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"
