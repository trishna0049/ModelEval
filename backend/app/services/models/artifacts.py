"""Model artifact storage (outside the database).

Layout under the configured root::

    <run id>/model.joblib     serialised pipeline + metadata, read-only once written

Artifacts are written to a temporary name and atomically renamed, so a crash never
leaves a truncated file at the final path. Joblib files are pickles: ``load`` only
accepts a file whose SHA-256 matches the value recorded at training time, so only
artifacts this service wrote are ever deserialised.
"""

import hashlib
import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import joblib

ARTIFACT_FILENAME = "model.joblib"


class ArtifactError(Exception):
    pass


class ArtifactIntegrityError(ArtifactError):
    """The stored file does not match its recorded checksum."""


@dataclass(frozen=True)
class SavedArtifact:
    key: str
    size_bytes: int
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _make_writable_and_retry(func, path, _exc):  # type: ignore[no-untyped-def]
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


class ModelArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def ensure_ready(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def is_writable(self) -> bool:
        return self.root.is_dir() and os.access(self.root, os.W_OK)

    @staticmethod
    def key_for(run_id: uuid.UUID) -> str:
        return f"{run_id}/{ARTIFACT_FILENAME}"

    def path_for_key(self, key: str) -> Path:
        relative = PurePosixPath(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError("Invalid artifact key.")
        path = (self.root / Path(*relative.parts)).resolve()
        if not path.is_relative_to(self.root):
            raise ArtifactError("Artifact key escapes the storage root.")
        return path

    def save(self, run_id: uuid.UUID, payload: dict[str, Any]) -> SavedArtifact:
        key = self.key_for(run_id)
        final = self.path_for_key(key)
        final.parent.mkdir(parents=True, exist_ok=True)
        temp = final.with_name(f".{uuid.uuid4().hex}.tmp")
        try:
            joblib.dump(payload, temp, compress=3)
            if final.exists():  # re-run after an interrupted job
                os.chmod(final, stat.S_IWRITE | stat.S_IREAD)
            os.replace(temp, final)
            os.chmod(final, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return SavedArtifact(key=key, size_bytes=final.stat().st_size, sha256=_sha256(final))

    def load(self, key: str, expected_sha256: str) -> dict[str, Any]:
        path = self.path_for_key(key)
        if not path.is_file():
            raise ArtifactError("The model artifact is missing.")
        if _sha256(path) != expected_sha256:
            raise ArtifactIntegrityError("The model artifact does not match its checksum.")
        return joblib.load(path)

    def delete(self, run_id: uuid.UUID) -> None:
        directory = self.path_for_key(self.key_for(run_id)).parent
        if directory.exists():
            shutil.rmtree(directory, onexc=_make_writable_and_retry)
