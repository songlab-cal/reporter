"""Content hashes and atomic artifact publication; no manuscript paths."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


COMPLETION_FILE = ".complete"


def write_completion(
    directory: Path,
    *,
    dependencies: dict[str, str],
    outputs: list[str],
) -> dict:
    """Write the completion sentinel last, after hashing every declared output."""
    directory = Path(directory)
    missing = [name for name in outputs if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot complete {directory}; missing outputs: {missing}")
    record = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dependencies": dict(sorted(dependencies.items())),
        "outputs": {name: file_digest(directory / name) for name in sorted(outputs)},
    }
    write_json(directory / COMPLETION_FILE, record)
    return record


def verify_completion(
    directory: Path,
    *,
    dependencies: dict[str, str] | None = None,
) -> dict:
    """Reject an incomplete artifact, changed output, or stale dependency set."""
    directory = Path(directory)
    sentinel = directory / COMPLETION_FILE
    if not sentinel.is_file():
        raise ValueError(f"Incomplete artifact (missing {COMPLETION_FILE}): {directory}")
    record = json.loads(sentinel.read_text())
    if dependencies is not None and record.get("dependencies") != dict(
        sorted(dependencies.items())
    ):
        raise ValueError(f"Stale artifact dependencies: {directory}")
    for name, expected in record.get("outputs", {}).items():
        path = directory / name
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Changed completed output: {path}")
    if not record.get("created_at") or not record.get("outputs"):
        raise ValueError(f"Malformed completion sentinel: {sentinel}")
    return record


@contextmanager
def publish_directory(destination: Path):
    """Build beside the destination, then publish once. Never replace an artifact."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name("." + destination.name + ".lock")
    with exclusive_lock(lock):
        temporary = None
        try:
            if destination.exists():
                raise FileExistsError(destination)
            temporary = Path(
                tempfile.mkdtemp(prefix="." + destination.name + "-", dir=destination.parent)
            )
            yield temporary
            temporary.rename(destination)
        finally:
            if temporary is not None and temporary.exists():
                shutil.rmtree(temporary)


@contextmanager
def exclusive_lock(path: Path):
    """Advisory process lock, automatically released even on SIGKILL.

    Leave the small lock file in place: unlinking it could let another worker
    lock a new inode while a waiter holds the old inode.
    """
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
