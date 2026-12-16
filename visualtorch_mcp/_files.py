"""Artifact file helpers shared by the MCP server process and its render worker."""

from __future__ import annotations

import os
import secrets
import stat
from contextlib import suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

STAGING_PREFIX = ".visualtorch-mcp-"
_STAGING_ATTEMPTS = 100
_DEFAULT_FILE_MODE = 0o666
_OWNER_READ_WRITE = stat.S_IRUSR | stat.S_IWUSR


def reserve_staging_path(directory: Path, suffix: str, *, replaces: Path | None = None) -> Path:
    """Create an empty, uniquely named staging file in the artifact's directory.

    ``tempfile.mkstemp`` always creates mode 0600 files, and Pillow keeps that mode when it
    rewrites the file. A new artifact's staging file is created with 0666 instead, so the process
    umask decides its permissions as it would for a file the renderer wrote directly. When the
    staging file will replace an existing file, it starts with that file's (possibly stricter)
    mode, so the new content is never more readable while it is staged than after publication.
    The owner can always read and write it while it is staged, even when the file it replaces
    is read-only, because Pillow reopens it for writing and the worker reads it back to verify
    it. :func:`publish_artifact` then gives it the replaced file's exact mode.
    """
    mode = _DEFAULT_FILE_MODE
    if replaces is not None and os.name != "nt":
        with suppress(OSError):
            mode = stat.S_IMODE(replaces.stat().st_mode) | _OWNER_READ_WRITE
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    for _ in range(_STAGING_ATTEMPTS):
        candidate = directory / f"{STAGING_PREFIX}{secrets.token_hex(8)}{suffix}"
        try:
            descriptor = os.open(candidate, flags, mode)
        except FileExistsError:
            continue
        os.close(descriptor)
        return candidate
    message = f"Could not reserve a unique staging file in {directory}."
    raise FileExistsError(message)


def is_staging_path(path: Path) -> bool:
    """Return whether ``path`` is named like a file created by :func:`reserve_staging_path`."""
    return path.name.startswith(STAGING_PREFIX)


def publish_artifact(staging_path: Path, output_path: Path) -> None:
    """Atomically move a finished staging file to its final path.

    When the destination already exists its permission bits are kept, as they would be if the
    file had been rewritten in place, instead of being replaced by the staging file's mode.
    """
    if os.name != "nt":
        with suppress(FileNotFoundError):
            staging_path.chmod(stat.S_IMODE(output_path.stat().st_mode))
    staging_path.replace(output_path)
