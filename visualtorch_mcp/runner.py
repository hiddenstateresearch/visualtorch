"""Isolated subprocess runner for VisualTorch rendering jobs."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import nullcontext, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from threading import Event, Lock

from ._files import publish_artifact, reserve_staging_path
from .api_reference import ANIMATION_OUTPUT_FORMATS, DEFAULT_ANIMATION_SUFFIX, normalize_style_name

DEFAULT_OUTPUT_DIR_NAME = "visualtorch_outputs"
MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 600
_ERROR_OUTPUT_LIMIT = 16_000
_WORKER_POLL_INTERVAL_SECONDS = 0.1
_WORKER_STOP_GRACE_SECONDS = 5

# Extensions that name an image format. Only these are swapped for the job's own extension;
# any other dotted tail (``resnet-1.5``, ``model_v1.2``) is part of the file name.
_IMAGE_SUFFIXES = frozenset(
    {
        ".apng",
        ".avif",
        ".bmp",
        ".eps",
        ".gif",
        ".heic",
        ".heif",
        ".ico",
        ".jp2",
        ".jpeg",
        ".jpg",
        ".jxl",
        ".pdf",
        ".png",
        ".svg",
        ".tif",
        ".tiff",
        ".webp",
    },
)

JobKind = Literal["render", "animate"]


class JobCancelledError(RuntimeError):
    """Raised internally when an MCP cancellation stops a rendering worker."""


def normalize_input_shape(value: object) -> tuple[int, ...] | tuple[tuple[int, ...], ...]:
    """Normalize a JSON-friendly input shape into VisualTorch's tuple format."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            message = "input_shape must be valid JSON when provided as a string."
            raise ValueError(message) from exc

    if not isinstance(value, list | tuple) or not value:
        message = "input_shape must be a non-empty list/tuple, or a JSON string containing one."
        raise ValueError(message)

    has_nested = any(isinstance(item, list | tuple) for item in value)
    has_scalar = any(isinstance(item, int) and not isinstance(item, bool) for item in value)
    if has_nested and has_scalar:
        message = "input_shape must be either one flat shape or a list of per-input shapes, not both."
        raise ValueError(message)

    if has_nested:
        return tuple(_normalize_single_shape(item) for item in value)
    return _normalize_single_shape(value)


def default_output_dir() -> Path:
    """Return the directory that receives artifacts when a call gives no ``output_dir``.

    It is worked out for each call from the user's home directory, never from the server's
    working directory: MCP hosts choose that directory themselves, and it is often read-only
    (``/`` for GUI hosts on macOS) or an application install folder.
    """
    try:
        home = Path.home()
    except RuntimeError:
        home = Path(tempfile.gettempdir())
    return home / DEFAULT_OUTPUT_DIR_NAME


def resolve_output_path(
    output_path: str | None,
    output_dir: str | None,
    style: str,
    *,
    job: JobKind = "render",
    workdir: Path | None = None,
) -> Path:
    """Resolve where a job's artifact is written and give it the job's image extension.

    Relative paths never depend on the server's working directory. A relative ``output_path``
    goes below ``output_dir``. A relative ``output_dir`` goes below ``workdir`` when one is
    given, and below :func:`default_output_dir` otherwise. A static render always ends in
    ``.png``; an animation keeps a ``.gif``, ``.apng``, or ``.webp`` extension and otherwise
    ends in ``.gif``.
    """
    if output_path is not None and (not isinstance(output_path, str) or not output_path.strip()):
        message = "output_path must be a non-empty path string when provided."
        raise ValueError(message)

    requested = _user_path(output_path, "output_path") if output_path is not None else None
    base_dir: Path | None = None
    if requested is not None and requested.is_absolute():
        # output_dir plays no part in an absolute output_path, so it is not validated either.
        path = requested
    else:
        base_dir = _resolve_output_dir(output_dir, workdir)
        if requested is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            # No extension here: _with_artifact_suffix below adds the job's own.
            path = base_dir / f"visualtorch_{style}_{stamp}_{uuid.uuid4().hex[:8]}"
        else:
            path = base_dir / requested

    path = _with_artifact_suffix(path, _artifact_suffix(path, job)).resolve()
    if requested is not None and base_dir is not None and not path.is_relative_to(base_dir):
        message = f"relative output_path must stay within output_dir: {base_dir}"
        raise ValueError(message)
    if path.exists() and path.is_dir():
        message = f"output_path points to a directory: {path}"
        raise ValueError(message)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_output_dir(output_dir: str | None, workdir: Path | None) -> Path:
    """Resolve the base directory for generated or relative output paths."""
    if output_dir is None:
        base_dir = default_output_dir()
    else:
        if not isinstance(output_dir, str) or not output_dir.strip():
            message = "output_dir must be a non-empty path string when provided."
            raise ValueError(message)
        base_dir = _user_path(output_dir, "output_dir")
        if not base_dir.is_absolute():
            base_dir = (workdir or default_output_dir()) / base_dir
    base_dir = base_dir.resolve()
    if base_dir.exists() and not base_dir.is_dir():
        message = f"output_dir is not a directory: {base_dir}"
        raise ValueError(message)
    return base_dir


def _user_path(value: str, name: str) -> Path:
    r"""Expand ``~`` in a client path and reject paths that are only partly anchored.

    On Windows, ``C:images`` (drive-relative) and ``\images`` (root-relative) are neither absolute
    nor relative to a base directory: joining them to one switches drive or root, which would make
    them depend on the server's current directory again.
    """
    path = Path(value).expanduser()
    if not path.is_absolute() and (path.drive or path.root):
        message = f"{name} must be an absolute path or a plain relative path, got {value!r}."
        raise ValueError(message)
    return path


def _artifact_suffix(path: Path, job: JobKind) -> str:
    """Pick a job's extension: `.png` for a render, else the requested animation format or `.gif`."""
    if job == "render":
        return ".png"
    requested = path.suffix.lower()
    return requested if requested in ANIMATION_OUTPUT_FORMATS else DEFAULT_ANIMATION_SUFFIX


def _with_artifact_suffix(path: Path, suffix: str) -> Path:
    """Give ``path`` the job's image extension without cutting dotted names short.

    VisualTorch and Pillow infer the file format from the extension, so the tool always uses the
    format it promises instead of, for example, silently writing one frame for a non-GIF path.
    A recognised image extension is swapped (``diagram.jpg`` becomes ``diagram.png``) and a
    matching one keeps its case (``Diagram.PNG``). Any other dotted tail is kept as part of the
    name (``resnet-1.5`` becomes ``resnet-1.5.png``).
    """
    if not path.name or path.name == "..":
        message = f"output_path must name a file, not a directory: {path}"
        raise ValueError(message)
    current = path.suffix.lower()
    if current == suffix:
        return path
    if current in _IMAGE_SUFFIXES:
        return path.with_suffix(suffix)
    return path.with_name(path.name + suffix)


def render_model(
    *,
    source: str,
    input_shape: object,
    style: str = "graph",
    model_expression: str = "model",
    output_path: str | None = None,
    output_dir: str | None = None,
    options: dict[str, Any] | None = None,
    workdir: str | None = None,
    timeout_seconds: int = 120,
    _cancel_event: Event | None = None,
    _cancel_lock: Lock | None = None,
) -> dict[str, Any]:
    """Render a PyTorch model to a PNG in an isolated worker process."""
    return _run_job(
        job="render",
        source=source,
        input_shape=input_shape,
        style=style,
        model_expression=model_expression,
        output_path=output_path,
        output_dir=output_dir,
        options=options,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        cancel_event=_cancel_event,
        cancel_lock=_cancel_lock,
    )


def animate_model(
    *,
    source: str,
    input_shape: object,
    style: str = "graph",
    model_expression: str = "model",
    output_path: str | None = None,
    output_dir: str | None = None,
    options: dict[str, Any] | None = None,
    workdir: str | None = None,
    timeout_seconds: int = 120,
    _cancel_event: Event | None = None,
    _cancel_lock: Lock | None = None,
) -> dict[str, Any]:
    """Animate a PyTorch model to a GIF, APNG, or WebP in an isolated worker process.

    The container follows the ``output_path`` suffix (``.gif``, ``.apng``, or ``.webp``), and
    defaults to GIF.

    Animation controls such as ``frame_duration``, ``final_hold_duration``, ``loop``,
    ``fade_in_duration``, and ``fade_in_steps`` are supplied through ``options`` together with
    style-specific options.
    """
    return _run_job(
        job="animate",
        source=source,
        input_shape=input_shape,
        style=style,
        model_expression=model_expression,
        output_path=output_path,
        output_dir=output_dir,
        options=options,
        workdir=workdir,
        timeout_seconds=timeout_seconds,
        cancel_event=_cancel_event,
        cancel_lock=_cancel_lock,
    )


def _run_job(
    *,
    job: JobKind,
    source: str,
    input_shape: object,
    style: str,
    model_expression: str,
    output_path: str | None,
    output_dir: str | None,
    options: dict[str, Any] | None,
    workdir: str | None,
    timeout_seconds: int,
    cancel_event: Event | None,
    cancel_lock: Lock | None = None,
) -> dict[str, Any]:
    """Validate and run one render or animation job.

    ``cancel_lock`` is the lock the caller holds while it sets ``cancel_event``. The job holds it
    while it checks for cancellation and publishes, so the two steps cannot be split by a cancel.
    """
    source = _require_nonempty_string(source, "source")
    model_expression = _require_nonempty_string(model_expression, "model_expression")
    timeout_seconds = _validate_timeout(timeout_seconds)
    resolved_workdir = _resolve_workdir(workdir)
    if options is not None and not isinstance(options, dict):
        message = "options must be a JSON object."
        raise TypeError(message)

    canonical_style = normalize_style_name(style)
    normalized_shape = normalize_input_shape(input_shape)
    resolved_output_path = resolve_output_path(
        output_path,
        output_dir,
        canonical_style,
        job=job,
        workdir=resolved_workdir,
    )
    _raise_if_cancelled(cancel_event)
    staging_path = reserve_staging_path(
        resolved_output_path.parent,
        resolved_output_path.suffix,
        replaces=resolved_output_path,
    )
    try:
        payload = {
            "job": job,
            "source": source,
            "input_shape": normalized_shape,
            "style": canonical_style,
            "model_expression": model_expression,
            "output_path": str(resolved_output_path),
            "staging_path": str(staging_path),
            # This process moves the staging file into place once the worker has succeeded.
            "parent_publishes": True,
            "options": options or {},
            "workdir": str(resolved_workdir) if resolved_workdir else None,
            # Without a workdir, model source runs beside its artifact rather than in the worker's
            # temporary starting directory, which is deleted when the job ends.
            "cwd": str(resolved_output_path.parent),
            # Let the worker stop itself if this process dies or stops supervising it.
            "parent_pid": os.getpid(),
            "timeout_seconds": timeout_seconds,
        }

        try:
            serialized_payload = json.dumps(payload)
        except (TypeError, ValueError) as exc:
            message = "source, input_shape, and options must contain JSON-serializable values."
            raise TypeError(message) from exc

        completed = _run_serialized_payload(serialized_payload, timeout_seconds, cancel_event)
        result = _parse_worker_result(job, completed)

        # The worker leaves the verified artifact in staging. Moving it into place only after a
        # successful, parsed result means a worker that fails late or hangs on exit can never
        # replace an existing file while the call reports failure. Checking for cancellation and
        # publishing under the caller's cancel lock means a cancel either arrives first and keeps
        # the existing file, or arrives once the job has finished and its artifact is in place.
        artifact_size = staging_path.stat().st_size if staging_path.is_file() else 0
        if artifact_size == 0:
            message = f"VisualTorch {job} reported success without leaving a non-empty artifact."
            raise RuntimeError(message)
        with cancel_lock if cancel_lock is not None else nullcontext():
            _raise_if_cancelled(cancel_event)
            publish_artifact(staging_path, resolved_output_path)
    finally:
        # The parent owns cleanup so a force-killed or crashed worker cannot leak a partial file.
        # A descendant that survived the worker may still hold the file open on Windows; leaving
        # it behind is better than replacing the job's real error with a PermissionError.
        with suppress(OSError):
            staging_path.unlink(missing_ok=True)

    # Report what this job wrote, even if another writer replaces the path right afterwards.
    result["output_path"] = str(resolved_output_path)
    result["bytes"] = artifact_size
    return result


def _parse_worker_result(job: JobKind, completed: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Turn a finished worker's exit status and protocol output into its result object."""
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "worker failed without output"
        detail = detail[-_ERROR_OUTPUT_LIMIT:]
        message = f"VisualTorch {job} failed: {detail}"
        raise RuntimeError(message)

    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        detail = completed.stdout[-_ERROR_OUTPUT_LIMIT:]
        message = f"VisualTorch worker returned invalid JSON: {detail!r}"
        raise RuntimeError(message) from exc

    if not isinstance(result, dict):
        message = "VisualTorch worker returned a JSON value other than an object."
        raise TypeError(message)
    return result


def _run_serialized_payload(
    serialized_payload: str,
    timeout_seconds: int,
    cancel_event: Event | None,
) -> subprocess.CompletedProcess[str]:
    """Write the payload to a private scratch directory and remove both after the worker stops.

    The empty directory is also the worker's starting directory. ``python -m`` puts that
    directory first on ``sys.path``, so starting the worker in the host's working directory
    would let any ``json.py`` or ``visualtorch.py`` there shadow the installed packages.
    """
    scratch_dir = Path(tempfile.mkdtemp(prefix="visualtorch-mcp-"))
    try:
        payload_file_path = scratch_dir / "payload.json"
        payload_file_path.write_text(serialized_payload, encoding="utf-8")
        return _run_worker(payload_file_path, timeout_seconds, cancel_event, cwd=scratch_dir)
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _run_worker(
    payload_file_path: Path,
    timeout_seconds: int,
    cancel_event: Event | None,
    *,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    """Run a worker in its own process group so timeout cleanup reaches descendants."""
    _raise_if_cancelled(cancel_event)
    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    python_path = environment.get("PYTHONPATH")
    if python_path:
        # Python makes relative PYTHONPATH entries absolute against its starting directory, and
        # reads an empty entry (as in a leading or trailing separator) as that directory itself.
        # The worker starts in a private scratch directory, so resolve every entry against this
        # process's directory, as it was for the server, to keep both importing the same code.
        environment["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(entry)  # noqa: PTH100 - keeps the exact string form of each entry.
            for entry in python_path.split(os.pathsep)
        )
    # A file keeps arbitrary user diagnostics from consuming the MCP host's memory, and unlike
    # a pipe it cannot be held open in a way that blocks us by a user-spawned grandchild.
    with tempfile.TemporaryFile("w+b") as stderr_file:
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and module invocation.
            [
                sys.executable,
                "-m",
                "visualtorch_mcp.worker",
                str(payload_file_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            env=environment,
            cwd=cwd,
            **popen_kwargs,
        )
        deadline = time.monotonic() + timeout_seconds
        try:
            stdout = _wait_for_protocol_output(process, deadline, cancel_event)
        except BaseException:
            # Cancellation, or an interrupt in this thread: stop the tree before propagating.
            _stop_worker(process)
            raise
        if stdout is None:
            _stop_worker(process)
            message = f"VisualTorch job timed out after {timeout_seconds} seconds."
            worker_output = _read_output_tail(stderr_file).strip()
            if worker_output:
                message = f"{message} Worker output: {worker_output}"
            raise TimeoutError(message)
        stderr = _read_output_tail(stderr_file)

    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def _wait_for_protocol_output(
    process: subprocess.Popen[str],
    deadline: float,
    cancel_event: Event | None,
) -> str | None:
    """Return the worker's protocol output, or ``None`` once the deadline has passed."""
    while True:
        _raise_if_cancelled(cancel_event)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            stdout, _ = process.communicate(timeout=min(_WORKER_POLL_INTERVAL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            continue
        return stdout


def _stop_worker(process: subprocess.Popen[str]) -> None:
    """Terminate a worker tree and reap the protocol process, waiting a bounded time.

    A worker stuck in an uninterruptible kernel wait (a CUDA driver hang, an NFS stall) cannot
    die even from SIGKILL, and a descendant that left the process group can hold the protocol
    pipe open. Neither may keep the caller from reporting its timeout or cancellation.
    """
    _terminate_process_tree(process)
    try:
        process.communicate(timeout=_WORKER_STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_WORKER_STOP_GRACE_SECONDS)
        # On Windows a communicate() reader thread may still be blocked reading the pipe, and
        # closing the stream would wait for it; that daemon thread closes the pipe at EOF.
        if os.name != "nt" and process.stdout is not None:
            with suppress(OSError):
                process.stdout.close()


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Best-effort terminate a timed-out worker and any processes it spawned."""
    if os.name == "nt":
        if process.poll() is not None:
            return
        # Python cannot terminate an arbitrary Windows process group. taskkill /T is the
        # platform-supported way to include descendants; fall back to killing the worker.
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(  # noqa: S603 - fixed Windows process-tree cleanup command.
                [  # noqa: S607 - taskkill is the platform-provided executable.
                    "taskkill",
                    "/PID",
                    str(process.pid),
                    "/T",
                    "/F",
                ],
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        if process.poll() is None:
            process.kill()
        return

    kill_process_group = getattr(os, "killpg", None)
    if kill_process_group is None:
        process.kill()
        return

    try:
        kill_process_group(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        process.kill()
        return

    # The group leader may exit while one of its descendants ignores SIGTERM. Track the
    # process group itself through the grace period, then escalate any surviving group.
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        process.poll()
        try:
            kill_process_group(process.pid, 0)
        except (ProcessLookupError, PermissionError):
            process.kill()
            return
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))

    try:
        kill_process_group(process.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except (ProcessLookupError, PermissionError):
        process.kill()
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=1)


def _read_output_tail(stream: Any) -> str:  # noqa: ANN401 - binary temporary file protocol.
    """Read only the bounded tail of worker diagnostics from a binary temporary file."""
    stream.flush()
    stream.seek(0, os.SEEK_END)
    byte_count = stream.tell()
    stream.seek(max(0, byte_count - (_ERROR_OUTPUT_LIMIT * 4)))
    return stream.read().decode("utf-8", errors="replace")[-_ERROR_OUTPUT_LIMIT:]


def _raise_if_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        message = "VisualTorch job was cancelled."
        raise JobCancelledError(message)


def _require_nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        message = f"{name} must be a non-empty string."
        raise ValueError(message)
    return value


def _validate_timeout(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        message = "timeout_seconds must be an integer."
        raise TypeError(message)
    if not MIN_TIMEOUT_SECONDS <= value <= MAX_TIMEOUT_SECONDS:
        message = f"timeout_seconds must be between {MIN_TIMEOUT_SECONDS} and {MAX_TIMEOUT_SECONDS}."
        raise ValueError(message)
    return value


def _resolve_workdir(value: str | None) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        message = "workdir must be a non-empty path string when provided."
        raise ValueError(message)
    path = Path(value).expanduser()
    if not path.is_absolute():
        # A relative workdir would resolve against the server's working directory, which the
        # MCP host picks and the client cannot see.
        message = f"workdir must be an absolute path (or start with ~), got {value!r}."
        raise ValueError(message)
    path = path.resolve()
    if not path.exists():
        message = f"workdir does not exist: {path}"
        raise ValueError(message)
    if not path.is_dir():
        message = f"workdir is not a directory: {path}"
        raise ValueError(message)
    return path


def _normalize_single_shape(value: object) -> tuple[int, ...]:
    if not isinstance(value, list | tuple) or not value:
        message = "each input shape must be a non-empty list/tuple of positive integers."
        raise ValueError(message)

    shape: list[int] = []
    for dimension in value:
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
            message = "each input shape dimension must be a positive integer."
            raise ValueError(message)
        shape.append(dimension)
    return tuple(shape)
