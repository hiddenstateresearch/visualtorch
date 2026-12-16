"""Worker process that imports VisualTorch and performs one isolated job."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from PIL import Image, ImageFont

from visualtorch_mcp._files import is_staging_path, publish_artifact, reserve_staging_path
from visualtorch_mcp.api_reference import ANIMATION_OUTPUT_FORMATS, MAX_FRAME_DURATION_MS, MIN_FRAME_DURATION_MS

if TYPE_CHECKING:
    from collections.abc import Callable

JobKind = Literal["render", "animate"]

_SOURCE_FILENAME = "<visualtorch-model>"
_ANIMATION_CONTROLS = ("frame_duration", "final_hold_duration", "loop", "fade_in_duration", "fade_in_steps")
_DURATION_CONTROLS = ("frame_duration", "final_hold_duration")
# The server normally stops a late worker itself and reports the timeout. The worker's own
# deadline only takes over when the server has died or stopped supervising it.
_WATCHDOG_GRACE_SECONDS = 10
_WATCHDOG_INTERVAL_SECONDS = 0.5
_WATCHDOG_EXIT_CODE = 3


def main() -> int:
    """Execute the JSON job payload passed on the command line and return an exit status."""
    protocol_fd = os.dup(sys.stdout.fileno())
    try:
        # Redirect the OS-level stdout descriptor, not just Python's sys.stdout. This also
        # contains native extensions and subprocesses launched by untrusted model source.
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        payload = _load_payload(sys.argv)
        # Model source must not see the worker's own arguments (a module-level argparse call
        # would reject the payload path).
        sys.argv = [_SOURCE_FILENAME]
        _start_watchdog(payload)
        result = _run_from_payload(payload)
    except BaseException as exc:  # noqa: BLE001 - also report SystemExit/KeyboardInterrupt raised by model source.
        print(_describe_failure(exc), file=sys.stderr)
        os.close(protocol_fd)
        return 1

    with os.fdopen(protocol_fd, "w", encoding="utf-8") as protocol_stdout:
        json.dump(result, protocol_stdout)
        protocol_stdout.write("\n")
    return 0


def _describe_failure(exc: BaseException) -> str:
    """Format a job failure, explaining exits that model source triggered itself."""
    detail = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, SystemExit):
        detail = (
            f"The job raised SystemExit({exc.code!r}) and stopped before the render finished; model "
            "source must not call sys.exit() or exit()."
        )
    return f"{detail}\n{traceback.format_exc()}"


def _exit_now(status: int) -> None:
    """Flush diagnostics and exit without running interpreter shutdown.

    Non-daemon threads or atexit hooks left behind by model source would otherwise keep the
    worker alive after its result was written, until the server reported a timeout.
    """
    _stop_daemonic_children()
    for stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            stream.flush()
    os._exit(status)


def _stop_daemonic_children() -> None:
    """Terminate daemonic multiprocessing children, as interpreter shutdown would have.

    ``os._exit`` skips the multiprocessing exit handler, so without this every successful job
    whose model source started a daemonic ``multiprocessing.Process`` would leave it running.
    """
    multiprocessing = sys.modules.get("multiprocessing")
    if multiprocessing is None:
        return
    with suppress(Exception):
        children = [child for child in multiprocessing.active_children() if child.daemon]
        for child in children:
            child.terminate()
        for child in children:
            child.join(timeout=1)


def _start_watchdog(payload: dict[str, Any]) -> None:
    """Stop this worker if the server process dies or the job outlives its deadline.

    The worker runs in its own session or process group so the server can stop its whole tree.
    That also means a host that kills the server's process group does not reach the worker, so
    without this a worker whose server crashed would keep rendering with no timeout.
    """
    parent_pid = payload.get("parent_pid")
    timeout_seconds = payload.get("timeout_seconds")
    parent_alive: Callable[[], bool] | None = None
    if isinstance(parent_pid, int) and not isinstance(parent_pid, bool):
        parent_alive = _parent_monitor(parent_pid)
    deadline: float | None = None
    if isinstance(timeout_seconds, int | float) and not isinstance(timeout_seconds, bool):
        deadline = time.monotonic() + timeout_seconds + _WATCHDOG_GRACE_SECONDS
    if parent_alive is None and deadline is None:
        return  # A direct invocation without a supervising server.
    staging_path = _orphan_cleanup_path(payload)

    def watch() -> None:
        while True:
            time.sleep(_WATCHDOG_INTERVAL_SECONDS)
            if parent_alive is not None and not parent_alive():
                _abort_orphaned_worker("the MCP server process exited", staging_path)
            if deadline is not None and time.monotonic() >= deadline:
                _abort_orphaned_worker(f"the job exceeded its {timeout_seconds}-second timeout", staging_path)

    threading.Thread(target=watch, name="visualtorch-mcp-watchdog", daemon=True).start()


def _orphan_cleanup_path(payload: dict[str, Any]) -> Path | None:
    """Return the staging file an orphaned worker may delete, if the payload names a safe one.

    The watchdog starts before the payload's paths are validated, so it only ever deletes a
    file named like a reserved staging file that is not the job's output path.
    """
    staging_path = payload.get("staging_path")
    output_path = payload.get("output_path")
    if not isinstance(staging_path, str) or not staging_path.strip():
        return None
    candidate = Path(staging_path).expanduser()
    if not is_staging_path(candidate):
        return None
    if isinstance(output_path, str):
        try:
            if candidate.resolve() == Path(output_path).expanduser().resolve():
                return None
        except (OSError, RuntimeError):
            return None
    return candidate


def _parent_monitor(parent_pid: int) -> Callable[[], bool]:
    """Return a cheap check that the process which started this worker is still running."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 - Windows-only dependency.
        from ctypes import wintypes  # noqa: PLC0415 - Windows-only dependency.

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        synchronize = 0x00100000
        wait_object_0 = 0
        # Holding the handle pins this exact process, so a reused process ID cannot fool the check.
        handle = kernel32.OpenProcess(synchronize, False, parent_pid)  # noqa: FBT003 - Win32 BOOL argument.
        if not handle:
            error_invalid_parameter = 87
            if ctypes.get_last_error() == error_invalid_parameter:
                return lambda: False  # No such process: the server exited before we started.
            return lambda: True  # Cannot observe the parent; the deadline still applies.
        return lambda: kernel32.WaitForSingleObject(handle, 0) != wait_object_0

    if os.getppid() == parent_pid:
        # A POSIX child is re-parented (to init or a subreaper) as soon as its parent exits.
        return lambda: os.getppid() == parent_pid

    def parent_exists() -> bool:
        try:
            os.kill(parent_pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    return parent_exists


def _abort_orphaned_worker(reason: str, staging_path: Path | None) -> None:
    """Remove the parent-owned staging file and stop this worker and its descendants."""
    with suppress(Exception):
        print(f"VisualTorch worker stopped itself: {reason}.", file=sys.stderr, flush=True)
    if staging_path is not None:
        with suppress(OSError):
            staging_path.unlink(missing_ok=True)
    if sys.platform == "win32":
        # Take processes started by model source down too; this also ends the worker itself.
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(  # noqa: S603 - fixed Windows process-tree cleanup command.
                ["taskkill", "/T", "/F", "/PID", str(os.getpid())],  # noqa: S607 - platform executable.
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
    elif os.getpgrp() == os.getpid():
        # The server starts the worker as a session leader; take model-spawned processes too.
        with suppress(OSError):
            os.killpg(os.getpid(), signal.SIGKILL)
    _exit_now(_WATCHDOG_EXIT_CODE)


def _load_payload(arguments: list[str]) -> dict[str, Any]:
    """Load and validate the worker payload path from command-line arguments."""
    if len(arguments) != 2:
        message = "Expected exactly one JSON payload path."
        raise ValueError(message)
    payload = json.loads(Path(arguments[1]).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        message = "Worker payload must be a JSON object."
        raise TypeError(message)
    return payload


def _run_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    job = payload.get("job", "render")
    if job not in {"render", "animate"}:
        message = f"Unsupported worker job {job!r}. Expected 'render' or 'animate'."
        raise ValueError(message)
    server_publishes = _server_publishes(payload)

    workdir = payload.get("workdir")
    if workdir:
        _enter_workdir(workdir)
    elif payload.get("cwd"):
        # The server starts the worker in a private scratch directory that it deletes afterwards;
        # model source and the processes it starts run in the directory the server chose instead.
        os.chdir(Path(payload["cwd"]).expanduser())

    source = payload.get("source")
    if not isinstance(source, str) or not source.strip():
        message = "source must be a non-empty string."
        raise ValueError(message)
    namespace = _execute_source(source)

    model_expression = payload.get("model_expression") or "model"
    if not isinstance(model_expression, str):
        message = "model_expression must be a string."
        raise TypeError(message)
    model = eval(model_expression, namespace)  # noqa: S307 - trusted source expression by design.
    if hasattr(model, "eval"):
        model.eval()

    output_path = Path(payload["output_path"]).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    allowed_suffixes = [".png"] if job == "render" else list(ANIMATION_OUTPUT_FORMATS)
    if suffix not in allowed_suffixes:
        message = f"{job} output_path must end with {' or '.join(allowed_suffixes)}."
        raise ValueError(message)
    if output_path.exists() and output_path.is_dir():
        message = f"output_path points to a directory: {output_path}"
        raise ValueError(message)

    raw_options = payload.get("options") or {}
    if not isinstance(raw_options, dict):
        message = "options must be a JSON object."
        raise TypeError(message)
    options = _coerce_options(namespace, raw_options)
    if job == "animate":
        options = _prepare_animation_options(options, suffix)
    staging_path = _resolve_staging_path(payload.get("staging_path"), output_path, suffix)
    try:
        # Render to a fresh, same-directory staging file. This prevents a pre-existing final
        # artifact from being reported as a successful new job and preserves it if rendering fails.
        options["to_file"] = str(staging_path)
        result = _call_visualtorch(
            job=job,
            model=model,
            input_shape=_restore_tuples(payload["input_shape"]),
            style=payload["style"],
            options=options,
        )

        staging_is_empty = not staging_path.is_file() or staging_path.stat().st_size == 0
        if job == "render" and hasattr(result, "save") and staging_is_empty:
            result.save(staging_path, format="PNG")
        if not staging_path.is_file() or staging_path.stat().st_size == 0:
            message = f"VisualTorch {job} completed without creating a non-empty artifact."
            raise RuntimeError(message)

        metadata = _artifact_metadata(staging_path, job, payload["style"])
        if not server_publishes:
            publish_artifact(staging_path, output_path)
        metadata["output_path"] = str(output_path)
        return metadata
    finally:
        if not server_publishes:
            staging_path.unlink(missing_ok=True)


def _server_publishes(payload: dict[str, Any]) -> bool:
    """Whether the server, not this worker, moves the artifact into place once the job succeeds.

    The server publishes its staging file itself, and only once this worker has reported
    success. A direct invocation has nobody else to move the artifact into place. The server can
    only publish, and clean up, a staging file that it reserved and named in the payload.
    """
    server_publishes = payload.get("parent_publishes") is True
    if server_publishes and payload.get("staging_path") is None:
        message = "parent_publishes requires a staging_path."
        raise ValueError(message)
    return server_publishes


def _enter_workdir(workdir: str) -> None:
    """Make ``workdir`` the current directory and the first import location for model source."""
    resolved_workdir = Path(workdir).expanduser().resolve()
    if not resolved_workdir.is_dir():
        message = f"workdir is not an existing directory: {resolved_workdir}"
        raise ValueError(message)
    os.chdir(resolved_workdir)
    if str(resolved_workdir) not in sys.path:
        sys.path.insert(0, str(resolved_workdir))


# Backward-compatible internal name used by existing unit tests and integrations.
def _render_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Run a legacy payload, defaulting its missing job to a static render."""
    return _run_from_payload(payload)


def _execute_source(source: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {"__name__": "__visualtorch_user_model__"}
    exec(compile(source, _SOURCE_FILENAME, "exec"), namespace)  # noqa: S102 - intentional model execution.
    return namespace


def _call_visualtorch(
    *,
    job: JobKind,
    model: object,
    input_shape: object,
    style: str,
    options: dict[str, Any],
) -> object:
    visualtorch = importlib.import_module("visualtorch")
    if job == "animate":
        animate = getattr(visualtorch, "animate", None)
        if not callable(animate):
            message = "Installed visualtorch does not expose the animate() API."
            raise RuntimeError(message)
        return animate(model, input_shape, style=style, **options)

    render = getattr(visualtorch, "render", None)
    if callable(render):
        return render(model, input_shape, style=style, **options)

    function = _legacy_render_function(style)
    filtered_options = _filter_kwargs(function, options)
    return function(model, input_shape, **filtered_options)


def _artifact_metadata(output_path: Path, job: JobKind, style: str) -> dict[str, Any]:
    """Read the produced artifact back to verify it and report client-neutral metadata."""
    if job == "render":
        expected_format, media_type = "PNG", "image/png"
    else:
        output_format = ANIMATION_OUTPUT_FORMATS[output_path.suffix.lower()]
        expected_format, media_type = output_format.pillow_format, output_format.media_type
    try:
        with Image.open(output_path) as artifact:
            artifact.verify()
        with Image.open(output_path) as artifact:
            if artifact.format != expected_format:
                message = f"Expected a {expected_format} artifact, received {artifact.format or 'unknown format'}."
                raise RuntimeError(message)
            metadata: dict[str, Any] = {
                "output_path": str(output_path),
                "kind": "image" if job == "render" else "animation",
                "style": style,
                "media_type": media_type,
                "width": artifact.width,
                "height": artifact.height,
                "mode": artifact.mode,
                "bytes": output_path.stat().st_size,
            }
            if job == "animate":
                frame_count = getattr(artifact, "n_frames", 1)
                durations: list[int | None] = []
                for frame_index in range(frame_count):
                    artifact.seek(frame_index)
                    artifact.load()  # WebP only reports a frame's duration once that frame is decoded.
                    duration = artifact.info.get("duration")
                    durations.append(None if duration is None else int(duration))
                metadata.update(
                    {
                        "frame_count": frame_count,
                        "durations_ms": durations,
                        "loop": _read_loop(artifact, frame_count),
                    },
                )
            return metadata
    except (OSError, SyntaxError) as exc:
        message = f"VisualTorch produced an unreadable {expected_format} artifact at {output_path}."
        raise RuntimeError(message) from exc


def _read_loop(artifact: Image.Image, frame_count: int) -> bool | None:
    """Whether a saved animation loops forever, or None when the file can't tell.

    A single frame has nothing to loop, and Pillow doesn't keep a loop count for it: it writes a
    one-frame APNG as a plain PNG, and reads any one-frame WebP back with `loop=1`. All three
    formats store 0 for forever. A play-once GIF carries no loop extension at all, so a missing
    value means False there, but only there.
    """
    if frame_count < 2:
        return None
    raw_loop = artifact.info.get("loop")
    if raw_loop is None:
        return False if artifact.format == "GIF" else None
    return raw_loop == 0


def _resolve_staging_path(value: object, output_path: Path, suffix: str) -> Path:
    """Validate a parent-owned staging path, or reserve one for legacy direct workers."""
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            message = "staging_path must be a non-empty path string."
            raise ValueError(message)
        candidate = Path(value).expanduser()
        if candidate.is_symlink():
            message = "staging_path must not be a symbolic link."
            raise ValueError(message)
        staging_path = candidate.resolve()
        if staging_path.parent != output_path.parent or staging_path.suffix.lower() != suffix:
            message = "staging_path must be a same-directory file with the expected artifact suffix."
            raise ValueError(message)
        if staging_path == output_path or not staging_path.is_file():
            message = "staging_path must be a reserved file distinct from output_path."
            raise ValueError(message)
        return staging_path

    return reserve_staging_path(output_path.parent, suffix)


def _legacy_render_function(style: str) -> Callable[..., object]:
    candidates = {
        "graph": (("visualtorch.graph", "graph_view"),),
        "flow": (("visualtorch.flow", "flow_view"), ("visualtorch.layered", "layered_view")),
        "lenet": (("visualtorch.lenet_style", "lenet_view"),),
    }[style]

    for module_name, function_name in candidates:
        with suppress(ImportError, AttributeError):
            module = importlib.import_module(module_name)
            return getattr(module, function_name)

    message = f"Installed visualtorch does not expose a renderer for style {style!r}."
    raise RuntimeError(message)


def _coerce_options(namespace: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    coerced = dict(options)
    if "type_ignore" in coerced and coerced["type_ignore"] is not None:
        if not isinstance(coerced["type_ignore"], list):
            message = "type_ignore must be an array of type-name strings."
            raise TypeError(message)
        coerced["type_ignore"] = [_resolve_type(namespace, item) for item in coerced["type_ignore"]]
    if "color_map" in coerced and coerced["color_map"] is not None:
        if not isinstance(coerced["color_map"], dict):
            message = "color_map must be an object keyed by type-name strings."
            raise TypeError(message)
        coerced["color_map"] = {
            _resolve_type(namespace, key): _coerce_color_map_override(value)
            for key, value in coerced["color_map"].items()
        }
    for name in ("background_fill", "font_color", "connector_fill"):
        if name in coerced:
            coerced[name] = _coerce_color_array(coerced[name], name)
    if "input_dtype" in coerced:
        coerced["input_dtype"] = _coerce_input_dtype(coerced["input_dtype"])
    if "font" in coerced and coerced["font"] is not None:
        coerced["font"] = _coerce_font(coerced["font"])
    return coerced


def _coerce_color_map_override(value: object) -> object:
    """Convert JSON color arrays inside a ``{fill, outline}`` override."""
    if not isinstance(value, dict):
        message = "each color_map override must be an object with fill and/or outline fields."
        raise TypeError(message)
    override = dict(value)
    for name in ("fill", "outline"):
        if name in override:
            override[name] = _coerce_color_array(override[name], f"color_map.{name}")
    return override


def _coerce_color_array(value: object, name: str) -> object:
    """Convert a JSON RGB/RGBA integer array to the tuple expected by Pillow."""
    if not isinstance(value, list):
        return value
    if len(value) not in {3, 4} or any(
        not isinstance(channel, int) or isinstance(channel, bool) or not 0 <= channel <= 255 for channel in value
    ):
        message = f"{name} color array must contain 3 or 4 integer channels between 0 and 255."
        raise ValueError(message)
    return tuple(value)


def _coerce_input_dtype(value: object) -> object:
    """Convert JSON dtype strings/lists to the torch values VisualTorch expects."""
    if value is None:
        return None
    if isinstance(value, list):
        if not value or any(isinstance(item, list) for item in value):
            message = "input_dtype list must contain one dtype string or null per model input."
            raise ValueError(message)
        return tuple(_coerce_input_dtype(item) for item in value)
    if not isinstance(value, str) or not value.strip():
        message = "input_dtype must be a torch dtype string, null, or a list of those values."
        raise TypeError(message)

    torch = importlib.import_module("torch")
    name = value.strip().removeprefix("torch.")
    dtype = getattr(torch, name, None)
    if dtype is None:
        message = f"Unknown torch input_dtype {value!r}; use a name such as 'float32' or 'torch.long'."
        raise ValueError(message)
    if not isinstance(dtype, torch.dtype):
        message = f"torch.{name} exists but is not a torch dtype."
        raise TypeError(message)
    return dtype


def _coerce_font(value: object) -> object:
    """Load the default font or a JSON ``{path, size}`` descriptor for Pillow."""
    if isinstance(value, str):
        if value != "default":
            message = "font string must be 'default'; custom fonts use {'path': ..., 'size': ...}."
            raise ValueError(message)
        return ImageFont.load_default()
    if isinstance(value, dict):
        unknown = set(value) - {"path", "size"}
        if unknown:
            message = f"font descriptor has unsupported fields: {', '.join(sorted(unknown))}."
            raise ValueError(message)
        path_value = value.get("path")
        size = value.get("size")
    else:
        message = "font must be 'default' or an object with 'path' and 'size'."
        raise TypeError(message)

    if not isinstance(path_value, str) or not path_value.strip():
        message = "font.path must be a non-empty path string."
        raise ValueError(message)
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 512:
        message = "font.size must be an integer between 1 and 512."
        raise ValueError(message)
    font_path = Path(path_value).expanduser().resolve()
    if not font_path.is_file():
        message = f"font file does not exist: {font_path}"
        raise ValueError(message)
    try:
        return ImageFont.truetype(str(font_path), size)
    except OSError as exc:
        message = f"font file could not be loaded by Pillow: {font_path}"
        raise ValueError(message) from exc


def _prepare_animation_options(options: dict[str, Any], suffix: str = ".gif") -> dict[str, Any]:
    """Return options with null animation controls dropped, validated, and quantized for `suffix`.

    A null control selects VisualTorch's default instead of reaching Pillow as ``None``. Frame
    delays are rounded to the nearest delay the output format can store: 10 ms for GIF, which
    Pillow would otherwise truncate, and exact milliseconds for APNG and WebP.
    """
    prepared = {name: value for name, value in options.items() if not (name in _ANIMATION_CONTROLS and value is None)}
    _validate_animation_options(prepared)
    resolution = ANIMATION_OUTPUT_FORMATS[suffix].delay_resolution_ms
    for name in _DURATION_CONTROLS:
        if name in prepared:
            prepared[name] = (prepared[name] + resolution // 2) // resolution * resolution
    return prepared


def _validate_animation_options(options: dict[str, Any]) -> None:
    """Validate the shared JSON animation controls before calling VisualTorch."""
    for name in _DURATION_CONTROLS:
        value = options.get(name)
        if value is not None and (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not MIN_FRAME_DURATION_MS <= value <= MAX_FRAME_DURATION_MS
        ):
            message = (
                f"{name} must be an integer number of milliseconds between {MIN_FRAME_DURATION_MS} and "
                f"{MAX_FRAME_DURATION_MS}: viewers slow shorter frame delays down to about 100 ms, "
                "and GIF cannot store longer ones."
            )
            raise ValueError(message)
    fade_bounds = (
        ("fade_in_duration", 0, "a non-negative integer number of milliseconds"),
        ("fade_in_steps", 1, "a positive integer number of frames"),
    )
    for name, minimum, expected in fade_bounds:
        value = options.get(name)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < minimum):
            message = f"{name} must be {expected}."
            raise ValueError(message)
    loop = options.get("loop")
    if loop is not None and not isinstance(loop, bool):
        message = "loop must be a boolean."
        raise TypeError(message)


def _resolve_type(namespace: dict[str, Any], value: object) -> type:
    """Resolve a dotted type name without evaluating arbitrary Python expressions."""
    if isinstance(value, type):
        return value
    if not isinstance(value, str):
        message = f"Expected a type name string, got {value!r}."
        raise TypeError(message)

    name = value.strip()
    parts = name.split(".")
    if not name or any(not part.isidentifier() or part.startswith("__") for part in parts):
        message = f"Invalid type name {value!r}; use identifiers such as 'Linear', 'nn.Linear', or 'module.Type'."
        raise ValueError(message)

    if len(parts) == 1:
        if name in namespace:
            resolved = namespace[name]
        else:
            torch_nn = importlib.import_module("torch.nn")
            try:
                resolved = getattr(torch_nn, name)
            except AttributeError as exc:
                message = f"Unknown source or torch.nn type {name!r}."
                raise ValueError(message) from exc
    else:
        root_name, *attributes = parts
        if root_name == "nn":
            resolved = importlib.import_module("torch.nn")
        elif root_name == "torch":
            resolved = importlib.import_module("torch")
        elif root_name in namespace:
            resolved = namespace[root_name]
        else:
            message = f"Unknown type root {root_name!r}; import it in source before referring to {name!r}."
            raise ValueError(message)

        missing = object()
        for attribute in attributes:
            candidate = getattr(resolved, attribute, missing)
            if candidate is missing:
                message = f"Type name {name!r} has no attribute {attribute!r}."
                raise ValueError(message)
            resolved = candidate

    if not isinstance(resolved, type):
        message = f"{value!r} did not resolve to a type."
        raise TypeError(message)
    return resolved


def _filter_kwargs(function: Callable[..., object], kwargs: dict[str, Any]) -> dict[str, Any]:
    signature = inspect.signature(function)
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


def _restore_tuples(value: object) -> object:
    if isinstance(value, list):
        return tuple(_restore_tuples(item) for item in value)
    return value


if __name__ == "__main__":
    _exit_now(main())
