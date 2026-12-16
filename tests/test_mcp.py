"""Focused tests for the migrated VisualTorch MCP integration."""

from __future__ import annotations

import asyncio
import gc
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from dataclasses import MISSING, fields
from pathlib import Path

import pytest
from PIL import Image
from visualtorch_mcp._files import publish_artifact, reserve_staging_path
from visualtorch_mcp.api_reference import capabilities_manifest, docs_manifest, normalize_style_name
from visualtorch_mcp.runner import (
    animate_model,
    normalize_input_shape,
    render_model,
    resolve_output_path,
)
from visualtorch_mcp.worker import (
    _coerce_options,
    _prepare_animation_options,
    _restore_tuples,
    _validate_animation_options,
)

MODEL_SOURCE = "import torch\nmodel = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))"


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("graph", "graph"),
        ("FLOW", "flow"),
        ("layered", "flow"),
        ("layered-view", "flow"),
        (" lenet_style ", "lenet"),
        ("LENET_VIEW", "lenet"),
    ],
)
def test_style_aliases(alias: str, canonical: str) -> None:
    """Normalize supported style aliases to their canonical names."""
    assert normalize_style_name(alias) == canonical


def test_unknown_style_is_rejected() -> None:
    """Reject unsupported style names with an actionable error."""
    with pytest.raises(ValueError, match="Unsupported style"):
        normalize_style_name("not-a-style")


def test_capabilities_discovery_is_structured_and_filterable() -> None:
    """Describe neutral tools, outputs, styles, palettes, and the security boundary."""
    capabilities = capabilities_manifest()

    assert capabilities["server"]["transport"] == "stdio"
    assert capabilities["security"]["sandboxed"] is False
    assert set(capabilities["styles"]) == {"graph", "flow", "lenet"}
    assert capabilities["palettes"]
    assert capabilities["outputs"]["visualize_model"]["media_type"] == "image/png"
    assert capabilities["outputs"]["animate_model"]["media_type"] == "image/gif"
    assert capabilities["outputs"]["animate_model"]["media_types"] == {
        ".gif": "image/gif",
        ".apng": "image/apng",
        ".webp": "image/webp",
    }
    assert {"visualize_model", "animate_model", "visualtorch_capabilities"} <= set(capabilities["tools"])

    flow = capabilities_manifest("layered")
    assert set(flow["styles"]) == {"flow"}
    assert "layered" in flow["styles"]["flow"]["aliases"]
    assert "frame_duration" in flow["animation_options"]


def test_static_capabilities_match_public_visualtorch_contracts() -> None:
    """Catch drift between the import-free MCP manifest and VisualTorch's public API."""
    visualtorch = importlib.import_module("visualtorch")
    capabilities = capabilities_manifest()
    common_fields = {field.name: field for field in fields(visualtorch.CommonOptions)}
    option_types = {
        "graph": visualtorch.GraphStyleOptions,
        "flow": visualtorch.FlowStyleOptions,
        "lenet": visualtorch.LenetStyleOptions,
    }

    for style, option_type in option_types.items():
        style_fields = {field.name: field for field in fields(option_type)}
        public_fields = {**common_fields, **style_fields}
        advertised = capabilities["styles"][style]["options"]
        assert set(advertised) == set(public_fields)
        for name, field in public_fields.items():
            if field.default is not MISSING:
                assert advertised[name]["default"] == field.default

    assert capabilities["palettes"] == {name: list(colors) for name, colors in sorted(visualtorch.PALETTES.items())}
    for style in option_types:
        assert capabilities["styles"][style]["options"]["legend_position"]["enum"] == [
            "top-left",
            "top-right",
            "top-center",
            "bottom-left",
            "bottom-right",
            "bottom-center",
        ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([1, 3, 8, 8], (1, 3, 8, 8)),
        ("[[1, 3, 8, 8], [1, 5]]", ((1, 3, 8, 8), (1, 5))),
        (((1, 3), (1, 2)), ((1, 3), (1, 2))),
    ],
)
def test_input_shape_normalization(value: object, expected: object) -> None:
    """Normalize flat, JSON, and multi-input shapes into tuples."""
    assert normalize_input_shape(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        [],
        [1, [3, 8]],
        [[1, 3], []],
        [[1, 3], [1, 0]],
        [[1, 3], [1, True]],
        "not json",
    ],
)
def test_input_shape_validation(value: object) -> None:
    """Reject malformed shapes before starting a render subprocess."""
    with pytest.raises((ValueError, json.JSONDecodeError)):
        normalize_input_shape(value)


def test_output_path_resolution(tmp_path: Path) -> None:
    """Resolve job-specific paths beneath the requested output directory."""
    explicit = resolve_output_path("nested/diagram.jpg", str(tmp_path), "graph")
    assert explicit == (tmp_path / "nested" / "diagram.png").resolve()
    assert explicit.parent.is_dir()

    generated = resolve_output_path(None, str(tmp_path), "flow")
    assert generated.parent == tmp_path.resolve()
    assert generated.name.startswith("visualtorch_flow_")
    assert generated.suffix == ".png"

    animated = resolve_output_path("nested/reveal.png", str(tmp_path), "lenet", job="animate")
    assert animated == (tmp_path / "nested" / "reveal.gif").resolve()
    # Supported animation suffixes are kept as written, case included. Compare names as strings:
    # Windows path equality ignores case.
    for suffix in (".gif", ".apng", ".webp", ".WEBP"):
        kept = resolve_output_path(f"nested/reveal{suffix}", str(tmp_path), "lenet", job="animate")
        assert kept.parent == (tmp_path / "nested").resolve()
        assert kept.name == f"reveal{suffix}"
    assert resolve_output_path(None, str(tmp_path), "lenet", job="animate").suffix == ".gif"

    (tmp_path / "diagram").mkdir()
    normalized_beside_directory = resolve_output_path("diagram", str(tmp_path), "graph")
    assert normalized_beside_directory == (tmp_path / "diagram.png").resolve()


def test_output_path_rejects_relative_escape(tmp_path: Path) -> None:
    """Keep relative artifacts inside the explicitly requested output directory."""
    with pytest.raises(ValueError, match="output_dir"):
        resolve_output_path("../escape.png", str(tmp_path), "graph")


def test_output_path_rejects_file_as_directory(tmp_path: Path) -> None:
    """Reject an output_dir that already points to a regular file."""
    output_file = tmp_path / "not-a-directory"
    output_file.write_text("content", encoding="utf-8")

    with pytest.raises(ValueError, match="output_dir is not a directory"):
        resolve_output_path(None, str(output_file), "graph")


def test_worker_option_type_coercion_and_tuple_restore() -> None:
    """Coerce JSON-safe type, dtype, and font options for VisualTorch."""
    custom = type("Custom", (), {})
    namespace = {}
    coerced = _coerce_options(
        namespace,
        {
            "type_ignore": ["Linear", "torch.nn.Dropout", custom],
            "color_map": {custom: {"fill": [255, 0, 0], "outline": "black"}},
            "background_fill": [255, 255, 255, 255],
            "input_dtype": ["float32", None],
            "font": "default",
        },
    )
    assert coerced["type_ignore"][0].__name__ == "Linear"
    assert coerced["type_ignore"][1].__name__ == "Dropout"
    assert coerced["type_ignore"][2] is custom
    assert coerced["color_map"] == {custom: {"fill": (255, 0, 0), "outline": "black"}}
    assert coerced["background_fill"] == (255, 255, 255, 255)
    assert str(coerced["input_dtype"][0]) == "torch.float32"
    assert coerced["input_dtype"][1] is None
    assert coerced["font"] is not None
    assert _restore_tuples([[1, [2, 3]], 4]) == ((1, (2, 3)), 4)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"input_dtype": "not-a-dtype"}, ValueError, "Unknown torch input_dtype"),
        ({"font": "comic-sans"}, ValueError, "font string must be 'default'"),
        ({"type_ignore": "Dropout"}, TypeError, "type_ignore must be an array"),
        ({"color_map": ["Linear"]}, TypeError, "color_map must be an object"),
        ({"color_map": {"Linear": "red"}}, TypeError, "color_map override must be an object"),
    ],
)
def test_worker_rejects_invalid_json_option_encodings(
    options: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    """Reject JSON values that cannot be safely converted to renderer types."""
    with pytest.raises(error, match=match):
        _coerce_options({}, options)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"frame_duration": 0}, ValueError, "frame_duration must be an integer number of milliseconds"),
        ({"frame_duration": 10}, ValueError, "between 20 and 655350"),
        ({"final_hold_duration": 655351}, ValueError, "between 20 and 655350"),
        ({"final_hold_duration": True}, ValueError, "final_hold_duration must be an integer"),
        ({"fade_in_duration": -1}, ValueError, "fade_in_duration must be a non-negative integer"),
        ({"fade_in_steps": 0}, ValueError, "fade_in_steps must be a positive integer"),
        ({"loop": 1}, TypeError, "loop must be a boolean"),
    ],
)
def test_worker_rejects_invalid_animation_controls(
    options: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    """Validate animation controls before calling VisualTorch."""
    with pytest.raises(error, match=match):
        _validate_animation_options(options)


@pytest.mark.parametrize("style", ["graph", "flow", "lenet"])
def test_render_model_worker_smoke(tmp_path: Path, style: str) -> None:
    """Render every canonical style through the isolated worker."""
    options = {"show_input": False}
    if style == "graph":
        options["show_neurons"] = False

    result = render_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        style=style,
        output_path=f"{style}-smoke.png",
        output_dir=str(tmp_path),
        options=options,
        timeout_seconds=30,
    )

    output_path = Path(result["output_path"])
    assert output_path == (tmp_path / f"{style}-smoke.png").resolve()
    assert output_path.is_file()
    assert result["kind"] == "image"
    assert result["style"] == style
    assert result["media_type"] == "image/png"
    assert result["width"] > 0
    assert result["height"] > 0
    assert result["bytes"] == output_path.stat().st_size


@pytest.mark.parametrize("style", ["graph", "flow", "lenet"])
def test_animate_model_worker_smoke(tmp_path: Path, style: str) -> None:
    """Animate every canonical style and report verified GIF metadata."""
    options: dict[str, object] = {
        "show_input": False,
        "frame_duration": 20,
        "final_hold_duration": 20,
        "loop": False,
    }
    if style == "graph":
        options["show_neurons"] = False

    result = animate_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        style=style,
        output_path=f"{style}-reveal.png",
        output_dir=str(tmp_path),
        options=options,
        timeout_seconds=30,
    )

    output_path = Path(result["output_path"])
    assert output_path == (tmp_path / f"{style}-reveal.gif").resolve()
    assert output_path.is_file()
    assert result["kind"] == "animation"
    assert result["style"] == style
    assert result["media_type"] == "image/gif"
    assert result["frame_count"] >= 1
    assert result["loop"] is False  # A play-once GIF has no loop extension to read back.
    assert result["width"] > 0
    assert result["height"] > 0
    assert result["bytes"] == output_path.stat().st_size


@pytest.mark.parametrize(
    ("suffix", "media_type"),
    [(".apng", "image/apng"), (".webp", "image/webp")],
)
@pytest.mark.parametrize("loop", [True, False])
def test_animate_model_worker_writes_apng_and_webp(tmp_path: Path, suffix: str, media_type: str, loop: bool) -> None:
    """An `.apng` or `.webp` output_path writes that container and reads its metadata back."""
    result = animate_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        style="flow",
        output_path=f"reveal{suffix}",
        output_dir=str(tmp_path),
        options={"show_input": False, "frame_duration": 200, "final_hold_duration": 700, "loop": loop},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]) == (tmp_path / f"reveal{suffix}").resolve()
    assert result["media_type"] == media_type
    assert result["durations_ms"] == [200] * (result["frame_count"] - 1) + [700]
    assert result["loop"] is loop


@pytest.mark.parametrize("suffix", [".gif", ".apng", ".webp"])
def test_animate_model_worker_reports_unknown_loop_for_one_frame(tmp_path: Path, suffix: str) -> None:
    """A single frame has no loop count to read back, so `loop` is None rather than a guess."""
    result = animate_model(
        source="import torch\nmodel = torch.nn.Sequential(torch.nn.Linear(4, 2))",
        input_shape=(1, 4),
        style="flow",
        output_path=f"single{suffix}",
        output_dir=str(tmp_path),
        options={"show_input": False, "loop": True},
        timeout_seconds=30,
    )

    assert result["frame_count"] == 1
    assert result["loop"] is None


@pytest.mark.parametrize("style", ["graph", "flow", "lenet"])
def test_animate_model_worker_forwards_fade_in_options(tmp_path: Path, style: str) -> None:
    """Fade options reach VisualTorch: the same model yields interpolated extra frames."""
    base_options: dict[str, object] = {"show_input": False, "frame_duration": 20, "final_hold_duration": 20}
    if style == "graph":
        base_options["show_neurons"] = False

    def animate_to(name: str, extra: dict[str, object]) -> dict[str, object]:
        return animate_model(
            source=MODEL_SOURCE,
            input_shape=(1, 1, 2, 2),
            style=style,
            output_path=f"{name}.gif",
            output_dir=str(tmp_path),
            options={**base_options, **extra},
            timeout_seconds=30,
        )

    instant = animate_to("instant", {})
    faded = animate_to("faded", {"fade_in_duration": 80, "fade_in_steps": 4})
    assert faded["frame_count"] == instant["frame_count"] + (instant["frame_count"] - 1) * 4


def test_render_model_keeps_source_stdout_out_of_protocol(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep user source output off stdout while returning a parseable result."""
    result = render_model(
        source=(
            "print('source output')\n"
            "import torch\nmodel = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))"
        ),
        input_shape=(1, 1, 2, 2),
        style="graph",
        output_path="source-print.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    captured = capsys.readouterr()
    assert "source output" not in captured.out
    assert Path(result["output_path"]).is_file()


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"source": "   "}, ValueError, "source must be a non-empty string"),
        ({"model_expression": ""}, ValueError, "model_expression must be a non-empty string"),
        ({"options": []}, TypeError, "options must be a JSON object"),
        ({"timeout_seconds": True}, TypeError, "timeout_seconds must be an integer"),
        ({"timeout_seconds": 0}, ValueError, "timeout_seconds must be between"),
        ({"timeout_seconds": 601}, ValueError, "timeout_seconds must be between"),
    ],
)
def test_runner_rejects_invalid_job_arguments(
    tmp_path: Path,
    overrides: dict[str, object],
    error: type[Exception],
    match: str,
) -> None:
    """Reject malformed job controls before starting a worker."""
    arguments: dict[str, object] = {
        "source": MODEL_SOURCE,
        "input_shape": [1, 1, 2, 2],
        "output_dir": str(tmp_path),
    }
    arguments.update(overrides)

    with pytest.raises(error, match=match):
        render_model(**arguments)


@pytest.mark.parametrize("path_kind", ["missing", "file"])
def test_runner_rejects_invalid_workdir(tmp_path: Path, path_kind: str) -> None:
    """Require workdir to name an existing directory."""
    workdir = tmp_path / path_kind
    if path_kind == "file":
        workdir.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError, match="workdir"):
        render_model(
            source=MODEL_SOURCE,
            input_shape=[1, 1, 2, 2],
            output_dir=str(tmp_path),
            workdir=str(workdir),
        )


def test_runner_reports_malformed_source(tmp_path: Path) -> None:
    """Surface worker compilation failures as an actionable render error."""
    with pytest.raises(RuntimeError, match=r"(?s)VisualTorch render failed:.*SyntaxError"):
        render_model(
            source="def broken(:\n    pass",
            input_shape=[1, 1, 2, 2],
            output_dir=str(tmp_path),
            timeout_seconds=10,
        )


def test_runner_enforces_timeout(tmp_path: Path) -> None:
    """Stop user source that exceeds the configured worker deadline."""
    with pytest.raises(TimeoutError, match="timed out after 1 seconds"):
        render_model(
            source="import time\ntime.sleep(10)\nimport torch\nmodel = torch.nn.Identity()",
            input_shape=[1, 1, 2, 2],
            output_dir=str(tmp_path),
            timeout_seconds=1,
        )


@pytest.mark.parametrize("failure_site", ["sigterm", "probe", "sigkill"])
def test_process_group_permission_error_falls_back_to_worker_kill(
    monkeypatch: pytest.MonkeyPatch,
    failure_site: str,
) -> None:
    """Kill the direct worker when macOS denies process-group signaling."""
    runner = importlib.import_module("visualtorch_mcp.runner")
    sigkill = 9
    monkeypatch.setattr(runner.signal, "SIGKILL", sigkill, raising=False)
    failing_signal = {
        "sigterm": runner.signal.SIGTERM,
        "probe": 0,
        "sigkill": sigkill,
    }[failure_site]
    clock = iter([0.0, 0.0 if failure_site == "probe" else 2.0])
    signals: list[int] = []

    class FakeProcess:
        pid = 1234
        kill_count = 0
        wait_count = 0

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            self.kill_count += 1

        def wait(self, timeout: int) -> None:
            assert timeout == 1
            self.wait_count += 1

    def kill_process_group(pid: int, sent_signal: int) -> None:
        assert pid == FakeProcess.pid
        signals.append(sent_signal)
        if sent_signal == failing_signal:
            raise PermissionError

    process = FakeProcess()
    monkeypatch.setattr(runner.os, "name", "posix")
    monkeypatch.setattr(runner.os, "killpg", kill_process_group, raising=False)
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))

    runner._terminate_process_tree(process)  # noqa: SLF001 - exercise the cleanup primitive directly.

    assert failing_signal in signals
    assert process.kill_count == 1
    assert process.wait_count == (1 if failure_site == "sigkill" else 0)


def test_mcp_cancellation_stops_worker_and_cleans_staging(tmp_path: Path) -> None:
    """Propagate MCP task cancellation into the worker process and parent-owned staging file."""
    pytest.importorskip("mcp")
    visualize_model = importlib.import_module("visualtorch_mcp.server").visualize_model

    marker_path = tmp_path / "forward-started"
    output_path = tmp_path / "cancelled.png"
    source = (
        "import time\n"
        "from pathlib import Path\n"
        "import torch\n"
        f"marker = Path({str(marker_path)!r})\n"
        "class SlowModel(torch.nn.Module):\n"
        "    def forward(self, value):\n"
        "        marker.write_text('started', encoding='utf-8')\n"
        "        time.sleep(30)\n"
        "        return value\n"
        "model = SlowModel()\n"
    )

    async def cancel_running_job() -> None:
        task = asyncio.create_task(
            visualize_model(
                source=source,
                input_shape=[1, 1, 2, 2],
                output_path=str(output_path),
                timeout_seconds=30,
            ),
        )
        for _ in range(200):
            if marker_path.exists():
                break
            await asyncio.sleep(0.05)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            pytest.fail("worker did not begin model execution")

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        for _ in range(200):
            if not list(tmp_path.glob(".visualtorch-mcp-*")):
                return
            await asyncio.sleep(0.05)
        pytest.fail("cancelled worker did not clean its parent-owned staging file")

    asyncio.run(cancel_running_job())
    assert not output_path.exists()


@pytest.mark.parametrize(("job", "suffix"), [("render", ".png"), ("animate", ".gif")])
def test_worker_protocol_keeps_stdout_json(
    tmp_path: Path,
    job: str,
    suffix: str,
) -> None:
    """Keep static and animation worker stdout parseable despite source output."""
    output_path = tmp_path / f"worker-protocol{suffix}"
    payload_path = tmp_path / "payload.json"
    options: dict[str, object] = {"show_neurons": False, "show_input": False}
    if job == "animate":
        options.update({"frame_duration": 20, "final_hold_duration": 20, "loop": False})
    payload_path.write_text(
        json.dumps(
            {
                "job": job,
                "source": (
                    "print('source output')\n"
                    "import torch\nmodel = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))"
                ),
                "input_shape": [1, 1, 2, 2],
                "style": "graph",
                "model_expression": "model",
                "output_path": str(output_path),
                "options": options,
            },
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and module invocation under test.
        [
            sys.executable,
            "-m",
            "visualtorch_mcp.worker",
            str(payload_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert "source output" not in completed.stdout
    assert "source output" in completed.stderr
    result = json.loads(completed.stdout)
    assert Path(result["output_path"]) == output_path.resolve()
    assert result["kind"] == ("image" if job == "render" else "animation")
    assert output_path.is_file()


def test_render_model_imports_model_from_workdir(tmp_path: Path) -> None:
    """Make the documented workdir available for imports in user source."""
    (tmp_path / "local_model.py").write_text(
        "import torch\nmodel = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2))\n",
        encoding="utf-8",
    )

    result = render_model(
        source="from local_model import model",
        input_shape=(1, 1, 2, 2),
        style="graph",
        output_path="workdir-import.png",
        output_dir=str(tmp_path),
        workdir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]).is_file()


def test_mcp_stdio_end_to_end(tmp_path: Path) -> None:
    """Discover and invoke both artifact paths through the real stdio protocol."""
    mcp_client = pytest.importorskip("mcp")
    stdio_client = importlib.import_module("mcp.client.stdio").stdio_client
    client_session = mcp_client.ClientSession
    server_parameters_type = mcp_client.StdioServerParameters

    executable = shutil.which("visualtorch-mcp")
    if executable is None:
        pytest.fail("mcp is installed, but the visualtorch-mcp console script was not found")

    async def exercise_server() -> tuple[object, object, object, object, object, object, object]:
        # Exercise the module entry point directly. This avoids an extra console-script wrapper
        # process on Windows while speaking the exact same stdio MCP protocol.
        server_parameters = server_parameters_type(command=sys.executable, args=["-m", "visualtorch_mcp"])
        async with (
            stdio_client(server_parameters) as (read_stream, write_stream),
            client_session(read_stream, write_stream) as session,
        ):
            await session.initialize()
            tools = await session.list_tools()
            resources = await session.list_resources()
            version = await session.read_resource("visualtorch://version")
            capabilities_resource = await session.read_resource("visualtorch://capabilities")
            capabilities_result = await session.call_tool("visualtorch_capabilities", {"style": "layered"})
            static_result = await session.call_tool(
                "visualize_model",
                {
                    "source": f"print('source output')\n{MODEL_SOURCE}",
                    "input_shape": [1, 1, 2, 2],
                    "output_path": "stdio-static.png",
                    "output_dir": str(tmp_path),
                    "options": {"show_neurons": False, "show_input": False},
                    "timeout_seconds": 30,
                },
            )
            animation_result = await session.call_tool(
                "animate_model",
                {
                    "source": f"print('source output')\n{MODEL_SOURCE}",
                    "input_shape": [1, 1, 2, 2],
                    "style": "flow",
                    "output_path": "stdio-animation.gif",
                    "output_dir": str(tmp_path),
                    "options": {
                        "show_input": False,
                        "frame_duration": 20,
                        "final_hold_duration": 20,
                        "loop": False,
                    },
                    "timeout_seconds": 30,
                },
            )
        return (
            tools,
            resources,
            version,
            capabilities_resource,
            capabilities_result,
            static_result,
            animation_result,
        )

    (
        tools,
        resources,
        version,
        capabilities_resource,
        capabilities_result,
        static_result,
        animation_result,
    ) = asyncio.run(exercise_server())

    assert {"visualize_model", "animate_model", "visualtorch_capabilities"} <= {tool.name for tool in tools.tools}
    assert {"visualtorch://version", "visualtorch://capabilities"} <= {
        str(resource.uri) for resource in resources.resources
    }
    assert version.contents
    capabilities = json.loads(capabilities_resource.contents[0].text)
    assert capabilities["server"]["transport"] == "stdio"
    assert not capabilities_result.isError
    assert not static_result.isError
    assert not animation_result.isError
    assert (tmp_path / "stdio-static.png").is_file()
    assert (tmp_path / "stdio-animation.gif").is_file()


def test_default_output_dir_ignores_server_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve the default and relative output directories per call, never from the host's cwd."""
    home = tmp_path / "home"
    host_cwd = tmp_path / "host-cwd"
    workdir = tmp_path / "project"
    for directory in (home, host_cwd, workdir):
        directory.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(host_cwd)
    default_dir = (home / "visualtorch_outputs").resolve()

    assert resolve_output_path("architecture.png", None, "graph").parent == default_dir
    assert resolve_output_path(None, None, "graph").parent == default_dir
    assert resolve_output_path("a.png", "diagrams", "graph") == default_dir / "diagrams" / "a.png"
    in_workdir = resolve_output_path("a.png", "diagrams", "graph", workdir=workdir)
    assert in_workdir == (workdir / "diagrams" / "a.png").resolve()
    assert not list(host_cwd.iterdir())


def test_runner_rejects_relative_workdir(tmp_path: Path) -> None:
    """Refuse a workdir that would depend on the server's working directory."""
    with pytest.raises(ValueError, match="workdir must be an absolute path"):
        render_model(source=MODEL_SOURCE, input_shape=[1, 1, 2, 2], output_dir=str(tmp_path), workdir="project")


@pytest.mark.parametrize(
    ("requested", "job", "expected"),
    [
        ("resnet-1.5", "render", "resnet-1.5.png"),
        ("model_v1.1", "render", "model_v1.1.png"),
        ("model_v1.2", "render", "model_v1.2.png"),
        ("Diagram.PNG", "render", "Diagram.PNG"),
        ("diagram.jpeg", "render", "diagram.png"),
        ("reveal.v2.png", "animate", "reveal.v2.gif"),
        ("Reveal.GIF", "animate", "Reveal.GIF"),
        ("figure.avif", "render", "figure.png"),
    ],
)
def test_output_suffix_keeps_dotted_names(tmp_path: Path, requested: str, job: str, expected: str) -> None:
    """Swap only real image extensions so dotted names never collapse onto each other."""
    assert resolve_output_path(requested, str(tmp_path), "graph", job=job) == (tmp_path / expected).resolve()


def test_absolute_output_path_ignores_unused_output_dir(tmp_path: Path) -> None:
    """Do not validate an output_dir that an absolute output_path never uses."""
    stale_output_dir = tmp_path / "not-a-directory"
    stale_output_dir.write_text("content", encoding="utf-8")
    target = tmp_path / "out.png"

    assert resolve_output_path(str(target), str(stale_output_dir), "graph") == target.resolve()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_published_artifacts_get_regular_file_permissions(tmp_path: Path) -> None:
    """Create staging files through the umask and keep an existing artifact's mode on replace."""
    previous_umask = os.umask(0o022)
    try:
        staging = reserve_staging_path(tmp_path, ".png")
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(staging.stat().st_mode) == 0o644
    fresh = tmp_path / "fresh.png"
    publish_artifact(staging, fresh)
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o644

    existing = tmp_path / "existing.png"
    existing.write_bytes(b"old")
    existing.chmod(0o640)
    staging = reserve_staging_path(tmp_path, ".png")
    staging.write_bytes(b"new")
    publish_artifact(staging, existing)
    assert existing.read_bytes() == b"new"
    assert stat.S_IMODE(existing.stat().st_mode) == 0o640


def test_worker_exits_without_waiting_for_lingering_source_threads(tmp_path: Path) -> None:
    """Return as soon as the artifact is written, even if model source leaves threads or atexit hooks."""
    source = (
        "import atexit, threading, time\n"
        "threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "atexit.register(time.sleep, 60)\n"
        f"{MODEL_SOURCE}\n"
    )
    started = time.monotonic()
    result = render_model(
        source=source,
        input_shape=(1, 1, 2, 2),
        output_path="lingering.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=40,
    )

    assert time.monotonic() - started < 30
    assert Path(result["output_path"]).is_file()
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


def test_late_failure_leaves_existing_artifact_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the previous file when the job fails after the worker has finished rendering."""
    runner = importlib.import_module("visualtorch_mcp.runner")

    def reject_result(*_args: object) -> None:
        message = "result rejected after the render finished"
        raise RuntimeError(message)

    monkeypatch.setattr(runner, "_parse_worker_result", reject_result)
    existing = tmp_path / "architecture.png"
    existing.write_bytes(b"previous artifact")

    with pytest.raises(RuntimeError, match="result rejected"):
        render_model(
            source=MODEL_SOURCE,
            input_shape=(1, 1, 2, 2),
            output_path=str(existing),
            options={"show_neurons": False},
            timeout_seconds=30,
        )

    assert existing.read_bytes() == b"previous artifact"
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


def test_worker_ignores_modules_in_server_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start the worker outside the host's cwd so local files cannot shadow installed packages."""
    host_cwd = tmp_path / "host-cwd"
    host_cwd.mkdir()
    for module in ("json", "inspect", "visualtorch"):
        (host_cwd / f"{module}.py").write_text("raise RuntimeError('shadowed module imported')\n", encoding="utf-8")
    monkeypatch.chdir(host_cwd)

    result = render_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        output_path="shadow-free.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]).is_file()


def test_source_cannot_exit_the_worker_silently(tmp_path: Path) -> None:
    """Report sys.exit() from model source instead of an empty, invalid protocol response."""
    with pytest.raises(RuntimeError, match=r"(?s)SystemExit\(0\).*sys\.exit\(\)"):
        render_model(
            source=f"{MODEL_SOURCE}\nimport sys\nsys.exit(0)",
            input_shape=(1, 1, 2, 2),
            output_dir=str(tmp_path),
            timeout_seconds=30,
        )


def test_source_sees_clean_argv(tmp_path: Path) -> None:
    """Hide the worker's payload argument from module-level argument parsing in model source."""
    result = render_model(
        source=f"import argparse\nargparse.ArgumentParser().parse_args()\n{MODEL_SOURCE}",
        input_shape=(1, 1, 2, 2),
        output_path="argparse.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]).is_file()


def test_animation_controls_use_defaults_for_null_and_round_to_gif_resolution() -> None:
    """Drop null animation controls so defaults apply, and round GIF delays to 10 ms steps."""
    prepared = _prepare_animation_options(
        {
            "frame_duration": None,
            "final_hold_duration": 25,
            "loop": None,
            "fade_in_duration": None,
            "fade_in_steps": None,
            "show_input": False,
        },
    )
    assert prepared == {"final_hold_duration": 30, "show_input": False}
    # APNG and WebP store exact milliseconds, so their delays are left as requested.
    assert _prepare_animation_options({"frame_duration": 333}, ".apng")["frame_duration"] == 333
    assert _prepare_animation_options({"frame_duration": 333}, ".webp")["frame_duration"] == 333
    assert _prepare_animation_options({"frame_duration": 333})["frame_duration"] == 330
    assert _prepare_animation_options({"frame_duration": 655345})["frame_duration"] == 655350


def test_animate_model_accepts_null_animation_controls(tmp_path: Path) -> None:
    """Render with VisualTorch's defaults when a client sends null animation controls."""
    result = animate_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        output_path="null-controls.gif",
        output_dir=str(tmp_path),
        options={"show_neurons": False, "frame_duration": None, "final_hold_duration": None, "loop": None},
        timeout_seconds=30,
    )

    assert result["durations_ms"][-1] == 1500
    assert result["loop"] is True
    with Image.open(result["output_path"]) as artifact:
        assert artifact.info["loop"] == 0


def test_reference_for_one_style_keeps_render_page() -> None:
    """Keep the render() API page when filtering documentation links to one style."""
    reference = docs_manifest("layered")

    assert "- Render\n" in reference
    assert "- Flow View\n" in reference
    assert "- Graph View\n" not in reference


def test_stop_worker_gives_up_on_an_unkillable_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bound every wait when a worker cannot be reaped, so timeouts and cancellations still return."""
    runner = importlib.import_module("visualtorch_mcp.runner")
    monkeypatch.setattr(runner, "_terminate_process_tree", lambda _process: None)
    timeouts: list[float | None] = []

    class Stream:
        closed = False

        def close(self) -> None:
            self.closed = True

    class StuckProcess:
        args = ("worker",)
        stdout = Stream()

        def communicate(self, timeout: float | None = None) -> None:
            timeouts.append(timeout)
            raise subprocess.TimeoutExpired(self.args, timeout or 0)

        def kill(self) -> None:
            return

        def wait(self, timeout: float | None = None) -> None:
            timeouts.append(timeout)
            raise subprocess.TimeoutExpired(self.args, timeout or 0)

    process = StuckProcess()
    runner._stop_worker(process)  # noqa: SLF001 - exercise the cleanup primitive directly.

    assert timeouts
    assert None not in timeouts
    assert process.stdout.closed is (os.name != "nt")


def test_worker_stops_itself_when_server_process_dies(tmp_path: Path) -> None:
    """Stop an orphaned worker and remove its staging file once the supervising process exits."""
    fake_server = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL,
    )
    output_path = tmp_path / "orphan.png"
    staging_path = reserve_staging_path(tmp_path, ".png")
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(
        json.dumps(
            {
                "job": "render",
                "source": "import time\ntime.sleep(120)\nmodel = None",
                "input_shape": [1, 1, 2, 2],
                "style": "graph",
                "output_path": str(output_path),
                "staging_path": str(staging_path),
                "parent_pid": fake_server.pid,
                "timeout_seconds": 600,
            },
        ),
        encoding="utf-8",
    )
    worker = subprocess.Popen(  # noqa: S603 - fixed interpreter and module invocation under test.
        [sys.executable, "-m", "visualtorch_mcp.worker", str(payload_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        time.sleep(2)
        assert worker.poll() is None
        fake_server.kill()
        fake_server.wait(timeout=10)
        _, stderr = worker.communicate(timeout=30)
    finally:
        for process in (fake_server, worker):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)

    assert worker.returncode != 0
    assert "MCP server process exited" in stderr
    assert not staging_path.exists()
    assert not output_path.exists()


def _process_alive(pid: int) -> bool:
    """Return whether a process exists and has not exited, without signalling it."""
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 - Windows-only helper.

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # noqa: FBT003 - Win32 BOOL argument.
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running.
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        return proc_stat.read_text().rsplit(")", 1)[-1].split()[0] != "Z"
    return True


def _wait_until_gone(pid: int, timeout: float = 15) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            return True
        time.sleep(0.1)
    return False


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_staging_file_is_no_more_readable_than_the_file_it_replaces(tmp_path: Path) -> None:
    """Start a replacement's staging file with the existing artifact's private mode."""
    existing = tmp_path / "private.png"
    existing.write_bytes(b"old")
    existing.chmod(0o600)
    previous_umask = os.umask(0o022)
    try:
        staging = reserve_staging_path(tmp_path, ".png", replaces=existing)
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(staging.stat().st_mode) == 0o600


def test_cancelled_call_has_no_side_effects_after_it_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finish cancellation only once the job thread is done, so a late publish cannot follow it."""
    pytest.importorskip("mcp")
    server = importlib.import_module("visualtorch_mcp.server")
    runner = importlib.import_module("visualtorch_mcp.runner")
    real_publish = runner.publish_artifact
    publishing = threading.Event()
    release = threading.Event()

    def slow_publish(staging_path: Path, output_path: Path) -> None:
        publishing.set()
        release.wait(30)
        real_publish(staging_path, output_path)

    monkeypatch.setattr(runner, "publish_artifact", slow_publish)
    output_path = tmp_path / "raced.png"
    output_path.write_bytes(b"previous artifact")

    async def cancel_while_publishing() -> None:
        task = asyncio.create_task(
            server.visualize_model(
                source=MODEL_SOURCE,
                input_shape=[1, 1, 2, 2],
                output_path=str(output_path),
                options={"show_neurons": False},
                timeout_seconds=30,
            ),
        )
        for _ in range(600):
            if publishing.is_set():
                break
            await asyncio.sleep(0.05)
        else:
            release.set()
            pytest.fail("job never reached publication")

        task.cancel()
        await asyncio.sleep(0.3)
        assert not task.done(), "cancellation completed while the job thread was still publishing"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_while_publishing())
    settled = output_path.read_bytes()
    time.sleep(0.5)
    assert output_path.read_bytes() == settled
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


def test_successful_job_stops_daemonic_multiprocessing_children(tmp_path: Path) -> None:
    """Terminate daemonic children as normal interpreter shutdown would, despite os._exit()."""
    pid_file = tmp_path / "child.pid"
    source = (
        "import multiprocessing, time\n"
        "from pathlib import Path\n"
        "child = multiprocessing.Process(target=time.sleep, args=(300,), daemon=True)\n"
        "child.start()\n"
        f"Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        f"{MODEL_SOURCE}\n"
    )
    render_model(
        source=source,
        input_shape=(1, 1, 2, 2),
        output_path="daemon-child.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=60,
    )

    assert _wait_until_gone(int(pid_file.read_text()))


def test_model_source_runs_beside_its_artifact_without_workdir(tmp_path: Path) -> None:
    """Run model source in the output directory, not in the worker's deleted scratch directory."""
    source = f"from pathlib import Path\nPath('side-file.txt').write_text(str(Path.cwd()))\n{MODEL_SOURCE}"
    render_model(
        source=source,
        input_shape=(1, 1, 2, 2),
        output_path="cwd-check.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    side_file = tmp_path / "side-file.txt"
    assert side_file.is_file()
    assert Path(side_file.read_text()).resolve() == tmp_path.resolve()


def test_relative_pythonpath_resolves_against_server_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep relative PYTHONPATH entries pointing where they did for the server process."""
    project = tmp_path / "project"
    (project / "lib").mkdir(parents=True)
    (project / "lib" / "helper_model.py").write_text(MODEL_SOURCE + "\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PYTHONPATH", "lib")

    result = render_model(
        source="from helper_model import model",
        input_shape=(1, 1, 2, 2),
        output_path="pythonpath.png",
        output_dir=str(tmp_path),
        workdir=str(project),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]).is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows drive- and root-relative paths")
@pytest.mark.parametrize("output_dir", ["C:images", "\\images"])
def test_partly_anchored_windows_output_dir_is_rejected(tmp_path: Path, output_dir: str) -> None:
    """Reject Windows paths that would silently resolve against the server's current directory."""
    with pytest.raises(ValueError, match="plain relative path"):
        resolve_output_path("a.png", output_dir, "graph", workdir=tmp_path)


def test_absolute_output_path_ignores_blank_output_dir(tmp_path: Path) -> None:
    """Treat a blank output_dir like any other unused output_dir."""
    target = tmp_path / "out.png"

    assert resolve_output_path(str(target), "   ", "graph") == target.resolve()


def test_watchdog_only_deletes_reserved_staging_files(tmp_path: Path) -> None:
    """Never let an orphaned worker delete an output path or another arbitrary file."""
    worker = importlib.import_module("visualtorch_mcp.worker")
    output_path = tmp_path / "out.png"
    staging_path = tmp_path / ".visualtorch-mcp-0123456789abcdef.png"

    cleanup = worker._orphan_cleanup_path  # noqa: SLF001 - exercise the guard directly.
    assert cleanup({"staging_path": str(staging_path), "output_path": str(output_path)}) == staging_path
    assert cleanup({"staging_path": str(output_path), "output_path": str(output_path)}) is None
    assert cleanup({"staging_path": str(tmp_path / "notes.txt"), "output_path": str(output_path)}) is None
    assert cleanup({"output_path": str(output_path)}) is None


def test_parent_monitor_reports_an_already_exited_parent() -> None:
    """Treat a server that exited before the worker started as gone, on every platform."""
    worker = importlib.import_module("visualtorch_mcp.worker")
    exited = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    exited.wait(timeout=30)
    pid = exited.pid
    # Drop Popen's process handle too, so on Windows no handle keeps the exited process around.
    del exited
    gc.collect()

    assert worker._parent_monitor(pid)() is False  # noqa: SLF001 - exercise the monitor directly.


def test_direct_worker_with_staging_path_still_publishes(tmp_path: Path) -> None:
    """Publish the artifact itself when a direct caller did not ask the server to publish it."""
    output_path = tmp_path / "direct.png"
    staging_path = reserve_staging_path(tmp_path, ".png")
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(
        json.dumps(
            {
                "job": "render",
                "source": MODEL_SOURCE,
                "input_shape": [1, 1, 2, 2],
                "style": "graph",
                "output_path": str(output_path),
                "staging_path": str(staging_path),
                "options": {"show_neurons": False},
            },
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(  # noqa: S603 - fixed interpreter and module invocation under test.
        [sys.executable, "-m", "visualtorch_mcp.worker", str(payload_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stderr
    assert output_path.is_file()
    assert not staging_path.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX sessions and process groups")
def test_server_crash_stops_worker_and_its_descendants(tmp_path: Path) -> None:
    """SIGKILL a real server mid-render; its worker and the worker's children must go too."""
    pid_file = tmp_path / "pids"
    model_source = (
        "import os, subprocess, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen(['sleep', '300'])\n"
        f"Path({str(pid_file)!r}).write_text(f'{{os.getpid()}} {{child.pid}}')\n"
        "time.sleep(300)\n"
        "model = None\n"
    )
    server_code = (
        "from visualtorch_mcp.runner import render_model\n"
        f"render_model(source={model_source!r}, input_shape=[1, 4], output_path='crash.png', "
        f"output_dir={str(tmp_path)!r}, timeout_seconds=600)\n"
    )
    server = subprocess.Popen(  # noqa: S603 - fixed interpreter running test-built code.
        [sys.executable, "-c", server_code],
        stdin=subprocess.DEVNULL,
    )
    try:
        for _ in range(600):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            time.sleep(0.1)
        else:
            pytest.fail("worker never started model source")
        worker_pid, grandchild_pid = map(int, pid_file.read_text().split())
        assert list(tmp_path.glob(".visualtorch-mcp-*"))
    finally:
        server.kill()
        server.wait(timeout=10)

    assert _wait_until_gone(worker_pid)
    assert _wait_until_gone(grandchild_pid)
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize("existing_mode", [0o444, 0o200])
def test_rerendering_over_a_file_without_owner_read_write_keeps_its_mode(
    tmp_path: Path,
    existing_mode: int,
) -> None:
    """Stage with owner read/write even when the file being replaced lacks them, then restore its mode."""
    existing = tmp_path / "locked.png"
    existing.write_bytes(b"previous artifact")
    existing.chmod(existing_mode)

    result = render_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        output_path=str(existing),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]) == existing.resolve()
    assert stat.S_IMODE(existing.stat().st_mode) == existing_mode
    existing.chmod(0o600)
    assert existing.read_bytes() != b"previous artifact"
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


def test_cancellation_check_and_publish_hold_the_cancel_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publish under the lock that guards cancel_event, so no cancel can land between check and move."""
    runner = importlib.import_module("visualtorch_mcp.runner")
    real_publish = runner.publish_artifact
    cancel_event = threading.Event()
    cancel_lock = threading.Lock()
    lock_held_during_publish: list[bool] = []

    def checking_publish(staging_path: Path, output_path: Path) -> None:
        lock_held_during_publish.append(cancel_lock.locked())
        real_publish(staging_path, output_path)

    monkeypatch.setattr(runner, "publish_artifact", checking_publish)

    result = render_model(
        source=MODEL_SOURCE,
        input_shape=(1, 1, 2, 2),
        output_path="locked-publish.png",
        output_dir=str(tmp_path),
        options={"show_neurons": False},
        timeout_seconds=30,
        _cancel_event=cancel_event,
        _cancel_lock=cancel_lock,
    )

    assert Path(result["output_path"]).is_file()
    assert lock_held_during_publish == [True]
    assert not cancel_lock.locked()


def test_cancel_after_the_worker_succeeds_keeps_the_existing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel set after the worker has finished, but before publication, must not replace the file."""
    runner = importlib.import_module("visualtorch_mcp.runner")
    real_parse = runner._parse_worker_result  # noqa: SLF001 - wrap the step just before publication.
    cancel_event = threading.Event()
    cancel_lock = threading.Lock()

    def parse_then_cancel(*args: object) -> dict[str, object]:
        result = real_parse(*args)
        with cancel_lock:
            cancel_event.set()
        return result

    monkeypatch.setattr(runner, "_parse_worker_result", parse_then_cancel)
    existing = tmp_path / "kept.png"
    existing.write_bytes(b"previous artifact")

    with pytest.raises(runner.JobCancelledError):
        render_model(
            source=MODEL_SOURCE,
            input_shape=(1, 1, 2, 2),
            output_path=str(existing),
            options={"show_neurons": False},
            timeout_seconds=30,
            _cancel_event=cancel_event,
            _cancel_lock=cancel_lock,
        )

    assert existing.read_bytes() == b"previous artifact"
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))


def test_empty_pythonpath_entry_keeps_meaning_the_server_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve an empty PYTHONPATH entry, which Python reads as the cwd, against the server's cwd."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "cwd_model.py").write_text(MODEL_SOURCE + "\n", encoding="utf-8")
    monkeypatch.chdir(project)
    # As left by `export PYTHONPATH=$PYTHONPATH:/x` when PYTHONPATH was unset.
    monkeypatch.setenv("PYTHONPATH", os.pathsep + str(tmp_path / "elsewhere"))

    result = render_model(
        source="from cwd_model import model",
        input_shape=(1, 1, 2, 2),
        output_path="empty-pythonpath.png",
        output_dir=str(tmp_path / "out"),
        options={"show_neurons": False},
        timeout_seconds=30,
    )

    assert Path(result["output_path"]).is_file()


def test_worker_rejects_parent_publishes_without_staging_path(tmp_path: Path) -> None:
    """Refuse a payload whose staging file nobody would publish or clean up, before running source."""
    worker = importlib.import_module("visualtorch_mcp.worker")
    marker = tmp_path / "source-ran"
    payload = {
        "job": "render",
        "source": f"from pathlib import Path\nPath({str(marker)!r}).touch()\n{MODEL_SOURCE}",
        "input_shape": [1, 1, 2, 2],
        "style": "graph",
        "output_path": str(tmp_path / "unpublished.png"),
        "parent_publishes": True,
        "options": {"show_neurons": False},
    }

    with pytest.raises(ValueError, match="parent_publishes requires a staging_path"):
        worker._run_from_payload(payload)  # noqa: SLF001 - exercise payload validation directly.

    assert not marker.exists()
    assert not (tmp_path / "unpublished.png").exists()
    assert not list(tmp_path.glob(".visualtorch-mcp-*"))
