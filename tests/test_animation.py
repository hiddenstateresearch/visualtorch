"""Tests for visualtorch.animate(), the unified entry point for animated rendering.

The underlying per-style implementations (`_graph_view_animate`/`_flow_view_animate`/
`_lenet_view_animate`) are intentionally private and never imported directly here - matching how
`test_render.py` only ever exercises `render()`, never the private `_render_graph`/etc. helpers.
"""

# Copyright (C) 2024 VisualTorch Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Callable

import pytest
import torch
from PIL import Image, ImageChops, ImageStat
from torch import nn
from visualtorch import animate
from visualtorch._animation import animate_frames
from visualtorch.backend import extract_architecture

# graph_view/flow_view/lenet_view are deprecated in favor of render() - importing the private
# implementations directly (used here only to compare animate()'s last frame against the static
# render for byte-identical output) so this doesn't spam a DeprecationWarning on every call.
from visualtorch.flow import _flow_view as flow_view
from visualtorch.graph import _graph_view as graph_view
from visualtorch.lenet_style import _lenet_view as lenet_view

_STATIC_VIEW_FUNCS: dict[str, Callable] = {
    "graph": graph_view,
    "flow": flow_view,
    "lenet": lenet_view,
}
_STYLES = list(_STATIC_VIEW_FUNCS)

# Shared fade config for the fade-in tests: 300ms total, split into 3 interpolated frames of 100ms
# each, which round-trips through GIF's whole-centisecond delays without any rounding.
_FADE_DURATION = 300
_FADE_STEPS = 3


@pytest.fixture
def sequential_model() -> nn.Module:
    """A simple, single-input model with no branching."""
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(8, 16, 3, 1, 1),
    )


@pytest.fixture
def residual_model() -> nn.Module:
    """A model with a skip connection, to prove the merge column animates correctly."""

    class ResidualBlock(nn.Module):
        """conv1/bn1/relu/conv2/bn2 with a skip connection around them."""

        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(4, 4, 3, 1, 1)
            self.bn1 = nn.BatchNorm2d(4)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv2d(4, 4, 3, 1, 1)
            self.bn2 = nn.BatchNorm2d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Forward pass with a skip connection around conv1/bn1/relu/conv2/bn2."""
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = out + identity
            return self.relu(out)

    return ResidualBlock()


@pytest.fixture
def siamese_model() -> nn.Module:
    """A two-input model, to prove parallel inputs reveal together, in the same frame."""

    class SiameseNet(nn.Module):
        """An image branch and a tabular-vector branch, merged by concat."""

        def __init__(self) -> None:
            super().__init__()
            self.image_branch = nn.Sequential(
                nn.Conv2d(3, 8, 3, 1, 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            self.vector_branch = nn.Sequential(nn.Linear(10, 8), nn.ReLU())
            self.head = nn.Linear(16, 4)

        def forward(self, image: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            """Run each branch on its own input, then concatenate and project."""
            merged = torch.cat([self.image_branch(image), self.vector_branch(vector)], dim=1)
            return self.head(merged)

    return SiameseNet()


@pytest.fixture
def inception_model() -> nn.Module:
    """A multi-branch (not just a residual skip) model: parallel paths merged by addition."""

    class InceptionBlock(nn.Module):
        """3 parallel conv branches on the same input, merged by addition."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.branch1 = nn.Conv2d(channels, channels, kernel_size=1)
            self.branch2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.branch3 = nn.Conv2d(channels, channels, kernel_size=5, padding=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Run every branch on the same input, then merge by addition."""
            return self.branch1(x) + self.branch2(x) + self.branch3(x)

    return InceptionBlock(channels=4)


def _non_background_pixel_count(img: Image.Image, background_fill: str = "white") -> int:
    """Count pixels differing from `background_fill`, as a proxy for "how much has been drawn"."""
    bg = Image.new("RGB", (1, 1), background_fill).getpixel((0, 0))
    return sum(1 for pixel in img.convert("RGB").getdata() if pixel != bg)


def _saved_durations(path: object) -> list[int]:
    """Read back every frame's display duration from a saved animation, in any supported format."""
    durations = []
    with Image.open(path) as saved:
        for index in range(getattr(saved, "n_frames", 1)):
            saved.seek(index)
            saved.load()  # WebP only reports a frame's duration once that frame is decoded.
            durations.append(int(saved.info["duration"]))
    return durations


def _visible_pixels(img: Image.Image) -> bytes:
    """Every RGBA pixel's bytes, with the color of fully transparent ones blanked out."""
    rgba = img.convert("RGBA")
    visible = rgba.getchannel("A").point(lambda alpha: 255 if alpha else 0)
    blanked = Image.new("RGBA", rgba.size)
    blanked.paste(rgba, mask=visible)
    return blanked.tobytes()


def _difference_from(img: Image.Image, reference: Image.Image) -> int:
    """Total per-channel difference between two frames, as a proxy for "how far apart they are"."""
    return sum(ImageStat.Stat(ImageChops.difference(img.convert("RGB"), reference.convert("RGB"))).sum)


@pytest.mark.parametrize("style", _STYLES)
def test_frame_count_matches_column_count(style: str, sequential_model: nn.Module) -> None:
    """Animating a plain sequential model yields one frame per traced column."""
    input_shape = (1, 3, 8, 8)
    frames = animate(sequential_model, input_shape, style=style)
    architecture = extract_architecture(sequential_model, input_shape)
    assert len(frames) == len(architecture.columns)


@pytest.mark.parametrize("style", _STYLES)
def test_ink_is_non_decreasing_across_frames(style: str, residual_model: nn.Module) -> None:
    """Nothing disappears frame to frame - each frame reveals strictly more than the last."""
    frames = animate(residual_model, (1, 4, 8, 8), style=style)
    ink_counts = [_non_background_pixel_count(frame) for frame in frames]
    assert ink_counts == sorted(ink_counts)
    assert ink_counts[0] < ink_counts[-1]


@pytest.mark.parametrize("style", _STYLES)
@pytest.mark.parametrize("extra_kwargs", [{}, {"show_dimension": True}])
def test_last_frame_matches_static_render(style: str, residual_model: nn.Module, extra_kwargs: dict) -> None:
    """The fully-revealed last frame must be byte-identical to the equivalent static render."""
    input_shape = (1, 4, 8, 8)
    frames = animate(residual_model, input_shape, style=style, **extra_kwargs)
    static_img = _STATIC_VIEW_FUNCS[style](residual_model, input_shape, **extra_kwargs)
    assert frames[-1].tobytes() == static_img.tobytes()


def test_graph_last_frame_matches_static_show_neurons_true() -> None:
    """graph_view's show_neurons=True path (unique to graph style) also matches statically."""
    model = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
    input_shape = (1, 4)
    frames = animate(model, input_shape, style="graph", show_neurons=True)
    static_img = graph_view(model, input_shape, show_neurons=True)
    assert frames[-1].tobytes() == static_img.tobytes()


def test_flow_legend_fixed_and_correct_from_first_frame() -> None:
    """Flow's animated legend renders full/fixed from frame 0, matching the static legend."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1), nn.BatchNorm2d(4), nn.ReLU())
    input_shape = (1, 3, 8, 8)

    no_legend_static = flow_view(model, input_shape, legend=False)
    static_with_legend = flow_view(model, input_shape, legend=True)
    frames = animate(model, input_shape, style="flow", legend=True)

    assert frames[-1].tobytes() == static_with_legend.tobytes()

    # legend_position defaults to "bottom-left": the legend strip is appended below the
    # diagram, so its height is exactly the difference between the legend-on and legend-off
    # canvas heights, regardless of any width padding differences between the two.
    legend_strip_height = static_with_legend.height - no_legend_static.height
    assert legend_strip_height > 0

    def legend_crop(img: Image.Image) -> Image.Image:
        return img.crop((0, img.height - legend_strip_height, img.width, img.height))

    # The legend is drawn full/fixed from frame 0 onward - even though the diagram above it is
    # still mostly unrevealed, the legend strip itself should already match the final frame.
    assert legend_crop(frames[0]).tobytes() == legend_crop(frames[-1]).tobytes()


@pytest.mark.parametrize("style", ["graph", "lenet"])
def test_graph_and_lenet_legends_are_fixed_from_first_frame(style: str) -> None:
    """Graph and LeNet animations should show the complete, fixed legend on every frame."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1), nn.BatchNorm2d(4), nn.ReLU())
    input_shape = (1, 3, 8, 8)

    no_legend_static = _STATIC_VIEW_FUNCS[style](model, input_shape, legend=False)
    static_with_legend = _STATIC_VIEW_FUNCS[style](model, input_shape, legend=True)
    frames = animate(model, input_shape, style=style, legend=True)

    assert frames[-1].tobytes() == static_with_legend.tobytes()

    legend_strip_height = static_with_legend.height - no_legend_static.height
    assert legend_strip_height > 0

    def legend_crop(img: Image.Image) -> Image.Image:
        return img.crop((0, img.height - legend_strip_height, img.width, img.height))

    assert legend_crop(frames[0]).tobytes() == legend_crop(frames[-1]).tobytes()


@pytest.mark.parametrize("style", ["graph", "lenet"])
def test_graph_and_lenet_animate_forwards_legend_position(style: str) -> None:
    """Animated graph and LeNet renders should place legends like static renders."""
    model = nn.Sequential(nn.Conv2d(3, 4, 3, 1, 1), nn.BatchNorm2d(4), nn.ReLU())
    input_shape = (1, 3, 8, 8)

    static_top = _STATIC_VIEW_FUNCS[style](model, input_shape, legend=True, legend_position="top-left")
    static_bottom = _STATIC_VIEW_FUNCS[style](model, input_shape, legend=True, legend_position="bottom-left")
    frames = animate(model, input_shape, style=style, legend=True, legend_position="top-left")

    assert frames[-1].tobytes() == static_top.tobytes()
    assert frames[-1].tobytes() != static_bottom.tobytes()


@pytest.mark.parametrize("style", _STYLES)
def test_show_dimension_labels_appear_with_their_column(style: str, sequential_model: nn.Module) -> None:
    """A column's shape label appears exactly when that column's boxes do, not before."""
    input_shape = (1, 3, 8, 8)
    frames = animate(sequential_model, input_shape, style=style, show_dimension=True)
    no_labels_frames = animate(sequential_model, input_shape, style=style, show_dimension=False)

    # Every frame with labels should have at least as much ink as its no-label counterpart, and
    # strictly more once there's a column with a shape label reserved for it (frame 0 already
    # has a label for the input, so compare from frame 1 onward to catch a genuinely new label).
    for with_labels, without_labels in zip(frames[1:], no_labels_frames[1:], strict=True):
        assert _non_background_pixel_count(with_labels) > _non_background_pixel_count(without_labels)


@pytest.mark.parametrize("style", _STYLES)
def test_all_frames_share_canvas_size(style: str, residual_model: nn.Module) -> None:
    """Every frame must be the same size - only the content revealed changes, never the canvas."""
    frames = animate(residual_model, (1, 4, 8, 8), style=style)
    assert len({frame.size for frame in frames}) == 1


@pytest.mark.parametrize("style", _STYLES)
def test_to_file_writes_gif_and_returns_none(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """Passing `to_file` writes the GIF and returns None, unlike the static `*_view()`."""
    out_path = tmp_path / "out.gif"
    result = animate(sequential_model, (1, 3, 8, 8), style=style, to_file=str(out_path))
    assert result is None
    assert out_path.exists()
    with Image.open(out_path) as saved:
        assert saved.format == "GIF"


@pytest.mark.parametrize("style", _STYLES)
def test_to_file_none_returns_frame_list(style: str, sequential_model: nn.Module) -> None:
    """`to_file=None` (the default) returns the raw per-column frames instead of writing a file."""
    result = animate(sequential_model, (1, 3, 8, 8), style=style, to_file=None)
    assert isinstance(result, list)
    assert all(isinstance(frame, Image.Image) for frame in result)


@pytest.mark.parametrize("style", _STYLES)
def test_frame_durations_and_loop_forever(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """Written GIF frame durations and loop-forever metadata round-trip correctly."""
    out_path = tmp_path / "out.gif"
    animate(
        sequential_model,
        (1, 3, 8, 8),
        style=style,
        to_file=str(out_path),
        frame_duration=250,
        final_hold_duration=900,
        loop=True,
    )

    durations = _saved_durations(out_path)
    assert durations[:-1] == [250] * (len(durations) - 1)
    assert durations[-1] == 900
    with Image.open(out_path) as saved:
        assert saved.info.get("loop") == 0  # PIL's convention for "loop forever"


@pytest.mark.parametrize("style", _STYLES)
def test_loop_false_plays_once(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """`loop=False` writes a GIF with no loop extension, the only way a GIF plays exactly once.

    A NETSCAPE loop count of 1 means "repeat once", which browsers play twice.
    """
    out_path = tmp_path / "out.gif"
    animate(sequential_model, (1, 3, 8, 8), style=style, to_file=str(out_path), loop=False)
    assert b"NETSCAPE2.0" not in out_path.read_bytes()
    with Image.open(out_path) as saved:
        assert "loop" not in saved.info


@pytest.mark.parametrize("filename", ["out.png", "out.webp"])
def test_loop_false_plays_once_for_apng_and_webp(filename: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """APNG and WebP count total plays rather than repeats, so `loop=False` writes a count of 1."""
    out_path = tmp_path / filename
    animate(sequential_model, (1, 3, 8, 8), style="flow", to_file=str(out_path), loop=False)
    with Image.open(out_path) as saved:
        assert saved.info.get("loop") == 1


@pytest.mark.parametrize("style", _STYLES)
def test_animate_multi_input_model_matches_static(style: str, siamese_model: nn.Module) -> None:
    """Parallel inputs reveal together (same frame), with no special-casing needed."""
    input_shape = ((1, 3, 8, 8), (1, 10))
    frames = animate(siamese_model, input_shape, style=style)
    static_img = _STATIC_VIEW_FUNCS[style](siamese_model, input_shape)
    assert frames[-1].tobytes() == static_img.tobytes()


@pytest.mark.parametrize("style", _STYLES)
def test_animate_multi_branch_model_matches_static(style: str, inception_model: nn.Module) -> None:
    """Parallel branches (not just a residual skip) reveal together, in the same frame."""
    input_shape = (1, 4, 8, 8)
    frames = animate(inception_model, input_shape, style=style)
    static_img = _STATIC_VIEW_FUNCS[style](inception_model, input_shape)
    assert frames[-1].tobytes() == static_img.tobytes()


def test_animate_defaults_to_graph_style(sequential_model: nn.Module) -> None:
    """Omitting style should animate the graph style (the default), matching render()'s default."""
    default_frames = animate(sequential_model, (1, 3, 8, 8))
    graph_frames = animate(sequential_model, (1, 3, 8, 8), style="graph")
    assert [f.tobytes() for f in default_frames] == [f.tobytes() for f in graph_frames]


def test_animate_rejects_unsupported_style(sequential_model: nn.Module) -> None:
    """An unrecognized style should raise a clear error, not silently fall back."""
    with pytest.raises(ValueError, match="Unsupported style"):
        animate(sequential_model, (1, 3, 8, 8), style="bogus")


def test_animate_rejects_typo_d_kwarg(sequential_model: nn.Module) -> None:
    """A typo'd kwarg should raise TypeError, not be silently ignored."""
    with pytest.raises(TypeError):
        animate(sequential_model, (1, 3, 8, 8), style="graph", nod_size=20)


def _animate_with_fade(model: nn.Module, input_shape: tuple, style: str, **kwargs: object) -> list[Image.Image]:
    """Animate with the shared fade config, so each test only spells out what it varies."""
    frames = animate(
        model,
        input_shape,
        style=style,
        fade_in_duration=_FADE_DURATION,
        fade_in_steps=_FADE_STEPS,
        **kwargs,
    )
    assert isinstance(frames, list)  # to_file wasn't passed by any fade test
    return frames


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_defaults_to_instant_reveal(style: str, sequential_model: nn.Module) -> None:
    """Omitting the fade options reproduces the pre-fade output frame for frame."""
    input_shape = (1, 3, 8, 8)
    default_frames = animate(sequential_model, input_shape, style=style)
    explicitly_off = animate(sequential_model, input_shape, style=style, fade_in_duration=0)
    assert [frame.tobytes() for frame in explicitly_off] == [frame.tobytes() for frame in default_frames]


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_inserts_interpolated_frames(style: str, sequential_model: nn.Module) -> None:
    """Every transition gains `fade_in_steps` interpolated frames, and nothing else changes."""
    input_shape = (1, 3, 8, 8)
    plain = animate(sequential_model, input_shape, style=style)
    faded = _animate_with_fade(sequential_model, input_shape, style)
    assert len(faded) == len(plain) + (len(plain) - 1) * _FADE_STEPS


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_keeps_every_reveal_frame(style: str, sequential_model: nn.Module) -> None:
    """The reveal frames survive unchanged, at their stride-shifted positions - including frame 0."""
    input_shape = (1, 3, 8, 8)
    plain = animate(sequential_model, input_shape, style=style)
    faded = _animate_with_fade(sequential_model, input_shape, style)
    stride = _FADE_STEPS + 1
    revealed = [faded[index * stride] for index in range(len(plain))]
    assert [frame.tobytes() for frame in revealed] == [frame.tobytes() for frame in plain]


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_steps_progress_towards_their_reveal_frame(style: str, residual_model: nn.Module) -> None:
    """Each interpolated frame moves steadily away from the previous frame and towards the next."""
    input_shape = (1, 4, 8, 8)
    plain = animate(residual_model, input_shape, style=style)
    faded = _animate_with_fade(residual_model, input_shape, style)
    stride = _FADE_STEPS + 1
    for index in range(len(plain) - 1):
        preceding, following = plain[index], plain[index + 1]
        steps = [faded[index * stride + step] for step in range(1, stride)]

        distances_from_preceding = [_difference_from(step, preceding) for step in steps]
        distances_to_following = [_difference_from(step, following) for step in steps]

        # Both directions must move monotonically, and never land exactly on either end: a fade
        # is neither an instant jump nor a repeated frame.
        assert distances_from_preceding == sorted(distances_from_preceding)
        assert distances_from_preceding[0] > 0
        assert distances_to_following == sorted(distances_to_following, reverse=True)
        assert distances_to_following[-1] > 0


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_leaves_already_revealed_pixels_untouched(style: str, residual_model: nn.Module) -> None:
    """Only what differs between two reveal frames fades - identical pixels pass through unchanged."""
    input_shape = (1, 4, 8, 8)
    plain = animate(residual_model, input_shape, style=style)
    faded = _animate_with_fade(residual_model, input_shape, style)
    stride = _FADE_STEPS + 1
    for index in range(len(plain) - 1):
        preceding = plain[index].convert("RGB").tobytes()
        following = plain[index + 1].convert("RGB").tobytes()
        untouched = [
            offset
            for offset in range(0, len(preceding), 3)
            if preceding[offset : offset + 3] == following[offset : offset + 3]
        ]
        # A revealed column is a small part of the canvas, so most of it must be untouched.
        assert untouched
        for step in range(1, stride):
            step_bytes = faded[index * stride + step].convert("RGB").tobytes()
            assert all(step_bytes[offset : offset + 3] == preceding[offset : offset + 3] for offset in untouched)


@pytest.mark.parametrize("style", _STYLES)
def test_fade_in_frame_durations_round_trip(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """A saved fade spends `fade_in_duration / fade_in_steps` per interpolated frame."""
    out_path = tmp_path / "fade.gif"
    plain = animate(sequential_model, (1, 3, 8, 8), style=style)
    animate(
        sequential_model,
        (1, 3, 8, 8),
        style=style,
        to_file=str(out_path),
        frame_duration=200,
        final_hold_duration=700,
        fade_in_duration=_FADE_DURATION,
        fade_in_steps=_FADE_STEPS,
    )

    expected_durations: list[int] = []
    for index in range(len(plain)):
        if index:
            expected_durations += [_FADE_DURATION // _FADE_STEPS] * _FADE_STEPS
        expected_durations.append(700 if index == len(plain) - 1 else 200)

    assert _saved_durations(out_path) == expected_durations


@pytest.mark.parametrize(("fade_in_duration", "expected_steps"), [(5, 1), (60, 3)])
def test_fade_in_steps_never_last_under_20ms(
    fade_in_duration: int,
    expected_steps: int,
    sequential_model: nn.Module,
    tmp_path: object,
) -> None:
    """A fade too short for 5 steps of 20ms uses fewer, so browsers don't slow each one to 100ms.

    60ms gets 3 steps of 20ms; 5ms, too short for even one, gets a single 20ms step.
    """
    out_path = tmp_path / "short-fade.gif"
    animate(
        sequential_model,
        (1, 3, 8, 8),
        style="flow",
        to_file=str(out_path),
        frame_duration=100,
        final_hold_duration=100,
        fade_in_duration=fade_in_duration,
        fade_in_steps=5,
    )
    durations = _saved_durations(out_path)
    assert set(durations) == {20, 100}
    assert durations.count(20) == (durations.count(100) - 1) * expected_steps


def test_fade_in_gif_steps_keep_the_full_duration(sequential_model: nn.Module, tmp_path: object) -> None:
    """300ms over 7 steps can't split evenly into centiseconds; the remainder is spread, not lost."""
    out_path = tmp_path / "uneven.gif"
    animate(
        sequential_model,
        (1, 3, 8, 8),
        style="flow",
        to_file=str(out_path),
        frame_duration=200,
        final_hold_duration=700,
        fade_in_duration=300,
        fade_in_steps=7,
    )
    durations = _saved_durations(out_path)
    fade = durations[1:8]
    assert durations[8] == 200
    assert sum(fade) == 300
    assert set(fade) == {40, 50}


def test_fade_in_over_transparent_background_has_no_halo() -> None:
    """A column fading in over a transparent background keeps its own color, not the background's."""
    column = (10, 120, 200, 255)
    background = (255, 255, 255, 0)

    def render_frame(reveal_up_to: int) -> Image.Image:
        frame = Image.new("RGBA", (4, 4), background)
        if reveal_up_to:
            frame.paste(column, (0, 0, 2, 4))
        return frame

    frames = animate_frames(render_frame, 2, None, 100, 100, loop=True, fade_in_duration=40, fade_in_steps=1)
    assert frames is not None
    mid_fade = frames[1]
    red, green, blue, alpha = mid_fade.getpixel((0, 0))
    assert 0 < alpha < 255
    assert abs(red - column[0]) <= 2
    assert abs(green - column[1]) <= 2
    assert abs(blue - column[2]) <= 2
    # The untouched half stays exactly the transparent background.
    assert mid_fade.getpixel((3, 3)) == background


@pytest.mark.parametrize("fade_in_duration", [0, 300])
def test_animate_frames_with_no_columns(fade_in_duration: int, tmp_path: object) -> None:
    """Zero columns returns an empty frame list, and refuses clearly to write an empty file."""

    def render_frame(_: int) -> Image.Image:
        raise AssertionError

    assert animate_frames(render_frame, 0, None, 100, 100, loop=True, fade_in_duration=fade_in_duration) == []
    with pytest.raises(ValueError, match="no columns"):
        animate_frames(render_frame, 0, str(tmp_path / "x.gif"), 100, 100, loop=True, fade_in_duration=fade_in_duration)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fade_in_duration": -1},
        {"fade_in_duration": _FADE_DURATION, "fade_in_steps": 0},
        {"fade_in_steps": 0},
        {"fade_in_duration": 50.0},
        {"fade_in_duration": True},
        {"fade_in_duration": _FADE_DURATION, "fade_in_steps": 2.0},
    ],
)
def test_animate_rejects_invalid_fade_options(kwargs: dict, sequential_model: nn.Module) -> None:
    """A negative, zero-step, or non-integer fade option should raise, not silently misbehave."""
    with pytest.raises(ValueError, match="fade_in"):
        animate(sequential_model, (1, 3, 8, 8), style="flow", **kwargs)


class _UntraceableModel(nn.Module):
    """A model whose forward pass fails, to prove an option was rejected before any trace."""

    def forward(self, _x: torch.Tensor) -> torch.Tensor:
        error_msg = "the model was traced before its animation options were checked"
        raise AssertionError(error_msg)


@pytest.mark.parametrize("style", _STYLES)
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"to_file": "reveal.jpg"}, "Unsupported animation output format"),
        ({"fade_in_duration": -1}, "fade_in_duration"),
        ({"fade_in_steps": 0}, "fade_in_steps"),
    ],
)
def test_bad_animation_options_fail_before_tracing(style: str, kwargs: dict, match: str) -> None:
    """A bad destination or fade option fails fast, without tracing the model first."""
    with pytest.raises(ValueError, match=match):
        animate(_UntraceableModel(), (1, 3, 8, 8), style=style, **kwargs)


@pytest.mark.parametrize("style", _STYLES)
def test_returned_frames_carry_their_durations(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """Each returned frame stores its delay, so saving them with no `duration` keeps the fade timing."""
    frames = animate(
        sequential_model,
        (1, 3, 8, 8),
        style=style,
        frame_duration=200,
        final_hold_duration=700,
        fade_in_duration=_FADE_DURATION,
        fade_in_steps=_FADE_STEPS,
    )
    out_path = tmp_path / "resaved.gif"
    animate(
        sequential_model,
        (1, 3, 8, 8),
        style=style,
        to_file=str(out_path),
        frame_duration=200,
        final_hold_duration=700,
        fade_in_duration=_FADE_DURATION,
        fade_in_steps=_FADE_STEPS,
    )
    expected = _saved_durations(out_path)

    assert [frame.info["duration"] for frame in frames] == expected
    frames[0].save(out_path, save_all=True, append_images=frames[1:])
    assert _saved_durations(out_path) == expected


@pytest.mark.parametrize("style", _STYLES)
def test_webp_output_is_lossless(style: str, sequential_model: nn.Module, tmp_path: object) -> None:
    """WebP is written lossless, so every visible pixel of every frame survives the file exactly.

    Pillow's default lossy WebP would smear text, outlines and flat fills.
    """
    kwargs = {"background_fill": (255, 255, 255, 0), "fade_in_duration": _FADE_DURATION, "fade_in_steps": _FADE_STEPS}
    frames = animate(sequential_model, (1, 3, 8, 8), style=style, **kwargs)
    out_path = tmp_path / "reveal.webp"
    animate(sequential_model, (1, 3, 8, 8), style=style, to_file=str(out_path), **kwargs)

    with Image.open(out_path) as saved:
        assert saved.n_frames == len(frames)
        for index, frame in enumerate(frames):
            saved.seek(index)
            # A fully transparent pixel's color is invisible, and lossless WebP may drop it.
            assert _visible_pixels(saved) == _visible_pixels(frame)


@pytest.mark.parametrize("style", _STYLES)
@pytest.mark.parametrize(("filename", "image_format"), [("reveal.png", "PNG"), ("reveal.webp", "WEBP")])
def test_to_file_writes_animation_that_keeps_alpha(
    style: str,
    filename: str,
    image_format: str,
    sequential_model: nn.Module,
    tmp_path: object,
) -> None:
    """`.png` (APNG) and `.webp` keep every frame, exact timing, and the alpha GIF would flatten."""
    out_path = tmp_path / filename
    plain = animate(sequential_model, (1, 3, 8, 8), style=style)
    result = animate(
        sequential_model,
        (1, 3, 8, 8),
        style=style,
        to_file=str(out_path),
        background_fill=(255, 255, 255, 0),
        frame_duration=200,
        final_hold_duration=700,
    )

    assert result is None
    with Image.open(out_path) as saved:
        assert saved.format == image_format
        assert saved.mode == "RGBA"
        assert saved.n_frames == len(plain)
        assert saved.info.get("loop") == 0
        # GIF would flatten this to an opaque near-white; both keep the background transparent.
        assert saved.convert("RGBA").getpixel((0, 0))[3] == 0
    assert _saved_durations(out_path) == [200] * (len(plain) - 1) + [700]


@pytest.mark.parametrize("filename", ["reveal.mp4", "reveal.jpg", "reveal.gif.bak", "reveal"])
def test_to_file_rejects_formats_that_cannot_animate(
    filename: str,
    sequential_model: nn.Module,
    tmp_path: object,
) -> None:
    """A static-only destination should raise, not silently write a single frame."""
    with pytest.raises(ValueError, match="Unsupported animation output format"):
        animate(sequential_model, (1, 3, 8, 8), style="flow", to_file=str(tmp_path / filename))
