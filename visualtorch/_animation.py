"""Shared animation-assembly orchestration for every style's `*_view_animate()` entry point.

The reveal-by-column animation loop is style-agnostic: call a per-style "render one frame at this
reveal cutoff" callback once per column, collect frames, then either return them or save them as
an animation (a GIF, or an animated PNG). All layout-specific knowledge (what a "reveal cutoff"
filters, how a column count is obtained) stays inside each style module's own frame callback -
this module knows nothing about Box/Circle/ColumnLayout/etc.
"""

# Copyright (C) 2024 VisualTorch Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from pathlib import Path

from PIL import Image

# A GIF only stores frame delays in whole centiseconds, and Pillow promotes anything shorter than
# ~10ms to a 100ms fallback, so no fade step is ever allowed to get shorter than this.
_MIN_FADE_STEP_MS = 10

# Extensions Pillow can actually animate, mapped to the format to save as. A static-only target
# (`.jpg`, `.bmp`, ...) would otherwise write just the first frame and look like a successful run.
_ANIMATION_FORMATS = {
    ".gif": "GIF",
    ".png": "PNG",  # With save_all set, Pillow writes an APNG - an animated PNG.
    ".apng": "PNG",
}


def animate_frames(
    render_frame: Callable[[int], Image.Image],
    n_columns: int,
    to_file: str | None,
    frame_duration: int,
    final_hold_duration: int,
    loop: bool,
    fade_in_duration: int = 0,
    fade_in_steps: int = 5,
) -> list[Image.Image] | None:
    """Render one frame per reveal cutoff `0..n_columns-1`, then return or save the animation.

    Args:
        render_frame: Given `reveal_up_to` (a column index, inclusive), render and return that
            frame's full-canvas image. Called once per column, in increasing order.
        n_columns: Total number of (already-filtered) columns in the traced architecture - the
            resulting frame count, before any `fade_in_duration` interpolation adds frames.
        to_file: Path to write the animation to, with the format picked by its extension: `.gif`
            for a GIF, or `.png`/`.apng` for an animated PNG (APNG). APNG keeps full 24-bit color
            and per-pixel alpha, where GIF quantizes to 256 colors per frame and flattens
            translucency, so it is the better target for a translucent `background_fill` or a
            smooth fade. Any unsupported extension raises ValueError. If None, no file is written
            and the list of frames is returned instead.
        frame_duration: Per-frame display duration in milliseconds, for every frame except the
            last.
        final_hold_duration: Display duration in milliseconds for the last (fully revealed) frame,
            so the completed diagram holds on screen before the animation loops.
        loop: Whether the animation should loop forever (`loop=0` to PIL) or play once (`loop=1`).
        fade_in_duration: Milliseconds spent fading each newly revealed column in, split evenly
            across `fade_in_steps` interpolated frames. 0 (the default) reveals every column
            instantly, with no interpolated frames. The first column is always drawn immediately:
            there is no earlier frame to fade it in from.
        fade_in_steps: How many interpolated frames make up one fade. Each one is displayed for
            `fade_in_duration / fade_in_steps` milliseconds, floored at 10ms - the shortest delay
            a GIF can express.

    Returns:
        list[Image.Image] | None: The rendered frames if `to_file` is None, else None.
    """
    if fade_in_duration < 0:
        error_msg = f"fade_in_duration must be >= 0 (0 disables the fade), got {fade_in_duration}."
        raise ValueError(error_msg)
    if fade_in_duration and fade_in_steps < 1:
        error_msg = f"fade_in_steps must be at least 1 when fade_in_duration is set, got {fade_in_steps}."
        raise ValueError(error_msg)
    # Validated before rendering anything, so a bad destination fails fast instead of after a
    # full trace of the model.
    image_format = _animation_format(to_file) if to_file is not None else None

    frames = [render_frame(reveal_up_to) for reveal_up_to in range(n_columns)]
    durations = [frame_duration] * (n_columns - 1) + [final_hold_duration]

    if fade_in_duration:
        frames, durations = _with_fade_in(frames, durations, fade_in_steps, fade_in_duration // fade_in_steps)

    if to_file is not None:
        frames[0].save(
            to_file,
            format=image_format,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0 if loop else 1,
        )
        return None
    return frames


def _animation_format(to_file: str) -> str:
    """Map an animation output path to the Pillow format to write, rejecting static-only ones."""
    suffix = Path(to_file).suffix.lower()
    if suffix in _ANIMATION_FORMATS:
        return _ANIMATION_FORMATS[suffix]

    supported = ", ".join(sorted(_ANIMATION_FORMATS))
    described = f"{suffix!r} extension" if suffix else "no extension at all"
    error_msg = (
        f"Unsupported animation output format for {to_file!r}: it has {described}, but only {supported} "
        "can animate. Use .gif, or .png/.apng for an animated PNG that keeps full color and alpha."
    )
    raise ValueError(error_msg)


def _with_fade_in(
    frames: list[Image.Image],
    durations: list[int],
    fade_in_steps: int,
    fade_in_step_duration: int,
) -> tuple[list[Image.Image], list[int]]:
    """Cross-fade every transition, so a newly revealed column fades in instead of popping in.

    Blending two consecutive reveal frames fades in only what actually changed between them: an
    already-revealed pixel is drawn identically in both frames, so it comes out of the blend
    unchanged, while the newly revealed column (and any connector drawn towards it) travels from
    the background color to fully drawn. No per-style knowledge of what a frame contains is
    needed - the blend is a whole-canvas operation.

    Interpolated frames go *before* the frame they lead into, so a column still holds for its own
    `frame_duration` once it has finished fading in. `frames[0]` is kept as-is and never faded:
    there is no earlier frame to interpolate from.
    """
    step_duration = max(fade_in_step_duration, _MIN_FADE_STEP_MS)
    blended_frames = [frames[0]]
    blended_durations = [durations[0]]

    for previous, current, duration in zip(frames[:-1], frames[1:], durations[1:], strict=True):
        for step in range(1, fade_in_steps + 1):
            blended_frames.append(Image.blend(previous, current, step / (fade_in_steps + 1)))
            blended_durations.append(step_duration)
        blended_frames.append(current)
        blended_durations.append(duration)

    return blended_frames, blended_durations
