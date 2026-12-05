"""Shared animation-assembly orchestration for every style's `*_view_animate()` entry point.

The reveal-by-column animation loop is style-agnostic: call a per-style "render one frame at this
reveal cutoff" callback once per column, collect frames, then either return them or save them as
an animation (a GIF, an animated PNG, or an animated WebP). All layout-specific knowledge (what a "reveal cutoff"
filters, how a column count is obtained) stays inside each style module's own frame callback -
this module knows nothing about Box/Circle/ColumnLayout/etc.
"""

# Copyright (C) 2024 VisualTorch Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from functools import reduce
from pathlib import Path

from PIL import Image, ImageChops

# Browsers (Chrome, Firefox, Safari) replace any animation frame delay of 10ms or less with a
# 100ms fallback, so a fade step shorter than this would play ~10x slower than asked. Fades that
# would need shorter steps use fewer of them instead.
_MIN_FADE_STEP_MS = 20

# A GIF stores frame delays in whole centiseconds (Pillow truncates the rest), so GIF fade steps
# are computed in this unit to keep their sum equal to `fade_in_duration`.
_GIF_DELAY_UNIT_MS = 10

# Maps a pixel-difference channel to a hard 0/255 "changed" mask.
_CHANGED_MASK_LUT = [0] + [255] * 255

# Extensions Pillow can actually animate, mapped to the format to save as. A static-only target
# (`.jpg`, `.bmp`, ...) would otherwise write just the first frame and look like a successful run.
_ANIMATION_FORMATS = {
    ".gif": "GIF",
    ".png": "PNG",  # With save_all set, Pillow writes an APNG - an animated PNG.
    ".apng": "PNG",
    ".webp": "WEBP",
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
            for a GIF, `.png`/`.apng` for an animated PNG (APNG), or `.webp` for an animated WebP.
            APNG keeps full 24-bit color and per-pixel alpha, where GIF quantizes to 256 colors per
            frame and flattens translucency, so it is the better target for a translucent
            `background_fill` or a smooth fade. Any unsupported extension raises ValueError. If
            None, no file is written and the list of frames is returned instead.
        frame_duration: Per-frame display duration in milliseconds, for every frame except the
            last.
        final_hold_duration: Display duration in milliseconds for the last (fully revealed) frame,
            so the completed diagram holds on screen before the animation loops.
        loop: Whether the animation should loop forever (`loop=0` to PIL) or play once (`loop=1`).
        fade_in_duration: Milliseconds spent fading each newly revealed column in, split evenly
            across `fade_in_steps` interpolated frames. 0 (the default) reveals every column
            instantly, with no interpolated frames. The first column is always drawn immediately:
            there is no earlier frame to fade it in from.
        fade_in_steps: How many interpolated frames make up one fade (at least 1). Each one is
            displayed for about `fade_in_duration / fade_in_steps` milliseconds. Steps never get
            shorter than 20ms, since browsers slow shorter frame delays down to 100ms: a fade too
            short for that uses fewer steps (and one 20ms step at the very least).

    Returns:
        list[Image.Image] | None: The rendered frames if `to_file` is None, else None.
    """
    if fade_in_duration < 0:
        error_msg = f"fade_in_duration must be >= 0 (0 disables the fade), got {fade_in_duration}."
        raise ValueError(error_msg)
    if fade_in_steps < 1:
        error_msg = f"fade_in_steps must be at least 1, got {fade_in_steps}."
        raise ValueError(error_msg)
    # Validated before rendering anything, so a bad destination fails fast instead of after a
    # full trace of the model.
    image_format = _animation_format(to_file) if to_file is not None else None
    if n_columns < 1:
        if to_file is None:
            return []
        error_msg = f"Nothing to animate into {to_file!r}: the traced model has no columns to reveal."
        raise ValueError(error_msg)

    frames = [render_frame(reveal_up_to) for reveal_up_to in range(n_columns)]
    durations = [frame_duration] * (n_columns - 1) + [final_hold_duration]

    if fade_in_duration:
        delay_unit_ms = _GIF_DELAY_UNIT_MS if image_format == "GIF" else 1
        step_durations = _fade_step_durations(fade_in_duration, fade_in_steps, delay_unit_ms)
        frames, durations = _with_fade_in(frames, durations, step_durations)

    if to_file is not None:
        save_options: dict[str, object] = {}
        # APNG's num_plays and WebP's loop count both count total plays, so 1 plays once. A GIF's
        # NETSCAPE loop count instead counts *repeats* (browsers would play loop=1 twice), so a
        # play-once GIF must leave that extension out entirely.
        if loop:
            save_options["loop"] = 0
        elif image_format != "GIF":
            save_options["loop"] = 1
        frames[0].save(
            to_file,
            format=image_format,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            **save_options,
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
        "can animate. Use .gif, .png/.apng for an animated PNG that keeps full color and alpha, or .webp."
    )
    raise ValueError(error_msg)


def _fade_step_durations(fade_in_duration: int, fade_in_steps: int, delay_unit_ms: int) -> list[int]:
    """Split one fade into per-step delays that a browser plays at their stated speed.

    The step count is lowered until each step lasts at least `_MIN_FADE_STEP_MS`. The delays are
    whole multiples of `delay_unit_ms` (a GIF's centisecond) whose sum stays as close to
    `fade_in_duration` as that unit allows, with the remainder spread across the steps instead of
    being truncated away from each one.
    """
    steps = max(1, min(fade_in_steps, fade_in_duration // _MIN_FADE_STEP_MS))
    min_units = -(-_MIN_FADE_STEP_MS // delay_unit_ms)
    total_units = max(round(fade_in_duration / delay_unit_ms), steps * min_units)
    return [(total_units * (step + 1) // steps - total_units * step // steps) * delay_unit_ms for step in range(steps)]


def _with_fade_in(
    frames: list[Image.Image],
    durations: list[int],
    step_durations: list[int],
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
    if len(frames) < 2:
        return frames, durations

    fade_in_steps = len(step_durations)
    blended_frames = [frames[0]]
    blended_durations = [durations[0]]

    for previous, current, duration in zip(frames[:-1], frames[1:], durations[1:], strict=True):
        for step, step_duration in enumerate(step_durations, start=1):
            blended_frames.append(_cross_fade(previous, current, step / (fade_in_steps + 1)))
            blended_durations.append(step_duration)
        blended_frames.append(current)
        blended_durations.append(duration)

    return blended_frames, blended_durations


def _cross_fade(previous: Image.Image, current: Image.Image, alpha: float) -> Image.Image:
    """Interpolate `alpha` of the way from `previous` to `current`, with correct transparency.

    `Image.blend` mixes RGBA channels straight, so the color hidden under a fully transparent
    background pixel (often white) would bleed into a column fading in over it as a pale halo.
    RGBA frames are therefore blended premultiplied ("RGBa"), where a transparent pixel carries no
    color at all. Only pixels that differ between the two frames take the blend, so everything
    already revealed stays byte-for-byte identical despite premultiplication rounding.
    """
    if previous.mode != "RGBA":
        return Image.blend(previous, current, alpha)

    changed = reduce(ImageChops.lighter, ImageChops.difference(previous, current).split()).point(_CHANGED_MASK_LUT)
    blended = Image.blend(previous.convert("RGBa"), current.convert("RGBa"), alpha).convert("RGBA")
    return Image.composite(blended, previous, changed)
