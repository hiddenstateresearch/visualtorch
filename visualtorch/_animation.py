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
from dataclasses import dataclass
from functools import reduce
from pathlib import Path

from PIL import Image, ImageChops

# Browsers (Chrome, Firefox, Safari) replace any animation frame delay of 10ms or less with a
# 100ms fallback, so a fade step shorter than this would play ~10x slower than asked. Fades that
# would need shorter steps use fewer of them instead.
_MIN_FADE_STEP_MS = 20

# Maps a pixel-difference channel to a hard 0/255 "changed" mask.
_CHANGED_MASK_LUT = [0] + [255] * 255


@dataclass(frozen=True)
class _AnimationFormat:
    """How one animated container is written."""

    pillow_format: str
    # Granularity of the container's frame delays; Pillow truncates anything finer.
    delay_unit_ms: int
    # The `loop` value that plays the animation exactly once, or None to omit `loop` entirely.
    play_once_loop: int | None


# Extensions Pillow can actually animate. A static-only target (`.jpg`, `.bmp`, ...) would otherwise
# write just the first frame and look like a successful run.
_APNG = _AnimationFormat("PNG", delay_unit_ms=1, play_once_loop=1)  # APNG's num_plays counts plays.
_ANIMATION_FORMATS = {
    # A GIF stores whole centiseconds, and its NETSCAPE loop count counts *repeats* (browsers play
    # loop=1 twice), so a play-once GIF must leave that extension out.
    ".gif": _AnimationFormat("GIF", delay_unit_ms=10, play_once_loop=None),
    ".png": _APNG,  # With save_all set, Pillow writes an APNG - an animated PNG.
    ".apng": _APNG,
    ".webp": _AnimationFormat("WEBP", delay_unit_ms=1, play_once_loop=1),  # Counts plays, like APNG.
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
            frame's full-canvas RGBA image. Called once per column, in increasing order.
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
        loop: Whether the animation loops forever or plays once.
        fade_in_duration: Milliseconds spent fading each newly revealed column in, across up to
            `fade_in_steps` interpolated frames. 0 (the default) reveals every column instantly,
            with no interpolated frames. The first column is always drawn immediately: there is no
            earlier frame to fade it in from.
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
    output_format = _animation_format(to_file) if to_file is not None else None
    if n_columns < 1:
        if to_file is None:
            return []
        error_msg = f"Nothing to animate into {to_file!r}: the traced model has no columns to reveal."
        raise ValueError(error_msg)

    frames = [render_frame(reveal_up_to) for reveal_up_to in range(n_columns)]
    durations = [frame_duration] * (n_columns - 1) + [final_hold_duration]

    if fade_in_duration:
        delay_unit_ms = output_format.delay_unit_ms if output_format else 1
        step_durations = _fade_step_durations(fade_in_duration, fade_in_steps, delay_unit_ms)
        frames, durations = _with_fade_in(frames, durations, step_durations)

    if to_file is None or output_format is None:
        return frames
    loop_value = 0 if loop else output_format.play_once_loop
    frames[0].save(
        to_file,
        format=output_format.pillow_format,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        **({} if loop_value is None else {"loop": loop_value}),
    )
    return None


def _animation_format(to_file: str) -> _AnimationFormat:
    """Map an animation output path to the container to write, rejecting static-only ones."""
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

    The step count is lowered until each step lasts at least `_MIN_FADE_STEP_MS`, and a fade too
    short for even one such step gets exactly one. The delays are whole multiples of
    `delay_unit_ms` (a GIF's centisecond) whose sum stays as close to `fade_in_duration` as that
    unit allows, with the remainder spread across the steps instead of truncated from each one.
    """
    steps = min(fade_in_steps, fade_in_duration // _MIN_FADE_STEP_MS)
    if steps < 1:
        return [_MIN_FADE_STEP_MS]
    total_units = round(fade_in_duration / delay_unit_ms)
    return [(total_units * (step + 1) // steps - total_units * step // steps) * delay_unit_ms for step in range(steps)]


def _with_fade_in(
    frames: list[Image.Image],
    durations: list[int],
    step_durations: list[int],
) -> tuple[list[Image.Image], list[int]]:
    """Cross-fade every transition, so a newly revealed column fades in instead of popping in.

    Blending two consecutive reveal frames fades in only what actually changed between them: an
    already-revealed pixel is drawn identically in both frames, so it stays unchanged, while the
    newly revealed column (and any connector drawn towards it) travels from the background to
    fully drawn. No per-style knowledge of what a frame contains is needed.

    Interpolated frames go *before* the frame they lead into, so a column still holds for its own
    `frame_duration` once it has finished fading in. `frames[0]` is kept as-is and never faded:
    there is no earlier frame to interpolate from.
    """
    alphas = [step / (len(step_durations) + 1) for step in range(1, len(step_durations) + 1)]
    blended_frames = [frames[0]]
    blended_durations = [durations[0]]

    for previous, current, duration in zip(frames[:-1], frames[1:], durations[1:], strict=True):
        blended_frames += _cross_fades(previous, current, alphas)
        blended_durations += step_durations
        blended_frames.append(current)
        blended_durations.append(duration)

    return blended_frames, blended_durations


def _cross_fades(previous: Image.Image, current: Image.Image, alphas: list[float]) -> list[Image.Image]:
    """Interpolate each of `alphas` of the way from RGBA `previous` to `current`.

    `Image.blend` mixes RGBA channels straight, so the color hidden under a fully transparent
    background pixel (often white) would bleed into a column fading in over it as a pale halo.
    The frames are therefore blended premultiplied ("RGBa"), where a transparent pixel carries no
    color at all. Only the pixels that differ between the two frames are blended, inside their
    bounding box, so everything already revealed stays byte-for-byte identical and each step
    touches only the newly revealed region rather than the whole canvas.
    """
    changed = reduce(ImageChops.lighter, ImageChops.difference(previous, current).split()).point(_CHANGED_MASK_LUT)
    box = changed.getbbox()
    if box is None:
        return [previous.copy() for _ in alphas]

    mask = changed.crop(box)
    start, end = previous.crop(box).convert("RGBa"), current.crop(box).convert("RGBa")
    faded = []
    for alpha in alphas:
        frame = previous.copy()
        frame.paste(Image.blend(start, end, alpha).convert("RGBA"), box[:2], mask)
        faded.append(frame)
    return faded
