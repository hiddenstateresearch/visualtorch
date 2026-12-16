"""Regenerate the README's hero animated-reveal demo GIF.

Renders the same colorful sequential CNN used in the "Custom Color" docs example through
`visualtorch.animate(style="flow")`, at a wide spacing so the classic funnel taper from wide conv
layers down to the final classifier reads clearly. Every column cross-fades in rather than popping
in, using the Google brand fills with the library's default black outlines. Run this after any
change that affects how this specific example renders, then update the README's `<img>` src to the
new commit's SHA (matching the existing static banner's pinning convention).

Note: earlier versions of this script tried branching models (an Inception-style 4-branch block,
then a ResNet-style residual block) to showcase branch/merge reveal behavior, upscaled afterward
since their native renders were small. This colorful sequential model renders at a large enough
native resolution on its own (no branches to stack vertically eating into width) that no
upscaling step is needed at all - avoiding any upscale-filter tradeoffs entirely.

Usage: `python scripts/generate_animation_demo.py` from anywhere - writes directly to
`docs/source/_static/images/banners/readme-animated-demo.gif`.
"""

# Copyright (C) 2024 VisualTorch Contributors
# SPDX-License-Identifier: MIT

from collections import defaultdict
from pathlib import Path

import visualtorch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
BANNER_DIR = REPO_ROOT / "docs" / "source" / "_static" / "images" / "banners"

_FINAL_HOLD_DURATION_MS = 1500
# The pre-fade GIF held each column for 400ms. The fade is carved out of that window instead of
# being added to it - 240ms of cross-fade (6 frames at 40ms) plus a 160ms hold - so the hero keeps
# both its 6.7s runtime and its cadence, rather than running a third slower.
_FADE_IN_DURATION_MS = 240
_FADE_IN_STEPS = 6
_HOLD_DURATION_MS = 160


def main() -> None:
    """Render and save the README's hero animated demo GIF."""
    BANNER_DIR.mkdir(parents=True, exist_ok=True)

    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(64 * 28 * 28, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )
    input_shape = (1, 3, 224, 224)

    color_map: dict = defaultdict(dict)
    # Google brand fills. Outlines are left unset on purpose, so they keep the library default
    # (black) that every other render uses.
    color_map[visualtorch.Input]["fill"] = "#EA4335"  # red - I/O endpoint
    color_map[nn.Conv2d]["fill"] = "#4285F4"  # blue - compute
    color_map[nn.ReLU]["fill"] = "#34A853"  # green - activation
    color_map[nn.MaxPool2d]["fill"] = "#FBBC05"  # yellow - shape reduction
    color_map[nn.Flatten]["fill"] = "#FBBC05"  # yellow - shape reduction
    color_map[nn.Linear]["fill"] = "#EA4335"  # red - I/O endpoint

    gif_path = BANNER_DIR / "readme-animated-demo.gif"
    # Let animate() write the GIF, so the per-frame delays (fade steps included) come from the
    # renderer rather than being recomputed here and silently drifting out of sync.
    visualtorch.animate(
        model,
        input_shape,
        style="flow",
        to_file=str(gif_path),
        color_map=color_map,
        scale_xy=1,
        spacing=40,
        frame_duration=_HOLD_DURATION_MS,
        final_hold_duration=_FINAL_HOLD_DURATION_MS,
        fade_in_duration=_FADE_IN_DURATION_MS,
        fade_in_steps=_FADE_IN_STEPS,
        loop=True,
    )
    print(gif_path)


if __name__ == "__main__":
    main()
