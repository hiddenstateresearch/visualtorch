"""Graph View module for pytorch model visualization."""

# Copyright (C) 2020 Paul Gavrikov
# Copyright (C) 2024 VisualTorch Contributors
# SPDX-License-Identifier: MIT

import warnings
from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from typing import Any

import aggdraw
import torch
from PIL import Image, ImageFont

from ._animation import animate_frames, check_animation_options
from ._legend import LegendPosition, place_legend, validate_legend_position
from .backend import extract_architecture
from .connectors import compute_skip_levels, draw_connector
from .utils.traced_layer import TracedLayer
from .utils.utils import (
    Box,
    Circle,
    ColorWheel,
    Ellipses,
    ImageDraw,
    InputDtype,
    InputShape,
    format_shape_label,
    linear_layout,
    resolve_palette,
)


def graph_view(
    model: torch.nn.Module,
    input_shape: InputShape,
    input_dtype: InputDtype | None = None,
    to_file: str | None = None,
    color_map: dict[Any, Any] | None = None,
    palette: str = "okabe_ito",
    node_size: int = 50,
    background_fill: str | tuple[int, ...] = "white",
    padding: int = 10,
    layer_spacing: int = 250,
    node_spacing: int = 10,
    type_ignore: list | None = None,
    outline_width: int = 1,
    connector_fill: str | tuple[int, ...] = "gray",
    connector_width: int = 1,
    ellipsize_after: int = 10,
    show_neurons: bool = True,
    opacity: int = 255,
    show_dimension: bool = False,
    font: ImageFont = None,
    font_color: str | tuple[int, ...] = "black",
    level_gap: int | None = None,
    show_input: bool = True,
    show_arrows: bool = False,
    legend: bool = False,
    legend_position: LegendPosition = "bottom-left",
) -> Image.Image:
    """Generates an architecture visualization for a given linear PyTorch model in a graph style.

    Deprecated:
        Since version 1.4.0. Use `visualtorch.render(model, input_shape, style="graph", ...)`
        instead - every parameter here is forwarded unchanged.
    """
    warnings.warn(
        "`graph_view` is deprecated and will be removed in a future release, use "
        '`visualtorch.render(model, input_shape, style="graph", ...)` instead.',
        DeprecationWarning,
        stacklevel=2,
    )
    return _graph_view(
        model,
        input_shape,
        input_dtype,
        to_file,
        color_map,
        palette,
        node_size,
        background_fill,
        padding,
        layer_spacing,
        node_spacing,
        type_ignore,
        outline_width,
        connector_fill,
        connector_width,
        ellipsize_after,
        show_neurons,
        opacity,
        show_dimension,
        font,
        font_color,
        level_gap,
        show_input,
        show_arrows,
        legend,
        legend_position,
    )


def _graph_view(
    model: torch.nn.Module,
    input_shape: InputShape,
    input_dtype: InputDtype | None = None,
    to_file: str | None = None,
    color_map: dict[Any, Any] | None = None,
    palette: str = "okabe_ito",
    node_size: int = 50,
    background_fill: str | tuple[int, ...] = "white",
    padding: int = 10,
    layer_spacing: int = 250,
    node_spacing: int = 10,
    type_ignore: list | None = None,
    outline_width: int = 1,
    connector_fill: str | tuple[int, ...] = "gray",
    connector_width: int = 1,
    ellipsize_after: int = 10,
    show_neurons: bool = True,
    opacity: int = 255,
    show_dimension: bool = False,
    font: ImageFont = None,
    font_color: str | tuple[int, ...] = "black",
    level_gap: int | None = None,
    show_input: bool = True,
    show_arrows: bool = False,
    legend: bool = False,
    legend_position: LegendPosition = "bottom-left",
) -> Image.Image:
    """The actual graph_view implementation.

    Called directly by render() to avoid triggering graph_view's own deprecation warning on
    every render() call.

    Args:
        model (torch.nn.Module): A PyTorch model that will be visualized.
        input_shape (tuple): The shape of the input tensor. For a model whose forward() takes
            multiple separate input tensors, pass a tuple of per-tensor shapes instead, one per
            positional argument in order, e.g. ((1, 3, 224, 224), (1, 10)).
        input_dtype (torch.dtype, optional): The dtype of the dummy input tensor(s) used to trace
            the model. Defaults to `None` for every input, giving a uniformly random float
            tensor. Needed for a model that starts with an integer/bool-input layer (e.g.
            `nn.Embedding`, which rejects a float index tensor): pass `torch.long`, or - for a
            model with multiple input tensors of different kinds - a tuple of per-tensor dtypes,
            e.g. `(torch.long, None)`.
        to_file (str, optional): Path to the file to write the created image to. If the image does not exist yet,
            it will be created, else overwritten. Image type is inferred from the file ending. Providing None
            will disable writing.
        color_map (dict, optional): Dict defining fill and outline for each layer by class type. Will fallback
            to default values for not specified classes.
        palette (str, optional): Named color palette used as the fallback for any layer type not
            given an explicit override via `color_map`. One of `"okabe_ito"` (default,
            colorblind-safe), `"tol_bright"`, `"tol_muted"`, `"tab10"`, `"grayscale"`, `"nord"`,
            `"dracula"`, `"gruvbox"`, `"solarized"`, `"material"`, `"catppuccin"`.
        node_size (int, optional): Size in pixels each node will have.
        background_fill (Any, optional): Color for the image background. Can be str or (R,G,B,A).
        padding (int, optional): Distance in pixels before the first and after the last layer.
        layer_spacing (int, optional): Spacing in pixels between two layers.
        node_spacing (int, optional): Spacing in pixels between nodes.
        type_ignore (list, optional): List of layer types in the torch model to ignore during drawing.
        outline_width (int, optional): Line width in pixels for the shape borders. Defaults to 1.
        connector_fill (Any, optional): Color for the connectors. Can be str or (R,G,B,A).
        connector_width (int, optional): Line-width of the connectors in pixels.
        ellipsize_after (int, optional): Maximum number of neurons per layer to draw. If a layer is exceeding this,
            the remaining neurons will be drawn as ellipses.
        show_neurons (bool, optional): If True a node for each neuron in supported layers is created (constrained by
            ellipsize_after), else each layer is represented by a node.
        opacity (int, optional): Transparency of the color (0 ~ 255).
        show_dimension (bool, optional): If True, print each layer's output shape below it.
        font (PIL.ImageFont, optional): Font used for the shape labels. If None, default font will be used.
        font_color (str or tuple, optional): Color for the font if used. Can be a string or a tuple (R, G, B, A).
        level_gap (int, optional): Vertical spacing in pixels between stacked skip-connection detour
            routes. If None, defaults to `node_size`.
        show_input (bool, optional): For a single-input model, whether to draw the synthetic
            "Input" node. Defaults to True. Set False to hide it - e.g. if you're overlaying your
            own custom input illustration instead. Has no effect on a multi-input model, where
            every input is always shown (omitting any of them would make it ambiguous which
            arrow belongs to which named input). Ignored (input always kept) when the input feeds
            more than one consumer, e.g. a residual shortcut, since dropping it would silently
            discard that edge.
        show_arrows (bool, optional): If True, draw a small arrowhead at each connector's
            downstream endpoint to indicate data-flow direction.
        legend (bool, optional): If True, append a layer-color legend using circular swatches.
        legend_position (str, optional): Where to place the legend when `legend=True`. One of
            "top-left", "top-right", "top-center", "bottom-left", "bottom-right", or
            "bottom-center". Defaults to "bottom-left", which preserves the original layout.

    Returns:
        Image.Image: Generated architecture image.
    """
    validate_legend_position(legend_position)

    setup = _prepare_render(
        model,
        input_shape,
        input_dtype,
        color_map,
        palette,
        node_size,
        padding,
        layer_spacing,
        node_spacing,
        type_ignore,
        outline_width,
        ellipsize_after,
        show_neurons,
        opacity,
        show_dimension,
        legend,
        font,
        level_gap,
        show_input,
        background_fill,
    )

    img = _draw_architecture_frame(
        setup,
        reveal_up_to=len(setup.layers) - 1,
        show_neurons=show_neurons,
        padding=padding,
        connector_fill=connector_fill,
        connector_width=connector_width,
        show_arrows=show_arrows,
        show_dimension=show_dimension,
        font_color=font_color,
        legend=legend,
        opacity=opacity,
        spacing=node_spacing,
        background_fill=background_fill,
        legend_position=legend_position,
    )

    if to_file is not None:
        img.save(to_file)

    return img


@dataclass
class _RenderSetup:
    """Everything computed once, up front, and reused by every frame (static or animated)."""

    layers: list[list[Any]]
    label_info: list[list[tuple[str, float, float]]]
    edges: list[tuple[str, str]]
    node_id_to_column: dict[str, int]
    id_to_node_list_map: dict[str, list]
    edge_to_level: dict[tuple[str, str], int]
    num_levels: int
    resolved_level_gap: int
    layer_types: list[type]
    color_map: dict
    font: ImageFont
    img_template: Image.Image


def _prepare_render(
    model: torch.nn.Module,
    input_shape: InputShape,
    input_dtype: InputDtype | None,
    color_map: dict[Any, Any] | None,
    palette: str,
    node_size: int,
    padding: int,
    layer_spacing: int,
    node_spacing: int,
    type_ignore: list | None,
    outline_width: int,
    ellipsize_after: int,
    show_neurons: bool,
    opacity: int,
    show_dimension: bool,
    legend: bool,
    font: ImageFont,
    level_gap: int | None,
    show_input: bool,
    background_fill: str | tuple[int, ...],
) -> _RenderSetup:
    """Trace the model and compute the full layout/canvas once - shared by every frame."""
    if type_ignore is None:
        type_ignore = []

    _color_map: dict = {}
    if color_map is not None:
        _color_map = defaultdict(dict, color_map)

    architecture = extract_architecture(model, input_shape, input_dtype)

    # Hiding is only honored when it's safe to: an input feeding more than one consumer (e.g. a
    # residual block's raw-input shortcut) must stay visible regardless of show_input, since
    # dropping it would silently discard that edge. Has no effect on a multi-input model (2+
    # nodes in the input column), which is always shown in full.
    input_column = architecture.columns[0]
    if len(input_column) == 1 and not show_input:
        input_node_id = input_column[0].node_id
        input_out_degree = int(architecture.adjacency[architecture.id_to_index[input_node_id]].sum())
        raw_columns = architecture.columns if input_out_degree > 1 else architecture.columns[1:]
    else:
        raw_columns = architecture.columns

    # Create architecture

    filtered_columns = [[layer for layer in column if type(layer.module) not in type_ignore] for column in raw_columns]
    filtered_columns = [column for column in filtered_columns if column]

    # Maps each node to its index within `filtered_columns` - NOT `architecture.id_to_column`,
    # which indexes the unfiltered columns and would be off whenever type_ignore/show_input drops
    # an entire column, shifting every later index. This mapping is what a reveal cutoff for
    # animation is checked against, so it must match `layers`/`label_info`'s own indexing exactly.
    node_id_to_column = {layer.node_id: col_idx for col_idx, column in enumerate(filtered_columns) for layer in column}

    current_x = padding  # + input_label_size[0] + text_padding

    layer_types: list[type] = []
    layers, layer_y, id_to_node_list_map, label_info = _create_architecture(
        filtered_columns,
        current_x,
        show_neurons,
        ellipsize_after,
        node_size,
        node_spacing,
        _color_map,
        opacity,
        layer_spacing,
        ColorWheel(colors=resolve_palette(palette)),
        outline_width,
        layer_types,
    )

    # An edge whose endpoint was just dropped above (a hidden input's own edges) can no longer
    # be drawn - filter those out rather than leaving a dangling id_to_node_list_map lookup.
    edges = [edge for edge in architecture.edges() if edge[0] in id_to_node_list_map and edge[1] in id_to_node_list_map]

    # Skip connections (edges spanning more than one column) need to be routed above the
    # diagram, or they'd draw collinear with - and hidden under - the ordinary adjacent-column
    # edges beneath them. Compute this before img_height so the canvas can reserve the room.
    edge_to_level, num_levels = compute_skip_levels(
        edges,
        architecture.id_to_column,
        lambda start_id, end_id: _edge_draws_visible_content(id_to_node_list_map, start_id, end_id),
        lambda node_id: _union_bbox(id_to_node_list_map.get(node_id, [])),
    )
    resolved_level_gap = level_gap if level_gap is not None else node_size
    top_margin_for_skips = num_levels * resolved_level_gap

    if font is None and (show_dimension or legend):
        font = ImageFont.load_default()

    # Reserve a fixed-height strip below each layer's own content for its shape label,
    # measured up front so labels never clip the bottom of the canvas.
    label_row_height = 0
    if show_dimension:
        label_row_height = font.getbbox("Ag")[3] + 5

    # Generate image

    img_width: float = len(layers) * node_size + (len(layers) - 1) * layer_spacing + 2 * padding
    img_height = max(*layer_y) + 2 * padding + label_row_height + top_margin_for_skips

    if show_dimension:
        label_info, img_width = _fit_dimension_labels(layers, label_info, font, img_width)

    img_template = Image.new(
        "RGBA",
        (ceil(img_width), ceil(img_height)),
        background_fill,
    )

    # y correction (centering) - content is centered within the band below the reserved
    # top strip, so existing (no-skip) layouts are unaffected when top_margin_for_skips == 0.
    for i, layer in enumerate(layers):
        y_off = top_margin_for_skips + (img_template.height - label_row_height - top_margin_for_skips - layer_y[i]) / 2
        node: Any
        for node in layer:
            node.y1 += y_off
            node.y2 += y_off
        label_info[i] = [(label, center_x, y + y_off) for label, center_x, y in label_info[i]]

    return _RenderSetup(
        layers=layers,
        label_info=label_info,
        edges=edges,
        node_id_to_column=node_id_to_column,
        id_to_node_list_map=id_to_node_list_map,
        edge_to_level=edge_to_level,
        num_levels=num_levels,
        resolved_level_gap=resolved_level_gap,
        layer_types=layer_types,
        color_map=_color_map,
        font=font,
        img_template=img_template,
    )


def _draw_architecture_frame(
    setup: _RenderSetup,
    reveal_up_to: int,
    show_neurons: bool,
    padding: int,
    connector_fill: str | tuple[int, ...],
    connector_width: int,
    show_arrows: bool,
    show_dimension: bool,
    font_color: str | tuple[int, ...],
    legend: bool,
    opacity: int,
    spacing: int,
    background_fill: str | tuple[int, ...],
    legend_position: LegendPosition,
) -> Image.Image:
    """Draw a single frame: everything in columns `0..reveal_up_to`, on a copy of the shared canvas.

    The static render calls this once with `reveal_up_to` set to the last column - an animated
    render calls it once per column, each time with one more column revealed than the last.
    """
    img = setup.img_template.copy()
    draw = aggdraw.Draw(img)

    visible_layers = setup.layers[: reveal_up_to + 1]
    visible_edges = [
        (start_id, end_id)
        for start_id, end_id in setup.edges
        if setup.node_id_to_column[start_id] <= reveal_up_to and setup.node_id_to_column[end_id] <= reveal_up_to
    ]

    _draw_connectors(
        draw,
        visible_edges,
        setup.id_to_node_list_map,
        setup.edge_to_level,
        setup.num_levels,
        show_neurons,
        padding,
        setup.resolved_level_gap,
        connector_fill,
        connector_width,
        show_arrows,
    )

    for layer in visible_layers:
        for node in layer:
            node.draw(draw)

    draw.flush()

    if show_dimension:
        img = _draw_dimension_labels(img, setup.label_info[: reveal_up_to + 1], setup.font, font_color)

    if legend:
        img = _draw_legend(
            img,
            setup.layer_types,
            setup.color_map,
            setup.font,
            font_color,
            opacity,
            spacing,
            padding,
            background_fill,
            legend_position,
        )

    return img


def _graph_view_animate(
    model: torch.nn.Module,
    input_shape: InputShape,
    input_dtype: InputDtype | None = None,
    to_file: str | None = None,
    color_map: dict[Any, Any] | None = None,
    palette: str = "okabe_ito",
    node_size: int = 50,
    background_fill: str | tuple[int, ...] = "white",
    padding: int = 10,
    layer_spacing: int = 250,
    node_spacing: int = 10,
    type_ignore: list | None = None,
    outline_width: int = 1,
    connector_fill: str | tuple[int, ...] = "gray",
    connector_width: int = 1,
    ellipsize_after: int = 10,
    show_neurons: bool = True,
    opacity: int = 255,
    show_dimension: bool = False,
    font: ImageFont = None,
    font_color: str | tuple[int, ...] = "black",
    level_gap: int | None = None,
    show_input: bool = True,
    show_arrows: bool = False,
    legend: bool = False,
    legend_position: LegendPosition = "bottom-left",
    frame_duration: int = 600,
    final_hold_duration: int = 1500,
    loop: bool = True,
    fade_in_duration: int = 0,
    fade_in_steps: int = 5,
) -> list[Image.Image] | None:
    """Generate an animation revealing a graph-style visualization one column at a time.

    Every parameter matches `graph_view()` exactly (same behavior, same defaults), plus the 5
    animation-only parameters at the end - see `to_file`/the return value note below for the one
    behavioral difference.

    Args:
        model (torch.nn.Module): A PyTorch model that will be visualized.
        input_shape (tuple): The shape of the input tensor. For a model whose forward() takes
            multiple separate input tensors, pass a tuple of per-tensor shapes instead, one per
            positional argument in order, e.g. ((1, 3, 224, 224), (1, 10)).
        input_dtype (torch.dtype, optional): The dtype of the dummy input tensor(s) used to trace
            the model. Defaults to `None` for every input, giving a uniformly random float
            tensor. Needed for a model that starts with an integer/bool-input layer (e.g.
            `nn.Embedding`, which rejects a float index tensor): pass `torch.long`, or - for a
            model with multiple input tensors of different kinds - a tuple of per-tensor dtypes,
            e.g. `(torch.long, None)`.
        to_file (str, optional): Path to write the animation to. The format comes from the
            extension: `.gif` for a GIF, `.png`/`.apng` for an animated PNG, which keeps full
            color and alpha where GIF quantizes to 256 colors and flattens translucency, or
            `.webp` for an animated WebP. Any other extension raises ValueError. Unlike
            `graph_view()`, providing None returns the frame list instead of writing a file.
        color_map (dict, optional): Dict defining fill and outline for each layer by class type. Will fallback
            to default values for not specified classes.
        palette (str, optional): Named color palette used as the fallback for any layer type not
            given an explicit override via `color_map`. One of `"okabe_ito"` (default,
            colorblind-safe), `"tol_bright"`, `"tol_muted"`, `"tab10"`, `"grayscale"`, `"nord"`,
            `"dracula"`, `"gruvbox"`, `"solarized"`, `"material"`, `"catppuccin"`.
        node_size (int, optional): Size in pixels each node will have.
        background_fill (Any, optional): Color for the image background. Can be str or (R,G,B,A).
        padding (int, optional): Distance in pixels before the first and after the last layer.
        layer_spacing (int, optional): Spacing in pixels between two layers.
        node_spacing (int, optional): Spacing in pixels between nodes.
        type_ignore (list, optional): List of layer types in the torch model to ignore during drawing.
        outline_width (int, optional): Line width in pixels for the shape borders. Defaults to 1.
        connector_fill (Any, optional): Color for the connectors. Can be str or (R,G,B,A).
        connector_width (int, optional): Line-width of the connectors in pixels.
        ellipsize_after (int, optional): Maximum number of neurons per layer to draw. If a layer is exceeding this,
            the remaining neurons will be drawn as ellipses.
        show_neurons (bool, optional): If True a node for each neuron in supported layers is created (constrained by
            ellipsize_after), else each layer is represented by a node.
        opacity (int, optional): Transparency of the color (0 ~ 255).
        show_dimension (bool, optional): If True, print each layer's output shape below it.
        font (PIL.ImageFont, optional): Font used for the shape labels. If None, default font will be used.
        font_color (str or tuple, optional): Color for the font if used. Can be a string or a tuple (R, G, B, A).
        level_gap (int, optional): Vertical spacing in pixels between stacked skip-connection detour
            routes. If None, defaults to `node_size`.
        show_input (bool, optional): For a single-input model, whether to draw the synthetic
            "Input" node. Defaults to True. Set False to hide it - e.g. if you're overlaying your
            own custom input illustration instead. Has no effect on a multi-input model, where
            every input is always shown (omitting any of them would make it ambiguous which
            arrow belongs to which named input). Ignored (input always kept) when the input feeds
            more than one consumer, e.g. a residual shortcut, since dropping it would silently
            discard that edge.
        show_arrows (bool, optional): If True, draw a small arrowhead at each connector's
            downstream endpoint to indicate data-flow direction.
        legend (bool, optional): If True, append a fixed layer-color legend using circular swatches.
        legend_position (str, optional): Where to place the legend when `legend=True`. One of
            "top-left", "top-right", "top-center", "bottom-left", "bottom-right", or
            "bottom-center". Defaults to "bottom-left", which preserves the original layout.
        frame_duration (int, optional): Milliseconds each intermediate frame is displayed.
        final_hold_duration (int, optional): Milliseconds the final, fully-revealed frame is
            displayed before the animation loops - gives a viewer time to actually see the complete
            diagram rather than immediately looping.
        loop (bool, optional): If True, the animation loops forever. If False, it plays once.
        fade_in_duration (int, optional): Milliseconds spent fading each newly revealed column
            in, split across `fade_in_steps` interpolated frames. Defaults to 0 - every column
            appears instantly, with no interpolated frames.
        fade_in_steps (int, optional): How many interpolated frames make up one fade. Defaults to
            5, and must be at least 1. A fade too short for 20ms steps uses fewer; see `animate()`.

    Note:
        GIF output does not support full alpha transparency - a translucent `background_fill` is
        flattened by the GIF format itself, unlike the static `*_view()` functions' PNG output.
        Write to `.png` instead for an animated PNG that keeps the alpha.

    Returns:
        list[Image.Image] | None: The rendered frames (one per column in reveal order, plus any
        fade frames, each with its display time in `frame.info["duration"]`) if `to_file` is None.
        If `to_file` is given, the animation is written to that path and `None` is returned
        instead - unlike every static `*_view()`, which always returns the
        image even when also writing to a file.
    """
    check_animation_options(to_file, fade_in_duration, fade_in_steps)
    validate_legend_position(legend_position)

    setup = _prepare_render(
        model,
        input_shape,
        input_dtype,
        color_map,
        palette,
        node_size,
        padding,
        layer_spacing,
        node_spacing,
        type_ignore,
        outline_width,
        ellipsize_after,
        show_neurons,
        opacity,
        show_dimension,
        legend,
        font,
        level_gap,
        show_input,
        background_fill,
    )

    def render_frame(reveal_up_to: int) -> Image.Image:
        return _draw_architecture_frame(
            setup,
            reveal_up_to,
            show_neurons,
            padding,
            connector_fill,
            connector_width,
            show_arrows,
            show_dimension,
            font_color,
            legend,
            opacity,
            node_spacing,
            background_fill,
            legend_position,
        )

    return animate_frames(
        render_frame,
        n_columns=len(setup.layers),
        to_file=to_file,
        frame_duration=frame_duration,
        final_hold_duration=final_hold_duration,
        loop=loop,
        fade_in_duration=fade_in_duration,
        fade_in_steps=fade_in_steps,
    )


def _edge_draws_visible_content(id_to_node_list_map: dict[str, list], start_id: str, end_id: str) -> bool:
    """Whether this edge has at least one non-Ellipses node pair, i.e. would draw something."""
    return any(
        not isinstance(start_node, Ellipses) and not isinstance(end_node, Ellipses)
        for start_node in id_to_node_list_map[start_id]
        for end_node in id_to_node_list_map[end_id]
    )


def _union_bbox(nodes: list[Circle | Box | Ellipses]) -> tuple[float, float, float, float] | None:
    """The union bounding box over a list of shapes, or None if the list is empty.

    Includes Ellipses nodes (unlike `_edge_draws_visible_content`) - an ellipsis marker still
    occupies screen space a connector line could cross, so it's a real obstacle for collision
    purposes even though it wouldn't itself be a meaningful connector endpoint.
    """
    if not nodes:
        return None
    return (
        min(node.x1 for node in nodes),
        min(node.y1 for node in nodes),
        max(node.x2 for node in nodes),
        max(node.y2 for node in nodes),
    )


def _draw_connectors(
    draw: aggdraw.Draw,
    edges: list[tuple[str, str]],
    id_to_node_list_map: dict[str, list],
    edge_to_level: dict[tuple[str, str], int],
    num_levels: int,
    show_neurons: bool,
    padding: int,
    resolved_level_gap: int,
    connector_fill: str | tuple[int, ...],
    connector_width: int,
    show_arrows: bool,
) -> None:
    """Draw every connector, routing skip-connection edges above the diagram."""
    for start_id, end_id in edges:
        start_layer_list = id_to_node_list_map[start_id]
        end_layer_list = id_to_node_list_map[end_id]

        level = edge_to_level.get((start_id, end_id))
        detour_y = None if level is None else padding + (num_levels - 1 - level) * resolved_level_gap

        if level is not None and show_neurons:
            # A skip edge under show_neurons=True would otherwise fan out to a dense
            # neuron-to-neuron mesh; collapse it to one representative box-to-box-style
            # connector instead, or it renders as a solid overlapping band.
            start_candidates = [node for node in start_layer_list if not isinstance(node, Ellipses)]
            end_candidates = [node for node in end_layer_list if not isinstance(node, Ellipses)]
            if start_candidates and end_candidates:
                draw_connector(
                    draw,
                    start_candidates[0].x2,
                    (min(node.y1 for node in start_candidates) + max(node.y2 for node in start_candidates)) / 2,
                    end_candidates[0].x1,
                    (min(node.y1 for node in end_candidates) + max(node.y2 for node in end_candidates)) / 2,
                    color=connector_fill,
                    width=connector_width,
                    detour_y=detour_y,
                    show_arrows=show_arrows,
                )
            continue

        for start_node in start_layer_list:
            for end_node in end_layer_list:
                if not isinstance(start_node, Ellipses) and not isinstance(end_node, Ellipses):
                    draw_connector(
                        draw,
                        start_node.x2,
                        start_node.y1 + (start_node.y2 - start_node.y1) / 2,
                        end_node.x1,
                        end_node.y1 + (end_node.y2 - end_node.y1) / 2,
                        color=connector_fill,
                        width=connector_width,
                        detour_y=detour_y,
                        show_arrows=show_arrows,
                    )


def _fit_dimension_labels(
    layers: list[list[Any]],
    label_info: list[list[tuple[str, float, float]]],
    font: ImageFont,
    img_width: float,
) -> tuple[list[list[tuple[str, float, float]]], float]:
    """Extend the canvas and shift nodes so the outermost labels never clip an edge.

    Extend the canvas and shift nodes right if the outermost labels are wider than their
    column, so they never clip past the left or right edge of the canvas.

    Returns:
        tuple: The updated `label_info` and `img_width`.
    """
    extra_left = 0.0
    extra_right = 0.0
    for column_labels in label_info:
        for label, center_x, _y in column_labels:
            label_width = font.getbbox(label)[2]
            extra_left = max(extra_left, label_width / 2 - center_x)
            extra_right = max(extra_right, center_x + label_width / 2 - img_width)

    if extra_left > 0:
        for layer in layers:
            for node in layer:
                node.x1 += extra_left
                node.x2 += extra_left
        label_info = [
            [(label, center_x + extra_left, y) for label, center_x, y in column_labels] for column_labels in label_info
        ]
        img_width += extra_left

    return label_info, img_width + max(extra_right, 0.0)


def _draw_dimension_labels(
    img: Image.Image,
    label_info: list[list[tuple[str, float, float]]],
    font: ImageFont,
    font_color: str | tuple[int, ...],
) -> Image.Image:
    """Draw each layer's output shape centered beneath its own block of nodes."""
    text_img = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_text = ImageDraw.Draw(text_img)

    for column_labels in label_info:
        for label, center_x, y_bottom in column_labels:
            text_width = font.getbbox(label)[2]
            draw_text.text((center_x - text_width / 2, y_bottom + 2), label, font=font, fill=font_color)

    return Image.alpha_composite(img, text_img)


def _draw_legend(
    img: Image.Image,
    layer_types: list[type],
    color_map: dict,
    font: ImageFont,
    font_color: str | tuple[int, ...],
    opacity: int,
    spacing: int,
    padding: int,
    background_fill: str | tuple[int, ...],
    legend_position: LegendPosition,
) -> Image.Image:
    """Append a color legend whose swatches match graph nodes."""
    text_height = font.getbbox("Ag")[3]
    swatch_size = text_height
    patches = []

    for layer_type in layer_types:
        label = layer_type.__name__
        text_width = font.getbbox(label)[2]
        patch_size = (swatch_size + spacing + text_width, swatch_size)
        patch = Image.new("RGBA", patch_size, background_fill)
        text_layer = Image.new("RGBA", patch_size, (0, 0, 0, 0))
        shape_draw = aggdraw.Draw(patch)
        text_draw = ImageDraw.Draw(text_layer)

        swatch = Circle()
        swatch.x2 = swatch_size
        swatch.y2 = swatch_size
        swatch.set_fill(color_map[layer_type]["fill"], opacity)
        swatch.outline = color_map[layer_type]["outline"]
        swatch.draw(shape_draw)

        text_y = (patch_size[1] - text_height) / 2
        text_draw.text((swatch_size + spacing, text_y), label, font=font, fill=font_color)

        shape_draw.flush()
        patch.paste(text_layer, mask=text_layer)
        patches.append(patch)

    legend_image = linear_layout(
        patches,
        max_width=img.width,
        max_height=img.height,
        padding=padding,
        spacing=spacing,
        background_fill=background_fill,
        horizontal=True,
    )
    return place_legend(img, legend_image, legend_position, background_fill)


def _retrieve_isbox_units(layer: TracedLayer, show_neurons: bool) -> tuple[bool, int]:
    """Return the number of units and the flag whether to visualize using a box or not.

    Units are derived generically from the layer's already-known output shape (dropping the
    batch dim) rather than from private autograd attributes tied to a hardcoded op list:
    a 1D output (e.g. Linear) uses its only dim as the unit count, a 3D output (e.g. Conv,
    channels-first) uses the channel dim, and anything else (e.g. an RNN's (seq, hidden))
    falls back to its last dim.
    """
    is_box = True
    units = 1
    if show_neurons:
        dims = layer.output_shape[1:]
        if len(dims) in (1, 3):
            is_box = False
            units = dims[0]
        elif len(dims) >= 2:
            is_box = False
            units = dims[-1]
    return is_box, units


def _create_architecture(
    columns: list[list[TracedLayer]],
    current_x: int,
    show_neurons: bool,
    ellipsize_after: int,
    node_size: int,
    node_spacing: int,
    color_map: dict[Any, Any],
    opacity: int,
    layer_spacing: int,
    color_wheel: ColorWheel,
    outline_width: int,
    layer_types: list[type],
) -> tuple[list, list, dict, list[list[tuple[str, float, float]]]]:
    """Create nodes of architecture for each layers."""
    id_to_node_list_map = {}
    layers = []
    layer_y = []
    # (label text, x center, y bottom) per layer, grouped by column - a column can hold more
    # than one layer if multiple leaf modules share the same depth (parallel branches).
    label_info: list[list[tuple[str, float, float]]] = []
    for layer_list in columns:
        current_y = 0
        nodes = []
        column_labels: list[tuple[str, float, float]] = []
        layer: TracedLayer
        for layer in layer_list:
            is_box, units = _retrieve_isbox_units(layer, show_neurons)
            layer_type = type(layer.module)

            n = min(units, ellipsize_after)
            layer_nodes = []

            for i in range(n):
                scale = 1
                c: Box | Circle | Ellipses
                if not is_box:
                    c = Circle() if i != ellipsize_after - 2 else Ellipses()
                else:
                    c = Box()
                    scale = 3

                c.x1 = current_x
                c.y1 = current_y
                c.x2 = c.x1 + node_size
                c.y2 = c.y1 + node_size * scale

                current_y = c.y2 + node_spacing

                c.set_fill(
                    color_map.get(layer_type, {}).get("fill", color_wheel.get_color(layer_type)),
                    opacity,
                )
                c.outline = color_map.get(layer_type, {}).get(
                    "outline",
                    "black",
                )
                c.outline_width = outline_width

                layer_nodes.append(c)

            if layer_nodes:
                if layer_type not in layer_types:
                    layer_types.append(layer_type)
                color_map[layer_type] = {
                    "fill": layer_nodes[0].fill,
                    "outline": layer_nodes[0].outline,
                }

            id_to_node_list_map[layer.node_id] = layer_nodes
            nodes.extend(layer_nodes)
            label = format_shape_label(layer.output_shape, layer.extra_output_shapes)
            column_labels.append((label, current_x + node_size / 2, current_y))
            current_y += 2 * node_size

        layer_y.append(current_y - node_spacing - 2 * node_size)
        layers.append(nodes)
        label_info.append(column_labels)
        current_x += node_size + layer_spacing
    return layers, layer_y, id_to_node_list_map, label_info
