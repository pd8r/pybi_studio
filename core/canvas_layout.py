"""Pure Python dashboard canvas grid-packing and non-destructive layout helpers.

Provides deterministic 2-column row packing, chart reordering, width toggling,
and height cycling for portable `ChartSpec` dashboard layouts without UI dependencies.
"""

from __future__ import annotations

from typing import Literal

from core.contracts import ChartSpec

HEIGHT_PRESETS: tuple[int, ...] = (300, 360, 480)


def pack_dashboard_rows(
    charts: list[ChartSpec],
) -> list[list[tuple[int, ChartSpec]]]:
    """Pack pinned charts into 2-column visual rows while preserving exact order.

    Two consecutive half-width (`col_span == 1`) charts share a 2-column row.
    Any full-width (`col_span == 2`) chart flushes a preceding single half-width
    chart first and occupies its own dedicated row.

    Args:
        charts: Ordered list of `ChartSpec` objects.

    Returns:
        List of visual rows, where each row is a list of `(original_index, ChartSpec)` tuples.
    """
    rows: list[list[tuple[int, ChartSpec]]] = []
    pending_half: list[tuple[int, ChartSpec]] = []

    for idx, spec in enumerate(charts):
        if spec.col_span == 2:
            if pending_half:
                rows.append(pending_half)
                pending_half = []
            rows.append([(idx, spec)])
        else:
            pending_half.append((idx, spec))
            if len(pending_half) == 2:
                rows.append(pending_half)
                pending_half = []

    if pending_half:
        rows.append(pending_half)

    return rows


def move_chart_in_list(
    charts: list[ChartSpec],
    index: int,
    direction: Literal[-1, 1],
) -> list[ChartSpec]:
    """Return a new chart list with the item at `index` shifted by `direction`.

    Never mutates the input list in place. Out-of-bounds indices or boundary
    moves (moving index 0 earlier, or moving the last index later) safely return
    an unchanged shallow copy of `charts`.

    Args:
        charts: Current ordered list of `ChartSpec` items.
        index: Zero-based position of the chart to move.
        direction: `-1` to move earlier, `+1` to move later.

    Returns:
        New reordered `list[ChartSpec]`.

    Raises:
        ValueError: If `direction` is not `-1` or `1`.
    """
    if direction not in (-1, 1):
        raise ValueError(f"Direction must be -1 or 1, got {direction!r}.")

    reordered = list(charts)
    target = index + direction
    if index < 0 or index >= len(reordered) or target < 0 or target >= len(reordered):
        return reordered

    reordered[index], reordered[target] = reordered[target], reordered[index]
    return reordered


def next_height_preset(current_height: int) -> int:
    """Cycle a chart height through Compact (300px) -> Standard (360px) -> Tall (480px).

    Args:
        current_height: Current chart height in pixels.

    Returns:
        Next pixel height from `HEIGHT_PRESETS`.
    """
    for preset in HEIGHT_PRESETS:
        if preset > current_height:
            return preset
    return HEIGHT_PRESETS[0]


def toggle_chart_width(charts: list[ChartSpec], index: int) -> list[ChartSpec]:
    """Return a new list with the chart at `index` toggled between Half (1) and Full (2) width.

    Args:
        charts: Current ordered list of `ChartSpec` items.
        index: Zero-based position of the chart to toggle.

    Returns:
        New `list[ChartSpec]` with the updated `ChartSpec` copy.
    """
    updated = list(charts)
    if index < 0 or index >= len(updated):
        return updated
    spec = updated[index]
    new_span: Literal[1, 2] = 1 if spec.col_span == 2 else 2
    updated[index] = spec.model_copy(update={"col_span": new_span})
    return updated


def cycle_chart_height(charts: list[ChartSpec], index: int) -> list[ChartSpec]:
    """Return a new list with the chart at `index` cycled to the next height preset.

    Args:
        charts: Current ordered list of `ChartSpec` items.
        index: Zero-based position of the chart to resize vertically.

    Returns:
        New `list[ChartSpec]` with the updated `ChartSpec` copy.
    """
    updated = list(charts)
    if index < 0 or index >= len(updated):
        return updated
    spec = updated[index]
    updated[index] = spec.model_copy(update={"height": next_height_preset(spec.height)})
    return updated
