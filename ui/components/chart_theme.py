"""Unified Dark & Light high-contrast Plotly theme helper for PyBI Studio UI components."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

STUDIO_COLORWAY: list[str] = [
    "#38BDF8",  # Sky
    "#F97316",  # Vivid Orange
    "#10B981",  # Emerald
    "#A855F7",  # Violet
    "#F59E0B",  # Amber
    "#F43F5E",  # Rose
    "#14B8A6",  # Teal
    "#EAB308",  # Gold
]

_DEFAULT_PLOTLY_BLUES: set[str] = {"#636efa", "#1f77b4", "#000000"}


def _resolve_active_theme(theme: str | None) -> str:
    """Resolve `'dark'` or `'light'` theme from explicit argument or session state."""
    if theme in ("dark", "light"):
        return theme
    try:
        val = str(st.session_state.get("ui_theme", "dark")).strip().lower()
        return "light" if val == "light" else "dark"
    except Exception:
        return "dark"


def _apply_vibrant_trace_colors(fig: go.Figure, is_light: bool) -> None:
    """Ensure default Plotly traces adopt the vibrant multi-hue colorway without overriding custom colors."""
    pie_border = "#FFFFFF" if is_light else "#14161A"
    pie_text = "#0F172A" if is_light else "#F9FAFB"

    for idx, trace in enumerate(fig.data):
        trace_type = getattr(trace, "type", "")
        if trace_type in ("heatmap", "contour", "histogram2d", "waterfall"):
            continue
        color = STUDIO_COLORWAY[idx % len(STUDIO_COLORWAY)]

        if trace_type == "pie":
            trace.update(
                hole=0.45,
                textposition="inside",
                insidetextorientation="radial",
                textinfo="percent",
                textfont={"color": pie_text},
                marker={"colors": STUDIO_COLORWAY, "line": {"color": pie_border, "width": 1.5}},
            )
            continue

        marker = getattr(trace, "marker", None)
        marker_color = getattr(marker, "color", None) if marker is not None else None
        needs_marker_recolor = marker_color is None or (
            isinstance(marker_color, str) and marker_color.lower() in _DEFAULT_PLOTLY_BLUES
        )

        if trace_type in ("bar", "histogram"):
            if needs_marker_recolor:
                trace.update(marker={"color": color})
        elif trace_type == "box":
            if needs_marker_recolor:
                trace.update(marker={"color": color}, line={"color": color})
        elif trace_type in ("scatter", "scattergl"):
            updates: dict[str, Any] = {}
            if needs_marker_recolor:
                updates["marker"] = {"color": color}
            line = getattr(trace, "line", None)
            line_color = getattr(line, "color", None) if line is not None else None
            mode = getattr(trace, "mode", None) or ""
            if "lines" in mode and (
                line_color is None
                or (isinstance(line_color, str) and line_color.lower() in _DEFAULT_PLOTLY_BLUES)
            ):
                updates["line"] = {"color": color}
            if updates:
                trace.update(**updates)


def style_figure_for_ui(
    fig: go.Figure,
    *,
    height: int | None = None,
    show_title: bool = True,
    theme: str | None = None,
) -> go.Figure:
    """Apply neutral Dark or crisp Light styling with vibrant multi-hue visuals.

    Args:
        fig: Plotly `go.Figure` returned by `core/` modules.
        height: Optional explicit pixel height for compact card layouts.
        show_title: When False, clears `fig.layout.title.text` so card headers are not duplicated.
        theme: Optional `'dark'` or `'light'` override; defaults to `st.session_state["ui_theme"]`.

    Returns:
        Styled `go.Figure` ready for `st.plotly_chart(...)`.
    """
    active_theme = _resolve_active_theme(theme)
    is_light = active_theme == "light"
    has_pie = any(getattr(trace, "type", None) == "pie" for trace in fig.data)
    top_margin = 54 if show_title else 20

    font_color = "#0F172A" if is_light else "#E5E7EB"
    title_color = "#0F172A" if is_light else "#F3F4F6"
    tick_color = "#475569" if is_light else "#9CA3AF"
    axis_title_color = "#334155" if is_light else "#D1D5DB"
    legend_color = "#334155" if is_light else "#D1D5DB"
    plot_bg = "rgba(241, 245, 249, 0.70)" if is_light else "rgba(20, 22, 26, 0.65)"
    grid_color = "rgba(15, 23, 42, 0.08)" if is_light else "rgba(255, 255, 255, 0.07)"
    zero_color = "rgba(15, 23, 42, 0.16)" if is_light else "rgba(255, 255, 255, 0.14)"
    line_color = "rgba(15, 23, 42, 0.14)" if is_light else "rgba(255, 255, 255, 0.12)"
    hover_bg = "#FFFFFF" if is_light else "#14161A"
    hover_border = "rgba(2, 132, 199, 0.45)" if is_light else "rgba(56, 189, 248, 0.55)"
    hover_text = "#0F172A" if is_light else "#F3F4F6"

    title_cfg: dict[str, object] = (
        {"font": {"size": 15, "color": title_color}, "x": 0.01, "xanchor": "left"}
        if show_title
        else {"text": ""}
    )
    layout_kwargs: dict[str, object] = {
        "template": "plotly_white" if is_light else "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": plot_bg,
        "colorway": STUDIO_COLORWAY,
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "color": font_color,
            "size": 12,
        },
        "title": title_cfg,
        "margin": {"l": 46, "r": 20, "t": top_margin, "b": 44},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": legend_color, "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        "hoverlabel": {
            "bgcolor": hover_bg,
            "bordercolor": hover_border,
            "font": {"color": hover_text, "size": 12},
        },
    }
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)
    _apply_vibrant_trace_colors(fig, is_light)

    if has_pie:
        fig.update_layout(
            margin={"l": 16, "r": 120, "t": top_margin, "b": 20},
            legend={
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": legend_color, "size": 11},
                "orientation": "v",
                "x": 1.02,
                "xanchor": "left",
                "y": 0.5,
                "yanchor": "middle",
            },
        )
    else:
        fig.update_xaxes(
            gridcolor=grid_color,
            zerolinecolor=zero_color,
            linecolor=line_color,
            tickfont={"color": tick_color, "size": 11},
            title_font={"color": axis_title_color, "size": 12},
        )
        fig.update_yaxes(
            gridcolor=grid_color,
            zerolinecolor=zero_color,
            linecolor=line_color,
            tickfont={"color": tick_color, "size": 11},
            title_font={"color": axis_title_color, "size": 12},
        )
    return fig
