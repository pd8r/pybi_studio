"""Unified dark-slate Plotly theme helper for PyBI Studio UI components."""

from __future__ import annotations

import plotly.graph_objects as go

STUDIO_COLORWAY: list[str] = [
    "#3B82F6",
    "#06B6D4",
    "#8B5CF6",
    "#10B981",
    "#F59E0B",
    "#EC4899",
    "#60A5FA",
    "#34D399",
]


def style_figure_for_ui(
    fig: go.Figure,
    *,
    height: int | None = None,
    show_title: bool = True,
) -> go.Figure:
    """Apply cohesive executive dark-slate styling to a Plotly figure in the UI layer.

    Args:
        fig: Plotly `go.Figure` returned by `core/viz_engine.py` or `core/ml_pipeline.py`.
        height: Optional explicit pixel height for compact card layouts.
        show_title: When False, clears `fig.layout.title.text` so card headers are not duplicated.

    Returns:
        Styled `go.Figure` ready for `st.plotly_chart(...)`.
    """
    has_pie = any(getattr(trace, "type", None) == "pie" for trace in fig.data)
    top_margin = 54 if show_title else 20

    title_cfg: dict[str, object] = (
        {"font": {"size": 15, "color": "#F9FAFB"}, "x": 0.01, "xanchor": "left"}
        if show_title
        else {"text": ""}
    )
    layout_kwargs: dict[str, object] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(17,24,39,0.45)",
        "colorway": STUDIO_COLORWAY,
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "color": "#E5E7EB",
            "size": 12,
        },
        "title": title_cfg,
        "margin": {"l": 46, "r": 20, "t": top_margin, "b": 44},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#D1D5DB", "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        "hoverlabel": {
            "bgcolor": "#111827",
            "bordercolor": "rgba(59, 130, 246, 0.55)",
            "font": {"color": "#F3F4F6", "size": 12},
        },
    }
    if height is not None:
        layout_kwargs["height"] = height

    fig.update_layout(**layout_kwargs)

    if has_pie:
        fig.update_traces(
            hole=0.45,
            textposition="inside",
            insidetextorientation="radial",
            textinfo="percent",
            selector={"type": "pie"},
        )
        fig.update_layout(
            margin={"l": 16, "r": 120, "t": top_margin, "b": 20},
            legend={
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"color": "#D1D5DB", "size": 11},
                "orientation": "v",
                "x": 1.02,
                "xanchor": "left",
                "y": 0.5,
                "yanchor": "middle",
            },
        )
    else:
        fig.update_xaxes(
            gridcolor="rgba(255, 255, 255, 0.07)",
            zerolinecolor="rgba(255, 255, 255, 0.14)",
            linecolor="rgba(255, 255, 255, 0.12)",
            tickfont={"color": "#9CA3AF", "size": 11},
            title_font={"color": "#D1D5DB", "size": 12},
        )
        fig.update_yaxes(
            gridcolor="rgba(255, 255, 255, 0.07)",
            zerolinecolor="rgba(255, 255, 255, 0.14)",
            linecolor="rgba(255, 255, 255, 0.12)",
            tickfont={"color": "#9CA3AF", "size": 11},
            title_font={"color": "#D1D5DB", "size": 12},
        )
    return fig
