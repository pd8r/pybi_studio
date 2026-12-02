"""Pure Python interactive dark-mode HTML executive report exporter for PyBI Studio.

Generates a single self-contained, offline-capable HTML document with embedded
Plotly.js interactivity, KPI cards, smart narrative, cleaning deltas, and optional ML summary.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from core.contracts import ChartSpec, KPISpec
from core.exceptions import DatasetValidationError, PyBIError
from core.viz_engine import build_chart, compute_kpi

EXPORT_COLORWAY: list[str] = [
    "#38BDF8",
    "#F97316",
    "#10B981",
    "#A855F7",
    "#F59E0B",
    "#F43F5E",
    "#14B8A6",
    "#EAB308",
]

REPORT_CSS: str = """
:root {
  --bg: #0B0C0E;
  --surface: #14161A;
  --surface-alt: #1C1F26;
  --border: rgba(255, 255, 255, 0.08);
  --accent: #38BDF8;
  --cyan: #38BDF8;
  --text: #F3F4F6;
  --muted: #9CA3AF;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 28px 24px 48px;
  background: var(--bg);
  color: var(--text);
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.5;
}
.container { max-width: 1320px; margin: 0 auto; }
.header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  padding: 22px 26px;
  border-radius: 12px;
  border: 1px solid var(--border);
  background: linear-gradient(135deg, rgba(56,189,248,0.12), var(--surface) 58%, var(--surface));
  margin-bottom: 22px;
}
.title { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
.notes { margin: 6px 0 0; color: var(--muted); font-size: 0.92rem; }
.meta-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  padding: 5px 12px;
  border-radius: 999px;
  border: 1px solid rgba(56, 189, 248, 0.32);
  background: rgba(17, 24, 39, 0.8);
  color: #E0F2FE;
  font-size: 0.8rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.section { margin-bottom: 24px; }
.section-title {
  margin: 0 0 12px;
  font-size: 1.08rem;
  font-weight: 650;
  color: #F9FAFB;
  border-left: 3px solid var(--accent);
  padding-left: 10px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}
.narrative-list { margin: 0; padding-left: 20px; color: #E5E7EB; }
.narrative-list li { margin-bottom: 6px; font-size: 0.92rem; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px;
}
.kpi-label {
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 600;
}
.kpi-value {
  font-size: 1.55rem;
  font-weight: 700;
  margin-top: 4px;
  font-variant-numeric: tabular-nums;
}
.kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
.chart-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.chart-card {
  min-width: 0;
  overflow: hidden;
}
.chart-card-full {
  grid-column: 1 / -1;
}
.chart-container {
  width: 100%;
  overflow: hidden;
}
.chart-container .plotly-graph-div {
  width: 100% !important;
}
.chart-title { margin: 0 0 8px; font-size: 0.96rem; font-weight: 600; color: #F9FAFB; }
.notice {
  padding: 10px 12px;
  border-radius: 8px;
  background: rgba(59, 130, 246, 0.12);
  border: 1px solid rgba(59, 130, 246, 0.3);
  color: #BFDBFE;
  font-size: 0.84rem;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
  margin-top: 10px;
}
th, td {
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid var(--border);
  font-variant-numeric: tabular-nums;
}
th { color: var(--muted); font-weight: 600; text-transform: uppercase; font-size: 0.75rem; }
.footer {
  margin-top: 32px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 0.78rem;
  display: flex;
  justify-content: space-between;
}
@media (max-width: 820px) {
  .chart-grid { grid-template-columns: 1fr; }
}
"""


def _esc(value: Any) -> str:
    """Safely HTML-escape any value including quotes."""
    return html.escape(str(value), quote=True)


def _apply_high_contrast_trace_colors(fig: go.Figure) -> None:
    """Assign high-contrast colorway colors to discrete traces so none render dark/black."""
    for idx, trace in enumerate(fig.data):
        trace_type = getattr(trace, "type", "")
        if trace_type in ("heatmap", "contour", "histogram2d"):
            continue
        color = EXPORT_COLORWAY[idx % len(EXPORT_COLORWAY)]

        if trace_type == "pie":
            trace.update(
                hole=0.45,
                textposition="inside",
                insidetextorientation="radial",
                textinfo="percent",
                textfont={"color": "#F9FAFB"},
                marker={"colors": EXPORT_COLORWAY, "line": {"color": "#14161A", "width": 1.5}},
            )
            continue

        marker = getattr(trace, "marker", None)
        marker_color = getattr(marker, "color", None) if marker is not None else None
        is_scalar_or_empty = marker_color is None or isinstance(marker_color, str)

        if trace_type in ("bar", "histogram"):
            if is_scalar_or_empty:
                trace.update(marker={"color": color})
        elif trace_type == "box":
            if is_scalar_or_empty:
                trace.update(marker={"color": color}, line={"color": color})
        elif trace_type in ("scatter", "scattergl"):
            updates: dict[str, Any] = {}
            if is_scalar_or_empty:
                updates["marker"] = {"color": color}
            mode = getattr(trace, "mode", None) or ""
            line = getattr(trace, "line", None)
            if "lines" in mode or (line is not None and getattr(line, "color", None) is not None):
                updates["line"] = {"color": color}
            if updates:
                trace.update(**updates)


def _style_export_figure(fig: go.Figure, *, height: int = 360) -> go.Figure:
    """Apply high-contrast dark-mode styling and responsive sizing to exported Plotly figures."""
    has_pie = any(getattr(trace, "type", None) == "pie" for trace in fig.data)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20,22,26,0.65)",
        colorway=EXPORT_COLORWAY,
        title={"text": ""},
        autosize=True,
        width=None,
        height=int(height),
        margin={"l": 44, "r": 20, "t": 20, "b": 42},
        font={
            "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            "color": "#E5E7EB",
            "size": 12,
        },
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#D1D5DB", "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
    )
    _apply_high_contrast_trace_colors(fig)

    if has_pie:
        fig.update_layout(
            margin={"l": 16, "r": 120, "t": 20, "b": 20},
            legend={
                "orientation": "v",
                "x": 1.02,
                "xanchor": "left",
                "y": 0.5,
                "yanchor": "middle",
            },
        )
    else:
        fig.update_xaxes(
            automargin=True,
            gridcolor="rgba(255,255,255,0.08)",
            zerolinecolor="rgba(255,255,255,0.14)",
            tickfont={"color": "#D1D5DB", "size": 11},
            title_font={"color": "#E5E7EB", "size": 12},
        )
        fig.update_yaxes(
            automargin=True,
            gridcolor="rgba(255,255,255,0.08)",
            zerolinecolor="rgba(255,255,255,0.14)",
            tickfont={"color": "#D1D5DB", "size": 11},
            title_font={"color": "#E5E7EB", "size": 12},
        )
    return fig


def _render_narrative_section(narrative: list[str]) -> str:
    """Build the HTML section for Smart Narrative executive takeaways."""
    if not narrative:
        return ""
    items_html = "".join(f"<li>{_esc(bullet)}</li>" for bullet in narrative)
    return (
        '<section class="section">'
        '<h2 class="section-title">Executive Narrative</h2>'
        f'<div class="card"><ul class="narrative-list">{items_html}</ul></div>'
        "</section>"
    )


def _render_kpi_section(filtered_df: pd.DataFrame, kpis: list[KPISpec]) -> str:
    """Build the HTML KPI strip computed via `compute_kpi`."""
    if not kpis:
        return ""
    cards: list[str] = []
    for spec in kpis:
        try:
            res = compute_kpi(filtered_df, spec)
            val_html = _esc(res["formatted_value"])
            sub = f"{spec.aggregation.upper()} · {spec.column}"
            warn = f" ({res['warning']})" if res.get("warning") else ""
        except PyBIError as exc:
            val_html = "N/A"
            sub = f"{spec.aggregation.upper()} · {spec.column}"
            warn = f" ({exc})"
        cards.append(
            '<div class="card">'
            f'<div class="kpi-label">{_esc(spec.title)}</div>'
            f'<div class="kpi-value">{val_html}</div>'
            f'<div class="kpi-sub">{_esc(sub)}{_esc(warn)}</div>'
            "</div>"
        )
    return (
        '<section class="section">'
        '<h2 class="section-title">Executive KPIs</h2>'
        f'<div class="kpi-grid">{"".join(cards)}</div>'
        "</section>"
    )


def _render_cleaning_delta_section(cleaning_delta: dict[str, Any] | None) -> str:
    """Build optional Before/After Cleaning Delta summary section."""
    if not cleaning_delta:
        return ""
    red_pct = float(cleaning_delta.get("missing_reduction_pct", 0.0))
    missing_label = "0.0% reduced" if abs(red_pct) < 1e-9 else f"-{red_pct:.1f}% reduced"
    items = [
        ("Rows (Cleaned)", f"{int(cleaning_delta.get('cleaned_row_count', 0)):,}", f"{int(cleaning_delta.get('row_count_delta', 0)):+,} vs raw"),
        ("Missing Cells", f"{int(cleaning_delta.get('cleaned_missing_cells', 0)):,}", missing_label),
        ("Duplicate Rows", f"{int(cleaning_delta.get('cleaned_duplicate_count', 0)):,}", f"{int(cleaning_delta.get('duplicate_count_delta', 0)):+,} vs raw"),
        ("Memory Footprint", f"{float(cleaning_delta.get('cleaned_memory_kb', 0.0)):.1f} KB", f"{float(cleaning_delta.get('memory_delta_kb', 0.0)):+.1f} KB"),
    ]
    cards = "".join(
        '<div class="card">'
        f'<div class="kpi-label">{_esc(lbl)}</div>'
        f'<div class="kpi-value">{_esc(val)}</div>'
        f'<div class="kpi-sub">{_esc(sub)}</div>'
        "</div>"
        for lbl, val, sub in items
    )
    return (
        '<section class="section">'
        '<h2 class="section-title">Data Preparation Summary (Before vs. After)</h2>'
        f'<div class="kpi-grid">{cards}</div>'
        "</section>"
    )


def _render_charts_section(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
    charts: list[ChartSpec],
) -> str:
    """Render pinned Plotly charts as interactive HTML fragments, embedding Plotly.js once."""
    if not charts:
        return ""
    plotlyjs_embedded = False
    cards: list[str] = []

    for spec in charts:
        card_class = "card chart-card chart-card-full" if spec.col_span == 2 else "card chart-card"
        try:
            fig, warnings = build_chart(filtered_df, spec, column_types)
            styled = _style_export_figure(fig, height=spec.height)
            include_js: bool | str = True if not plotlyjs_embedded else False
            chart_html = styled.to_html(
                full_html=False,
                include_plotlyjs=include_js,
                default_width="100%",
                default_height=f"{spec.height}px",
                config={"responsive": True, "displayModeBar": True},
            )
            plotlyjs_embedded = True
            warn_html = "".join(
                f'<div class="notice" style="margin-bottom:8px;">{_esc(w)}</div>'
                for w in warnings
            )
            body = f'{warn_html}<div class="chart-container">{chart_html}</div>'
        except PyBIError as exc:
            body = f'<div class="notice">Chart unavailable for current slice: {_esc(exc)}</div>'

        cards.append(
            f'<div class="{card_class}" data-col-span="{spec.col_span}" data-height="{spec.height}">'
            f'<h3 class="chart-title">{_esc(spec.title)}</h3>'
            f"{body}"
            "</div>"
        )

    return (
        '<section class="section">'
        '<h2 class="section-title">Interactive Visualizations</h2>'
        f'<div class="chart-grid">{"".join(cards)}</div>'
        "</section>"
    )


def _render_ml_section(ml_summary: dict[str, Any] | None) -> str:
    """Build optional ML Model Summary and Arena Leaderboard table."""
    if not ml_summary:
        return ""
    model_name = _esc(ml_summary.get("model_name", "Model"))
    task_type = _esc(ml_summary.get("task_type", "supervised"))
    split_strategy = _esc(ml_summary.get("split_strategy", "random"))
    train_n = int(ml_summary.get("train_size", 0))
    test_n = int(ml_summary.get("test_size", 0))

    metrics: dict[str, Any] = ml_summary.get("metrics") or {}
    metric_cards = "".join(
        '<div class="card">'
        f'<div class="kpi-label">{_esc(str(k).upper())}</div>'
        f'<div class="kpi-value">{float(v):.4f}</div>'
        "</div>"
        for k, v in metrics.items()
        if isinstance(v, (int, float))
    )

    leaderboard_html = ""
    arena_rows = ml_summary.get("leaderboard") or ml_summary.get("arena")
    if isinstance(arena_rows, list) and arena_rows and isinstance(arena_rows[0], dict):
        headers = list(arena_rows[0].keys())
        head_cells = "".join(f"<th>{_esc(h)}</th>" for h in headers)
        body_rows = ""
        for row in arena_rows:
            cells = "".join(
                f"<td>{f'{val:.4f}' if isinstance(val, float) else _esc(val)}</td>"
                for val in (row.get(h, "") for h in headers)
            )
            body_rows += f"<tr>{cells}</tr>"
        leaderboard_html = (
            '<div class="card" style="margin-top:14px;">'
            '<div class="kpi-label">Multi-Model Arena Comparison</div>'
            f"<table><thead><tr>{head_cells}</tr></thead><tbody>{body_rows}</tbody></table>"
            "</div>"
        )

    return (
        '<section class="section">'
        '<h2 class="section-title">Machine Learning Held-Out Summary</h2>'
        '<div class="card" style="margin-bottom:14px;">'
        f'<div class="kpi-sub">Active Model: <strong>{model_name}</strong> · '
        f"Task: <strong>{task_type}</strong> · Split: <strong>{split_strategy}</strong> · "
        f"Train: {train_n:,} rows · Held-Out Test: {test_n:,} rows</div>"
        "</div>"
        f'<div class="kpi-grid">{metric_cards}</div>'
        f"{leaderboard_html}"
        "</section>"
    )


def build_interactive_html_report(
    report_title: str,
    author_notes: str,
    dataset_name: str,
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
    kpis: list[KPISpec],
    charts: list[ChartSpec],
    narrative: list[str],
    cleaning_delta: dict[str, Any] | None = None,
    ml_summary: dict[str, Any] | None = None,
) -> bytes:
    """Compile a self-contained dark-mode interactive HTML executive report.

    Args:
        report_title: Executive report title (HTML-escaped).
        author_notes: Author name or report notes (HTML-escaped).
        dataset_name: Active dataset filename (HTML-escaped).
        filtered_df: Active DataFrame slice (never mutated).
        column_types: Detected logical column types mapping.
        kpis: Configured KPI metric cards.
        charts: Configured Plotly chart specifications.
        narrative: Executive narrative bullet list.
        cleaning_delta: Optional before/after cleaning delta dictionary.
        ml_summary: Optional held-out ML summary and leaderboard dictionary.

    Returns:
        UTF-8 encoded HTML document bytes.

    Raises:
        DatasetValidationError: If `filtered_df` is not a Pandas DataFrame.
    """
    if not isinstance(filtered_df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for HTML report export.")

    working = filtered_df.copy()
    utc_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    safe_title = _esc(report_title.strip() or "PyBI Studio Executive Report")
    safe_notes = _esc(author_notes.strip()) if author_notes and author_notes.strip() else ""
    safe_dataset = _esc(dataset_name or "Active Dataset")

    notes_html = f'<p class="notes">{safe_notes}</p>' if safe_notes else ""
    body_sections = "\n".join(
        part
        for part in (
            _render_narrative_section(narrative),
            _render_kpi_section(working, kpis),
            _render_cleaning_delta_section(cleaning_delta),
            _render_charts_section(working, column_types, charts),
            _render_ml_section(ml_summary),
        )
        if part
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>{REPORT_CSS}</style>
</head>
<body>
  <main class="container">
    <header class="header">
      <div>
        <h1 class="title">{safe_title}</h1>
        {notes_html}
      </div>
      <div class="meta-pills">
        <span class="pill">Dataset: {safe_dataset}</span>
        <span class="pill">{len(working):,} rows &times; {working.shape[1]} cols</span>
        <span class="pill">Generated: {_esc(utc_stamp)}</span>
      </div>
    </header>
    {body_sections}
    <footer class="footer">
      <span>Generated by PyBI Studio</span>
      <span>Interactive offline report &middot; {_esc(utc_stamp)}</span>
    </footer>
  </main>
</body>
</html>
"""
    return document.encode("utf-8")
