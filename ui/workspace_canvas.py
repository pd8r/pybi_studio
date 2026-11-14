"""Workspace 2: Visual Explorer, Interactive KPI Strip & Multi-Chart BI Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.contracts import (
    AggregationType,
    ChartSpec,
    ChartType,
    KPIAggregationType,
    KPISpec,
)
from core.exceptions import PyBIError
from core.viz_engine import build_chart
from ui.components.filter_sidebar import render_filter_sidebar
from ui.components.kpi_cards import render_kpi_cards
from ui.state_manager import sync_session_contract

KPI_AGGS: tuple[KPIAggregationType, ...] = (
    "count",
    "nunique",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
)
CHART_TYPES: tuple[ChartType, ...] = (
    "bar",
    "line",
    "pie",
    "scatter",
    "histogram",
    "box",
    "heatmap",
)
CHART_AGGS: tuple[AggregationType, ...] = (
    "none",
    "sum",
    "mean",
    "median",
    "count",
    "nunique",
    "min",
    "max",
)


def _render_kpi_section(filtered_df: pd.DataFrame, columns: list[str]) -> None:
    """Render KPI builder controls and live KPI strip."""
    st.subheader("📌 Executive KPI Strip")
    with st.expander("➕ Add KPI Metric Card", expanded=not st.session_state.get("kpis")):
        c1, c2, c3, c4, c5 = st.columns([2, 2, 1.5, 1, 1])
        kpi_col = c1.selectbox("Column", options=columns, key="kpi_builder_col")
        kpi_agg = c2.selectbox("Aggregation", options=list(KPI_AGGS), key="kpi_builder_agg")
        default_title = f"{kpi_agg.title()} of {kpi_col}"
        kpi_title = c3.text_input("Card Title", value=default_title, key="kpi_builder_title")
        prefix = c4.text_input("Prefix", value="", key="kpi_builder_prefix")
        suffix = c5.text_input("Suffix", value="", key="kpi_builder_suffix")

        if st.button("Add KPI Card", type="primary"):
            try:
                spec = KPISpec(
                    title=kpi_title.strip() or default_title,
                    column=kpi_col,
                    aggregation=kpi_agg,
                    prefix=prefix,
                    suffix=suffix,
                )
                kpis = [*st.session_state.get("kpis", []), spec]
                st.session_state["kpis"] = kpis
                sync_session_contract()
                st.rerun()
            except ValueError as exc:
                st.error(f"Invalid KPI configuration: {exc}")

    render_kpi_cards(filtered_df, st.session_state.get("kpis", []))


def _render_chart_builder(
    filtered_df: pd.DataFrame,
    columns: list[str],
    column_types: dict[str, str],
) -> None:
    """Render interactive chart builder with live preview and pin-to-dashboard action."""
    st.subheader("📈 Visual Explorer & Chart Builder")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        chart_type = c1.selectbox("Chart Type", options=list(CHART_TYPES), key="viz_type")
        none_opt = ["(None)"] + columns
        x_choice = c2.selectbox(
            "X / Category Axis",
            options=none_opt if chart_type == "heatmap" else columns,
            key="viz_x",
        )
        y_choice = c3.selectbox("Y / Value Axis", options=none_opt, key="viz_y")
        color_choice = c4.selectbox("Color / Group", options=none_opt, key="viz_color")

        c5, c6, c7, c8 = st.columns([2, 1.5, 1, 1])
        agg = c5.selectbox("Aggregation", options=list(CHART_AGGS), index=1, key="viz_agg")
        default_title = f"{chart_type.title()}: {x_choice}" + (
            f" vs {y_choice}" if y_choice != "(None)" else ""
        )
        title = c6.text_input("Chart Title", value=default_title, key="viz_title")
        nbins = c7.number_input("Bins (Hist)", min_value=5, max_value=100, value=20, key="viz_bins")
        top_n_val = c8.number_input("Top N (0=All)", min_value=0, max_value=100, value=0, key="viz_topn")

        draft_spec = ChartSpec(
            title=title.strip() or default_title,
            chart_type=chart_type,
            x_col=None if x_choice == "(None)" else x_choice,
            y_col=None if y_choice == "(None)" else y_choice,
            color_col=None if color_choice == "(None)" else color_choice,
            aggregation=agg,
            nbins=int(nbins) if chart_type == "histogram" else None,
            top_n=int(top_n_val) if top_n_val > 0 else None,
        )

        st.markdown("**Live Preview**")
        try:
            fig, warnings = build_chart(filtered_df, draft_spec, column_types)
            for warn in warnings:
                st.info(f"ℹ️ {warn}")
            st.plotly_chart(fig, width="stretch", key="viz_live_preview")
            if st.button("📌 Pin Chart to Dashboard", type="primary"):
                pinned = [*st.session_state.get("charts", []), draft_spec]
                st.session_state["charts"] = pinned
                sync_session_contract()
                st.success(f"Pinned '{draft_spec.title}' to dashboard.")
                st.rerun()
        except PyBIError as exc:
            st.warning(f"Chart compatibility notice: {exc}")


def _render_pinned_dashboard(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render all pinned charts in a responsive 2-column grid."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    if not charts:
        return

    st.subheader(f"🖼️ Dashboard Canvas ({len(charts)} Pinned Chart{'s' if len(charts) != 1 else ''})")
    for start in range(0, len(charts), 2):
        pair = charts[start : start + 2]
        cols = st.columns(len(pair))
        for col_box, spec in zip(cols, pair):
            with col_box:
                with st.container(border=True):
                    h1, h2 = st.columns([5, 1])
                    h1.markdown(f"**{spec.title}**")
                    if h2.button("✕", key=f"unpin_{spec.chart_id}", help="Remove chart"):
                        st.session_state["charts"] = [
                            c for c in charts if c.chart_id != spec.chart_id
                        ]
                        sync_session_contract()
                        st.rerun()
                    try:
                        fig, warnings = build_chart(filtered_df, spec, column_types)
                        for warn in warnings:
                            st.info(f"ℹ️ {warn}")
                        st.plotly_chart(fig, width="stretch", key=f"dash_chart_{spec.chart_id}")
                    except PyBIError as exc:
                        st.warning(f"Unable to render chart: {exc}")


def render_canvas_workspace() -> None:
    """Render Workspace 2 (Visual Explorer & Interactive Dashboard)."""
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    column_types: dict[str, str] = st.session_state.get("column_types", {})
    if cleaned_df is None:
        st.info("Load a dataset in **1. Data & Prep** first to explore KPIs and visualizations.")
        return

    filtered_df = render_filter_sidebar(cleaned_df, column_types)
    if filtered_df.empty:
        st.warning("0 records match current filters. Try widening or resetting your slicers in the sidebar.")

    columns = list(cleaned_df.columns)
    _render_kpi_section(filtered_df, columns)
    st.divider()
    _render_chart_builder(filtered_df, columns, column_types)
    st.divider()
    _render_pinned_dashboard(filtered_df, column_types)
