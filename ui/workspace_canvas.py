"""Workspace 2: Visual Explorer, Interactive KPI Strip & Multi-Chart BI Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auto_bi import generate_auto_dashboard, generate_smart_narrative
from core.contracts import (
    AggregationType,
    ChartSpec,
    ChartType,
    KPIAggregationType,
    KPISpec,
)
from core.exceptions import PyBIError
from core.viz_engine import build_chart
from ui.components.chart_theme import style_figure_for_ui
from ui.components.filter_sidebar import render_filter_sidebar
from ui.components.icons import section_header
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


def _render_builder_panel(
    filtered_df: pd.DataFrame,
    columns: list[str],
    column_types: dict[str, str],
) -> ChartSpec:
    """Render compact left-pane Chart & KPI builders organized under tabs."""
    with st.container(border=True):
        section_header("sliders", "Studio Controls", level="card")
        tab_chart, tab_kpi = st.tabs(
            [":material/bar_chart: Add Chart", ":material/monitoring: Add KPI"]
        )

        with tab_chart:
            chart_type = st.selectbox("Chart Type", options=list(CHART_TYPES), key="viz_type")
            none_opt = ["(None)"] + columns
            x_choice = st.selectbox(
                "X / Category Axis",
                options=none_opt if chart_type == "heatmap" else columns,
                key="viz_x",
            )
            y_choice = st.selectbox("Y / Value Axis", options=none_opt, key="viz_y")
            color_choice = st.selectbox("Color / Group", options=none_opt, key="viz_color")
            agg = st.selectbox("Aggregation", options=list(CHART_AGGS), index=1, key="viz_agg")
            default_title = f"{chart_type.title()}: {x_choice}" + (
                f" vs {y_choice}" if y_choice != "(None)" else ""
            )
            title = st.text_input("Chart Title", value=default_title, key="viz_title")

            c_bins, c_topn = st.columns(2)
            nbins = c_bins.number_input(
                "Bins (Hist)", min_value=5, max_value=100, value=20, key="viz_bins"
            )
            top_n_val = c_topn.number_input(
                "Top N (0=All)", min_value=0, max_value=100, value=0, key="viz_topn"
            )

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

            can_pin = False
            try:
                build_chart(filtered_df, draft_spec, column_types)
                can_pin = True
            except PyBIError:
                can_pin = False

            if st.button(
                "Pin Chart to Dashboard",
                icon=":material/push_pin:",
                type="primary",
                width="stretch",
                disabled=not can_pin,
            ):
                pinned = [*st.session_state.get("charts", []), draft_spec]
                st.session_state["charts"] = pinned
                sync_session_contract()
                st.success(f"Pinned '{draft_spec.title}' to dashboard.")
                st.rerun()

        with tab_kpi:
            kpi_col = st.selectbox("Column", options=columns, key="kpi_builder_col")
            kpi_agg = st.selectbox("Aggregation", options=list(KPI_AGGS), key="kpi_builder_agg")
            default_kpi_title = f"{kpi_agg.title()} of {kpi_col}"
            kpi_title = st.text_input("Card Title", value=default_kpi_title, key="kpi_builder_title")
            c_pre, c_suf = st.columns(2)
            prefix = c_pre.text_input("Prefix", value="", key="kpi_builder_prefix")
            suffix = c_suf.text_input("Suffix", value="", key="kpi_builder_suffix")

            if st.button(
                "Add KPI Card",
                icon=":material/add:",
                type="primary",
                width="stretch",
            ):
                try:
                    spec = KPISpec(
                        title=kpi_title.strip() or default_kpi_title,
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

    return draft_spec


def _render_live_preview(
    filtered_df: pd.DataFrame,
    draft_spec: ChartSpec,
    column_types: dict[str, str],
) -> None:
    """Render live preview card for the currently configured ChartSpec."""
    with st.container(border=True):
        section_header("bar_chart", "Live Chart Preview", level="card")
        try:
            fig, warnings = build_chart(filtered_df, draft_spec, column_types)
            for warn in warnings:
                st.info(warn, icon=":material/info:")
            st.plotly_chart(
                style_figure_for_ui(fig, height=380),
                width="stretch",
                key="viz_live_preview",
            )
        except PyBIError as exc:
            st.warning(f"Chart compatibility notice: {exc}", icon=":material/warning:")


def _render_smart_narrative_card(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render deterministic executive narrative takeaways above the dashboard grid."""
    try:
        bullets = generate_smart_narrative(filtered_df, column_types)
    except PyBIError as exc:
        st.warning(f"Narrative unavailable: {exc}", icon=":material/warning:")
        return

    with st.container(border=True):
        section_header("sparkles", "Executive Narrative", level="card")
        st.markdown("\n".join(f"- {bullet}" for bullet in bullets))


def _render_pinned_dashboard(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render all pinned charts in a responsive 2-column grid."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    if not charts:
        st.info("Pin charts from the left control pane to assemble your multi-chart dashboard.")
        return

    section_header(
        "layout_grid",
        f"Dashboard Grid ({len(charts)} Pinned Chart{'s' if len(charts) != 1 else ''})",
    )
    for start in range(0, len(charts), 2):
        pair = charts[start : start + 2]
        cols = st.columns(len(pair))
        for col_box, spec in zip(cols, pair):
            with col_box:
                with st.container(border=True):
                    h1, h2 = st.columns([5, 1])
                    h1.markdown(f"**{spec.title}**")
                    if h2.button(
                        "",
                        icon=":material/close:",
                        key=f"unpin_{spec.chart_id}",
                        help="Remove chart",
                    ):
                        st.session_state["charts"] = [
                            c for c in charts if c.chart_id != spec.chart_id
                        ]
                        sync_session_contract()
                        st.rerun()
                    try:
                        fig, warnings = build_chart(filtered_df, spec, column_types)
                        for warn in warnings:
                            st.info(warn, icon=":material/info:")
                        st.plotly_chart(
                            style_figure_for_ui(fig, height=340, show_title=False),
                            width="stretch",
                            key=f"dash_chart_{spec.chart_id}",
                        )
                    except PyBIError as exc:
                        st.warning(f"Unable to render chart: {exc}", icon=":material/warning:")


def render_canvas_workspace() -> None:
    """Render Workspace 2 (Visual Explorer & Interactive Dashboard)."""
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    column_types: dict[str, str] = st.session_state.get("column_types", {})
    if cleaned_df is None:
        st.info("Load a dataset in **1. Data & Prep** first to explore KPIs and visualizations.")
        return

    filtered_df = render_filter_sidebar(cleaned_df, column_types)
    if filtered_df.empty:
        st.warning(
            "0 records match current filters. Try widening or resetting your slicers in the sidebar.",
            icon=":material/warning:",
        )

    bar_left, bar_right = st.columns([3, 1.2], vertical_alignment="center")
    with bar_left:
        section_header(
            "bar_chart",
            "Visual Explorer & Interactive Dashboard",
            subtitle="Slice records dynamically, customize visuals, or auto-generate an executive view in one click.",
        )
    with bar_right:
        if st.button(
            "Auto-Generate Dashboard",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
            key="auto_generate_dashboard_btn",
            disabled=filtered_df.empty,
        ):
            try:
                auto_bundle = generate_auto_dashboard(filtered_df, column_types)
                st.session_state["kpis"] = auto_bundle["kpis"]
                st.session_state["charts"] = auto_bundle["charts"]
                st.session_state["auto_narrative"] = auto_bundle["narrative"]
                sync_session_contract()
                st.rerun()
            except PyBIError as exc:
                st.error(f"Auto-dashboard failed: {exc}", icon=":material/warning:")

    columns = list(cleaned_df.columns)
    left_col, right_col = st.columns([1, 2.2], gap="large")

    with left_col:
        draft_spec = _render_builder_panel(filtered_df, columns, column_types)

    with right_col:
        section_header("activity", "Executive KPI Strip")
        render_kpi_cards(filtered_df, st.session_state.get("kpis", []))
        _render_live_preview(filtered_df, draft_spec, column_types)
        _render_smart_narrative_card(filtered_df, column_types)
        _render_pinned_dashboard(filtered_df, column_types)
