"""Workspace 2: Visual Explorer, Interactive KPI Strip & Multi-Chart BI Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.auto_bi import generate_auto_dashboard, generate_smart_narrative
from core.contracts import (
    AggregationType,
    ChartSpec,
    ChartType,
    FilterSpec,
    KPIAggregationType,
    KPISpec,
)
from core.exceptions import PyBIError
from core.filter_engine import apply_filters
from core.nl_copilot import (
    ENGINE_NVIDIA,
    get_suggested_prompts,
    parse_natural_language_query,
)
from core.stream_engine import (
    build_live_stream_figure,
    detect_stream_anomalies,
    prepare_stream_frame,
    slice_stream_window,
)
from core.viz_engine import build_chart
from ui.components.chart_theme import style_figure_for_ui
from ui.components.filter_sidebar import render_filter_sidebar
from ui.components.icons import get_svg_icon, section_header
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


def _apply_copilot_filters(
    cleaned_df: pd.DataFrame,
    parsed_filters: list[FilterSpec],
) -> None:
    """Merge Copilot-parsed FilterSpecs into active session filters and reset slicer widgets."""
    existing_by_col = {
        flt.column: flt for flt in st.session_state.get("filters", [])
    }
    for flt in parsed_filters:
        existing_by_col[flt.column] = flt
    merged = list(existing_by_col.values())

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("filter_widget_"):
            del st.session_state[key]

    st.session_state["filters"] = merged
    try:
        st.session_state["filtered_df"] = apply_filters(cleaned_df, merged)
    except PyBIError as exc:
        st.warning(f"Filter application warning: {exc}", icon=":material/warning:")
    sync_session_contract()


def _render_copilot_result(
    result: dict[str, object],
    cleaned_df: pd.DataFrame,
) -> None:
    """Render parsed Copilot engine badge, explanation, chart preview, and action buttons."""
    engine = str(result.get("engine", "Offline Semantic Engine"))
    is_nvidia = engine == ENGINE_NVIDIA
    badge_color = "#34D399" if is_nvidia else "#60A5FA"
    badge_bg = "rgba(16,185,129,0.14)" if is_nvidia else "rgba(59,130,246,0.14)"
    badge_border = "rgba(16,185,129,0.38)" if is_nvidia else "rgba(59,130,246,0.38)"
    badge_icon = get_svg_icon("sparkles" if is_nvidia else "cpu", size=13, color=badge_color)

    st.markdown(
        f"""
        <div style="display:inline-flex;align-items:center;gap:0.4rem;
                    padding:0.25rem 0.7rem;border-radius:999px;margin:0.25rem 0 0.45rem;
                    border:1px solid {badge_border};background:{badge_bg};
                    color:#E5E7EB;font-size:0.78rem;font-weight:600;">
            {badge_icon}
            <span>{engine}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(str(result.get("explanation", "")))

    for warn in result.get("warnings") or []:  # type: ignore[union-attr]
        st.warning(str(warn), icon=":material/warning:")

    preview_fig = result.get("preview_figure")
    if preview_fig is not None:
        st.plotly_chart(
            style_figure_for_ui(preview_fig, height=340, show_title=True),  # type: ignore[arg-type]
            width="stretch",
            key="copilot_preview_chart",
        )

    chart_spec = result.get("chart_spec")
    parsed_filters: list[FilterSpec] = list(result.get("filters") or [])  # type: ignore[arg-type]
    if chart_spec is not None or parsed_filters:
        a1, a2, _ = st.columns([1.4, 1.4, 1.2])
        if chart_spec is not None and a1.button(
            "Pin Chart to Dashboard",
            icon=":material/push_pin:",
            type="primary",
            width="stretch",
            key="copilot_pin_chart_btn",
        ):
            pinned = [*st.session_state.get("charts", []), chart_spec]
            st.session_state["charts"] = pinned
            sync_session_contract()
            st.rerun()

        if parsed_filters and a2.button(
            f"Apply Parsed Filters ({len(parsed_filters)})",
            icon=":material/filter_alt:",
            width="stretch",
            key="copilot_apply_filters_btn",
        ):
            _apply_copilot_filters(cleaned_df, parsed_filters)
            st.rerun()


def _render_copilot_card(
    cleaned_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render the Talk to Your Data Natural Language Copilot card above the Dashboard Grid."""
    with st.container(border=True):
        section_header(
            "message_square",
            "Talk to Your Data Copilot",
            subtitle="Ask in plain English or French to generate charts and filters",
            level="card",
        )

        pending = st.session_state.pop("_copilot_pending_query", None)
        if pending is not None:
            st.session_state["copilot_query_input"] = pending
            st.session_state["copilot_query"] = pending

        q_col, btn_col = st.columns([3.6, 1.2], vertical_alignment="bottom")
        query_text = q_col.text_input(
            "Ask a question about your dataset",
            value=st.session_state.get("copilot_query", ""),
            placeholder="e.g., Bar chart of average metric by category, trend over time, or top 5 groups...",
            key="copilot_query_input",
            label_visibility="collapsed",
        )
        ask_clicked = btn_col.button(
            "Ask Copilot",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
            key="copilot_ask_btn",
        )

        with st.expander("Engine Settings", icon=":material/tune:", expanded=False):
            st.caption(
                "Offline Semantic Engine is active by default (zero external dependencies, "
                "zero data leaves your machine). Optionally enter an NVIDIA NIM API key "
                "(`nvidia/nemotron-3.5-super-vl-120b-a12b`) for schema-only LLM parsing "
                "with automatic offline fallback."
            )
            api_key = st.text_input(
                "Optional NVIDIA API Key (build.nvidia.com)",
                type="password",
                placeholder="Paste NVIDIA NIM API key (nvapi-...)",
                help="Only column names, logical types, and sample categorical labels are sent — never raw dataset rows.",
                key="copilot_nvidia_api_key",
            )

        suggestions = get_suggested_prompts(cleaned_df, column_types)
        triggered_query: str | None = None
        if suggestions:
            st.caption("Suggested prompts")
            for start in range(0, len(suggestions), 2):
                pair = suggestions[start : start + 2]
                p_cols = st.columns(len(pair))
                for idx, (col_box, prompt_text) in enumerate(zip(p_cols, pair)):
                    if col_box.button(
                        prompt_text,
                        key=f"copilot_suggest_{start + idx}",
                        width="stretch",
                    ):
                        triggered_query = prompt_text

        target_df = filtered_df if not filtered_df.empty else cleaned_df
        if triggered_query is not None:
            st.session_state["_copilot_pending_query"] = triggered_query
            st.session_state["copilot_query"] = triggered_query
            try:
                st.session_state["copilot_last_result"] = parse_natural_language_query(
                    triggered_query, target_df, column_types, api_key=api_key or None
                )
            except PyBIError as exc:
                st.error(f"Copilot error: {exc}", icon=":material/warning:")
            st.rerun()
        elif ask_clicked:
            st.session_state["copilot_query"] = query_text
            try:
                st.session_state["copilot_last_result"] = parse_natural_language_query(
                    query_text, target_df, column_types, api_key=api_key or None
                )
            except PyBIError as exc:
                st.error(f"Copilot error: {exc}", icon=":material/warning:")

        last_result = st.session_state.get("copilot_last_result")
        if last_result is not None:
            st.divider()
            _render_copilot_result(last_result, cleaned_df)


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


def _render_stream_viewport_body(
    stream_df: pd.DataFrame,
    x_col: str | None,
    metric_col: str,
    window_size: int,
    batch_size: int,
    z_threshold: float,
) -> None:
    """Render ticking telemetry KPIs, anomaly banner, scrolling chart, and anomaly log."""
    total_rows = len(stream_df)
    cursor = int(st.session_state.get("stream_cursor", 0))
    if cursor <= 0 or cursor > total_rows:
        cursor = min(window_size, total_rows)
        st.session_state["stream_cursor"] = cursor

    reached_end = False
    if st.session_state.get("stream_running", False):
        cursor = min(total_rows, cursor + batch_size)
        st.session_state["stream_cursor"] = cursor
        if cursor >= total_rows:
            st.session_state["stream_running"] = False
            reached_end = True

    window_df = slice_stream_window(stream_df, cursor, window_size)
    anom = detect_stream_anomalies(window_df, metric_col, z_threshold=z_threshold)

    k1, k2, k3, k4 = st.columns(4)
    latest_val = anom["latest_value"]
    latest_z = anom["latest_zscore"]
    win_mean = anom["window_mean"]
    win_std = anom["window_std"]
    progress_pct = (cursor / total_rows * 100.0) if total_rows > 0 else 0.0

    with k1:
        with st.container(border=True):
            st.metric(
                label="Latest Value",
                value=f"{latest_val:,.2f}" if latest_val is not None else "N/A",
                delta=f"z = {latest_z:+.2f}" if latest_z is not None else "warming up",
                delta_color="inverse" if anom["latest_is_anomaly"] else "off",
            )
    with k2:
        with st.container(border=True):
            st.metric(
                label="Window Mean",
                value=f"{win_mean:,.2f}" if win_mean is not None else "N/A",
                delta=f"std {win_std:,.2f}" if win_std is not None else "n/a",
                delta_color="off",
            )
    with k3:
        with st.container(border=True):
            st.metric(
                label="Stream Progress",
                value=f"{cursor:,} / {total_rows:,}",
                delta=f"{progress_pct:.0f}%",
                delta_color="off",
            )
    with k4:
        with st.container(border=True):
            st.metric(
                label="Detected Anomalies",
                value=f"{anom['anomaly_count']:,}",
                delta="Spike Alert" if anom["latest_is_anomaly"] else "Nominal",
                delta_color="inverse" if anom["latest_is_anomaly"] else "off",
            )

    if anom["latest_is_anomaly"]:
        st.warning(
            f"Anomaly spike detected on latest observation: `{metric_col}` = "
            f"{latest_val:,.2f} (z = {latest_z:+.2f}, threshold +/-{z_threshold:.1f}).",
            icon=":material/warning:",
        )
    else:
        status_icon = get_svg_icon("activity", size=14, color="#34D399")
        st.markdown(
            f"""
            <div style="display:inline-flex;align-items:center;gap:0.45rem;
                        padding:0.35rem 0.85rem;border-radius:999px;margin:0.25rem 0 0.65rem;
                        border:1px solid rgba(16,185,129,0.35);
                        background:rgba(16,185,129,0.12);color:#A7F3D0;
                        font-size:0.82rem;font-weight:600;">
                {status_icon}
                <span>Telemetry Nominal &middot; Latest value within +/-{z_threshold:.1f} sigma bounds</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if reached_end or (cursor >= total_rows and not st.session_state.get("stream_running", False)):
        st.info(
            "Stream playback reached the end of the active dataset. Click Reset to replay.",
            icon=":material/check_circle:",
        )

    with st.container(border=True):
        section_header(
            "radio",
            f"Live Telemetry Radar — {metric_col}",
            subtitle=f"Trailing {len(window_df)} rows · Z-Score threshold +/-{z_threshold:.1f}",
            level="card",
        )
        fig = build_live_stream_figure(window_df, x_col, metric_col, anom)
        st.plotly_chart(
            style_figure_for_ui(fig, height=400, show_title=False),
            width="stretch",
            key="live_stream_chart",
        )

    with st.expander(
        f"Recent Anomaly Log ({anom['anomaly_count']} in active window)",
        icon=":material/warning:",
    ):
        anom_rows: pd.DataFrame = anom["anomaly_rows"]
        if anom_rows.empty:
            st.caption("No anomalies detected inside the active sliding window.")
        else:
            st.dataframe(anom_rows, width="stretch", hide_index=True)


@st.fragment(run_every=1.0)
def _render_live_ticking_viewport(
    stream_df: pd.DataFrame,
    x_col: str | None,
    metric_col: str,
    window_size: int,
    batch_size: int,
    z_threshold: float,
) -> None:
    """Auto-ticking fragment refreshing the live stream every 1.0 second while running."""
    _render_stream_viewport_body(
        stream_df, x_col, metric_col, window_size, batch_size, z_threshold
    )


@st.fragment
def _render_paused_viewport(
    stream_df: pd.DataFrame,
    x_col: str | None,
    metric_col: str,
    window_size: int,
    batch_size: int,
    z_threshold: float,
) -> None:
    """Paused fragment rendering the current stream window without background ticks."""
    _render_stream_viewport_body(
        stream_df, x_col, metric_col, window_size, batch_size, z_threshold
    )


def _render_live_stream_mode(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render Live Stream Mode control bar and anomaly radar viewport."""
    if filtered_df.empty:
        st.warning(
            "Cannot start Live Stream Mode with 0 matching records. Adjust or reset filters.",
            icon=":material/warning:",
        )
        return

    numeric_cols = [str(c) for c in filtered_df.columns if column_types.get(str(c)) == "numeric"]
    if not numeric_cols:
        st.warning(
            "Live Stream Mode requires at least one numeric column for anomaly detection.",
            icon=":material/warning:",
        )
        return

    datetime_cols = [str(c) for c in filtered_df.columns if column_types.get(str(c)) == "datetime"]
    x_options = [*datetime_cols, "(Sequential Index)"]

    with st.container(border=True):
        section_header("sliders", "Live Telemetry Stream Controls", level="card")
        c1, c2, c3, c4, c5 = st.columns([1.4, 1.4, 1.1, 1.0, 1.1])
        metric_col = c1.selectbox("Metric", options=numeric_cols, key="stream_widget_metric")
        x_choice = c2.selectbox("Time / X-Axis", options=x_options, key="stream_widget_x")
        selected_x = None if x_choice == "(Sequential Index)" else x_choice

        max_win = max(10, min(200, len(filtered_df)))
        default_win = min(int(st.session_state.get("stream_window_size", 40)), max_win)
        window_size = int(
            c3.slider(
                "Window Size",
                min_value=5,
                max_value=max_win,
                value=max(5, default_win),
                key="stream_widget_win",
            )
        )
        batch_size = int(
            c4.slider(
                "Rows / Tick",
                min_value=1,
                max_value=20,
                value=int(st.session_state.get("stream_batch_size", 3)),
                key="stream_widget_batch",
            )
        )
        z_threshold = float(
            c5.slider(
                "Z-Score Threshold",
                min_value=1.5,
                max_value=4.0,
                value=float(st.session_state.get("stream_z_threshold", 2.5)),
                step=0.1,
                key="stream_widget_z",
            )
        )
        st.session_state["stream_window_size"] = window_size
        st.session_state["stream_batch_size"] = batch_size
        st.session_state["stream_z_threshold"] = z_threshold

        try:
            stream_df = prepare_stream_frame(filtered_df, column_types, time_col=selected_x)
        except PyBIError as exc:
            st.error(f"Stream preparation error: {exc}", icon=":material/warning:")
            return

        b1, b2, b3, _ = st.columns([1, 1, 1, 3])
        is_running = bool(st.session_state.get("stream_running", False))
        if b1.button(
            "Start",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            disabled=is_running,
            key="stream_btn_start",
        ):
            cur = int(st.session_state.get("stream_cursor", 0))
            if cur >= len(stream_df) or cur <= 0:
                st.session_state["stream_cursor"] = min(max(10, batch_size), len(stream_df))
            st.session_state["stream_running"] = True
            st.rerun()
        if b2.button(
            "Pause",
            icon=":material/pause:",
            width="stretch",
            disabled=not is_running,
            key="stream_btn_pause",
        ):
            st.session_state["stream_running"] = False
            st.rerun()
        if b3.button(
            "Reset",
            icon=":material/restart_alt:",
            width="stretch",
            key="stream_btn_reset",
        ):
            st.session_state["stream_running"] = False
            st.session_state["stream_cursor"] = min(max(10, batch_size), len(stream_df))
            st.rerun()

    try:
        if st.session_state.get("stream_running", False):
            _render_live_ticking_viewport(
                stream_df, selected_x, metric_col, window_size, batch_size, z_threshold
            )
        else:
            _render_paused_viewport(
                stream_df, selected_x, metric_col, window_size, batch_size, z_threshold
            )
    except PyBIError as exc:
        st.error(f"Stream viewport error: {exc}", icon=":material/warning:")


def render_canvas_workspace() -> None:
    """Render Workspace 2 (Visual Explorer, Interactive Dashboard & Live Stream Mode)."""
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

    bar_left, bar_mid, bar_right = st.columns([2.6, 1.0, 1.2], vertical_alignment="center")
    with bar_left:
        section_header(
            "radio" if st.session_state.get("stream_enabled") else "bar_chart",
            "Live Telemetry & Anomaly Radar"
            if st.session_state.get("stream_enabled")
            else "Visual Explorer & Interactive Dashboard",
            subtitle=(
                "Real-time sliding-window telemetry playback with live z-score spike detection."
                if st.session_state.get("stream_enabled")
                else "Slice records dynamically, customize visuals, or auto-generate an executive view in one click."
            ),
        )
    with bar_mid:
        live_mode = st.toggle("Live Stream Mode", key="stream_enabled")
    with bar_right:
        if not live_mode and st.button(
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

    if live_mode:
        _render_live_stream_mode(filtered_df, column_types)
        return

    columns = list(cleaned_df.columns)
    left_col, right_col = st.columns([1, 2.2], gap="large")

    with left_col:
        draft_spec = _render_builder_panel(filtered_df, columns, column_types)

    with right_col:
        section_header("activity", "Executive KPI Strip")
        render_kpi_cards(filtered_df, st.session_state.get("kpis", []))
        _render_live_preview(filtered_df, draft_spec, column_types)
        _render_smart_narrative_card(filtered_df, column_types)
        _render_copilot_card(cleaned_df, filtered_df, column_types)
        _render_pinned_dashboard(filtered_df, column_types)
