"""Workspace 2: Visual Explorer, Interactive KPI Strip & Multi-Chart BI Dashboard."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import streamlit as st

from core.auto_bi import generate_auto_dashboard, generate_smart_narrative
from core.canvas_layout import (
    cycle_chart_height,
    move_chart_in_list,
    pack_dashboard_rows,
    toggle_chart_width,
)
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
    ENGINE_CLAUDE,
    ENGINE_GEMINI,
    ENGINE_NVIDIA,
    PROVIDER_DEFAULT_MODELS,
    PROVIDER_DISPLAY_NAMES,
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
from ui.i18n import t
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
        section_header("sliders", t("canvas_controls_title"), level="card")
        tab_chart, tab_kpi = st.tabs([t("canvas_tab_chart"), t("canvas_tab_kpi")])

        with tab_chart:
            chart_type = st.selectbox(t("canvas_chart_type"), options=list(CHART_TYPES), key="viz_type")
            none_opt = ["(None)"] + columns
            x_choice = st.selectbox(
                t("canvas_x_axis"),
                options=none_opt if chart_type == "heatmap" else columns,
                key="viz_x",
            )
            y_choice = st.selectbox(t("canvas_y_axis"), options=none_opt, key="viz_y")
            color_choice = st.selectbox(t("canvas_color_group"), options=none_opt, key="viz_color")
            agg = st.selectbox(t("canvas_aggregation"), options=list(CHART_AGGS), index=1, key="viz_agg")
            default_title = f"{chart_type.title()}: {x_choice}" + (
                f" vs {y_choice}" if y_choice != "(None)" else ""
            )
            title = st.text_input(t("canvas_chart_title"), value=default_title, key="viz_title")

            c_bins, c_topn = st.columns(2)
            nbins = c_bins.number_input(
                t("canvas_bins"), min_value=5, max_value=100, value=20, key="viz_bins"
            )
            top_n_val = c_topn.number_input(
                t("canvas_top_n"), min_value=0, max_value=100, value=0, key="viz_topn"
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
                t("canvas_pin_chart_btn"),
                icon=":material/push_pin:",
                type="primary",
                width="stretch",
                disabled=not can_pin,
            ):
                pinned = [*st.session_state.get("charts", []), draft_spec]
                st.session_state["charts"] = pinned
                sync_session_contract()
                st.success(t("canvas_pinned_success", title=draft_spec.title))
                st.rerun()

        with tab_kpi:
            kpi_col = st.selectbox(t("data_col_label"), options=columns, key="kpi_builder_col")
            kpi_agg = st.selectbox(t("canvas_aggregation"), options=list(KPI_AGGS), key="kpi_builder_agg")
            default_kpi_title = f"{kpi_agg.title()} of {kpi_col}"
            kpi_title = st.text_input(t("canvas_kpi_title_input"), value=default_kpi_title, key="kpi_builder_title")
            c_pre, c_suf = st.columns(2)
            prefix = c_pre.text_input(t("canvas_kpi_prefix"), value="", key="kpi_builder_prefix")
            suffix = c_suf.text_input(t("canvas_kpi_suffix"), value="", key="kpi_builder_suffix")

            if st.button(
                t("canvas_add_kpi_btn"),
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
                    st.error(t("canvas_invalid_kpi", error=exc))

    return draft_spec


def _render_live_preview(
    filtered_df: pd.DataFrame,
    draft_spec: ChartSpec,
    column_types: dict[str, str],
) -> None:
    """Render live preview card for the currently configured ChartSpec."""
    with st.container(border=True):
        section_header("bar_chart", t("canvas_live_preview_title"), level="card")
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
            st.warning(t("canvas_chart_compat_notice", error=exc), icon=":material/warning:")


def _render_smart_narrative_card(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render deterministic executive narrative takeaways above the dashboard grid."""
    try:
        bullets = generate_smart_narrative(filtered_df, column_types)
    except PyBIError as exc:
        st.warning(t("canvas_narrative_unavail", error=exc), icon=":material/warning:")
        return

    with st.container(border=True):
        section_header("sparkles", t("canvas_narrative_title"), level="card")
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
    is_light = st.session_state.get("ui_theme", "dark") == "light"
    badge_styles = {
        ENGINE_NVIDIA: ("#10B981", "rgba(16,185,129,0.14)", "rgba(16,185,129,0.38)", "sparkles"),
        ENGINE_GEMINI: ("#38BDF8", "rgba(56,189,248,0.14)", "rgba(56,189,248,0.38)", "sparkles"),
        ENGINE_CLAUDE: ("#F97316", "rgba(249,115,22,0.14)", "rgba(249,115,22,0.38)", "sparkles"),
    }
    badge_color, badge_bg, badge_border, icon_key = badge_styles.get(
        engine,
        ("#0284C7" if is_light else "#38BDF8", "rgba(56,189,248,0.12)", "rgba(56,189,248,0.32)", "cpu"),
    )
    badge_text_color = "#0F172A" if is_light else "#E5E7EB"
    badge_icon = get_svg_icon(icon_key, size=13, color=badge_color)

    st.markdown(
        f"""
        <div style="display:inline-flex;align-items:center;gap:0.4rem;
                    padding:0.25rem 0.7rem;border-radius:999px;margin:0.25rem 0 0.45rem;
                    border:1px solid {badge_border};background:{badge_bg};
                    color:{badge_text_color};font-size:0.78rem;font-weight:600;">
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
            t("canvas_pin_chart_btn"),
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
            t("canvas_copilot_apply_filters", count=len(parsed_filters)),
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
            t("canvas_copilot_title"),
            subtitle=t("canvas_copilot_subtitle"),
            level="card",
        )

        pending = st.session_state.pop("_copilot_pending_query", None)
        if pending is not None:
            st.session_state["copilot_query_input"] = pending
            st.session_state["copilot_query"] = pending

        q_col, btn_col = st.columns([3.6, 1.2], vertical_alignment="bottom")
        query_text = q_col.text_input(
            t("canvas_copilot_title"),
            value=st.session_state.get("copilot_query", ""),
            placeholder=t("canvas_copilot_placeholder"),
            key="copilot_query_input",
            label_visibility="collapsed",
        )
        ask_clicked = btn_col.button(
            t("canvas_copilot_ask_btn"),
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
            key="copilot_ask_btn",
        )

        provider = str(st.session_state.get("copilot_provider", "offline"))
        api_key = str(st.session_state.get("copilot_api_key", ""))
        custom_model = str(st.session_state.get("copilot_model", ""))
        provider_label = PROVIDER_DISPLAY_NAMES.get(provider, provider)
        active_model = custom_model or PROVIDER_DEFAULT_MODELS.get(provider, "")
        model_suffix = f" (`{active_model}`)" if active_model else ""
        st.caption(
            t("canvas_copilot_active_engine", provider=provider_label, model_suffix=model_suffix)
        )

        suggestions = get_suggested_prompts(cleaned_df, column_types)
        triggered_query: str | None = None
        if suggestions:
            st.caption(t("canvas_copilot_suggestions"))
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
                    triggered_query,
                    target_df,
                    column_types,
                    api_key=api_key or None,
                    provider=provider,
                    model=custom_model or None,
                )
            except PyBIError as exc:
                st.error(t("canvas_copilot_error", error=exc), icon=":material/warning:")
            st.rerun()
        elif ask_clicked:
            st.session_state["copilot_query"] = query_text
            try:
                st.session_state["copilot_last_result"] = parse_natural_language_query(
                    query_text,
                    target_df,
                    column_types,
                    api_key=api_key or None,
                    provider=provider,
                    model=custom_model or None,
                )
            except PyBIError as exc:
                st.error(t("canvas_copilot_error", error=exc), icon=":material/warning:")

        last_result = st.session_state.get("copilot_last_result")
        if last_result is not None:
            st.divider()
            _render_copilot_result(last_result, cleaned_df)


def _height_preset_label(height: int) -> str:
    """Return a compact human-readable height label for toolbar tooltips."""
    if height <= 320:
        return f"Compact ({height}px)"
    if height <= 410:
        return f"Standard ({height}px)"
    return f"Tall ({height}px)"


def _cb_move_chart(idx: int, direction: Literal[-1, 1]) -> None:
    """Callback to reorder a pinned chart prior to the next render pass."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    st.session_state["charts"] = move_chart_in_list(charts, idx, direction)
    sync_session_contract()


def _cb_toggle_width(idx: int) -> None:
    """Callback to toggle a pinned chart between Half (1) and Full (2) width."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    st.session_state["charts"] = toggle_chart_width(charts, idx)
    sync_session_contract()


def _cb_cycle_height(idx: int) -> None:
    """Callback to cycle a pinned chart's height preset."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    st.session_state["charts"] = cycle_chart_height(charts, idx)
    sync_session_contract()


def _cb_remove_chart(chart_id: str) -> None:
    """Callback to remove a pinned chart by its identifier."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    st.session_state["charts"] = [c for c in charts if c.chart_id != chart_id]
    sync_session_contract()


def _render_pinned_chart_card(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
    charts: list[ChartSpec],
    idx: int,
    spec: ChartSpec,
) -> None:
    """Render a single pinned dashboard card with interactive layout controls."""
    is_full = spec.col_span == 2
    col_ratios = [5.4, 0.6, 0.6, 0.6, 0.6, 0.6] if is_full else [3.2, 0.72, 0.72, 0.72, 0.72, 0.72]

    with st.container(border=True):
        h_title, b_prev, b_next, b_width, b_height, b_close = st.columns(
            col_ratios, gap="small", vertical_alignment="center"
        )
        h_title.markdown(f"**{spec.title}**")

        b_prev.button(
            "",
            icon=":material/arrow_back:",
            key=f"move_prev_{spec.chart_id}",
            help=t("canvas_move_earlier"),
            disabled=(idx == 0),
            on_click=_cb_move_chart,
            args=(idx, -1),
        )
        b_next.button(
            "",
            icon=":material/arrow_forward:",
            key=f"move_next_{spec.chart_id}",
            help=t("canvas_move_later"),
            disabled=(idx == len(charts) - 1),
            on_click=_cb_move_chart,
            args=(idx, 1),
        )
        b_width.button(
            "",
            icon=":material/close_fullscreen:" if is_full else ":material/open_in_full:",
            key=f"toggle_width_{spec.chart_id}",
            help=t("canvas_half_width") if is_full else t("canvas_full_width"),
            on_click=_cb_toggle_width,
            args=(idx,),
        )
        b_height.button(
            "",
            icon=":material/height:",
            key=f"cycle_height_{spec.chart_id}",
            help=t("canvas_cycle_height", label=_height_preset_label(spec.height)),
            on_click=_cb_cycle_height,
            args=(idx,),
        )
        b_close.button(
            "",
            icon=":material/close:",
            key=f"unpin_{spec.chart_id}",
            help=t("canvas_remove_chart"),
            on_click=_cb_remove_chart,
            args=(spec.chart_id,),
        )

        try:
            fig, warnings = build_chart(filtered_df, spec, column_types)
            for warn in warnings:
                st.info(warn, icon=":material/info:")
            st.plotly_chart(
                style_figure_for_ui(fig, height=spec.height, show_title=False),
                width="stretch",
                key=f"dash_chart_{spec.chart_id}",
            )
        except PyBIError as exc:
            st.warning(t("canvas_render_error", error=exc), icon=":material/warning:")


def _render_pinned_dashboard(
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render all pinned charts in a resizable, reorderable 2-column canvas grid."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    if not charts:
        st.info(t("canvas_grid_empty"))
        return

    noun = t("canvas_chart_singular") if len(charts) == 1 else t("canvas_chart_plural")
    section_header(
        "layout_grid",
        t("canvas_grid_title", count=len(charts), noun=noun),
        subtitle=t("canvas_grid_subtitle"),
    )
    rows = pack_dashboard_rows(charts)
    for row in rows:
        if len(row) == 1 and row[0][1].col_span == 2:
            idx, spec = row[0]
            _render_pinned_chart_card(filtered_df, column_types, charts, idx, spec)
        else:
            cols = st.columns(2, gap="medium")
            for col_box, (idx, spec) in zip(cols, row):
                with col_box:
                    _render_pinned_chart_card(filtered_df, column_types, charts, idx, spec)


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
                label=t("stream_latest_val"),
                value=f"{latest_val:,.2f}" if latest_val is not None else "N/A",
                delta=f"z = {latest_z:+.2f}" if latest_z is not None else "warming up",
                delta_color="inverse" if anom["latest_is_anomaly"] else "off",
            )
    with k2:
        with st.container(border=True):
            st.metric(
                label=t("stream_win_mean"),
                value=f"{win_mean:,.2f}" if win_mean is not None else "N/A",
                delta=f"std {win_std:,.2f}" if win_std is not None else "n/a",
                delta_color="off",
            )
    with k3:
        with st.container(border=True):
            st.metric(
                label=t("stream_progress"),
                value=f"{cursor:,} / {total_rows:,}",
                delta=f"{progress_pct:.0f}%",
                delta_color="off",
            )
    with k4:
        with st.container(border=True):
            st.metric(
                label=t("stream_anomalies"),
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
        is_light = st.session_state.get("ui_theme", "dark") == "light"
        nom_color = "#065F46" if is_light else "#A7F3D0"
        status_icon = get_svg_icon("activity", size=14, color="#10B981")
        st.markdown(
            f"""
            <div style="display:inline-flex;align-items:center;gap:0.45rem;
                        padding:0.35rem 0.85rem;border-radius:999px;margin:0.25rem 0 0.65rem;
                        border:1px solid rgba(16,185,129,0.35);
                        background:rgba(16,185,129,0.12);color:{nom_color};
                        font-size:0.82rem;font-weight:600;">
                {status_icon}
                <span>{t("stream_nominal_pill", z=f"{z_threshold:.1f}")}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if reached_end or (cursor >= total_rows and not st.session_state.get("stream_running", False)):
        st.info(t("stream_end_notice"), icon=":material/check_circle:")

    with st.container(border=True):
        section_header(
            "radio",
            t("stream_radar_title", metric=metric_col),
            subtitle=t("stream_radar_subtitle", rows=len(window_df), z=f"{z_threshold:.1f}"),
            level="card",
        )
        fig = build_live_stream_figure(window_df, x_col, metric_col, anom)
        st.plotly_chart(
            style_figure_for_ui(fig, height=400, show_title=False),
            width="stretch",
            key="live_stream_chart",
        )

    with st.expander(
        t("stream_anomaly_log", count=anom["anomaly_count"]),
        icon=":material/warning:",
    ):
        anom_rows: pd.DataFrame = anom["anomaly_rows"]
        if anom_rows.empty:
            st.caption(t("stream_no_anomalies"))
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
        st.warning(t("stream_zero_rows"), icon=":material/warning:")
        return

    numeric_cols = [str(c) for c in filtered_df.columns if column_types.get(str(c)) == "numeric"]
    if not numeric_cols:
        st.warning(t("stream_no_numeric"), icon=":material/warning:")
        return

    datetime_cols = [str(c) for c in filtered_df.columns if column_types.get(str(c)) == "datetime"]
    x_options = [*datetime_cols, "(Sequential Index)"]

    with st.container(border=True):
        section_header("sliders", t("stream_controls_title"), level="card")
        c1, c2, c3, c4, c5 = st.columns([1.4, 1.4, 1.1, 1.0, 1.1])
        metric_col = c1.selectbox(t("stream_metric"), options=numeric_cols, key="stream_widget_metric")
        x_choice = c2.selectbox(t("stream_x_axis"), options=x_options, key="stream_widget_x")
        selected_x = None if x_choice == "(Sequential Index)" else x_choice

        max_win = max(10, min(200, len(filtered_df)))
        default_win = min(int(st.session_state.get("stream_window_size", 40)), max_win)
        window_size = int(
            c3.slider(
                t("stream_window_size"),
                min_value=5,
                max_value=max_win,
                value=max(5, default_win),
                key="stream_widget_win",
            )
        )
        batch_size = int(
            c4.slider(
                t("stream_batch_size"),
                min_value=1,
                max_value=20,
                value=int(st.session_state.get("stream_batch_size", 3)),
                key="stream_widget_batch",
            )
        )
        z_threshold = float(
            c5.slider(
                t("stream_z_threshold"),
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
            t("stream_start_btn"),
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
            t("stream_pause_btn"),
            icon=":material/pause:",
            width="stretch",
            disabled=not is_running,
            key="stream_btn_pause",
        ):
            st.session_state["stream_running"] = False
            st.rerun()
        if b3.button(
            t("stream_reset_btn"),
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
        st.info(t("canvas_empty_dataset"))
        return

    filtered_df = render_filter_sidebar(cleaned_df, column_types)
    if filtered_df.empty:
        st.warning(t("canvas_zero_rows"), icon=":material/warning:")

    bar_left, bar_mid, bar_right = st.columns([2.6, 1.0, 1.2], vertical_alignment="center")
    with bar_left:
        section_header(
            "radio" if st.session_state.get("stream_enabled") else "bar_chart",
            t("canvas_stream_title")
            if st.session_state.get("stream_enabled")
            else t("canvas_title"),
            subtitle=(
                t("canvas_stream_subtitle")
                if st.session_state.get("stream_enabled")
                else t("canvas_subtitle")
            ),
        )
    with bar_mid:
        live_mode = st.toggle(t("canvas_live_toggle"), key="stream_enabled")
    with bar_right:
        if not live_mode and st.button(
            t("canvas_auto_gen_btn"),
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
                st.error(t("canvas_auto_gen_error", error=exc), icon=":material/warning:")

    if live_mode:
        _render_live_stream_mode(filtered_df, column_types)
        return

    columns = list(cleaned_df.columns)
    left_col, right_col = st.columns([1, 2.2], gap="large")

    with left_col:
        draft_spec = _render_builder_panel(filtered_df, columns, column_types)

    with right_col:
        section_header("activity", t("canvas_kpi_strip_title"))
        render_kpi_cards(filtered_df, st.session_state.get("kpis", []))
        _render_live_preview(filtered_df, draft_spec, column_types)
        _render_smart_narrative_card(filtered_df, column_types)
        _render_copilot_card(cleaned_df, filtered_df, column_types)
        _render_pinned_dashboard(filtered_df, column_types)
