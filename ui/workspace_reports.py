"""Workspace 3: Portable JSON Report Builder, Compatibility Validator & Data Export."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.auto_bi import generate_smart_narrative
from core.contracts import ChartSpec, KPISpec, ReportConfig
from core.data_cleaner import compute_cleaning_delta
from core.exceptions import PyBIError
from core.html_exporter import build_interactive_html_report
from core.persistence import (
    deserialize_report_config,
    export_dataframe_csv,
    serialize_report_config,
    validate_report_compatibility,
)
from ui.components.icons import section_header
from ui.state_manager import recompute_pipeline_state, sync_session_contract


def _swap_items(items: list[Any], idx_a: int, idx_b: int) -> list[Any]:
    """Return a reordered list with two adjacent elements swapped."""
    updated = list(items)
    updated[idx_a], updated[idx_b] = updated[idx_b], updated[idx_a]
    return updated


def _render_kpi_manager() -> None:
    """Allow renaming, reordering, and deleting configured KPIs."""
    kpis: list[KPISpec] = st.session_state.get("kpis", [])
    st.markdown("**Configured KPI Cards**")
    if not kpis:
        st.caption("No KPI cards configured yet.")
        return

    for idx, kpi in enumerate(kpis):
        c_title, c_meta, c_up, c_dn, c_del = st.columns([3, 2, 0.7, 0.7, 0.7])
        new_title = c_title.text_input(
            "Title",
            value=kpi.title,
            key=f"rep_kpi_title_{kpi.kpi_id}",
            label_visibility="collapsed",
        )
        if new_title.strip() and new_title.strip() != kpi.title:
            kpis[idx] = kpi.model_copy(update={"title": new_title.strip()})
            st.session_state["kpis"] = kpis
            sync_session_contract()
        c_meta.caption(f"`{kpi.aggregation}` of `{kpi.column}`")
        if c_up.button("", icon=":material/arrow_upward:", key=f"kpi_up_{kpi.kpi_id}", disabled=idx == 0, help="Move up"):
            st.session_state["kpis"] = _swap_items(kpis, idx, idx - 1)
            sync_session_contract()
            st.rerun()
        if c_dn.button("", icon=":material/arrow_downward:", key=f"kpi_dn_{kpi.kpi_id}", disabled=idx == len(kpis) - 1, help="Move down"):
            st.session_state["kpis"] = _swap_items(kpis, idx, idx + 1)
            sync_session_contract()
            st.rerun()
        if c_del.button("", icon=":material/delete:", key=f"kpi_del_{kpi.kpi_id}", help="Delete KPI"):
            st.session_state["kpis"] = [k for k in kpis if k.kpi_id != kpi.kpi_id]
            sync_session_contract()
            st.rerun()


def _render_chart_manager() -> None:
    """Allow renaming, reordering, and deleting configured charts."""
    charts: list[ChartSpec] = st.session_state.get("charts", [])
    st.markdown("**Configured Dashboard Charts**")
    if not charts:
        st.caption("No pinned charts configured yet.")
        return

    for idx, chart in enumerate(charts):
        c_title, c_meta, c_up, c_dn, c_del = st.columns([3, 2, 0.7, 0.7, 0.7])
        new_title = c_title.text_input(
            "Title",
            value=chart.title,
            key=f"rep_chart_title_{chart.chart_id}",
            label_visibility="collapsed",
        )
        if new_title.strip() and new_title.strip() != chart.title:
            charts[idx] = chart.model_copy(update={"title": new_title.strip()})
            st.session_state["charts"] = charts
            sync_session_contract()
        c_meta.caption(f"`{chart.chart_type}` · x=`{chart.x_col}` · y=`{chart.y_col}`")
        if c_up.button("", icon=":material/arrow_upward:", key=f"ch_up_{chart.chart_id}", disabled=idx == 0, help="Move up"):
            st.session_state["charts"] = _swap_items(charts, idx, idx - 1)
            sync_session_contract()
            st.rerun()
        if c_dn.button("", icon=":material/arrow_downward:", key=f"ch_dn_{chart.chart_id}", disabled=idx == len(charts) - 1, help="Move down"):
            st.session_state["charts"] = _swap_items(charts, idx, idx + 1)
            sync_session_contract()
            st.rerun()
        if c_del.button("", icon=":material/delete:", key=f"ch_del_{chart.chart_id}", help="Delete chart"):
            st.session_state["charts"] = [c for c in charts if c.chart_id != chart.chart_id]
            sync_session_contract()
            st.rerun()


def _collect_ml_summary() -> dict[str, Any] | None:
    """Build a serializable ML summary dict from session state if a model has been trained."""
    ml_result: dict[str, Any] | None = st.session_state.get("ml_result")
    if ml_result is None:
        return None
    summary: dict[str, Any] = {
        "model_name": ml_result.get("model_name"),
        "task_type": ml_result.get("task_type"),
        "split_strategy": ml_result.get("split_strategy"),
        "train_size": ml_result.get("train_size", 0),
        "test_size": ml_result.get("test_size", 0),
        "metrics": dict(ml_result.get("metrics") or {}),
    }
    arena: dict[str, dict[str, Any]] | None = st.session_state.get("ml_arena_results")
    if arena:
        summary["leaderboard"] = [
            {"Model": name, **res["metrics"]} for name, res in arena.items()
        ]
    return summary


def _render_export_section(
    cleaned_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Render portable JSON ReportConfig, interactive HTML report, and filtered CSV exports."""
    section_header("upload", "Export Executive Report (HTML / JSON) & Filtered Data")
    c_name, c_author = st.columns(2)
    report_name = c_name.text_input("Report Title", value="PyBI Executive Report", key="rep_name_in")
    author = c_author.text_input("Author / Notes", value="PyBI Studio User", key="rep_author_in")

    cleaned_title = report_name.strip() or "PyBI Executive Report"
    dataset_name = st.session_state.get("dataset_name") or "dataset"
    active_kpis = list(st.session_state.get("kpis", []))
    active_charts = list(st.session_state.get("charts", []))
    active_steps = list(st.session_state.get("cleaning_steps", []))

    report = ReportConfig(
        report_name=cleaned_title,
        dataset_name=dataset_name,
        metadata={"notes": author},
        expected_columns=dict(column_types),  # type: ignore[arg-type]
        cleaning_steps=active_steps,
        filters=list(st.session_state.get("filters", [])),
        kpis=active_kpis,
        charts=active_charts,
        ml_config=st.session_state.get("ml_config"),
    )

    try:
        export_target = filtered_df if filtered_df is not None else cleaned_df
        json_str = serialize_report_config(report)
        narrative = generate_smart_narrative(export_target, column_types)
        raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
        cleaning_delta = (
            compute_cleaning_delta(raw_df, cleaned_df)
            if active_steps and raw_df is not None
            else None
        )
        html_bytes = build_interactive_html_report(
            report_title=cleaned_title,
            author_notes=author,
            dataset_name=dataset_name,
            filtered_df=export_target,
            column_types=column_types,
            kpis=active_kpis,
            charts=active_charts,
            narrative=narrative,
            cleaning_delta=cleaning_delta,
            ml_summary=_collect_ml_summary(),
        )

        c_dl1, c_dl2, c_dl3 = st.columns(3)
        c_dl1.download_button(
            label="Download Interactive HTML Report (.html)",
            icon=":material/article:",
            data=html_bytes,
            file_name="pybi_executive_report.html",
            mime="text/html",
            width="stretch",
            type="secondary",
        )
        c_dl2.download_button(
            label="Download Portable Report (.json)",
            icon=":material/download:",
            data=json_str.encode("utf-8"),
            file_name="pybi_report_config.json",
            mime="application/json",
            width="stretch",
            type="secondary",
        )
        c_dl3.download_button(
            label="Download Filtered Dataset (.csv)",
            icon=":material/download:",
            data=export_dataframe_csv(export_target),
            file_name="filtered_report_data.csv",
            mime="text/csv",
            width="stretch",
            type="secondary",
        )
        with st.expander(
            "Preview Serialized JSON (Zero Embedded Row Data)",
            icon=":material/data_object:",
        ):
            st.code(json_str, language="json")
    except PyBIError as exc:
        st.error(f"Export error: {exc}")


def _render_import_section(
    cleaned_df: pd.DataFrame,
    column_types: dict[str, str],
) -> None:
    """Upload a JSON ReportConfig, run compatibility checks, and apply valid items."""
    section_header("download", "Reload & Validate JSON Report Config")
    uploaded_json = st.file_uploader(
        "Upload a saved `pybi_report_config.json`",
        type=["json"],
        key="rep_json_uploader",
    )
    if uploaded_json is None:
        return

    try:
        report = deserialize_report_config(uploaded_json.getvalue())
        diag = validate_report_compatibility(report, cleaned_df, column_types)
    except PyBIError as exc:
        st.error(f"Invalid report configuration: {exc}")
        return

    if diag["is_compatible"]:
        st.success(
            f"Report '{report.report_name}' is 100% compatible with the active dataset.",
            icon=":material/check_circle:",
        )
    else:
        st.warning(
            f"Report '{report.report_name}' has schema mismatches. Partial recovery is available.",
            icon=":material/warning:",
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Recoverable KPIs", f"{len(diag['valid_kpis'])} / {len(report.kpis)}")
    c2.metric("Recoverable Charts", f"{len(diag['valid_charts'])} / {len(report.charts)}")
    c3.metric("Missing Columns", f"{len(diag['missing_columns'])}")

    if diag["missing_columns"]:
        st.error(f"Missing columns: {diag['missing_columns']}")
    if diag["type_mismatches"]:
        st.dataframe(pd.DataFrame(diag["type_mismatches"]), width="stretch", hide_index=True)
    if diag["warnings"]:
        with st.expander(
            f"Diagnostic Details ({len(diag['warnings'])})",
            expanded=True,
            icon=":material/list_alt:",
        ):
            for warn in diag["warnings"]:
                st.caption(f"• {warn}")

    if st.button(
        "Apply Compatible Items to Active Session",
        icon=":material/check_circle:",
        type="primary",
    ):
        st.session_state["cleaning_steps"] = diag["valid_cleaning_steps"]
        st.session_state["filters"] = diag["valid_filters"]
        st.session_state["kpis"] = diag["valid_kpis"]
        st.session_state["charts"] = diag["valid_charts"]
        if report.ml_config is not None:
            ml_cols = {report.ml_config.target_col, *report.ml_config.feature_cols}
            if ml_cols.issubset(set(cleaned_df.columns)):
                st.session_state["ml_config"] = report.ml_config
        msgs = recompute_pipeline_state()
        for msg in msgs:
            st.warning(msg)
        st.success("Applied compatible report items. Switch to **2. Visual Canvas** to view them.")


def render_reports_workspace() -> None:
    """Render Workspace 3 (Portable JSON Report Builder)."""
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    filtered_df: pd.DataFrame | None = st.session_state.get("filtered_df")
    column_types: dict[str, str] = st.session_state.get("column_types", {})
    if cleaned_df is None:
        st.info("Load a dataset in **1. Data & Prep** first to build or reload portable reports.")
        return

    section_header("folder_kanban", "Manage Dashboard Items")
    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            _render_kpi_manager()
    with c_right:
        with st.container(border=True):
            _render_chart_manager()

    st.divider()
    _render_export_section(
        cleaned_df,
        filtered_df if filtered_df is not None else cleaned_df,
        column_types,
    )
    st.divider()
    _render_import_section(cleaned_df, column_types)
