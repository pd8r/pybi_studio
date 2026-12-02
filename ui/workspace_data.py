"""Workspace 1: Data Hub, Auto-Profiler, Type Overrides & Non-Destructive Cleaning Recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core.contracts import CleaningOperation, CleaningStep, LogicalType
from core.data_cleaner import compute_cleaning_delta
from core.data_manager import load_dataset
from core.exceptions import PyBIError
from core.persistence import export_dataframe_csv
from ui.components.icons import section_header
from ui.components.kpi_cards import render_cleaning_delta_cards
from ui.i18n import t
from ui.state_manager import recompute_pipeline_state, reset_on_new_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CLEANING_OPERATIONS: tuple[CleaningOperation, ...] = (
    "drop_duplicates",
    "drop_missing_rows",
    "impute_mean",
    "impute_median",
    "impute_mode",
    "impute_constant",
    "cast_numeric",
    "cast_categorical",
    "cast_datetime",
)
LOGICAL_TYPES: tuple[LogicalType, ...] = ("numeric", "categorical", "datetime", "boolean")


def _render_ingestion_panel() -> None:
    """Render file upload and one-click sample dataset loaders."""
    section_header("database", t("data_ingestion_title"))
    col_up, col_samples = st.columns([2, 3])

    with col_up:
        uploaded = st.file_uploader(
            t("data_upload_label"),
            type=["csv", "xlsx"],
            key="data_file_uploader",
        )
        if uploaded is not None:
            sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("_last_upload_sig") != sig:
                try:
                    df = load_dataset(uploaded, uploaded.name)
                    reset_on_new_dataset(df, uploaded.name)
                    st.session_state["_last_upload_sig"] = sig
                    st.success(
                        t("data_loaded_success", name=uploaded.name, rows=f"{len(df):,}", cols=df.shape[1])
                    )
                    st.rerun()
                except PyBIError as exc:
                    st.error(t("data_upload_failed", error=exc))

    with col_samples:
        st.caption(t("data_samples_caption"))
        s1, s2, s3 = st.columns(3)
        samples = [
            (s1, t("data_sample_retail"), ":material/storefront:", DATA_DIR / "retail_sales.csv", "retail_sales.csv"),
            (s2, t("data_sample_student"), ":material/school:", DATA_DIR / "student_performance.xlsx", "student_performance.xlsx"),
            (s3, t("data_sample_sensors"), ":material/sensors:", DATA_DIR / "industrial_sensors.csv", "industrial_sensors.csv"),
        ]
        for btn_col, label, icon_name, path, fname in samples:
            with btn_col:
                if st.button(label, icon=icon_name, width="stretch", key=f"load_sample_{fname}"):
                    try:
                        df = load_dataset(path, fname)
                        reset_on_new_dataset(df, fname)
                        st.session_state["_last_upload_sig"] = f"sample:{fname}"
                        st.rerun()
                    except PyBIError as exc:
                        st.error(t("data_sample_error", name=fname, error=exc))


def _build_column_summary_df(profile: dict[str, Any]) -> pd.DataFrame:
    """Flatten column-level profile metrics into a tabular DataFrame for display."""
    rows: list[dict[str, Any]] = []
    for col_name, info in profile.get("columns", {}).items():
        top_vals = info.get("top_values") or []
        top_preview = ", ".join(f"{item['value']} ({item['count']})" for item in top_vals[:2])
        rows.append(
            {
                "Column": col_name,
                "Logical Type": info.get("logical_type"),
                "Pandas Dtype": info.get("dtype"),
                "Missing": f"{info.get('missing_count', 0)} ({info.get('missing_pct', 0.0):.1f}%)",
                "Unique": info.get("unique_count", 0),
                "Min": info.get("min"),
                "Max": info.get("max"),
                "Mean": info.get("mean"),
                "Std": info.get("std"),
                "Skew": info.get("skew"),
                "Top Values": top_preview if top_preview else None,
            }
        )
    return pd.DataFrame(rows)


def _render_profile_overview() -> None:
    """Render dataset quality profile, warnings, and interactive column type overrides."""
    profile: dict[str, Any] | None = st.session_state.get("dataset_profile")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    column_types: dict[str, LogicalType] = st.session_state.get("column_types", {})
    if profile is None or cleaned_df is None:
        return

    stats = profile["dataset_stats"]
    section_header("search_check", t("data_profile_title"))
    m1, m2, m3, m4, m5 = st.columns(5)
    metric_cards = [
        (m1, t("data_metric_rows"), f"{stats['row_count']:,}"),
        (m2, t("data_metric_cols"), f"{stats['column_count']:,}"),
        (m3, t("data_metric_dups"), f"{stats['duplicate_row_count']:,}"),
        (m4, t("data_metric_missing"), f"{stats['total_missing_pct']:.1f}%"),
        (m5, t("data_metric_memory"), f"{stats['memory_kb']:.1f} KB"),
    ]
    for col_box, label, val in metric_cards:
        with col_box:
            with st.container(border=True):
                st.metric(label, val)

    warnings = profile.get("warnings", [])
    if warnings:
        with st.expander(
            t("data_warnings_expander", count=len(warnings)),
            expanded=True,
            icon=":material/warning:",
        ):
            for warn in warnings:
                st.warning(warn, icon=":material/warning:")
    else:
        st.success(
            t("data_no_warnings"),
            icon=":material/check_circle:",
        )

    st.dataframe(_build_column_summary_df(profile), width="stretch", hide_index=True)

    with st.expander(t("data_override_expander"), icon=":material/tune:"):
        col_list = list(cleaned_df.columns)
        ov_col = st.selectbox(t("data_col_label"), options=col_list, key="override_col_select")
        current_type = column_types.get(ov_col, "categorical")
        new_type = st.selectbox(
            t("data_ltype_label"),
            options=list(LOGICAL_TYPES),
            index=LOGICAL_TYPES.index(current_type),
            key="override_type_select",
        )
        c_apply, c_clear = st.columns(2)
        if c_apply.button(t("data_apply_override"), width="stretch"):
            overrides = dict(st.session_state.get("column_type_overrides", {}))
            overrides[ov_col] = new_type
            st.session_state["column_type_overrides"] = overrides
            for msg in recompute_pipeline_state():
                st.warning(msg)
            st.rerun()
        if c_clear.button(t("data_reset_override"), width="stretch"):
            st.session_state["column_type_overrides"] = {}
            for msg in recompute_pipeline_state():
                st.warning(msg)
            st.rerun()


def _render_cleaning_recipe_builder() -> None:
    """Render interactive CleaningStep recipe builder, delta cards, and step reports."""
    raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if raw_df is None or cleaned_df is None:
        return

    section_header("sparkles", t("data_cleaning_title"))
    delta = compute_cleaning_delta(raw_df, cleaned_df)
    left_pane, right_pane = st.columns([1.05, 1.35], gap="large")

    with left_pane:
        with st.container(border=True):
            st.markdown(f"**{t('data_add_step_heading')}**")
            operation = st.selectbox(
                t("data_operation_label"),
                options=list(CLEANING_OPERATIONS),
                key="clean_op_select",
            )
            available_cols = list(cleaned_df.columns)
            target_cols = st.multiselect(
                t("data_target_cols_label"),
                options=available_cols,
                key="clean_cols_select",
            )
            params: dict[str, Any] = {}
            if operation == "impute_constant":
                const_val = st.text_input(t("data_const_val_label"), value="Unknown", key="clean_const_val")
                params["value"] = const_val
            elif operation == "drop_duplicates":
                keep_choice = st.selectbox(t("data_keep_label"), options=["first", "last"], key="clean_dup_keep")
                params["keep"] = keep_choice
            elif operation == "drop_missing_rows":
                how_choice = st.selectbox(t("data_mode_label"), options=["any", "all"], key="clean_miss_how")
                params["how"] = how_choice

            if st.button(
                t("data_add_step_btn"),
                icon=":material/add:",
                type="primary",
                width="stretch",
            ):
                try:
                    step = CleaningStep(operation=operation, columns=target_cols, params=params)
                    candidate_steps = [*st.session_state.get("cleaning_steps", []), step]
                    prev_steps = list(st.session_state.get("cleaning_steps", []))
                    st.session_state["cleaning_steps"] = candidate_steps
                    msgs = recompute_pipeline_state()
                    if msgs:
                        st.session_state["cleaning_steps"] = prev_steps
                        recompute_pipeline_state()
                        for m in msgs:
                            st.error(m)
                    else:
                        st.rerun()
                except (PyBIError, ValueError) as exc:
                    st.error(t("data_invalid_step", error=exc))

    with right_pane:
        render_cleaning_delta_cards(delta)
        steps: list[CleaningStep] = st.session_state.get("cleaning_steps", [])
        reports: list[dict[str, Any]] = st.session_state.get("cleaning_reports", [])
        with st.container(border=True):
            st.markdown(f"**{t('data_active_pipeline')}**")
            if not steps:
                st.caption(t("data_no_steps_caption"))
            else:
                for idx, step in enumerate(steps):
                    report = reports[idx] if idx < len(reports) else {}
                    cols_label = ", ".join(step.columns) if step.columns else "ALL COLUMNS"
                    c_tog, c_desc, c_del = st.columns([1, 6, 1])
                    with c_tog:
                        enabled = st.checkbox("On", value=step.enabled, key=f"step_en_{step.step_id}")
                        if enabled != step.enabled:
                            steps[idx] = step.model_copy(update={"enabled": enabled})
                            st.session_state["cleaning_steps"] = steps
                            recompute_pipeline_state()
                            st.rerun()
                    with c_desc:
                        summary_parts = [f"**{idx + 1}. `{step.operation}`** on `{cols_label}`"]
                        if report.get("skipped"):
                            summary_parts.append("_(skipped)_")
                        else:
                            if report.get("rows_removed", 0) > 0:
                                summary_parts.append(f"rows removed: `{report['rows_removed']}`")
                            if report.get("cells_imputed", 0) > 0:
                                summary_parts.append(f"cells imputed: `{report['cells_imputed']}`")
                            invalids = {k: v for k, v in report.get("invalid_cast_counts", {}).items() if v > 0}
                            if invalids:
                                summary_parts.append(f"invalid casts → NaN: `{invalids}`")
                        st.markdown(" · ".join(summary_parts))
                        for w in report.get("warnings", []):
                            st.caption(f":material/warning: {w}")
                    with c_del:
                        if st.button(
                            "",
                            icon=":material/delete:",
                            key=f"step_del_{step.step_id}",
                            help=t("data_remove_step_help"),
                        ):
                            st.session_state["cleaning_steps"] = [s for s in steps if s.step_id != step.step_id]
                            for m in recompute_pipeline_state():
                                st.warning(m)
                            st.rerun()

                if st.button(t("data_clear_recipe_btn"), width="stretch"):
                    st.session_state["cleaning_steps"] = []
                    recompute_pipeline_state()
                    st.rerun()


def _render_data_previews() -> None:
    """Render side-by-side Raw vs. Cleaned previews and Cleaned CSV export."""
    raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if raw_df is None or cleaned_df is None:
        return

    section_header("table", t("data_preview_title"))
    tab_clean, tab_raw = st.tabs([t("data_tab_cleaned"), t("data_tab_raw")])
    with tab_clean:
        st.dataframe(cleaned_df.head(100), width="stretch")
        try:
            csv_bytes = export_dataframe_csv(cleaned_df)
            st.download_button(
                label=t("data_download_cleaned"),
                icon=":material/download:",
                data=csv_bytes,
                file_name=f"cleaned_{st.session_state.get('dataset_name') or 'dataset.csv'}".replace(".xlsx", ".csv"),
                mime="text/csv",
            )
        except PyBIError as exc:
            st.error(str(exc))
    with tab_raw:
        st.dataframe(raw_df.head(100), width="stretch")


def render_data_workspace() -> None:
    """Render Workspace 1 (Data Hub & Cleaning Recipe)."""
    _render_ingestion_panel()
    if st.session_state.get("raw_df") is None:
        st.info(t("data_empty_notice"))
        return

    st.divider()
    _render_profile_overview()
    st.divider()
    _render_cleaning_recipe_builder()
    st.divider()
    _render_data_previews()
