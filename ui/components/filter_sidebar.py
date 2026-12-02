"""Dynamic Power BI-style filter slicer sidebar component for PyBI Studio."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.contracts import FilterSpec
from core.exceptions import PyBIError
from core.filter_engine import apply_filters, get_filter_bounds
from core.persistence import export_dataframe_csv
from ui.components.icons import section_header
from ui.i18n import t
from ui.state_manager import sync_session_contract


def _reset_filter_widgets() -> None:
    """Clear all dynamic filter widget keys and reset active FilterSpec list."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("filter_widget_"):
            del st.session_state[key]
    st.session_state["filters"] = []


def _get_saved_filter_map() -> dict[str, FilterSpec]:
    """Index currently active `FilterSpec` objects by column name."""
    return {flt.column: flt for flt in st.session_state.get("filters", [])}


def _render_discrete_filter(
    col_name: str,
    meta: dict[str, Any],
    saved_map: dict[str, FilterSpec],
) -> FilterSpec | None:
    """Render multiselect filter for categorical or boolean columns."""
    options = meta.get("options", [])
    if not options:
        st.caption(t("sidebar_no_non_missing", col=col_name))
        return None

    widget_key = f"filter_widget_cat_{col_name}"
    if widget_key not in st.session_state and col_name in saved_map:
        saved_flt = saved_map[col_name]
        if saved_flt.operator == "not_in":
            excluded = set(saved_flt.values or [])
            st.session_state[widget_key] = [v for v in options if v not in excluded]
        elif saved_flt.operator == "is_true":
            st.session_state[widget_key] = [v for v in options if v is True]
        elif saved_flt.operator == "is_false":
            st.session_state[widget_key] = [v for v in options if v is False]
        else:
            saved_vals = saved_flt.values or []
            st.session_state[widget_key] = [v for v in saved_vals if v in options]

    selected = st.multiselect(
        label=col_name,
        options=options,
        key=widget_key,
        placeholder=t("sidebar_all_values"),
    )
    if selected and len(selected) < len(options):
        return FilterSpec(
            column=col_name,
            logical_type=meta["logical_type"],
            operator="in",
            values=list(selected),
        )
    return None


def _render_numeric_filter(
    col_name: str,
    meta: dict[str, Any],
    saved_map: dict[str, FilterSpec],
) -> FilterSpec | None:
    """Render numeric range slider with constant-column and NaN guards."""
    min_v = meta.get("min")
    max_v = meta.get("max")
    if min_v is None or max_v is None:
        st.caption(t("sidebar_all_missing", col=col_name))
        return None
    if min_v >= max_v:
        st.caption(t("sidebar_constant_val", col=col_name, val=f"{min_v:.4g}"))
        return None

    widget_key = f"filter_widget_num_{col_name}"
    if widget_key not in st.session_state and col_name in saved_map:
        saved = saved_map[col_name]
        lo = float(saved.min_value) if saved.min_value is not None else float(min_v)
        hi = float(saved.max_value) if saved.max_value is not None else float(max_v)
        st.session_state[widget_key] = (max(float(min_v), lo), min(float(max_v), hi))

    low, high = st.slider(
        label=col_name,
        min_value=float(min_v),
        max_value=float(max_v),
        value=st.session_state.get(widget_key, (float(min_v), float(max_v))),
        key=widget_key,
    )
    if low > float(min_v) or high < float(max_v):
        return FilterSpec(
            column=col_name,
            logical_type="numeric",
            operator="numeric_range",
            min_value=float(low),
            max_value=float(high),
        )
    return None


def _render_datetime_filter(
    col_name: str,
    meta: dict[str, Any],
    saved_map: dict[str, FilterSpec],
) -> FilterSpec | None:
    """Render inclusive date range picker for datetime columns."""
    min_iso = meta.get("min_date")
    max_iso = meta.get("max_date")
    if not min_iso or not max_iso:
        st.caption(t("sidebar_no_dates", col=col_name))
        return None

    min_d = pd.Timestamp(min_iso).date()
    max_d = pd.Timestamp(max_iso).date()
    if min_d >= max_d:
        st.caption(t("sidebar_single_date", col=col_name, date=min_d.isoformat()))
        return None

    widget_key = f"filter_widget_dt_{col_name}"
    if widget_key not in st.session_state and col_name in saved_map:
        saved = saved_map[col_name]
        lo_d = pd.Timestamp(saved.min_value).date() if saved.min_value else min_d
        hi_d = pd.Timestamp(saved.max_value).date() if saved.max_value else max_d
        st.session_state[widget_key] = (max(min_d, lo_d), min(max_d, hi_d))

    picked = st.date_input(
        label=col_name,
        value=st.session_state.get(widget_key, (min_d, max_d)),
        min_value=min_d,
        max_value=max_d,
        key=widget_key,
    )
    if isinstance(picked, (tuple, list)) and len(picked) == 2:
        start_d, end_d = picked[0], picked[1]
        if start_d > min_d or end_d < max_d:
            return FilterSpec(
                column=col_name,
                logical_type="datetime",
                operator="date_range",
                min_value=start_d.isoformat(),
                max_value=end_d.isoformat(),
            )
    return None


def render_filter_sidebar(
    cleaned_df: pd.DataFrame,
    column_types: dict[str, str],
) -> pd.DataFrame:
    """Render dynamic sidebar slicers and return the filtered DataFrame.

    Args:
        cleaned_df: Cleaned source DataFrame.
        column_types: Logical types mapping for `cleaned_df`.

    Returns:
        Filtered DataFrame stored in `st.session_state["filtered_df"]`.
    """
    with st.sidebar:
        section_header("sliders", t("sidebar_title"))
        if st.button(t("sidebar_reset_btn"), width="stretch", icon=":material/restart_alt:"):
            _reset_filter_widgets()
            st.rerun()

        try:
            bounds = get_filter_bounds(cleaned_df, column_types)
        except PyBIError as exc:
            st.error(t("sidebar_bounds_error", error=exc))
            st.session_state["filtered_df"] = cleaned_df.copy()
            return cleaned_df.copy()

        saved_map = _get_saved_filter_map()
        active_filters: list[FilterSpec] = []

        for col_name, meta in bounds.items():
            ltype = meta.get("logical_type")
            if ltype in ("categorical", "boolean"):
                flt = _render_discrete_filter(col_name, meta, saved_map)
            elif ltype == "numeric":
                flt = _render_numeric_filter(col_name, meta, saved_map)
            elif ltype == "datetime":
                flt = _render_datetime_filter(col_name, meta, saved_map)
            else:
                flt = None
            if flt is not None:
                active_filters.append(flt)

        st.session_state["filters"] = active_filters

        try:
            filtered_df = apply_filters(cleaned_df, active_filters)
        except PyBIError as exc:
            st.error(t("sidebar_filter_error", error=exc))
            filtered_df = cleaned_df.copy()

        st.session_state["filtered_df"] = filtered_df
        sync_session_contract()

        st.divider()
        st.metric(
            label=t("sidebar_matching_records"),
            value=f"{len(filtered_df):,} / {len(cleaned_df):,}",
        )
        try:
            csv_bytes = export_dataframe_csv(filtered_df)
            st.download_button(
                label=t("sidebar_download_csv"),
                data=csv_bytes,
                file_name="filtered_data.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        except PyBIError as exc:
            st.warning(str(exc))

    return filtered_df
