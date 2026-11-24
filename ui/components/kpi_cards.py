"""Reusable KPI metric card and cleaning delta components for PyBI Studio."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.contracts import KPISpec
from core.exceptions import PyBIError
from core.viz_engine import compute_kpi


def render_kpi_cards(
    df: pd.DataFrame,
    kpis: list[KPISpec],
    columns_per_row: int = 4,
) -> None:
    """Render styled KPI metric cards across a responsive grid.

    Args:
        df: Active filtered DataFrame.
        kpis: List of `KPISpec` definitions to compute and display.
        columns_per_row: Maximum cards rendered per horizontal row.
    """
    if not kpis:
        st.info(
            "No KPI cards configured yet. Add a KPI from Studio Controls to build your executive strip.",
            icon=":material/info:",
        )
        return

    cols_count = max(1, min(columns_per_row, len(kpis)))
    for start in range(0, len(kpis), cols_count):
        row_specs = kpis[start : start + cols_count]
        cols = st.columns(len(row_specs))
        for col_container, spec in zip(cols, row_specs):
            with col_container:
                try:
                    result = compute_kpi(df, spec)
                    with st.container(border=True):
                        st.metric(
                            label=result["title"],
                            value=result["formatted_value"],
                            help=f"{spec.aggregation.upper()} of `{spec.column}` "
                            f"({result['valid_count']} valid rows)",
                        )
                        st.caption(f"{spec.aggregation.upper()} · `{spec.column}`")
                        if result.get("warning"):
                            st.caption(f":material/warning: {result['warning']}")
                except PyBIError as exc:
                    with st.container(border=True):
                        st.error(f"KPI '{spec.title}': {exc}")


def render_cleaning_delta_cards(delta: dict[str, Any]) -> None:
    """Render before/after data cleaning delta cards.

    Args:
        delta: Dictionary returned by `core.data_cleaner.compute_cleaning_delta`.
    """
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric(
                label="Rows (Cleaned)",
                value=f"{delta['cleaned_row_count']:,}",
                delta=f"{delta['row_count_delta']:+,} vs raw",
                delta_color="off",
            )
    with c2:
        with st.container(border=True):
            reduction_pct = float(delta["missing_reduction_pct"])
            if delta["raw_missing_cells"] == 0:
                missing_delta_text = "0 missing"
                missing_delta_color = "off"
            elif abs(reduction_pct) < 1e-9:
                missing_delta_text = "0.0% reduced"
                missing_delta_color = "off"
            elif reduction_pct > 0:
                missing_delta_text = f"-{reduction_pct:.1f}% reduced"
                missing_delta_color = "normal"
            else:
                missing_delta_text = f"+{abs(reduction_pct):.1f}% missing"
                missing_delta_color = "inverse"

            st.metric(
                label="Missing Cells",
                value=f"{delta['cleaned_missing_cells']:,}",
                delta=missing_delta_text,
                delta_color=missing_delta_color,
            )
    with c3:
        with st.container(border=True):
            st.metric(
                label="Duplicate Rows",
                value=f"{delta['cleaned_duplicate_count']:,}",
                delta=f"{delta['duplicate_count_delta']:+,} vs raw",
                delta_color="inverse",
            )
    with c4:
        with st.container(border=True):
            st.metric(
                label="Memory Footprint",
                value=f"{delta['cleaned_memory_kb']:.1f} KB",
                delta=f"{delta['memory_delta_kb']:+.1f} KB",
                delta_color="off",
            )
