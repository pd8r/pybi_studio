"""Streamlit session state manager for PyBI Studio.

Synchronizes `SessionStateContract` with `st.session_state` and enforces clean
state resets whenever a user uploads or switches datasets.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.contracts import (
    ChartSpec,
    CleaningStep,
    FilterSpec,
    KPISpec,
    LogicalType,
    MLConfig,
    SessionStateContract,
)
from core.data_cleaner import run_cleaning_recipe
from core.data_manager import detect_column_types, profile_dataset
from core.exceptions import PyBIError
from core.filter_engine import apply_filters

WORKSPACES: tuple[str, ...] = (
    "1. Data & Prep",
    "2. Visual Canvas",
    "3. Report Builder",
    "4. ML Studio",
)


def init_session_state() -> None:
    """Initialize all PyBI Studio keys in `st.session_state` idempotently."""
    defaults: dict[str, Any] = {
        "dataset_name": None,
        "raw_df": None,
        "cleaned_df": None,
        "filtered_df": None,
        "column_types": {},
        "column_type_overrides": {},
        "dataset_profile": None,
        "raw_profile": None,
        "cleaning_steps": [],
        "cleaning_reports": [],
        "filters": [],
        "kpis": [],
        "charts": [],
        "auto_narrative": [],
        "stream_enabled": False,
        "stream_running": False,
        "stream_cursor": 0,
        "stream_window_size": 40,
        "stream_batch_size": 3,
        "stream_z_threshold": 2.5,
        "copilot_query": "",
        "copilot_last_result": None,
        "ui_theme": "dark",
        "ui_lang": "en",
        "copilot_provider": "offline",
        "copilot_api_key": "",
        "copilot_model": "",
        "ml_config": None,
        "ml_result": None,
        "ml_arena_results": None,
        "active_workspace": WORKSPACES[0],
        "session_contract": SessionStateContract(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def sync_session_contract() -> SessionStateContract:
    """Build and store an updated `SessionStateContract` snapshot."""
    contract = SessionStateContract(
        dataset_name=st.session_state.get("dataset_name"),
        raw_df=st.session_state.get("raw_df"),
        cleaned_df=st.session_state.get("cleaned_df"),
        filtered_df=st.session_state.get("filtered_df"),
        column_types=dict(st.session_state.get("column_types", {})),
        dataset_profile=st.session_state.get("dataset_profile"),
        cleaning_steps=list(st.session_state.get("cleaning_steps", [])),
        filters=list(st.session_state.get("filters", [])),
        kpis=list(st.session_state.get("kpis", [])),
        charts=list(st.session_state.get("charts", [])),
        ml_config=st.session_state.get("ml_config"),
        ml_results=st.session_state.get("ml_result"),
    )
    st.session_state["session_contract"] = contract
    return contract


def _clear_filter_widget_keys() -> None:
    """Remove dynamic filter, stream, and copilot widget keys from `st.session_state` on reset."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (
            key.startswith("filter_widget_")
            or key.startswith("stream_widget_")
            or key in ("copilot_query_input", "_copilot_pending_query")
        ):
            del st.session_state[key]


def reset_on_new_dataset(raw_df: pd.DataFrame, dataset_name: str) -> None:
    """Load a new dataset and clear incompatible recipes, filters, KPIs, charts, and ML state.

    Args:
        raw_df: Freshly ingested source DataFrame (stored untouched as a copy).
        dataset_name: Original filename of the uploaded or selected dataset.
    """
    init_session_state()
    _clear_filter_widget_keys()

    source_copy = raw_df.copy()
    inferred_types = detect_column_types(source_copy)
    raw_profile = profile_dataset(source_copy, inferred_types)

    st.session_state["dataset_name"] = dataset_name
    st.session_state["raw_df"] = source_copy
    st.session_state["cleaned_df"] = source_copy.copy()
    st.session_state["filtered_df"] = source_copy.copy()
    st.session_state["column_types"] = inferred_types
    st.session_state["column_type_overrides"] = {}
    st.session_state["raw_profile"] = raw_profile
    st.session_state["dataset_profile"] = raw_profile
    st.session_state["cleaning_steps"] = []
    st.session_state["cleaning_reports"] = []
    st.session_state["filters"] = []
    st.session_state["kpis"] = []
    st.session_state["charts"] = []
    st.session_state["auto_narrative"] = []
    st.session_state["stream_enabled"] = False
    st.session_state["stream_running"] = False
    st.session_state["stream_cursor"] = 0
    st.session_state["stream_window_size"] = 40
    st.session_state["stream_batch_size"] = 3
    st.session_state["stream_z_threshold"] = 2.5
    st.session_state["copilot_query"] = ""
    st.session_state["copilot_last_result"] = None
    st.session_state["ml_config"] = None
    st.session_state["ml_result"] = None
    st.session_state["ml_arena_results"] = None
    sync_session_contract()


def recompute_pipeline_state() -> list[str]:
    """Re-run cleaning recipe, type detection + overrides, profiling, and active filters.

    Returns:
        List of non-fatal warning or error messages encountered during recomputation.
    """
    raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
    if raw_df is None:
        return []

    messages: list[str] = []
    steps: list[CleaningStep] = st.session_state.get("cleaning_steps", [])
    try:
        cleaned_df, reports = run_cleaning_recipe(raw_df, steps)
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["cleaning_reports"] = reports
    except PyBIError as exc:
        messages.append(f"Cleaning recipe error: {exc}")
        cleaned_df = raw_df.copy()
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["cleaning_reports"] = []

    detected = detect_column_types(cleaned_df)
    overrides: dict[str, LogicalType] = st.session_state.get("column_type_overrides", {})
    merged_types: dict[str, LogicalType] = {
        col: overrides[col] if col in overrides else ltype
        for col, ltype in detected.items()
    }
    st.session_state["column_types"] = merged_types
    st.session_state["dataset_profile"] = profile_dataset(cleaned_df, merged_types)

    active_filters: list[FilterSpec] = st.session_state.get("filters", [])
    try:
        filtered_df = apply_filters(cleaned_df, active_filters)
        st.session_state["filtered_df"] = filtered_df
    except PyBIError as exc:
        messages.append(f"Filter error: {exc}")
        st.session_state["filtered_df"] = cleaned_df.copy()

    sync_session_contract()
    return messages


def get_active_kpis() -> list[KPISpec]:
    """Return currently configured KPI specifications."""
    return list(st.session_state.get("kpis", []))


def get_active_charts() -> list[ChartSpec]:
    """Return currently configured Chart specifications."""
    return list(st.session_state.get("charts", []))


def get_active_ml_config() -> MLConfig | None:
    """Return currently configured MLConfig if set."""
    return st.session_state.get("ml_config")
