"""PyBI Studio — Domain-Agnostic Business Intelligence & Machine Learning Workbench."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.exceptions import PyBIError
from ui.components.icons import get_svg_icon
from ui.state_manager import WORKSPACES, init_session_state
from ui.workspace_canvas import render_canvas_workspace
from ui.workspace_data import render_data_workspace
from ui.workspace_ml import render_ml_workspace
from ui.workspace_reports import render_reports_workspace

CUSTOM_CSS = """
<style>
    html, body, [class*="css"] {
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.75rem;
        max-width: 1520px;
    }
    hr {
        margin: 0.9rem 0;
        border-color: rgba(255, 255, 255, 0.08);
    }
    /* Hide Dev Chrome while keeping sidebar toggle cleanly styled */
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stExpandSidebarButton"] {
        border-radius: 8px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background-color: rgba(17, 24, 39, 0.85) !important;
        color: #E5E7EB !important;
    }
    /* Header Banner */
    .pybi-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        padding: 0.85rem 1.25rem;
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: linear-gradient(
            135deg,
            rgba(59, 130, 246, 0.14) 0%,
            rgba(6, 182, 212, 0.08) 50%,
            rgba(17, 24, 39, 0.92) 100%
        );
        margin-bottom: 0.75rem;
    }
    .pybi-brand {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #F9FAFB;
    }
    .pybi-brand-accent {
        color: #38BDF8;
    }
    .pybi-subtitle {
        font-size: 0.84rem;
        color: #9CA3AF;
        margin-top: 0.1rem;
    }
    .pybi-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        border: 1px solid rgba(56, 189, 248, 0.32);
        background: rgba(17, 24, 39, 0.75);
        color: #E0F2FE;
        font-size: 0.82rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    /* Bordered Card Containers & Expanders */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
        background-color: rgba(17, 24, 39, 0.55);
    }
    [data-testid="stExpander"] {
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
        background-color: rgba(17, 24, 39, 0.45);
    }
    /* Crisp Metric Typography */
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #9CA3AF !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        color: #F9FAFB !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
        font-variant-numeric: tabular-nums;
    }
    /* Segmented Control Studio Nav Bar */
    [data-testid="stSegmentedControl"] {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.25rem;
    }
    [data-testid="stSegmentedControl"] button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        transition: all 0.15s ease;
    }
    /* Tabs & Pill Buttons */
    [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0 !important;
        padding: 0.45rem 0.9rem !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3B82F6, #0284C7) !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        color: #FFFFFF !important;
    }
    /* Highlighted What-If Result Card */
    .pybi-whatif-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        border: 1px solid rgba(56, 189, 248, 0.35);
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.18), rgba(6, 182, 212, 0.10));
    }
    .pybi-whatif-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #93C5FD;
        margin-bottom: 0.3rem;
    }
    .pybi-whatif-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F9FAFB;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }
</style>
"""


def _render_studio_header() -> None:
    """Render the top studio banner with active dataset badge and row/column counters."""
    dataset_name: str | None = st.session_state.get("dataset_name")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    filtered_df: pd.DataFrame | None = st.session_state.get("filtered_df")

    if dataset_name and cleaned_df is not None:
        active_rows = len(filtered_df) if filtered_df is not None else len(cleaned_df)
        badge_icon = get_svg_icon("database", size=15, color="#38BDF8")
        safe_name = html.escape(dataset_name)
        badge_text = (
            f"{safe_name} · {active_rows:,} / {len(cleaned_df):,} rows × "
            f"{cleaned_df.shape[1]} cols"
        )
    else:
        badge_icon = get_svg_icon("folder_open", size=15, color="#9CA3AF")
        badge_text = "No active dataset loaded"

    brand_icon = get_svg_icon("brand_zap", size=20, color="#38BDF8")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="pybi-header">
            <div>
                <div class="pybi-brand">{brand_icon}<span>PyBI <span class="pybi-brand-accent">Studio</span></span></div>
                <div class="pybi-subtitle">
                    Domain-Agnostic Business Intelligence, Portable Reporting &amp; Leak-Free ML Workbench
                </div>
            </div>
            <div class="pybi-badge">{badge_icon}<span>{badge_text}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the PyBI Studio Streamlit application."""
    st.set_page_config(
        page_title="PyBI Studio",
        page_icon=":material/bolt:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    _render_studio_header()

    active_ws = st.segmented_control(
        "Workspace Navigation",
        options=list(WORKSPACES),
        selection_mode="single",
        default=WORKSPACES[0],
        required=True,
        key="active_workspace",
        label_visibility="collapsed",
        width="stretch",
    )
    if not active_ws:
        active_ws = WORKSPACES[0]
    st.divider()

    try:
        if active_ws == WORKSPACES[0]:
            render_data_workspace()
        elif active_ws == WORKSPACES[1]:
            render_canvas_workspace()
        elif active_ws == WORKSPACES[2]:
            render_reports_workspace()
        elif active_ws == WORKSPACES[3]:
            render_ml_workspace()
    except PyBIError as exc:
        st.error(f"Application error: {exc}")


if __name__ == "__main__":
    main()
