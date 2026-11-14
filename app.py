"""PyBI Studio — Domain-Agnostic Business Intelligence & Machine Learning Workbench."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.exceptions import PyBIError
from ui.state_manager import WORKSPACES, init_session_state
from ui.workspace_canvas import render_canvas_workspace
from ui.workspace_data import render_data_workspace
from ui.workspace_ml import render_ml_workspace
from ui.workspace_reports import render_reports_workspace

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .pybi-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        padding: 0.9rem 1.25rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(242, 200, 17, 0.12), rgba(37, 99, 235, 0.08));
        margin-bottom: 1rem;
    }
    .pybi-brand {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .pybi-subtitle {
        font-size: 0.88rem;
        opacity: 0.8;
    }
    .pybi-badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        font-size: 0.84rem;
        font-weight: 600;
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
        badge_text = (
            f"📊 {dataset_name} · {active_rows:,} / {len(cleaned_df):,} rows × "
            f"{cleaned_df.shape[1]} cols"
        )
    else:
        badge_text = "📂 No active dataset loaded"

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="pybi-header">
            <div>
                <div class="pybi-brand">⚡ PyBI Studio</div>
                <div class="pybi-subtitle">
                    Domain-Agnostic Business Intelligence, Portable Reporting & Leak-Free ML Workbench
                </div>
            </div>
            <div class="pybi-badge">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the PyBI Studio Streamlit application."""
    st.set_page_config(
        page_title="PyBI Studio",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    _render_studio_header()

    active_ws = st.radio(
        "Workspace Navigation",
        options=list(WORKSPACES),
        horizontal=True,
        key="active_workspace",
        label_visibility="collapsed",
    )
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
