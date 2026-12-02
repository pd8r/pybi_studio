"""PyBI Studio — Domain-Agnostic Business Intelligence & Machine Learning Workbench."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.exceptions import PyBIError
from core.nl_copilot import PROVIDER_DEFAULT_MODELS, PROVIDER_DISPLAY_NAMES
from ui.components.icons import get_svg_icon
from ui.i18n import format_workspace_label, get_lang, t
from ui.state_manager import WORKSPACES, init_session_state
from ui.workspace_canvas import render_canvas_workspace
from ui.workspace_data import render_data_workspace
from ui.workspace_ml import render_ml_workspace
from ui.workspace_reports import render_reports_workspace

PROVIDER_ORDER: tuple[str, ...] = ("offline", "nvidia", "gemini", "claude")


def _build_theme_css(theme: str) -> str:
    """Return scoped CSS for Neutral Obsidian Dark Mode or Crisp Light Mode."""
    is_light = theme == "light"
    if is_light:
        bg = "#F8FAFC"
        surface = "#FFFFFF"
        sidebar_bg = "#F1F5F9"
        input_bg = "#F1F5F9"
        text = "#0F172A"
        muted = "#475569"
        border = "rgba(15, 23, 42, 0.10)"
        header_bg = "linear-gradient(135deg, rgba(2, 132, 199, 0.08) 0%, #FFFFFF 55%, #FFFFFF 100%)"
        accent = "#0284C7"
        badge_bg = "#F1F5F9"
        badge_border = "rgba(2, 132, 199, 0.28)"
        badge_text = "#0F172A"
        whatif_bg = "linear-gradient(135deg, rgba(2, 132, 199, 0.10), rgba(16, 185, 129, 0.06))"
        whatif_label = "#0369A1"
        btn_bg = "#FFFFFF"
        btn_hover = "#F1F5F9"
    else:
        bg = "#0B0C0E"
        surface = "#14161A"
        sidebar_bg = "#14161A"
        input_bg = "#1C1F26"
        text = "#F3F4F6"
        muted = "#9CA3AF"
        border = "rgba(255, 255, 255, 0.08)"
        header_bg = "linear-gradient(135deg, rgba(56, 189, 248, 0.10) 0%, #14161A 55%, #14161A 100%)"
        accent = "#38BDF8"
        badge_bg = "#1C1F26"
        badge_border = "rgba(56, 189, 248, 0.30)"
        badge_text = "#E5E7EB"
        whatif_bg = "linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(16, 185, 129, 0.08))"
        whatif_label = "#7DD3FC"
        btn_bg = "#1C1F26"
        btn_hover = "#252932"

    light_mode_patch = (
        """
    /* === Explicit Light Mode Overrides for Streamlit 1.58 Native Dark-Base Widgets === */
    [data-testid="stAppViewContainer"], .stApp, [data-testid="stMain"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
        background-color: #F1F5F9 !important;
        border-right: 1px solid rgba(15, 23, 42, 0.10) !important;
    }
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    .stRadio label, .stCheckbox label, .stToggle label {
        color: #0F172A !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    /* 1. Segmented Control */
    [data-testid="stSegmentedControl"],
    [data-baseweb="button-group"] {
        background-color: #FFFFFF !important;
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
        border-radius: 10px !important;
    }
    [data-testid="stSegmentedControl"] button,
    [data-baseweb="button-group"] button,
    button[kind="segmented_control"],
    [data-testid="stBaseButton-segmented_control"] {
        background-color: #F1F5F9 !important;
        color: #334155 !important;
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
    }
    [data-testid="stSegmentedControl"] button p,
    [data-testid="stSegmentedControl"] button span,
    button[kind="segmented_control"] p,
    button[kind="segmented_control"] span {
        color: #334155 !important;
    }
    [data-testid="stSegmentedControl"] button:hover,
    button[kind="segmented_control"]:hover {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
    }
    button[kind="segmented_controlActive"],
    [data-testid="stBaseButton-segmented_controlActive"],
    [data-testid="stSegmentedControl"] button[aria-pressed="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"] {
        background-color: #EFF6FF !important;
        color: #1D4ED8 !important;
        border: 1px solid #3B82F6 !important;
    }
    button[kind="segmented_controlActive"] p,
    button[kind="segmented_controlActive"] span,
    [data-testid="stBaseButton-segmented_controlActive"] p,
    [data-testid="stBaseButton-segmented_controlActive"] span,
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] p,
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] span {
        color: #1D4ED8 !important;
    }
    /* 2. Secondary & Download Buttons (including top-right Settings button) */
    button[kind="secondary"],
    [data-testid="stBaseButton-secondary"],
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid rgba(15, 23, 42, 0.14) !important;
    }
    button[kind="secondary"] p,
    button[kind="secondary"] span,
    button[kind="secondary"] svg,
    [data-testid="stBaseButton-secondary"] p,
    [data-testid="stBaseButton-secondary"] span,
    [data-testid="stBaseButton-secondary"] svg,
    .stDownloadButton > button p,
    .stDownloadButton > button span {
        color: #0F172A !important;
    }
    button[kind="secondary"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    .stDownloadButton > button:hover {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    button[kind="primary"],
    [data-testid="stBaseButton-primary"],
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7, #0EA5E9) !important;
        border: 1px solid rgba(2, 132, 199, 0.45) !important;
        color: #FFFFFF !important;
    }
    button[kind="primary"] p,
    button[kind="primary"] span,
    [data-testid="stBaseButton-primary"] p,
    [data-testid="stBaseButton-primary"] span {
        color: #FFFFFF !important;
    }
    /* 3. File Uploader Dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        color: #475569 !important;
        border: 1px dashed rgba(15, 23, 42, 0.20) !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzoneInstructions"] {
        color: #475569 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid rgba(15, 23, 42, 0.14) !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #F1F5F9 !important;
    }
    /* 4. Inputs, Selectboxes, Dropdown Menus, Dialogs & Expanders */
    [data-baseweb="select"],
    [data-baseweb="select"] > div,
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="input"] input,
    [data-baseweb="base-input"],
    [data-baseweb="textarea"],
    [data-baseweb="textarea"] textarea,
    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInput"] button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: rgba(15, 23, 42, 0.14) !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] svg,
    [data-baseweb="input"] input::placeholder {
        color: #475569 !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
    }
    [role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    [role="option"]:hover, [role="option"][aria-selected="true"] {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    [data-testid="stDialog"] [role="dialog"],
    [data-testid="stDialog"] [data-testid="stVerticalBlock"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    [data-testid="stDialog"] [role="dialog"] {
        border: 1px solid rgba(15, 23, 42, 0.12) !important;
    }
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpanderDetails"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: rgba(15, 23, 42, 0.10) !important;
    }
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary svg {
        color: #0F172A !important;
    }
        """
        if is_light
        else """
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #0B0C0E !important;
        color: #F3F4F6 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #14161A !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
    [data-baseweb="input"] input, [data-baseweb="base-input"],
    [data-baseweb="select"] > div, [data-baseweb="textarea"] textarea {
        background-color: #1C1F26 !important;
        color: #F3F4F6 !important;
    }
    [data-testid="stDialog"] [role="dialog"] {
        background-color: #14161A !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
        """
    )

    return f"""
<style>
    html, body, [class*="css"] {{
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .block-container {{
        padding-top: 1.05rem;
        padding-bottom: 1.75rem;
        max-width: 1520px;
    }}
    hr {{
        margin: 0.9rem 0;
        border-color: {border};
    }}
    /* Hide Dev Chrome while keeping sidebar toggle cleanly styled */
    [data-testid="stAppDeployButton"] {{
        display: none !important;
    }}
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stExpandSidebarButton"] {{
        border-radius: 8px !important;
        border: 1px solid {border} !important;
        background-color: {surface} !important;
        color: {text} !important;
    }}
    /* Header Banner */
    .pybi-header {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        padding: 0.85rem 1.2rem;
        border-radius: 10px;
        border: 1px solid {border};
        background: {header_bg};
        margin-bottom: 0.5rem;
    }}
    .pybi-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: {text};
    }}
    .pybi-brand-accent {{
        color: {accent};
    }}
    .pybi-subtitle {{
        font-size: 0.84rem;
        color: {muted};
        margin-top: 0.1rem;
    }}
    .pybi-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        border: 1px solid {badge_border};
        background: {badge_bg};
        color: {badge_text};
        font-size: 0.82rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }}
    /* Bordered Card Containers & Expanders */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        border: 1px solid {border} !important;
        border-radius: 10px !important;
        background-color: {surface} !important;
    }}
    [data-testid="stExpander"] {{
        border: 1px solid {border} !important;
        border-radius: 10px !important;
        background-color: {surface} !important;
    }}
    /* Crisp Metric Typography */
    [data-testid="stMetricLabel"] {{
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {muted} !important;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        color: {text} !important;
    }}
    [data-testid="stMetricDelta"] {{
        font-size: 0.78rem !important;
        font-variant-numeric: tabular-nums;
    }}
    /* Segmented Control Studio Nav Bar */
    [data-testid="stSegmentedControl"] {{
        background: {surface};
        border: 1px solid {border};
        border-radius: 10px;
        padding: 0.25rem;
    }}
    [data-testid="stSegmentedControl"] button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: {text} !important;
        transition: all 0.15s ease;
    }}
    /* Tabs & Pill Buttons */
    [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        border-bottom: 1px solid {border};
    }}
    [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0 !important;
        padding: 0.45rem 0.9rem !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        color: {text} !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: 1px solid {border} !important;
        background-color: {btn_bg} !important;
        color: {text} !important;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        background-color: {btn_hover} !important;
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0284C7, #0EA5E9) !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        color: #FFFFFF !important;
    }}
    /* Highlighted What-If Result Card */
    .pybi-whatif-card {{
        padding: 1rem 1.15rem;
        border-radius: 10px;
        border: 1px solid {badge_border};
        background: {whatif_bg};
    }}
    .pybi-whatif-label {{
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {whatif_label};
        margin-bottom: 0.3rem;
    }}
    .pybi-whatif-value {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {text};
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }}
    {light_mode_patch}
</style>
"""


@st.dialog("Studio Settings")
def _open_studio_settings_dialog() -> None:
    """Render global Studio Settings modal for Theme, Language, and Multi-Provider AI Copilot."""
    st.markdown(f"**{t('settings_appearance')}**")
    current_theme = st.session_state.get("ui_theme", "dark")
    theme_choice = st.segmented_control(
        t("settings_theme_label"),
        options=["dark", "light"],
        default="light" if current_theme == "light" else "dark",
        format_func=lambda opt: t("theme_light") if opt == "light" else t("theme_dark"),
        selection_mode="single",
        required=True,
        key="settings_theme_control",
        width="stretch",
    )
    selected_theme = "light" if theme_choice == "light" else "dark"

    st.markdown(f"**{t('settings_language_section')}**")
    current_lang = get_lang()
    lang_choice = st.segmented_control(
        t("settings_language_label"),
        options=["en", "fr"],
        default=current_lang,
        format_func=lambda code: "English" if code == "en" else "Français",
        selection_mode="single",
        required=True,
        key="settings_lang_control",
        width="stretch",
    )
    if lang_choice and lang_choice != current_lang:
        st.session_state["ui_lang"] = lang_choice
        st.rerun()

    st.divider()
    st.markdown(f"**{t('settings_copilot_section')}**")
    current_provider = st.session_state.get("copilot_provider", "offline")
    if current_provider not in PROVIDER_ORDER:
        current_provider = "offline"

    selected_provider = st.selectbox(
        t("settings_provider_label"),
        options=list(PROVIDER_ORDER),
        index=PROVIDER_ORDER.index(current_provider),
        format_func=lambda key: PROVIDER_DISPLAY_NAMES.get(key, key),
        key="settings_copilot_provider",
    )

    if selected_provider == "offline":
        st.caption(t("settings_offline_caption"))
        selected_model = ""
        selected_api_key = st.session_state.get("copilot_api_key", "")
    else:
        default_model = PROVIDER_DEFAULT_MODELS[selected_provider]
        saved_model = st.session_state.get("copilot_model", "")
        prefill_model = (
            saved_model
            if (selected_provider == current_provider and saved_model)
            else default_model
        )
        provider_name = PROVIDER_DISPLAY_NAMES[selected_provider]
        selected_model = st.text_input(
            t("settings_model_label"),
            value=prefill_model,
            help=t("settings_model_help", provider=provider_name, model=default_model),
            key=f"settings_model_{selected_provider}",
        )
        selected_api_key = st.text_input(
            t("settings_api_key_label", provider=provider_name),
            value=st.session_state.get("copilot_api_key", ""),
            type="password",
            placeholder=t("settings_api_key_placeholder"),
            help=t("settings_api_key_help"),
            key="settings_api_key_input",
        )

    st.divider()
    if st.button(t("settings_save_btn"), icon=":material/check:", type="primary", width="stretch"):
        st.session_state["ui_theme"] = selected_theme
        st.session_state["ui_lang"] = lang_choice or current_lang
        st.session_state["copilot_provider"] = selected_provider
        st.session_state["copilot_model"] = selected_model.strip()
        if selected_provider != "offline":
            st.session_state["copilot_api_key"] = selected_api_key.strip()
        st.rerun()


def _render_studio_header() -> None:
    """Render the top studio banner with active dataset badge and Settings button."""
    active_theme = st.session_state.get("ui_theme", "dark")
    is_light = active_theme == "light"
    accent_icon = "#0284C7" if is_light else "#38BDF8"
    muted_icon = "#64748B" if is_light else "#9CA3AF"

    dataset_name: str | None = st.session_state.get("dataset_name")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    filtered_df: pd.DataFrame | None = st.session_state.get("filtered_df")

    if dataset_name and cleaned_df is not None:
        active_rows = len(filtered_df) if filtered_df is not None else len(cleaned_df)
        badge_icon = get_svg_icon("database", size=15, color=accent_icon)
        safe_name = html.escape(dataset_name)
        badge_text = t(
            "dataset_badge",
            name=safe_name,
            active_rows=f"{active_rows:,}",
            total_rows=f"{len(cleaned_df):,}",
            cols=cleaned_df.shape[1],
        )
    else:
        badge_icon = get_svg_icon("folder_open", size=15, color=muted_icon)
        badge_text = t("no_active_dataset")

    brand_icon = get_svg_icon("brand_zap", size=20, color=accent_icon)
    safe_subtitle = html.escape(t("studio_subtitle"))
    st.markdown(_build_theme_css(active_theme), unsafe_allow_html=True)

    h_banner, h_settings = st.columns([10.5, 1.4], vertical_alignment="center")
    with h_banner:
        st.markdown(
            f"""
            <div class="pybi-header">
                <div>
                    <div class="pybi-brand">{brand_icon}<span>PyBI <span class="pybi-brand-accent">Studio</span></span></div>
                    <div class="pybi-subtitle">{safe_subtitle}</div>
                </div>
                <div class="pybi-badge">{badge_icon}<span>{badge_text}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_settings:
        if st.button(
            t("settings_btn"),
            icon=":material/settings:",
            key="studio_settings_btn",
            help=t("settings_btn_help"),
            width="stretch",
        ):
            _open_studio_settings_dialog()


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
        format_func=format_workspace_label,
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
        st.error(t("app_error", error=exc))


if __name__ == "__main__":
    main()
