"""Monochrome Lucide inline SVG icons and section header helpers for PyBI Studio UI."""

from __future__ import annotations

import html

import streamlit as st

_LUCIDE_PATHS: dict[str, str] = {
    "brand_zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91'
        'a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
        '<path d="M3 12A9 3 0 0 0 21 12"/>'
    ),
    "folder_open": (
        '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6'
        'a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9'
        'l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>'
    ),
    "search_check": (
        '<path d="m8 11 2 2 4-4"/>'
        '<circle cx="11" cy="11" r="8"/>'
        '<path d="m21 21-4.3-4.3"/>'
    ),
    "scan": (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/>'
        '<path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/>'
        '<path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="m16 16-1.9-1.9"/>'
    ),
    "sparkles": (
        '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962'
        'L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5'
        'A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063'
        'a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
        '<path d="M20 3v4"/><path d="M22 5h-4"/>'
    ),
    "wand": (
        '<path d="m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.36 18.64'
        'a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.2 1.2 0 0 0 1.72 0L21.64 5.36'
        'a1.2 1.2 0 0 0 0-1.72"/>'
        '<path d="m14 7 3 3"/><path d="M5 6v4"/><path d="M19 14v4"/>'
        '<path d="M10 2v2"/><path d="M7 8H3"/><path d="M21 16h-4"/>'
    ),
    "table": (
        '<path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10'
        'a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18"/>'
    ),
    "sliders": (
        '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/>'
        '<line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/>'
        '<line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/>'
        '<line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/>'
        '<line x1="16" x2="16" y1="18" y2="22"/>'
    ),
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "bar_chart": (
        '<path d="M3 3v16a2 2 0 0 0 2 2h16"/>'
        '<path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>'
    ),
    "layout_grid": (
        '<rect width="7" height="7" x="3" y="3" rx="1"/>'
        '<rect width="7" height="7" x="14" y="3" rx="1"/>'
        '<rect width="7" height="7" x="14" y="14" rx="1"/>'
        '<rect width="7" height="7" x="3" y="14" rx="1"/>'
    ),
    "folder_kanban": (
        '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.93a2 2 0 0 1-1.66-.9'
        'l-.82-1.2A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>'
        '<path d="M8 10v4"/><path d="M12 10v2"/><path d="M16 10v6"/>'
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/>'
    ),
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>'
    ),
    "cpu": (
        '<rect width="16" height="16" x="4" y="4" rx="2"/>'
        '<rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "brain_circuit": (
        '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588'
        'A4 4 0 1 0 12 18Z"/>'
        '<path d="M9 13a4.5 4.5 0 0 0 3-4"/><path d="M6.003 5.125A3 3 0 0 0 6.401 6.5"/>'
        '<path d="M3.477 10.896a4 4 0 0 1 .585-.396"/><path d="M6 18a4 4 0 0 1-1.967-.516"/>'
        '<path d="M12 13h4"/><path d="M12 18h6a2 2 0 0 1 2 2v1"/>'
        '<path d="M12 8h8"/><path d="M16 8V5a2 2 0 0 1 2-2"/>'
        '<circle cx="16" cy="13" r=".5"/><circle cx="18" cy="3" r=".5"/>'
        '<circle cx="20" cy="21" r=".5"/><circle cx="20" cy="8" r=".5"/>'
    ),
    "gauge": (
        '<path d="m12 14 4-4"/>'
        '<path d="M3.34 19a10 10 0 1 1 17.32 0"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="6"/>'
        '<circle cx="12" cy="12" r="2"/>'
    ),
    "flask_conical": (
        '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76'
        'a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/>'
        '<path d="M8.5 2h7"/><path d="M7 16.5h10"/>'
    ),
    "compass": (
        '<path d="m16.24 7.76-1.804 5.411a2 2 0 0 1-1.265 1.265L7.76 16.24'
        'l1.804-5.411a2 2 0 0 1 1.265-1.265z"/>'
        '<circle cx="12" cy="12" r="10"/>'
    ),
    "radio": (
        '<path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/>'
        '<path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/>'
        '<circle cx="12" cy="12" r="2"/>'
        '<path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/>'
        '<path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/>'
    ),
    "eye": (
        '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 '
        '1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "message_square": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    ),
}


def get_svg_icon(
    icon_name: str,
    *,
    size: int = 18,
    color: str = "currentColor",
) -> str:
    """Return an inline monochrome Lucide SVG markup string.

    Args:
        icon_name: Key in `_LUCIDE_PATHS` (falls back to `layers` if unknown).
        size: Width and height in pixels.
        color: Stroke CSS color value.

    Returns:
        Inline `<svg ...>...</svg>` string.
    """
    paths = _LUCIDE_PATHS.get(icon_name, _LUCIDE_PATHS["layers"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0;display:inline-block;vertical-align:middle;">'
        f"{paths}</svg>"
    )


def section_header(
    icon_name: str,
    title: str,
    subtitle: str | None = None,
    *,
    level: str = "section",
    icon_color: str | None = None,
) -> None:
    """Render a flex-aligned Lucide SVG icon with clean SaaS section typography.

    Automatically adapts title, subtitle, and default icon colors to the active
    Dark or Light studio theme (`st.session_state["ui_theme"]`).

    Args:
        icon_name: Key in `_LUCIDE_PATHS`.
        title: Section heading text (HTML-escaped).
        subtitle: Optional muted description rendered beneath the heading.
        level: `'section'` for primary section headings or `'card'` for compact card headings.
        icon_color: Optional explicit stroke color for the vector icon.
    """
    is_light = st.session_state.get("ui_theme", "dark") == "light"
    is_card = level == "card"
    icon_size = 16 if is_card else 18
    font_size = "0.95rem" if is_card else "1.12rem"
    margin_bottom = "0.45rem" if is_card else "0.65rem"
    title_color = "#0F172A" if is_light else "#F3F4F6"
    sub_color = "#475569" if is_light else "#9CA3AF"
    resolved_icon_color = icon_color or ("#0284C7" if is_light else "#38BDF8")

    safe_title = html.escape(title)
    svg = get_svg_icon(icon_name, size=icon_size, color=resolved_icon_color)

    subtitle_html = (
        f'<div style="font-size:0.82rem;color:{sub_color};margin-top:0.15rem;">'
        f"{html.escape(subtitle)}</div>"
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div style="margin-bottom:{margin_bottom};">
            <div style="display:flex;align-items:center;gap:0.5rem;
                        font-size:{font_size};font-weight:650;
                        letter-spacing:-0.015em;color:{title_color};line-height:1.3;">
                {svg}
                <span>{safe_title}</span>
            </div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
