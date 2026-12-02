"""Unit and UI integration tests for Phase 16: Bilingual EN / FR Interface."""

from __future__ import annotations

import re
import string
from pathlib import Path

from streamlit.testing.v1 import AppTest

from ui.i18n import TRANSLATIONS, format_workspace_label, get_lang, t

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F]")


def _extract_placeholders(template: str) -> set[str]:
    """Extract `{field_name}` placeholder names from a Python format string."""
    formatter = string.Formatter()
    return {
        field_name
        for _, field_name, _, _ in formatter.parse(template)
        if field_name is not None
    }


class TestTranslationCatalogIntegrity:
    """Verify EN/FR dictionary completeness, placeholder parity, and safe helpers."""

    def test_en_and_fr_have_identical_keys_non_empty_values_and_matching_placeholders(self) -> None:
        en_map = TRANSLATIONS["en"]
        fr_map = TRANSLATIONS["fr"]

        assert set(en_map.keys()) == set(fr_map.keys())
        assert len(en_map) >= 100

        for key in en_map:
            en_val = en_map[key]
            fr_val = fr_map[key]
            assert isinstance(en_val, str) and en_val.strip()
            assert isinstance(fr_val, str) and fr_val.strip()
            assert not _EMOJI_RE.findall(en_val), f"Emoji found in EN key '{key}'"
            assert not _EMOJI_RE.findall(fr_val), f"Emoji found in FR key '{key}'"
            assert _extract_placeholders(en_val) == _extract_placeholders(fr_val), (
                f"Placeholder mismatch on key '{key}': "
                f"EN={_extract_placeholders(en_val)} vs FR={_extract_placeholders(fr_val)}"
            )

    def test_get_lang_and_t_safe_fallbacks_outside_script_context(self) -> None:
        assert get_lang() == "en"
        assert t("settings_btn") == "Settings"
        assert t("data_warnings_expander", count=3) == "Data Quality Warnings (3)"
        assert t("nonexistent_i18n_key_xyz") == "nonexistent_i18n_key_xyz"
        assert format_workspace_label("1. Data & Prep") == "1. Data & Prep"


class TestBilingualUIAndPersistence:
    """Verify French UI rendering across all 4 workspaces and ui_lang persistence."""

    def test_french_ui_renders_cleanly_and_persists_across_dataset_switches(
        self, project_root: Path
    ) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        assert not at.exception
        assert at.session_state["ui_lang"] == "en"
        assert at.button(key="studio_settings_btn").label == "Settings"

        # Switch interface language to French
        at.session_state["ui_lang"] = "fr"
        at.run()
        assert not at.exception
        assert at.button(key="studio_settings_btn").label == "Paramètres"
        assert any("Aucun jeu de données actif" in m.value for m in at.markdown)
        assert any("Importez un fichier CSV/Excel" in info.value for info in at.info)

        # Load retail dataset -> ui_lang stays "fr"
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception
        assert at.session_state["ui_lang"] == "fr"
        assert any("Profilage Automatique" in m.value for m in at.markdown)

        # Navigate all 4 workspaces in French using internal English keys
        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception
        assert at.button(key="auto_generate_dashboard_btn").label == "Auto-Générer le Dashboard"
        assert at.button(key="copilot_ask_btn").label == "Interroger le Copilote"

        at.segmented_control(key="active_workspace").set_value("3. Report Builder").run()
        assert not at.exception
        assert any("Gérer les Éléments du Tableau de Bord" in m.value for m in at.markdown)

        at.segmented_control(key="active_workspace").set_value("4. ML Studio").run()
        assert not at.exception
        assert any("Entraîner & Évaluer sur le Jeu de Test" in b.label for b in at.button)

        # Switch to a second dataset -> ui_lang persists as "fr"
        at.segmented_control(key="active_workspace").set_value("1. Data & Prep").run()
        at.button(key="load_sample_student_performance.xlsx").click().run()
        assert not at.exception
        assert at.session_state["ui_lang"] == "fr"
        assert at.button(key="studio_settings_btn").label == "Paramètres"
