"""Unit and UI integration tests for Phase 13: Natural Language Data Copilot."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from core.contracts import ChartSpec, FilterSpec, KPISpec
from core.data_manager import detect_column_types, load_dataset
from core.nl_copilot import (
    CLAUDE_ENDPOINT,
    CLAUDE_MODEL,
    ENGINE_CLAUDE,
    ENGINE_GEMINI,
    ENGINE_NVIDIA,
    ENGINE_OFFLINE,
    GEMINI_MODEL,
    NVIDIA_ENDPOINT,
    NVIDIA_MODEL,
    get_suggested_prompts,
    parse_natural_language_query,
)
from ui.components.chart_theme import STUDIO_COLORWAY, style_figure_for_ui


class TestSuggestedPromptsAcrossDomains:
    """Verify dynamic prompt generation and round-trip parsing across all 3 datasets."""

    @pytest.mark.parametrize(
        ("key", "filename"),
        [
            ("retail", "retail_sales.csv"),
            ("student", "student_performance.xlsx"),
            ("sensors", "industrial_sensors.csv"),
        ],
    )
    def test_suggested_prompts_generate_and_execute_cleanly(
        self,
        sample_dataset_paths: dict[str, Path],
        key: str,
        filename: str,
    ) -> None:
        df = load_dataset(sample_dataset_paths[key], filename)
        snapshot = df.copy(deep=True)
        col_types = detect_column_types(df)

        prompts = get_suggested_prompts(df, col_types)
        pd.testing.assert_frame_equal(df, snapshot)
        assert len(prompts) == 4
        assert all(isinstance(p, str) and len(p) > 8 for p in prompts)

        for prompt in prompts:
            res = parse_natural_language_query(prompt, df, col_types)
            assert res["engine"] == ENGINE_OFFLINE
            assert isinstance(res["chart_spec"], ChartSpec)
            assert isinstance(res["preview_figure"], go.Figure)

    def test_suggested_prompts_empty_dataframe(self) -> None:
        assert get_suggested_prompts(pd.DataFrame(), {}) == []


class TestOfflineSemanticParser:
    """Verify chart intents, aggregations, top N, filters, defaults, and French/English parsing."""

    def test_retail_bar_top_n_pie_and_filters(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        snapshot = df.copy(deep=True)
        col_types = detect_column_types(df)

        # Bar + sum + top 3
        res_bar = parse_natural_language_query(
            "Bar chart of top 3 total total_revenue by category", df, col_types
        )
        pd.testing.assert_frame_equal(df, snapshot)
        assert res_bar["chart_spec"] is not None
        assert res_bar["chart_spec"].chart_type == "bar"
        assert res_bar["chart_spec"].aggregation == "sum"
        assert res_bar["chart_spec"].top_n == 3
        assert res_bar["chart_spec"].x_col == "category"
        assert res_bar["chart_spec"].y_col == "total_revenue"
        assert isinstance(res_bar["kpi_spec"], KPISpec)
        assert isinstance(res_bar["preview_figure"], go.Figure)

        # Pie share
        res_pie = parse_natural_language_query(
            "Pie share of total_revenue by region", df, col_types
        )
        assert res_pie["chart_spec"] is not None
        assert res_pie["chart_spec"].chart_type == "pie"
        assert res_pie["chart_spec"].x_col == "region"
        assert res_pie["chart_spec"].y_col == "total_revenue"
        assert isinstance(res_pie["preview_figure"], go.Figure)

        # Categorical inclusion + exclusion + boolean exclusion + numeric comparison
        res_filt = parse_natural_language_query(
            "Average total_revenue by category for East without returned and unit_price > 50",
            df,
            col_types,
        )
        assert res_filt["chart_spec"] is not None
        assert res_filt["chart_spec"].chart_type == "bar"
        assert res_filt["chart_spec"].aggregation == "mean"
        flt_by_col = {f.column: f for f in res_filt["filters"]}
        assert "region" in flt_by_col
        assert flt_by_col["region"].operator == "in"
        assert "East" in (flt_by_col["region"].values or [])
        assert "is_returned" in flt_by_col
        assert flt_by_col["is_returned"].operator == "is_false"
        assert "unit_price" in flt_by_col
        assert flt_by_col["unit_price"].operator == "numeric_range"
        assert flt_by_col["unit_price"].min_value == 50.0
        assert isinstance(res_filt["preview_figure"], go.Figure)

        # Exclusion of a real category value
        first_cat = str(df["category"].dropna().mode().iloc[0])
        res_exc = parse_natural_language_query(
            f"Total revenue by region exclude {first_cat}", df, col_types
        )
        exc_filters = [f for f in res_exc["filters"] if f.operator == "not_in"]
        assert len(exc_filters) == 1
        assert exc_filters[0].column == "category"
        assert first_cat in (exc_filters[0].values or [])

    def test_student_scatter_box_and_inferred_defaults(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        col_types = detect_column_types(df)

        # Omitted chart type with 2 numeric columns -> scatter
        res_scatter = parse_natural_language_query(
            "study_hours_per_week vs final_score", df, col_types
        )
        assert res_scatter["chart_spec"] is not None
        assert res_scatter["chart_spec"].chart_type == "scatter"
        assert res_scatter["chart_spec"].x_col == "study_hours_per_week"
        assert res_scatter["chart_spec"].y_col == "final_score"
        assert isinstance(res_scatter["preview_figure"], go.Figure)

        # Box plot + numeric range below
        res_box = parse_natural_language_query(
            "Box plot of final_score by program with attendance_rate above 60",
            df,
            col_types,
        )
        assert res_box["chart_spec"] is not None
        assert res_box["chart_spec"].chart_type == "box"
        assert any(
            f.column == "attendance_rate" and f.min_value == 60.0 for f in res_box["filters"]
        )
        assert isinstance(res_box["preview_figure"], go.Figure)

    def test_sensors_line_trend_histogram_and_heatmap(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        col_types = detect_column_types(df)

        # Omitted chart type with datetime + numeric -> line
        res_line = parse_natural_language_query(
            "power_kw over timestamp", df, col_types
        )
        assert res_line["chart_spec"] is not None
        assert res_line["chart_spec"].chart_type == "line"
        assert res_line["chart_spec"].x_col == "timestamp"
        assert res_line["chart_spec"].y_col == "power_kw"
        assert isinstance(res_line["preview_figure"], go.Figure)

        # Single numeric -> histogram with below threshold
        res_hist = parse_natural_language_query(
            "Distribution of temperature_c below 95", df, col_types
        )
        assert res_hist["chart_spec"] is not None
        assert res_hist["chart_spec"].chart_type == "histogram"
        assert res_hist["chart_spec"].x_col == "temperature_c"
        assert any(
            f.column == "temperature_c" and f.max_value == 95.0 for f in res_hist["filters"]
        )
        assert isinstance(res_hist["preview_figure"], go.Figure)

        # Correlation heatmap
        res_hm = parse_natural_language_query("correlation matrix heatmap", df, col_types)
        assert res_hm["chart_spec"] is not None
        assert res_hm["chart_spec"].chart_type == "heatmap"
        assert isinstance(res_hm["preview_figure"], go.Figure)

    def test_french_natural_language_queries(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        student_df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        student_types = detect_column_types(student_df)

        res_fr_bar = parse_natural_language_query(
            "Graphique en barres de la moyenne de final_score par program",
            student_df,
            student_types,
        )
        assert res_fr_bar["chart_spec"] is not None
        assert res_fr_bar["chart_spec"].chart_type == "bar"
        assert res_fr_bar["chart_spec"].aggregation == "mean"
        assert res_fr_bar["chart_spec"].x_col == "program"
        assert res_fr_bar["chart_spec"].y_col == "final_score"
        assert isinstance(res_fr_bar["preview_figure"], go.Figure)

        retail_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        retail_types = detect_column_types(retail_df)

        res_fr_pie = parse_natural_language_query(
            "Camembert de total_revenue par category pour East avec unit_price supérieur à 20",
            retail_df,
            retail_types,
        )
        assert res_fr_pie["chart_spec"] is not None
        assert res_fr_pie["chart_spec"].chart_type == "pie"
        assert any(f.column == "region" and "East" in (f.values or []) for f in res_fr_pie["filters"])
        assert any(f.column == "unit_price" and f.min_value == 20.0 for f in res_fr_pie["filters"])
        assert isinstance(res_fr_pie["preview_figure"], go.Figure)

    def test_empty_ambiguous_and_zero_row_queries_never_crash(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)

        res_empty = parse_natural_language_query("   ", df, col_types)
        assert res_empty["chart_spec"] is None
        assert res_empty["preview_figure"] is None
        assert res_empty["warnings"]

        res_ambig = parse_natural_language_query("hello world please do magic", df, col_types)
        assert res_ambig["chart_spec"] is None
        assert res_ambig["filters"] == []
        assert res_ambig["warnings"]

        res_zero = parse_natural_language_query(
            "Histogram of unit_price above 99999999", df, col_types
        )
        assert len(res_zero["filters"]) == 1
        assert res_zero["preview_figure"] is None
        assert any("0 rows" in w for w in res_zero["warnings"])

    def test_optional_nvidia_nim_mode_and_graceful_offline_fallback(
        self,
        sample_dataset_paths: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)

        # 1. HTTPError (e.g. invalid API key / rate limit) falls back cleanly to Offline Semantic Engine
        def _fail_http(*args: Any, **kwargs: Any) -> Any:
            raise urllib.error.HTTPError(
                url=NVIDIA_ENDPOINT,
                code=401,
                msg="Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "invalid api key"}'),
            )

        monkeypatch.setattr(urllib.request, "urlopen", _fail_http)
        res_http_fb = parse_natural_language_query(
            "Bar chart of total_revenue by region",
            df,
            col_types,
            api_key="nvapi-invalid",
            provider="nvidia",
        )
        assert res_http_fb["engine"] == ENGINE_OFFLINE
        assert isinstance(res_http_fb["preview_figure"], go.Figure)
        assert any("httperror" in w.lower() and "fell back" in w.lower() for w in res_http_fb["warnings"])

        # 2. URLError falls back seamlessly to Offline Semantic Engine
        def _fail_url(*args: Any, **kwargs: Any) -> Any:
            raise urllib.error.URLError("simulated offline network")

        monkeypatch.setattr(urllib.request, "urlopen", _fail_url)
        res_url_fb = parse_natural_language_query(
            "Bar chart of total_revenue by region",
            df,
            col_types,
            api_key="nvapi-offline",
            provider="nvidia",
        )
        assert res_url_fb["engine"] == ENGINE_OFFLINE
        assert isinstance(res_url_fb["preview_figure"], go.Figure)
        assert any("fell back" in w.lower() for w in res_url_fb["warnings"])

        # 3. Valid NVIDIA NIM response with <think> reasoning block + ```json``` fences
        structured_json = json.dumps(
            {
                "explanation": "Revenue breakdown by category filtered to East.",
                "chart_spec": {
                    "title": "Total Revenue by Category",
                    "chart_type": "bar",
                    "x_col": "category",
                    "y_col": "total_revenue",
                    "aggregation": "sum",
                },
                "kpi_spec": None,
                "filters": [
                    {
                        "column": "region",
                        "logical_type": "categorical",
                        "operator": "in",
                        "values": ["East"],
                    }
                ],
            }
        )
        nim_payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<think>Analyzing schema: category is categorical, "
                            "total_revenue is numeric, region includes East.</think>\n"
                            f"```json\n{structured_json}\n```"
                        ),
                    }
                }
            ]
        }

        captured: dict[str, Any] = {}

        class _MockResp:
            def __init__(self, body_dict: dict[str, Any]) -> None:
                self._raw = json.dumps(body_dict).encode("utf-8")

            def __enter__(self) -> _MockResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return self._raw

        def _mock_urlopen(req: urllib.request.Request, timeout: int = 20) -> _MockResp:
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads((req.data or b"{}").decode("utf-8"))
            return _MockResp(nim_payload)

        monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen)
        res_ok = parse_natural_language_query(
            "Revenue by category for East",
            df,
            col_types,
            api_key="nvapi-valid-mock",
            provider="nvidia",
        )
        assert captured["url"] == NVIDIA_ENDPOINT
        assert captured["headers"]["authorization"] == "Bearer nvapi-valid-mock"
        assert captured["headers"]["content-type"] == "application/json"
        assert captured["body"]["model"] == NVIDIA_MODEL
        assert captured["body"]["temperature"] == 0.0
        assert captured["body"]["max_tokens"] == 1024
        assert captured["body"]["stream"] is False
        assert res_ok["engine"] == ENGINE_NVIDIA
        assert isinstance(res_ok["chart_spec"], ChartSpec)
        assert len(res_ok["filters"]) == 1
        assert isinstance(res_ok["filters"][0], FilterSpec)
        assert isinstance(res_ok["preview_figure"], go.Figure)

    def test_multi_provider_gemini_claude_and_offline_guardrails(
        self,
        sample_dataset_paths: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)

        structured_json = json.dumps(
            {
                "explanation": "Total revenue by region.",
                "chart_spec": {
                    "title": "Revenue by Region",
                    "chart_type": "bar",
                    "x_col": "region",
                    "y_col": "total_revenue",
                    "aggregation": "sum",
                },
                "kpi_spec": None,
                "filters": [],
            }
        )

        class _MockResp:
            def __init__(self, body_dict: dict[str, Any]) -> None:
                self._raw = json.dumps(body_dict).encode("utf-8")

            def __enter__(self) -> _MockResp:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return self._raw

        # 1. Google Gemini provider routing (x-goog-api-key + default gemini-2.5-flash)
        captured_gem: dict[str, Any] = {}

        def _mock_gemini(req: urllib.request.Request, timeout: int = 20) -> _MockResp:
            captured_gem["url"] = req.full_url
            captured_gem["headers"] = {k.lower(): v for k, v in req.header_items()}
            return _MockResp(
                {"candidates": [{"content": {"parts": [{"text": structured_json}]}}]}
            )

        monkeypatch.setattr(urllib.request, "urlopen", _mock_gemini)
        res_gem = parse_natural_language_query(
            "Revenue by region",
            df,
            col_types,
            api_key="gem-test-key",
            provider="gemini",
        )
        assert f"/models/{GEMINI_MODEL}:generateContent" in captured_gem["url"]
        assert captured_gem["headers"]["x-goog-api-key"] == "gem-test-key"
        assert res_gem["engine"] == ENGINE_GEMINI
        assert isinstance(res_gem["preview_figure"], go.Figure)

        # 2. Anthropic Claude provider routing (x-api-key + anthropic-version)
        captured_claude: dict[str, Any] = {}

        def _mock_claude(req: urllib.request.Request, timeout: int = 20) -> _MockResp:
            captured_claude["url"] = req.full_url
            captured_claude["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured_claude["body"] = json.loads((req.data or b"{}").decode("utf-8"))
            return _MockResp({"content": [{"type": "text", "text": structured_json}]})

        monkeypatch.setattr(urllib.request, "urlopen", _mock_claude)
        res_claude = parse_natural_language_query(
            "Revenue by region",
            df,
            col_types,
            api_key="sk-ant-mock",
            provider="claude",
        )
        assert captured_claude["url"] == CLAUDE_ENDPOINT
        assert captured_claude["headers"]["x-api-key"] == "sk-ant-mock"
        assert captured_claude["headers"]["anthropic-version"] == "2023-06-01"
        assert captured_claude["body"]["model"] == CLAUDE_MODEL
        assert res_claude["engine"] == ENGINE_CLAUDE
        assert isinstance(res_claude["preview_figure"], go.Figure)

        # 3. Missing API key on online provider falls back cleanly to Offline Semantic Engine
        res_no_key = parse_natural_language_query(
            "Bar chart of total_revenue by region",
            df,
            col_types,
            api_key="",
            provider="claude",
        )
        assert res_no_key["engine"] == ENGINE_OFFLINE
        assert any("no api key" in w.lower() for w in res_no_key["warnings"])

        # 4. provider="offline" never performs network calls even if an api_key string is present
        def _must_not_call(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Offline provider must never make network calls")

        monkeypatch.setattr(urllib.request, "urlopen", _must_not_call)
        res_off = parse_natural_language_query(
            "Bar chart of total_revenue by region",
            df,
            col_types,
            api_key="unused-key",
            provider="offline",
        )
        assert res_off["engine"] == ENGINE_OFFLINE
        assert isinstance(res_off["preview_figure"], go.Figure)


class TestStudioThemeAndSettingsPersistence:
    """Verify Dark/Light Plotly theming, vibrant multi-hue palette, and persistent Studio Settings."""

    def test_style_figure_for_ui_dark_vs_light_and_vibrant_palette(self) -> None:
        bar_dark = go.Figure(data=[go.Bar(x=["A", "B"], y=[10, 20])])
        styled_dark = style_figure_for_ui(bar_dark, theme="dark")
        assert list(styled_dark.layout.colorway) == STUDIO_COLORWAY
        assert styled_dark.layout.font.color == "#E5E7EB"
        assert styled_dark.layout.hoverlabel.bgcolor == "#14161A"
        assert styled_dark.data[0].marker.color == STUDIO_COLORWAY[0]

        bar_light = go.Figure(data=[go.Bar(x=["A", "B"], y=[10, 20])])
        styled_light = style_figure_for_ui(bar_light, theme="light")
        assert list(styled_light.layout.colorway) == STUDIO_COLORWAY
        assert styled_light.layout.font.color == "#0F172A"
        assert styled_light.layout.hoverlabel.bgcolor == "#FFFFFF"
        assert styled_light.data[0].marker.color == STUDIO_COLORWAY[0]

        # Waterfall custom colors are preserved intact
        wf = go.Figure(
            data=[
                go.Waterfall(
                    x=["Base", "Feat", "Total"],
                    y=[10, 5, 0],
                    measure=["absolute", "relative", "total"],
                    increasing={"marker": {"color": "#10B981"}},
                )
            ]
        )
        styled_wf = style_figure_for_ui(wf, theme="light")
        assert styled_wf.data[0].increasing.marker.color == "#10B981"

    def test_global_settings_persist_across_dataset_switches(self, project_root: Path) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        assert not at.exception
        assert at.button(key="studio_settings_btn") is not None

        # Simulate saved global Studio Settings (Light theme + Gemini provider)
        at.session_state["ui_theme"] = "light"
        at.session_state["copilot_provider"] = "gemini"
        at.session_state["copilot_api_key"] = "mock-session-key"
        at.session_state["copilot_model"] = "gemini-2.5-flash"
        at.run()
        assert not at.exception

        # Load retail dataset and switch to 2. Visual Canvas in Light Mode
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception
        assert at.session_state["ui_theme"] == "light"
        assert at.session_state["copilot_provider"] == "gemini"
        assert at.session_state["copilot_api_key"] == "mock-session-key"
        assert at.session_state["copilot_model"] == "gemini-2.5-flash"

        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception

        # Switch dataset -> global settings remain intact while dataset-specific copilot result resets
        at.segmented_control(key="active_workspace").set_value("1. Data & Prep").run()
        at.button(key="load_sample_student_performance.xlsx").click().run()
        assert not at.exception
        assert at.session_state["ui_theme"] == "light"
        assert at.session_state["copilot_provider"] == "gemini"
        assert at.session_state["copilot_api_key"] == "mock-session-key"
        assert at.session_state["copilot_model"] == "gemini-2.5-flash"


class TestCopilotUIWiring:
    """Verify Talk to Your Data Copilot card inside 2. Visual Canvas via AppTest."""

    def test_copilot_suggest_pin_filter_and_dataset_reset(self, project_root: Path) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        assert not at.exception

        # Load retail dataset and switch to 2. Visual Canvas
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception

        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception

        # Click first suggested prompt pill button
        at.button(key="copilot_suggest_0").click().run()
        assert not at.exception
        assert at.session_state["copilot_last_result"] is not None
        assert at.session_state["copilot_last_result"]["chart_spec"] is not None

        # Pin generated chart to dashboard
        before_charts = len(at.session_state["charts"])
        at.button(key="copilot_pin_chart_btn").click().run()
        assert not at.exception
        assert len(at.session_state["charts"]) == before_charts + 1

        # Click the 4th suggested prompt (filtered query) and apply parsed filters
        at.button(key="copilot_suggest_3").click().run()
        assert not at.exception
        assert len(at.session_state["copilot_last_result"]["filters"]) >= 1

        at.button(key="copilot_apply_filters_btn").click().run()
        assert not at.exception
        assert len(at.session_state["filters"]) >= 1

        # Switch dataset -> Copilot state resets cleanly
        at.segmented_control(key="active_workspace").set_value("1. Data & Prep").run()
        at.button(key="load_sample_student_performance.xlsx").click().run()
        assert not at.exception
        assert at.session_state["copilot_last_result"] is None
        assert at.session_state["copilot_query"] == ""
