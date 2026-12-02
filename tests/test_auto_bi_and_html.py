"""Unit and integration tests for Phase 10: Auto-BI, Smart Narrative & Interactive HTML Export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from core.auto_bi import generate_auto_dashboard, generate_smart_narrative
from core.contracts import CleaningStep, KPISpec, MLConfig
from core.data_cleaner import compute_cleaning_delta, run_cleaning_recipe
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import DatasetValidationError, EmptyDatasetError
from core.html_exporter import build_interactive_html_report
from core.ml_pipeline import train_and_evaluate
from core.viz_engine import build_chart, compute_kpi


class TestAutoDashboardAndNarrative:
    """Verify generate_auto_dashboard and generate_smart_narrative across all 3 datasets."""

    @pytest.mark.parametrize(
        "key,filename,excluded_id_col",
        [
            ("retail", "retail_sales.csv", "transaction_id"),
            ("student", "student_performance.xlsx", "student_id"),
            ("sensors", "industrial_sensors.csv", None),
        ],
    )
    def test_auto_dashboard_across_all_three_domain_datasets(
        self,
        sample_dataset_paths: dict[str, Path],
        key: str,
        filename: str,
        excluded_id_col: str | None,
    ) -> None:
        df = load_dataset(sample_dataset_paths[key], filename)
        snapshot = df.copy(deep=True)
        col_types = detect_column_types(df)

        bundle = generate_auto_dashboard(df, col_types)
        pd.testing.assert_frame_equal(df, snapshot)

        assert 1 <= len(bundle["kpis"]) <= 3
        assert 1 <= len(bundle["charts"]) <= 4
        assert 3 <= len(bundle["narrative"]) <= 5

        for kpi in bundle["kpis"]:
            res = compute_kpi(df, kpi)
            assert res["value"] is not None

        for chart in bundle["charts"]:
            fig, _ = build_chart(df, chart, col_types)
            assert isinstance(fig, go.Figure)
            if excluded_id_col is not None:
                assert chart.x_col != excluded_id_col

        # Datetime + numeric datasets must prioritize a line trend chart
        assert any(c.chart_type == "line" for c in bundle["charts"])

    def test_all_categorical_and_sparse_edge_cases(self) -> None:
        cat_df = pd.DataFrame(
            {
                "row_code": [f"ID-{i}" for i in range(20)],
                "tier": ["Gold", "Silver", "Bronze", "Gold"] * 5,
                "channel": ["Web", "Store"] * 10,
                "all_nan": [np.nan] * 20,
            }
        )
        col_types = detect_column_types(cat_df)
        bundle = generate_auto_dashboard(cat_df, col_types)

        assert 1 <= len(bundle["kpis"]) <= 3
        assert len(bundle["charts"]) >= 1
        assert all(c.x_col != "row_code" for c in bundle["charts"])
        assert len(bundle["narrative"]) >= 2

        for chart in bundle["charts"]:
            fig, _ = build_chart(cat_df, chart, col_types)
            assert isinstance(fig, go.Figure)

    def test_zero_row_and_invalid_inputs(self) -> None:
        empty_df = pd.DataFrame(columns=["a", "b"])
        narrative = generate_smart_narrative(empty_df, {"a": "numeric", "b": "categorical"})
        assert len(narrative) == 1
        assert "0 matching records" in narrative[0]

        with pytest.raises(EmptyDatasetError):
            generate_auto_dashboard(empty_df, {"a": "numeric", "b": "categorical"})

        with pytest.raises(DatasetValidationError):
            generate_smart_narrative("not_a_df", {})  # type: ignore[arg-type]


class TestInteractiveHTMLExporter:
    """Verify dark-mode self-contained HTML export, offline Plotly.js, and XSS escaping."""

    def test_full_html_report_with_charts_cleaning_delta_and_ml_summary(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        raw_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        cleaned_df, _ = run_cleaning_recipe(
            raw_df,
            [
                CleaningStep(operation="drop_duplicates"),
                CleaningStep(operation="impute_median", columns=["discount_pct"]),
            ],
        )
        delta = compute_cleaning_delta(raw_df, cleaned_df)
        col_types = detect_column_types(cleaned_df)
        bundle = generate_auto_dashboard(cleaned_df, col_types)

        ml_cfg = MLConfig(
            task_type="regression",
            target_col="total_revenue",
            feature_cols=["units_sold", "unit_price", "discount_pct", "region"],
            model_name="linear_regression",
        )
        ml_res = train_and_evaluate(cleaned_df, ml_cfg, col_types)
        ml_summary = {
            "model_name": ml_res["model_name"],
            "task_type": ml_res["task_type"],
            "split_strategy": ml_res["split_strategy"],
            "train_size": ml_res["train_size"],
            "test_size": ml_res["test_size"],
            "metrics": ml_res["metrics"],
            "leaderboard": [{"Model": ml_res["model_name"], **ml_res["metrics"]}],
        }

        html_bytes = build_interactive_html_report(
            report_title="Retail Executive Summary",
            author_notes="Prepared by Analytics Team",
            dataset_name="retail_sales.csv",
            filtered_df=cleaned_df,
            column_types=col_types,
            kpis=bundle["kpis"],
            charts=bundle["charts"],
            narrative=bundle["narrative"],
            cleaning_delta=delta,
            ml_summary=ml_summary,
        )
        assert isinstance(html_bytes, bytes)
        html_text = html_bytes.decode("utf-8")

        assert "<!DOCTYPE html>" in html_text
        assert "#0B0C0E" in html_text
        assert "#14161A" in html_text
        assert "#38BDF8" in html_text
        assert "Retail Executive Summary" in html_text
        assert "Executive Narrative" in html_text
        assert "Data Preparation Summary" in html_text
        assert "Machine Learning Held-Out Summary" in html_text
        assert "linear_regression" in html_text
        # Plotly.js offline runtime embedded once rather than duplicated for every chart
        assert html_text.count("window.PlotlyConfig") == 1
        assert html_text.count('class="plotly-graph-div"') == len(bundle["charts"])

    def test_html_export_escapes_xss_and_handles_zero_row_filtered_df(self) -> None:
        empty_df = pd.DataFrame(
            {"metric": pd.Series([], dtype="float64"), "group": pd.Series([], dtype="object")}
        )
        col_types = {"metric": "numeric", "group": "categorical"}
        xss_title = '<script>alert("xss")</script>'
        xss_notes = '<img src=x onerror="alert(1)">'
        xss_dataset = 'bad"dataset<name>.csv'

        html_bytes = build_interactive_html_report(
            report_title=xss_title,
            author_notes=xss_notes,
            dataset_name=xss_dataset,
            filtered_df=empty_df,
            column_types=col_types,
            kpis=[KPISpec(title="Mean Metric", column="metric", aggregation="mean")],
            charts=[],
            narrative=generate_smart_narrative(empty_df, col_types),
        )
        html_text = html_bytes.decode("utf-8")

        assert '<script>alert("xss")</script>' not in html_text
        assert '&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;' in html_text
        assert '<img src=x onerror="alert(1)">' not in html_text
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html_text
        assert "N/A" in html_text


class TestAutoDashboardUIWiring:
    """Verify Auto-Generate Dashboard button and HTML export in Streamlit AppTest."""

    def test_auto_generate_button_and_reports_workspace_render(
        self, project_root: Path
    ) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception

        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception

        at.button(key="auto_generate_dashboard_btn").click().run()
        assert not at.exception
        assert 1 <= len(at.session_state["kpis"]) <= 3
        assert 1 <= len(at.session_state["charts"]) <= 4

        at.segmented_control(key="active_workspace").set_value("3. Report Builder").run()
        assert not at.exception
