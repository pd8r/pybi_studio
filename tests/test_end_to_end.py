"""End-to-end integration tests covering user journeys UC-01 through UC-06."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from core.contracts import (
    ChartSpec,
    CleaningStep,
    FilterSpec,
    KPISpec,
    MLConfig,
    ReportConfig,
)
from core.data_cleaner import compute_cleaning_delta, run_cleaning_recipe
from core.data_manager import detect_column_types, load_dataset, profile_dataset
from core.filter_engine import apply_filters, get_filter_bounds
from core.ml_pipeline import predict_single_instance, train_and_evaluate
from core.persistence import (
    deserialize_report_config,
    export_dataframe_csv,
    serialize_report_config,
    validate_report_compatibility,
)
from core.viz_engine import build_chart, compute_kpi


class TestEndToEndCoreJourneys:
    """Verify complete UC-01..UC-05 pipelines across all 3 domain datasets."""

    def test_uc01_to_uc04_retail_sales_to_student_partial_recovery(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        # UC-01: Ingest & Auto-Profile retail_sales.csv
        raw_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        raw_snapshot = raw_df.copy(deep=True)
        raw_types = detect_column_types(raw_df)
        raw_profile = profile_dataset(raw_df, raw_types)
        assert raw_profile["dataset_stats"]["duplicate_row_count"] == 5

        # UC-02: Non-destructive Cleaning Recipe + Delta + Cleaned CSV export
        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="cast_datetime", columns=["order_date"]),
            CleaningStep(operation="impute_mode", columns=["region"]),
            CleaningStep(operation="impute_median", columns=["discount_pct"]),
            CleaningStep(operation="impute_mean", columns=["unit_price"]),
        ]
        cleaned_df, reports = run_cleaning_recipe(raw_df, recipe)
        pd.testing.assert_frame_equal(raw_df, raw_snapshot)
        delta = compute_cleaning_delta(raw_df, cleaned_df)
        assert delta["cleaned_duplicate_count"] == 0
        assert delta["missing_reduction_pct"] == 100.0
        assert len(export_dataframe_csv(cleaned_df)) > 0

        # UC-03: Dynamic Filters + KPIs + Charts
        cleaned_types = detect_column_types(cleaned_df)
        bounds = get_filter_bounds(cleaned_df, cleaned_types)
        assert "North" in bounds["region"]["options"]
        filters = [
            FilterSpec(
                column="region",
                logical_type="categorical",
                operator="in",
                values=["North", "South"],
            )
        ]
        filtered_df = apply_filters(cleaned_df, filters)
        assert not filtered_df.empty

        kpi_spec = KPISpec(title="Total Revenue", column="total_revenue", aggregation="sum", prefix="$")
        kpi_out = compute_kpi(filtered_df, kpi_spec)
        assert kpi_out["value"] > 0

        chart_spec = ChartSpec(
            title="Revenue by Category",
            chart_type="bar",
            x_col="category",
            y_col="total_revenue",
            aggregation="sum",
        )
        fig, warnings = build_chart(filtered_df, chart_spec, cleaned_types)
        assert isinstance(fig, go.Figure) and warnings == []

        # UC-04: JSON Report Export & Cross-Domain Compatibility Check
        report = ReportConfig(
            report_name="Retail BI Report",
            dataset_name="retail_sales.csv",
            expected_columns=cleaned_types,
            cleaning_steps=recipe,
            filters=filters,
            kpis=[kpi_spec],
            charts=[chart_spec],
        )
        json_text = serialize_report_config(report)
        assert "TXN-1000" not in json_text
        reloaded = deserialize_report_config(json_text)

        # Same dataset: 100% compatible
        same_check = validate_report_compatibility(reloaded, cleaned_df, cleaned_types, strict=True)
        assert same_check["is_compatible"] is True

        # Cross-domain reload onto student_performance.xlsx: graceful mismatch
        student_df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        student_types = detect_column_types(student_df)
        cross_check = validate_report_compatibility(reloaded, student_df, student_types)
        assert cross_check["is_compatible"] is False
        assert len(cross_check["missing_columns"]) > 0
        assert len(cross_check["warnings"]) > 0

    def test_uc05_ml_chronological_arena_and_what_if_workflow(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        # Chronological regression on industrial_sensors.csv
        sensor_raw = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        sensor_clean, _ = run_cleaning_recipe(
            sensor_raw,
            [
                CleaningStep(operation="drop_duplicates"),
                CleaningStep(
                    operation="impute_median",
                    columns=["temperature_c", "vibration_mm_s", "pressure_bar"],
                ),
            ],
        )
        sensor_types = detect_column_types(sensor_clean)
        ts_cfg = MLConfig(
            task_type="regression",
            target_col="power_kw",
            feature_cols=["machine_id", "shift", "temperature_c", "vibration_mm_s", "pressure_bar"],
            model_name="linear_regression",
            split_strategy="chronological",
            datetime_col="timestamp",
            test_size=0.2,
        )
        ts_res = train_and_evaluate(sensor_clean, ts_cfg, sensor_types)
        assert ts_res["metrics"]["r2"] > 0.75
        pred = predict_single_instance(
            ts_res["pipeline"],
            {
                "machine_id": "M-01",
                "shift": "Morning",
                "temperature_c": 70.0,
                "vibration_mm_s": 2.5,
                "pressure_bar": 5.2,
            },
        )
        assert isinstance(pred["prediction"], float)
        assert pred["probabilities"] is None

        # Multi-Model Arena on student_performance.xlsx
        stud_raw = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        stud_clean, _ = run_cleaning_recipe(
            stud_raw, [CleaningStep(operation="drop_duplicates")]
        )
        stud_types = detect_column_types(stud_clean)
        arena_scores: dict[str, float] = {}
        for model_name in ("logistic_regression", "svc", "naive_bayes", "random_forest"):
            cfg = MLConfig(
                task_type="classification",
                target_col="outcome",
                feature_cols=[
                    "program",
                    "parental_education",
                    "study_hours_per_week",
                    "attendance_rate",
                    "previous_score",
                    "internet_access",
                ],
                model_name=model_name,
                positive_class="Pass",
            )
            res = train_and_evaluate(stud_clean, cfg, stud_types)
            arena_scores[model_name] = res["metrics"]["f1"]
            assert isinstance(res["figures"]["confusion_matrix"], go.Figure)

        assert len(arena_scores) == 4
        assert all(0.0 <= s <= 1.0 for s in arena_scores.values())


class TestStreamlitAppEndToEnd:
    """Smoke-test app.py rendering and UC-06 dataset switching via Streamlit AppTest."""

    def test_uc06_app_renders_all_workspaces_and_resets_on_dataset_switch(
        self, project_root: Path
    ) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=20)
        at.run()
        assert not at.exception

        # Load sample 1: retail_sales.csv via quick-load button
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception
        assert at.session_state["dataset_name"] == "retail_sales.csv"
        assert len(at.session_state["raw_df"]) == 205

        # Simulate configured KPI/chart/cleaning state on retail_sales.csv
        at.session_state["kpis"] = [
            KPISpec(title="Total Revenue", column="total_revenue", aggregation="sum")
        ]
        at.session_state["charts"] = [
            ChartSpec(
                title="Rev by Region",
                chart_type="bar",
                x_col="region",
                y_col="total_revenue",
                aggregation="sum",
            )
        ]

        # Navigate across all 4 workspaces cleanly
        for ws in ("2. Visual Canvas", "3. Report Builder", "4. ML Studio", "1. Data & Prep"):
            at.segmented_control(key="active_workspace").set_value(ws).run()
            assert not at.exception

        # Switch dataset to student_performance.xlsx -> verify clean state reset (UC-06)
        at.button(key="load_sample_student_performance.xlsx").click().run()
        assert not at.exception
        assert at.session_state["dataset_name"] == "student_performance.xlsx"
        assert at.session_state["kpis"] == []
        assert at.session_state["charts"] == []
        assert at.session_state["filters"] == []
        assert at.session_state["cleaning_steps"] == []
        assert at.session_state["ml_result"] is None
