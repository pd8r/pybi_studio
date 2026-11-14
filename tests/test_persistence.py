"""Unit tests for Phase 4: JSON report persistence, compatibility validation, and CSV export."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from core.contracts import (
    ChartSpec,
    CleaningStep,
    FilterSpec,
    KPISpec,
    MLConfig,
    ReportConfig,
)
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    SchemaMismatchError,
)
from core.persistence import (
    deserialize_report_config,
    export_dataframe_csv,
    serialize_report_config,
    validate_report_compatibility,
)
from core.viz_engine import build_chart, compute_kpi


class TestReportSerialization:
    """Verify deterministic pretty-printed JSON round-trip with zero row data."""

    def test_roundtrip_serialization_is_deterministic_and_row_free(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        retail_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        retail_types = detect_column_types(retail_df)

        report_a = ReportConfig(
            report_name="Retail Executive Dashboard",
            dataset_name="retail_sales.csv",
            metadata={"author": "analyst", "purpose": "BI summary"},
            expected_columns={
                "total_revenue": retail_types["total_revenue"],
                "region": retail_types["region"],
                "order_date": retail_types["order_date"],
            },
            cleaning_steps=[
                CleaningStep(step_id="s1", operation="drop_duplicates"),
                CleaningStep(
                    step_id="s2", operation="impute_mode", columns=["region"]
                ),
            ],
            filters=[
                FilterSpec(
                    column="region",
                    logical_type="categorical",
                    operator="in",
                    values=["North", "West"],
                )
            ],
            kpis=[
                KPISpec(
                    kpi_id="k1",
                    title="Total Revenue",
                    column="total_revenue",
                    aggregation="sum",
                    prefix="$",
                )
            ],
            charts=[
                ChartSpec(
                    chart_id="c1",
                    title="Revenue by Region",
                    chart_type="bar",
                    x_col="region",
                    y_col="total_revenue",
                    aggregation="sum",
                )
            ],
        )

        # Same config with reversed expected_columns insertion order must serialize identically
        report_b = ReportConfig(
            report_name="Retail Executive Dashboard",
            dataset_name="retail_sales.csv",
            metadata={"purpose": "BI summary", "author": "analyst"},
            expected_columns={
                "order_date": retail_types["order_date"],
                "region": retail_types["region"],
                "total_revenue": retail_types["total_revenue"],
            },
            cleaning_steps=report_a.cleaning_steps,
            filters=report_a.filters,
            kpis=report_a.kpis,
            charts=report_a.charts,
        )

        json_a = serialize_report_config(report_a)
        json_b = serialize_report_config(report_b)

        assert json_a == json_b
        assert "\n  " in json_a
        # Confirm zero dataset row identifiers/values leaked into serialized report
        assert "TXN-1000" not in json_a
        assert "rows" not in json.loads(json_a)

        restored = deserialize_report_config(json_a)
        assert restored == report_a
        assert restored.title == "Retail Executive Dashboard"

    def test_deserialize_accepts_bytes_and_title_alias(self) -> None:
        payload = json.dumps(
            {
                "version": "1.0",
                "title": "Legacy Title Report",
                "expected_columns": {"metric": "numeric"},
            }
        ).encode("utf-8")
        restored = deserialize_report_config(payload)
        assert restored.report_name == "Legacy Title Report"
        assert restored.expected_columns == {"metric": "numeric"}

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "",
            "   ",
            "{malformed json",
            "[]",
            "{}",
            '{"version": "1.0"}',
            '{"version": "1.0", "report_name": "Valid", "unexpected_key": 123}',
            '{"version": "1.0", "report_name": "Bad KPI", "kpis": "not-a-list"}',
            b"\xff\xfe\x00\x00",
        ],
    )
    def test_malformed_or_invalid_json_raises_validation_error(
        self, bad_payload: str | bytes
    ) -> None:
        with pytest.raises(DatasetValidationError):
            deserialize_report_config(bad_payload)


class TestReportCompatibilityValidation:
    """Verify same-dataset compatibility, cross-domain mismatch, and partial recovery."""

    def test_same_dataset_reload_is_100_percent_compatible(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        retail_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        retail_types = detect_column_types(retail_df)

        report = ReportConfig(
            report_name="Retail Audit",
            expected_columns={
                "order_date": "datetime",
                "region": "categorical",
                "total_revenue": "numeric",
            },
            cleaning_steps=[CleaningStep(operation="drop_duplicates")],
            filters=[
                FilterSpec(
                    column="region",
                    logical_type="categorical",
                    operator="in",
                    values=["North"],
                )
            ],
            kpis=[
                KPISpec(title="Avg Revenue", column="total_revenue", aggregation="mean")
            ],
            charts=[
                ChartSpec(
                    title="Revenue Trend",
                    chart_type="line",
                    x_col="order_date",
                    y_col="total_revenue",
                    aggregation="sum",
                )
            ],
            ml_config=MLConfig(
                task_type="regression",
                target_col="total_revenue",
                feature_cols=["units_sold", "unit_price", "region"],
                model_name="ridge",
            ),
        )

        restored = deserialize_report_config(serialize_report_config(report))
        check = validate_report_compatibility(restored, retail_df, retail_types, strict=True)

        assert check["is_compatible"] is True
        assert check["missing_columns"] == []
        assert check["type_mismatches"] == []
        assert check["warnings"] == []
        assert len(check["valid_kpis"]) == 1
        assert len(check["valid_charts"]) == 1

    def test_cross_domain_mismatch_retail_on_student_dataset(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        retail_report = ReportConfig(
            report_name="Retail Dashboard",
            expected_columns={
                "region": "categorical",
                "total_revenue": "numeric",
            },
            filters=[
                FilterSpec(
                    column="region",
                    logical_type="categorical",
                    operator="in",
                    values=["North"],
                )
            ],
            kpis=[
                KPISpec(title="Total Revenue", column="total_revenue", aggregation="sum")
            ],
            charts=[
                ChartSpec(
                    title="Revenue by Region",
                    chart_type="bar",
                    x_col="region",
                    y_col="total_revenue",
                    aggregation="sum",
                )
            ],
        )

        student_df = load_dataset(
            sample_dataset_paths["student"], "student_performance.xlsx"
        )
        student_types = detect_column_types(student_df)

        check = validate_report_compatibility(retail_report, student_df, student_types)

        assert check["is_compatible"] is False
        assert set(check["missing_columns"]) == {"region", "total_revenue"}
        assert check["valid_kpis"] == []
        assert check["valid_charts"] == []
        assert len(check["warnings"]) >= 3

        with pytest.raises(SchemaMismatchError):
            validate_report_compatibility(
                retail_report, student_df, student_types, strict=True
            )

    def test_partial_recovery_keeps_valid_kpis_and_charts_and_catches_type_mismatch(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        student_df = load_dataset(
            sample_dataset_paths["student"], "student_performance.xlsx"
        )
        student_types = detect_column_types(student_df)

        mixed_report = ReportConfig(
            report_name="Mixed Recovery Report",
            kpis=[
                KPISpec(title="Valid Mean", column="final_score", aggregation="mean"),
                KPISpec(title="Missing Col KPI", column="nonexistent_metric", aggregation="sum"),
                KPISpec(title="Type Mismatch KPI", column="program", aggregation="sum"),
            ],
            charts=[
                ChartSpec(
                    title="Valid Score Histogram",
                    chart_type="histogram",
                    x_col="final_score",
                ),
                ChartSpec(
                    title="Missing Col Chart",
                    chart_type="bar",
                    x_col="ghost_col",
                    y_col="final_score",
                    aggregation="mean",
                ),
                ChartSpec(
                    title="Type Mismatch Bar",
                    chart_type="bar",
                    x_col="program",
                    y_col="outcome",
                    aggregation="sum",
                ),
            ],
        )

        check = validate_report_compatibility(mixed_report, student_df, student_types)

        assert check["is_compatible"] is False
        assert check["missing_columns"] == ["ghost_col", "nonexistent_metric"]
        assert len(check["type_mismatches"]) == 2
        assert [k.title for k in check["valid_kpis"]] == ["Valid Mean"]
        assert [c.title for c in check["valid_charts"]] == ["Valid Score Histogram"]

        # Verify recovered KPI and chart execute cleanly without crashing
        kpi_out = compute_kpi(student_df, check["valid_kpis"][0])
        fig, warnings = build_chart(student_df, check["valid_charts"][0], student_types)
        assert kpi_out["value"] is not None
        assert isinstance(fig, go.Figure) and warnings == []


class TestDataframeCSVExport:
    """Verify non-destructive UTF-8 CSV export and edge guards."""

    def test_export_dataframe_csv_roundtrip(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        snapshot = df.copy(deep=True)

        csv_bytes = export_dataframe_csv(df)
        pd.testing.assert_frame_equal(df, snapshot)
        assert isinstance(csv_bytes, bytes)

        reloaded = load_dataset(io.BytesIO(csv_bytes), "exported.csv")
        assert list(reloaded.columns) == list(df.columns)
        assert len(reloaded) == len(df)

    def test_export_dataframe_csv_guards(self) -> None:
        with pytest.raises(EmptyDatasetError):
            export_dataframe_csv(pd.DataFrame())
        with pytest.raises(DatasetValidationError):
            export_dataframe_csv("not_a_dataframe")  # type: ignore[arg-type]
