"""Unit tests for Phase 3: dynamic filter engine, KPI calculator, and Plotly charts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from core.contracts import ChartSpec, FilterSpec, KPISpec
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import EmptyDatasetError, IncompatibleSelectionError
from core.filter_engine import apply_filters, get_filter_bounds
from core.viz_engine import build_chart, compute_kpi


class TestFilterEngine:
    """Verify categorical, numeric_range, and date_range filters plus bounds extraction."""

    def test_apply_all_three_filter_types_on_retail_sales(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        snapshot = df.copy(deep=True)
        col_types = detect_column_types(df)
        bounds = get_filter_bounds(df, col_types)

        assert "North" in bounds["region"]["options"]
        assert isinstance(bounds["total_revenue"]["min"], float)
        assert isinstance(bounds["order_date"]["min_date"], str)

        filters = [
            FilterSpec(
                column="region",
                logical_type="categorical",
                operator="in",
                values=["North", "East"],
            ),
            FilterSpec(
                column="total_revenue",
                logical_type="numeric",
                operator="numeric_range",
                min_value=100.0,
                max_value=2000.0,
            ),
            FilterSpec(
                column="order_date",
                logical_type="datetime",
                operator="date_range",
                min_value="2025-01-10",
                max_value="2025-03-01",
            ),
        ]
        filtered = apply_filters(df, filters)

        pd.testing.assert_frame_equal(df, snapshot)
        assert not filtered.empty
        assert set(filtered["region"].unique()).issubset({"North", "East"})
        assert (filtered["total_revenue"] >= 100.0).all()
        assert (filtered["total_revenue"] <= 2000.0).all()
        parsed_dates = pd.to_datetime(filtered["order_date"])
        assert (parsed_dates >= pd.Timestamp("2025-01-10")).all()
        assert (parsed_dates <= pd.Timestamp("2025-03-01 23:59:59")).all()

    def test_date_range_on_industrial_sensors_and_zero_row_result(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        col_types = detect_column_types(df)
        bounds = get_filter_bounds(df, col_types)
        assert bounds["machine_id"]["options"] == ["M-01", "M-02", "M-03"]

        # Valid date_range with inclusive date-only end bound
        day_filtered = apply_filters(
            df,
            [
                FilterSpec(
                    column="timestamp",
                    logical_type="datetime",
                    operator="date_range",
                    min_value="2025-03-01",
                    max_value="2025-03-01",
                )
            ],
        )
        # 24 unique hours on 2025-03-01 + 6 duplicate rows from hours 10..15 = 30 rows
        assert len(day_filtered) == 30

        # Valid filter yielding 0 rows must return empty DataFrame cleanly
        zero_filtered = apply_filters(
            df,
            [
                FilterSpec(
                    column="temperature_c",
                    logical_type="numeric",
                    operator="numeric_range",
                    min_value=9999.0,
                    max_value=10000.0,
                )
            ],
        )
        assert zero_filtered.empty
        assert list(zero_filtered.columns) == list(df.columns)

    def test_filter_mismatch_errors_and_all_nan_bounds(self) -> None:
        df = pd.DataFrame(
            {
                "cat": ["A", "B"],
                "num": [10.0, 20.0],
                "all_nan": [np.nan, np.nan],
            }
        )
        bounds = get_filter_bounds(
            df, {"cat": "categorical", "num": "numeric", "all_nan": "numeric"}
        )
        assert bounds["all_nan"]["bounds"] is None

        with pytest.raises(IncompatibleSelectionError, match="does not exist"):
            apply_filters(
                df,
                [FilterSpec(column="missing_col", logical_type="categorical", operator="in", values=["A"])],
            )

        with pytest.raises(IncompatibleSelectionError):
            apply_filters(
                df,
                [
                    FilterSpec(
                        column="cat",
                        logical_type="numeric",
                        operator="numeric_range",
                        min_value=0,
                        max_value=10,
                    )
                ],
            )

        with pytest.raises(IncompatibleSelectionError):
            apply_filters(
                df,
                [
                    FilterSpec(
                        column="num",
                        logical_type="numeric",
                        operator="numeric_range",
                        min_value=50,
                        max_value=10,
                    )
                ],
            )


class TestKPICalculator:
    """Verify all 6 KPI aggregations and edge-case defenses."""

    @pytest.mark.parametrize("agg", ["count", "sum", "mean", "min", "max", "std"])
    def test_all_six_kpi_aggregations_on_student_performance(
        self, sample_dataset_paths: dict[str, Path], agg: str
    ) -> None:
        df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        spec = KPISpec(
            title=f"Final Score ({agg})",
            column="final_score",
            aggregation=agg,  # type: ignore[arg-type]
        )
        res = compute_kpi(df, spec)
        assert res["value"] is not None
        assert res["formatted_value"] != "N/A"
        assert res["warning"] is None

    def test_kpi_guardrails_non_numeric_empty_nan_and_single_std(self) -> None:
        df = pd.DataFrame(
            {
                "label": ["a", "b", "c"],
                "all_nan": [np.nan, np.nan, np.nan],
                "single": [42.0, np.nan, np.nan],
                "with_inf": [10.0, np.inf, 20.0],
            }
        )
        with pytest.raises(IncompatibleSelectionError, match="numeric column"):
            compute_kpi(df, KPISpec(title="Bad Sum", column="label", aggregation="sum"))

        nan_res = compute_kpi(df, KPISpec(title="NaN Mean", column="all_nan", aggregation="mean"))
        assert nan_res["value"] is None
        assert nan_res["formatted_value"] == "N/A"

        std_res = compute_kpi(df, KPISpec(title="Single Std", column="single", aggregation="std"))
        assert std_res["value"] is None
        assert "at least 2" in (std_res["warning"] or "")

        inf_res = compute_kpi(df, KPISpec(title="Inf Mean", column="with_inf", aggregation="mean"))
        assert inf_res["value"] == pytest.approx(15.0)

        empty_df = df.iloc[0:0]
        empty_sum = compute_kpi(empty_df, KPISpec(title="Empty Sum", column="single", aggregation="sum"))
        assert empty_sum["value"] is None
        assert empty_sum["is_empty"] is True
        empty_cnt = compute_kpi(empty_df, KPISpec(title="Empty Cnt", column="label", aggregation="count"))
        assert empty_cnt["value"] == 0


class TestPlotlyChartBuilders:
    """Verify all 7 chart types, high-cardinality pie grouping, and compatibility errors."""

    def test_all_seven_charts_across_domain_datasets(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        retail_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        retail_types = detect_column_types(retail_df)

        student_df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        student_types = detect_column_types(student_df)

        sensor_df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        sensor_types = detect_column_types(sensor_df)

        # 1. Bar (retail_sales)
        fig_bar, w1 = build_chart(
            retail_df,
            ChartSpec(
                title="Revenue by Category",
                chart_type="bar",
                x_col="category",
                y_col="total_revenue",
                aggregation="sum",
            ),
            retail_types,
        )
        assert isinstance(fig_bar, go.Figure) and w1 == []

        # 2. Line (industrial_sensors chronological)
        fig_line, w2 = build_chart(
            sensor_df,
            ChartSpec(
                title="Temperature Over Time",
                chart_type="line",
                x_col="timestamp",
                y_col="temperature_c",
                aggregation="mean",
            ),
            sensor_types,
        )
        assert isinstance(fig_line, go.Figure) and w2 == []

        # 3. Pie (retail_sales low cardinality)
        fig_pie, w3 = build_chart(
            retail_df,
            ChartSpec(
                title="Revenue Share by Payment",
                chart_type="pie",
                x_col="payment_method",
                y_col="total_revenue",
                aggregation="sum",
            ),
            retail_types,
        )
        assert isinstance(fig_pie, go.Figure) and w3 == []

        # 4. Scatter (student_performance)
        fig_scatter, w4 = build_chart(
            student_df,
            ChartSpec(
                title="Study Hours vs Final Score",
                chart_type="scatter",
                x_col="study_hours_per_week",
                y_col="final_score",
                color_col="outcome",
            ),
            student_types,
        )
        assert isinstance(fig_scatter, go.Figure) and w4 == []

        # 5. Histogram (student_performance)
        fig_hist, w5 = build_chart(
            student_df,
            ChartSpec(
                title="Final Score Distribution",
                chart_type="histogram",
                x_col="final_score",
                nbins=15,
            ),
            student_types,
        )
        assert isinstance(fig_hist, go.Figure) and w5 == []

        # 6. Box (industrial_sensors)
        fig_box, w6 = build_chart(
            sensor_df,
            ChartSpec(
                title="Vibration by Machine",
                chart_type="box",
                x_col="machine_id",
                y_col="vibration_mm_s",
            ),
            sensor_types,
        )
        assert isinstance(fig_box, go.Figure) and w6 == []

        # 7. Heatmap (industrial_sensors correlation matrix)
        fig_heat, w7 = build_chart(
            sensor_df,
            ChartSpec(title="Sensor Correlations", chart_type="heatmap"),
            sensor_types,
        )
        assert isinstance(fig_heat, go.Figure) and w7 == []

    def test_high_cardinality_pie_groups_into_other_with_warning(self) -> None:
        df = pd.DataFrame(
            {
                "segment": [f"Seg_{i:02d}" for i in range(20)],
                "amount": [float(100 - i) for i in range(20)],
            }
        )
        col_types = detect_column_types(df)
        fig, warnings = build_chart(
            df,
            ChartSpec(
                title="Segments",
                chart_type="pie",
                x_col="segment",
                y_col="amount",
                aggregation="sum",
            ),
            col_types,
        )
        assert isinstance(fig, go.Figure)
        assert len(warnings) == 1
        assert "Other" in warnings[0]
        labels = list(fig.data[0]["labels"])
        assert len(labels) == 12
        assert "Other" in labels

    def test_chart_compatibility_guardrails(self) -> None:
        df = pd.DataFrame(
            {
                "cat": ["A", "B", "C"],
                "cat2": ["X", "Y", "Z"],
                "num": [10.0, -5.0, 30.0],
            }
        )
        col_types = {"cat": "categorical", "cat2": "categorical", "num": "numeric"}

        # Sum on categorical y_col
        with pytest.raises(IncompatibleSelectionError):
            build_chart(
                df,
                ChartSpec(title="Bad Bar", chart_type="bar", x_col="cat", y_col="cat2", aggregation="sum"),
                col_types,
            )

        # Scatter with categorical axis
        with pytest.raises(IncompatibleSelectionError):
            build_chart(
                df,
                ChartSpec(title="Bad Scatter", chart_type="scatter", x_col="cat", y_col="num"),
                col_types,
            )

        # Histogram on categorical axis
        with pytest.raises(IncompatibleSelectionError):
            build_chart(
                df,
                ChartSpec(title="Bad Hist", chart_type="histogram", x_col="cat"),
                col_types,
            )

        # Box on categorical axis
        with pytest.raises(IncompatibleSelectionError):
            build_chart(
                df,
                ChartSpec(title="Bad Box", chart_type="box", x_col="cat", y_col="cat2"),
                col_types,
            )

        # Negative values in pie chart
        with pytest.raises(IncompatibleSelectionError, match="negative"):
            build_chart(
                df,
                ChartSpec(title="Neg Pie", chart_type="pie", x_col="cat", y_col="num", aggregation="sum"),
                col_types,
            )

        # Heatmap with < 2 numeric columns
        with pytest.raises(IncompatibleSelectionError, match="at least 2 numeric"):
            build_chart(
                df,
                ChartSpec(title="Bad Heatmap", chart_type="heatmap"),
                col_types,
            )

        # Empty DataFrame
        with pytest.raises(EmptyDatasetError):
            build_chart(
                df.iloc[0:0],
                ChartSpec(title="Empty", chart_type="histogram", x_col="num"),
                col_types,
            )
