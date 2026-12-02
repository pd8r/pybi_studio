"""Unit and UI integration tests for Phase 11: Live Real-Time Streaming & Anomaly Radar."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from core.data_manager import detect_column_types, load_dataset
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    IncompatibleSelectionError,
)
from core.stream_engine import (
    STREAM_SEQ_COL,
    build_live_stream_figure,
    detect_stream_anomalies,
    prepare_stream_frame,
    slice_stream_window,
)


class TestStreamPreparationAndWindowing:
    """Verify chronological sorting, sequential fallback, and bounded sliding windows."""

    def test_prepare_stream_frame_sorts_chronologically_without_mutation(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        snapshot = shuffled.copy(deep=True)
        col_types = detect_column_types(shuffled)

        stream_df = prepare_stream_frame(shuffled, col_types)
        pd.testing.assert_frame_equal(shuffled, snapshot)
        parsed = pd.to_datetime(stream_df["timestamp"])
        assert parsed.is_monotonic_increasing

    def test_prepare_stream_frame_without_datetime_adds_sequence_index(self) -> None:
        df = pd.DataFrame({"val": [10.0, 20.0, 30.0, 40.0], "cat": ["A", "B", "A", "B"]})
        snapshot = df.copy(deep=True)
        stream_df = prepare_stream_frame(df, {"val": "numeric", "cat": "categorical"})

        pd.testing.assert_frame_equal(df, snapshot)
        assert STREAM_SEQ_COL in stream_df.columns
        assert stream_df[STREAM_SEQ_COL].tolist() == [1, 2, 3, 4]
        assert stream_df["val"].tolist() == [10.0, 20.0, 30.0, 40.0]

    def test_prepare_and_slice_guards(self) -> None:
        with pytest.raises(EmptyDatasetError):
            prepare_stream_frame(pd.DataFrame(columns=["a"]), {"a": "numeric"})
        with pytest.raises(DatasetValidationError):
            prepare_stream_frame("not_a_df", {})  # type: ignore[arg-type]

        df = pd.DataFrame({"x": list(range(50))})
        with pytest.raises(IncompatibleSelectionError):
            prepare_stream_frame(df, {"x": "numeric"}, time_col="missing_ts")
        with pytest.raises(IncompatibleSelectionError):
            slice_stream_window(df, cursor=10, window_size=0)

        w_mid = slice_stream_window(df, cursor=30, window_size=10)
        assert w_mid["x"].tolist() == list(range(20, 30))

        w_start = slice_stream_window(df, cursor=4, window_size=20)
        assert w_start["x"].tolist() == [0, 1, 2, 3]

        w_over = slice_stream_window(df, cursor=999, window_size=5)
        assert w_over["x"].tolist() == [45, 46, 47, 48, 49]

        w_neg = slice_stream_window(df, cursor=-10, window_size=5)
        assert w_neg.empty


class TestStreamAnomalyDetectionAndCharting:
    """Verify z-score anomaly radar, edge-case guards, and Plotly figure generation."""

    def test_synthetic_spike_detection_and_figure_markers(self) -> None:
        rng = np.random.default_rng(123)
        baseline = list(rng.normal(50.0, 1.0, size=30))
        values = baseline + [95.0]
        window_df = pd.DataFrame(
            {
                "ts": pd.date_range("2025-01-01", periods=len(values), freq="min"),
                "reading": values,
            }
        )

        res = detect_stream_anomalies(window_df, "reading", z_threshold=2.5)
        assert res["anomaly_count"] == 1
        assert res["latest_is_anomaly"] is True
        assert res["latest_value"] == pytest.approx(95.0)
        assert res["latest_zscore"] is not None and res["latest_zscore"] >= 2.5
        assert res["anomaly_positions"] == [30]
        assert len(res["anomaly_rows"]) == 1
        assert "z_score" in res["anomaly_rows"].columns
        assert res["upper_bound"] is not None and res["lower_bound"] is not None

        fig = build_live_stream_figure(window_df, "ts", "reading", res)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2
        assert fig.data[1].name == "Anomaly Spike"
        assert fig.data[1].marker.color == "#EF4444"

    def test_constant_std_zero_and_small_window_edge_cases(self) -> None:
        const_df = pd.DataFrame({"m": [42.0] * 15})
        const_res = detect_stream_anomalies(const_df, "m", z_threshold=2.5)
        assert const_res["anomaly_count"] == 0
        assert const_res["latest_is_anomaly"] is False
        assert const_res["window_std"] == 0.0
        assert const_res["latest_zscore"] is None
        assert const_res["upper_bound"] is None

        small_df = pd.DataFrame({"m": [1.0, 2.0, 3.0, 100.0]})
        small_res = detect_stream_anomalies(small_df, "m", z_threshold=2.5)
        assert small_res["anomaly_count"] == 0
        assert small_res["latest_zscore"] is None
        assert small_res["upper_bound"] is None

        empty_res = detect_stream_anomalies(const_df.iloc[0:0], "m")
        assert empty_res["latest_value"] is None
        assert empty_res["anomaly_count"] == 0

        # Invalid metric / threshold guards
        bad_df = pd.DataFrame({"label": ["a", "b", "c", "d", "e"]})
        with pytest.raises(IncompatibleSelectionError):
            detect_stream_anomalies(bad_df, "label")
        with pytest.raises(IncompatibleSelectionError):
            detect_stream_anomalies(const_df, "missing_col")
        with pytest.raises(IncompatibleSelectionError):
            detect_stream_anomalies(const_df, "m", z_threshold=0.0)

    def test_real_datasets_stream_and_figure(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        for key, filename, metric_col, time_col in (
            ("sensors", "industrial_sensors.csv", "vibration_mm_s", "timestamp"),
            ("retail", "retail_sales.csv", "total_revenue", "order_date"),
        ):
            df = load_dataset(sample_dataset_paths[key], filename)
            col_types = detect_column_types(df)
            stream_df = prepare_stream_frame(df, col_types)
            window_df = slice_stream_window(stream_df, cursor=60, window_size=40)
            res = detect_stream_anomalies(window_df, metric_col, z_threshold=2.5)
            fig = build_live_stream_figure(window_df, time_col, metric_col, res)

            assert isinstance(fig, go.Figure)
            assert res["window_mean"] is not None
            assert res["window_std"] is not None


class TestLiveStreamUIWiring:
    """Verify Live Stream Mode toggle, controls, and clean reset on dataset switch."""

    def test_live_stream_toggle_and_dataset_reset(self, project_root: Path) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        at.button(key="load_sample_industrial_sensors.csv").click().run()
        assert not at.exception

        at.segmented_control(key="active_workspace").set_value("2. Visual Canvas").run()
        assert not at.exception

        at.toggle(key="stream_enabled").set_value(True).run()
        assert not at.exception
        assert at.session_state["stream_enabled"] is True
        assert at.session_state["stream_cursor"] > 0

        # Click Reset inside stream mode
        at.button(key="stream_btn_reset").click().run()
        assert not at.exception
        assert at.session_state["stream_running"] is False

        # Switch back to Data & Prep and load another dataset -> stream state resets cleanly
        at.segmented_control(key="active_workspace").set_value("1. Data & Prep").run()
        at.button(key="load_sample_student_performance.xlsx").click().run()
        assert not at.exception
        assert at.session_state["stream_enabled"] is False
        assert at.session_state["stream_running"] is False
        assert at.session_state["stream_cursor"] == 0
