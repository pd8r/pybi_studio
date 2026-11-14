"""Unit tests for Phase 1: data ingestion, type detection, profiling, contracts, and core rules."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from core.contracts import (
    ChartSpec,
    CleaningStep,
    FilterSpec,
    KPISpec,
    MLConfig,
    ReportConfig,
    SessionStateContract,
)
from core.data_manager import detect_column_types, load_dataset, profile_dataset
from core.exceptions import DatasetValidationError, EmptyDatasetError


class TestSampleDatasetsEndToEnd:
    """Verify ingestion, type detection, and profiling across all 3 sample domain datasets."""

    def test_load_and_profile_retail_sales(self, sample_dataset_paths: dict[str, Path]) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        snapshot = df.copy()
        col_types = detect_column_types(df)
        profile = profile_dataset(df, col_types)

        assert df.equals(snapshot)
        assert col_types["order_date"] == "datetime"
        assert col_types["units_sold"] == "numeric"
        assert col_types["total_revenue"] == "numeric"
        assert col_types["region"] == "categorical"
        assert col_types["is_returned"] == "boolean"
        assert profile["dataset_stats"]["row_count"] == 205
        assert profile["dataset_stats"]["duplicate_row_count"] == 5
        assert any("duplicate row" in w.lower() for w in profile["warnings"])

    def test_load_and_profile_student_performance(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        raw_bytes = sample_dataset_paths["student"].read_bytes()
        df = load_dataset(io.BytesIO(raw_bytes), "student_performance.xlsx")
        col_types = detect_column_types(df)
        profile = profile_dataset(df, col_types)

        assert col_types["assessment_date"] == "datetime"
        assert col_types["study_hours_per_week"] == "numeric"
        assert col_types["final_score"] == "numeric"
        assert col_types["internet_access"] == "boolean"
        assert col_types["outcome"] == "categorical"
        assert profile["dataset_stats"]["row_count"] == 154
        assert profile["dataset_stats"]["duplicate_row_count"] == 4
        assert profile["columns"]["final_score"]["mean"] is not None
        assert len(profile["columns"]["outcome"]["top_values"]) == 2

    def test_load_and_profile_industrial_sensors(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        col_types = detect_column_types(df)
        profile = profile_dataset(df, col_types)

        assert col_types["timestamp"] == "datetime"
        assert col_types["temperature_c"] == "numeric"
        assert col_types["vibration_mm_s"] == "numeric"
        assert col_types["machine_id"] == "categorical"
        assert col_types["anomaly_detected"] == "boolean"
        assert profile["dataset_stats"]["row_count"] == 246
        assert profile["dataset_stats"]["duplicate_row_count"] == 6
        assert profile["columns"]["timestamp"]["min"] is not None
        assert profile["columns"]["timestamp"]["max"] is not None


class TestLoadDatasetEdgeCases:
    """Verify encoding, delimiter, and corrupt/empty file safeguards."""

    @pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
    def test_csv_delimiter_detection(self, delimiter: str) -> None:
        csv_text = f"col_a{delimiter}col_b{delimiter}col_c\n1{delimiter}alpha{delimiter}10.5\n2{delimiter}beta{delimiter}20.0\n"
        df = load_dataset(io.BytesIO(csv_text.encode("utf-8")), "sample.csv")
        assert list(df.columns) == ["col_a", "col_b", "col_c"]
        assert len(df) == 2

    def test_csv_latin1_encoding(self) -> None:
        csv_text = "city;metric\nMontréal;42.5\nSão Paulo;38.1\n"
        df = load_dataset(io.BytesIO(csv_text.encode("latin-1")), "cities.csv")
        assert df.loc[0, "city"] == "Montréal"
        assert df.loc[1, "city"] == "São Paulo"

    def test_csv_utf8_bom_encoding(self) -> None:
        csv_text = "id,label\n1,ok\n2,done\n"
        df = load_dataset(io.BytesIO(csv_text.encode("utf-8-sig")), "bom.csv")
        assert list(df.columns) == ["id", "label"]

    @pytest.mark.parametrize(
        "payload,filename",
        [
            (b"", "empty.csv"),
            (b"   \n\t\n", "whitespace.csv"),
            (b"col_a,col_b\n", "headers_only.csv"),
        ],
    )
    def test_empty_csv_raises_empty_dataset_error(self, payload: bytes, filename: str) -> None:
        with pytest.raises(EmptyDatasetError):
            load_dataset(io.BytesIO(payload), filename)

    def test_empty_xlsx_raises_empty_dataset_error(self, empty_xlsx_bytes: bytes) -> None:
        with pytest.raises(EmptyDatasetError):
            load_dataset(io.BytesIO(empty_xlsx_bytes), "empty.xlsx")

    def test_corrupt_xlsx_raises_validation_error(self) -> None:
        with pytest.raises(DatasetValidationError):
            load_dataset(io.BytesIO(b"not-a-valid-zip-excel-file"), "broken.xlsx")

    def test_binary_csv_raises_validation_error(self) -> None:
        with pytest.raises(DatasetValidationError):
            load_dataset(io.BytesIO(b"\x00\x01\x02\x03binary"), "binary.csv")

    def test_unsupported_extension_and_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetValidationError):
            load_dataset(io.BytesIO(b"{}"), "data.json")
        with pytest.raises(DatasetValidationError):
            load_dataset(tmp_path / "does_not_exist.csv")


class TestTypeDetectionAndProfilingEdgeCases:
    """Verify mixed timestamps, 100% NaN columns, infinities, and high cardinality guards."""

    def test_mixed_datetime_strings_do_not_crash(self) -> None:
        df = pd.DataFrame(
            {
                "event_ts": [
                    "2025-01-01T08:00:00",
                    "2025-01-02T09:30:00",
                    "2025-01-03T10:15:00",
                    "not_a_timestamp",
                ],
                "year_code": ["1999", "2000", "2001", "2002"],
                "code_id": ["M-01", "M-02", "TXN-1000", "v1.2"],
                "flag": ["True", "False", "true", None],
            }
        )
        types = detect_column_types(df)
        assert types["event_ts"] == "datetime"
        assert types["year_code"] == "categorical"
        assert types["code_id"] == "categorical"
        assert types["flag"] == "boolean"

        profile = profile_dataset(df, types)
        assert any("unparseable datetime" in w for w in profile["columns"]["event_ts"]["warnings"])

    def test_all_nan_constant_infinite_and_high_cardinality(self) -> None:
        df = pd.DataFrame(
            {
                "all_missing": [np.nan] * 25,
                "constant_col": ["same"] * 25,
                "with_inf": [1.0, 2.0, np.inf] + [3.0] * 22,
                "high_card": [f"item_{i}" for i in range(25)],
            }
        )
        types = detect_column_types(df)
        profile = profile_dataset(df, types)

        assert profile["columns"]["all_missing"]["min"] is None
        assert profile["columns"]["all_missing"]["mean"] is None
        assert any("100% missing" in w for w in profile["columns"]["all_missing"]["warnings"])
        assert any("constant" in w.lower() for w in profile["columns"]["constant_col"]["warnings"])
        assert any("infinite" in w.lower() for w in profile["columns"]["with_inf"]["warnings"])
        assert any("high cardinality" in w.lower() for w in profile["columns"]["high_card"]["warnings"])

    def test_empty_df_and_mismatched_schema_raise(self) -> None:
        empty_df = pd.DataFrame(columns=["a", "b"])
        with pytest.raises(EmptyDatasetError):
            detect_column_types(empty_df)
        with pytest.raises(EmptyDatasetError):
            profile_dataset(empty_df, {"a": "numeric", "b": "numeric"})

        valid_df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        with pytest.raises(DatasetValidationError):
            profile_dataset(valid_df, {"a": "numeric"})


class TestContractsAndArchitectureRules:
    """Verify Pydantic v2 contracts and GEMINI.md layer decoupling rules."""

    def test_ml_config_prevents_target_leakage_and_validates_chronological(self) -> None:
        with pytest.raises(ValidationError, match="target_col"):
            MLConfig(
                task_type="regression",
                target_col="y",
                feature_cols=["x1", "y"],
                model_name="ridge",
            )

        with pytest.raises(ValidationError, match="datetime_col"):
            MLConfig(
                task_type="classification",
                target_col="label",
                feature_cols=["f1", "f2"],
                model_name="random_forest_classifier",
                split_strategy="chronological",
            )

        valid_ml = MLConfig(
            task_type="classification",
            target_col="label",
            feature_cols=["f1", "f2"],
            model_name="gaussian_nb",
            split_strategy="chronological",
            datetime_col="ts",
        )
        assert valid_ml.split_strategy == "chronological"

    def test_report_config_json_roundtrip_and_referenced_columns(self) -> None:
        report = ReportConfig(
            report_name="Generic Audit",
            required_columns=["col_a", "col_b"],
            cleaning_steps=[CleaningStep(operation="drop_duplicates")],
            filters=[FilterSpec(column="col_b", logical_type="categorical", operator="in", values=["x"])],
            kpis=[KPISpec(title="Mean A", column="col_a", aggregation="mean")],
            charts=[ChartSpec(title="Bar", chart_type="bar", x_col="col_b", y_col="col_a", aggregation="sum")],
        )
        restored = ReportConfig.model_validate_json(report.model_dump_json())
        assert restored.report_name == "Generic Audit"
        assert restored.get_referenced_columns() == {"col_a", "col_b"}

    def test_session_state_contract_defaults(self) -> None:
        state = SessionStateContract()
        assert state.raw_df is None
        assert state.cleaning_steps == []
        assert state.column_types == {}

    def test_core_modules_have_no_streamlit_or_inplace_true(self, project_root: Path) -> None:
        core_files = list((project_root / "core").glob("*.py"))
        assert len(core_files) >= 3
        for py_file in core_files:
            content = py_file.read_text(encoding="utf-8")
            assert "streamlit" not in content.lower(), f"Forbidden streamlit reference in {py_file}"
            assert "inplace=True" not in content, f"Forbidden inplace=True in {py_file}"
