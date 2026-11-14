"""Unit tests for Phase 2: non-destructive data cleaning recipe engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.contracts import CleaningStep
from core.data_cleaner import (
    apply_cleaning_step,
    compute_cleaning_delta,
    run_cleaning_recipe,
)
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    IncompatibleSelectionError,
)


class TestImmutabilityAndRecipeExecution:
    """Verify raw_df is strictly untouched across single steps and multi-step recipes."""

    def test_raw_df_never_mutated_across_recipe(self) -> None:
        raw_df = pd.DataFrame(
            {
                "id": [1, 1, 2, 3, 4],
                "score": ["10.5", "10.5", "20.0", None, "bad"],
                "city": ["Paris", "Paris", None, "Lyon", "Nice"],
                "created_at": [
                    "2025-01-01",
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                ],
            }
        )
        snapshot = raw_df.copy(deep=True)

        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="cast_numeric", columns=["score"]),
            CleaningStep(operation="impute_median", columns=["score"]),
            CleaningStep(operation="impute_mode", columns=["city"]),
            CleaningStep(operation="cast_datetime", columns=["created_at"]),
        ]

        cleaned_df, reports = run_cleaning_recipe(raw_df, recipe)

        pd.testing.assert_frame_equal(raw_df, snapshot)
        assert cleaned_df is not raw_df
        assert len(reports) == 5
        assert reports[0]["rows_removed"] == 1
        assert reports[1]["invalid_cast_counts"]["score"] == 1
        assert reports[2]["cells_imputed"] == 2
        assert reports[3]["cells_imputed"] == 1
        assert pd.api.types.is_datetime64_any_dtype(cleaned_df["created_at"])
        assert cleaned_df.isna().sum().sum() == 0

    def test_empty_and_disabled_steps(self) -> None:
        raw_df = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", "y"]})
        snapshot = raw_df.copy(deep=True)

        cleaned_empty, reports_empty = run_cleaning_recipe(raw_df, [])
        assert cleaned_empty is not raw_df
        assert reports_empty == []
        pd.testing.assert_frame_equal(cleaned_empty, snapshot)

        disabled_step = CleaningStep(
            operation="impute_mean", columns=["a"], enabled=False
        )
        cleaned_skip, reports_skip = run_cleaning_recipe(raw_df, [disabled_step])
        assert reports_skip[0]["skipped"] is True
        assert cleaned_skip["a"].isna().sum() == 1
        pd.testing.assert_frame_equal(raw_df, snapshot)


class TestCleaningOperationsAndEdgeCases:
    """Verify all 9 cleaning operations and strict guardrails on invalid inputs."""

    def test_impute_mean_on_all_nan_column_raises(self) -> None:
        df = pd.DataFrame({"all_nan": [np.nan, np.nan, np.nan], "ok": [1.0, 2.0, 3.0]})
        step = CleaningStep(operation="impute_mean", columns=["all_nan"])
        with pytest.raises(IncompatibleSelectionError, match="100% missing"):
            apply_cleaning_step(df, step)

    def test_impute_mode_on_all_nan_column_raises(self) -> None:
        df = pd.DataFrame({"all_nan": [None, None], "ok": ["a", "b"]})
        step = CleaningStep(operation="impute_mode", columns=["all_nan"])
        with pytest.raises(IncompatibleSelectionError, match="100% missing"):
            apply_cleaning_step(df, step)

    @pytest.mark.parametrize("operation", ["impute_mean", "impute_median"])
    def test_impute_mean_or_median_on_text_or_bool_raises(self, operation: str) -> None:
        df = pd.DataFrame({"text_col": ["a", "b", None], "flag": [True, False, True]})
        with pytest.raises(IncompatibleSelectionError, match="requires numeric"):
            apply_cleaning_step(df, CleaningStep(operation=operation, columns=["text_col"]))
        with pytest.raises(IncompatibleSelectionError, match="requires numeric"):
            apply_cleaning_step(df, CleaningStep(operation=operation, columns=["flag"]))

    def test_impute_mean_on_nullable_int64_with_fractional_mean(self) -> None:
        df = pd.DataFrame({"qty": pd.Series([1, 2, pd.NA, 4], dtype="Int64")})
        cleaned, report = apply_cleaning_step(
            df, CleaningStep(operation="impute_mean", columns=["qty"])
        )
        assert report["cells_imputed"] == 1
        assert cleaned["qty"].isna().sum() == 0
        assert cleaned.loc[2, "qty"] == pytest.approx(7 / 3)

    def test_impute_constant_variants_and_guards(self) -> None:
        df = pd.DataFrame(
            {
                "cat": pd.Series(["A", None, "B"], dtype="category"),
                "num": [10.0, np.nan, 30.0],
            }
        )
        cleaned, report = apply_cleaning_step(
            df,
            CleaningStep(
                operation="impute_constant", columns=["cat"], params={"value": "Unknown"}
            ),
        )
        assert report["cells_imputed"] == 1
        assert cleaned.loc[1, "cat"] == "Unknown"

        with pytest.raises(IncompatibleSelectionError):
            apply_cleaning_step(
                df,
                CleaningStep(
                    operation="impute_constant",
                    columns=["num"],
                    params={"value": "not_a_number"},
                ),
            )

        with pytest.raises(IncompatibleSelectionError):
            apply_cleaning_step(
                df, CleaningStep(operation="impute_constant", columns=["num"], params={})
            )

    def test_cast_numeric_tracks_invalid_values(self) -> None:
        df = pd.DataFrame({"raw_val": [" 42 ", "abc", "3.14", None, "xyz"]})
        cleaned, report = apply_cleaning_step(
            df, CleaningStep(operation="cast_numeric", columns=["raw_val"])
        )
        assert pd.api.types.is_numeric_dtype(cleaned["raw_val"])
        assert report["invalid_cast_counts"]["raw_val"] == 2
        assert len(report["warnings"]) == 1
        assert "2 non-null value(s)" in report["warnings"][0]
        assert cleaned["raw_val"].isna().sum() == 3

    def test_cast_datetime_tracks_invalid_values(self) -> None:
        df = pd.DataFrame(
            {"ts": ["2025-01-01T00:00:00", "bad_ts", None, "2025-01-03T12:00:00"]}
        )
        cleaned, report = apply_cleaning_step(
            df, CleaningStep(operation="cast_datetime", columns=["ts"])
        )
        assert pd.api.types.is_datetime64_any_dtype(cleaned["ts"])
        assert report["invalid_cast_counts"]["ts"] == 1
        assert len(report["warnings"]) == 1
        assert cleaned["ts"].isna().sum() == 2

    def test_cast_categorical_preserves_missing_values(self) -> None:
        df = pd.DataFrame({"code": [101, np.nan, 202]})
        cleaned, report = apply_cleaning_step(
            df, CleaningStep(operation="cast_categorical", columns=["code"])
        )
        assert report["invalid_cast_counts"]["code"] == 0
        assert cleaned["code"].isna().sum() == 1
        assert detect_column_types(cleaned)["code"] == "categorical"

    def test_drop_missing_rows_all_removed_raises_empty_dataset_error(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3], "b": [np.nan, np.nan, np.nan]})
        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="drop_missing_rows", columns=["b"]),
        ]
        with pytest.raises(EmptyDatasetError, match="100% of rows"):
            run_cleaning_recipe(df, recipe)

    def test_drop_duplicates_subset_and_missing_column_guards(self) -> None:
        df = pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 2, 3]})
        cleaned, report = apply_cleaning_step(
            df, CleaningStep(operation="drop_duplicates", columns=["k"])
        )
        assert len(cleaned) == 2
        assert report["rows_removed"] == 1

        with pytest.raises(IncompatibleSelectionError, match="not found"):
            apply_cleaning_step(
                df, CleaningStep(operation="impute_mean", columns=["nonexistent"])
            )

        with pytest.raises(EmptyDatasetError):
            run_cleaning_recipe(pd.DataFrame(columns=["a"]), [])

        with pytest.raises(DatasetValidationError):
            compute_cleaning_delta(df, "not_a_df")  # type: ignore[arg-type]


class TestCleaningDeltaAndSampleDatasets:
    """Verify delta computations and end-to-end recipes on all 3 domain datasets."""

    def test_end_to_end_retail_sales_cleaning(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        raw_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        snapshot = raw_df.copy(deep=True)

        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="cast_datetime", columns=["order_date"]),
            CleaningStep(operation="impute_mode", columns=["region"]),
            CleaningStep(operation="impute_median", columns=["discount_pct"]),
            CleaningStep(operation="impute_mean", columns=["unit_price"]),
        ]
        cleaned_df, reports = run_cleaning_recipe(raw_df, recipe)
        delta = compute_cleaning_delta(raw_df, cleaned_df)

        pd.testing.assert_frame_equal(raw_df, snapshot)
        assert len(reports) == 5
        assert delta["raw_row_count"] == 205
        assert delta["cleaned_row_count"] == 200
        assert delta["row_count_delta"] == -5
        assert delta["raw_duplicate_count"] == 5
        assert delta["cleaned_duplicate_count"] == 0
        assert delta["duplicate_count_delta"] == -5
        assert delta["cleaned_missing_cells"] == 0
        assert delta["missing_reduction_pct"] == 100.0
        assert pd.api.types.is_datetime64_any_dtype(cleaned_df["order_date"])

    def test_end_to_end_student_performance_cleaning(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        raw_df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        snapshot = raw_df.copy(deep=True)

        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="cast_datetime", columns=["assessment_date"]),
            CleaningStep(
                operation="impute_constant",
                columns=["parental_education"],
                params={"value": "Unknown"},
            ),
            CleaningStep(
                operation="impute_median",
                columns=["study_hours_per_week", "attendance_rate"],
            ),
        ]
        cleaned_df, reports = run_cleaning_recipe(raw_df, recipe)
        delta = compute_cleaning_delta(raw_df, cleaned_df)

        pd.testing.assert_frame_equal(raw_df, snapshot)
        assert len(reports) == 4
        assert delta["cleaned_row_count"] == 150
        assert delta["cleaned_duplicate_count"] == 0
        assert delta["cleaned_missing_cells"] == 0
        assert "Unknown" in cleaned_df["parental_education"].values

    def test_end_to_end_industrial_sensors_cleaning(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        raw_df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        snapshot = raw_df.copy(deep=True)

        recipe = [
            CleaningStep(operation="drop_duplicates"),
            CleaningStep(operation="cast_datetime", columns=["timestamp"]),
            CleaningStep(
                operation="impute_mean",
                columns=["temperature_c", "vibration_mm_s", "pressure_bar"],
            ),
        ]
        cleaned_df, reports = run_cleaning_recipe(raw_df, recipe)
        delta = compute_cleaning_delta(raw_df, cleaned_df)

        pd.testing.assert_frame_equal(raw_df, snapshot)
        assert len(reports) == 3
        assert delta["cleaned_row_count"] == 240
        assert delta["cleaned_duplicate_count"] == 0
        assert delta["cleaned_missing_cells"] == 0
        assert delta["missing_reduction_pct"] == 100.0
        assert pd.api.types.is_datetime64_any_dtype(cleaned_df["timestamp"])
