"""Unit tests for Phase 5: leak-free ML pipeline, evaluation, and What-If inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer

from core.contracts import MLConfig
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import EmptyDatasetError, MLConfigurationError
from core.ml_pipeline import (
    build_preprocessor,
    predict_single_instance,
    train_and_evaluate,
    validate_ml_config,
)
from core.persistence import export_dataframe_csv


class TestMLAlgorithmsAcrossDomainDatasets:
    """Verify all mandatory algorithms and chronological splitting across all 3 datasets."""

    def test_linear_regression_and_naive_bayes_on_retail_sales(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        snapshot = df.copy(deep=True)
        col_types = detect_column_types(df)

        # Regression: linear_regression
        reg_cfg = MLConfig(
            task_type="regression",
            target_col="total_revenue",
            feature_cols=["units_sold", "unit_price", "discount_pct", "region", "category"],
            model_name="linear_regression",
            split_strategy="random",
            random_seed=42,
        )
        reg_res = train_and_evaluate(df, reg_cfg, col_types)
        pd.testing.assert_frame_equal(df, snapshot)
        assert set(reg_res["metrics"].keys()) == {"mae", "rmse", "r2"}
        assert reg_res["metrics"]["r2"] > 0.7
        assert isinstance(reg_res["figures"]["actual_vs_predicted"], go.Figure)
        assert isinstance(reg_res["figures"]["residuals"], go.Figure)
        assert any("chronological" in w.lower() for w in reg_res["warnings"])

        # Classification: GaussianNB with categorical features (verifies sparse_output=False)
        nb_cfg = MLConfig(
            task_type="classification",
            target_col="is_returned",
            feature_cols=["region", "category", "payment_method", "units_sold", "unit_price"],
            model_name="naive_bayes",
            split_strategy="random",
            random_seed=42,
        )
        nb_res = train_and_evaluate(df, nb_cfg, col_types)
        assert set(nb_res["metrics"].keys()) == {"accuracy", "precision", "recall", "f1"}
        assert isinstance(nb_res["figures"]["confusion_matrix"], go.Figure)
        assert len(export_dataframe_csv(nb_res["predictions_df"])) > 0

    def test_logistic_regression_svc_and_random_forest_on_student_performance(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        col_types = detect_column_types(df)

        for model_name in ("logistic_regression", "svc", "random_forest"):
            clf_cfg = MLConfig(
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
                split_strategy="random",
                random_seed=42,
            )
            res = train_and_evaluate(df, clf_cfg, col_types)
            assert res["positive_class"] == "Pass"
            assert 0.0 <= res["metrics"]["accuracy"] <= 1.0
            assert "prob_Pass" in res["predictions_df"].columns

        rf_reg_cfg = MLConfig(
            task_type="regression",
            target_col="final_score",
            feature_cols=[
                "program",
                "study_hours_per_week",
                "attendance_rate",
                "previous_score",
                "internet_access",
            ],
            model_name="random_forest",
            random_seed=42,
        )
        rf_res = train_and_evaluate(df, rf_reg_cfg, col_types)
        assert rf_res["metrics"]["mae"] >= 0.0

    def test_chronological_split_on_industrial_sensors(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        col_types = detect_column_types(df)

        cfg = MLConfig(
            task_type="regression",
            target_col="power_kw",
            feature_cols=[
                "machine_id",
                "shift",
                "temperature_c",
                "vibration_mm_s",
                "pressure_bar",
            ],
            model_name="linear_regression",
            split_strategy="chronological",
            datetime_col="timestamp",
            test_size=0.2,
        )
        res = train_and_evaluate(df, cfg, col_types)
        assert res["split_strategy"] == "chronological"
        assert res["metrics"]["r2"] > 0.75
        assert not any("consider 'chronological'" in w.lower() for w in res["warnings"])


class TestZeroDataLeakageAndPreprocessing:
    """Verify scaler/imputer statistics are fitted strictly on X_train."""

    def test_scaler_mean_matches_train_split_not_full_dataset(self) -> None:
        # Construct strongly drifting series so train mean != full dataset mean
        n = 100
        df = pd.DataFrame(
            {
                "ts": pd.date_range("2025-01-01", periods=n, freq="h").strftime(
                    "%Y-%m-%dT%H:%M:%S"
                ),
                "sensor_x": np.linspace(1.0, 1000.0, n),
                "zone": ["Z1" if i < 80 else "Z2" for i in range(n)],
                "target_y": np.linspace(10.0, 2000.0, n),
            }
        )
        col_types = detect_column_types(df)
        cfg = MLConfig(
            task_type="regression",
            target_col="target_y",
            feature_cols=["sensor_x", "zone"],
            model_name="linear_regression",
            split_strategy="chronological",
            datetime_col="ts",
            test_size=0.2,
        )
        res = train_and_evaluate(df, cfg, col_types)
        preprocessor: ColumnTransformer = res["pipeline"].named_steps["preprocessor"]
        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]

        expected_train_mean = df.iloc[:80]["sensor_x"].mean()
        full_mean = df["sensor_x"].mean()

        assert scaler.mean_[0] == pytest.approx(expected_train_mean)
        assert scaler.mean_[0] != pytest.approx(full_mean)
        # 'Z2' exists only in X_test -> must NOT appear in fitted encoder categories
        assert list(encoder.categories_[0]) == ["Z1"]

    def test_build_preprocessor_uses_dense_one_hot_encoding(self) -> None:
        prep = build_preprocessor(
            ["num_a", "cat_b"], {"num_a": "numeric", "cat_b": "categorical"}
        )
        assert isinstance(prep, ColumnTransformer)
        cat_pipe = {name: trans for name, trans, _ in prep.transformers}["cat"]
        assert cat_pipe.named_steps["encoder"].sparse_output is False


class TestMLEdgeCasesAndWhatIfInference:
    """Verify configuration guards, single-class test splits, and What-If predictions."""

    def test_invalid_ml_configurations_raise(self) -> None:
        df = pd.DataFrame(
            {
                "text_target": ["a", "b", "c", "a"] * 4,
                "num_col": np.linspace(1.0, 50.0, 16),
                "all_nan": [np.nan] * 16,
                "single_class": ["only"] * 16,
            }
        )
        col_types = detect_column_types(df)

        # Target in features blocked by Pydantic
        with pytest.raises(ValidationError):
            MLConfig(
                task_type="regression",
                target_col="num_col",
                feature_cols=["num_col", "text_target"],
                model_name="linear_regression",
            )

        # Target in features via model_construct also caught by validate_ml_config
        leaked_cfg = MLConfig.model_construct(
            task_type="regression",
            target_col="num_col",
            feature_cols=["num_col"],
            model_name="linear_regression",
            split_strategy="random",
            test_size=0.2,
            random_state=42,
        )
        with pytest.raises(MLConfigurationError, match="Data leakage"):
            validate_ml_config(df, leaked_cfg, col_types)

        # Regression on text target
        with pytest.raises(MLConfigurationError, match="numeric target"):
            validate_ml_config(
                df,
                MLConfig(
                    task_type="regression",
                    target_col="text_target",
                    feature_cols=["num_col"],
                    model_name="linear_regression",
                ),
                col_types,
            )

        # Classification with single class
        with pytest.raises(MLConfigurationError, match="at least 2"):
            validate_ml_config(
                df,
                MLConfig(
                    task_type="classification",
                    target_col="single_class",
                    feature_cols=["num_col"],
                    model_name="logistic_regression",
                ),
                col_types,
            )

        # 100% NaN feature
        with pytest.raises(MLConfigurationError, match="100% missing"):
            validate_ml_config(
                df,
                MLConfig(
                    task_type="regression",
                    target_col="num_col",
                    feature_cols=["all_nan"],
                    model_name="linear_regression",
                ),
                col_types,
            )

        # Empty DataFrame
        with pytest.raises(EmptyDatasetError):
            validate_ml_config(
                df.iloc[0:0],
                MLConfig(
                    task_type="regression",
                    target_col="num_col",
                    feature_cols=["text_target"],
                    model_name="linear_regression",
                ),
                col_types,
            )

    def test_single_class_test_split_after_chronological_slicing_raises(self) -> None:
        n = 30
        df = pd.DataFrame(
            {
                "ts": pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
                "x": np.arange(n, dtype=float),
                # First 24 rows alternate A/B; last 6 rows (20% test split) are all A
                "y": (["A", "B"] * 12) + (["A"] * 6),
            }
        )
        col_types = detect_column_types(df)
        cfg = MLConfig(
            task_type="classification",
            target_col="y",
            feature_cols=["x"],
            model_name="logistic_regression",
            split_strategy="chronological",
            datetime_col="ts",
            test_size=0.2,
        )
        with pytest.raises(MLConfigurationError, match="only 1 class"):
            train_and_evaluate(df, cfg, col_types)

    def test_too_few_rows_raises(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
        cfg = MLConfig(
            task_type="regression",
            target_col="y",
            feature_cols=["x"],
            model_name="linear_regression",
        )
        with pytest.raises(MLConfigurationError, match="At least 10"):
            train_and_evaluate(df, cfg, {"x": "numeric", "y": "numeric"})

    def test_predict_single_instance_what_if_inference(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        col_types = detect_column_types(df)

        cfg = MLConfig(
            task_type="classification",
            target_col="outcome",
            feature_cols=[
                "program",
                "study_hours_per_week",
                "attendance_rate",
                "previous_score",
                "internet_access",
            ],
            model_name="logistic_regression",
            positive_class="Pass",
        )
        res = train_and_evaluate(df, cfg, col_types)

        # Verify feature_metadata populated for UI What-If controls
        assert "study_hours_per_week" in res["feature_metadata"]
        assert "program" in res["feature_metadata"]

        # Valid prediction including unseen category ('Law') and missing numeric (None)
        pred_out = predict_single_instance(
            res["pipeline"],
            {
                "program": "Law",
                "study_hours_per_week": None,
                "attendance_rate": 92.0,
                "previous_score": 85.0,
                "internet_access": True,
            },
        )
        assert pred_out["prediction"] in {"Pass", "Fail"}
        assert pred_out["probabilities"] is not None
        assert sum(pred_out["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)

        # Missing feature or non-numeric input raises MLConfigurationError
        with pytest.raises(MLConfigurationError, match="Missing required feature"):
            predict_single_instance(res["pipeline"], {"program": "STEM"})

        with pytest.raises(MLConfigurationError, match="invalid value"):
            predict_single_instance(
                res["pipeline"],
                {
                    "program": "STEM",
                    "study_hours_per_week": "not_a_number",
                    "attendance_rate": 90.0,
                    "previous_score": 80.0,
                    "internet_access": True,
                },
            )
