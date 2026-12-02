"""Unit and UI integration tests for Phase 12: AutoML CV Tuning & Explainable AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from core.contracts import MLConfig
from core.data_manager import detect_column_types, load_dataset
from core.exceptions import EmptyDatasetError, MLConfigurationError
from core.ml_pipeline import train_and_evaluate
from core.xai_engine import compute_global_importance, explain_single_prediction


class TestLeakFreeAutoMLTuning:
    """Verify leak-free CV hyperparameter tuning for chronological and random splits."""

    def test_chronological_automl_tuning_uses_time_series_split_on_sensors(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["sensors"], "industrial_sensors.csv")
        snapshot = df.copy(deep=True)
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
            model_name="random_forest",
            split_strategy="chronological",
            datetime_col="timestamp",
            test_size=0.2,
            random_seed=42,
            enable_tuning=True,
            cv_folds=3,
        )
        res = train_and_evaluate(df, cfg, col_types)
        pd.testing.assert_frame_equal(df, snapshot)

        summary = res["tuning_summary"]
        assert summary["enabled"] is True
        assert summary["cv_strategy"].startswith("TimeSeriesSplit")
        assert isinstance(summary["best_cv_score"], float)
        assert len(summary["best_params"]) >= 1
        assert len(summary["trials"]) >= 1
        assert res["metrics"]["r2"] > 0.5

    def test_automl_tuning_has_zero_test_set_leakage(self) -> None:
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
            model_name="ridge",
            split_strategy="chronological",
            datetime_col="ts",
            test_size=0.2,
            enable_tuning=True,
            cv_folds=3,
        )
        res = train_and_evaluate(df, cfg, col_types)
        assert res["tuning_summary"]["enabled"] is True
        assert "alpha" in res["tuning_summary"]["best_params"]

        preprocessor: ColumnTransformer = res["pipeline"].named_steps["preprocessor"]
        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
        expected_train_mean = df.iloc[:80]["sensor_x"].mean()
        full_mean = df["sensor_x"].mean()
        assert np.isclose(scaler.mean_[0], expected_train_mean, atol=1e-6)
        assert not np.isclose(scaler.mean_[0], full_mean, atol=1.0)

    def test_random_tuning_across_retail_and_student_datasets(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        retail_df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        retail_types = detect_column_types(retail_df)

        # Linear regression has no tunable grid -> must succeed gracefully with CV score
        lr_cfg = MLConfig(
            task_type="regression",
            target_col="total_revenue",
            feature_cols=["units_sold", "unit_price", "discount_pct", "region", "category"],
            model_name="linear_regression",
            split_strategy="random",
            random_seed=42,
            enable_tuning=True,
        )
        lr_res = train_and_evaluate(retail_df, lr_cfg, retail_types)
        assert lr_res["tuning_summary"]["enabled"] is True
        assert lr_res["tuning_summary"]["cv_strategy"].startswith("KFold")
        assert isinstance(lr_res["tuning_summary"]["best_cv_score"], float)
        assert lr_res["tuning_summary"]["best_params"] == {}

        # Naive Bayes tuning on retail classification
        nb_cfg = MLConfig(
            task_type="classification",
            target_col="is_returned",
            feature_cols=["region", "category", "units_sold", "unit_price"],
            model_name="naive_bayes",
            split_strategy="random",
            random_seed=42,
            enable_tuning=True,
        )
        nb_res = train_and_evaluate(retail_df, nb_cfg, retail_types)
        assert nb_res["tuning_summary"]["cv_strategy"].startswith("StratifiedKFold")
        assert "var_smoothing" in nb_res["tuning_summary"]["best_params"]

        # Logistic Regression & SVC tuning on student performance
        student_df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        student_types = detect_column_types(student_df)
        for model_name, expected_param in (("logistic_regression", "C"), ("svc", "C")):
            clf_cfg = MLConfig(
                task_type="classification",
                target_col="outcome",
                feature_cols=[
                    "program",
                    "study_hours_per_week",
                    "attendance_rate",
                    "previous_score",
                    "internet_access",
                ],
                model_name=model_name,
                positive_class="Pass",
                split_strategy="random",
                random_seed=42,
                enable_tuning=True,
            )
            res = train_and_evaluate(student_df, clf_cfg, student_types)
            assert res["tuning_summary"]["enabled"] is True
            assert res["tuning_summary"]["cv_strategy"].startswith("StratifiedKFold")
            assert expected_param in res["tuning_summary"]["best_params"]


class TestExplainableAIEngine:
    """Verify global permutation importance and local Waterfall explanations."""

    def test_global_and_local_xai_for_regression(
        self, sample_dataset_paths: dict[str, Path]
    ) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)
        features = ["units_sold", "unit_price", "discount_pct", "region", "category"]

        cfg = MLConfig(
            task_type="regression",
            target_col="total_revenue",
            feature_cols=features,
            model_name="random_forest",
            split_strategy="random",
            random_seed=42,
        )
        res = train_and_evaluate(df, cfg, col_types)
        X_train_snap = res["X_train"].copy(deep=True)
        X_test_snap = res["X_test"].copy(deep=True)
        y_test_snap = res["y_test"].copy(deep=True)

        global_xai = compute_global_importance(
            res["pipeline"], res["X_test"], res["y_test"], "regression", random_seed=42
        )
        pd.testing.assert_frame_equal(res["X_test"], X_test_snap)
        pd.testing.assert_series_equal(res["y_test"], y_test_snap)

        ranked_names = [item["feature"] for item in global_xai["importances"]]
        assert set(ranked_names) == set(features)
        assert isinstance(global_xai["figure"], go.Figure)
        assert global_xai["figure"].data[0].type == "bar"

        what_if_inputs = {
            "units_sold": 25.0,
            "unit_price": 120.0,
            "discount_pct": 0.05,
            "region": res["feature_metadata"]["region"]["mode"],
            "category": res["feature_metadata"]["category"]["mode"],
        }
        local_xai = explain_single_prediction(
            res["pipeline"], res["X_train"], what_if_inputs, "regression"
        )
        pd.testing.assert_frame_equal(res["X_train"], X_train_snap)

        assert isinstance(local_xai["figure"], go.Figure)
        assert local_xai["figure"].data[0].type == "waterfall"
        assert len(local_xai["contributions"]) == len(features)
        total_delta = sum(item["delta"] for item in local_xai["contributions"])
        assert np.isclose(
            local_xai["baseline_value"] + total_delta,
            local_xai["predicted_value"],
            atol=1e-3,
        )

    @pytest.mark.parametrize("model_name", ["logistic_regression", "svc", "naive_bayes"])
    def test_global_and_local_xai_for_classification_including_svc_and_nb(
        self, sample_dataset_paths: dict[str, Path], model_name: str
    ) -> None:
        df = load_dataset(sample_dataset_paths["student"], "student_performance.xlsx")
        col_types = detect_column_types(df)
        features = [
            "program",
            "study_hours_per_week",
            "attendance_rate",
            "previous_score",
            "internet_access",
        ]
        cfg = MLConfig(
            task_type="classification",
            target_col="outcome",
            feature_cols=features,
            model_name=model_name,
            positive_class="Pass",
            split_strategy="random",
            random_seed=42,
        )
        res = train_and_evaluate(df, cfg, col_types)

        global_xai = compute_global_importance(
            res["pipeline"],
            res["X_test"],
            res["y_test"],
            "classification",
            positive_class="Pass",
            random_seed=42,
        )
        assert {item["feature"] for item in global_xai["importances"]} == set(features)
        assert isinstance(global_xai["figure"], go.Figure)

        what_if_inputs = {
            "program": res["feature_metadata"]["program"]["mode"],
            "study_hours_per_week": 18.0,
            "attendance_rate": 92.0,
            "previous_score": 84.0,
            "internet_access": res["feature_metadata"]["internet_access"]["mode"],
        }
        local_xai = explain_single_prediction(
            res["pipeline"],
            res["X_train"],
            what_if_inputs,
            "classification",
            positive_class="Pass",
        )
        assert isinstance(local_xai["figure"], go.Figure)
        assert local_xai["figure"].data[0].type == "waterfall"
        assert len(local_xai["contributions"]) == len(features)
        assert 0.0 <= local_xai["baseline_value"] <= 1.0
        assert 0.0 <= local_xai["predicted_value"] <= 1.0
        total_delta = sum(item["delta"] for item in local_xai["contributions"])
        assert np.isclose(
            local_xai["baseline_value"] + total_delta,
            local_xai["predicted_value"],
            atol=1e-3,
        )

    def test_xai_defensive_error_guards(self) -> None:
        with pytest.raises(MLConfigurationError):
            compute_global_importance(
                Pipeline([]), pd.DataFrame({"a": [1]}), pd.Series([1]), "regression"
            )
        with pytest.raises(MLConfigurationError):
            explain_single_prediction(Pipeline([]), pd.DataFrame({"a": [1]}), {"a": 1}, "regression")

    def test_xai_rejects_empty_frames(self, sample_dataset_paths: dict[str, Path]) -> None:
        df = load_dataset(sample_dataset_paths["retail"], "retail_sales.csv")
        col_types = detect_column_types(df)
        cfg = MLConfig(
            task_type="regression",
            target_col="total_revenue",
            feature_cols=["units_sold", "unit_price"],
            model_name="linear_regression",
        )
        res = train_and_evaluate(df, cfg, col_types)
        with pytest.raises(EmptyDatasetError):
            compute_global_importance(
                res["pipeline"], pd.DataFrame(), pd.Series(dtype=float), "regression"
            )
        with pytest.raises(EmptyDatasetError):
            explain_single_prediction(
                res["pipeline"], pd.DataFrame(), {"units_sold": 5, "unit_price": 10}, "regression"
            )


class TestAutoMLAndXAIUISmoke:
    """Verify Workspace 4 AutoML tuning toggle and XAI charts render cleanly via AppTest."""

    def test_ml_workspace_automl_and_xai_render(self, project_root: Path) -> None:
        at = AppTest.from_file(str(project_root / "app.py"), default_timeout=25)
        at.run()
        assert not at.exception

        # Load default retail dataset
        at.button(key="load_sample_retail_sales.csv").click().run()
        assert not at.exception

        # Switch to Workspace 4: ML Studio
        at.segmented_control(key="active_workspace").set_value("4. ML Studio").run()
        assert not at.exception

        # Enable AutoML Hyperparameter Tuning toggle and train
        at.toggle(key="ml_enable_tuning_toggle").set_value(True).run()
        assert not at.exception

        train_btn = next(b for b in at.button if "Train & Evaluate" in b.label)
        train_btn.click().run()
        assert not at.exception

        ml_result = at.session_state["ml_result"]
        assert ml_result is not None
        assert ml_result["tuning_summary"]["enabled"] is True
        assert "_global_xai" in ml_result
