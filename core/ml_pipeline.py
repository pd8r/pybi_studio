"""Pure Python leak-free machine learning pipeline, evaluation, and inference engine.

All preprocessing (imputation, scaling, one-hot encoding) is strictly encapsulated
inside `sklearn.pipeline.Pipeline` and fitted only on training splits.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from core.contracts import MLConfig
from core.exceptions import EmptyDatasetError, MLConfigurationError

MIN_OBSERVATIONS: int = 10
MAX_DISCRETE_NUMERIC_CLASSES: int = 20
HIGH_CARDINALITY_WARN_THRESHOLD: int = 50

REGRESSION_MODELS: set[str] = {"linear_regression", "ridge", "random_forest", "random_forest_regressor"}
CLASSIFICATION_MODELS: set[str] = {
    "logistic_regression",
    "svc",
    "naive_bayes",
    "gaussian_nb",
    "random_forest",
    "random_forest_classifier",
}


def _to_native_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to standard Python types."""
    return value.item() if hasattr(value, "item") else value


def _resolve_positive_class(classes: list[Any], requested: Any | None) -> Any:
    """Validate or select the default positive class for binary classification."""
    if requested is None:
        if True in classes:
            return True
        return sorted(classes, key=str)[-1]

    for cls in classes:
        if cls == requested or str(cls) == str(requested):
            return cls
    raise MLConfigurationError(
        f"Configured positive_class '{requested}' not found in target classes {classes}."
    )


def _validate_target_compatibility(
    df: pd.DataFrame,
    config: MLConfig,
    column_types: dict[str, str],
) -> None:
    """Validate that `target_col` logical type and cardinality match `task_type`."""
    target_type = column_types.get(config.target_col)
    non_null_target = df[config.target_col].dropna()
    if non_null_target.empty:
        raise MLConfigurationError(
            f"Target column '{config.target_col}' contains 100% missing values."
        )

    if config.task_type == "regression":
        if target_type != "numeric":
            raise MLConfigurationError(
                f"Regression requires a numeric target column, but '{config.target_col}' is '{target_type}'."
            )
        return

    if target_type == "datetime":
        raise MLConfigurationError(
            f"Classification cannot use datetime column '{config.target_col}' as target."
        )

    unique_vals = [_to_native_scalar(v) for v in non_null_target.unique()]
    if target_type == "numeric" and len(unique_vals) > MAX_DISCRETE_NUMERIC_CLASSES:
        raise MLConfigurationError(
            f"Numeric column '{config.target_col}' has {len(unique_vals)} distinct values; "
            f"select regression or a discrete target with <= {MAX_DISCRETE_NUMERIC_CLASSES} classes."
        )
    if len(unique_vals) < 2:
        raise MLConfigurationError(
            f"Classification target '{config.target_col}' must have at least 2 distinct classes."
        )
    if len(unique_vals) == 2 and config.positive_class is not None:
        _resolve_positive_class(unique_vals, config.positive_class)


def validate_ml_config(
    df: pd.DataFrame,
    config: MLConfig,
    column_types: dict[str, str],
) -> list[str]:
    """Validate an `MLConfig` against `df` and return proactive UX warnings.

    Args:
        df: Source Pandas DataFrame (never mutated).
        config: `MLConfig` instance defining task, target, features, model, and split.
        column_types: Mapping of column names to detected logical types.

    Returns:
        List of non-fatal UX warning strings (e.g., temporal leakage advice).

    Raises:
        EmptyDatasetError: If `df` is empty.
        MLConfigurationError: If target, features, model, or split configuration is invalid.
    """
    if not isinstance(df, pd.DataFrame) or df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot validate ML configuration on an empty dataset.")
    if not isinstance(config, MLConfig):
        raise MLConfigurationError("Expected a valid MLConfig instance.")

    if config.target_col not in df.columns:
        raise MLConfigurationError(f"Target column '{config.target_col}' not found in dataset.")
    if config.target_col in config.feature_cols:
        raise MLConfigurationError(
            f"Data leakage prevented: target_col '{config.target_col}' cannot be in feature_cols."
        )

    missing_features = [c for c in config.feature_cols if c not in df.columns]
    if missing_features:
        raise MLConfigurationError(f"Feature column(s) missing from dataset: {missing_features}.")

    valid_models = REGRESSION_MODELS if config.task_type == "regression" else CLASSIFICATION_MODELS
    if config.model_name not in valid_models:
        raise MLConfigurationError(
            f"Model '{config.model_name}' is incompatible with task_type='{config.task_type}'."
        )

    _validate_target_compatibility(df, config, column_types)

    for col in config.feature_cols:
        if df[col].dropna().empty:
            raise MLConfigurationError(
                f"Feature column '{col}' contains 100% missing values and cannot be imputed."
            )

    warnings: list[str] = []
    datetime_cols = [col for col, ltype in column_types.items() if ltype == "datetime" and col in df.columns]
    if config.split_strategy == "chronological":
        if not config.datetime_col or config.datetime_col not in df.columns:
            raise MLConfigurationError(
                "Chronological split requires a valid `datetime_col` present in the dataset."
            )
        if column_types.get(config.datetime_col) != "datetime":
            raise MLConfigurationError(
                f"Chronological split column '{config.datetime_col}' must have logical type 'datetime'."
            )
    elif datetime_cols:
        warnings.append(
            f"Dataset contains datetime column(s) {datetime_cols}. Consider 'chronological' "
            "split_strategy to prevent temporal look-ahead bias."
        )

    for col in config.feature_cols:
        if column_types.get(col) != "numeric" and df[col].nunique(dropna=True) > HIGH_CARDINALITY_WARN_THRESHOLD:
            warnings.append(
                f"Feature '{col}' has high cardinality ({df[col].nunique(dropna=True)} unique values) "
                "which will expand One-Hot Encoding dimensions."
            )

    return warnings


def build_preprocessor(
    feature_cols: list[str],
    column_types: dict[str, str],
    *,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a leak-free `ColumnTransformer` for numeric and categorical/boolean features.

    Configures `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` so dense
    estimators such as `GaussianNB` operate without sparse-matrix failures.

    Args:
        feature_cols: Ordered list of predictor column names.
        column_types: Mapping of column names to logical types.
        numeric_strategy: `SimpleImputer` strategy for numeric columns.
        categorical_strategy: `SimpleImputer` strategy for categorical/boolean columns.
        scale_numeric: Whether to apply `StandardScaler` after numeric imputation.

    Returns:
        Unfitted `sklearn.compose.ColumnTransformer`.

    Raises:
        MLConfigurationError: If `feature_cols` is empty.
    """
    if not feature_cols:
        raise MLConfigurationError("At least one feature column is required to build preprocessor.")

    numeric_cols = [col for col in feature_cols if column_types.get(col) == "numeric"]
    categorical_cols = [col for col in feature_cols if column_types.get(col) != "numeric"]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy=numeric_strategy))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        cat_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=categorical_strategy, fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _prepare_features_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    column_types: dict[str, str],
) -> pd.DataFrame:
    """Normalize pandas 3.0 nullable dtypes (`pd.NA`) to numpy-friendly `np.nan` statelessly."""
    prepared = df[feature_cols].copy()
    for col in feature_cols:
        if column_types.get(col) == "numeric":
            prepared[col] = pd.to_numeric(prepared[col], errors="coerce").astype("float64")
        else:
            series = prepared[col]
            prepared[col] = series.astype(object).where(series.notna(), np.nan)
    return prepared


def _create_estimator(config: MLConfig) -> Any:
    """Instantiate the configured scikit-learn estimator."""
    seed = config.random_state
    name = config.model_name
    if config.task_type == "regression":
        if name == "linear_regression":
            return LinearRegression(**config.hyperparams)
        if name == "ridge":
            return Ridge(random_state=seed, **config.hyperparams)
        if name in ("random_forest", "random_forest_regressor"):
            return RandomForestRegressor(random_state=seed, **config.hyperparams)
    else:
        if name == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=seed, **config.hyperparams)
        if name == "svc":
            return SVC(probability=True, random_state=seed, **config.hyperparams)
        if name in ("naive_bayes", "gaussian_nb"):
            return GaussianNB(**config.hyperparams)
        if name in ("random_forest", "random_forest_classifier"):
            return RandomForestClassifier(random_state=seed, **config.hyperparams)

    raise MLConfigurationError(
        f"Unsupported model '{name}' for task_type='{config.task_type}'."
    )


def _split_train_test(
    working: pd.DataFrame,
    config: MLConfig,
    column_types: dict[str, str],
    warnings: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform random or chronological train/test splitting prior to any fitting."""
    if config.split_strategy == "chronological":
        dt_col = str(config.datetime_col)
        ts = pd.to_datetime(
            working[dt_col].where(working[dt_col].isna(), working[dt_col].astype("string")),
            errors="coerce",
            format="mixed",
        )
        valid_mask = ts.notna()
        dropped_ts = int((~valid_mask).sum())
        if dropped_ts > 0:
            warnings.append(
                f"Dropped {dropped_ts} row(s) with unparseable timestamps in '{dt_col}' before chronological split."
            )
        ordered = working.loc[valid_mask].copy()
        ordered["_sort_ts"] = ts.loc[valid_mask]
        ordered = ordered.sort_values(by="_sort_ts", ascending=True, kind="mergesort").drop(
            columns=["_sort_ts"]
        )
        if len(ordered) < MIN_OBSERVATIONS:
            raise MLConfigurationError(
                f"At least {MIN_OBSERVATIONS} valid rows are required after datetime parsing, found {len(ordered)}."
            )
        split_idx = int(round(len(ordered) * (1.0 - config.test_size)))
        split_idx = max(2, min(len(ordered) - 1, split_idx))
        train_df = ordered.iloc[:split_idx]
        test_df = ordered.iloc[split_idx:]
        X_train = _prepare_features_frame(train_df, config.feature_cols, column_types)
        X_test = _prepare_features_frame(test_df, config.feature_cols, column_types)
        return X_train, X_test, train_df[config.target_col].copy(), test_df[config.target_col].copy()

    X = _prepare_features_frame(working, config.feature_cols, column_types)
    y = working[config.target_col].copy()

    stratify_target: pd.Series | None = None
    if config.task_type == "classification":
        n_classes = int(y.nunique())
        n_test = int(round(len(y) * config.test_size))
        n_train = len(y) - n_test
        if int(y.value_counts().min()) >= 2 and n_test >= n_classes and n_train >= n_classes:
            stratify_target = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify_target,
    )
    return X_train.copy(), X_test.copy(), y_train.copy(), y_test.copy()


def _evaluate_regression(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], dict[str, str], dict[str, go.Figure], pd.DataFrame]:
    """Compute held-out regression metrics, plots, explanations, and predictions table."""
    y_true = pd.to_numeric(y_test, errors="coerce").to_numpy(dtype=float)
    y_pred = np.asarray(pipeline.predict(X_test), dtype=float)
    residuals = y_true - y_pred

    metrics = {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }
    explanations = {
        "mae": "Mean Absolute Error: average absolute prediction error in target units (robust to outliers).",
        "rmse": "Root Mean Squared Error: penalizes large errors more heavily than MAE.",
        "r2": "Coefficient of Determination (R²): proportion of target variance explained (can be negative if worse than predicting the mean).",
    }

    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))
    fig_actual = px.scatter(
        x=y_true,
        y=y_pred,
        labels={"x": "Actual", "y": "Predicted"},
        title="Actual vs. Predicted (Test Set)",
    )
    fig_actual.add_trace(
        go.Scatter(
            x=[min_v, max_v],
            y=[min_v, max_v],
            mode="lines",
            name="Ideal (y = x)",
            line={"dash": "dash", "color": "gray"},
        )
    )
    fig_actual.update_layout(template="plotly_white")

    fig_resid = px.scatter(
        x=y_pred,
        y=residuals,
        labels={"x": "Predicted", "y": "Residual (Actual - Predicted)"},
        title="Residuals vs. Predicted (Test Set)",
    )
    fig_resid.add_hline(y=0.0, line_dash="dash", line_color="gray")
    fig_resid.update_layout(template="plotly_white")

    preds_df = X_test.copy().reset_index(drop=True)
    preds_df["actual"] = y_true
    preds_df["predicted"] = y_pred
    preds_df["residual"] = residuals
    return metrics, explanations, {"actual_vs_predicted": fig_actual, "residuals": fig_resid}, preds_df


def _evaluate_classification(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    positive_class: Any | None,
) -> tuple[dict[str, float], dict[str, str], dict[str, go.Figure], pd.DataFrame, Any | None, list[Any]]:
    """Compute held-out classification metrics, confusion matrix figure, and probabilities table."""
    y_pred = pipeline.predict(X_test)
    classes = [_to_native_scalar(c) for c in pipeline.named_steps["model"].classes_]
    y_true_arr = y_test.to_numpy()

    pos_label: Any | None = None
    if len(classes) == 2:
        pos_label = _resolve_positive_class(classes, positive_class)
        avg_mode: str = "binary"
        precision = float(precision_score(y_true_arr, y_pred, pos_label=pos_label, zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred, pos_label=pos_label, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, pos_label=pos_label, zero_division=0))
    else:
        avg_mode = "weighted"
        precision = float(precision_score(y_true_arr, y_pred, average="weighted", zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, average="weighted", zero_division=0))

    metrics = {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
    avg_desc = f"positive class '{pos_label}'" if avg_mode == "binary" else "weighted multiclass average"
    explanations = {
        "accuracy": "Overall share of correct test predictions (can be misleading on imbalanced classes).",
        "precision": f"Precision ({avg_desc}): fraction of positive predictions that were correct.",
        "recall": f"Recall ({avg_desc}): fraction of actual positives successfully detected.",
        "f1": f"F1 Score ({avg_desc}): harmonic mean of precision and recall.",
    }

    cm = confusion_matrix(y_true_arr, y_pred, labels=classes)
    str_labels = [str(c) for c in classes]
    fig_cm = px.imshow(
        cm,
        x=str_labels,
        y=str_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        title="Confusion Matrix (Test Set)",
    )
    fig_cm.update_layout(template="plotly_white")

    preds_df = X_test.copy().reset_index(drop=True)
    preds_df["actual"] = y_true_arr
    preds_df["predicted"] = y_pred
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X_test)
        for idx, cls in enumerate(classes):
            preds_df[f"prob_{cls}"] = np.round(proba[:, idx], 4)

    return metrics, explanations, {"confusion_matrix": fig_cm}, preds_df, pos_label, classes


def _get_param_distributions(model_name: str, task_type: str) -> dict[str, list[Any]]:
    """Return fast, practical hyperparameter search spaces keyed for Pipeline (`model__*`)."""
    if model_name == "logistic_regression":
        return {"model__C": [0.05, 0.25, 1.0, 5.0, 15.0]}
    if model_name == "svc":
        return {"model__C": [0.1, 1.0, 5.0, 15.0], "model__gamma": ["scale", "auto", 0.01, 0.1]}
    if model_name in ("naive_bayes", "gaussian_nb"):
        return {"model__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]}
    if model_name in ("random_forest", "random_forest_regressor", "random_forest_classifier"):
        return {
            "model__n_estimators": [30, 60, 100],
            "model__max_depth": [None, 4, 8, 12],
            "model__min_samples_split": [2, 5, 10],
        }
    if model_name == "ridge" and task_type == "regression":
        return {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0]}
    return {}


def _build_cv_splitter(config: MLConfig, y_train: pd.Series) -> tuple[Any, str]:
    """Select a leak-free cross-validation splitter matching the active split strategy."""
    n_train = len(y_train)
    max_splits = max(2, min(config.cv_folds, n_train - 1))

    if config.split_strategy == "chronological":
        return TimeSeriesSplit(n_splits=max_splits), f"TimeSeriesSplit(n_splits={max_splits})"

    if config.task_type == "classification":
        min_class = int(y_train.value_counts().min())
        if min_class >= 2:
            strat_splits = max(2, min(max_splits, min_class))
            splitter = StratifiedKFold(
                n_splits=strat_splits, shuffle=True, random_state=config.random_state
            )
            return splitter, f"StratifiedKFold(n_splits={strat_splits})"

    splitter = KFold(n_splits=max_splits, shuffle=True, random_state=config.random_state)
    return splitter, f"KFold(n_splits={max_splits})"


def _format_cv_trials(cv_results: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract sorted, JSON-friendly CV trial records from `RandomizedSearchCV.cv_results_`."""
    ranks = cv_results.get("rank_test_score", [])
    means = cv_results.get("mean_test_score", [])
    stds = cv_results.get("std_test_score", [])
    params_list = cv_results.get("params", [])

    trials: list[dict[str, Any]] = []
    for rank, mean_s, std_s, raw_params in zip(ranks, means, stds, params_list):
        clean_params = {
            k.removeprefix("model__"): _to_native_scalar(v) for k, v in raw_params.items()
        }
        mean_val = None if (mean_s is None or np.isnan(mean_s)) else round(float(mean_s), 4)
        std_val = None if (std_s is None or np.isnan(std_s)) else round(float(std_s), 4)
        trials.append(
            {
                "rank": int(rank),
                "params": clean_params,
                "mean_cv_score": mean_val,
                "std_cv_score": std_val,
            }
        )
    return sorted(trials, key=lambda item: item["rank"])


def _fit_or_tune_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: MLConfig,
    warnings: list[str],
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit pipeline on `X_train`, optionally running leak-free `RandomizedSearchCV`."""
    if not config.enable_tuning:
        pipeline.fit(X_train, y_train)
        return pipeline, {
            "enabled": False,
            "best_params": {},
            "best_cv_score": None,
            "cv_strategy": "none",
            "trials": [],
        }

    cv_splitter, cv_label = _build_cv_splitter(config, y_train)
    scoring = "r2" if config.task_type == "regression" else "f1_weighted"
    param_dist = _get_param_distributions(config.model_name, config.task_type)

    if not param_dist:
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv_splitter, scoring=scoring, error_score=np.nan
        )
        valid_scores = scores[~np.isnan(scores)]
        best_cv = round(float(valid_scores.mean()), 4) if len(valid_scores) > 0 else None
        std_cv = round(float(valid_scores.std()), 4) if len(valid_scores) > 0 else None
        pipeline.fit(X_train, y_train)
        return pipeline, {
            "enabled": True,
            "best_params": {},
            "best_cv_score": best_cv,
            "cv_strategy": cv_label,
            "trials": [
                {"rank": 1, "params": {}, "mean_cv_score": best_cv, "std_cv_score": std_cv}
            ],
        }

    total_combos = math.prod(len(vals) for vals in param_dist.values())
    n_iter = min(8, total_combos)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv_splitter,
        scoring=scoring,
        random_state=config.random_seed,
        refit=True,
        n_jobs=1,
        error_score=np.nan,
    )
    search.fit(X_train, y_train)

    best_score_raw = search.best_score_
    if best_score_raw is None or np.isnan(best_score_raw):
        warnings.append(
            "All CV folds returned undefined scores (e.g., single-class chronological fold); "
            "fitted default estimator on full training split instead."
        )
        pipeline.fit(X_train, y_train)
        return pipeline, {
            "enabled": True,
            "best_params": {},
            "best_cv_score": None,
            "cv_strategy": cv_label,
            "trials": _format_cv_trials(search.cv_results_),
        }

    best_params = {
        k.removeprefix("model__"): _to_native_scalar(v) for k, v in search.best_params_.items()
    }
    return search.best_estimator_, {
        "enabled": True,
        "best_params": best_params,
        "best_cv_score": round(float(best_score_raw), 4),
        "cv_strategy": cv_label,
        "trials": _format_cv_trials(search.cv_results_),
    }


def _extract_feature_metadata(
    X_train: pd.DataFrame,
    feature_cols: list[str],
    column_types: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Extract training-split feature metadata to drive the What-If Simulator UI."""
    metadata: dict[str, dict[str, Any]] = {}
    for col in feature_cols:
        series = X_train[col].dropna()
        ltype = column_types.get(col, "categorical")
        if ltype == "numeric":
            metadata[col] = {
                "logical_type": "numeric",
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
            }
        elif ltype == "boolean":
            options = sorted({_to_native_scalar(v) for v in series.unique()}, key=str)
            mode_val = _to_native_scalar(series.mode().iloc[0])
            metadata[col] = {"logical_type": "boolean", "options": options, "mode": mode_val}
        else:
            options = sorted({str(v) for v in series.unique()})
            mode_val = str(series.mode().iloc[0])
            metadata[col] = {"logical_type": "categorical", "options": options, "mode": mode_val}
    return metadata


def train_and_evaluate(
    df: pd.DataFrame,
    config: MLConfig,
    column_types: dict[str, str],
) -> dict[str, Any]:
    """Train a leak-free ML Pipeline and evaluate strictly on the held-out test set.

    Args:
        df: Source Pandas DataFrame (never mutated).
        config: Validated `MLConfig` specification.
        column_types: Mapping of column names to logical types.

    Returns:
        Dictionary containing fitted `pipeline`, `metrics`, `metric_explanations`,
        Plotly `figures`, `predictions_df`, `feature_metadata`, and `warnings`.

    Raises:
        EmptyDatasetError: If `df` is empty.
        MLConfigurationError: If configuration, row count, or post-split target classes are invalid.
    """
    warnings = validate_ml_config(df, config, column_types)
    working = df.dropna(subset=[config.target_col]).copy()
    if len(working) < MIN_OBSERVATIONS:
        raise MLConfigurationError(
            f"At least {MIN_OBSERVATIONS} non-missing target rows are required, found {len(working)}."
        )

    X_train, X_test, y_train, y_test = _split_train_test(working, config, column_types, warnings)

    for col in config.feature_cols:
        if X_train[col].dropna().empty:
            raise MLConfigurationError(
                f"Feature '{col}' contains 100% missing values in the training split."
            )

    if config.task_type == "classification":
        if y_train.nunique() < 2:
            raise MLConfigurationError(
                "Training split contains fewer than 2 classes; cannot fit classifier."
            )
        if y_test.nunique() < 2:
            raise MLConfigurationError(
                "Held-out test split contains only 1 class; cannot evaluate classification metrics."
            )
    else:
        y_train = pd.to_numeric(y_train, errors="coerce")
        y_test = pd.to_numeric(y_test, errors="coerce")
        if y_train.isna().any() or y_test.isna().any():
            raise MLConfigurationError(
                f"Regression target '{config.target_col}' contains non-numeric values."
            )

    preprocessor = build_preprocessor(
        config.feature_cols,
        column_types,
        numeric_strategy=config.numeric_imputation,
        categorical_strategy=config.categorical_imputation,
        scale_numeric=config.scale_numeric,
    )
    estimator = _create_estimator(config)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline, tuning_summary = _fit_or_tune_pipeline(pipeline, X_train, y_train, config, warnings)

    feature_metadata = _extract_feature_metadata(X_train, config.feature_cols, column_types)

    if config.task_type == "regression":
        metrics, explanations, figures, preds_df = _evaluate_regression(pipeline, X_test, y_test)
        pos_class = None
        classes = None
    else:
        metrics, explanations, figures, preds_df, pos_class, classes = _evaluate_classification(
            pipeline, X_test, y_test, config.positive_class
        )

    return {
        "task_type": config.task_type,
        "model_name": config.model_name,
        "split_strategy": config.split_strategy,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "pipeline": pipeline,
        "metrics": metrics,
        "metric_explanations": explanations,
        "figures": figures,
        "predictions_df": preds_df,
        "feature_metadata": feature_metadata,
        "positive_class": pos_class,
        "classes": classes,
        "tuning_summary": tuning_summary,
        "X_train": X_train.copy(),
        "X_test": X_test.copy(),
        "y_test": y_test.copy(),
        "warnings": warnings,
    }


def predict_single_instance(
    fitted_pipeline: Pipeline,
    input_values: dict[str, Any],
) -> dict[str, Any]:
    """Run leak-free single-row inference for the interactive What-If Simulator.

    Args:
        fitted_pipeline: Trained `sklearn.pipeline.Pipeline` from `train_and_evaluate`.
        input_values: Mapping of feature column names to user-supplied What-If values.

    Returns:
        Dictionary containing `prediction` and `probabilities` (for classification).

    Raises:
        MLConfigurationError: If pipeline is unfitted, features are missing, or numeric parsing fails.
    """
    if not isinstance(fitted_pipeline, Pipeline) or "preprocessor" not in fitted_pipeline.named_steps:
        raise MLConfigurationError("Expected a fitted PyBI Pipeline for single-instance prediction.")

    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    if not hasattr(preprocessor, "feature_names_in_"):
        raise MLConfigurationError("Pipeline preprocessor must be fitted before running inference.")

    expected_cols = [str(c) for c in preprocessor.feature_names_in_]
    missing = [c for c in expected_cols if c not in input_values]
    if missing:
        raise MLConfigurationError(f"Missing required feature(s) for inference: {missing}.")

    numeric_cols: set[str] = set()
    for name, _, cols in preprocessor.transformers_:
        if name == "num":
            numeric_cols.update(str(c) for c in cols)

    row_data: dict[str, Any] = {}
    for col in expected_cols:
        val = input_values[col]
        if col in numeric_cols:
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                row_data[col] = np.nan
            elif isinstance(val, bool):
                raise MLConfigurationError(f"Numeric feature '{col}' cannot accept a boolean value.")
            else:
                try:
                    row_data[col] = float(val)
                except (TypeError, ValueError) as exc:
                    raise MLConfigurationError(
                        f"Numeric feature '{col}' received invalid value '{val}'."
                    ) from exc
        else:
            row_data[col] = np.nan if val is None or pd.isna(val) else val

    single_df = pd.DataFrame([row_data], columns=expected_cols)
    for col in expected_cols:
        if col in numeric_cols:
            single_df[col] = single_df[col].astype("float64")
        else:
            single_df[col] = single_df[col].astype(object).where(single_df[col].notna(), np.nan)

    pred_raw = fitted_pipeline.predict(single_df)[0]
    prediction = _to_native_scalar(pred_raw)

    probabilities: dict[str, float] | None = None
    if hasattr(fitted_pipeline, "predict_proba"):
        probs = fitted_pipeline.predict_proba(single_df)[0]
        classes = [_to_native_scalar(c) for c in fitted_pipeline.named_steps["model"].classes_]
        probabilities = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}

    return {
        "prediction": prediction,
        "probabilities": probabilities,
    }
