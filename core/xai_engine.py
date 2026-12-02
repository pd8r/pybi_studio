"""Pure Python Explainable AI (XAI) engine for global and local model interpretability.

Provides model-agnostic permutation importance on held-out test sets and
additive local prediction driver explanations (Waterfall charts) compatible
with all supported regression and classification pipelines.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.pipeline import Pipeline

from core.exceptions import EmptyDatasetError, MLConfigurationError

MAX_BACKGROUND_ROWS: int = 100
MAX_WATERFALL_FEATURES: int = 8


def _to_native(value: Any) -> Any:
    """Convert numpy/pandas scalars to native Python values."""
    return value.item() if hasattr(value, "item") else value


def _validate_fitted_pipeline(fitted_pipeline: Any) -> tuple[list[str], set[str]]:
    """Verify pipeline structure and return expected feature names and numeric column set."""
    if not isinstance(fitted_pipeline, Pipeline) or "preprocessor" not in fitted_pipeline.named_steps:
        raise MLConfigurationError("Expected a fitted PyBI Pipeline for explainability.")
    preprocessor: ColumnTransformer = fitted_pipeline.named_steps["preprocessor"]
    if not hasattr(preprocessor, "feature_names_in_"):
        raise MLConfigurationError("Pipeline preprocessor must be fitted before explainability.")

    expected_cols = [str(c) for c in preprocessor.feature_names_in_]
    numeric_cols: set[str] = set()
    for name, _, cols in preprocessor.transformers_:
        if name == "num":
            numeric_cols.update(str(c) for c in cols)
    return expected_cols, numeric_cols


def _normalize_frame(
    df: pd.DataFrame,
    expected_cols: list[str],
    numeric_cols: set[str],
) -> pd.DataFrame:
    """Copy and normalize feature dtypes statelessly so nullable NA values never crash sklearn."""
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        raise MLConfigurationError(f"Missing required feature column(s) for XAI: {missing}.")

    frame = df[expected_cols].copy()
    for col in expected_cols:
        if col in numeric_cols:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        else:
            series = frame[col]
            frame[col] = series.astype(object).where(series.notna(), np.nan)
    return frame


def _normalize_single_row(
    input_values: dict[str, Any],
    expected_cols: list[str],
    numeric_cols: set[str],
) -> pd.DataFrame:
    """Build a single-row normalized DataFrame from What-If simulator input values."""
    missing = [col for col in expected_cols if col not in input_values]
    if missing:
        raise MLConfigurationError(f"Missing required feature(s) for local explanation: {missing}.")

    row_data: dict[str, Any] = {}
    for col in expected_cols:
        val = input_values[col]
        if col in numeric_cols:
            if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
                row_data[col] = np.nan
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
    return _normalize_frame(single_df, expected_cols, numeric_cols)


def _resolve_scorer(
    fitted_pipeline: Pipeline,
    task_type: str,
    positive_class: Any | None,
) -> tuple[Any, str]:
    """Select an evaluation scorer aligned with the ML task and positive class."""
    if task_type == "regression":
        return "r2", "Permutation Importance (R² Drop)"

    model = fitted_pipeline.named_steps["model"]
    classes = [_to_native(c) for c in getattr(model, "classes_", [])]
    if len(classes) == 2:
        resolved = positive_class
        if resolved is None:
            resolved = True if True in classes else sorted(classes, key=str)[-1]
        else:
            for cls in classes:
                if cls == resolved or str(cls) == str(resolved):
                    resolved = cls
                    break
        if resolved in classes:
            return (
                make_scorer(f1_score, pos_label=resolved, zero_division=0),
                f"Permutation Importance (F1 '{resolved}' Drop)",
            )
    return "f1_weighted", "Permutation Importance (Weighted F1 Drop)"


def _build_importance_figure(
    importances: list[dict[str, Any]],
    scoring_label: str,
) -> go.Figure:
    """Build a horizontal Plotly bar chart with error bars for global permutation importance."""
    ordered = list(reversed(importances))
    features = [item["feature"] for item in ordered]
    means = [item["importance_mean"] for item in ordered]
    stds = [item["importance_std"] for item in ordered]
    colors = ["#3B82F6" if val > 0 else "#64748B" for val in means]

    fig = go.Figure(
        data=[
            go.Bar(
                x=means,
                y=features,
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                error_x={"type": "data", "array": stds, "visible": True, "color": "#94A3B8"},
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f} ± %{error_x.array:.4f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="rgba(148, 163, 184, 0.45)")
    fig.update_layout(
        title="Global Feature Importance (Held-Out Test Set)",
        xaxis_title=scoring_label,
        yaxis_title="",
        template="plotly_white",
        showlegend=False,
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def compute_global_importance(
    fitted_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task_type: str,
    positive_class: Any | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute leak-free global permutation importance on the held-out test set.

    Evaluates feature importance directly on raw input columns so attributions
    correspond to human-readable original dataset features rather than expanded
    one-hot encoded dummy columns.

    Args:
        fitted_pipeline: Trained `sklearn.pipeline.Pipeline`.
        X_test: Held-out test features DataFrame (never mutated).
        y_test: Held-out test target Series (never mutated).
        task_type: Either `'regression'` or `'classification'`.
        positive_class: Optional positive label for binary classification scoring.
        random_seed: Random seed for reproducible permutations.

    Returns:
        Dictionary containing ranked `importances` list, Plotly `figure`, and `scoring_label`.

    Raises:
        EmptyDatasetError: If `X_test` or `y_test` is empty.
        MLConfigurationError: If pipeline or input dimensions are invalid.
    """
    expected_cols, numeric_cols = _validate_fitted_pipeline(fitted_pipeline)
    if not isinstance(X_test, pd.DataFrame) or X_test.empty or len(y_test) == 0:
        raise EmptyDatasetError("Cannot compute global feature importance on an empty test set.")
    if len(X_test) != len(y_test):
        raise MLConfigurationError("X_test and y_test must have the same number of rows.")

    X_eval = _normalize_frame(X_test, expected_cols, numeric_cols)
    y_eval = (
        pd.to_numeric(y_test.copy(), errors="coerce")
        if task_type == "regression"
        else y_test.copy()
    )
    scorer, scoring_label = _resolve_scorer(fitted_pipeline, task_type, positive_class)

    perm = permutation_importance(
        fitted_pipeline,
        X_eval,
        y_eval,
        scoring=scorer,
        n_repeats=8,
        random_state=random_seed,
        n_jobs=1,
    )

    importances = [
        {
            "feature": col,
            "importance_mean": round(float(mean_val), 5),
            "importance_std": round(float(std_val), 5),
        }
        for col, mean_val, std_val in zip(
            expected_cols, perm.importances_mean, perm.importances_std
        )
    ]
    importances.sort(key=lambda item: item["importance_mean"], reverse=True)
    fig = _build_importance_figure(importances, scoring_label)
    return {
        "importances": importances,
        "figure": fig,
        "scoring_label": scoring_label,
    }


def _resolve_explanation_target(
    fitted_pipeline: Pipeline,
    single_df: pd.DataFrame,
    task_type: str,
    positive_class: Any | None,
) -> tuple[Any, str]:
    """Return a scalar scoring function and human-readable target label for local XAI."""
    if task_type == "regression":
        return (
            lambda frame: np.asarray(fitted_pipeline.predict(frame), dtype=float),
            "Predicted Value",
        )

    model = fitted_pipeline.named_steps["model"]
    classes = [_to_native(c) for c in getattr(model, "classes_", [])]
    target_class: Any | None = None

    if positive_class is not None:
        for cls in classes:
            if cls == positive_class or str(cls) == str(positive_class):
                target_class = cls
                break
    if target_class is None:
        if len(classes) == 2:
            target_class = True if True in classes else sorted(classes, key=str)[-1]
        else:
            target_class = _to_native(fitted_pipeline.predict(single_df)[0])

    if hasattr(fitted_pipeline, "predict_proba") and target_class in classes:
        cls_idx = classes.index(target_class)
        return (
            lambda frame: np.asarray(fitted_pipeline.predict_proba(frame)[:, cls_idx], dtype=float),
            f"P(class = {target_class})",
        )

    return (
        lambda frame: (np.asarray(fitted_pipeline.predict(frame)) == target_class).astype(float),
        f"Score(class = {target_class})",
    )


def _format_feature_value(val: Any) -> str:
    """Format a feature value compactly for Waterfall axis labels."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, float, np.number)) and not pd.isna(val):
        fval = float(val)
        return f"{fval:.2f}" if abs(fval) < 1000 else f"{fval:,.1f}"
    return str(val)


def _compute_marginal_attributions(
    score_fn: Any,
    bg_df: pd.DataFrame,
    single_df: pd.DataFrame,
    expected_cols: list[str],
    baseline_value: float,
    predicted_value: float,
) -> list[float]:
    """Compute symmetrized forward/backward marginal attributions with additive reconciliation."""
    n_bg = len(bg_df)
    single_tiled = pd.concat([single_df] * n_bg, ignore_index=True)

    raw_deltas: list[float] = []
    for col in expected_cols:
        bg_mod = bg_df.copy()
        bg_mod[col] = single_df[col].iloc[0]
        fwd = float(np.mean(score_fn(bg_mod))) - baseline_value

        single_mod = single_tiled.copy()
        single_mod[col] = bg_df[col].to_numpy()
        bwd = predicted_value - float(np.mean(score_fn(single_mod)))
        raw_deltas.append(0.5 * (fwd + bwd))

    target_diff = predicted_value - baseline_value
    residual = target_diff - sum(raw_deltas)
    if abs(residual) > 1e-12 and len(raw_deltas) > 0:
        abs_sum = sum(abs(d) for d in raw_deltas)
        if abs_sum > 1e-12:
            raw_deltas = [d + residual * (abs(d) / abs_sum) for d in raw_deltas]
        else:
            share = residual / len(raw_deltas)
            raw_deltas = [d + share for d in raw_deltas]
    return raw_deltas


def _build_waterfall_figure(
    baseline_value: float,
    predicted_value: float,
    contributions: list[dict[str, Any]],
    target_label: str,
    is_probability: bool,
) -> go.Figure:
    """Build a Plotly Waterfall chart showing Baseline -> Feature Drivers -> Final Prediction."""
    top_items = contributions[:MAX_WATERFALL_FEATURES]
    tail_items = contributions[MAX_WATERFALL_FEATURES:]

    def _fmt(v: float, signed: bool = False) -> str:
        if is_probability:
            return f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%"
        if signed:
            return f"{v:+.3f}" if abs(v) < 10 else f"{v:+,.2f}"
        return f"{v:.3f}" if abs(v) < 10 else f"{v:,.2f}"

    labels = ["Baseline"]
    measures = ["absolute"]
    values = [baseline_value]
    texts = [_fmt(baseline_value)]

    for item in top_items:
        labels.append(f"{item['feature']} = {item['value']}")
        measures.append("relative")
        values.append(item["delta"])
        texts.append(_fmt(item["delta"], signed=True))

    if tail_items:
        other_delta = sum(item["delta"] for item in tail_items)
        labels.append(f"Other ({len(tail_items)} features)")
        measures.append("relative")
        values.append(other_delta)
        texts.append(_fmt(other_delta, signed=True))

    labels.append("Prediction")
    measures.append("total")
    values.append(0.0)
    texts.append(_fmt(predicted_value))

    fig = go.Figure(
        data=[
            go.Waterfall(
                name="Local Drivers",
                orientation="v",
                measure=measures,
                x=labels,
                y=values,
                text=texts,
                textposition="outside",
                connector={"line": {"color": "rgba(148, 163, 184, 0.45)", "width": 1.2}},
                increasing={"marker": {"color": "#10B981"}},
                decreasing={"marker": {"color": "#EF4444"}},
                totals={"marker": {"color": "#3B82F6"}},
            )
        ]
    )
    fig.update_layout(
        title=f"Local Prediction Drivers ({target_label})",
        yaxis_title=target_label,
        xaxis_title="",
        template="plotly_white",
        showlegend=False,
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    if is_probability:
        fig.update_yaxes(tickformat=".0%")
    return fig


def explain_single_prediction(
    fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    input_values: dict[str, Any],
    task_type: str,
    positive_class: Any | None = None,
) -> dict[str, Any]:
    """Explain how each feature pushes a single What-If prediction relative to baseline.

    Uses a deterministic background sample drawn strictly from `X_train` and computes
    model-agnostic symmetrized marginal attributions so `baseline_value + sum(delta)`
    reconciles with `predicted_value` across every supported estimator.

    Args:
        fitted_pipeline: Trained `sklearn.pipeline.Pipeline`.
        X_train: Training split feature DataFrame used as background distribution (never mutated).
        input_values: Dictionary of user-selected What-If feature values.
        task_type: Either `'regression'` or `'classification'`.
        positive_class: Optional target class for binary classification probability attribution.

    Returns:
        Dictionary containing `baseline_value`, `predicted_value`, `target_label`,
        `contributions` list, and Plotly Waterfall `figure`.

    Raises:
        EmptyDatasetError: If `X_train` is empty.
        MLConfigurationError: If pipeline or feature inputs are invalid.
    """
    expected_cols, numeric_cols = _validate_fitted_pipeline(fitted_pipeline)
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise EmptyDatasetError("Cannot explain prediction without a non-empty training background.")

    bg_source = (
        X_train.sample(n=MAX_BACKGROUND_ROWS, random_state=42).copy()
        if len(X_train) > MAX_BACKGROUND_ROWS
        else X_train.copy()
    )
    bg_df = _normalize_frame(bg_source, expected_cols, numeric_cols)
    single_df = _normalize_single_row(input_values, expected_cols, numeric_cols)

    score_fn, target_label = _resolve_explanation_target(
        fitted_pipeline, single_df, task_type, positive_class
    )
    baseline_value = float(np.mean(score_fn(bg_df)))
    predicted_value = float(score_fn(single_df)[0])

    deltas = _compute_marginal_attributions(
        score_fn, bg_df, single_df, expected_cols, baseline_value, predicted_value
    )
    contributions = [
        {
            "feature": col,
            "value": _format_feature_value(input_values[col]),
            "delta": round(float(delta), 6),
        }
        for col, delta in zip(expected_cols, deltas)
    ]
    contributions.sort(key=lambda item: abs(item["delta"]), reverse=True)

    is_probability = task_type == "classification" and target_label.startswith("P(")
    fig = _build_waterfall_figure(
        baseline_value, predicted_value, contributions, target_label, is_probability
    )
    return {
        "baseline_value": round(baseline_value, 6),
        "predicted_value": round(predicted_value, 6),
        "target_label": target_label,
        "contributions": contributions,
        "figure": fig,
    }
