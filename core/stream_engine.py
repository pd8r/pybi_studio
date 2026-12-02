"""Pure Python real-time streaming window and z-score anomaly radar engine for PyBI Studio.

All functions operate on DataFrame copies without UI dependencies or in-place mutations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    IncompatibleSelectionError,
)

STREAM_SEQ_COL: str = "_stream_seq"
MIN_ANOMALY_SAMPLES: int = 5


def _resolve_datetime_col(
    df: pd.DataFrame,
    column_types: dict[str, str],
    time_col: str | None,
) -> str | None:
    """Resolve and validate the timestamp column used for chronological stream ordering."""
    if time_col is not None:
        if time_col not in df.columns:
            raise IncompatibleSelectionError(
                f"Time column '{time_col}' does not exist in the dataset."
            )
        return time_col

    for col in df.columns:
        col_name = str(col)
        if column_types.get(col_name) == "datetime":
            return col_name
    return None


def prepare_stream_frame(
    df: pd.DataFrame,
    column_types: dict[str, str],
    time_col: str | None = None,
) -> pd.DataFrame:
    """Prepare a chronologically ordered copy of `df` for sliding-window telemetry streaming.

    If `time_col` is None, automatically uses the first detected `datetime` column.
    When no datetime column is available, preserves row order and adds a non-destructive
    sequential index column (`_stream_seq`) for X-axis plotting.

    Args:
        df: Source Pandas DataFrame (never mutated).
        column_types: Mapping of column names to logical types.
        time_col: Optional explicit timestamp column name.

    Returns:
        New DataFrame copy ordered for stream playback with reset integer index.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        EmptyDatasetError: If `df` contains 0 rows or 0 columns.
        IncompatibleSelectionError: If an explicit `time_col` is missing from `df`.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for stream preparation.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot prepare a live stream from an empty dataset.")

    working = df.copy()
    resolved_time = _resolve_datetime_col(working, column_types, time_col)

    if resolved_time is not None:
        series = working[resolved_time]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            parsed_ts = series.copy()
        else:
            parsed_ts = pd.to_datetime(
                series.where(series.isna(), series.astype("string").str.strip()),
                errors="coerce",
                format="mixed",
            )
        if parsed_ts.notna().any():
            order = parsed_ts.argsort(kind="mergesort")
            working = working.iloc[order].reset_index(drop=True)
            return working

    working = working.reset_index(drop=True)
    if STREAM_SEQ_COL not in working.columns:
        working[STREAM_SEQ_COL] = np.arange(1, len(working) + 1, dtype=int)
    return working


def slice_stream_window(
    stream_df: pd.DataFrame,
    cursor: int,
    window_size: int,
) -> pd.DataFrame:
    """Return a bounded sliding window copy ending at `cursor`.

    Args:
        stream_df: Prepared stream DataFrame (never mutated).
        cursor: Exclusive upper row index bound (clamped to `[0, len(stream_df)]`).
        window_size: Maximum number of trailing rows to include (`>= 1`).

    Returns:
        Copy of `stream_df.iloc[max(0, end - window_size):end]`.

    Raises:
        DatasetValidationError: If `stream_df` is not a Pandas DataFrame.
        IncompatibleSelectionError: If `window_size < 1`.
    """
    if not isinstance(stream_df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for stream window slicing.")
    if window_size < 1:
        raise IncompatibleSelectionError("Stream window_size must be at least 1.")

    total = len(stream_df)
    end = max(0, min(int(cursor), total))
    start = max(0, end - int(window_size))
    return stream_df.iloc[start:end].copy()


def detect_stream_anomalies(
    window_df: pd.DataFrame,
    metric_col: str,
    z_threshold: float = 2.5,
) -> dict[str, Any]:
    """Compute sliding-window z-score statistics and flag anomaly spikes.

    Guards gracefully against empty windows, `NaN`/`Inf` values, fewer than 5 valid
    numeric observations, and zero-variance (`std == 0`) windows without division-by-zero.

    Args:
        window_df: Active sliding-window DataFrame (never mutated).
        metric_col: Numeric column name to monitor.
        z_threshold: Positive absolute z-score threshold (`|z| >= z_threshold`).

    Returns:
        Dictionary containing `anomaly_count`, `latest_is_anomaly`, `latest_value`,
        `latest_zscore`, `window_mean`, `window_std`, `upper_bound`, `lower_bound`,
        `anomaly_positions`, and `anomaly_rows`.

    Raises:
        DatasetValidationError: If `window_df` is not a Pandas DataFrame.
        IncompatibleSelectionError: If `metric_col` is missing/non-numeric or `z_threshold <= 0`.
    """
    if not isinstance(window_df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for anomaly detection.")
    if metric_col not in window_df.columns:
        raise IncompatibleSelectionError(f"Metric column '{metric_col}' not found in stream window.")
    if z_threshold <= 0:
        raise IncompatibleSelectionError("z_threshold must be strictly positive.")

    series = window_df[metric_col]
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise IncompatibleSelectionError(
            f"Stream anomaly detection requires a numeric column, got '{series.dtype}' for '{metric_col}'."
        )

    empty_rows = window_df.iloc[0:0].copy()
    if window_df.empty:
        return {
            "anomaly_count": 0,
            "latest_is_anomaly": False,
            "latest_value": None,
            "latest_zscore": None,
            "window_mean": None,
            "window_std": None,
            "upper_bound": None,
            "lower_bound": None,
            "anomaly_positions": [],
            "anomaly_rows": empty_rows,
        }

    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()

    raw_latest = numeric.iloc[-1]
    latest_value = round(float(raw_latest), 4) if pd.notna(raw_latest) and math.isfinite(float(raw_latest)) else None
    raw_mean = float(valid.mean()) if not valid.empty else None
    raw_std = float(valid.std(ddof=1)) if len(valid) >= 2 else None

    window_mean = round(raw_mean, 4) if raw_mean is not None and math.isfinite(raw_mean) else None
    window_std = round(raw_std, 4) if raw_std is not None and math.isfinite(raw_std) else None

    if (
        len(valid) < MIN_ANOMALY_SAMPLES
        or raw_mean is None
        or raw_std is None
        or not math.isfinite(raw_std)
        or raw_std == 0.0
    ):
        return {
            "anomaly_count": 0,
            "latest_is_anomaly": False,
            "latest_value": latest_value,
            "latest_zscore": None,
            "window_mean": window_mean,
            "window_std": window_std,
            "upper_bound": None,
            "lower_bound": None,
            "anomaly_positions": [],
            "anomaly_rows": empty_rows,
        }

    z_scores = (numeric - raw_mean) / raw_std
    anomaly_mask = (z_scores.abs() >= float(z_threshold)).fillna(False)
    anomaly_positions = [int(idx) for idx, is_anom in enumerate(anomaly_mask.tolist()) if is_anom]

    anomaly_rows = window_df.iloc[anomaly_positions].copy()
    if not anomaly_rows.empty:
        anomaly_rows["z_score"] = np.round(z_scores.iloc[anomaly_positions].to_numpy(dtype=float), 3)

    last_z = z_scores.iloc[-1]
    latest_zscore = round(float(last_z), 3) if pd.notna(last_z) and math.isfinite(float(last_z)) else None

    return {
        "anomaly_count": len(anomaly_positions),
        "latest_is_anomaly": bool(anomaly_mask.iloc[-1]),
        "latest_value": latest_value,
        "latest_zscore": latest_zscore,
        "window_mean": window_mean,
        "window_std": window_std,
        "upper_bound": round(raw_mean + float(z_threshold) * raw_std, 4),
        "lower_bound": round(raw_mean - float(z_threshold) * raw_std, 4),
        "anomaly_positions": anomaly_positions,
        "anomaly_rows": anomaly_rows,
    }


def _resolve_x_values(
    window_df: pd.DataFrame,
    x_col: str | None,
) -> tuple[list[Any] | pd.Series, str]:
    """Resolve X-axis coordinates and label for live telemetry plotting."""
    if x_col is not None and x_col in window_df.columns:
        return window_df[x_col], x_col
    if STREAM_SEQ_COL in window_df.columns:
        return window_df[STREAM_SEQ_COL], "Sequence"
    return list(range(1, len(window_df) + 1)), "Tick"


def build_live_stream_figure(
    window_df: pd.DataFrame,
    x_col: str | None,
    metric_col: str,
    anomaly_result: dict[str, Any],
) -> go.Figure:
    """Build an interactive Plotly figure for the scrolling telemetry window and anomaly radar.

    Displays the live scrolling metric line, dashed upper/lower z-score threshold bounds,
    and bright red markers (`#EF4444`) on detected anomaly spikes.

    Args:
        window_df: Active sliding-window DataFrame (never mutated).
        x_col: Optional X-axis column name (falls back to `_stream_seq` or sequential ticks).
        metric_col: Numeric column plotted on the Y-axis.
        anomaly_result: Output dictionary from `detect_stream_anomalies`.

    Returns:
        Plotly `go.Figure` ready for UI rendering.

    Raises:
        DatasetValidationError: If `window_df` is not a Pandas DataFrame.
        IncompatibleSelectionError: If `metric_col` is missing from `window_df`.
    """
    if not isinstance(window_df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for stream chart building.")
    if metric_col not in window_df.columns:
        raise IncompatibleSelectionError(f"Metric column '{metric_col}' not found in stream window.")

    x_vals, x_label = _resolve_x_values(window_df, x_col)
    y_vals = pd.to_numeric(window_df[metric_col], errors="coerce")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers",
            name=metric_col,
            line={"color": "#3B82F6", "width": 2.2},
            marker={"color": "#38BDF8", "size": 4},
        )
    )

    window_mean = anomaly_result.get("window_mean")
    upper_bound = anomaly_result.get("upper_bound")
    lower_bound = anomaly_result.get("lower_bound")

    if window_mean is not None:
        fig.add_hline(
            y=float(window_mean),
            line_dash="dot",
            line_color="rgba(156, 163, 175, 0.45)",
            annotation_text=f"Mean ({window_mean:,.2f})",
            annotation_position="top left",
        )
    if upper_bound is not None:
        fig.add_hline(
            y=float(upper_bound),
            line_dash="dash",
            line_color="rgba(245, 158, 11, 0.75)",
            annotation_text=f"Upper ({upper_bound:,.2f})",
            annotation_position="top right",
        )
    if lower_bound is not None:
        fig.add_hline(
            y=float(lower_bound),
            line_dash="dash",
            line_color="rgba(245, 158, 11, 0.75)",
            annotation_text=f"Lower ({lower_bound:,.2f})",
            annotation_position="bottom right",
        )

    positions: list[int] = list(anomaly_result.get("anomaly_positions") or [])
    valid_pos = [p for p in positions if 0 <= p < len(window_df)]
    if valid_pos:
        anom_x = x_vals.iloc[valid_pos] if isinstance(x_vals, pd.Series) else [x_vals[p] for p in valid_pos]
        anom_y = y_vals.iloc[valid_pos]
        fig.add_trace(
            go.Scatter(
                x=anom_x,
                y=anom_y,
                mode="markers",
                name="Anomaly Spike",
                marker={
                    "color": "#EF4444",
                    "size": 11,
                    "symbol": "circle",
                    "line": {"color": "#FEF2F2", "width": 1.5},
                },
            )
        )

    fig.update_layout(
        title={"text": f"Live Telemetry: {metric_col}", "x": 0.01, "xanchor": "left"},
        xaxis_title=x_label,
        yaxis_title=metric_col,
        hovermode="x unified",
    )
    return fig
