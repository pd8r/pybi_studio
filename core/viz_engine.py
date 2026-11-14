"""Pure Python KPI computation and Plotly visualization engine for PyBI Studio.

All functions return structured Python dictionaries or Plotly `go.Figure` objects
without UI framework dependencies or input DataFrame mutations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from core.contracts import ChartSpec, KPISpec
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    IncompatibleSelectionError,
)

NUMERIC_KPI_AGGS: set[str] = {"sum", "mean", "median", "min", "max", "std"}
PIE_MAX_CATEGORIES: int = 12


def _format_kpi_value(value: int | float, spec: KPISpec) -> str:
    """Safely apply format specification, prefix, and suffix to a KPI scalar."""
    if isinstance(value, int):
        try:
            core_str = format(value, spec.format_str)
        except ValueError:
            core_str = f"{value:,d}"
    else:
        try:
            core_str = format(value, spec.format_str)
        except ValueError:
            core_str = f"{value:,.2f}"
    return f"{spec.prefix}{core_str}{spec.suffix}"


def _compute_numeric_kpi_value(
    clean: pd.Series,
    aggregation: str,
    col_name: str,
) -> tuple[float | None, str | None]:
    """Compute a numeric KPI aggregation on finite values with NaN/Inf guards."""
    if clean.empty:
        return None, f"Column '{col_name}' contains no finite numeric values."
    if aggregation == "std" and len(clean) < 2:
        return None, f"Standard deviation requires at least 2 finite values in '{col_name}'."

    agg_map = {
        "sum": clean.sum,
        "mean": clean.mean,
        "median": clean.median,
        "min": clean.min,
        "max": clean.max,
        "std": clean.std,
    }
    raw_val = float(agg_map[aggregation]())
    if not math.isfinite(raw_val):
        return None, f"Computed {aggregation} for '{col_name}' is non-finite."
    return raw_val, None


def compute_kpi(df: pd.DataFrame, spec: KPISpec) -> dict[str, Any]:
    """Compute a single KPI metric safely from a DataFrame and `KPISpec`.

    Supports `count`, `nunique`, `sum`, `mean`, `median`, `min`, `max`, and `std`.
    Guards against non-numeric columns on numeric aggregations, empty DataFrames,
    and `NaN`/`Inf` outputs.

    Args:
        df: Source DataFrame (never mutated).
        spec: Validated `KPISpec` configuration.

    Returns:
        Structured dictionary with `kpi_id`, `title`, `column`, `aggregation`,
        `value`, `formatted_value`, `valid_count`, `is_empty`, and `warning`.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        IncompatibleSelectionError: If column is missing or incompatible with aggregation.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for KPI computation.")
    if spec.column not in df.columns:
        raise IncompatibleSelectionError(f"KPI column '{spec.column}' does not exist in dataset.")

    series = df[spec.column]
    is_numeric_col = pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(
        series.dtype
    )
    if spec.aggregation in NUMERIC_KPI_AGGS and not is_numeric_col:
        raise IncompatibleSelectionError(
            f"KPI aggregation '{spec.aggregation}' requires a numeric column, "
            f"but '{spec.column}' has dtype '{series.dtype}'."
        )

    base = {
        "kpi_id": spec.kpi_id,
        "title": spec.title,
        "column": spec.column,
        "aggregation": spec.aggregation,
    }
    if df.empty:
        if spec.aggregation in ("count", "nunique"):
            return {
                **base,
                "value": 0,
                "formatted_value": _format_kpi_value(0, spec),
                "valid_count": 0,
                "is_empty": True,
                "warning": "No matching records to compute KPI.",
            }
        return {
            **base,
            "value": None,
            "formatted_value": "N/A",
            "valid_count": 0,
            "is_empty": True,
            "warning": "No matching records to compute KPI.",
        }

    if spec.aggregation in ("count", "nunique"):
        val = int(series.notna().sum()) if spec.aggregation == "count" else int(series.nunique(dropna=True))
        return {
            **base,
            "value": val,
            "formatted_value": _format_kpi_value(val, spec),
            "valid_count": int(series.notna().sum()),
            "is_empty": False,
            "warning": None,
        }

    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    num_val, warn = _compute_numeric_kpi_value(clean, spec.aggregation, spec.column)
    formatted = _format_kpi_value(num_val, spec) if num_val is not None else "N/A"
    return {
        **base,
        "value": num_val,
        "formatted_value": formatted,
        "valid_count": int(len(clean)),
        "is_empty": len(clean) == 0,
        "warning": warn,
    }


def _validate_chart_columns(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> None:
    """Verify all columns referenced by `ChartSpec` exist in `df` and `column_types`."""
    for col in (spec.x_col, spec.y_col, spec.color_col):
        if col is not None:
            if col not in df.columns:
                raise IncompatibleSelectionError(
                    f"Chart column '{col}' does not exist in dataset."
                )
            if col not in column_types:
                raise IncompatibleSelectionError(
                    f"Column '{col}' is missing from column_types schema."
                )


def _require_numeric_col(col: str | None, column_types: dict[str, str], context: str) -> str:
    """Assert a column is provided and has logical type 'numeric'."""
    if not col:
        raise IncompatibleSelectionError(f"{context} requires a numeric column selection.")
    if column_types.get(col) != "numeric":
        raise IncompatibleSelectionError(
            f"{context} requires a numeric column, but '{col}' is '{column_types.get(col)}'."
        )
    return col


def _style_figure(
    fig: go.Figure,
    title: str,
    x_title: str | None = None,
    y_title: str | None = None,
) -> go.Figure:
    """Apply consistent readable styling to any Plotly figure."""
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        margin={"l": 48, "r": 24, "t": 56, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def _aggregate_xy(
    df: pd.DataFrame,
    x_col: str,
    y_col: str | None,
    aggregation: str,
    color_col: str | None,
    column_types: dict[str, str],
) -> tuple[pd.DataFrame, str]:
    """Group and aggregate `df` by `x_col` (and optional `color_col`)."""
    group_cols = [x_col] + ([color_col] if color_col and color_col != x_col else [])
    working = df.copy()

    if aggregation in ("count", "nunique"):
        if aggregation == "count":
            if y_col:
                agg_df = working.groupby(group_cols, dropna=False, as_index=False)[y_col].count()
                y_name = y_col
            else:
                agg_df = working.groupby(group_cols, dropna=False, as_index=False).size()
                agg_df = agg_df.rename(columns={"size": "count"})
                y_name = "count"
        else:
            target = y_col or x_col
            agg_df = working.groupby(group_cols, dropna=False, as_index=False)[target].nunique()
            y_name = target
        return agg_df, y_name

    target_y = _require_numeric_col(y_col, column_types, f"Aggregation '{aggregation}'")
    if aggregation == "none":
        return working, target_y

    agg_df = working.groupby(group_cols, dropna=False, as_index=False)[target_y].agg(aggregation)
    return agg_df, target_y


def _build_bar_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a bar chart with optional grouping, aggregation, sorting, and top-N."""
    if not spec.x_col:
        raise IncompatibleSelectionError("Bar chart requires an X-axis column (`x_col`).")
    if spec.aggregation == "none":
        _require_numeric_col(spec.y_col, column_types, "Bar chart without aggregation")

    plot_df, y_name = _aggregate_xy(
        df, spec.x_col, spec.y_col, spec.aggregation, spec.color_col, column_types
    )
    if spec.top_n is not None and spec.x_col in plot_df.columns:
        top_cats = (
            plot_df.groupby(spec.x_col, as_index=False)[y_name]
            .sum()
            .nlargest(spec.top_n, y_name)[spec.x_col]
        )
        plot_df = plot_df[plot_df[spec.x_col].isin(top_cats)].copy()

    sort_col = spec.sort_by if spec.sort_by in plot_df.columns else None
    if sort_col:
        plot_df = plot_df.sort_values(by=sort_col, ascending=spec.ascending)

    fig = px.bar(
        plot_df,
        x=spec.x_col,
        y=y_name,
        color=spec.color_col,
        barmode="group" if spec.color_col else "relative",
        title=spec.title,
    )
    y_label = f"{spec.aggregation.title()}({y_name})" if spec.aggregation != "none" else y_name
    return _style_figure(fig, spec.title, spec.x_col, y_label), []


def _build_line_or_area_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
    *,
    is_area: bool = False,
) -> tuple[go.Figure, list[str]]:
    """Build a line or area chart with safe chronological sorting for datetime X-axes."""
    if not spec.x_col:
        raise IncompatibleSelectionError(f"{spec.chart_type.title()} chart requires `x_col`.")
    if spec.aggregation not in ("count", "nunique"):
        _require_numeric_col(spec.y_col, column_types, f"{spec.chart_type.title()} chart")

    working = df.copy()
    if column_types[spec.x_col] == "datetime" and not pd.api.types.is_datetime64_any_dtype(
        working[spec.x_col].dtype
    ):
        working[spec.x_col] = pd.to_datetime(
            working[spec.x_col].where(working[spec.x_col].isna(), working[spec.x_col].astype("string")),
            errors="coerce",
            format="mixed",
        )
        working = working.dropna(subset=[spec.x_col])
        if working.empty:
            raise IncompatibleSelectionError(
                f"Datetime column '{spec.x_col}' has no valid timestamps to plot."
            )

    plot_df, y_name = _aggregate_xy(
        working, spec.x_col, spec.y_col, spec.aggregation, spec.color_col, column_types
    )
    plot_df = plot_df.sort_values(by=spec.x_col, ascending=True)

    fig_fn = px.area if is_area else px.line
    fig = fig_fn(plot_df, x=spec.x_col, y=y_name, color=spec.color_col, title=spec.title)
    y_label = f"{spec.aggregation.title()}({y_name})" if spec.aggregation != "none" else y_name
    return _style_figure(fig, spec.title, spec.x_col, y_label), []


def _build_pie_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a pie chart, auto-grouping > 12 categories into 'Other' with a warning."""
    if not spec.x_col:
        raise IncompatibleSelectionError("Pie chart requires a category column (`x_col`).")
    if column_types[spec.x_col] == "datetime":
        raise IncompatibleSelectionError(
            f"Pie chart cannot use datetime column '{spec.x_col}' for slices."
        )

    working = df.copy()
    if spec.y_col and spec.aggregation not in ("count", "nunique"):
        _require_numeric_col(spec.y_col, column_types, "Pie chart values")
        agg_op = "sum" if spec.aggregation == "none" else spec.aggregation
        pie_df = working.groupby(spec.x_col, dropna=False, as_index=False)[spec.y_col].agg(agg_op)
        val_col = spec.y_col
    else:
        pie_df = working.groupby(spec.x_col, dropna=False, as_index=False).size()
        pie_df = pie_df.rename(columns={"size": "count"})
        val_col = "count"

    pie_df = pie_df.dropna(subset=[val_col])
    if (pie_df[val_col] < 0).any():
        raise IncompatibleSelectionError("Pie chart values cannot contain negative numbers.")

    pie_df[spec.x_col] = pie_df[spec.x_col].fillna("Missing").astype(str)
    pie_df = pie_df.sort_values(by=val_col, ascending=False).reset_index(drop=True)

    warnings: list[str] = []
    if len(pie_df) > PIE_MAX_CATEGORIES:
        total_cats = len(pie_df)
        keep_count = PIE_MAX_CATEGORIES - 1
        top_df = pie_df.iloc[:keep_count].copy()
        other_sum = float(pie_df.iloc[keep_count:][val_col].sum())
        other_row = pd.DataFrame([{spec.x_col: "Other", val_col: other_sum}])
        pie_df = pd.concat([top_df, other_row], ignore_index=True)
        warnings.append(
            f"Grouped {total_cats - keep_count} smaller categories in '{spec.x_col}' "
            f"into 'Other' (showing top {keep_count} of {total_cats} categories)."
        )

    fig = px.pie(pie_df, names=spec.x_col, values=val_col, title=spec.title)
    return _style_figure(fig, spec.title), warnings


def _build_scatter_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a scatter plot requiring numeric/datetime X and numeric Y axes."""
    if not spec.x_col or not spec.y_col:
        raise IncompatibleSelectionError("Scatter plot requires both `x_col` and `y_col`.")
    if column_types[spec.x_col] not in ("numeric", "datetime"):
        raise IncompatibleSelectionError(
            f"Scatter plot X-axis requires a numeric or datetime column, got '{column_types[spec.x_col]}'."
        )
    _require_numeric_col(spec.y_col, column_types, "Scatter plot Y-axis")

    plot_df = df.dropna(subset=[spec.x_col, spec.y_col]).copy()
    if plot_df.empty:
        raise IncompatibleSelectionError("No non-missing pairs available for scatter plot.")

    fig = px.scatter(
        plot_df, x=spec.x_col, y=spec.y_col, color=spec.color_col, title=spec.title
    )
    return _style_figure(fig, spec.title, spec.x_col, spec.y_col), []


def _build_histogram_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a distribution histogram for a numeric or datetime column."""
    if not spec.x_col:
        raise IncompatibleSelectionError("Histogram requires an X-axis column (`x_col`).")
    if column_types[spec.x_col] not in ("numeric", "datetime"):
        raise IncompatibleSelectionError(
            f"Histogram requires a numeric or datetime column, got '{column_types[spec.x_col]}' for '{spec.x_col}'."
        )

    plot_df = df.dropna(subset=[spec.x_col]).copy()
    if plot_df.empty:
        raise IncompatibleSelectionError(
            f"Column '{spec.x_col}' has 100% missing values and cannot be plotted."
        )

    fig = px.histogram(
        plot_df,
        x=spec.x_col,
        color=spec.color_col,
        nbins=spec.nbins,
        title=spec.title,
    )
    return _style_figure(fig, spec.title, spec.x_col, "Count"), []


def _build_box_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a box plot with optional categorical grouping."""
    num_col = spec.y_col or spec.x_col
    _require_numeric_col(num_col, column_types, "Box plot")

    group_col = spec.x_col if spec.y_col and spec.x_col else None
    plot_df = df.dropna(subset=[num_col]).copy()
    if plot_df.empty:
        raise IncompatibleSelectionError(
            f"Numeric column '{num_col}' has 100% missing values and cannot be plotted."
        )

    fig = px.box(
        plot_df,
        x=group_col,
        y=num_col,
        color=spec.color_col,
        title=spec.title,
    )
    return _style_figure(fig, spec.title, group_col or "", num_col), []


def _build_heatmap_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build a numeric correlation matrix heatmap or 2D categorical pivot heatmap."""
    if spec.x_col and spec.y_col:
        if spec.x_col == spec.y_col:
            raise IncompatibleSelectionError("Heatmap X and Y columns must be different.")
        if column_types[spec.x_col] in ("categorical", "boolean") and column_types[
            spec.y_col
        ] in ("categorical", "boolean"):
            if spec.color_col:
                val_col = _require_numeric_col(spec.color_col, column_types, "Heatmap value")
                agg_op = "mean" if spec.aggregation == "none" else spec.aggregation
                pivot = df.pivot_table(
                    index=spec.y_col, columns=spec.x_col, values=val_col, aggfunc=agg_op
                )
            else:
                pivot = pd.crosstab(df[spec.y_col], df[spec.x_col])
            fig = px.imshow(pivot, text_auto=True, aspect="auto", title=spec.title)
            return _style_figure(fig, spec.title, spec.x_col, spec.y_col), []

    numeric_cols = [col for col, ltype in column_types.items() if ltype == "numeric" and col in df.columns]
    if len(numeric_cols) < 2:
        raise IncompatibleSelectionError(
            "Correlation heatmap requires at least 2 numeric columns in the dataset."
        )

    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    valid_cols = [col for col in numeric_cols if num_df[col].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        raise IncompatibleSelectionError(
            "Correlation heatmap requires at least 2 numeric columns with non-zero variance."
        )

    corr_matrix = num_df[valid_cols].corr(numeric_only=True)
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title=spec.title,
    )
    return _style_figure(fig, spec.title, "Features", "Features"), []


def build_chart(
    df: pd.DataFrame,
    spec: ChartSpec,
    column_types: dict[str, str],
) -> tuple[go.Figure, list[str]]:
    """Build an interactive Plotly figure and UX warnings for a `ChartSpec`.

    Supports `bar`, `line`, `area`, `pie`, `scatter`, `histogram`, `box`, and `heatmap`.

    Args:
        df: Source Pandas DataFrame (never mutated).
        spec: Validated `ChartSpec` defining chart type, axes, and aggregations.
        column_types: Mapping of column names to detected logical types.

    Returns:
        Tuple of `(plotly.graph_objects.Figure, warnings_list)`.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        EmptyDatasetError: If `df` contains 0 rows or 0 columns.
        IncompatibleSelectionError: If axes/aggregations are incompatible with column types.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for chart building.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot build chart: dataset has 0 rows matching current filters.")

    _validate_chart_columns(df, spec, column_types)

    if spec.chart_type == "bar":
        return _build_bar_chart(df, spec, column_types)
    if spec.chart_type == "line":
        return _build_line_or_area_chart(df, spec, column_types, is_area=False)
    if spec.chart_type == "area":
        return _build_line_or_area_chart(df, spec, column_types, is_area=True)
    if spec.chart_type == "pie":
        return _build_pie_chart(df, spec, column_types)
    if spec.chart_type == "scatter":
        return _build_scatter_chart(df, spec, column_types)
    if spec.chart_type == "histogram":
        return _build_histogram_chart(df, spec, column_types)
    if spec.chart_type == "box":
        return _build_box_chart(df, spec, column_types)
    if spec.chart_type == "heatmap":
        return _build_heatmap_chart(df, spec, column_types)

    raise IncompatibleSelectionError(f"Unsupported chart type: '{spec.chart_type}'.")
