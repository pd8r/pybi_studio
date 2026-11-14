"""Pure Python dynamic filtering and filter-bounds engine for PyBI Studio.

All operations execute on copies of input DataFrames without UI dependencies
or in-place mutations.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

from core.contracts import FilterSpec, LogicalType
from core.exceptions import DatasetValidationError, IncompatibleSelectionError


def _parse_datetime_series(series: pd.Series, col: str) -> pd.Series:
    """Safely parse a datetime or ISO-string Series without mutating the source."""
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series.copy()
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        raise IncompatibleSelectionError(
            f"Column '{col}' has dtype '{series.dtype}' and cannot be used for datetime filtering."
        )
    non_null = series.dropna()
    if non_null.empty:
        return pd.to_datetime(series, errors="coerce")
    parsed = pd.to_datetime(
        series.where(series.isna(), series.astype("string").str.strip()),
        errors="coerce",
        format="mixed",
    )
    if parsed.dropna().empty:
        raise IncompatibleSelectionError(
            f"Column '{col}' contains no parseable datetime values."
        )
    return parsed


def _parse_bound_datetime(value: Any, *, is_upper: bool) -> pd.Timestamp:
    """Parse a filter date/timestamp bound, extending date-only upper bounds to end-of-day."""
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        base = pd.Timestamp(value)
        return base + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1) if is_upper else base

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise IncompatibleSelectionError(f"Invalid datetime filter bound: '{value}'.")

    if (
        is_upper
        and isinstance(value, str)
        and ":" not in value
        and "T" not in value.upper()
    ):
        return parsed + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return parsed


def _build_numeric_range_mask(series: pd.Series, flt: FilterSpec) -> pd.Series:
    """Validate numeric compatibility and build an inclusive [min, max] boolean mask."""
    if flt.logical_type != "numeric":
        raise IncompatibleSelectionError(
            f"Numeric range filter on '{flt.column}' requires logical_type='numeric', got '{flt.logical_type}'."
        )
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise IncompatibleSelectionError(
            f"Column '{flt.column}' has dtype '{series.dtype}' and is incompatible with numeric range filtering."
        )

    min_val = float(flt.min_value) if flt.min_value is not None else None
    max_val = float(flt.max_value) if flt.max_value is not None else None
    if min_val is not None and max_val is not None and min_val > max_val:
        raise IncompatibleSelectionError(
            f"Invalid numeric range for '{flt.column}': min_value ({min_val}) > max_value ({max_val})."
        )

    mask = pd.Series(True, index=series.index, dtype="bool")
    if min_val is not None:
        mask = mask & (series >= min_val)
    if max_val is not None:
        mask = mask & (series <= max_val)
    return mask.fillna(False)


def _build_date_range_mask(series: pd.Series, flt: FilterSpec) -> pd.Series:
    """Validate datetime compatibility and build an inclusive [start, end] boolean mask."""
    if flt.logical_type != "datetime":
        raise IncompatibleSelectionError(
            f"Date range filter on '{flt.column}' requires logical_type='datetime', got '{flt.logical_type}'."
        )

    parsed_series = _parse_datetime_series(series, flt.column)
    min_dt = _parse_bound_datetime(flt.min_value, is_upper=False) if flt.min_value is not None else None
    max_dt = _parse_bound_datetime(flt.max_value, is_upper=True) if flt.max_value is not None else None

    if min_dt is not None and max_dt is not None and min_dt > max_dt:
        raise IncompatibleSelectionError(
            f"Invalid date range for '{flt.column}': start date ({min_dt}) > end date ({max_dt})."
        )

    mask = pd.Series(True, index=series.index, dtype="bool")
    if min_dt is not None:
        mask = mask & (parsed_series >= min_dt)
    if max_dt is not None:
        mask = mask & (parsed_series <= max_dt)
    return mask.fillna(False)


def _build_membership_mask(series: pd.Series, flt: FilterSpec) -> pd.Series:
    """Build a boolean mask for discrete set, equality, boolean, or substring filters."""
    if flt.operator in ("in", "not_in"):
        selected = flt.values or []
        if pd.api.types.is_bool_dtype(series.dtype):
            normalized_bools = {
                v if isinstance(v, bool) else str(v).strip().lower() == "true"
                for v in selected
            }
            matched = series.isin(normalized_bools)
        elif pd.api.types.is_numeric_dtype(series.dtype):
            matched = series.isin(selected)
        else:
            str_selected = {str(v) for v in selected}
            matched = series.where(series.isna(), series.astype("string")).isin(str_selected)
        return (matched if flt.operator == "in" else ~matched).fillna(False)

    if flt.operator in ("equals", "not_equals"):
        eq_mask = series == flt.value
        return (eq_mask if flt.operator == "equals" else ~eq_mask).fillna(False)

    if flt.operator == "contains":
        if flt.value is None:
            raise IncompatibleSelectionError("Operator 'contains' requires a non-null 'value'.")
        return (
            series.astype("string")
            .str.contains(str(flt.value), case=False, na=False, regex=False)
            .fillna(False)
        )

    if flt.operator in ("is_true", "is_false"):
        if flt.logical_type != "boolean":
            raise IncompatibleSelectionError(
                f"Boolean filter '{flt.operator}' requires logical_type='boolean'."
            )
        target_bool = flt.operator == "is_true"
        if pd.api.types.is_bool_dtype(series.dtype):
            return (series == target_bool).fillna(False)
        lowered = series.astype("string").str.strip().str.lower()
        return (lowered == str(target_bool).lower()).fillna(False)

    raise IncompatibleSelectionError(f"Unsupported filter operator: '{flt.operator}'.")


def _evaluate_filter_mask(df: pd.DataFrame, flt: FilterSpec) -> pd.Series:
    """Validate column existence and compute the boolean mask for a single FilterSpec."""
    if flt.column not in df.columns:
        raise IncompatibleSelectionError(
            f"Filter column '{flt.column}' does not exist in dataset."
        )

    series = df[flt.column]
    if flt.operator == "numeric_range" or (flt.operator == "range" and flt.logical_type == "numeric"):
        return _build_numeric_range_mask(series, flt)
    if flt.operator == "date_range" or (flt.operator == "range" and flt.logical_type == "datetime"):
        return _build_date_range_mask(series, flt)
    if flt.operator == "range":
        raise IncompatibleSelectionError(
            f"Range filtering is not supported for logical_type='{flt.logical_type}' on '{flt.column}'."
        )
    return _build_membership_mask(series, flt)


def apply_filters(df: pd.DataFrame, filters: list[FilterSpec]) -> pd.DataFrame:
    """Sequentially apply active filters on a copy of `df`.

    Valid filter combinations that match 0 rows return an empty DataFrame cleanly
    (preserving columns and dtypes) rather than raising an error.

    Args:
        df: Source Pandas DataFrame (never mutated).
        filters: Ordered list of `FilterSpec` objects to apply.

    Returns:
        Filtered copy of `df` with reset integer index.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        IncompatibleSelectionError: If a filter references missing columns or incompatible types.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for filtering.")

    filtered = df.copy()
    for flt in filters:
        mask = _evaluate_filter_mask(filtered, flt)
        filtered = filtered.loc[mask].copy()

    return filtered.reset_index(drop=True)


def _numeric_bounds(series: pd.Series) -> dict[str, Any]:
    """Compute finite numeric min/max bounds for UI range sliders."""
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.empty:
        return {"logical_type": "numeric", "min": None, "max": None, "bounds": None}
    min_v = float(numeric.min())
    max_v = float(numeric.max())
    if not (math.isfinite(min_v) and math.isfinite(max_v)):
        return {"logical_type": "numeric", "min": None, "max": None, "bounds": None}
    return {"logical_type": "numeric", "min": min_v, "max": max_v, "bounds": (min_v, max_v)}


def _datetime_bounds(series: pd.Series, col: str) -> dict[str, Any]:
    """Compute ISO-8601 min/max bounds for UI date-range selectors."""
    non_null = series.dropna()
    if non_null.empty:
        return {"logical_type": "datetime", "min_date": None, "max_date": None, "bounds": None}
    try:
        parsed = _parse_datetime_series(series, col).dropna()
    except IncompatibleSelectionError:
        return {"logical_type": "datetime", "min_date": None, "max_date": None, "bounds": None}
    if parsed.empty:
        return {"logical_type": "datetime", "min_date": None, "max_date": None, "bounds": None}
    min_iso = parsed.min().isoformat()
    max_iso = parsed.max().isoformat()
    return {
        "logical_type": "datetime",
        "min_date": min_iso,
        "max_date": max_iso,
        "bounds": (min_iso, max_iso),
    }


def _discrete_bounds(series: pd.Series, logical_type: LogicalType) -> dict[str, Any]:
    """Compute sorted unique values for categorical or boolean UI multiselectors."""
    non_null = series.dropna()
    if non_null.empty:
        return {"logical_type": logical_type, "options": []}
    if logical_type == "boolean":
        if pd.api.types.is_bool_dtype(series.dtype):
            options = sorted({bool(v) for v in non_null.unique()})
        else:
            options = sorted({str(v).strip().lower() == "true" for v in non_null.unique()})
        return {"logical_type": "boolean", "options": options}
    options = sorted({str(v) for v in non_null.unique()})
    return {"logical_type": "categorical", "options": options}


def get_filter_bounds(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Extract dynamic UI filter metadata for every column in `df`.

    Args:
        df: Pandas DataFrame to inspect (never mutated).
        column_types: Mapping of column names to logical types
            (`'numeric'`, `'categorical'`, `'datetime'`, `'boolean'`).

    Returns:
        Dictionary keyed by column name with sorted unique options for
        categorical/boolean columns, `(min, max)` floats for numeric columns,
        and `(min_date, max_date)` ISO strings for datetime columns.

    Raises:
        DatasetValidationError: If `df` is invalid or `column_types` omits columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for filter bounds inspection.")

    missing = [str(c) for c in df.columns if str(c) not in column_types]
    if missing:
        raise DatasetValidationError(
            f"column_types is missing entries for columns: {missing}."
        )

    bounds: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        col_name = str(col)
        ltype = column_types[col_name]
        if ltype == "numeric":
            bounds[col_name] = _numeric_bounds(df[col])
        elif ltype == "datetime":
            bounds[col_name] = _datetime_bounds(df[col], col_name)
        elif ltype in ("categorical", "boolean"):
            bounds[col_name] = _discrete_bounds(df[col], ltype)  # type: ignore[arg-type]
        else:
            raise IncompatibleSelectionError(
                f"Unsupported logical type '{ltype}' for column '{col_name}'."
            )
    return bounds
