"""Pure Python non-destructive data cleaning recipe engine for PyBI Studio.

All operations execute on copies of the input DataFrame, preserve `raw_df`,
and raise typed exceptions from `core.exceptions` on invalid selections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.contracts import CleaningStep
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    IncompatibleSelectionError,
)


def _validate_dataframe_and_columns(
    df: pd.DataFrame,
    columns: list[str],
    require_columns: bool,
) -> None:
    """Validate that `df` is non-empty and all referenced columns exist."""
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for cleaning.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot apply cleaning operations to an empty dataset.")
    if require_columns and not columns:
        raise IncompatibleSelectionError("Select at least one target column for this operation.")
    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise IncompatibleSelectionError(
            f"Column(s) not found in dataset: {missing_cols}."
        )


def _build_step_report(
    step: CleaningStep,
    rows_before: int,
    rows_after: int,
    *,
    skipped: bool = False,
    cells_imputed: int = 0,
    invalid_cast_counts: dict[str, int] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured report dictionary describing a cleaning step's impact."""
    return {
        "step_id": step.step_id,
        "operation": step.operation,
        "columns": list(step.columns),
        "enabled": step.enabled,
        "skipped": skipped,
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
        "rows_removed": max(0, int(rows_before - rows_after)),
        "cells_imputed": int(cells_imputed),
        "invalid_cast_counts": dict(invalid_cast_counts or {}),
        "warnings": list(warnings or []),
    }


def _apply_drop_duplicates(
    df: pd.DataFrame,
    step: CleaningStep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove duplicate rows across selected columns or the entire DataFrame."""
    keep = step.params.get("keep", "first")
    if keep not in ("first", "last", False):
        raise IncompatibleSelectionError(
            f"Invalid 'keep' parameter '{keep}' for drop_duplicates. Expected 'first', 'last', or False."
        )
    subset = step.columns if step.columns else None
    cleaned = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    if cleaned.empty:
        raise EmptyDatasetError(
            "Removing duplicate rows left 0 remaining rows in the dataset."
        )
    report = _build_step_report(step, len(df), len(cleaned))
    return cleaned, report


def _apply_drop_missing_rows(
    df: pd.DataFrame,
    step: CleaningStep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop rows containing missing values across selected columns or all columns."""
    how = step.params.get("how", "any")
    if how not in ("any", "all"):
        raise IncompatibleSelectionError(
            f"Invalid 'how' parameter '{how}' for drop_missing_rows. Expected 'any' or 'all'."
        )
    subset = step.columns if step.columns else None
    cleaned = df.dropna(subset=subset, how=how).reset_index(drop=True)
    if cleaned.empty:
        raise EmptyDatasetError(
            "Dropping rows with missing values removed 100% of rows, leaving an empty dataset."
        )
    report = _build_step_report(step, len(df), len(cleaned))
    return cleaned, report


def _impute_numeric_series(
    series: pd.Series,
    col: str,
    operation: str,
) -> tuple[pd.Series, int]:
    """Impute missing values in a numeric Series using mean or median."""
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise IncompatibleSelectionError(
            f"Operation '{operation}' requires numeric columns, but '{col}' has dtype '{series.dtype}'."
        )

    finite = series.replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        raise IncompatibleSelectionError(
            f"Cannot compute {operation} on column '{col}' because it has 100% missing or non-finite values."
        )

    missing_count = int(series.isna().sum())
    if missing_count == 0:
        return series.copy(), 0

    fill_val = float(finite.mean()) if operation == "impute_mean" else float(finite.median())
    target = series.astype("float64") if pd.api.types.is_integer_dtype(series.dtype) else series.copy()
    return target.fillna(fill_val), missing_count


def _impute_mode_series(series: pd.Series, col: str) -> tuple[pd.Series, int]:
    """Impute missing values in any Series using its most frequent non-null value."""
    non_null = series.dropna()
    if non_null.empty:
        raise IncompatibleSelectionError(
            f"Cannot compute impute_mode on column '{col}' because it has 100% missing values."
        )

    missing_count = int(series.isna().sum())
    if missing_count == 0:
        return series.copy(), 0

    mode_val = non_null.mode(dropna=True).iloc[0]
    return series.fillna(mode_val), missing_count


def _impute_constant_series(
    series: pd.Series,
    col: str,
    params: dict[str, Any],
) -> tuple[pd.Series, int]:
    """Impute missing values with a user-provided constant matching column compatibility."""
    if "value" in params:
        fill_val = params["value"]
    elif "fill_value" in params:
        fill_val = params["fill_value"]
    else:
        raise IncompatibleSelectionError(
            "Operation 'impute_constant' requires a 'value' parameter in step.params."
        )
    if fill_val is None or (isinstance(fill_val, float) and np.isnan(fill_val)):
        raise IncompatibleSelectionError("Constant imputation value cannot be None or NaN.")

    missing_count = int(series.isna().sum())
    if missing_count == 0:
        return series.copy(), 0

    if pd.api.types.is_bool_dtype(series.dtype):
        if not isinstance(fill_val, bool):
            raise IncompatibleSelectionError(
                f"Column '{col}' is boolean and requires a boolean constant."
            )
        return series.fillna(fill_val), missing_count

    if pd.api.types.is_numeric_dtype(series.dtype):
        if isinstance(fill_val, bool):
            raise IncompatibleSelectionError(
                f"Column '{col}' is numeric and cannot be imputed with a boolean value."
            )
        try:
            numeric_fill = float(fill_val)
        except (TypeError, ValueError) as exc:
            raise IncompatibleSelectionError(
                f"Column '{col}' is numeric and cannot be imputed with non-numeric value '{fill_val}'."
            ) from exc
        target = series.astype("float64") if pd.api.types.is_integer_dtype(series.dtype) else series.copy()
        return target.fillna(numeric_fill), missing_count

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed_fill = pd.to_datetime(fill_val, errors="coerce")
        if pd.isna(parsed_fill):
            raise IncompatibleSelectionError(
                f"Column '{col}' is datetime and cannot be imputed with '{fill_val}'."
            )
        return series.fillna(parsed_fill), missing_count

    if isinstance(series.dtype, pd.CategoricalDtype):
        prepared = (
            series.cat.add_categories([fill_val])
            if fill_val not in series.cat.categories
            else series.copy()
        )
        return prepared.fillna(fill_val), missing_count

    return series.fillna(str(fill_val)), missing_count


def _apply_imputation(
    df: pd.DataFrame,
    step: CleaningStep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply an imputation operation across all target columns."""
    cleaned = df.copy()
    total_imputed = 0
    for col in step.columns:
        series = cleaned[col]
        if step.operation in ("impute_mean", "impute_median"):
            updated, count = _impute_numeric_series(series, col, step.operation)
        elif step.operation == "impute_mode":
            updated, count = _impute_mode_series(series, col)
        else:
            updated, count = _impute_constant_series(series, col, step.params)
        cleaned[col] = updated
        total_imputed += count

    report = _build_step_report(step, len(df), len(cleaned), cells_imputed=total_imputed)
    return cleaned, report


def _cast_numeric_series(series: pd.Series, col: str) -> tuple[pd.Series, int, list[str]]:
    """Convert a Series to numeric, tracking non-null values that fail conversion."""
    before_non_null = int(series.notna().sum())
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("int64"), 0, []

    if pd.api.types.is_numeric_dtype(series.dtype):
        converted = pd.to_numeric(series, errors="coerce")
    else:
        stripped = series.where(series.isna(), series.astype("string").str.strip())
        converted = pd.to_numeric(stripped, errors="coerce")

    after_non_null = int(converted.notna().sum())
    invalid_count = max(0, before_non_null - after_non_null)
    warnings = (
        [f"Column '{col}': {invalid_count} non-null value(s) failed numeric conversion and became NaN."]
        if invalid_count > 0
        else []
    )
    return converted, invalid_count, warnings


def _cast_categorical_series(series: pd.Series, col: str) -> tuple[pd.Series, int, list[str]]:
    """Convert a Series to clean string-backed categorical values preserving missing entries."""
    converted = series.where(series.isna(), series.astype("string").str.strip())
    return converted.astype("string"), 0, []


def _cast_datetime_series(
    series: pd.Series,
    col: str,
    params: dict[str, Any],
) -> tuple[pd.Series, int, list[str]]:
    """Convert a Series to datetime64, tracking unparseable non-null entries."""
    before_non_null = int(series.notna().sum())
    dt_format = params.get("format")

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        converted = series.copy()
    else:
        prepared = series.where(series.isna(), series.astype("string").str.strip())
        if dt_format:
            converted = pd.to_datetime(prepared, errors="coerce", format=dt_format)
        else:
            converted = pd.to_datetime(prepared, errors="coerce", format="mixed")

    after_non_null = int(converted.notna().sum())
    invalid_count = max(0, before_non_null - after_non_null)
    warnings = (
        [f"Column '{col}': {invalid_count} non-null value(s) failed datetime conversion and became NaT."]
        if invalid_count > 0
        else []
    )
    return converted, invalid_count, warnings


def _apply_casting(
    df: pd.DataFrame,
    step: CleaningStep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply type casting across target columns and record conversion failures."""
    cleaned = df.copy()
    invalid_cast_counts: dict[str, int] = {}
    warnings: list[str] = []

    for col in step.columns:
        series = cleaned[col]
        if step.operation == "cast_numeric":
            converted, invalid_count, col_warnings = _cast_numeric_series(series, col)
        elif step.operation == "cast_categorical":
            converted, invalid_count, col_warnings = _cast_categorical_series(series, col)
        else:
            converted, invalid_count, col_warnings = _cast_datetime_series(
                series, col, step.params
            )
        cleaned[col] = converted
        invalid_cast_counts[col] = invalid_count
        warnings.extend(col_warnings)

    report = _build_step_report(
        step,
        len(df),
        len(cleaned),
        invalid_cast_counts=invalid_cast_counts,
        warnings=warnings,
    )
    return cleaned, report


def apply_cleaning_step(
    df: pd.DataFrame,
    step: CleaningStep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute a single non-destructive cleaning step on a copy of `df`.

    Args:
        df: Input DataFrame (never mutated).
        step: Validated `CleaningStep` specification.

    Returns:
        Tuple of `(cleaned_df, step_report)` detailing rows removed, cells imputed,
        invalid cast counts, and warnings.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        EmptyDatasetError: If `df` is empty or the operation removes 100% of rows.
        IncompatibleSelectionError: If columns or operation parameters are incompatible.
    """
    require_cols = step.operation not in ("drop_duplicates", "drop_missing_rows")
    _validate_dataframe_and_columns(df, step.columns, require_columns=require_cols)

    working = df.copy()
    if not step.enabled:
        return working, _build_step_report(step, len(df), len(working), skipped=True)

    if step.operation == "drop_duplicates":
        return _apply_drop_duplicates(working, step)
    if step.operation == "drop_missing_rows":
        return _apply_drop_missing_rows(working, step)
    if step.operation in ("impute_mean", "impute_median", "impute_mode", "impute_constant"):
        return _apply_imputation(working, step)
    if step.operation in ("cast_numeric", "cast_categorical", "cast_datetime"):
        return _apply_casting(working, step)

    raise IncompatibleSelectionError(f"Unsupported cleaning operation: '{step.operation}'.")


def run_cleaning_recipe(
    raw_df: pd.DataFrame,
    recipe: list[CleaningStep],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Sequentially execute a list of cleaning steps starting from a copy of `raw_df`.

    Args:
        raw_df: Untouched source DataFrame.
        recipe: Ordered list of `CleaningStep` specifications.

    Returns:
        Tuple of `(cleaned_df, step_reports)`.

    Raises:
        DatasetValidationError: If `raw_df` is not a Pandas DataFrame.
        EmptyDatasetError: If `raw_df` is empty or any step leaves 0 rows.
        IncompatibleSelectionError: If any step configuration is invalid.
    """
    _validate_dataframe_and_columns(raw_df, [], require_columns=False)
    current_df = raw_df.copy()
    reports: list[dict[str, Any]] = []

    for step in recipe:
        current_df, step_report = apply_cleaning_step(current_df, step)
        reports.append(step_report)

    return current_df, reports


def compute_cleaning_delta(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute before/after summary metrics comparing `raw_df` and `cleaned_df`.

    Args:
        raw_df: Original untouched DataFrame.
        cleaned_df: DataFrame produced after applying cleaning operations.

    Returns:
        Dictionary of row count, missing cell reduction %, duplicate count, and
        memory usage deltas suitable for UI metric cards.

    Raises:
        DatasetValidationError: If either input is not a Pandas DataFrame.
    """
    if not isinstance(raw_df, pd.DataFrame) or not isinstance(cleaned_df, pd.DataFrame):
        raise DatasetValidationError("Both raw_df and cleaned_df must be Pandas DataFrames.")

    raw_rows = int(len(raw_df))
    cleaned_rows = int(len(cleaned_df))
    raw_missing = int(raw_df.isna().sum().sum())
    cleaned_missing = int(cleaned_df.isna().sum().sum())
    missing_reduction_pct = (
        round(((raw_missing - cleaned_missing) / raw_missing) * 100.0, 2)
        if raw_missing > 0
        else 0.0
    )

    raw_dups = int(raw_df.duplicated().sum())
    cleaned_dups = int(cleaned_df.duplicated().sum())
    raw_mem_kb = round(float(raw_df.memory_usage(deep=True).sum()) / 1024.0, 2)
    cleaned_mem_kb = round(float(cleaned_df.memory_usage(deep=True).sum()) / 1024.0, 2)

    return {
        "raw_row_count": raw_rows,
        "cleaned_row_count": cleaned_rows,
        "row_count_delta": cleaned_rows - raw_rows,
        "rows_removed": max(0, raw_rows - cleaned_rows),
        "raw_missing_cells": raw_missing,
        "cleaned_missing_cells": cleaned_missing,
        "missing_cell_delta": cleaned_missing - raw_missing,
        "missing_reduction_pct": missing_reduction_pct,
        "raw_duplicate_count": raw_dups,
        "cleaned_duplicate_count": cleaned_dups,
        "duplicate_count_delta": cleaned_dups - raw_dups,
        "raw_memory_kb": raw_mem_kb,
        "cleaned_memory_kb": cleaned_mem_kb,
        "memory_delta_kb": round(cleaned_mem_kb - raw_mem_kb, 2),
    }
