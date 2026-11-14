"""Pure Python data ingestion, schema inference, and profiling engine for PyBI Studio.

This module strictly avoids UI imports and never mutates caller-provided DataFrames.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from core.contracts import LogicalType
from core.exceptions import DatasetValidationError, EmptyDatasetError

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx")
CSV_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
CSV_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")
DATETIME_MIN_VALID_RATIO: float = 0.75
HIGH_MISSING_PCT_THRESHOLD: float = 20.0
HIGH_SKEW_THRESHOLD: float = 2.0
DATE_SHAPE_PATTERN: str = (
    r"(?i)"
    r"(?:(?<!\d)(?:19|20)\d{2}[-/]\d{1,2}(?:[-/]\d{1,2})?(?!\d))"
    r"|(?:(?<!\d)\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?!\d))"
    r"|(?:(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d))"
    r"|(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b.*\d)"
    r"|(?:\d.*\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b)"
)


def _extract_raw_bytes_and_name(
    file_source: str | Path | bytes | IO[bytes],
    filename: str | None,
) -> tuple[bytes, str]:
    """Read raw bytes and resolve the filename from a path, bytes, or binary stream."""
    resolved_name = filename
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        resolved_name = resolved_name or path.name
        if not path.exists() or not path.is_file():
            raise DatasetValidationError(f"File not found: '{path}'.")
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise DatasetValidationError("Unable to read file from disk.", str(exc)) from exc
    elif isinstance(file_source, (bytes, bytearray)):
        raw_bytes = bytes(file_source)
    elif hasattr(file_source, "read"):
        resolved_name = resolved_name or getattr(file_source, "name", None)
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        content = file_source.read()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    else:
        raise DatasetValidationError(
            "Unsupported file source type. Provide a file path, bytes, or binary stream."
        )

    if not resolved_name:
        raise DatasetValidationError("Filename is required to determine the dataset format.")
    return raw_bytes, str(resolved_name)


def _decode_csv_bytes(raw_bytes: bytes) -> str:
    """Decode CSV bytes safely across UTF-8 and Latin-1 encodings."""
    if b"\x00" in raw_bytes:
        raise DatasetValidationError("Corrupt or binary file detected; expected a text CSV file.")

    for encoding in CSV_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if not text.strip():
                raise EmptyDatasetError("The uploaded CSV file is empty.")
            return text
        except UnicodeDecodeError:
            continue

    raise DatasetValidationError("Unable to decode CSV file with supported encodings.")


def _detect_csv_delimiter(text: str) -> str:
    """Detect the most likely CSV delimiter using Sniffer with a frequency fallback."""
    non_empty_lines = [line for line in text.splitlines()[:25] if line.strip()]
    sample = "\n".join(non_empty_lines)[:8192]
    if not sample:
        return ","

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="".join(CSV_DELIMITERS))
        if dialect.delimiter in CSV_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass

    header_line = non_empty_lines[0]
    counts = {delim: header_line.count(delim) for delim in CSV_DELIMITERS}
    best_delim = max(counts, key=lambda d: counts[d])
    return best_delim if counts[best_delim] > 0 else ","


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the DataFrame with clean, stringified column names."""
    normalized = df.copy()
    cleaned_cols: list[str] = []
    for idx, col in enumerate(normalized.columns):
        name = str(col).strip()
        cleaned_cols.append(name if name else f"unnamed_{idx}")
    normalized.columns = cleaned_cols
    return normalized


def _load_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse raw CSV bytes into a non-empty DataFrame."""
    text = _decode_csv_bytes(raw_bytes)
    delimiter = _detect_csv_delimiter(text)
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise EmptyDatasetError("The CSV file contains no data.") from exc
    except (pd.errors.ParserError, ValueError, OSError) as exc:
        raise DatasetValidationError("Failed to parse CSV file.", str(exc)) from exc

    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("The CSV file contains zero data rows or columns.")
    return _normalize_columns(df)


def _load_xlsx(raw_bytes: bytes) -> pd.DataFrame:
    """Parse raw Excel (.xlsx) bytes into a non-empty DataFrame."""
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
    except (zipfile.BadZipFile, InvalidFileException, ValueError, OSError, EOFError) as exc:
        raise DatasetValidationError("Failed to parse Excel (.xlsx) file.", str(exc)) from exc

    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("The Excel file contains zero data rows or columns.")
    return _normalize_columns(df)


def load_dataset(
    file_source: str | Path | bytes | IO[bytes],
    filename: str | None = None,
) -> pd.DataFrame:
    """Load a `.csv` or `.xlsx` dataset safely without mutating inputs.

    Supports UTF-8/Latin-1 CSV encoding fallback, automatic CSV delimiter
    detection, and openpyxl Excel parsing.

    Args:
        file_source: File path, raw bytes, or binary file-like object.
        filename: Original filename (required when `file_source` has no `.name`).

    Returns:
        A newly created Pandas DataFrame containing the ingested dataset.

    Raises:
        EmptyDatasetError: If the file has zero bytes or zero data rows/columns.
        DatasetValidationError: If the extension is unsupported or the file is corrupt.
    """
    raw_bytes, resolved_name = _extract_raw_bytes_and_name(file_source, filename)
    if len(raw_bytes) == 0:
        raise EmptyDatasetError(f"The file '{resolved_name}' is empty (0 bytes).")

    ext = Path(resolved_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. Expected .csv or .xlsx."
        )

    if ext == ".csv":
        return _load_csv(raw_bytes)
    return _load_xlsx(raw_bytes)


def _is_boolean_series(series: pd.Series) -> bool:
    """Check whether a Series represents boolean values."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    if pd.api.types.is_numeric_dtype(series.dtype):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    normalized = non_null.astype(str).str.strip().str.lower()
    return set(normalized.unique()).issubset({"true", "false"})


def _is_datetime_series(series: pd.Series) -> bool:
    """Safely check whether a Series contains datetime64 or parseable string timestamps."""
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return True
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    str_vals = non_null.astype(str).str.strip()
    str_vals = str_vals[str_vals != ""]
    if str_vals.empty:
        return False

    # Require plausible date/time structure so IDs like 'M-01' or years like '1999' stay categorical.
    date_shaped_mask = str_vals.str.contains(DATE_SHAPE_PATTERN, regex=True)
    candidates = str_vals[date_shaped_mask]
    if candidates.empty:
        return False

    parsed = pd.to_datetime(candidates, errors="coerce", format="mixed")
    valid_count = int(parsed.notna().sum())
    return valid_count >= 1 and (valid_count / len(str_vals)) >= DATETIME_MIN_VALID_RATIO


def detect_column_types(df: pd.DataFrame) -> dict[str, LogicalType]:
    """Classify each DataFrame column into a domain-agnostic logical type.

    Logical types are one of: `'numeric'`, `'categorical'`, `'datetime'`, `'boolean'`.
    String timestamps are tested safely without raising on mixed/dirty values and
    without mutating the input DataFrame.

    Args:
        df: Non-empty Pandas DataFrame to inspect.

    Returns:
        Dictionary mapping each column name to its inferred `LogicalType`.

    Raises:
        EmptyDatasetError: If `df` has zero rows or zero columns.
        DatasetValidationError: If `df` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for column type detection.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot detect column types on an empty dataset.")

    column_types: dict[str, LogicalType] = {}
    for col in df.columns:
        series = df[col]
        if _is_boolean_series(series):
            column_types[str(col)] = "boolean"
        elif _is_datetime_series(series):
            column_types[str(col)] = "datetime"
        elif pd.api.types.is_numeric_dtype(series.dtype):
            column_types[str(col)] = "numeric"
        else:
            column_types[str(col)] = "categorical"
    return column_types


def _safe_float(value: Any) -> float | None:
    """Convert numeric scalar to rounded float, returning None for NaN/Inf."""
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return round(numeric, 4) if math.isfinite(numeric) else None


def _collect_common_missing_warnings(
    col_name: str,
    missing_count: int,
    missing_pct: float,
    unique_count: int,
    non_null_count: int,
) -> list[str]:
    """Build standard data-quality warnings applicable across column types."""
    warnings: list[str] = []
    if non_null_count == 0:
        warnings.append(f"Column '{col_name}' has 100% missing values.")
        return warnings
    if missing_pct > HIGH_MISSING_PCT_THRESHOLD:
        warnings.append(
            f"Column '{col_name}' has high missingness ({missing_pct:.1f}%, {missing_count} rows)."
        )
    if unique_count <= 1:
        warnings.append(f"Column '{col_name}' is constant (only 1 unique non-null value).")
    return warnings


def _profile_numeric_column(series: pd.Series) -> tuple[dict[str, Any], list[str]]:
    """Compute numeric summary statistics and numeric-specific quality warnings."""
    numeric = pd.to_numeric(series, errors="coerce")
    has_inf = bool(np.isinf(numeric.dropna()).any())
    clean = numeric.replace([np.inf, -np.inf], np.nan).dropna()

    warnings: list[str] = []
    if has_inf:
        warnings.append(f"Column '{series.name}' contains infinite values.")

    if clean.empty:
        stats = {"min": None, "max": None, "mean": None, "median": None, "std": None, "skew": None}
        return stats, warnings

    skew_val = _safe_float(clean.skew()) if len(clean) >= 3 else None
    if skew_val is not None and abs(skew_val) > HIGH_SKEW_THRESHOLD:
        warnings.append(f"Column '{series.name}' is highly skewed (skew={skew_val:.2f}).")

    stats = {
        "min": _safe_float(clean.min()),
        "max": _safe_float(clean.max()),
        "mean": _safe_float(clean.mean()),
        "median": _safe_float(clean.median()),
        "std": _safe_float(clean.std()),
        "skew": skew_val,
    }
    return stats, warnings


def _profile_datetime_column(series: pd.Series) -> tuple[dict[str, Any], list[str]]:
    """Compute min/max ISO timestamps and parse warnings for datetime columns."""
    non_null = series.dropna()
    warnings: list[str] = []
    if non_null.empty:
        return {"min": None, "max": None}, warnings

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = non_null
    else:
        parsed = pd.to_datetime(non_null.astype(str).str.strip(), errors="coerce", format="mixed")

    unparseable = int(parsed.isna().sum())
    if unparseable > 0:
        warnings.append(
            f"Column '{series.name}' contains {unparseable} unparseable datetime value(s)."
        )

    valid = parsed.dropna()
    if valid.empty:
        return {"min": None, "max": None}, warnings

    return {"min": valid.min().isoformat(), "max": valid.max().isoformat()}, warnings


def _profile_categorical_column(
    series: pd.Series,
    row_count: int,
    logical_type: LogicalType,
    unique_count: int,
    non_null_count: int,
) -> tuple[dict[str, Any], list[str]]:
    """Compute top frequent values and cardinality warnings for categorical/boolean columns."""
    non_null = series.dropna()
    counts = non_null.astype(str).value_counts().head(5)
    top_values = [
        {
            "value": str(val),
            "count": int(cnt),
            "pct": round((int(cnt) / row_count) * 100.0, 2) if row_count > 0 else 0.0,
        }
        for val, cnt in counts.items()
    ]

    warnings: list[str] = []
    if logical_type == "categorical" and non_null_count > 0:
        is_high_card = unique_count > 50 or (
            non_null_count >= 20 and unique_count > 15 and (unique_count / non_null_count) > 0.8
        )
        if is_high_card:
            warnings.append(
                f"Column '{series.name}' has high cardinality ({unique_count} unique values)."
            )

    return {"top_values": top_values}, warnings


def _build_column_profile(
    series: pd.Series,
    logical_type: LogicalType,
    row_count: int,
) -> tuple[dict[str, Any], list[str]]:
    """Build the profile dictionary and warnings for a single column."""
    col_name = str(series.name)
    missing_count = int(series.isna().sum())
    missing_pct = round((missing_count / row_count) * 100.0, 2)
    non_null_count = row_count - missing_count
    unique_count = int(series.nunique(dropna=True))

    col_warnings = _collect_common_missing_warnings(
        col_name, missing_count, missing_pct, unique_count, non_null_count
    )

    if logical_type == "numeric":
        extra_stats, type_warnings = _profile_numeric_column(series)
    elif logical_type == "datetime":
        extra_stats, type_warnings = _profile_datetime_column(series)
    else:
        extra_stats, type_warnings = _profile_categorical_column(
            series, row_count, logical_type, unique_count, non_null_count
        )

    col_warnings.extend(type_warnings)
    profile = {
        "logical_type": logical_type,
        "dtype": str(series.dtype),
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "unique_count": unique_count,
        **extra_stats,
        "warnings": col_warnings,
    }
    return profile, col_warnings


def profile_dataset(
    df: pd.DataFrame,
    column_types: dict[str, LogicalType],
) -> dict[str, Any]:
    """Generate dataset-level metrics, column-level profiles, and data-quality warnings.

    Args:
        df: Non-empty Pandas DataFrame to profile.
        column_types: Mapping of column names to logical types from `detect_column_types`.

    Returns:
        Dictionary containing `dataset_stats`, `columns`, and `warnings`.

    Raises:
        EmptyDatasetError: If `df` has zero rows or zero columns.
        DatasetValidationError: If `column_types` is missing entries for `df` columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for profiling.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot profile an empty dataset.")

    missing_schema_cols = [str(c) for c in df.columns if str(c) not in column_types]
    if missing_schema_cols:
        raise DatasetValidationError(
            f"column_types is missing definitions for columns: {missing_schema_cols}."
        )

    row_count = int(len(df))
    col_count = int(df.shape[1])
    duplicate_count = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())
    total_cells = row_count * col_count

    dataset_warnings: list[str] = []
    if duplicate_count > 0:
        dataset_warnings.append(f"Dataset contains {duplicate_count} duplicate row(s).")

    columns_profile: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        col_name = str(col)
        col_profile, col_warnings = _build_column_profile(
            df[col], column_types[col_name], row_count
        )
        columns_profile[col_name] = col_profile
        dataset_warnings.extend(col_warnings)

    return {
        "dataset_stats": {
            "row_count": row_count,
            "column_count": col_count,
            "duplicate_row_count": duplicate_count,
            "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2),
            "total_missing_cells": total_missing,
            "total_missing_pct": round((total_missing / total_cells) * 100.0, 2)
            if total_cells > 0
            else 0.0,
        },
        "columns": columns_profile,
        "warnings": dataset_warnings,
    }
