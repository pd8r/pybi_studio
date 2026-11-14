"""Pure Python JSON report persistence, compatibility validator, and CSV export engine.

Handles deterministic ReportConfig serialization/deserialization without embedded
row data, cross-dataset schema validation with partial recovery, and UTF-8 CSV export.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from pydantic import ValidationError

from core.contracts import ChartSpec, CleaningStep, FilterSpec, KPISpec, ReportConfig
from core.exceptions import (
    DatasetValidationError,
    EmptyDatasetError,
    SchemaMismatchError,
)

NUMERIC_KPI_AGGS: set[str] = {"sum", "mean", "median", "min", "max", "std"}
NUMERIC_CLEANING_OPS: set[str] = {"impute_mean", "impute_median"}


def serialize_report_config(report: ReportConfig) -> str:
    """Serialize a `ReportConfig` into pretty-printed, deterministic JSON.

    The output contains only declarative configuration (metadata, expected column
    types, cleaning steps, filters, KPIs, charts, and ML settings) with zero row data.

    Args:
        report: Validated `ReportConfig` instance to serialize.

    Returns:
        Pretty-printed, key-sorted UTF-8 JSON string.

    Raises:
        DatasetValidationError: If `report` is not a valid `ReportConfig`.
    """
    if not isinstance(report, ReportConfig):
        raise DatasetValidationError("Expected a ReportConfig instance for JSON serialization.")

    payload = report.model_dump(mode="json")
    if isinstance(payload.get("expected_columns"), dict):
        payload["expected_columns"] = dict(sorted(payload["expected_columns"].items()))
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def deserialize_report_config(json_payload: str | bytes) -> ReportConfig:
    """Parse and validate a JSON payload into a `ReportConfig`.

    Args:
        json_payload: Raw JSON string or UTF-8 bytes.

    Returns:
        Validated `ReportConfig` instance.

    Raises:
        DatasetValidationError: If the payload is malformed JSON, not a JSON object,
            missing required schema keys, or fails Pydantic validation.
    """
    if isinstance(json_payload, bytes):
        try:
            text = json_payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DatasetValidationError(
                "Report configuration file is not valid UTF-8.", str(exc)
            ) from exc
    elif isinstance(json_payload, str):
        text = json_payload
    else:
        raise DatasetValidationError("Report payload must be a JSON string or UTF-8 bytes.")

    if not text.strip():
        raise DatasetValidationError("Report configuration JSON is empty.")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Malformed JSON in report configuration: {exc.msg}.") from exc

    if not isinstance(parsed, dict):
        raise DatasetValidationError("Report configuration JSON must be an object at the root.")

    required_keys = {"version"}
    has_title = "report_name" in parsed or "title" in parsed
    if not required_keys.issubset(parsed.keys()) or not has_title:
        raise DatasetValidationError(
            "Report configuration JSON is missing required schema fields ('version' and 'report_name')."
        )

    try:
        return ReportConfig.model_validate(parsed)
    except ValidationError as exc:
        raise DatasetValidationError(
            "Report configuration failed schema validation.", str(exc)
        ) from exc


def _record_missing(
    col: str,
    context: str,
    missing_set: set[str],
    warnings: list[str],
) -> None:
    """Record a missing column and append a diagnostic warning."""
    missing_set.add(col)
    warnings.append(f"{context}: column '{col}' is missing from the active dataset.")


def _record_mismatch(
    col: str,
    expected: str,
    actual: str,
    source: str,
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> None:
    """Record a column logical-type conflict and append a diagnostic warning."""
    mismatches.append(
        {"column": col, "expected": expected, "actual": actual, "source": source}
    )
    warnings.append(
        f"{source}: column '{col}' is '{actual}', expected '{expected}'."
    )


def _validate_expected_columns(
    report: ReportConfig,
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> None:
    """Validate explicit `required_columns` and `expected_columns` mappings."""
    for col in report.required_columns:
        if col not in df_cols:
            _record_missing(col, "Report requirement", missing_set, warnings)

    for col, expected_type in report.expected_columns.items():
        if col not in df_cols:
            _record_missing(col, "Expected schema", missing_set, warnings)
            continue
        actual_type = column_types.get(col, "unknown")
        if actual_type != expected_type:
            _record_mismatch(
                col, expected_type, actual_type, "expected_columns", mismatches, warnings
            )


def _validate_cleaning_steps(
    steps: list[CleaningStep],
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> list[CleaningStep]:
    """Validate cleaning steps and return the recoverable subset."""
    valid_steps: list[CleaningStep] = []
    for step in steps:
        missing = [c for c in step.columns if c not in df_cols]
        if missing:
            for col in missing:
                _record_missing(col, f"Cleaning step '{step.operation}'", missing_set, warnings)
            continue

        if step.operation in NUMERIC_CLEANING_OPS:
            bad = [c for c in step.columns if column_types.get(c) != "numeric"]
            if bad:
                for col in bad:
                    _record_mismatch(
                        col,
                        "numeric",
                        column_types.get(col, "unknown"),
                        f"cleaning:{step.operation}",
                        mismatches,
                        warnings,
                    )
                continue
        valid_steps.append(step)
    return valid_steps


def _validate_filters(
    filters: list[FilterSpec],
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> list[FilterSpec]:
    """Validate filters and return the recoverable subset."""
    valid_filters: list[FilterSpec] = []
    for flt in filters:
        if flt.column not in df_cols:
            _record_missing(flt.column, "Filter", missing_set, warnings)
            continue
        actual_type = column_types.get(flt.column, "unknown")
        if actual_type != flt.logical_type:
            _record_mismatch(
                flt.column,
                flt.logical_type,
                actual_type,
                f"filter:{flt.column}",
                mismatches,
                warnings,
            )
            continue
        valid_filters.append(flt)
    return valid_filters


def _validate_kpis(
    kpis: list[KPISpec],
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> list[KPISpec]:
    """Validate KPI specs and return the recoverable subset."""
    valid_kpis: list[KPISpec] = []
    for kpi in kpis:
        if kpi.column not in df_cols:
            _record_missing(kpi.column, f"Skipped KPI '{kpi.title}'", missing_set, warnings)
            continue
        actual_type = column_types.get(kpi.column, "unknown")
        if kpi.aggregation in NUMERIC_KPI_AGGS and actual_type != "numeric":
            _record_mismatch(
                kpi.column,
                "numeric",
                actual_type,
                f"kpi:{kpi.title}",
                mismatches,
                warnings,
            )
            continue
        valid_kpis.append(kpi)
    return valid_kpis


def _check_chart_type_compatibility(
    chart: ChartSpec,
    column_types: dict[str, str],
) -> tuple[str, str, str] | None:
    """Return `(col, expected, actual)` for the first type conflict in `chart`, or None."""
    ctype = chart.chart_type
    if ctype == "bar":
        if chart.aggregation != "count" and chart.aggregation != "nunique" and chart.y_col:
            actual = column_types.get(chart.y_col, "unknown")
            if actual != "numeric":
                return chart.y_col, "numeric", actual
    elif ctype in ("line", "area"):
        if chart.aggregation not in ("count", "nunique") and chart.y_col:
            actual = column_types.get(chart.y_col, "unknown")
            if actual != "numeric":
                return chart.y_col, "numeric", actual
    elif ctype == "pie":
        if chart.x_col and column_types.get(chart.x_col) == "datetime":
            return chart.x_col, "categorical/boolean", "datetime"
        if chart.y_col and chart.aggregation not in ("count", "nunique"):
            actual = column_types.get(chart.y_col, "unknown")
            if actual != "numeric":
                return chart.y_col, "numeric", actual
    elif ctype == "scatter":
        if chart.x_col and column_types.get(chart.x_col) not in ("numeric", "datetime"):
            return chart.x_col, "numeric/datetime", column_types.get(chart.x_col, "unknown")
        if chart.y_col and column_types.get(chart.y_col) != "numeric":
            return chart.y_col, "numeric", column_types.get(chart.y_col, "unknown")
    elif ctype == "histogram":
        if chart.x_col and column_types.get(chart.x_col) not in ("numeric", "datetime"):
            return chart.x_col, "numeric/datetime", column_types.get(chart.x_col, "unknown")
    elif ctype == "box":
        num_col = chart.y_col or chart.x_col
        if num_col and column_types.get(num_col) != "numeric":
            return num_col, "numeric", column_types.get(num_col, "unknown")
    return None


def _validate_charts(
    charts: list[ChartSpec],
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> list[ChartSpec]:
    """Validate chart specs and return the recoverable subset."""
    valid_charts: list[ChartSpec] = []
    numeric_count = sum(1 for col in df_cols if column_types.get(col) == "numeric")

    for chart in charts:
        refs = [c for c in (chart.x_col, chart.y_col, chart.color_col) if c]
        missing = [c for c in refs if c not in df_cols]
        if missing:
            for col in missing:
                _record_missing(col, f"Skipped chart '{chart.title}'", missing_set, warnings)
            continue

        if chart.chart_type == "heatmap" and not (chart.x_col and chart.y_col) and numeric_count < 2:
            warnings.append(
                f"Skipped chart '{chart.title}': correlation heatmap requires at least 2 numeric columns."
            )
            continue

        conflict = _check_chart_type_compatibility(chart, column_types)
        if conflict is not None:
            col, expected, actual = conflict
            _record_mismatch(col, expected, actual, f"chart:{chart.title}", mismatches, warnings)
            continue

        valid_charts.append(chart)
    return valid_charts


def _validate_ml_config(
    report: ReportConfig,
    df_cols: set[str],
    column_types: dict[str, str],
    missing_set: set[str],
    mismatches: list[dict[str, str]],
    warnings: list[str],
) -> None:
    """Validate optional MLConfig column references against active dataset."""
    ml = report.ml_config
    if ml is None:
        return

    for col in [ml.target_col, *ml.feature_cols]:
        if col not in df_cols:
            _record_missing(col, "ML configuration", missing_set, warnings)

    if ml.datetime_col:
        if ml.datetime_col not in df_cols:
            _record_missing(ml.datetime_col, "ML chronological split", missing_set, warnings)
        elif column_types.get(ml.datetime_col) != "datetime":
            _record_mismatch(
                ml.datetime_col,
                "datetime",
                column_types.get(ml.datetime_col, "unknown"),
                "ml_config:datetime_col",
                mismatches,
                warnings,
            )


def validate_report_compatibility(
    report: ReportConfig,
    df: pd.DataFrame,
    column_types: dict[str, str],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Check a saved `ReportConfig` against an active dataset and return recovery metadata.

    Args:
        report: Loaded `ReportConfig` specification.
        df: Active Pandas DataFrame.
        column_types: Detected logical types mapping for `df`.
        strict: If True, raise `SchemaMismatchError` when incompatibility is detected.

    Returns:
        Structured dictionary containing `is_compatible`, `missing_columns`,
        `type_mismatches`, `valid_cleaning_steps`, `valid_filters`, `valid_kpis`,
        `valid_charts`, and human-readable `warnings`.

    Raises:
        DatasetValidationError: If `report` or `df` is invalid.
        EmptyDatasetError: If `df` has zero columns.
        SchemaMismatchError: If `strict=True` and incompatibilities are found.
    """
    if not isinstance(report, ReportConfig):
        raise DatasetValidationError("Expected a ReportConfig instance.")
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame.")
    if df.shape[1] == 0:
        raise EmptyDatasetError("Cannot validate report compatibility against a zero-column DataFrame.")

    df_cols = {str(c) for c in df.columns}
    missing_set: set[str] = set()
    mismatches: list[dict[str, str]] = []
    warnings: list[str] = []

    _validate_expected_columns(report, df_cols, column_types, missing_set, mismatches, warnings)
    valid_cleaning = _validate_cleaning_steps(
        report.cleaning_steps, df_cols, column_types, missing_set, mismatches, warnings
    )
    valid_filters = _validate_filters(
        report.filters, df_cols, column_types, missing_set, mismatches, warnings
    )
    valid_kpis = _validate_kpis(
        report.kpis, df_cols, column_types, missing_set, mismatches, warnings
    )
    valid_charts = _validate_charts(
        report.charts, df_cols, column_types, missing_set, mismatches, warnings
    )
    _validate_ml_config(report, df_cols, column_types, missing_set, mismatches, warnings)

    missing_columns = sorted(missing_set)
    is_compatible = not missing_columns and not mismatches and not warnings
    result = {
        "is_compatible": is_compatible,
        "missing_columns": missing_columns,
        "type_mismatches": mismatches,
        "valid_cleaning_steps": valid_cleaning,
        "valid_filters": valid_filters,
        "valid_kpis": valid_kpis,
        "valid_charts": valid_charts,
        "warnings": warnings,
    }
    if strict and not is_compatible:
        raise SchemaMismatchError(
            "Saved report is incompatible with the active dataset.",
            "; ".join(warnings),
        )
    return result


def export_dataframe_csv(df: pd.DataFrame) -> bytes:
    """Export a DataFrame (cleaned, filtered, or ML predictions) to UTF-8 CSV bytes.

    Args:
        df: Source DataFrame (never mutated).

    Returns:
        UTF-8 encoded CSV byte payload ready for file download or disk write.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        EmptyDatasetError: If `df` has zero columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for CSV export.")
    if df.shape[1] == 0:
        raise EmptyDatasetError("Cannot export a DataFrame with zero columns.")

    return df.copy().to_csv(index=False, lineterminator="\n").encode("utf-8")
