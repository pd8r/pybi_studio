"""Shared Pydantic v2 schemas and data contracts for PyBI Studio.

These models define the typed communication boundary between `core/` and `ui/`,
ensuring serializability for report configurations and strict validation for
data cleaning, BI visualizations, filtering, and machine learning workflows.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LogicalType = Literal["numeric", "categorical", "datetime", "boolean"]
CleaningOperation = Literal[
    "drop_duplicates",
    "drop_missing_rows",
    "impute_mean",
    "impute_median",
    "impute_mode",
    "impute_constant",
    "cast_numeric",
    "cast_categorical",
    "cast_datetime",
]
FilterOperator = Literal[
    "range",
    "numeric_range",
    "date_range",
    "in",
    "not_in",
    "equals",
    "not_equals",
    "contains",
    "is_true",
    "is_false",
]
AggregationType = Literal[
    "none",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "count",
    "nunique",
]
KPIAggregationType = Literal[
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "count",
    "nunique",
]
ChartType = Literal[
    "bar",
    "line",
    "scatter",
    "histogram",
    "box",
    "pie",
    "heatmap",
    "area",
]
MLTaskType = Literal["regression", "classification"]
SplitStrategy = Literal["random", "chronological"]


def _generate_id() -> str:
    """Generate a short unique identifier for spec objects."""
    return uuid4().hex[:8]


class CleaningStep(BaseModel):
    """Specification for a single non-destructive data cleaning operation.

    Attributes:
        step_id: Unique identifier for the cleaning step.
        operation: Supported transformation operation name.
        columns: Target column names to which the operation applies.
        params: Operation-specific parameters (e.g., imputation strategy or target dtype).
        enabled: Whether this step is active in the cleaning pipeline.
    """

    step_id: str = Field(default_factory=_generate_id)
    operation: CleaningOperation
    columns: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class FilterSpec(BaseModel):
    """Dynamic filter specification bound to a column's logical type.

    Attributes:
        column: Column name to filter on.
        logical_type: Detected logical type of the column.
        operator: Filtering operator to apply.
        values: Selected discrete values for set-based operators (`in`, `not_in`).
        min_value: Lower bound (inclusive) for `range` filtering.
        max_value: Upper bound (inclusive) for `range` filtering.
        value: Scalar value for `equals`, `not_equals`, or `contains` filtering.
    """

    column: str = Field(min_length=1)
    logical_type: LogicalType
    operator: FilterOperator = "in"
    values: list[Any] | None = None
    min_value: Any | None = None
    max_value: Any | None = None
    value: Any | None = None

    @model_validator(mode="after")
    def validate_filter_payload(self) -> FilterSpec:
        """Ensure filter bounds/values are consistent with the chosen operator."""
        if (
            self.operator in {"range", "numeric_range", "date_range"}
            and self.min_value is None
            and self.max_value is None
        ):
            raise ValueError("Range filter requires at least one of 'min_value' or 'max_value'.")
        if self.operator in {"in", "not_in"} and self.values is None:
            raise ValueError(f"Operator '{self.operator}' requires 'values' to be provided.")
        return self


class KPISpec(BaseModel):
    """Configuration for a single KPI metric card in the BI dashboard.

    Attributes:
        kpi_id: Unique identifier for the KPI card.
        title: Display title shown on the KPI card.
        column: Target column name to aggregate (optional for row-count KPIs if omitted).
        aggregation: Aggregation function applied to the column.
        format_str: Python format specification for numeric output.
        prefix: Optional string prefix (e.g., currency symbol).
        suffix: Optional string suffix (e.g., unit label).
    """

    kpi_id: str = Field(default_factory=_generate_id)
    title: str = Field(min_length=1)
    column: str = Field(min_length=1)
    aggregation: KPIAggregationType
    format_str: str = ",.2f"
    prefix: str = ""
    suffix: str = ""


class ChartSpec(BaseModel):
    """Configuration for an interactive Plotly visualization.

    Attributes:
        chart_id: Unique identifier for the chart.
        title: Chart title displayed above the figure.
        chart_type: Visualization family.
        x_col: Column mapped to the X-axis (or categories for pie charts).
        y_col: Column mapped to the Y-axis (or values for pie charts).
        color_col: Optional grouping/hue column.
        aggregation: Aggregation applied when grouping `y_col` by `x_col`.
        top_n: Optional limit on top categories displayed.
        nbins: Optional bin count for histograms.
        sort_by: Optional column or axis key used to sort results.
        ascending: Sort direction when `sort_by` is specified.
        col_span: Grid column span in the 2-column dashboard canvas (`1` = Half, `2` = Full).
        height: Rendered chart height in pixels (`260` to `640`, default `360`).
    """

    chart_id: str = Field(default_factory=_generate_id)
    title: str = Field(min_length=1)
    chart_type: ChartType
    x_col: str | None = None
    y_col: str | None = None
    color_col: str | None = None
    aggregation: AggregationType = "none"
    top_n: int | None = Field(default=None, ge=1)
    nbins: int | None = Field(default=None, ge=1, le=200)
    sort_by: str | None = None
    ascending: bool = True
    col_span: Literal[1, 2] = 1
    height: int = Field(default=360, ge=260, le=640)


class MLConfig(BaseModel):
    """Validated configuration for leak-free machine learning training and evaluation.

    Attributes:
        task_type: Supervised learning task ('regression' or 'classification').
        target_col: Target variable column name.
        feature_cols: Non-empty list of predictor column names (must exclude `target_col`).
        model_name: Estimator identifier supported by the ML engine.
        split_strategy: Train/test splitting method ('random' or 'chronological').
        datetime_col: Timestamp column required when `split_strategy == 'chronological'`.
        test_size: Fraction of rows reserved for the held-out test set.
        random_state: Seed for reproducible random splitting and estimators.
        positive_class: Optional positive label for binary classification metrics.
        numeric_imputation: Strategy for imputing missing numeric features inside Pipeline.
        categorical_imputation: Strategy for imputing missing categorical features inside Pipeline.
        scale_numeric: Whether to apply StandardScaler to numeric features inside Pipeline.
        enable_tuning: Whether to run leak-free CV hyperparameter tuning on X_train.
        cv_folds: Number of cross-validation splits used when `enable_tuning` is True.
        hyperparams: Optional estimator hyperparameters.
    """

    task_type: MLTaskType
    target_col: str = Field(min_length=1)
    feature_cols: list[str] = Field(min_length=1)
    model_name: str = Field(min_length=1)
    split_strategy: SplitStrategy = "random"
    datetime_col: str | None = None
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = Field(default=42, ge=0)
    positive_class: Any | None = None
    numeric_imputation: Literal["mean", "median", "most_frequent"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "most_frequent"
    scale_numeric: bool = True
    enable_tuning: bool = False
    cv_folds: int = Field(default=3, ge=2, le=10)
    hyperparams: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def normalize_random_seed_alias(cls, data: Any) -> Any:
        """Accept 'random_seed' as an alias for 'random_state'."""
        if isinstance(data, dict) and "random_seed" in data and "random_state" not in data:
            copied = dict(data)
            copied["random_state"] = copied.pop("random_seed")
            return copied
        return data

    @property
    def random_seed(self) -> int:
        """Alias returning `random_state` for caller convenience."""
        return self.random_state

    @field_validator("feature_cols")
    @classmethod
    def validate_unique_features(cls, value: list[str]) -> list[str]:
        """Reject duplicate or blank feature column names."""
        cleaned = [col.strip() for col in value if col and col.strip()]
        if len(cleaned) != len(value):
            raise ValueError("feature_cols must not contain empty column names.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("feature_cols must not contain duplicate column names.")
        return cleaned

    @model_validator(mode="after")
    def validate_ml_integrity(self) -> MLConfig:
        """Enforce target exclusion from features and chronological split requirements."""
        if self.target_col in self.feature_cols:
            raise ValueError(
                f"Data leakage prevented: target_col '{self.target_col}' cannot appear in feature_cols."
            )
        if self.split_strategy == "chronological" and (
            not self.datetime_col or not self.datetime_col.strip()
        ):
            raise ValueError(
                "datetime_col must be specified when split_strategy is 'chronological'."
            )
        return self


class ReportConfig(BaseModel):
    """Serializable report configuration for saving and reloading BI/ML workflows.

    Attributes:
        version: Schema version for forward compatibility.
        report_name: Human-readable name for the saved report.
        dataset_name: Original dataset filename for reference.
        metadata: Optional report metadata (e.g., author, description, created_at).
        required_columns: Explicit list of expected dataset columns.
        expected_columns: Mapping of expected column names to their logical types.
        cleaning_steps: Ordered data cleaning steps.
        filters: Active BI dashboard filters.
        kpis: Configured KPI metric cards.
        charts: Configured Plotly charts.
        ml_config: Optional saved ML configuration.
    """

    model_config = ConfigDict(extra="forbid")

    version: str = "1.0"
    report_name: str = Field(default="PyBI Studio Report", min_length=1)
    dataset_name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    required_columns: list[str] = Field(default_factory=list)
    expected_columns: dict[str, LogicalType] = Field(default_factory=dict)
    cleaning_steps: list[CleaningStep] = Field(default_factory=list)
    filters: list[FilterSpec] = Field(default_factory=list)
    kpis: list[KPISpec] = Field(default_factory=list)
    charts: list[ChartSpec] = Field(default_factory=list)
    ml_config: MLConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_title_alias(cls, data: Any) -> Any:
        """Accept 'title' as an alias for 'report_name' when loading external JSON."""
        if isinstance(data, dict) and "title" in data and "report_name" not in data:
            copied = dict(data)
            copied["report_name"] = copied.pop("title")
            return copied
        return data

    @property
    def title(self) -> str:
        """Alias returning `report_name` for caller convenience."""
        return self.report_name

    def get_referenced_columns(self) -> set[str]:
        """Collect every column name referenced across cleaning, filters, KPIs, charts, and ML.

        Returns:
            Set of all unique column names required to execute this report config.
        """
        cols: set[str] = set(self.required_columns)
        cols.update(self.expected_columns.keys())
        for step in self.cleaning_steps:
            cols.update(step.columns)
        for flt in self.filters:
            cols.add(flt.column)
        for kpi in self.kpis:
            cols.add(kpi.column)
        for chart in self.charts:
            for candidate in (chart.x_col, chart.y_col, chart.color_col):
                if candidate:
                    cols.add(candidate)
        if self.ml_config is not None:
            cols.add(self.ml_config.target_col)
            cols.update(self.ml_config.feature_cols)
            if self.ml_config.datetime_col:
                cols.add(self.ml_config.datetime_col)
        return cols


class SessionStateContract(BaseModel):
    """Typed contract representing the shared application state across UI pages.

    Attributes:
        dataset_name: Name of the currently loaded dataset file.
        raw_df: Original untouched DataFrame as ingested from disk/upload.
        cleaned_df: DataFrame produced after applying `cleaning_steps`.
        filtered_df: DataFrame produced after applying active `filters`.
        column_types: Mapping of column names to detected logical types.
        dataset_profile: Dataset and column profiling metrics and quality warnings.
        cleaning_steps: Active list of non-destructive cleaning steps.
        filters: Active list of BI filters.
        kpis: Active list of BI KPI specs.
        charts: Active list of BI chart specs.
        ml_config: Active ML configuration.
        ml_results: Held-out evaluation metrics, predictions, and model artifacts.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_name: str | None = None
    raw_df: pd.DataFrame | None = None
    cleaned_df: pd.DataFrame | None = None
    filtered_df: pd.DataFrame | None = None
    column_types: dict[str, LogicalType] = Field(default_factory=dict)
    dataset_profile: dict[str, Any] | None = None
    cleaning_steps: list[CleaningStep] = Field(default_factory=list)
    filters: list[FilterSpec] = Field(default_factory=list)
    kpis: list[KPISpec] = Field(default_factory=list)
    charts: list[ChartSpec] = Field(default_factory=list)
    ml_config: MLConfig | None = None
    ml_results: dict[str, Any] | None = None
