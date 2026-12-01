"""Pure Python one-click auto-dashboard and smart narrative generator for PyBI Studio.

Dynamically inspects any dataset's logical types, variance, cardinality, missingness,
and correlations without hardcoding domain column names or mutating inputs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from core.contracts import ChartSpec, KPISpec
from core.exceptions import DatasetValidationError, EmptyDatasetError, PyBIError
from core.viz_engine import build_chart, compute_kpi

ID_CARDINALITY_RATIO_LIMIT: float = 0.85
MIN_SCATTER_CORRELATION: float = 0.25
HIGH_SKEW_NARRATIVE_THRESHOLD: float = 0.75


def _humanize_col(col_name: str) -> str:
    """Convert snake_case or delimited column names into readable display labels."""
    return col_name.replace("_", " ").replace("-", " ").strip().title()


def _is_sequential_id(series: pd.Series) -> bool:
    """Detect integer columns that behave like monotonic 1-step row IDs."""
    if not pd.api.types.is_integer_dtype(series.dtype):
        return False
    clean = series.dropna()
    if len(clean) < 5 or clean.nunique() != len(clean):
        return False
    diffs = clean.sort_values().diff().dropna()
    return diffs.nunique() == 1 and float(diffs.iloc[0]) == 1.0


def _rank_numeric_columns(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
    """Rank non-constant numeric columns by usability and variance."""
    candidates: list[tuple[int, float, float, str]] = []
    n_rows = len(df)
    for col in df.columns:
        col_name = str(col)
        if column_types.get(col_name) != "numeric":
            continue
        series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 2 or series.nunique() <= 1:
            continue
        var_val = float(series.var())
        if not math.isfinite(var_val) or var_val <= 0.0:
            continue
        completeness = len(series) / n_rows if n_rows > 0 else 0.0
        is_id_penalty = 1 if _is_sequential_id(df[col]) else 0
        candidates.append((is_id_penalty, -completeness, -var_val, col_name))

    candidates.sort()
    return [item[3] for item in candidates]


def _rank_categorical_columns(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
    """Rank clean, low-cardinality categorical/boolean columns excluding ID-like fields."""
    candidates: list[tuple[int, float, int, str]] = []
    n_rows = len(df)
    if n_rows == 0:
        return []

    for col in df.columns:
        col_name = str(col)
        if column_types.get(col_name) not in ("categorical", "boolean"):
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        nunique = int(non_null.nunique())
        if nunique < 2 or (nunique / n_rows) > ID_CARDINALITY_RATIO_LIMIT:
            continue
        missing_pct = float(df[col].isna().mean())
        preferred_band = 0 if 2 <= nunique <= 12 else 1
        candidates.append((preferred_band, missing_pct, abs(nunique - 5), col_name))

    candidates.sort()
    return [item[3] for item in candidates]


def _rank_datetime_columns(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
    """Return datetime columns containing at least 2 distinct parseable timestamps."""
    valid: list[str] = []
    for col in df.columns:
        col_name = str(col)
        if column_types.get(col_name) != "datetime":
            continue
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series.dtype):
            parsed = series.dropna()
        else:
            parsed = pd.to_datetime(
                series.where(series.isna(), series.astype("string").str.strip()),
                errors="coerce",
                format="mixed",
            ).dropna()
        if parsed.nunique() >= 2:
            valid.append(col_name)
    return valid


def _find_strongest_correlation(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> tuple[str, str, float] | None:
    """Find the pair of distinct numeric columns with the highest absolute Pearson r."""
    if len(numeric_cols) < 2:
        return None
    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    corr = num_df.corr(numeric_only=True)
    best: tuple[str, str, float] | None = None

    for i, col_a in enumerate(numeric_cols):
        for col_b in numeric_cols[i + 1 :]:
            val = corr.loc[col_a, col_b]
            if pd.isna(val) or not math.isfinite(float(val)):
                continue
            r = float(val)
            if best is None or abs(r) > abs(best[2]):
                best = (col_a, col_b, r)
    return best


def _prefer_sum_over_mean(series: pd.Series) -> bool:
    """Heuristic deciding whether sum is more executive-friendly than mean."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return False
    return float(clean.min()) >= 0.0 and float(clean.max()) > 100.0


def _build_auto_kpis(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[KPISpec]:
    """Generate and validate up to 3 high-value KPISpec objects."""
    candidates: list[KPISpec] = []
    most_complete_col = str(df.notna().sum().idxmax())
    candidates.append(
        KPISpec(
            title="Total Records",
            column=most_complete_col,
            aggregation="count",
            format_str=",d",
        )
    )

    if numeric_cols:
        primary_num = numeric_cols[0]
        use_sum = _prefer_sum_over_mean(df[primary_num])
        candidates.append(
            KPISpec(
                title=f"{'Total' if use_sum else 'Average'} {_humanize_col(primary_num)}",
                column=primary_num,
                aggregation="sum" if use_sum else "mean",
                format_str=",.2f",
            )
        )
        if len(numeric_cols) >= 2:
            sec_num = numeric_cols[1]
            sec_agg = "mean" if use_sum else "max"
            candidates.append(
                KPISpec(
                    title=f"{'Average' if sec_agg == 'mean' else 'Peak'} {_humanize_col(sec_num)}",
                    column=sec_num,
                    aggregation=sec_agg,  # type: ignore[arg-type]
                    format_str=",.2f",
                )
            )
    else:
        for cat_col in categorical_cols[:2]:
            candidates.append(
                KPISpec(
                    title=f"Unique {_humanize_col(cat_col)}",
                    column=cat_col,
                    aggregation="nunique",
                    format_str=",d",
                )
            )

    valid_kpis: list[KPISpec] = []
    for spec in candidates:
        try:
            compute_kpi(df, spec)
            valid_kpis.append(spec)
        except PyBIError:
            continue
        if len(valid_kpis) >= 3:
            break
    return valid_kpis


def _build_auto_charts(
    df: pd.DataFrame,
    column_types: dict[str, str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> list[ChartSpec]:
    """Generate up to 4 complementary ChartSpecs validated against `build_chart`."""
    candidates: list[ChartSpec] = []
    primary_num = numeric_cols[0] if numeric_cols else None
    primary_cat = categorical_cols[0] if categorical_cols else None
    strongest_corr = _find_strongest_correlation(df, numeric_cols)

    # 1. Time-series line trend
    if datetime_cols and primary_num:
        dt_col = datetime_cols[0]
        line_agg = "sum" if _prefer_sum_over_mean(df[primary_num]) else "mean"
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(primary_num)} Trend Over Time",
                chart_type="line",
                x_col=dt_col,
                y_col=primary_num,
                aggregation=line_agg,  # type: ignore[arg-type]
            )
        )

    # 2. Categorical bar breakdown
    if primary_cat and primary_num:
        bar_agg = "sum" if _prefer_sum_over_mean(df[primary_num]) else "mean"
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(primary_num)} by {_humanize_col(primary_cat)}",
                chart_type="bar",
                x_col=primary_cat,
                y_col=primary_num,
                aggregation=bar_agg,  # type: ignore[arg-type]
                top_n=12,
                sort_by=primary_num,
                ascending=False,
            )
        )
    elif primary_cat:
        candidates.append(
            ChartSpec(
                title=f"Record Count by {_humanize_col(primary_cat)}",
                chart_type="bar",
                x_col=primary_cat,
                aggregation="count",
                top_n=12,
            )
        )

    # 3. Correlated scatter plot
    if strongest_corr is not None and abs(strongest_corr[2]) >= MIN_SCATTER_CORRELATION:
        col_a, col_b, r_val = strongest_corr
        hue = primary_cat if primary_cat and int(df[primary_cat].nunique(dropna=True)) <= 6 else None
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(col_a)} vs {_humanize_col(col_b)} (r = {r_val:+.2f})",
                chart_type="scatter",
                x_col=col_a,
                y_col=col_b,
                color_col=hue,
                aggregation="none",
            )
        )

    # 4. Distribution or correlation heatmap
    if len(numeric_cols) >= 3:
        candidates.append(
            ChartSpec(
                title="Numeric Correlation Matrix",
                chart_type="heatmap",
            )
        )
    if primary_num:
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(primary_num)} Distribution",
                chart_type="histogram",
                x_col=primary_num,
                nbins=20,
            )
        )
    if primary_cat and primary_num:
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(primary_num)} Spread by {_humanize_col(primary_cat)}",
                chart_type="box",
                x_col=primary_cat,
                y_col=primary_num,
            )
        )
    if len(categorical_cols) >= 2 and not numeric_cols:
        sec_cat = categorical_cols[1]
        candidates.append(
            ChartSpec(
                title=f"Share by {_humanize_col(sec_cat)}",
                chart_type="pie",
                x_col=sec_cat,
                aggregation="count",
            )
        )
        candidates.append(
            ChartSpec(
                title=f"{_humanize_col(primary_cat)} vs {_humanize_col(sec_cat)} Matrix",
                chart_type="heatmap",
                x_col=primary_cat,
                y_col=sec_cat,
            )
        )
    elif primary_cat and not numeric_cols:
        candidates.append(
            ChartSpec(
                title=f"Share by {_humanize_col(primary_cat)}",
                chart_type="pie",
                x_col=primary_cat,
                aggregation="count",
            )
        )

    valid_charts: list[ChartSpec] = []
    for spec in candidates:
        try:
            build_chart(df, spec, column_types)
            valid_charts.append(spec)
        except PyBIError:
            continue
        if len(valid_charts) >= 4:
            break
    return valid_charts


def generate_smart_narrative(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> list[str]:
    """Generate 3 to 5 deterministic, domain-agnostic executive insights for `df`.

    Handles empty, small, sparse, or all-categorical DataFrames gracefully without raising.

    Args:
        df: Source Pandas DataFrame (never mutated).
        column_types: Mapping of column names to logical types.

    Returns:
        List of concise human-readable insight bullet strings.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for narrative generation.")
    if df.empty or df.shape[1] == 0:
        return [
            "The active view contains 0 matching records; adjust or reset filters to generate insights."
        ]

    working = df.copy()
    row_count = int(len(working))
    col_count = int(working.shape[1])
    total_cells = row_count * col_count
    missing_cells = int(working.isna().sum().sum())
    completeness_pct = ((total_cells - missing_cells) / total_cells) * 100.0 if total_cells > 0 else 0.0
    dup_count = int(working.duplicated().sum())

    bullets: list[str] = [
        f"Dataset covers {row_count:,} records across {col_count} columns "
        f"({completeness_pct:.1f}% cell completeness; {dup_count:,} duplicate row(s))."
    ]

    numeric_cols = _rank_numeric_columns(working, column_types)
    categorical_cols = _rank_categorical_columns(working, column_types)
    datetime_cols = _rank_datetime_columns(working, column_types)

    # Dominant category insight
    if categorical_cols and numeric_cols:
        cat_col, num_col = categorical_cols[0], numeric_cols[0]
        grouped_df = working[[cat_col, num_col]].copy()
        grouped_df[num_col] = pd.to_numeric(grouped_df[num_col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        grouped_df = grouped_df.dropna()
        if not grouped_df.empty:
            if float(grouped_df[num_col].min()) >= 0.0 and float(grouped_df[num_col].sum()) > 0.0:
                totals = grouped_df.groupby(cat_col)[num_col].sum().sort_values(ascending=False)
                top_label = str(totals.index[0])
                top_val = float(totals.iloc[0])
                share = (top_val / float(totals.sum())) * 100.0
                bullets.append(
                    f"'{top_label}' accounts for {share:.1f}% of total {num_col} ({top_val:,.2f})."
                )
            else:
                means = grouped_df.groupby(cat_col)[num_col].mean().sort_values(ascending=False)
                bullets.append(
                    f"'{means.index[0]}' leads {cat_col} with an average {num_col} of {float(means.iloc[0]):,.2f}."
                )
    elif categorical_cols:
        cat_col = categorical_cols[0]
        counts = working[cat_col].dropna().astype(str).value_counts()
        if not counts.empty:
            top_label = str(counts.index[0])
            share = (int(counts.iloc[0]) / int(counts.sum())) * 100.0
            bullets.append(
                f"'{top_label}' is the dominant value in {cat_col}, representing {share:.1f}% of non-missing records."
            )

    # Strongest Pearson correlation pair
    corr_pair = _find_strongest_correlation(working, numeric_cols)
    if corr_pair is not None:
        col_a, col_b, r_val = corr_pair
        direction = "positive" if r_val >= 0 else "negative"
        strength = "strong" if abs(r_val) >= 0.7 else ("moderate" if abs(r_val) >= 0.35 else "weak")
        bullets.append(
            f"Strongest numeric relationship: {col_a} and {col_b} show a {strength} {direction} "
            f"Pearson correlation (r = {r_val:+.2f})."
        )

    # Distribution skew or spread
    if numeric_cols:
        skew_candidates: list[tuple[float, str, float, pd.Series]] = []
        for col in numeric_cols:
            clean = pd.to_numeric(working[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(clean) >= 3:
                skew_val = float(clean.skew())
                if math.isfinite(skew_val):
                    skew_candidates.append((abs(skew_val), col, skew_val, clean))
        if skew_candidates:
            skew_candidates.sort(reverse=True)
            abs_skew, col, skew_val, clean = skew_candidates[0]
            if abs_skew >= HIGH_SKEW_NARRATIVE_THRESHOLD:
                side = "right-skewed" if skew_val > 0 else "left-skewed"
                bullets.append(
                    f"{col} is notably {side} (skew = {skew_val:+.2f}), spanning "
                    f"{float(clean.min()):,.2f} to {float(clean.max()):,.2f} (median {float(clean.median()):,.2f})."
                )
            else:
                primary = pd.to_numeric(working[numeric_cols[0]], errors="coerce").dropna()
                bullets.append(
                    f"{numeric_cols[0]} averages {float(primary.mean()):,.2f} "
                    f"(std {float(primary.std()):,.2f}), ranging from {float(primary.min()):,.2f} to {float(primary.max()):,.2f}."
                )

    # Optional temporal or secondary categorical breadth
    if len(bullets) < 5 and datetime_cols:
        dt_col = datetime_cols[0]
        parsed = pd.to_datetime(
            working[dt_col].where(working[dt_col].isna(), working[dt_col].astype("string").str.strip()),
            errors="coerce",
            format="mixed",
        ).dropna()
        if not parsed.empty:
            bullets.append(
                f"Temporal coverage on {dt_col} spans {parsed.min().strftime('%Y-%m-%d')} "
                f"to {parsed.max().strftime('%Y-%m-%d')}."
            )
    elif len(bullets) < 3 and len(categorical_cols) >= 2:
        sec_cat = categorical_cols[1]
        bullets.append(
            f"{sec_cat} spans {int(working[sec_cat].nunique(dropna=True))} distinct categories across the active slice."
        )

    return bullets[:5]


def generate_auto_dashboard(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> dict[str, Any]:
    """Automatically generate validated KPIs, complementary charts, and narrative insights.

    Args:
        df: Non-empty Pandas DataFrame (never mutated).
        column_types: Mapping of column names to detected logical types.

    Returns:
        Dictionary containing `kpis` (up to 3 `KPISpec`), `charts` (up to 4 validated
        `ChartSpec`), and `narrative` (`list[str]`).

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
        EmptyDatasetError: If `df` has zero rows or zero columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for auto-dashboard generation.")
    if df.empty or df.shape[1] == 0:
        raise EmptyDatasetError("Cannot auto-generate a dashboard from an empty dataset.")

    working = df.copy()
    numeric_cols = _rank_numeric_columns(working, column_types)
    categorical_cols = _rank_categorical_columns(working, column_types)
    datetime_cols = _rank_datetime_columns(working, column_types)

    kpis = _build_auto_kpis(working, numeric_cols, categorical_cols)
    charts = _build_auto_charts(working, column_types, numeric_cols, categorical_cols, datetime_cols)
    narrative = generate_smart_narrative(working, column_types)

    return {
        "kpis": kpis,
        "charts": charts,
        "narrative": narrative,
    }
