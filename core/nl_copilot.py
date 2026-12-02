"""Pure Python Natural Language Copilot (Text-to-Chart & Auto-Filter) for PyBI Studio.

Translates plain English or French analytical questions into strictly validated
Pydantic `ChartSpec`, `KPISpec`, and `FilterSpec` contracts using a deterministic
offline semantic parser by default, with optional multi-provider LLM enhancement
(NVIDIA NIM, Google Gemini, Anthropic Claude) and automatic offline fallback.
Never executes generated code or mutates inputs.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
import urllib.error
import urllib.request
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from pydantic import ValidationError

from core.contracts import (
    AggregationType,
    ChartSpec,
    ChartType,
    FilterSpec,
    KPIAggregationType,
    KPISpec,
    LogicalType,
)
from core.exceptions import DatasetValidationError, PyBIError
from core.filter_engine import apply_filters
from core.viz_engine import build_chart

ENGINE_OFFLINE: str = "Offline Semantic Engine"
ENGINE_NVIDIA: str = "NVIDIA Nemotron Copilot"
ENGINE_GEMINI: str = "Google Gemini Copilot"
ENGINE_CLAUDE: str = "Anthropic Claude Copilot"

NVIDIA_ENDPOINT: str = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
GEMINI_ENDPOINT_TEMPLATE: str = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
GEMINI_MODEL: str = "gemini-2.5-flash"
CLAUDE_ENDPOINT: str = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL: str = "claude-sonnet-4-20250514"

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "offline": "",
    "nvidia": NVIDIA_MODEL,
    "gemini": GEMINI_MODEL,
    "claude": CLAUDE_MODEL,
}
PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    "offline": "Offline Semantic Engine",
    "nvidia": "NVIDIA NIM",
    "gemini": "Google Gemini",
    "claude": "Anthropic Claude",
}

_STOP_WORDS: set[str] = {
    "the", "and", "for", "with", "from", "that", "this", "show", "plot", "chart",
    "graph", "view", "display", "give", "make", "create", "build", "data", "all",
    "by", "of", "in", "on", "to", "as", "is", "are", "be", "vs", "versus",
    "les", "des", "une", "pour", "avec", "dans", "sur", "par", "affiche",
    "montre", "graphique", "courbe", "donnees", "tous", "tout", "est", "sont",
}

_CHART_KEYWORDS: tuple[tuple[ChartType, tuple[str, ...]], ...] = (
    ("heatmap", ("heatmap", "heat map", "correlation matrix", "matrice de correlation", "carte de chaleur")),
    ("pie", ("pie", "donut", "doughnut", "camembert", "secteur", "share", "proportion", "part de")),
    ("box", ("box plot", "boxplot", "boite a moustaches", "quartile", "outliers", "box")),
    ("histogram", ("histogram", "histogramme", "distribution", "repartition", "frequency", "frequence")),
    ("scatter", ("scatter", "nuage de points", "correlation", "correlate", "relationship", " versus ", " vs ", " contre ")),
    ("area", ("area chart", "graphique en aire", "aire")),
    ("line", ("line", "trend", "over time", "time series", "timeline", "evolution", "courbe", "tendance", "au fil du temps", "dans le temps")),
    ("bar", ("bar", "bars", "barres", "ranking", "classement", "compare", "comparaison")),
)

_AGG_KEYWORDS: tuple[tuple[AggregationType, tuple[str, ...]], ...] = (
    ("mean", ("average", "avg", "mean", "moyenne", "moyen", "moyens")),
    ("sum", ("sum", "total", "somme", "cumul")),
    ("median", ("median", "mediane")),
    ("count", ("count", "number of", "how many", "nombre de", "combien", "effectif")),
    ("nunique", ("unique", "distinct", "uniques", "distincts")),
    ("min", ("minimum", "lowest", "smallest", "plus bas", "minimal", "min")),
    ("max", ("maximum", "highest", "largest", "plus eleve", "maximal", "max")),
)

_EXCLUSION_CUES: tuple[str, ...] = (
    "exclude", "excluding", "without", "except", "not", "non",
    "sans", "exclure", "excluant", "sauf", "hors", "pas",
)
_INCLUSION_CUES: tuple[str, ...] = (
    "for", "in", "only", "where", "with", "equals", "equal to", "is",
    "pour", "dans", "uniquement", "seulement", "avec", "ou", "est", "egal",
)


def _normalize_text(text: str) -> str:
    """Fold accents, lowercase, normalize separators, and collapse spaces."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = ascii_only.lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_id_like(series: pd.Series, total_rows: int) -> bool:
    """Detect high-cardinality identifier columns unsuitable for grouping."""
    if total_rows <= 0:
        return False
    nunique = int(series.nunique(dropna=True))
    return nunique > 30 or (total_rows >= 10 and (nunique / total_rows) > 0.85)


def _rank_columns_for_suggestions(
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> tuple[list[str], list[str], list[str]]:
    """Return prioritized numeric, low-cardinality categorical, and datetime column lists."""
    n_rows = len(df)
    numeric_cols: list[tuple[float, str]] = []
    cat_cols: list[tuple[int, str]] = []
    dt_cols: list[str] = []

    for col in df.columns:
        col_name = str(col)
        ltype = column_types.get(col_name)
        series = df[col]
        if ltype == "numeric":
            vals = pd.to_numeric(series, errors="coerce").dropna()
            if len(vals) >= 2 and not _is_id_like(vals, n_rows):
                numeric_cols.append((float(vals.std(ddof=0)), col_name))
            elif not vals.empty:
                numeric_cols.append((0.0, col_name))
        elif ltype == "categorical":
            nunique = int(series.nunique(dropna=True))
            if 2 <= nunique <= 20 and not _is_id_like(series, n_rows):
                cat_cols.append((nunique, col_name))
        elif ltype == "datetime" and series.notna().any():
            dt_cols.append(col_name)

    numeric_cols.sort(key=lambda item: item[0], reverse=True)
    cat_cols.sort(key=lambda item: item[0])
    return [c for _, c in numeric_cols], [c for _, c in cat_cols], dt_cols


def get_suggested_prompts(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
    """Generate 4 domain-agnostic, clickable Copilot prompts tailored to `df`.

    Args:
        df: Active Pandas DataFrame (never mutated).
        column_types: Mapping of column names to logical types.

    Returns:
        List of up to 4 example natural-language queries referencing real columns
        and category values from `df`.

    Raises:
        DatasetValidationError: If `df` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for prompt suggestions.")
    if df.empty or df.shape[1] == 0:
        return []

    num_cols, cat_cols, dt_cols = _rank_columns_for_suggestions(df, column_types)
    prompts: list[str] = []

    if cat_cols and num_cols:
        prompts.append(f"Bar chart of average {num_cols[0]} by {cat_cols[0]}")
    elif cat_cols:
        prompts.append(f"Bar chart of count by {cat_cols[0]}")
    elif num_cols:
        prompts.append(f"Histogram distribution of {num_cols[0]}")

    if dt_cols and num_cols:
        prompts.append(f"Line trend of {num_cols[0]} over {dt_cols[0]}")
    elif cat_cols and num_cols:
        alt_cat = cat_cols[1] if len(cat_cols) > 1 else cat_cols[0]
        prompts.append(f"Pie share of total {num_cols[0]} by {alt_cat}")

    if len(num_cols) >= 2:
        scatter_q = f"Scatter of {num_cols[0]} vs {num_cols[1]}"
        if cat_cols:
            scatter_q += f" by {cat_cols[0]}"
        prompts.append(scatter_q)
    elif num_cols:
        prompts.append(f"Distribution histogram of {num_cols[0]}")

    if cat_cols:
        filter_cat = cat_cols[0]
        mode_vals = df[filter_cat].dropna().astype(str).mode()
        if not mode_vals.empty:
            sample_val = str(mode_vals.iloc[0])
            group_cat = cat_cols[1] if len(cat_cols) > 1 else filter_cat
            if num_cols and group_cat != filter_cat:
                prompts.append(f"Total {num_cols[0]} by {group_cat} for {sample_val}")
            elif num_cols:
                prompts.append(f"Histogram of {num_cols[0]} for {sample_val}")
            else:
                prompts.append(f"Bar chart of count by {group_cat} for {sample_val}")
    elif num_cols:
        med = float(pd.to_numeric(df[num_cols[0]], errors="coerce").median())
        prompts.append(f"Histogram of {num_cols[0]} above {med:.1f}")

    deduped = list(dict.fromkeys(prompts))
    return deduped[:4]


def _match_columns_in_query(
    norm_query: str,
    columns: list[str],
) -> list[tuple[str, int, int]]:
    """Locate column references in `norm_query` via exact, normalized, and fuzzy matching."""
    matches: list[tuple[str, int, int]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    candidates = sorted(
        [(col, _normalize_text(col)) for col in columns],
        key=lambda item: len(item[1]),
        reverse=True,
    )
    for col, norm_col in candidates:
        if not norm_col:
            continue
        pattern = r"\b" + re.escape(norm_col) + r"\b"
        hit = re.search(pattern, norm_query)
        if hit and not _overlaps(hit.start(), hit.end()):
            matches.append((col, hit.start(), hit.end()))
            occupied.append((hit.start(), hit.end()))

    matched_set = {col for col, _, _ in matches}
    unmatched = [(col, _normalize_text(col)) for col in columns if col not in matched_set]
    for col, norm_col in sorted(unmatched, key=lambda item: len(item[1]), reverse=True):
        tokens = [t for t in norm_col.split() if len(t) >= 4 and t not in _STOP_WORDS]
        for token in sorted(tokens, key=len, reverse=True):
            hit = re.search(r"\b" + re.escape(token) + r"\b", norm_query)
            if hit and not _overlaps(hit.start(), hit.end()):
                matches.append((col, hit.start(), hit.end()))
                occupied.append((hit.start(), hit.end()))
                matched_set.add(col)
                break

    if len(matched_set) < len(columns):
        remaining = {_normalize_text(c): c for c in columns if c not in matched_set}
        for tok_match in re.finditer(r"\b[a-z][a-z0-9]{4,}\b", norm_query):
            if _overlaps(tok_match.start(), tok_match.end()):
                continue
            word = tok_match.group(0)
            if word in _STOP_WORDS:
                continue
            close = difflib.get_close_matches(word, list(remaining.keys()), n=1, cutoff=0.82)
            if close:
                col = remaining.pop(close[0])
                matches.append((col, tok_match.start(), tok_match.end()))
                occupied.append((tok_match.start(), tok_match.end()))

    matches.sort(key=lambda item: item[1])
    return matches


def _detect_chart_type(norm_query: str) -> ChartType | None:
    """Detect explicit chart family intent in English or French."""
    padded = f" {norm_query} "
    for chart_type, keywords in _CHART_KEYWORDS:
        for kw in keywords:
            if kw.startswith(" ") and kw.endswith(" "):
                if kw in padded:
                    return chart_type
            elif re.search(r"\b" + re.escape(kw) + r"\b", norm_query):
                return chart_type
    return None


def _detect_aggregation(norm_query: str) -> AggregationType | None:
    """Detect explicit aggregation intent in English or French."""
    for agg, keywords in _AGG_KEYWORDS:
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", norm_query):
                return agg
    return None


def _detect_top_n(norm_query: str) -> int | None:
    """Extract an optional `top N` limit from the query."""
    match = re.search(r"\b(?:top|first|premiers?|meilleurs?)\s+(\d{1,3})\b", norm_query)
    if not match:
        return None
    val = int(match.group(1))
    return max(1, min(100, val))


def _has_cue_before(prefix: str, cues: tuple[str, ...]) -> bool:
    """Check whether any cue word/phrase appears near the end of `prefix`."""
    tail = prefix[-32:].strip()
    for cue in cues:
        if re.search(r"\b" + re.escape(cue) + r"(?:\s+(?:de|du|des|la|le|les|the|a|an|is|are))?\s*$", tail):
            return True
    return False


def _extract_categorical_and_boolean_filters(
    norm_query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
    col_spans: list[tuple[str, int, int]],
) -> tuple[list[FilterSpec], set[str]]:
    """Detect categorical value inclusions/exclusions and boolean flag filters."""
    filters: list[FilterSpec] = []
    filter_only_cols: set[str] = set()
    col_span_ranges = [(s, e) for _, s, e in col_spans]

    def _in_col_span(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in col_span_ranges)

    for col in df.columns:
        col_name = str(col)
        ltype = column_types.get(col_name)
        if ltype == "categorical":
            if _is_id_like(df[col], len(df)):
                continue
            unique_vals = sorted(
                {str(v) for v in df[col].dropna().unique()}, key=len, reverse=True
            )
            inc_vals: list[str] = []
            exc_vals: list[str] = []
            for raw_val in unique_vals:
                norm_val = _normalize_text(raw_val)
                if len(norm_val) < 2 or norm_val in _STOP_WORDS:
                    continue
                for hit in re.finditer(r"\b" + re.escape(norm_val) + r"\b", norm_query):
                    if _in_col_span(hit.start(), hit.end()):
                        continue
                    prefix = norm_query[: hit.start()]
                    if _has_cue_before(prefix, _EXCLUSION_CUES):
                        exc_vals.append(raw_val)
                    elif _has_cue_before(prefix, _INCLUSION_CUES) or re.search(
                        r"=\s*$", prefix[-6:]
                    ):
                        inc_vals.append(raw_val)
            if inc_vals:
                filters.append(
                    FilterSpec(
                        column=col_name,
                        logical_type="categorical",
                        operator="in",
                        values=list(dict.fromkeys(inc_vals)),
                    )
                )
                filter_only_cols.add(col_name)
            if exc_vals:
                filters.append(
                    FilterSpec(
                        column=col_name,
                        logical_type="categorical",
                        operator="not_in",
                        values=list(dict.fromkeys(exc_vals)),
                    )
                )
                filter_only_cols.add(col_name)

        elif ltype == "boolean":
            norm_col = _normalize_text(col_name)
            stem = re.sub(r"^(?:is|has|est|a)\s+", "", norm_col).strip()
            terms = [t for t in dict.fromkeys([norm_col, stem]) if len(t) >= 3]
            for term in terms:
                hit = re.search(r"\b" + re.escape(term) + r"\b", norm_query)
                if not hit:
                    continue
                prefix = norm_query[: hit.start()]
                suffix = norm_query[hit.end() : hit.end() + 14]
                if _has_cue_before(prefix, _EXCLUSION_CUES) or re.match(r"\s*=\s*(?:false|0|no|non)\b", suffix):
                    filters.append(
                        FilterSpec(column=col_name, logical_type="boolean", operator="is_false")
                    )
                    filter_only_cols.add(col_name)
                    break
                if re.match(r"\s*=\s*(?:true|1|yes|oui)\b", suffix) or _has_cue_before(
                    prefix, ("only", "uniquement", "seulement", "where")
                ):
                    filters.append(
                        FilterSpec(column=col_name, logical_type="boolean", operator="is_true")
                    )
                    filter_only_cols.add(col_name)
                    break

    return filters, filter_only_cols


def _extract_numeric_filters(
    raw_query: str,
    norm_query: str,
    column_types: dict[str, str],
    col_spans: list[tuple[str, int, int]],
) -> tuple[list[FilterSpec], set[str], list[str]]:
    """Extract numeric range/comparison filters from operators and English/French phrases."""
    num_pattern = r"(-?\d+(?:\.\d+)?)"
    bounds_by_col: dict[str, dict[str, float]] = {}
    warnings: list[str] = []

    numeric_spans = [
        (col, start, end)
        for col, start, end in col_spans
        if column_types.get(col) == "numeric"
    ]

    def _find_nearest_numeric_col(pos: int) -> str | None:
        preceding = [c for c, _, end in numeric_spans if end <= pos + 2]
        if preceding:
            return preceding[-1]
        return numeric_spans[0][0] if len(numeric_spans) == 1 else None

    for match in re.finditer(
        rf"\b(?:between|entre)\s+{num_pattern}\s+(?:and|et)\s+{num_pattern}\b", norm_query
    ):
        col = _find_nearest_numeric_col(match.start())
        if col:
            v1, v2 = float(match.group(1)), float(match.group(2))
            bounds_by_col.setdefault(col, {})["min"] = min(v1, v2)
            bounds_by_col[col]["max"] = max(v1, v2)

    gt_patterns = (
        rf"(?:>=|>)\s*{num_pattern}",
        rf"\b(?:above|over|greater than|more than|at least|superieur a|au dessus de|plus de)\s+{num_pattern}\b",
    )
    lt_patterns = (
        rf"(?:<=|<)\s*{num_pattern}",
        rf"\b(?:below|under|less than|at most|inferieur a|en dessous de|moins de)\s+{num_pattern}\b",
    )

    search_text = _normalize_text(re.sub(r"([<>]=?)", r" \1 ", raw_query))
    for pat in gt_patterns:
        for match in re.finditer(pat, search_text):
            col = _find_nearest_numeric_col(match.start())
            if col:
                bounds_by_col.setdefault(col, {})["min"] = float(match.group(1))
    for pat in lt_patterns:
        for match in re.finditer(pat, search_text):
            col = _find_nearest_numeric_col(match.start())
            if col:
                bounds_by_col.setdefault(col, {})["max"] = float(match.group(1))

    filters: list[FilterSpec] = []
    used_cols: set[str] = set()
    for col, bnd in bounds_by_col.items():
        lo, hi = bnd.get("min"), bnd.get("max")
        if lo is not None and hi is not None and lo > hi:
            warnings.append(f"Ignored conflicting numeric bounds on '{col}' ({lo} > {hi}).")
            continue
        filters.append(
            FilterSpec(
                column=col,
                logical_type="numeric",
                operator="numeric_range",
                min_value=lo,
                max_value=hi,
            )
        )
        used_cols.add(col)

    return filters, used_cols, warnings


def _infer_chart_type(
    explicit_type: ChartType | None,
    chart_cols: list[str],
    column_types: dict[str, str],
) -> ChartType | None:
    """Choose the best chart family when the user omitted an explicit chart keyword."""
    if explicit_type is not None:
        return explicit_type
    if not chart_cols:
        return None

    types = [column_types.get(c, "categorical") for c in chart_cols]
    n_num = sum(t == "numeric" for t in types)
    n_cat = sum(t in ("categorical", "boolean") for t in types)
    n_dt = sum(t == "datetime" for t in types)

    if n_dt >= 1 and n_num >= 1:
        return "line"
    if n_cat >= 1 and n_num >= 1:
        return "bar"
    if n_num >= 2:
        return "scatter"
    if n_num == 1:
        return "histogram"
    if n_cat >= 1:
        return "bar"
    return None


def _assemble_chart_and_kpi(
    chart_type: ChartType | None,
    chart_cols: list[str],
    df: pd.DataFrame,
    column_types: dict[str, str],
    agg: AggregationType | None,
    top_n: int | None,
) -> tuple[ChartSpec | None, KPISpec | None]:
    """Construct validated `ChartSpec` and optional `KPISpec` from parsed columns and intents."""
    if chart_type is None:
        return None, None

    num_mentions = [c for c in chart_cols if column_types.get(c) == "numeric"]
    cat_mentions = [c for c in chart_cols if column_types.get(c) in ("categorical", "boolean")]
    dt_mentions = [c for c in chart_cols if column_types.get(c) == "datetime"]

    all_num, all_cat, all_dt = _rank_columns_for_suggestions(df, column_types)
    x_col: str | None = None
    y_col: str | None = None
    color_col: str | None = None
    final_agg: AggregationType = agg or "none"

    if chart_type == "heatmap":
        if len(cat_mentions) >= 2:
            x_col, y_col = cat_mentions[0], cat_mentions[1]
            color_col = num_mentions[0] if num_mentions else None
            final_agg = agg or ("mean" if color_col else "none")
        title = f"Heatmap: {x_col} vs {y_col}" if x_col and y_col else "Correlation Matrix Heatmap"
    elif chart_type in ("line", "area"):
        x_col = dt_mentions[0] if dt_mentions else (all_dt[0] if all_dt else (chart_cols[0] if chart_cols else None))
        y_col = num_mentions[0] if num_mentions else (all_num[0] if all_num else None)
        color_col = cat_mentions[0] if cat_mentions and cat_mentions[0] != x_col else None
        final_agg = agg or ("mean" if y_col else "count")
        title = f"{final_agg.title()} of {y_col} over {x_col}" if y_col else f"Trend over {x_col}"
    elif chart_type == "pie":
        x_col = cat_mentions[0] if cat_mentions else (all_cat[0] if all_cat else None)
        y_col = num_mentions[0] if num_mentions else None
        final_agg = agg or ("sum" if y_col else "count")
        title = f"Share of {y_col} by {x_col}" if y_col else f"Share by {x_col}"
    elif chart_type == "scatter":
        if len(num_mentions) >= 2:
            x_col, y_col = num_mentions[0], num_mentions[1]
        elif dt_mentions and num_mentions:
            x_col, y_col = dt_mentions[0], num_mentions[0]
        elif len(all_num) >= 2:
            x_col, y_col = all_num[0], all_num[1]
        color_col = cat_mentions[0] if cat_mentions else None
        final_agg = "none"
        title = f"{y_col} vs {x_col}" if x_col and y_col else "Scatter Correlation"
    elif chart_type == "histogram":
        x_col = num_mentions[0] if num_mentions else (dt_mentions[0] if dt_mentions else (all_num[0] if all_num else None))
        color_col = cat_mentions[0] if cat_mentions else None
        final_agg = "none"
        title = f"Distribution of {x_col}" if x_col else "Distribution"
    elif chart_type == "box":
        y_col = num_mentions[0] if num_mentions else (all_num[0] if all_num else None)
        x_col = cat_mentions[0] if cat_mentions else None
        final_agg = "none"
        title = f"{y_col} Distribution by {x_col}" if x_col else f"Box Plot of {y_col}"
    else:  # bar
        x_col = cat_mentions[0] if cat_mentions else (dt_mentions[0] if dt_mentions else (all_cat[0] if all_cat else None))
        y_col = num_mentions[0] if num_mentions else None
        color_col = cat_mentions[1] if len(cat_mentions) > 1 else None
        final_agg = agg or ("sum" if y_col else "count")
        title = (
            f"{final_agg.title()} of {y_col} by {x_col}"
            if y_col and final_agg != "count"
            else f"Count by {x_col}"
        )

    if chart_type != "heatmap" and x_col is None and y_col is None:
        return None, None

    sort_by = (y_col or "count") if (chart_type == "bar" and top_n is not None) else None
    chart_spec = ChartSpec(
        title=title,
        chart_type=chart_type,
        x_col=x_col,
        y_col=y_col,
        color_col=color_col,
        aggregation=final_agg,
        top_n=top_n if chart_type == "bar" else None,
        sort_by=sort_by,
        ascending=False if sort_by else True,
    )

    kpi_spec: KPISpec | None = None
    if num_mentions and agg in ("sum", "mean", "median", "min", "max", "count", "nunique"):
        kpi_agg: KPIAggregationType = agg  # type: ignore[assignment]
        kpi_spec = KPISpec(
            title=f"{kpi_agg.title()} of {num_mentions[0]}",
            column=num_mentions[0],
            aggregation=kpi_agg,
        )
    return chart_spec, kpi_spec


def _parse_offline(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> dict[str, Any]:
    """Run deterministic offline English/French semantic parsing into typed contracts."""
    norm_query = _normalize_text(query)
    columns = [str(c) for c in df.columns]
    col_spans = _match_columns_in_query(norm_query, columns)

    cat_bool_filters, cat_filter_cols = _extract_categorical_and_boolean_filters(
        norm_query, df, column_types, col_spans
    )
    num_filters, num_filter_cols, warnings = _extract_numeric_filters(
        query, norm_query, column_types, col_spans
    )
    all_filters = [*cat_bool_filters, *num_filters]

    explicit_chart = _detect_chart_type(norm_query)
    agg = _detect_aggregation(norm_query)
    top_n = _detect_top_n(norm_query)

    mentioned_cols = [col for col, _, _ in col_spans]
    chart_cols = [c for c in mentioned_cols if c not in cat_filter_cols]
    if len(chart_cols) > 1 and num_filter_cols:
        non_num_filter_cols = [c for c in chart_cols if c not in num_filter_cols]
        min_num_needed = 2 if explicit_chart == "scatter" else 1
        remaining_nums = sum(
            column_types.get(c) == "numeric" for c in non_num_filter_cols
        )
        if non_num_filter_cols and (
            remaining_nums >= min_num_needed
            or not any(column_types.get(c) == "numeric" for c in chart_cols)
        ):
            chart_cols = non_num_filter_cols

    if not chart_cols and not all_filters and explicit_chart != "heatmap":
        sample_cols = ", ".join(columns[:6])
        return {
            "engine": ENGINE_OFFLINE,
            "explanation": (
                "Could not identify a column or chart intent from your question. "
                f"Try referencing dataset columns such as: {sample_cols}."
            ),
            "chart_spec": None,
            "kpi_spec": None,
            "filters": [],
            "warnings": ["No matching columns or filters detected in query."] + warnings,
        }

    inferred_type = _infer_chart_type(explicit_chart, chart_cols, column_types)
    if inferred_type is None and all_filters:
        all_num, all_cat, _ = _rank_columns_for_suggestions(df, column_types)
        fallback_cols = [c for c in (all_num[:1] + all_cat[:1]) if c not in cat_filter_cols]
        inferred_type = _infer_chart_type("bar" if all_cat else "histogram", fallback_cols, column_types)
        chart_cols = fallback_cols

    chart_spec, kpi_spec = _assemble_chart_and_kpi(
        inferred_type, chart_cols, df, column_types, agg, top_n
    )

    parts: list[str] = []
    if chart_spec:
        parts.append(f"Built a **{chart_spec.chart_type}** chart (`{chart_spec.title}`)")
        if chart_spec.top_n:
            parts.append(f"limited to top {chart_spec.top_n}")
    if all_filters:
        f_desc = ", ".join(
            f"`{f.column}` ({f.operator})" for f in all_filters
        )
        parts.append(f"with filter(s) on {f_desc}")
    explanation = " ".join(parts) + "." if parts else "Parsed query without generating a chart."

    return {
        "engine": ENGINE_OFFLINE,
        "explanation": explanation,
        "chart_spec": chart_spec,
        "kpi_spec": kpi_spec,
        "filters": all_filters,
        "warnings": warnings,
    }


def _build_schema_summary(df: pd.DataFrame, column_types: dict[str, str]) -> dict[str, Any]:
    """Build a compact schema-only metadata payload for optional LLM structured parsing."""
    summary: dict[str, Any] = {}
    for col in df.columns:
        col_name = str(col)
        ltype = column_types.get(col_name, "categorical")
        entry: dict[str, Any] = {"type": ltype}
        if ltype == "categorical" and not _is_id_like(df[col], len(df)):
            entry["sample_values"] = [str(v) for v in df[col].dropna().unique()[:12]]
        summary[col_name] = entry
    return summary


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Strip reasoning blocks (`<think>...</think>`) and markdown fences before JSON parsing."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("LLM response did not contain a valid JSON object.")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be a top-level object.")
    return parsed


def _build_llm_prompts(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> tuple[str, str]:
    """Build compact schema-only system and user prompts (zero raw dataset rows)."""
    schema_info = _build_schema_summary(df, column_types)
    system_prompt = (
        "You translate analytics queries into strict JSON for PyBI Studio. "
        "Return ONLY valid JSON (no prose, no code) with keys: explanation (str), "
        "chart_spec (object or null), kpi_spec (object or null), filters (list of objects). "
        "chart_spec keys: title, chart_type (bar|line|scatter|histogram|box|pie|heatmap|area), "
        "x_col, y_col, color_col, aggregation (none|sum|mean|median|min|max|count|nunique), top_n. "
        "filters item keys: column, logical_type (numeric|categorical|datetime|boolean), "
        "operator (in|not_in|numeric_range|is_true|is_false), values, min_value, max_value."
    )
    user_prompt = f"Dataset schema (no raw rows): {json.dumps(schema_info)}\nUser query: {query}"
    return system_prompt, user_prompt


def _validate_llm_json(parsed: dict[str, Any], engine_name: str) -> dict[str, Any]:
    """Validate structured LLM JSON strictly into Pydantic BI contracts."""
    chart_raw = parsed.get("chart_spec")
    kpi_raw = parsed.get("kpi_spec")
    filters_raw = parsed.get("filters") or []

    chart_spec = ChartSpec.model_validate(chart_raw) if isinstance(chart_raw, dict) else None
    kpi_spec = KPISpec.model_validate(kpi_raw) if isinstance(kpi_raw, dict) else None
    filters = [FilterSpec.model_validate(item) for item in filters_raw]
    explanation = str(parsed.get("explanation") or f"Parsed query with {engine_name}.")

    return {
        "engine": engine_name,
        "explanation": explanation,
        "chart_spec": chart_spec,
        "kpi_spec": kpi_spec,
        "filters": filters,
        "warnings": [],
    }


def _parse_with_nvidia_nim(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
    api_key: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Query NVIDIA NIM OpenAI-compatible chat endpoint for structured Pydantic specs."""
    system_prompt, user_prompt = _build_llm_prompts(query, df, column_types)
    chosen_model = (model or "").strip() or NVIDIA_MODEL
    payload = {
        "model": chosen_model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        NVIDIA_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    content = body["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("NVIDIA NIM response returned empty message content.")
    return _validate_llm_json(_extract_json_payload(content), ENGINE_NVIDIA)


def _parse_with_gemini(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
    api_key: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Query Google Gemini REST API using `x-goog-api-key` for structured Pydantic specs."""
    system_prompt, user_prompt = _build_llm_prompts(query, df, column_types)
    chosen_model = (model or "").strip() or GEMINI_MODEL
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
    }
    req = urllib.request.Request(
        GEMINI_ENDPOINT_TEMPLATE.format(model=chosen_model),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key.strip(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    text = body["candidates"][0]["content"]["parts"][0]["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Google Gemini response returned empty text.")
    return _validate_llm_json(_extract_json_payload(text), ENGINE_GEMINI)


def _parse_with_claude(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
    api_key: str,
    model: str | None = None,
) -> dict[str, Any]:
    """Query Anthropic Messages API for structured Pydantic specs."""
    system_prompt, user_prompt = _build_llm_prompts(query, df, column_types)
    chosen_model = (model or "").strip() or CLAUDE_MODEL
    payload = {
        "model": chosen_model,
        "max_tokens": 1024,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    req = urllib.request.Request(
        CLAUDE_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key.strip(),
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    blocks = body.get("content") or []
    text_parts = [b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]
    combined = "\n".join(text_parts).strip()
    if not combined:
        raise ValueError("Anthropic Claude response returned empty text content.")
    return _validate_llm_json(_extract_json_payload(combined), ENGINE_CLAUDE)


def _validate_and_preview(
    parsed: dict[str, Any],
    df: pd.DataFrame,
    column_types: dict[str, str],
) -> dict[str, Any]:
    """Pre-validate parsed filters and chart against `df` so the UI never gets broken specs."""
    warnings: list[str] = list(parsed.get("warnings", []))
    filters: list[FilterSpec] = list(parsed.get("filters", []))
    chart_spec: ChartSpec | None = parsed.get("chart_spec")
    kpi_spec: KPISpec | None = parsed.get("kpi_spec")

    valid_filters: list[FilterSpec] = []
    filtered_df = df.copy()
    for flt in filters:
        try:
            filtered_df = apply_filters(filtered_df, [flt])
            valid_filters.append(flt)
        except PyBIError as exc:
            warnings.append(f"Skipped incompatible filter on '{flt.column}': {exc}")

    preview_fig: go.Figure | None = None
    if chart_spec is not None:
        if filtered_df.empty:
            warnings.append("Parsed filters matched 0 rows; preview chart omitted.")
        else:
            try:
                preview_fig, chart_warns = build_chart(filtered_df, chart_spec, column_types)
                warnings.extend(chart_warns)
            except PyBIError as exc:
                warnings.append(f"Chart preview skipped: {exc}")
                chart_spec = None

    return {
        "engine": parsed["engine"],
        "explanation": parsed["explanation"],
        "chart_spec": chart_spec,
        "kpi_spec": kpi_spec,
        "filters": valid_filters,
        "preview_figure": preview_fig,
        "warnings": warnings,
    }


def parse_natural_language_query(
    query: str,
    df: pd.DataFrame,
    column_types: dict[str, str],
    api_key: str | None = None,
    provider: str = "offline",
    model: str | None = None,
) -> dict[str, Any]:
    """Translate a natural-language query into pre-validated BI specs and preview figure.

    Uses the deterministic Offline Semantic Engine when `provider == "offline"`.
    When `provider` is `"nvidia"`, `"gemini"`, or `"claude"` and an `api_key` is
    supplied, queries the chosen provider with schema-only metadata (zero raw rows),
    validates strictly through Pydantic, and falls back seamlessly to the Offline
    Semantic Engine on any network, HTTP, timeout, or schema error.

    Args:
        query: Plain English or French user analytical prompt.
        df: Active Pandas DataFrame (never mutated).
        column_types: Mapping of column names to detected logical types.
        api_key: Optional provider API key enabling online LLM mode.
        provider: Copilot provider (`"offline"`, `"nvidia"`, `"gemini"`, `"claude"`).
        model: Optional custom model override for the active online provider.

    Returns:
        Dictionary with keys `engine`, `explanation`, `chart_spec`, `kpi_spec`,
        `filters`, `preview_figure`, and `warnings`.

    Raises:
        DatasetValidationError: If `df` is not a valid Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("Expected a Pandas DataFrame for natural language parsing.")

    cleaned_query = str(query or "").strip()
    if not cleaned_query:
        return {
            "engine": ENGINE_OFFLINE,
            "explanation": "Enter a question about your dataset or click one of the suggested prompts.",
            "chart_spec": None,
            "kpi_spec": None,
            "filters": [],
            "preview_figure": None,
            "warnings": ["Query is empty."],
        }

    if df.empty or df.shape[1] == 0:
        return {
            "engine": ENGINE_OFFLINE,
            "explanation": "The active dataset has 0 rows matching current filters.",
            "chart_spec": None,
            "kpi_spec": None,
            "filters": [],
            "preview_figure": None,
            "warnings": ["Cannot build chart on an empty DataFrame."],
        }

    norm_provider = str(provider or "offline").strip().lower()
    provider_dispatch = {
        "nvidia": ("NVIDIA NIM", _parse_with_nvidia_nim),
        "gemini": ("Google Gemini", _parse_with_gemini),
        "claude": ("Anthropic Claude", _parse_with_claude),
    }

    fallback_warnings: list[str] = []
    if norm_provider in provider_dispatch:
        provider_label, parser_fn = provider_dispatch[norm_provider]
        if not api_key or not api_key.strip():
            fallback_warnings.append(
                f"No API key configured for {provider_label} in Studio Settings; "
                "fell back to Offline Semantic Engine."
            )
        else:
            try:
                llm_parsed = parser_fn(cleaned_query, df, column_types, api_key, model=model)
                validated = _validate_and_preview(llm_parsed, df, column_types)
                if validated["chart_spec"] is not None or validated["filters"]:
                    return validated
                fallback_warnings.append(
                    f"{provider_label} returned no actionable chart or filter; "
                    "fell back to Offline Semantic Engine."
                )
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                ValidationError,
                PyBIError,
            ) as exc:
                fallback_warnings.append(
                    f"{provider_label} request unavailable ({type(exc).__name__}); "
                    "fell back to Offline Semantic Engine."
                )
    elif norm_provider != "offline":
        fallback_warnings.append(
            f"Unknown Copilot provider '{provider}'; fell back to Offline Semantic Engine."
        )

    offline_parsed = _parse_offline(cleaned_query, df, column_types)
    offline_parsed["warnings"] = fallback_warnings + list(offline_parsed.get("warnings", []))
    return _validate_and_preview(offline_parsed, df, column_types)
