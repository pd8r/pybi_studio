"""Workspace 4: Guided ML Workbench, Multi-Model Arena & What-If Inference Simulator."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.contracts import MLConfig, MLTaskType, SplitStrategy
from core.exceptions import PyBIError
from core.ml_pipeline import predict_single_instance, train_and_evaluate
from core.persistence import export_dataframe_csv
from ui.components.chart_theme import style_figure_for_ui
from ui.components.icons import section_header
from ui.state_manager import sync_session_contract

REGRESSION_MODEL_LIST: tuple[str, ...] = ("linear_regression", "ridge", "random_forest")
CLASSIFICATION_MODEL_LIST: tuple[str, ...] = (
    "logistic_regression",
    "svc",
    "naive_bayes",
    "random_forest",
)


def _format_what_if_prediction(value: Any, task_type: str) -> str:
    """Format regression floats cleanly and preserve discrete labels for classification."""
    if task_type == "regression" and isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if 0 < abs(numeric) < 10:
            return f"{numeric:,.4f}"
        return f"{numeric:,.2f}"
    return str(value)


def _render_ml_config_form(
    cleaned_df: pd.DataFrame,
    column_types: dict[str, str],
) -> tuple[MLConfig | None, str, bool]:
    """Render compact left-pane experiment setup controls."""
    all_cols = list(cleaned_df.columns)
    datetime_cols = [c for c, t in column_types.items() if t == "datetime" and c in cleaned_df.columns]

    with st.container(border=True):
        section_header("cpu", "Experiment Setup", level="card")
        if datetime_cols:
            st.info(
                f"Temporal column(s): {', '.join(datetime_cols)}. "
                "Prefer **chronological** split to prevent look-ahead bias.",
                icon=":material/schedule:",
            )

        task_type: MLTaskType = st.selectbox(
            "ML Task Type",
            options=["regression", "classification"],
            key="ml_task_select",
        )
        suggested_targets = [
            c
            for c in all_cols
            if (
                column_types.get(c) == "numeric"
                if task_type == "regression"
                else column_types.get(c) in ("categorical", "boolean")
                or (column_types.get(c) == "numeric" and cleaned_df[c].nunique(dropna=True) <= 20)
            )
        ]
        target_options = suggested_targets if suggested_targets else all_cols
        target_col = st.selectbox("Target Column", options=target_options, key="ml_target_select")

        available_features = [c for c in all_cols if c != target_col]
        default_features = [c for c in available_features if column_types.get(c) != "datetime"]
        feature_cols = st.multiselect(
            "Feature Columns (target excluded)",
            options=available_features,
            default=default_features,
            key="ml_features_select",
        )

        pos_class: Any | None = None
        if task_type == "classification" and target_col in cleaned_df.columns:
            unique_classes = [
                v.item() if hasattr(v, "item") else v for v in cleaned_df[target_col].dropna().unique()
            ]
            if len(unique_classes) == 2:
                pos_class = st.selectbox(
                    "Positive Class",
                    options=sorted(unique_classes, key=str),
                    index=1,
                    key="ml_pos_class",
                )

        s1, s2 = st.columns(2)
        split_options: list[SplitStrategy] = ["chronological", "random"] if datetime_cols else ["random"]
        split_strategy: SplitStrategy = s1.selectbox(
            "Split Strategy",
            options=split_options,
            key="ml_split_select",
        )
        dt_col = None
        if split_strategy == "chronological":
            dt_col = s2.selectbox("Timestamp Column", options=datetime_cols, key="ml_dt_select")
        else:
            s2.caption("Random stratified/shuffled")

        s3, s4 = st.columns(2)
        test_size = s3.slider(
            "Test Size", min_value=0.10, max_value=0.40, value=0.20, step=0.05
        )
        random_seed = int(
            s4.number_input("Seed", min_value=0, max_value=99999, value=42, step=1)
        )

        mode = st.radio(
            "Training Mode",
            options=["Single Model", "Multi-Model Arena"],
            horizontal=True,
            key="ml_mode_radio",
        )
        model_choices = list(
            REGRESSION_MODEL_LIST if task_type == "regression" else CLASSIFICATION_MODEL_LIST
        )
        selected_model = st.selectbox(
            "Algorithm" if mode == "Single Model" else "Primary Highlight Model",
            options=model_choices,
            key="ml_model_select",
        )

        run_clicked = st.button(
            "Train & Evaluate on Held-Out Test Set",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )
        if not run_clicked:
            return None, mode, False

        try:
            cfg = MLConfig(
                task_type=task_type,
                target_col=target_col,
                feature_cols=feature_cols,
                model_name=selected_model,
                split_strategy=split_strategy,
                datetime_col=dt_col,
                test_size=float(test_size),
                random_state=random_seed,
                positive_class=pos_class,
            )
            return cfg, mode, True
        except ValueError as exc:
            st.error(f"Configuration error: {exc}")
            return None, mode, False


def _run_arena(
    cleaned_df: pd.DataFrame,
    base_cfg: MLConfig,
    column_types: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Train and evaluate all compatible models for the active task type."""
    models = REGRESSION_MODEL_LIST if base_cfg.task_type == "regression" else CLASSIFICATION_MODEL_LIST
    arena: dict[str, dict[str, Any]] = {}
    for model_name in models:
        try:
            cfg = base_cfg.model_copy(update={"model_name": model_name})
            arena[model_name] = train_and_evaluate(cleaned_df, cfg, column_types)
        except PyBIError as exc:
            st.warning(f"Arena model '{model_name}' skipped: {exc}")
    return arena


def _render_arena_table(arena: dict[str, dict[str, Any]], task_type: str) -> None:
    """Display side-by-side Multi-Model Arena leaderboard and allow active selection."""
    with st.container(border=True):
        section_header(
            "brain_circuit",
            "Multi-Model Arena Leaderboard (Held-Out Test Set)",
            level="card",
        )
        rows = [{"Model": name, **res["metrics"]} for name, res in arena.items()]
        sort_col = "r2" if task_type == "regression" else "f1"
        board_df = pd.DataFrame(rows).sort_values(by=sort_col, ascending=False).reset_index(drop=True)
        st.dataframe(board_df, width="stretch", hide_index=True)

        chosen = st.selectbox(
            "Inspect Model Diagnostics & What-If Simulator",
            options=list(board_df["Model"]),
            key="arena_inspect_select",
        )
        if chosen in arena:
            st.session_state["ml_result"] = arena[chosen]
            sync_session_contract()


def _render_evaluation_diagnostics(result: dict[str, Any]) -> None:
    """Render held-out metrics, explanations, side-by-side diagnostic plots, and CSV export."""
    section_header(
        "gauge",
        f"Held-Out Evaluation — {result['model_name']}",
        subtitle=(
            f"Split: {result['split_strategy']} · Train rows: {result['train_size']:,} · "
            f"Held-out Test rows: {result['test_size']:,}"
        ),
    )
    for warn in result.get("warnings", []):
        st.warning(warn, icon=":material/warning:")

    metrics: dict[str, float] = result["metrics"]
    explanations: dict[str, str] = result.get("metric_explanations", {})
    m_cols = st.columns(len(metrics))
    for col_box, (k, val) in zip(m_cols, metrics.items()):
        with col_box:
            with st.container(border=True):
                st.metric(label=k.upper(), value=f"{val:.4f}", help=explanations.get(k))

    with st.expander("Metric Definitions & Limitations", icon=":material/info:"):
        for k, desc in explanations.items():
            st.markdown(f"- **{k.upper()}**: {desc}")

    figs = result.get("figures", {})
    if figs:
        fig_items = list(figs.items())
        fig_cols = st.columns(len(fig_items), gap="medium")
        for col_box, (fig_key, fig) in zip(fig_cols, fig_items):
            with col_box:
                with st.container(border=True):
                    st.plotly_chart(
                        style_figure_for_ui(fig, height=360),
                        width="stretch",
                        key=f"ml_fig_{fig_key}",
                    )

    preds_df: pd.DataFrame = result["predictions_df"]
    with st.expander(
        "Held-Out Predictions Table & CSV Export",
        icon=":material/table_view:",
    ):
        st.dataframe(preds_df.head(100), width="stretch")
        try:
            st.download_button(
                label="Download Predictions CSV",
                icon=":material/download:",
                data=export_dataframe_csv(preds_df),
                file_name=f"predictions_{result['model_name']}.csv",
                mime="text/csv",
            )
        except PyBIError as exc:
            st.error(str(exc))


def _render_what_if_simulator(result: dict[str, Any]) -> None:
    """Render dynamic What-If Prediction Simulator powered by `feature_metadata`."""
    section_header("flask_conical", "Interactive What-If Prediction Simulator")
    feature_meta: dict[str, dict[str, Any]] = result.get("feature_metadata", {})
    if not feature_meta:
        return

    with st.container(border=True):
        inputs: dict[str, Any] = {}
        items = list(feature_meta.items())
        for start in range(0, len(items), 3):
            chunk = items[start : start + 3]
            cols = st.columns(len(chunk))
            for col_box, (feat, meta) in zip(cols, chunk):
                with col_box:
                    ltype = meta["logical_type"]
                    if ltype == "numeric":
                        lo = float(meta["min"])
                        hi = float(meta["max"])
                        med = float(meta["median"])
                        if lo < hi:
                            inputs[feat] = st.slider(
                                feat, min_value=lo, max_value=hi, value=med, key=f"wi_{feat}"
                            )
                        else:
                            inputs[feat] = st.number_input(feat, value=med, key=f"wi_{feat}")
                    elif ltype == "boolean":
                        opts = meta.get("options", [False, True])
                        default_idx = opts.index(meta["mode"]) if meta.get("mode") in opts else 0
                        inputs[feat] = st.selectbox(feat, options=opts, index=default_idx, key=f"wi_{feat}")
                    else:
                        opts = meta.get("options", ["Missing"])
                        default_idx = opts.index(meta["mode"]) if meta.get("mode") in opts else 0
                        inputs[feat] = st.selectbox(feat, options=opts, index=default_idx, key=f"wi_{feat}")

        try:
            pred_out = predict_single_instance(result["pipeline"], inputs)
            formatted_pred = _format_what_if_prediction(
                pred_out["prediction"], result["task_type"]
            )
            c_pred, c_prob = st.columns([1.2, 2], gap="medium")
            with c_pred:
                st.markdown(
                    f"""
                    <div class="pybi-whatif-card">
                        <div class="pybi-whatif-label">Predicted Outcome ({result['task_type'].title()})</div>
                        <div class="pybi-whatif-value">{formatted_pred}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_prob:
                probs = pred_out.get("probabilities")
                if probs:
                    st.markdown("**Class Probabilities**")
                    for cls_label, prob in probs.items():
                        st.progress(min(max(prob, 0.0), 1.0), text=f"{cls_label}: {prob * 100:.1f}%")
                else:
                    st.caption(
                        f"Point estimate generated by `{result['model_name']}` using leak-free training preprocessing."
                    )
        except PyBIError as exc:
            st.error(f"Inference error: {exc}")


def render_ml_workspace() -> None:
    """Render Workspace 4 (Guided ML Workbench & What-If Simulator)."""
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    column_types: dict[str, str] = st.session_state.get("column_types", {})
    if cleaned_df is None:
        st.info("Load and prepare a dataset in **1. Data & Prep** first to train ML models.")
        return

    left_pane, right_pane = st.columns([1, 2.2], gap="large")
    with left_pane:
        cfg, mode, triggered = _render_ml_config_form(cleaned_df, column_types)

    if triggered and cfg is not None:
        st.session_state["ml_config"] = cfg
        try:
            if mode == "Multi-Model Arena":
                arena = _run_arena(cleaned_df, cfg, column_types)
                if arena:
                    st.session_state["ml_arena_results"] = arena
                    first_key = cfg.model_name if cfg.model_name in arena else next(iter(arena))
                    st.session_state["ml_result"] = arena[first_key]
            else:
                st.session_state["ml_arena_results"] = None
                st.session_state["ml_result"] = train_and_evaluate(cleaned_df, cfg, column_types)
            sync_session_contract()
        except PyBIError as exc:
            with right_pane:
                st.error(f"ML training error: {exc}")

    with right_pane:
        arena_results: dict[str, dict[str, Any]] | None = st.session_state.get("ml_arena_results")
        if arena_results:
            active_cfg = st.session_state.get("ml_config")
            task_t = active_cfg.task_type if active_cfg else "regression"
            _render_arena_table(arena_results, task_t)

        ml_result: dict[str, Any] | None = st.session_state.get("ml_result")
        if ml_result is None:
            with st.container(border=True):
                st.info(
                    "Configure your target, features, split strategy, and model on the left, "
                    "then click **Train & Evaluate on Held-Out Test Set**."
                )
        else:
            _render_evaluation_diagnostics(ml_result)
            _render_what_if_simulator(ml_result)
