# PyBI Studio — Engineering & AI Coding Rules

You are assisting in the development of **PyBI Studio**, a generic, domain-agnostic Python Business Intelligence and Machine Learning web application. Every piece of code you generate must strictly obey the following architectural, statistical, and software engineering rules.

## 1. Strict Layer Decoupling (Core vs. UI)
- **NEVER** import `streamlit` (or any UI library) inside the `core/` directory.
- Every module in `core/` must consist of pure Python functions and classes with explicit type annotations and Google-style docstrings.
- `core/` functions must communicate exclusively using Pandas DataFrames, standard Python types, Plotly `go.Figure` objects, and the Pydantic schemas defined in `core/contracts.py`.
- All Streamlit state management, widgets, layouts, and `st.error` / `st.warning` calls belong strictly inside `ui/` and `app.py`.

## 2. Domain Agnosticism & Dynamic Schemas
- **NEVER** hardcode domain-specific column names (such as `Sales`, `Revenue`, `Region`, `Product`, `Grade`, `Temperature`, or `Target`).
- The application must operate on any uploaded CSV or Excel (`.xlsx`) dataset without source-code modifications.
- Dynamically inspect column logical types (`numeric`, `categorical`, `datetime`, `boolean`) to populate UI selectors, filter types, aggregations, and valid ML tasks.

## 3. Non-Destructive Data Operations
- **NEVER** mutate input DataFrames in place. The parameter `inplace=True` is strictly forbidden across the entire codebase.
- Always begin data transformation and filtering functions with `df = df.copy()`.
- Preserve `raw_df` untouched so users can inspect before/after quality metrics, undo cleaning steps, or export both raw and cleaned datasets.

## 4. Machine Learning Integrity & Zero Data Leakage
- **NEVER** fit imputers, scalers, encoders, or feature selectors on the full dataset prior to splitting into training and test sets.
- Always encapsulate preprocessing and estimation inside a `sklearn.pipeline.Pipeline` combined with `sklearn.compose.ColumnTransformer`.
- Always configure `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` so downstream dense estimators (specifically `GaussianNB`) never crash on sparse matrices.
- Strictly enforce that `target_col` cannot be included in `feature_cols`.
- Support both reproducible `train_test_split(..., random_state=seed)` and `chronological` splitting (sorted by a timestamp column without shuffling) for time-series datasets.
- Compute and display evaluation metrics (`MAE`, `RMSE`, `R2` for regression; `Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix` for classification) strictly on the held-out test set.

## 5. Defensive Error Handling (Zero Unhandled Crashes)
- Never allow invalid user selections or messy datasets to trigger an unhandled Python traceback in the UI.
- Raise descriptive custom exceptions defined in `core/exceptions.py` (e.g., `IncompatibleSelectionError`, `EmptyDatasetError`, `DatasetValidationError`, `MLConfigurationError`) from `core/`, and catch them cleanly in `ui/` to render clear, actionable explanations to the user.
- Explicitly guard against edge cases:
  - Empty DataFrames or filter combinations yielding 0 rows.
  - Columns containing 100% `NaN` values during imputation or plotting.
  - High-cardinality categorical columns in Pie/Donut charts or One-Hot Encoding.
  - Classification targets with fewer than 2 classes or single-class test splits.
  - Reloading a saved JSON `ReportConfig` onto a new dataset missing required columns.

## 6. Code Modularity & Traceability
- Keep functions focused and modular (target under 50 lines per function; split complex logic into helper functions).
- Whenever generating or modifying code, briefly summarize the design rationale and any edge-case safeguards added so they can be recorded in `docs/prompt_traceability.md`.
