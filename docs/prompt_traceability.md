# PyBI Studio — Prompt Traceability Log

This document records design decisions, architectural constraints, and edge-case safeguards introduced at each prompt phase.

---

## Prompt Log

| Prompt ID | Phase | Summary | Key Files |
| :--- | :--- | :--- | :--- |
| `PROMPT-01` | Phase 1 | Scaffolding, shared Pydantic contracts, custom exceptions, data ingestion/profiling, synthetic datasets, and unit tests | `core/exceptions.py`, `core/contracts.py`, `core/data_manager.py`, `data/*`, `tests/*` |
| `PROMPT-02` | Phase 2 | Non-destructive data cleaning recipe engine, delta metrics, and Pandas 3.0 dtype safeguards | `core/contracts.py`, `core/data_cleaner.py`, `tests/test_data_cleaning.py` |
| `PROMPT-03` | Phase 3 | Dynamic filter engine, KPI calculator, and 7 Plotly chart builders with compatibility guards | `core/contracts.py`, `core/filter_engine.py`, `core/viz_engine.py`, `tests/test_analytics_bi.py` |
| `PROMPT-04` | Phase 4 | JSON report serialization, cross-dataset schema compatibility validator, and CSV export | `core/contracts.py`, `core/persistence.py`, `tests/test_persistence.py` |
| `PROMPT-05` | Phase 5 | Leak-free scikit-learn ML pipeline, chronological splitting, held-out diagnostics, and What-If inference | `core/contracts.py`, `core/ml_pipeline.py`, `tests/test_ml_pipeline.py` |
| `PROMPT-06` | Phase 6 | 4-Workspace Streamlit UI, session state manager, AppTest end-to-end suite (UC-01–UC-06), and README | `app.py`, `ui/*`, `tests/test_end_to_end.py`, `README.md` |
| `PROMPT-07` | Phase 7 | Executive Studio UI overhaul: custom theme, segmented nav, split-pane workspaces, and unified Plotly styling | `.streamlit/config.toml`, `app.py`, `ui/*` |
| `PROMPT-08` | Phase 8 | Replaced all UI emojis with offline Lucide SVG section headers and native Material icons | `ui/components/icons.py`, `app.py`, `ui/*`, `tests/test_end_to_end.py` |
| `PROMPT-09` | Phase 9 | UI chart & chrome polish: donut slice label layout, deduplicated pinned card titles, and dev chrome removal | `app.py`, `ui/workspace_canvas.py`, `ui/components/chart_theme.py` |
| `PROMPT-10` | Phase 10 | One-Click Auto-Dashboard, Smart Narrative engine, and self-contained interactive HTML executive report export | `core/auto_bi.py`, `core/html_exporter.py`, `ui/state_manager.py`, `ui/workspace_canvas.py`, `ui/workspace_reports.py`, `tests/test_auto_bi_and_html.py` |
| `PROMPT-11` | Phase 11 | Live Real-Time Streaming Dashboard Mode & Z-Score Anomaly Radar (`@st.fragment`) | `core/stream_engine.py`, `ui/state_manager.py`, `ui/workspace_canvas.py`, `ui/components/icons.py`, `tests/test_stream_engine.py` |
| `PROMPT-12` | Phase 12 | Leak-free AutoML hyperparameter tuning (`RandomizedSearchCV`) and model-agnostic Explainable AI (Permutation Importance + What-If Waterfall) | `core/contracts.py`, `core/ml_pipeline.py`, `core/xai_engine.py`, `ui/workspace_ml.py`, `ui/components/icons.py`, `tests/test_xai_and_automl.py` |
| `PROMPT-13` | Phase 13 | Natural Language "Talk to Your Data" Copilot (contract-only bilingual offline parser + optional Gemini fallback) | `core/nl_copilot.py`, `ui/workspace_canvas.py`, `ui/state_manager.py`, `ui/components/filter_sidebar.py`, `ui/components/icons.py`, `tests/test_nl_copilot.py` |
| `PROMPT-14` | Phase 14 | Interactive resizable & reorderable dashboard canvas with portable `col_span`/`height` layout persistence in JSON and HTML exports | `core/contracts.py`, `core/canvas_layout.py`, `core/html_exporter.py`, `ui/workspace_canvas.py`, `tests/test_canvas_layout.py` |
| `PROMPT-15` | Phase 15 | Global Studio Settings modal (`@st.dialog`), multi-provider Copilot (Offline/NVIDIA/Gemini/Claude), Dark/Light theme, and 8-hue high-contrast chart palette | `.streamlit/config.toml`, `app.py`, `core/nl_copilot.py`, `core/html_exporter.py`, `ui/state_manager.py`, `ui/workspace_canvas.py`, `ui/components/chart_theme.py`, `ui/components/icons.py`, `tests/test_nl_copilot.py` |
| `PROMPT-16` | Phase 16 | Bilingual EN / FR UI (`ui/i18n.py`) integrated into Studio Settings with persistent language state | `ui/i18n.py`, `ui/state_manager.py`, `app.py`, `ui/workspace_data.py`, `ui/workspace_canvas.py`, `ui/workspace_reports.py`, `ui/workspace_ml.py`, `ui/components/filter_sidebar.py`, `tests/test_i18n.py` |

---

### PROMPT-01: Scaffolding, Contracts, Data Ingestion & Auto-Profiler
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Scaffold the decoupled project architecture, define Pydantic v2 contracts, build pure-Python CSV/XLSX ingestion and profiling (`core/data_manager.py`), and generate 3 domain datasets (`retail_sales.csv`, `student_performance.xlsx`, `industrial_sensors.csv`).
- **Exact Prompt:**
  > Read `GEMINI.md` in the root directory first—every file you create must strictly obey all rules in that document.  
  > Task — Phase 1 (Scaffolding, Shared Contracts & Data Ingestion):  
  > 1. Scaffold the complete directory structure (`core/`, `ui/`, `ui/components/`, `data/`, `tests/`, `docs/`), a standard Python `.gitignore`, `requirements.txt` (pinning `streamlit`, `pandas`, `numpy`, `openpyxl`, `plotly`, `scikit-learn`, `pydantic`, `pytest`), and initialize `docs/prompt_traceability.md`.  
  > 2. Create `core/exceptions.py` defining our custom domain exceptions (`DatasetValidationError`, `EmptyDatasetError`, `IncompatibleSelectionError`, `MLConfigurationError`, `SchemaMismatchError`).  
  > 3. Create `core/contracts.py` using Pydantic v2 with the exact schemas: `CleaningStep`, `FilterSpec`, `KPISpec`, `ChartSpec`, `MLConfig`, `ReportConfig`, and `SessionStateContract`.  
  > 4. Implement `core/data_manager.py` (pure Python, zero Streamlit imports) with:  
  >   - `load_dataset(file_source, filename)`: loads `.csv` (handling UTF-8/Latin-1 encodings and delimiter detection) and `.xlsx` files safely, raising `EmptyDatasetError` or `DatasetValidationError` on corrupt/empty files.  
  >   - `detect_column_types(df)`: classifies each column into `'numeric'`, `'categorical'`, `'datetime'`, or `'boolean'`, safely parsing string timestamps into `datetime64` without crashing on mixed values.  
  >   - `profile_dataset(df, column_types)`: returns dataset-level stats (row count, column count, duplicate row count, memory in KB) and column-level metrics (logical type, missing count & %, unique count, min/max/mean/std/skew for numeric, top frequent values for categorical, and automated data-quality warnings).  
  > 5. Generate 3 realistic synthetic sample datasets in `data/` (`retail_sales.csv`, `student_performance.xlsx`, and `industrial_sensors.csv` with ISO timestamps, missing values, and duplicate rows so we can test cleaning and chronological splitting).  
  > 6. Write unit tests in `tests/conftest.py` and `tests/test_data_manager.py`, then run `pytest` to verify all tests pass across all 3 domain datasets.  
  > After running `pytest`, give me a brief summary of any edge cases handled so I can log `PROMPT-01` in `docs/prompt_traceability.md`.
- **Generated Output:**
  * Created `core/exceptions.py`, `core/contracts.py`, `core/data_manager.py`, `data/*`, and `tests/test_data_manager.py`.
- **Student Intervention & Debugging:**
  * **Bug Caught:** During initial `pytest` execution (exit code 1), Pandas 3.0's `pd.to_datetime(..., format="mixed")` misclassified alphanumeric ID strings like `"M-01"` as valid timestamps (interpreting `"M-01"` as month/day).
  * **Fix Applied:** Added a regex pre-filter (`DATE_SHAPE_PATTERN`) in `core/data_manager.py` before invoking `pd.to_datetime()`, ensuring domain IDs (`M-01`, `TXN-1000`, `v1.2`) and plain 4-digit years (`1999`) stay `categorical`/`numeric` rather than corrupting date filters.
- **Validation Evidence:**
  * Executed `pytest -v -W default` — **23 passed in 0.47s** with zero warnings across all 3 domain datasets.
- **Reflection:**
  * Learned that `pd.to_datetime(..., errors="coerce")` is overly permissive on short hyphenated strings in newer Pandas versions and requires structural regex validation first.
  
### PROMPT-02: Non-Destructive Data Cleaning Recipe Engine
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Implement a non-destructive, recipe-based cleaning engine (`core/data_cleaner.py`) supporting all 9 cleaning operations, before/after delta metrics, and strict `raw_df` immutability.
- **Exact Prompt:**
  > Read `GEMINI.md` and `core/contracts.py` before writing code.  
  > Task — Phase 2 (Non-Destructive Data Cleaning Recipe Engine):  
  > 1. Implement `core/data_cleaner.py` (pure Python, zero streamlit imports, zero `inplace=True`) using the `CleaningStep` contract from `core/contracts.py` and custom exceptions from `core/exceptions.py`:  
  >   - `apply_cleaning_step(df, step: CleaningStep) -> tuple[pd.DataFrame, dict]`: executes a single step on a copy of `df` and returns `(cleaned_df, step_report)` detailing rows removed, cells imputed, or invalid cast counts. Support all 9 operations in `CleaningStep`:  
  >     - `drop_duplicates`: removes exact duplicate rows across specified columns (or all columns if `step.columns` is empty).  
  >     - `drop_missing_rows`: drops rows with `NaN` in `step.columns` (or all columns if empty).  
  >     - `impute_mean`, `impute_median`, `impute_mode`, `impute_constant`: validates column compatibility (e.g., raises `IncompatibleSelectionError` if `impute_mean`/`impute_median` is applied to non-numeric columns or a 100% `NaN` column).  
  >     - `cast_numeric`, `cast_categorical`, `cast_datetime`: converts target columns cleanly, tracks how many non-null values failed conversion and became `NaN`, and includes that count in `step_report` warnings.  
  >   - `run_cleaning_recipe(raw_df, recipe: list[CleaningStep]) -> tuple[pd.DataFrame, list[dict]]`: sequentially executes a list of `CleaningStep` objects starting from `raw_df.copy()`, guaranteeing `raw_df` is never mutated.  
  >   - `compute_cleaning_delta(raw_df, cleaned_df) -> dict`: computes before/after summary metrics (row count delta, missing cell reduction %, duplicate count delta, and memory delta in KB) for UI delta cards.  
  > 2. Write comprehensive unit tests in `tests/test_data_cleaning.py` testing:  
  >   - Strict immutability of `raw_df` across multi-step recipes.  
  >   - Edge cases: imputing mean on a 100% `NaN` column, imputing mean on a text column, casting `"abc"` to numeric (verifying invalid cast warning counts), and recipes that drop 100% of rows (raising `EmptyDatasetError`).  
  >   - End-to-end cleaning recipes on `data/retail_sales.csv`, `data/student_performance.xlsx`, and `data/industrial_sensors.csv`.  
  > 3. Run `pytest -v` to verify Phase 1 + Phase 2 pass, and summarize any edge cases/fixes for `PROMPT-02` in `docs/prompt_traceability.md`.
- **Generated Output:**
  * Updated `CleaningOperation` in `core/contracts.py`, created `core/data_cleaner.py` (`apply_cleaning_step`, `run_cleaning_recipe`, `compute_cleaning_delta`), and created `tests/test_data_cleaning.py`.
- **Student Intervention & Debugging:**
  * **Edge Cases Enforced:** Verified Pandas 3.0 compatibility before finalizing: nullable `Int64` columns are upcast to `float64` prior to mean/median imputation to avoid `TypeError`, `CategoricalDtype` columns register unseen constant fill values before `fillna()`, and categorical casting uses `.where(series.isna(), ...)` so missing values are not converted into literal `"nan"` strings.
- **Validation Evidence:**
  * Executed `pytest -v -W default` across Phase 1 and Phase 2 — **39 passed in 0.82s** with zero warnings across all 3 domain datasets.
- **Reflection:**
  * Storing transformations as an ordered `CleaningStep` recipe rather than mutating DataFrames in place guarantees clean undo/redo behavior and exact before/after delta reporting without risking state corruption.
  
### PROMPT-03: Dynamic Filter Engine, KPI Calculator & 7 Plotly Chart Builders
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Implement pure-Python filtering (`core/filter_engine.py`), KPI metric aggregation, and all 7 Plotly chart builders (`core/viz_engine.py`) with automated compatibility guardrails.
- **Exact Prompt:**
  > Read `GEMINI.md` and `core/contracts.py` before writing code.  
  > Task — Phase 3 (Dynamic Filter Engine, KPI Calculator & 7 Plotly Chart Builders):  
  > 1. Implement `core/filter_engine.py` (pure Python, zero streamlit imports, zero `inplace=True`) using `FilterSpec` from `core/contracts.py`:  
  >   - `apply_filters(df: pd.DataFrame, filters: list[FilterSpec]) -> pd.DataFrame`: sequentially applies active filters on a copy of `df` supporting `categorical` (multi-select membership), `numeric_range` (`[min, max]` inclusive bounds), and `date_range` (`[start_date, end_date]` inclusive bounds).  
  >   - Validate that filter columns exist and match expected logical types (raising `IncompatibleSelectionError` on type/column mismatch). If a valid filter combination yields 0 matching rows, return an empty DataFrame cleanly without crashing (or flag empty result metadata) so the UI can display a helpful "0 records match current filters" notice.  
  >   - `get_filter_bounds(df: pd.DataFrame, column_types: dict[str, str]) -> dict`: returns dynamic UI metadata per column (unique sorted values for categorical/boolean, `(min, max)` floats for numeric, `(min_date, max_date)` ISO strings for datetime).  
  > 2. Implement `core/viz_engine.py` (pure Python, zero streamlit imports, returning Plotly `go.Figure` objects and structured dicts):  
  >   - `compute_kpi(df: pd.DataFrame, spec: KPISpec) -> dict`: computes `count`, `sum`, `mean`, `min`, `max`, and `std` safely (guarding against non-numeric columns on numeric aggregations with `IncompatibleSelectionError`, empty DataFrames, and `NaN`/`inf` outputs).  
  >   - `build_chart(df: pd.DataFrame, spec: ChartSpec, column_types: dict[str, str]) -> tuple[go.Figure, list[str]]`: builds interactive Plotly figures for all 7 required chart types (`bar`, `line`, `pie`, `scatter`, `histogram`, `box`, `heatmap`) with clean styling, readable axis labels/titles, and aggregations (`none`, `sum`, `mean`, `count`, `min`, `max`).  
  >   - Smart Compatibility Guardrails:  
  >     - Raise `IncompatibleSelectionError` with a clear explanation if required axes are missing or incompatible (e.g., `sum` aggregation on a categorical column, or `heatmap` with fewer than 2 numeric columns).  
  >     - For pie charts on categorical columns with `> 12` unique categories, automatically group smaller categories into `"Other"` and append an explanatory UX warning string to the returned warnings list.  
  > 3. Write comprehensive unit tests in `tests/test_analytics_bi.py` covering all 3 filter types, zero-row filter results, all 6 KPI aggregations, all 7 chart types (including high-cardinality pie grouping and invalid axis errors) across `data/retail_sales.csv`, `data/student_performance.xlsx`, and `data/industrial_sensors.csv`.  
  > 4. Run `pytest -v -W default` to verify Phase 1 + 2 + 3 pass, and summarize edge cases/safeguards for `PROMPT-03`.
- **Generated Output:**
  * Updated `FilterOperator` and `KPIAggregationType` in `core/contracts.py`, created `core/filter_engine.py` (`apply_filters`, `get_filter_bounds`), created `core/viz_engine.py` (`compute_kpi`, `build_chart`), and created `tests/test_analytics_bi.py`.
- **Student Intervention & Debugging:**
  * **Edge Cases & Fixes:** Caught and resolved a chart validation edge case during initial `pytest` execution (exit code 1) in `core/viz_engine.py`. Enforced automatic end-of-day (`23:59:59.999999`) extension on `YYYY-MM-DD` date bounds so inclusive date-range filters never drop afternoon/evening timestamps, and enforced automatic top-11 + `"Other"` grouping on Pie charts with `> 12` categories.
- **Validation Evidence:**
  * Executed `pytest -v -W default` across Phases 1, 2, and 3 — **52 passed in 2.31s** with zero warnings across all 3 domain datasets.
- **Reflection:**
  * Returning `(go.Figure, warnings)` from `build_chart` decouples analytical UX feedback (e.g., high-cardinality grouping notices) from Streamlit rendering logic while keeping the core engine 100% testable.
  
### PROMPT-04: JSON Report Persistence, Compatibility Validator & Data Export
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Implement deterministic JSON report serialization/deserialization (`core/persistence.py`), cross-dataset compatibility auditing with partial widget recovery (UC-04 & UC-06), and UTF-8 CSV export.
- **Exact Prompt:**
  > Read `GEMINI.md` and `core/contracts.py` before writing code.  
  > Task — Phase 4 (JSON Report Persistence, Compatibility Validator & Data Export):  
  > 1. Implement `core/persistence.py` (pure Python, zero streamlit imports, zero `inplace=True`) using `ReportConfig` from `core/contracts.py` and `SchemaMismatchError` / `DatasetValidationError` from `core/exceptions.py`:  
  >   - `serialize_report_config(report: ReportConfig) -> str`: serializes a `ReportConfig` (containing title, metadata, `expected_columns` mapping, `CleaningStep` recipe, `FilterSpec` list, `KPISpec` list, and `ChartSpec` list—with zero embedded row data) into pretty-printed, deterministic JSON.  
  >   - `deserialize_report_config(json_payload: str | bytes) -> ReportConfig`: parses and validates incoming JSON against the Pydantic `ReportConfig` schema, raising `DatasetValidationError` with a clear explanation if the JSON is malformed or missing required schema fields.  
  >   - `validate_report_compatibility(report: ReportConfig, df: pd.DataFrame, column_types: dict[str, str]) -> dict`: checks every referenced column across `cleaning_recipe`, `filters`, `kpis`, and `charts` against the currently loaded dataset (`df` and `column_types`), returning a structured report:  
  >     - `is_compatible`: `bool`  
  >     - `missing_columns`: `list[str]` (columns expected by the report but absent in `df`)  
  >     - `type_mismatches`: `list[dict]` (columns present in `df` whose logical type conflicts with the report's `expected_columns` or spec requirements, e.g., numeric KPI on a categorical column)  
  >     - `valid_kpis`: `list[KPISpec]` and `valid_charts`: `list[ChartSpec]` (partial-recovery subsets that can still render safely even if one chart's column is missing)  
  >     - `warnings`: `list[str]` (human-readable diagnostic messages explaining exactly which items were skipped or need reconfiguration)  
  >   - `export_dataframe_csv(df: pd.DataFrame) -> bytes`: exports cleaned data, filtered records, or ML prediction tables to UTF-8 CSV bytes safely.  
  > 2. Write comprehensive unit tests in `tests/test_persistence.py` covering:  
  >   - Round-trip JSON serialization and deserialization (`ReportConfig` -> JSON -> `ReportConfig`) verifying zero embedded dataset rows.  
  >   - Reloading a report onto the exact same dataset (100% compatible).  
  >   - Cross-domain mismatch testing (e.g., saving a report configured on `data/retail_sales.csv` and validating it against `data/student_performance.xlsx`), verifying graceful `missing_columns`, `type_mismatches`, partial recovery (`valid_kpis` / `valid_charts`), and clear warnings without crashing (UC-04 & UC-06).  
  >   - Malformed JSON / invalid schema handling (`DatasetValidationError`).  
  > 3. Run `pytest -v -W default` to verify Phases 1 + 2 + 3 + 4 pass, and summarize edge cases/safeguards for `PROMPT-04`.
- **Generated Output:**
  * Enhanced `ReportConfig` in `core/contracts.py` (`expected_columns`, `metadata`, `extra="forbid"`), created `core/persistence.py` (`serialize_report_config`, `deserialize_report_config`, `validate_report_compatibility`, `export_dataframe_csv`), and created `tests/test_persistence.py`.
- **Student Intervention & Debugging:**
  * **Safeguards Enforced:** Enforced `ConfigDict(extra="forbid")` on `ReportConfig` so arbitrary or corrupted JSON keys fail fast with `DatasetValidationError`, and designed `validate_report_compatibility()` to isolate incompatible items into `missing_columns` and `type_mismatches` while returning recoverable `valid_kpis` and `valid_charts` so partially compatible reports render safely without crashing.
- **Validation Evidence:**
  * Executed `pytest -v -W default` across Phases 1–4 — **68 passed in 2.56s** with zero warnings, including cross-domain reload tests between `retail_sales.csv` and `student_performance.xlsx`.
- **Reflection:**
  * Separating configuration metadata (`ReportConfig`) from raw row data makes reports portable across datasets and allows graceful partial recovery when column schemas differ.
  
### PROMPT-05: Leak-Free Machine Learning Workbench & What-If Inference
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Build a leak-free `scikit-learn` pipeline engine (`core/ml_pipeline.py`) supporting all 4 mandatory algorithms (`LinearRegression`, `LogisticRegression`, `SVC`, `GaussianNB`) plus `RandomForest`, chronological time-series splitting, held-out evaluation diagnostics, and single-row What-If inference.
- **Exact Prompt:**
  > Read `GEMINI.md` and `core/contracts.py` before writing code.  
  > Task — Phase 5 (Leak-Free Machine Learning Workbench & What-If Inference):  
  > 1. Implement `core/ml_pipeline.py` (pure Python, zero streamlit imports, zero `inplace=True`) using `MLConfig` from `core/contracts.py` and `MLConfigurationError` / `EmptyDatasetError` from `core/exceptions.py`:  
  >   - `validate_ml_config(df: pd.DataFrame, config: MLConfig, column_types: dict[str, str]) -> list[str]`:  
  >     - Validates that `target_col` and all `feature_cols` exist in `df` and `target_col` is not in `feature_cols`.  
  >     - For regression, verifies `target_col` is numeric (raising `MLConfigurationError` if categorical/boolean/datetime).  
  >     - For classification, verifies `target_col` is categorical or boolean (or low-cardinality discrete) with at least 2 distinct classes, and validates `positive_class` for binary classification (defaulting cleanly if omitted).  
  >     - If `df` contains a datetime column and `config.split_strategy == "random"`, returns a proactive UX warning recommending `"chronological"` split to avoid temporal look-ahead bias (and raises `MLConfigurationError` if `split_strategy == "chronological"` is selected without a valid `datetime_col`).  
  >   - `build_preprocessor(feature_cols: list[str], column_types: dict[str, str]) -> ColumnTransformer`:  
  >     - Numeric features: `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`.  
  >     - Categorical/boolean features: `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])` (strictly `sparse_output=False` so `GaussianNB` never fails on sparse matrices).  
  >   - `train_and_evaluate(df: pd.DataFrame, config: MLConfig, column_types: dict[str, str]) -> dict`:  
  >     - Drops rows where `target_col` is `NaN`, checks minimum observation count (raising `MLConfigurationError` if `< 10` valid rows).  
  >     - Splits `X, y` before fitting any preprocessing: supports reproducible `train_test_split(..., test_size=config.test_size, random_state=config.random_seed)` (with stratification when safe for classification) and chronological split (sorting by `config.datetime_col` ascending and slicing `iloc[:split_idx]` / `iloc[split_idx:]`).  
  >     - Instantiates the selected model (`LinearRegression`, `LogisticRegression(max_iter=1000, random_state=seed)`, `SVC(probability=True, random_state=seed)`, `GaussianNB`, and optional `RandomForestRegressor`/`RandomForestClassifier(random_state=seed)`) inside a single `sklearn.pipeline.Pipeline([("preprocessor", preprocessor), ("model", estimator)])` and calls `.fit(X_train, y_train)` strictly on training data.  
  >     - Evaluates strictly on `X_test, y_test`:  
  >       - Regression: computes `mae`, `rmse`, `r2`, builds Plotly `go.Figure` plots for `actual_vs_predicted` (with ideal $y=x$ reference line) and residuals scatter, and includes metric explanations/limitations.  
  >       - Classification: computes `accuracy`, `precision`, `recall`, `f1` (explicitly respecting `positive_class` for binary targets and weighted average for multiclass), builds a Plotly `go.Figure` `confusion_matrix` heatmap, and includes metric explanations/limitations.  
  >     - Builds a `predictions_df` (`X_test` + actual + predicted + class probabilities if classification) ready for CSV export, and returns the fitted pipeline, metrics, figures, `predictions_df`, `feature_metadata` (min/max/median for numeric features and unique categories/mode for categorical features to power the UI What-If Simulator), and warnings.  
  >   - `predict_single_instance(fitted_pipeline: Pipeline, input_values: dict[str, Any]) -> dict`: runs single-row inference for the interactive What-If Simulator, returning predicted target and class probabilities (if classification).  
  > 2. Write comprehensive unit tests in `tests/test_ml_pipeline.py` testing:  
  >   - All 4 mandatory algorithms (`linear_regression`, `logistic_regression`, `svc`, `naive_bayes`) + `random_forest` across `data/retail_sales.csv`, `data/student_performance.xlsx`, and `data/industrial_sensors.csv` (including chronological split on `industrial_sensors.csv`).  
  >   - Zero data leakage verification (confirming `StandardScaler.mean_` matches `X_train` mean, not full `X` mean).  
  >   - Edge cases: target in features, regression on text target, single-class test split after chronological slicing, `GaussianNB` with categorical features (`sparse_output=False`), and `predict_single_instance` What-If inference.  
  > 3. Run `pytest -v -W default` to verify Phases 1–5 pass, and summarize edge cases/safeguards for `PROMPT-05`.
- **Generated Output:**
  * Enhanced `MLConfig` in `core/contracts.py` (`positive_class`, `random_seed` alias), created `core/ml_pipeline.py` (`validate_ml_config`, `build_preprocessor`, `train_and_evaluate`, `predict_single_instance`), and created `tests/test_ml_pipeline.py`.
- **Student Intervention & Debugging:**
  * **Edge Cases & Fixes:** Caught and resolved two critical framework interactions: (1) Pandas 3.0 `StringDtype`/`Int64` `pd.NA` values trigger `TypeError: boolean value of NA is ambiguous` inside scikit-learn 1.9's `SimpleImputer` and `OneHotEncoder`, solved via stateless normalization to `float64`/`object` with `np.nan` prior to splitting; (2) enforced `OneHotEncoder(sparse_output=False)` so `GaussianNB` never fails on sparse matrices, plus post-split single-class guards for chronological slicing.
- **Validation Evidence:**
  * Executed `pytest -v -W default` across Phases 1–5 — **77 passed in 5.15s** across all 3 domain datasets, including explicit verification that `StandardScaler.mean_` matches `X_train` rather than the full dataset.
- **Reflection:**
  * Encapsulating imputation, scaling, and encoding inside `sklearn.pipeline.Pipeline` + `ColumnTransformer` fitted exclusively on `X_train` prevents data leakage and allows seamless single-row inference in the What-If simulator.
  
### PROMPT-06: Streamlit UI Workspaces, End-to-End Tests & README
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Assemble the 4-workspace Streamlit studio (`app.py`, `ui/*`), state management with dataset-switch resets (`UC-06`), end-to-end integration tests (`UC-01`–`UC-06`), and project documentation (`README.md`).
- **Exact Prompt:**
  > Read `GEMINI.md` and all modules in `core/` before writing code.  
  > Task — Phase 6 (Streamlit UI Workspaces, End-to-End Tests & README):  
  > 1. Implement `ui/state_manager.py`:  
  >   - Initializes and manages `SessionStateContract` alongside `raw_df`, `cleaned_df`, `filtered_df`, `column_types`, `dataset_profile`, and `ml_result` inside `st.session_state`.  
  >   - Implements `reset_on_new_dataset(...)` so uploading or switching datasets cleanly clears incompatible filters, cleaning steps, KPIs, charts, and trained ML models (`UC-06`).  
  > 2. Implement reusable UI components in `ui/components/`:  
  >   - `ui/components/kpi_cards.py`: renders styled KPI cards and before/after cleaning delta badges.  
  >   - `ui/components/filter_sidebar.py`: dynamically generates multi-select categorical filters, numeric range sliders, and date range pickers from `get_filter_bounds(...)`, with a one-click Reset Filters button and filtered CSV export.  
  > 3. Implement the 4 sleek, Power BI-inspired workspaces in `ui/` (catching all `PyBIError` subclasses with `st.error`/`st.warning` so zero unhandled tracebacks ever reach the user):  
  >   - `ui/workspace_data.py` (Workspace 1 — Data Hub & Cleaning Recipe): File uploader (`.csv`/`.xlsx`) + quick-load buttons for the 3 sample datasets in `data/`, dataset profiling overview & quality warnings, interactive column type overrides, non-destructive Cleaning Recipe builder (add/remove/toggle `CleaningStep` items), Before/After Delta Diff cards, and Cleaned CSV export.  
  >   - `ui/workspace_canvas.py` (Workspace 2 — Visual Explorer & Interactive Dashboard): Dynamic filter bar/sidebar, interactive KPI builder & live KPI strip, and interactive single/multi-chart visual explorer supporting all 7 chart types (`bar`, `line`, `pie`, `scatter`, `histogram`, `box`, `heatmap`) with educational UX badges when high-cardinality pie grouping or compatibility rules trigger.  
  >   - `ui/workspace_reports.py` (Workspace 3 — Portable JSON Report Builder): Manage configured KPIs and charts (edit title, reorder, delete), export portable row-free JSON `ReportConfig`, upload/reload JSON reports onto the active dataset with live `validate_report_compatibility(...)` diagnostics (showing missing columns, type mismatches, and partial-recovery import), and export underlying filtered data.  
  >   - `ui/workspace_ml.py` (Workspace 4 — Guided ML Workbench & What-If Simulator): Task & target/feature selector (blocking target from features), split configuration (proactively alerting when a datetime column is detected so the user can choose chronological split), single-model training or Multi-Model Arena comparison across compatible algorithms (`LinearRegression`, `LogisticRegression`, `SVC`, `GaussianNB`, `RandomForest`), held-out metrics + explanations/limitations, Plotly diagnostic plots (Actual vs Predicted, Residuals, Confusion Matrix), held-out predictions CSV download, and the interactive What-If Prediction Simulator generated dynamically from `feature_metadata`.  
  > 4. Implement `app.py`: sets wide page config, clean custom CSS styling, top studio header with active dataset badge & row/column counters, and clean 4-workspace navigation (`1. Data & Prep`, `2. Visual Canvas`, `3. Report Builder`, `4. ML Studio`).  
  > 5. Write end-to-end integration tests in `tests/test_end_to_end.py` verifying full user journeys (`UC-01` through `UC-06`) across `data/retail_sales.csv`, `data/student_performance.xlsx`, and `data/industrial_sensors.csv`, and write a comprehensive `README.md` with exact installation, launch (`streamlit run app.py`), testing (`pytest`), and architecture documentation.  
  > 6. Run `pytest -v` and verify `streamlit run app.py` starts cleanly without import or syntax errors.
- **Generated Output:**
  * Created `ui/state_manager.py`, `ui/components/kpi_cards.py`, `ui/components/filter_sidebar.py`, `ui/workspace_data.py`, `ui/workspace_canvas.py`, `ui/workspace_reports.py`, `ui/workspace_ml.py`, `app.py`, `tests/test_end_to_end.py`, and `README.md`.
- **Student Intervention & Debugging:**
  * **Architectural & Compatibility Verification:** Audited Streamlit 1.58 widget signatures before assembly, verified zero `inplace=True` calls across `core/`, `ui/`, and `app.py`, and added headless `streamlit.testing.v1.AppTest` integration tests verifying navigation and full `SessionStateContract` resets upon dataset switching.
- **Validation Evidence:**
  * Executed `pytest -v -W default` across Phases 1–6 — **80 passed in 6.44s** across all 3 domain datasets (`retail_sales.csv`, `student_performance.xlsx`, `industrial_sensors.csv`), plus verified clean headless startup via `streamlit run app.py --server.headless true`.
- **Reflection:**
  * Keeping 100% of business logic inside pure-Python `core/` modules made wiring the 4 Streamlit workspaces clean and enabled automated end-to-end testing via `AppTest`.
### PROMPT-07: Executive Studio UI & UX Overhaul
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Upgrade the presentation layer (`.streamlit/config.toml`, `app.py`, `ui/*`) to a cohesive dark-slate/electric-blue studio design with split-pane workspaces and unified Plotly theming without modifying any `core/` modules.
- **Exact Prompt:**
  > Read GEMINI.md, app.py, and all files in ui/. Do NOT modify any files inside core/—keep all business logic 100% intact.
  > Task — Phase 7 (Executive Studio UI & UX Overhaul):
  > Upgrade the visual design, typography, color system, and workspace layouts across .streamlit/config.toml, app.py, and ui/ so PyBI Studio looks like a modern, executive BI & ML web application (inspired by Linear, Vercel, and Power BI):
  > 1. Custom Theme & Global Design System (.streamlit/config.toml + app.py CSS):
  >   - Create .streamlit/config.toml replacing Streamlit's default red accent with a cohesive dark slate & electric blue/cyan palette (primaryColor="#3B82F6", backgroundColor="#090D16", secondaryBackgroundColor="#111827", textColor="#F3F4F6").
  >   - Inject clean CSS in app.py refining typography, subtle 1px solid rgba(255, 255, 255, 0.08) card borders, softer rounded corners (10px), cleaner metric typography, tighter vertical padding, and styled st.tabs / pill buttons.
  >   - Replace the st.radio workspace switcher in app.py with st.segmented_control (since we are on Streamlit 1.58) styled as a sleek full-width studio navigation bar (1. Data & Prep, 2. Visual Canvas, 3. Report Builder, 4. ML Studio).
  > 2. Unified Plotly Chart Styling (ui/components/chart_theme.py):
  >   - Create a lightweight UI helper style_figure_for_ui(fig) called in ui/ before st.plotly_chart(...) that sets paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.45)", crisp subtle gridlines, clean Inter/sans-serif font colors, and cohesive modern color palettes so every chart blends seamlessly into its card container.
  > 3. Split-Pane Studio Layouts & Micro-Polish Across Workspaces:
  >   - ui/workspace_data.py: Wrap the top 5 dataset profile metrics (Rows, Columns, Duplicates, Missing Cells, Memory) in matching bordered cards (st.container(border=True)). Arrange the Add Cleaning Step form and Active Recipe & Before/After Delta Cards side-by-side (st.columns([1.05, 1.35])), and fix ↓ -0.0% reduced in ui/components/kpi_cards.py so zero change displays cleanly as 0.0% reduced.
  >   - ui/workspace_canvas.py: Use an asymmetric 2-column studio layout (st.columns([1, 2.2], gap="large")): place compact KPI & Chart Builders (organized with st.tabs(["+ Add Chart", "+ Add KPI"])) on the left, and render the Executive KPI Strip + Live Preview & Saved Dashboard Grid (2 charts per row) on the right so users build and inspect dashboards side-by-side without scrolling.
  >   - ui/workspace_ml.py: Use an asymmetric 2-column workbench layout (st.columns([1, 2.2], gap="large")): place Experiment Setup on the left, and render Held-Out Metrics, Diagnostic Plots (2-column side-by-side for Actual vs. Predicted and Residuals), Leaderboard, and the Interactive What-If Simulator on the right. Format regression What-If predictions cleanly (f"{pred:,.4f}" or f"{pred:,.2f}") inside a highlighted result card instead of raw 14-decimal floats.
  > 4. Verification:
  >   - Run pytest -v (confirming all 80 existing tests including AppTest end-to-end tests still pass) and verify streamlit run app.py launches cleanly with zero errors. Summarize the UI upgrades so I can log PROMPT-07 in docs/prompt_traceability.md.
- **Generated Output:**
  - Created `.streamlit/config.toml` and `ui/components/chart_theme.py`, updated `app.py` with `st.segmented_control` workspace navigation and global CSS, and refactored `ui/workspace_data.py`, `ui/workspace_canvas.py`, and `ui/workspace_ml.py` into asymmetric split-pane layouts.
- **Student Intervention & Debugging:**
  - **Architectural Isolation:** Verified zero modifications inside `core/` during the UI refactor, fixed double-negative delta formatting (`0.0% reduced`), wrapped profile metrics in bordered containers, and formatted What-If regression outputs inside a highlighted result card.
- **Validation Evidence:**
  - Re-ran `pytest -v` (all 80 unit and `AppTest` end-to-end tests passed) and verified all 4 workspaces visually in the browser.
- **Reflection:**
  - Strict decoupling between `core/` and `ui/` allowed a complete visual and layout overhaul in a single pass with zero regressions in data cleaning, BI filtering, or ML pipelines.
### PROMPT-08: Monochrome Vector Iconography Overhaul (Lucide + Material)
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Replace 100% of Unicode emojis across `app.py` and `ui/` with offline monochrome Lucide SVGs (`ui/components/icons.py`) and native Streamlit `:material/...:` widget icons while leaving `core/` untouched.
- **Exact Prompt:**
  > Read GEMINI.md, app.py, and all files inside ui/. Do NOT modify any files inside core/.
  >
  > Task — Phase 8 (Visual Polish Step 1: Replace All Emojis with Lucide & Material Vector Icons):
  >
  > Audit app.py and every file in ui/ (ui/workspace_data.py, ui/workspace_canvas.py, ui/workspace_reports.py, ui/workspace_ml.py, ui/components/kpi_cards.py, ui/components/filter_sidebar.py, ui/components/chart_theme.py) and replace 100% of emojis with professional monochrome vector icons:
  >
  > 1. Create ui/components/icons.py:
  > - Define a clean dictionary of lightweight, inline Lucide SVG icons (width="18", height="18", stroke="currentColor", stroke-width="1.8", fill="none") for structural headers and badges: brand_zap / layers (studio logo), database (dataset ingestion & active dataset pill), search_check / scan (profiling & quality audit), sparkles / wand (non-destructive cleaning recipe), table (data preview), sliders (dynamic slicers), activity (executive KPI strip), bar_chart (visual explorer & chart preview), folder_kanban (manage dashboard items), upload / download (import/export), cpu / brain_circuit (ML experiment setup & arena), gauge / target (held-out evaluation), and flask_conical / compass (What-If prediction simulator).
  > - Provide a helper section_header(icon_name: str, title: str, subtitle: str | None = None) that renders a flex-aligned SVG icon + clean title (with subtle muted icon tint #60A5FA or #9CA3AF) via st.markdown(..., unsafe_allow_html=True) so section titles look like a modern SaaS app instead of raw emoji st.subheader strings.
  >
  > 2. Use Native :material/<name>: Icons on All Interactive Streamlit Widgets:
  > - Replace emojis inside st.button(...), st.download_button(...), st.expander(...), st.tabs(...), st.info(...), and st.warning(...) with Streamlit's native icon=":material/..." parameter or :material/...: markdown syntax:
  >   - Sample dataset buttons: :material/storefront: (Retail Sales), :material/school: (Student Perf), :material/sensors: (Sensor Stream)
  >   - Action buttons: :material/add: (Add Step to Recipe), :material/push_pin: (Pin Chart to Dashboard), :material/download: (Download CSV/JSON), :material/restart_alt: (Reset Filters), :material/play_arrow: (Train & Evaluate)
  >   - Expanders & notices: :material/tune: (Override Column Types), :material/warning: (Data Quality Warnings), :material/info: (Metric Definitions & Limitations), :material/schedule: (Temporal column notice)
  >
  > 3. Verify Zero Emojis & Test Integrity:
  > - Run a search across app.py and ui/ to confirm zero Unicode emojis remain in any UI string.
  > - If tests/test_end_to_end.py references any button label that previously included an emoji, update those test assertions cleanly.
  > - Run pytest -v and verify all 80 tests pass.
- **Generated Output:**
  - Created `ui/components/icons.py` (`section_header()` helper and inline Lucide SVG icons), updated `app.py` and all workspace/component modules in `ui/`, and updated button label assertions in `tests/test_end_to_end.py`.
- **Student Intervention & Debugging:**
  - **Zero-Dependency Verification:** Confirmed zero remaining Unicode emojis across `app.py` and `ui/`, and verified that inline SVGs + native `:material/...:` icons work offline without external CDN links.
- **Validation Evidence:**
  - Executed `pytest -v` (all 80 unit and `AppTest` integration tests passed) and verified all 4 workspaces visually in the browser.
- **Reflection:**
  - Using inline Lucide SVGs for structural headers alongside native Material icons on interactive widgets creates a unified SaaS visual language with zero runtime network dependencies.
### PROMPT-09: Pinned Card Title Deduplication, Donut Chart Layout & Chrome Cleanup
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Resolve visual overlap on high-cardinality pie/donut charts, eliminate duplicate titles inside pinned dashboard cards, and hide Streamlit's default developer deploy button while keeping `core/` untouched.
- **Exact Prompt:**
  > Read GEMINI.md, app.py, and ui/. Do NOT modify any files inside core/.
  > Task — Phase 9 (Visual Polish: Donut Label Fix, Native Card Titles & Dev Chrome Cleanup):
  > 1. Hide Dev Chrome (app.py): Hide [data-testid="stAppDeployButton"] via CSS while keeping the sidebar toggle cleanly styled.
  > 2. Clean Pinned Card Headers (ui/workspace_canvas.py & ui/components/chart_theme.py): When rendering pinned dashboard cards that already show the title in the card header, clear fig.layout.title.text so the title isn't repeated twice inside the same card.   
  > 3. Fix High-Cardinality Pie/Donut Label Overlap (ui/components/chart_theme.py): Style pie traces with hole=0.45, textposition="inside", insidetextorientation="radial", textinfo="percent", and a right-aligned vertical legend (x=1.02, y=0.5) so small slice percentages never collide with legend items.   
  > 4. Verify: Run pytest -v and confirm all 80 tests pass.
- **Generated Output:**
  - Updated `app.py` CSS to hide `[data-testid="stAppDeployButton"]`, updated `ui/workspace_canvas.py` to suppress inner Plotly titles on pinned dashboard cards, and updated `ui/components/chart_theme.py` to style `pie` traces as donuts (`hole=0.45`, `textposition="inside"`, `insidetextorientation="radial"`) with a right-aligned vertical legend (`x=1.02`, `y=0.5`).
- **Student Intervention & Debugging:**
  - **Visual Audit & Isolation:** Identified duplicate card/plot titles and legend-to-percentage label collisions during live browser inspection of `2. Visual Canvas` and isolated all fixes strictly within `app.py` and `ui/`.
- **Validation Evidence:**
  - Executed `pytest -v` (all 80 unit and `AppTest` integration tests passed) and verified the updated chart cards and donut layout visually in the browser.
- **Reflection:**
  - Moving slice percentages inside donut segments with a right-aligned vertical legend prevents label collisions on grouped high-cardinality distributions (`top 11 + Other`).
### PROMPT-10: One-Click Auto-Dashboard, Smart Narrative & Interactive HTML Report Export
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Build a pure-Python Auto-BI & Smart Narrative engine (`core/auto_bi.py`) and a self-contained offline dark-mode HTML report exporter (`core/html_exporter.py`), wired into `2. Visual Canvas` and `3. Report Builder`.
- **Exact Prompt:**
  > Read GEMINI.md, core/contracts.py, core/viz_engine.py, core/persistence.py, ui/workspace_canvas.py, ui/workspace_reports.py, and ui/components/icons.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded domain column names, and zero Unicode emojis in ui/—use Lucide SVGs and :material/...: icons only).
  > Task — Phase 10 (One-Click Auto-Dashboard, Smart Narrative & Interactive HTML Report Export):
  > 1. Create core/auto_bi.py (Pure Python, Zero Streamlit Imports):
  >   - generate_auto_dashboard(df: pd.DataFrame, column_types: dict[str, str]) -> dict:
  >     - Dynamically inspects any dataset's logical types, variance, cardinality, missingness, and numeric correlations (strictly excluding high-cardinality ID-like columns where nunique / len(df) > 0.85 from categorical grouping).
  >     - Generates up to 3 high-value KPISpec objects (e.g., total row count, primary numeric measure sum or mean, secondary numeric measure mean or max).
  >     - Generates up to 4 complementary, guaranteed-valid ChartSpec objects tailored to the dataset's structure (prioritizing: 1. a line time-series trend if a datetime + numeric pair exists; 2. a bar breakdown of the highest-variance numeric column by the cleanest low-cardinality categorical column; 3. a scatter plot of the strongest correlated numeric pair with |r| >= 0.25; 4. a histogram or box distribution of the primary numeric column, or a heatmap if >= 3 numeric columns exist).
  >     - Validates every generated ChartSpec against build_chart(...) before returning so 100% of auto-generated charts are guaranteed to render without errors.
  >   - generate_smart_narrative(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
  >     - Computes deterministic, domain-agnostic executive insights (3 to 5 concise bullet strings): dataset scale & completeness, dominant category share on the primary numeric measure (e.g., "'Office' accounts for 31.4% of total_revenue"), strongest positive/negative Pearson correlation pair (with exact r value), and notable numeric skew or outlier spread.
  >     - Handles small, sparse, or all-categorical datasets gracefully without crashing.
  > 2. Create core/html_exporter.py (Pure Python, Zero Streamlit Imports):
  >   - build_interactive_html_report(report_title: str, author_notes: str, dataset_name: str, filtered_df: pd.DataFrame, column_types: dict[str, str], kpis: list[KPISpec], charts: list[ChartSpec], narrative: list[str], cleaning_delta: dict | None = None, ml_summary: dict | None = None) -> bytes:
  >     - Compiles a single, self-contained, dark-mode HTML executive report (#090D16 background, #111827 cards, #3B82F6 accents, clean Inter/sans-serif typography) containing:
  >       - Report header (title, author/notes, dataset name, active row/column count, UTC timestamp).
  >       - Smart Narrative executive takeaways card.
  >       - KPI metric strip (computed via compute_kpi(...)).
  >       - Optional Before/After Cleaning Delta summary (if cleaning steps were applied).
  >       - All pinned Plotly charts embedded as interactive HTML (fig.to_html(full_html=False, include_plotlyjs=...), including Plotly.js once in the document so charts remain 100% zoomable and hoverable offline in any browser).
  >       - Optional ML Model Summary / Leaderboard table (if an ML experiment has been run in the session).
  >     - Safely HTML-escapes all user-supplied text (report_title, author_notes, dataset_name, column names) and returns UTF-8 encoded bytes.
  > 3. Wire into the UI (ui/workspace_canvas.py & ui/workspace_reports.py):
  >   - In ui/workspace_canvas.py: Add a prominent "Auto-Generate Dashboard" primary button (icon=":material/auto_awesome:") at the top of the workspace (or Studio Controls) that runs generate_auto_dashboard(...), populates st.session_state KPIs and pinned charts, and renders a sleek Smart Narrative card (using section_header("sparkles", "Executive Narrative")) above the Dashboard Grid.
  >   - In ui/workspace_reports.py: Add a "Download Interactive HTML Report (.html)" button (icon=":material/html:" or :material/article:) alongside the existing .json and .csv download buttons so users can export the full interactive dark-mode executive report in one click.
  > 4. Unit Tests & Verification:
  >   - Create tests/test_auto_bi_and_html.py testing generate_auto_dashboard, generate_smart_narrative, and build_interactive_html_report across all 3 domain datasets (data/retail_sales.csv, data/student_performance.xlsx, data/industrial_sensors.csv) plus edge cases (all-categorical DataFrame, 0-row filtered DataFrame, XSS/HTML escaping in report titles).
  >   - Run pytest -v to confirm all existing 80 tests + all new Phase 10 tests pass, verify zero Unicode emojis in ui/ and app.py, and summarize the results for PROMPT-10
- **Generated Output:**
  - Created `core/auto_bi.py` (`generate_auto_dashboard`, `generate_smart_narrative`) and `core/html_exporter.py` (`build_interactive_html_report`), wired the Auto-Generate Dashboard button, Executive Narrative card, and HTML download button into `ui/state_manager.py`, `ui/workspace_canvas.py`, and `ui/workspace_reports.py`, and added 8 tests in `tests/test_auto_bi_and_html.py`.
- **Student Intervention & Debugging:**
  - **Safeguards & Test Fixes:** Filtered high-cardinality ID columns (`nunique / len(df) > 0.85`) and sequential integer IDs so auto-generated charts never group by identifiers; pre-validated every generated `KPISpec` and `ChartSpec` through `compute_kpi`/`build_chart`; embedded Plotly.js once (`include_plotlyjs=True` on first chart, `False` thereafter) for compact offline interactivity; enforced `html.escape(..., quote=True)` against XSS payloads; and resolved an initial HTML exporter test assertion failure during `pytest`.
  - **Visual & HTML Export Audit:** Inspected the exported `.html` report in a browser and caught three rendering issues: solid-black Plotly traces on dark cards, horizontal chart overflow with clipped heatmap labels, and an inconsistent primary-blue `.html` download button. Directed a targeted fix in `core/html_exporter.py` (`plotly_dark` template, bright `colorway`, `automargin=True`, responsive sizing, and `min-width: 0; overflow: hidden;`) and switched the download button in `ui/workspace_reports.py` to `type="secondary"`.
- **Validation Evidence:**
  - Executed `pytest -v` — **88 passed in 7.18s** across all 3 domain datasets (`retail_sales.csv`, `student_performance.xlsx`, `industrial_sensors.csv`) plus all-categorical, sparse, 0-row, and XSS edge cases; confirmed 0 Unicode emojis in `ui/` and `app.py` and 0 `inplace=True` occurrences.
- **Reflection:**
  - Combining heuristic chart/KPI synthesis with single-file interactive HTML export lets non-programmers go from raw CSV upload to a shareable, offline executive brief in two clicks.
### PROMPT-11: Live Real-Time Streaming Dashboard Mode & Anomaly Radar
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Build a pure-Python sliding-window telemetry and Z-score anomaly detection engine (`core/stream_engine.py`) wired into a real-time `@st.fragment(run_every=1.0)` viewport in `2. Visual Canvas`.
- **Exact Prompt:**
  > Read GEMINI.md, core/contracts.py, ui/state_manager.py, ui/workspace_canvas.py, ui/components/chart_theme.py, and ui/components/icons.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded column names, and zero Unicode emojis in ui/—use Lucide SVGs and :material/...: icons only).
  > Task — Phase 11 (Live Real-Time Streaming Dashboard Mode & Anomaly Radar):
  > 1. Create core/stream_engine.py (Pure Python, Zero Streamlit Imports):
  >   - prepare_stream_frame(df: pd.DataFrame, column_types: dict[str, str], time_col: str | None = None) -> pd.DataFrame:
  >     - Returns a clean copy of df sorted chronologically by time_col (or the first detected datetime column if time_col is None). If no datetime column exists, preserves row order and adds a non-destructive sequential index for x-axis plotting.
  >   - slice_stream_window(stream_df: pd.DataFrame, cursor: int, window_size: int) -> pd.DataFrame:
  >     - Returns the active sliding window stream_df.iloc[max(0, cursor - window_size):cursor].copy() safely bounded to [0, len(stream_df)].
  >   - detect_stream_anomalies(window_df: pd.DataFrame, metric_col: str, z_threshold: float = 2.5) -> dict:
  >     - Computes rolling/window statistics (mean, std, latest_value, latest_zscore) on metric_col (handling NaN, < 5 valid rows, or std == 0 gracefully without division-by-zero).
  >     - Identifies rows where |z| >= z_threshold and returns {"anomaly_count": int, "latest_is_anomaly": bool, "latest_value": float | None, "latest_zscore": float | None, "window_mean": float | None, "window_std": float | None, "upper_bound": float | None, "lower_bound": float | None, "anomaly_positions": list[int], "anomaly_rows": pd.DataFrame}.
  >   - build_live_stream_figure(window_df: pd.DataFrame, x_col: str | None, metric_col: str, anomaly_result: dict) -> go.Figure:
  >     - Builds an interactive Plotly figure showing the live scrolling metric line, subtle dashed upper_bound / lower_bound threshold lines, and bright amber/red markers (#EF4444) highlighting detected anomaly spikes.
  > 2. Wire Live Streaming into ui/state_manager.py & ui/workspace_canvas.py:
  >   - In ui/state_manager.py: Initialize stream state keys (stream_enabled, stream_running, stream_cursor, stream_window_size, stream_batch_size, stream_z_threshold) and reset them cleanly inside reset_on_new_dataset(...).
  >   - In ui/workspace_canvas.py:
  >     - Add a clean "Live Stream Mode" toggle (st.toggle("Live Stream Mode", ...) or tab) in 2. Visual Canvas so users can switch between the standard Dashboard Grid and the Live Telemetry Stream at any time.
  >     - When enabled, render a compact stream control bar: Metric selector (any numeric column), Time/X-Axis selector (auto-picking the first datetime column if available), Window Size slider (default 40), Rows/Tick slider (default 3), Z-Score Threshold slider (default 2.5), and Start / Pause / Reset buttons (:material/play_arrow:, :material/pause:, :material/restart_alt:).
  >     - Wrap the live telemetry viewport in @st.fragment(run_every=1.0) when stream_running is True (and a regular @st.fragment when paused) so only the live stream section ticks every second without rerunning the whole page.
  >     - Inside the live viewport, render:
  >       - 4 live ticking bordered KPI cards: Latest Value, Window Mean, Stream Progress (cursor / total), and Detected Anomalies.
  >       - A live Anomaly Alert banner (st.warning(..., icon=":material/warning:")) whenever latest_is_anomaly is True (or a clean status pill when nominal).
  >       - The scrolling Plotly chart styled via style_figure_for_ui(fig, show_title=False) inside a bordered card, plus a compact expandable Recent Anomaly Log table.
  >       - Automatically pause when stream_cursor >= len(stream_df) with a completion notice.
  > 3. Unit Tests & Verification:
  >   - Create tests/test_stream_engine.py testing prepare_stream_frame, slice_stream_window, detect_stream_anomalies (including synthetic spike detection, constant-column std == 0, < 5 rows, and real runs on data/industrial_sensors.csv and data/retail_sales.csv), and build_live_stream_figure.
  >   - Run pytest -v to confirm all 88 existing tests + all new Phase 11 tests pass.
  >   - Verify zero Unicode emojis in app.py and ui/, zero streamlit imports in core/, and zero inplace=True occurrences. Summarize the results for PROMPT-11.
- **Generated Output:**
  - Created `core/stream_engine.py` (`prepare_stream_frame`, `slice_stream_window`, `detect_stream_anomalies`, `build_live_stream_figure`), wired `@st.fragment(run_every=1.0)` live playback controls and KPI/alert cards into `ui/workspace_canvas.py` and `ui/state_manager.py`, and added 7 unit and `AppTest` integration tests in `tests/test_stream_engine.py`.
- **Student Intervention & Debugging:**
  - **Safeguards Verified:** Verified automatic fallback to non-destructive `_stream_seq` indexing on non-temporal datasets, zero-division protection on constant windows (`std == 0`) or warm-up slices (`< 5` rows), automatic pause at end-of-stream, and full stream state resets on dataset switch.
- **Validation Evidence:**
  - Executed `pytest -v` — **95 passed in 8.98s** across all phases; verified live streaming and anomaly spike detection visually on `data/industrial_sensors.csv`.
- **Reflection:**
  - Isolating live telemetry updates inside `@st.fragment(run_every=1.0)` refreshes only the streaming viewport every second without rerunning the entire application or mutating underlying DataFrames.
### PROMPT-12: AutoML Hyperparameter Tuning & Explainable AI Workbench
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Add leak-free cross-validated hyperparameter tuning (`RandomizedSearchCV`) inside `core/ml_pipeline.py` and build a model-agnostic Explainable AI engine (`core/xai_engine.py`) providing Global Feature Importance and Local What-If Driver Waterfall charts in `4. ML Studio`.
- **Exact Prompt:**
  > Read GEMINI.md, core/contracts.py, core/ml_pipeline.py, ui/workspace_ml.py, ui/components/chart_theme.py, and ui/components/icons.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded column names, and zero Unicode emojis in ui/—use Lucide SVGs and :material/...: icons only).
  > Task — Phase 12 (AutoML Hyperparameter Tuning & Explainable AI Workbench):
  > 1. Leak-Free AutoML Hyperparameter Tuning (core/contracts.py & core/ml_pipeline.py):
  >   - Add enable_tuning: bool = False (and cv_folds: int = 3) to MLConfig in core/contracts.py with backward-compatible defaults so existing tests and configs remain 100% valid.
  >   - In core/ml_pipeline.py, when config.enable_tuning is True:
  >     - Run RandomizedSearchCV (with n_iter=8, random_state=config.random_seed) strictly on X_train, y_train (zero test-set leakage).
  >     - Use TimeSeriesSplit(n_splits=cv_folds) when config.split_strategy == "chronological", and StratifiedKFold (for classification when class counts permit) or KFold (for regression) when "random".
  >     - Define fast, practical hyperparameter grids for logistic_regression (model__C), svc (model__C, model__gamma), naive_bayes (model__var_smoothing), and random_forest (model__n_estimators, model__max_depth, model__min_samples_split). For linear_regression, handle gracefully (single-fit CV score without crashing).
  >     - Return tuning_summary in the train_and_evaluate output dict containing {"enabled": bool, "best_params": dict, "best_cv_score": float | None, "cv_strategy": str, "trials": list[dict]}.
  > 2. Create core/xai_engine.py (Pure Python, Zero Streamlit Imports):
  >   - compute_global_importance(fitted_pipeline, X_test: pd.DataFrame, y_test: pd.Series, task_type: str, positive_class=None, random_seed: int = 42) -> dict:
  >     - Runs sklearn.inspection.permutation_importance on the raw input columns of X_test (so importance maps directly to human-readable original features like attendance_rate or program, rather than encoded dummy columns).
  >     - Returns ranked feature importances (feature, importance_mean, importance_std) and a horizontal Plotly bar chart (go.Figure) with error bars.
  >   - explain_single_prediction(fitted_pipeline, X_train: pd.DataFrame, input_values: dict, task_type: str, positive_class=None) -> dict:
  >     - Computes the model's training baseline output (baseline_value: mean prediction or mean positive-class probability across a background sample of X_train) and the current prediction (predicted_value).
  >     - Computes per-feature local contributions (contributions: list[dict] with feature, value, delta) explaining how each feature pushes the prediction up or down relative to the baseline (using shap if installed and compatible, with a fast, deterministic model-agnostic baseline-substitution fallback that works reliably across all 5 algorithms including SVC and GaussianNB).
  >     - Builds a Plotly Waterfall Chart (go.Waterfall) showing Baseline → top feature drivers (green positive push #10B981, red negative push #EF4444) → Final Prediction.
  > 3. Wire into ui/workspace_ml.py & ui/components/icons.py:
  >   - In ui/workspace_ml.py (Experiment Setup left pane): Add an "AutoML Hyperparameter Tuning (CV)" toggle (st.toggle(...)) that passes enable_tuning=True to MLConfig.
  >   - In the right-hand results pane:
  >     - When tuning was enabled, display a compact AutoML Tuning Summary card/expander showing the CV strategy (TimeSeriesSplit vs StratifiedKFold/KFold), Best CV Score, and Best Hyperparameters.
  >     - Add an Explainable AI (Global Feature Importance) card (using section_header(...)) rendering the permutation importance Plotly chart via style_figure_for_ui(...).
  >     - Inside the Interactive What-If Prediction Simulator, render the Local Prediction Driver Waterfall chart right below/beside the predicted outcome card so moving any slider immediately updates the waterfall explaining why the prediction changed.
  > 4. Unit Tests & Verification:
  >   - Create tests/test_xai_and_automl.py testing:
  >     - Leak-free AutoML tuning with both chronological (TimeSeriesSplit) and random splits across data/retail_sales.csv, data/student_performance.xlsx, and data/industrial_sensors.csv.
  >     - compute_global_importance and explain_single_prediction across both regression and classification (including SVC and GaussianNB), verifying waterfall figure creation and non-empty driver attributions.
  >   - Run pytest -v to confirm all 95 existing tests + all new Phase 12 tests pass.
  >   - Verify zero Unicode emojis in app.py and ui/, zero streamlit imports in core/, and zero inplace=True occurrences. Summarize the results for PROMPT-12.
- **Generated Output:**
  - Extended `MLConfig` (`enable_tuning`, `cv_folds`) and `core/ml_pipeline.py` with strategy-aware CV (`TimeSeriesSplit` for chronological splits, `StratifiedKFold`/`KFold` for random splits) strictly on `X_train`; created `core/xai_engine.py` (`compute_global_importance`, `explain_single_prediction`); wired the AutoML toggle, tuning summary, Global XAI chart, and live What-If Waterfall into `ui/workspace_ml.py`; and added 10 tests in `tests/test_xai_and_automl.py`.
- **Student Intervention & Debugging:**
  - **Safeguards & Test Fixes:** Enforced `cv_folds` clamping to available rows/class counts, graceful CV fallback for closed-form `linear_regression`, Pandas 3.0 `pd.NA` normalization inside `core/xai_engine.py`, top-8 + `"Other"` grouping in Waterfall charts, and aligned `AppTest` widget keys/workspace labels (`"4. ML Studio"`) in `tests/test_xai_and_automl.py`.
- **Validation Evidence:**
  - Executed `pytest -v` — **105 passed, 0 failed** across all 3 domain datasets; verified 0 `streamlit` references in `core/`, 0 `inplace=True` usages, and 0 Unicode emojis in `app.py` and `ui/`.
- **Reflection:**
  - Running `RandomizedSearchCV` strictly inside `X_train` with `TimeSeriesSplit` prevents look-ahead leakage, while model-agnostic permutation importance and additive baseline-substitution waterfalls deliver uniform explainability across all 5 estimators without heavy C-extension dependencies.
### PROMPT-13: Natural Language "Talk to Your Data" Copilot (Text-to-Chart & Auto-Filter)
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Build a contract-only natural-language query engine (`core/nl_copilot.py`) supporting English and French prompts offline (with optional Gemini REST API support and automatic offline fallback), wired into `2. Visual Canvas`.
- **Exact Prompt:**
  > Read GEMINI.md, core/contracts.py, core/filter_engine.py, core/viz_engine.py, ui/state_manager.py, ui/workspace_canvas.py, ui/components/chart_theme.py, and ui/components/icons.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded domain column names, zero eval()/exec(), and zero Unicode emojis in ui/—use Lucide SVGs and :material/...: icons only).
  > Task — Phase 13 (Natural Language "Talk to Your Data" Copilot — Text-to-Chart & Auto-Filter):
  > 1. Create core/nl_copilot.py (Pure Python, Zero Streamlit Imports):
  >   - get_suggested_prompts(df: pd.DataFrame, column_types: dict[str, str]) -> list[str]:
  >     - Dynamically inspects df and column_types to generate 4 clickable, domain-agnostic example queries tailored to the active dataset (e.g., a bar breakdown, a time-series trend if a datetime column exists, a scatter correlation between two numeric columns, and a filtered query using a real category value from the dataset).
  >   - parse_natural_language_query(query: str, df: pd.DataFrame, column_types: dict[str, str], api_key: str | None = None) -> dict:
  >     - Safe Contract-Only Architecture: Translates plain English or French user prompts into validated Pydantic ChartSpec, KPISpec, and FilterSpec objects (never executing arbitrary generated Python code).
  >     - Deterministic Offline Semantic Parser (Default & Fallback):
  >       - Normalizes and fuzzily matches column names in the prompt (handling spaces vs. underscores, case-insensitivity, and partial matches).
  >       - Detects chart intent (bar, line/trend/over time, pie/donut/share/proportion, scatter/vs/correlation, histogram/distribution, box, heatmap), aggregation (sum/total, mean/average/avg, count, min, max), and top_n (e.g., "top 5").
  >       - Detects filter intent from natural language: categorical inclusions/exclusions (e.g., "for East", "in Office", "exclude Online", "without returned") by matching actual unique values present in df, and numeric comparisons (e.g., "unit_price > 100", "above 50", "below 200").
  >       - Infers sensible defaults when the user omits a chart type (e.g., line if a datetime column is mentioned, bar for categorical + numeric, scatter for two numeric columns, histogram for one numeric column).
  >     - Optional Online LLM Mode: If api_key is provided (e.g., Gemini REST API via Python's built-in urllib.request, zero extra mandatory packages), requests structured JSON matching ChartSpec/FilterSpec, validates it strictly through Pydantic, and falls back seamlessly to the Offline Semantic Parser if the network or API call fails.
  >     - Pre-Validation: Validates generated FilterSpecs via apply_filters(...) and ChartSpec via build_chart(...) before returning so the UI never receives a broken spec.
  >     - Returns {"engine": str, "explanation": str, "chart_spec": ChartSpec | None, "kpi_spec": KPISpec | None, "filters": list[FilterSpec], "preview_figure": go.Figure | None, "warnings": list[str]}.
  > 2. Wire Copilot into ui/state_manager.py, ui/components/icons.py & ui/workspace_canvas.py:
  >   - In ui/components/icons.py: Add a monochrome Lucide "message_square" (or "terminal") SVG icon.
  >   - In ui/state_manager.py: Initialize and reset "copilot_last_result" and "copilot_query" inside reset_on_new_dataset(...).
  >   - In ui/workspace_canvas.py:
  >     - Add a sleek "Talk to Your Data" Copilot card (expandable or directly above the Dashboard Grid when not in Live Stream Mode) with section_header("message_square", "Talk to Your Data Copilot", "Ask in plain English or French to generate charts and filters").
  >     - Render a clean query input bar + "Ask Copilot" button (:material/auto_awesome:), 4 clickable suggested-prompt pill buttons from get_suggested_prompts(...), and a collapsed Engine Settings expander (Offline Semantic Engine active by default, optional Gemini API key input).
  >     - When a result is generated, display the engine badge (Offline Semantic Engine or Gemini Copilot), a concise explanation of what was parsed, the styled Plotly preview (style_figure_for_ui(...)), and one-click action buttons: "Pin Chart to Dashboard" (:material/push_pin:) and "Apply Parsed Filters" (:material/filter_alt:) if filters were detected.
  > 3. Unit & Integration Tests (tests/test_nl_copilot.py):
  >   - Test get_suggested_prompts and parse_natural_language_query across all 3 domain datasets (data/retail_sales.csv, data/student_performance.xlsx, data/industrial_sensors.csv) covering bar/line/scatter/pie/histogram intents, aggregations, categorical & numeric filters, top N, French/English phrasing, ambiguous/empty queries (graceful notice without crashing), and an AppTest UI smoke test in 2. Visual Canvas.
  >   - Run pytest -v to confirm all 105 existing tests + all new Phase 13 tests pass.
  >   - Verify zero Unicode emojis in app.py and ui/, zero streamlit imports in core/, and zero inplace=True occurrences. Summarize the results for PROMPT-13.
- **Generated Output:**
  - Created `core/nl_copilot.py` (`get_suggested_prompts`, `parse_natural_language_query`), wired the Copilot card, suggested-prompt pills, preview chart, and Pin/Apply Filter actions into `ui/workspace_canvas.py`, synchronized `not_in`/`is_true`/`is_false` filters in `ui/components/filter_sidebar.py`, and added 11 tests in `tests/test_nl_copilot.py`.
- **Student Intervention & Debugging:**
  - **Contract-Only Safety & Fallback Verification:** Enforced zero `eval()`/`exec()` execution by translating queries strictly into Pydantic `ChartSpec`/`KPISpec`/`FilterSpec` objects pre-validated against `apply_filters` and `build_chart`; verified live in the browser that an API `HTTPError` triggers a clean fallback to the Offline Semantic Engine without breaking chart generation.
  - **Online Backend Upgrade (NVIDIA NIM):** Replaced the optional Gemini REST call with NVIDIA NIM's OpenAI-compatible Chat Completions endpoint (`nvidia/nemotron-3.5-super-vl-120b-a12b`) using standard `urllib.request`, added `_extract_json_payload()` to strip `<think>...</think>` blocks and markdown fences before Pydantic validation, and verified live scatter-plot generation alongside automatic fallback to the Offline Semantic Engine.
- **Validation Evidence:**
  - Executed `pytest -v` — **116 passed, 0 failed** across all 3 domain datasets; confirmed 0 Unicode emojis in `app.py`/`ui/`, 0 `streamlit` imports in `core/`, 0 `eval()`/`exec()` calls, and 0 `inplace=True` usages.
- **Reflection:**
  - Pairing a deterministic bilingual offline parser with Pydantic contract validation gives users natural-language BI exploration with zero code-execution risk and zero internet dependency during live demos.
### PROMPT-14: Interactive Resizable & Reorderable Dashboard Canvas with Portable Layout Persistence
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Add per-chart width (`col_span`), height (`height`), and reordering controls to `2. Visual Canvas` via a pure-Python grid packing engine (`core/canvas_layout.py`), persisting custom layouts across `.json` `ReportConfig` files and `.html` executive reports.
- **Exact Prompt:**
  > "Read GEMINI.md, core/contracts.py, core/persistence.py, core/html_exporter.py, ui/workspace_canvas.py, ui/components/chart_theme.py, and ui/components/icons.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded column names, and zero Unicode emojis in ui/—use Lucide SVGs and :material/...: icons only).
  > Task — Phase 14 (Interactive Resizable & Reorderable Dashboard Canvas with Portable Layout Persistence):
  > 1. Extend ChartSpec with Portable Layout Fields (core/contracts.py):
  >   - Add backward-compatible layout fields to ChartSpec:
  >     - col_span: Literal[1, 2] = 1 (1 = Half Width, 2 = Full Width in the 2-column dashboard grid).
  >     - height: int = Field(default=360, ge=260, le=640) (chart height in pixels).
  >   - Ensure older .json ReportConfig files without col_span or height still deserialize cleanly using these defaults.
  > 2. Create Pure-Python Grid Packing Helper (core/viz_engine.py or core/canvas_layout.py):
  >   - Add a small pure-Python helper pack_dashboard_rows(charts: list[ChartSpec]) -> list[list[tuple[int, ChartSpec]]] that packs pinned charts into visual rows preserving their exact order:
  >     - Two consecutive col_span=1 charts share a 2-column row.
  >     - Any col_span=2 chart occupies its own full-width row (flushing any preceding single half-width chart first).
  >   - Add move_chart_in_list(charts: list[ChartSpec], index: int, direction: Literal[-1, 1]) -> list[ChartSpec] returning a new reordered list without mutating the input list in place.
  > 3. Upgrade Pinned Dashboard Grid (ui/workspace_canvas.py):
  >   - Refactor _render_pinned_dashboard(...) to render rows using pack_dashboard_rows(...):
  >     - Full-width rows (col_span == 2) render across the full canvas width.
  >     - Half-width rows (col_span == 1) render in st.columns(2, gap="medium").
  >   - Add a compact, sleek Card Layout Toolbar in each pinned chart's header row (using native :material/...: icons with help=... tooltips, zero emojis):
  >     - Move Earlier (:material/arrow_back:, disabled on index 0).
  >     - Move Later (:material/arrow_forward:, disabled on last index).
  >     - Toggle Width (:material/open_in_full: when Half Width → Full Width; :material/close_fullscreen: when Full Width → Half Width).
  >     - Cycle Height (:material/height: cycling 300px → 360px → 480px, or Compact / Standard / Tall).
  >     - Remove (:material/close:).
  >   - Pass height=spec.height into style_figure_for_ui(fig, height=spec.height, show_title=False) so resizing updates the Plotly canvas immediately.
  > 4. Sync Custom Canvas Layout into Interactive HTML Export (core/html_exporter.py):
  >   - Update build_interactive_html_report(...) so each chart card in the exported .html report respects spec.col_span (applying a .chart-card-full { grid-column: 1 / -1; } CSS class when col_span == 2) and spec.height, ensuring the exported executive brief mirrors the user's custom canvas layout 1-to-1.
  > 5. Unit & Integration Tests (tests/test_canvas_layout.py):
  >   - Test pack_dashboard_rows (e.g., [1, 1, 2, 1] → [[1, 1], [2], [1]] and [1, 2, 1, 1] → [[1], [2], [1, 1]]), move_chart_in_list immutability and boundary guards, ChartSpec backward-compatible JSON deserialization without layout fields, round-trip ReportConfig persistence of custom col_span=2 and height=480, HTML export .chart-card-full / height reflection, and an AppTest UI smoke test in 2. Visual Canvas.
  >   - Run pytest -v to confirm all 116 existing tests + all new Phase 14 tests pass.
  >   - Verify zero Unicode emojis in app.py and ui/, zero streamlit imports in core/, and zero inplace=True occurrences. Summarize the results for PROMPT-14."
- **Generated Output:**
  - Extended `ChartSpec` in `core/contracts.py` with backward-compatible `col_span` (`1 | 2`) and `height` (`260–640`), created `core/canvas_layout.py` (`pack_dashboard_rows`, `move_chart_in_list`, `toggle_chart_width`, `cycle_chart_height`), upgraded `_render_pinned_dashboard` in `ui/workspace_canvas.py` with a 5-action Material icon toolbar, synced `.chart-card-full` and custom heights into `core/html_exporter.py`, and added 7 tests in `tests/test_canvas_layout.py`.
- **Student Intervention & Debugging:**
  - **Callback Refactor for Widget Stability:** During initial `AppTest` runs, mid-render `st.rerun()` calls on layout buttons caused stale widget-delta states when cards switched between 2-column and full-width rows. Refactored the card toolbar to use Streamlit `on_click` callbacks (`_cb_move_chart`, `_cb_toggle_width`, `_cb_cycle_height`, `_cb_remove_chart`) so layout state updates cleanly before rendering.
- **Validation Evidence:**
  - Executed `pytest -v` — **123 passed, 0 failed** across all phases; verified 0 Unicode emojis in `app.py`/`ui/`, 0 `streamlit` references in `core/`, and 0 `inplace=True` usages.
- **Reflection:**
  - Embedding layout geometry directly inside the Pydantic `ChartSpec` contract keeps custom dashboards portable across live sessions, saved `.json` reports, and exported `.html` briefs with zero external React grid dependencies.
### PROMPT-15: Studio Settings Modal, Multi-Provider Copilot, Dark/Light Theme & High-Contrast Palette
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Move Copilot credentials into a global `@st.dialog("Studio Settings")` modal supporting Offline, NVIDIA NIM, Google Gemini, and Anthropic Claude, add Dark/Light theme switching, and upgrade all charts to a neutral obsidian/light backdrop with an 8-hue colorblind-friendly palette.
- **Exact Prompt:**
  > "Read `GEMINI.md`, `app.py`, `core/nl_copilot.py`, `core/html_exporter.py`, `ui/state_manager.py`, `ui/workspace_canvas.py`, `ui/components/chart_theme.py`, and `ui/components/icons.py` before writing code. Task — Phase 15 (Studio Settings Modal, Multi-Provider Copilot, Dark/Light Theme & High-Contrast Palette)..."
  >
  > **Follow-up Light Mode CSS Fix Prompt:**
  > "Read app.py. Do NOT modify any files inside core/.
  > Task — Phase 15 Light Mode CSS Fix (app.py):
  > In _build_theme_css("light") inside app.py, add explicit Light Mode overrides for Streamlit 1.58 native widgets that still inherit dark backgrounds from .streamlit/config.toml:
  > 1. Segmented Control (st.segmented_control): Style [data-testid="stSegmentedControl"], [data-baseweb="button-group"], and unselected button[kind="segmented_control"] with #FFFFFF / #F1F5F9 background, #334155 text, and 1px solid rgba(15, 23, 42, 0.12) border; style active/selected buttons (button[kind="segmented_controlActive"] / [aria-pressed="true"]) with #EFF6FF background, #1D4ED8 text, and #3B82F6 border.
  > 2. Secondary Buttons (including the top-right Settings button): Style button[kind="secondary"] and [data-testid="stBaseButton-secondary"] with #FFFFFF background, #0F172A text/icon color, 1px solid rgba(15, 23, 42, 0.14) border, and #F1F5F9 hover background.
  > 3. File Uploader Dropzone: Style [data-testid="stFileUploaderDropzone"] with #F8FAFC background, #475569 text, and 1px dashed rgba(15, 23, 42, 0.20) border, and its inner button with #FFFFFF background and #0F172A text.
  > 4. Inputs, Selectboxes, Dialogs & Expanders: Ensure [data-baseweb="select"], [data-baseweb="input"], [data-testid="stDialog"], and [data-testid="stExpander"] also force light surfaces (#FFFFFF / #F8FAFC) and #0F172A text in Light Mode so no dark boxes remain anywhere.
  > 5. Verify: Run pytest -v and confirm all 126 tests pass."
- **Generated Output:**
  - Extended `core/nl_copilot.py` with `"offline"`, `"nvidia"`, `"gemini"`, and `"claude"` schema-only adapters using `urllib.request`; added `@st.dialog("Studio Settings")` in `app.py` with persistent state in `ui/state_manager.py`; removed inline API settings from `ui/workspace_canvas.py`; updated `.streamlit/config.toml`, `ui/components/chart_theme.py`, and `core/html_exporter.py` to neutral obsidian dark / crisp light themes and an 8-hue palette (`#38BDF8`, `#F97316`, `#10B981`, `#A855F7`, `#F59E0B`, `#F43F5E`, `#14B8A6`, `#EAB308`); and added 3 test suites in `tests/test_nl_copilot.py`.
- **Student Intervention & Debugging:**
  - **Light Mode CSS Audit:** Inspected Light Mode live in the browser and caught dark-theme bleed from `.streamlit/config.toml` on the top-right Settings button, unselected `st.segmented_control` tabs, and the file uploader dropzone. Directed targeted Light Mode CSS overrides in `app.py` covering segmented controls, secondary/download buttons, dropzones, inputs, menus, dialogs, and expanders without touching `core/`.
- **Validation Evidence:**
  - Executed `pytest -v` — **126 passed, 0 failed**; verified 0 Unicode emojis in `app.py`/`ui/`, 0 `streamlit` imports in `core/`, 0 `eval()`/`exec()`, and 0 `inplace=True`.
- **Reflection:**
  - Decoupling global appearance and multi-provider AI settings into a top-level dialog keeps the analytics canvas clean while preserving user preferences across dataset switches.
### PROMPT-16: Bilingual EN / FR Interface in Studio Settings
- **AI Tool & Model:** Google Antigravity (Workspace Agent)
- **Goal:** Add a complete English/French (`EN / FR`) interface toggle inside `@st.dialog("Studio Settings")` using a lightweight `ui/i18n.py` catalog without modifying `core/` or breaking existing English internal widget keys.
- **Exact Prompt:**
  > "Read GEMINI.md, app.py, ui/state_manager.py, ui/workspace_data.py, ui/workspace_canvas.py, ui/workspace_reports.py, ui/workspace_ml.py, and ui/components/filter_sidebar.py before writing code. Strictly obey all rules in GEMINI.md (zero streamlit imports inside core/, zero inplace=True, zero hardcoded domain column names, and zero Unicode emojis in app.py and ui/—use Lucide SVGs and :material/...: icons only). Do NOT modify any files inside core/.
  > Task — Phase 16 (Bilingual EN / FR Interface in Studio Settings):
  > 1. Create ui/i18n.py (Lightweight Bilingual Translation Module):
  >   - Define a clean TRANSLATIONS: dict[str, dict[str, str]] dictionary with "en" and "fr" entries covering all user-facing UI chrome across app.py and ui/:
  >     - Studio header subtitle, dataset badge (No active dataset loaded / Aucun jeu de données actif), Settings button & @st.dialog("Studio Settings") labels (Appearance, Language, AI Copilot Configuration, Dark / Light, English / Français).
  >     - Workspace navigation display labels via format_func (keeping the internal option values "1. Data & Prep", "2. Visual Canvas", "3. Report Builder", "4. ML Studio" unchanged in English so all existing AppTest suites remain 100% backward-compatible).
  >     - Section headers, subtitles, primary action buttons, empty-state notices, and sidebar filter labels across workspace_data.py, workspace_canvas.py, workspace_reports.py, workspace_ml.py, and filter_sidebar.py.
  >   - Provide get_lang() -> str (safely reading st.session_state.get("ui_lang", "en") and falling back to "en" outside ScriptRunContext) and t(key: str, **kwargs) -> str (returning the active language string with .format(**kwargs) support and safe fallback to "en" or key if missing).
  > 2. Persist Language State & Wire into Studio Settings (ui/state_manager.py, app.py):
  >   - In ui/state_manager.py: Initialize "ui_lang": "en" and preserve it (do NOT clear it) inside reset_on_new_dataset(...).
  >   - In app.py: Inside @st.dialog("Studio Settings"), add a Language / Langue st.segmented_control (English / Français) bound to st.session_state["ui_lang"] ("en" / "fr"), triggering st.rerun() on change so the entire UI flips immediately.
  >   - Use format_func on the top workspace st.segmented_control so "1. Data & Prep" displays as "1. Données & Prép.", "2. Visual Canvas" as "2. Canevas Visuel", "3. Report Builder" as "3. Rapports", and "4. ML Studio" as "4. Studio ML" when ui_lang == "fr", while keeping the underlying option keys untouched.
  > 3. Wire t(...) Across All 4 Workspaces & Sidebar:
  >   - Update ui/workspace_data.py, ui/workspace_canvas.py, ui/workspace_reports.py, ui/workspace_ml.py, and ui/components/filter_sidebar.py to use t(...) for section titles, subtitles, buttons, captions, and empty-state banners.
  >   - Keep all internal widget key= values, column names, and core/ contract literals (like "bar", "regression", "chronological") untouched.
  > 4. Tests & Verification (tests/test_i18n.py):
  >   - Create tests/test_i18n.py verifying:
  >     - Every key in TRANSLATIONS["en"] has a non-empty translation in TRANSLATIONS["fr"] (and vice versa) with matching {placeholder} format variables.
  >     - ui_lang persists across reset_on_new_dataset(...).
  >     - An AppTest smoke test flipping ui_lang to "fr" and verifying French UI text renders cleanly with zero exceptions.
  >   - Run pytest -v to confirm all 126 existing tests + all new Phase 16 tests pass.
  >   - Verify zero Unicode emojis in app.py and ui/, zero streamlit imports in core/, and zero inplace=True occurrences. Summarize the results for PROMPT-16."
- **Generated Output:**
  - Created `ui/i18n.py` (`TRANSLATIONS`, `get_lang`, `t`, `format_workspace_label`), persisted `ui_lang` in `ui/state_manager.py` across dataset switches, added the `English / Français` segmented control in `@st.dialog("Studio Settings")` in `app.py`, localized all 4 workspaces and the filter sidebar, and added 3 tests in `tests/test_i18n.py`.
- **Student Intervention & Debugging:**
  - **Backward Compatibility & Parity Guards:** Kept internal workspace option values and widget keys in English (using `format_func=format_workspace_label` for French display) so existing `AppTest` suites remained green, and enforced 100% EN/FR key and `{placeholder}` parity via automated tests.
- **Validation Evidence:**
  - Executed `pytest -v` — **129 passed, 0 failed**; verified 0 Unicode emojis in `app.py`/`ui/`, 0 `streamlit` references in `core/`, and 0 `inplace=True` usages.
- **Reflection:**
  - Isolating localization inside `ui/i18n.py` keeps the pure-Python `core/` layer completely language- and UI-agnostic while making the platform immediately accessible in both English and French.



