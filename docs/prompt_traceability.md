# PyBI Studio — Prompt Traceability Log

This document records design decisions, architectural constraints, and edge-case safeguards introduced at each prompt phase.

---

## Prompt Log

| Prompt ID | Phase | Summary | Key Files |
| :--- | :--- | :--- | :--- |
| `PROMPT-01` | Phase 1 | Scaffolding, shared Pydantic contracts, custom exceptions, data ingestion/profiling, synthetic datasets, and unit tests | `core/exceptions.py`, `core/contracts.py`, `core/data_manager.py`, `data/*`, `tests/*` |
| `PROMPT-02` | Phase 2 | Non-destructive data cleaning recipe engine, delta metrics, and Pandas 3.0 dtype safeguards | `core/contracts.py`, `core/data_cleaner.py`, `tests/test_data_cleaning.py` |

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
