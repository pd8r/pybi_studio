# PyBI Studio — Prompt Traceability Log

This document records design decisions, architectural constraints, and edge-case safeguards introduced at each prompt phase.

---

## Prompt Log

| Prompt ID | Phase | Summary | Key Files |
| :--- | :--- | :--- | :--- |
| `PROMPT-01` | Phase 1 | Scaffolding, shared Pydantic contracts, custom exceptions, data ingestion/profiling, synthetic datasets, and unit tests | `core/exceptions.py`, `core/contracts.py`, `core/data_manager.py`, `data/*`, `tests/*` |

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
