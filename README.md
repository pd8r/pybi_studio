# ⚡ PyBI Studio

**PyBI Studio** is a domain-agnostic Business Intelligence (BI), Portable Reporting, and Leak-Free Machine Learning web application built with **Python**, **Streamlit**, **Pandas**, **Plotly**, **Pydantic v2**, and **scikit-learn**.

Upload any `.csv` or `.xlsx` dataset—or launch immediately with the included retail, education, and industrial IoT sample datasets—to profile data quality, run non-destructive cleaning recipes, slice interactive KPI & chart dashboards, export/reload portable JSON reports, and train leak-free ML models with an interactive What-If simulator.

---

## Key Capabilities

1. **Workspace 1 — Data Hub & Non-Destructive Cleaning (`1. Data & Prep`)**
   - Safe `.csv` (UTF-8/BOM/CP1252/Latin-1 encoding fallback & automatic `,`/`;`/`\t`/`|` delimiter detection) and `.xlsx` ingestion.
   - Automatic column logical-type inference (`numeric`, `categorical`, `datetime`, `boolean`) with interactive UI overrides.
   - Automated dataset profiling (row/column counts, duplicates, memory KB, missingness %, skew, top values, and quality warnings).
   - Non-destructive `CleaningStep` recipe builder (`drop_duplicates`, `drop_missing_rows`, `impute_mean`, `impute_median`, `impute_mode`, `impute_constant`, `cast_numeric`, `cast_categorical`, `cast_datetime`) preserving `raw_df` untouched, showing before/after delta cards, and exporting cleaned CSVs.
2. **Workspace 2 — Visual Explorer & Interactive Dashboard (`2. Visual Canvas`)**
   - Dynamic sidebar slicers generated automatically per column type (categorical/boolean multiselect, numeric range sliders, inclusive date-range pickers) with one-click reset and filtered CSV export.
   - Live KPI builder (`count`, `nunique`, `sum`, `mean`, `median`, `min`, `max`, `std`).
   - Interactive Plotly chart builder supporting **7 core chart families** (`bar`, `line`, `pie`, `scatter`, `histogram`, `box`, `heatmap`, plus `area`) with compatibility guardrails and automatic `> 12` category `"Other"` grouping on pie charts.
3. **Workspace 3 — Portable JSON Report Builder (`3. Report Builder`)**
   - Manage KPIs and charts (rename, reorder, delete).
   - Export deterministic, row-free JSON `ReportConfig` files containing only declarative specs and schema expectations.
   - Upload and validate saved JSON reports onto any dataset with `validate_report_compatibility(...)`, displaying missing columns, type mismatches, diagnostic warnings, and one-click partial recovery.
4. **Workspace 4 — Guided ML Workbench & What-If Simulator (`4. ML Studio`)**
   - Leak-free `sklearn.pipeline.Pipeline` + `ColumnTransformer` preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`), strictly fitted on the training split.
   - Supports **random** and **chronological** (timestamp-sorted) train/test splits with proactive temporal look-ahead bias alerts.
   - Single-model training or **Multi-Model Arena** comparison across `LinearRegression`, `Ridge`, `LogisticRegression`, `SVC`, `GaussianNB`, and `RandomForest`.
   - Held-out test metrics (`MAE`, `RMSE`, `R²` or `Accuracy`, `Precision`, `Recall`, `F1`), Plotly diagnostic plots (`Actual vs. Predicted`, `Residuals`, `Confusion Matrix`), predictions CSV export, and a dynamic **What-If Prediction Simulator**.

---

## Architecture & Strict Layer Decoupling

PyBI Studio enforces strict separation between the pure-Python analytics core (`core/`) and the Streamlit presentation layer (`ui/` and `app.py`):

```text
pybi_studio/
├── app.py                        # Streamlit entry point, CSS styling & 4-workspace router
├── GEMINI.md                     # Architectural, ML integrity & error-handling rules
├── requirements.txt              # Pinned runtime & test dependencies
├── core/                         # Pure Python (ZERO streamlit imports, ZERO inplace=True)
│   ├── contracts.py              # Pydantic v2 schemas (CleaningStep, FilterSpec, KPISpec, ChartSpec, MLConfig, ReportConfig, SessionStateContract)
│   ├── exceptions.py             # Typed domain exceptions (PyBIError hierarchy)
│   ├── data_manager.py           # CSV/XLSX ingestion, logical type inference & dataset profiler
│   ├── data_cleaner.py           # Non-destructive cleaning recipe engine & delta metrics
│   ├── filter_engine.py          # Dynamic filtering & filter bounds extraction
│   ├── viz_engine.py             # KPI computation & Plotly figure builders
│   ├── persistence.py            # Row-free JSON ReportConfig persistence, compatibility check & CSV export
│   └── ml_pipeline.py            # Leak-free sklearn Pipeline training, evaluation & What-If inference
├── ui/                           # Streamlit views & session management
│   ├── state_manager.py          # st.session_state lifecycle & reset_on_new_dataset
│   ├── workspace_data.py         # Workspace 1: Data Hub & Cleaning Recipe
│   ├── workspace_canvas.py       # Workspace 2: Visual Explorer & Dashboard
│   ├── workspace_reports.py      # Workspace 3: Portable JSON Report Builder
│   ├── workspace_ml.py           # Workspace 4: ML Workbench & What-If Simulator
│   └── components/
│       ├── kpi_cards.py          # Reusable KPI & cleaning delta card grids
│       └── filter_sidebar.py     # Dynamic Power BI-style slicer sidebar
├── data/                         # Synthetic multi-domain sample datasets
│   ├── retail_sales.csv          # 205 rows (sales transactions, missing values, duplicates)
│   ├── student_performance.xlsx  # 154 rows (academic metrics, pass/fail target, Excel)
│   └── industrial_sensors.csv    # 246 rows (hourly ISO-8601 telemetry for chronological splits)
├── tests/                        # Unit & end-to-end integration test suite
│   ├── conftest.py
│   ├── test_data_manager.py
│   ├── test_data_cleaning.py
│   ├── test_analytics_bi.py
│   ├── test_persistence.py
│   ├── test_ml_pipeline.py
│   └── test_end_to_end.py
└── docs/
    └── prompt_traceability.md    # Phase-by-phase prompt & engineering traceability log
```

---

## Installation & Quick Start

### 1. Create Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch PyBI Studio
```bash
streamlit run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

### 3. Run the Test Suite
```bash
pytest -v
```
To run with all Python warnings surfaced:
```bash
pytest -v -W default
```

---

## Engineering & ML Integrity Guarantees
- **No In-Place Mutations**: `inplace=True` is prohibited; `raw_df` remains untouched throughout cleaning, filtering, and ML training.
- **Zero Data Leakage**: `target_col` is blocked from `feature_cols` at both Pydantic schema (`MLConfig`) and pipeline validation levels; imputers, scalers, and encoders fit strictly on `X_train`.
- **Zero Unhandled Tracebacks**: Core modules raise typed `PyBIError` subclasses (`DatasetValidationError`, `EmptyDatasetError`, `IncompatibleSelectionError`, `MLConfigurationError`, `SchemaMismatchError`), which are caught and rendered cleanly in the UI.
