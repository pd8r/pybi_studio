# PyBI Studio

**Domain-Agnostic Business Intelligence, Portable Reporting & Leak-Free ML Workbench**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-3.0-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-6.7-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/python/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/pytest-129%20passed-10B981?style=flat-square&logo=pytest&logoColor=white)](#quickstart--verification)

**PyBI Studio** is a production-grade, domain-agnostic analytics and machine learning web application built in pure Python and Streamlit. Upload any `.csv` or `.xlsx` dataset—or launch immediately with the bundled retail, education, and industrial IoT sample datasets—to audit data quality, execute non-destructive cleaning recipes, build resizable multi-chart dashboards, query your data in plain English or French, export standalone interactive HTML executive briefs and row-free JSON report configs, and train leak-free AutoML pipelines with full Explainable AI (XAI) diagnostics.

---

## Submission Deliverables
- **Technical Report (PDF):** [`docs/pybi_studio_technical_report.pdf`](docs/pybi_studio_technical_report.pdf)
- **Technical Report (LaTeX Source):** [`docs/pybi_studio_technical_report.tex`](docs/pybi_studio_technical_report.tex)
- **AI-Use & Prompt Traceability Log:** [`docs/prompt_traceability.md`](docs/prompt_traceability.md)

## Core Feature Highlights

### 1. Data & Prep (`1. Data & Prep`)
- **Resilient Ingestion**: Safe `.csv` ingestion (automatic UTF-8/BOM/CP1252/Latin-1 fallback and `,` / `;` / `\t` / `|` delimiter sniffing) and `.xlsx` loading via `openpyxl`, plus one-click loaders for 3 multi-domain sample datasets (`retail_sales.csv`, `student_performance.xlsx`, `industrial_sensors.csv`).
- **Automated Profiling & Schema Inference**: Dynamically classifies columns into `numeric`, `categorical`, `datetime` (with regex pre-filtering to prevent alphanumeric IDs from being misread as dates), and `boolean`, with interactive logical-type overrides, skewness/missingness stats, and automated quality warnings.
- **Non-Destructive Cleaning Recipe**: Ordered `CleaningStep` pipeline supporting **9 operations** (`drop_duplicates`, `drop_missing_rows`, `impute_mean`, `impute_median`, `impute_mode`, `impute_constant`, `cast_numeric`, `cast_categorical`, `cast_datetime`) that is **Pandas 3.0 safe** (`Int64` nullable upcasting, `CategoricalDtype` registration, zero `inplace=True`), keeps `raw_df` untouched, tracks invalid cast counts, and displays before/after delta cards alongside cleaned CSV export.

### 2. Visual Canvas (`2. Visual Canvas`)
- **7 Core Plotly Chart Builders + Dynamic Slicers**: Supports `bar`, `line`, `pie` (auto-grouping `> 12` categories into `"Other"` with radial donut labels), `scatter`, `histogram`, `box`, `heatmap` (plus `area`), driven by a Power BI-style dynamic sidebar (`categorical`/`boolean` multiselect, numeric range sliders, inclusive date pickers) and live KPI cards (`count`, `nunique`, `sum`, `mean`, `median`, `min`, `max`, `std`).
- **One-Click Auto-Dashboard & Smart Narrative**: Dynamically inspects dataset variance, cardinality, missingness, and correlations (excluding high-cardinality ID columns) to synthesize executive KPIs, up to 4 charts, and deterministic bullet takeaways in one click.
- **Live Real-Time Telemetry & Z-Score Anomaly Radar**: Powered by `@st.fragment(run_every=1.0)` for non-blocking sliding-window playback with Start/Pause/Reset controls, configurable window/batch sizes, rolling `+/-z` sigma threshold bands, spike markers, and an active anomaly log.
- **Bilingual Natural Language "Talk to Your Data" Copilot**: Contract-only Text-to-Chart & Auto-Filter engine (zero `eval()`/`exec()`) featuring a deterministic English/French **Offline Semantic Engine** by default and optional schema-only LLM routing (**NVIDIA NIM `nvidia/nemotron-3.5-super-vl-120b-a12b`**, **Google Gemini**, **Anthropic Claude**) with automatic offline fallback, clickable dataset-specific prompt suggestions, one-click chart pinning, and slicer synchronization.
- **Resizable & Reorderable Canvas Grid**: Every pinned chart card includes a toolbar to reorder earlier/later, toggle **Half Width (`col_span=1`) / Full Width (`col_span=2`)**, and cycle height presets (`300px` / `360px` / `480px`), backed by deterministic 2-column row packing (`core/canvas_layout.py`).

### 3. Report Builder (`3. Report Builder`)
- **Row-Free Portable `.json` Persistence**: Serializes `ReportConfig` (metadata, expected column schema, cleaning steps, filters, KPIs, and `ChartSpec` items including custom `col_span` and `height` layout fields) deterministically with zero embedded row data.
- **Cross-Dataset Compatibility & Partial Recovery**: Reloading a saved `.json` report onto a different dataset runs `validate_report_compatibility(...)`, flagging missing columns and logical-type mismatches while recovering all compatible KPIs and charts cleanly without crashing.
- **Standalone Interactive `.html` Executive Brief & `.csv` Export**: Exports a single offline-capable dark-mode HTML document embedding Plotly.js once, mirroring custom canvas `col_span` (`.chart-card-full`) and `height` 1-to-1 alongside KPIs, narrative bullets, cleaning deltas, and optional ML leaderboards—plus UTF-8 filtered CSV export.

### 4. ML Studio (`4. ML Studio`)
- **Leak-Free `ColumnTransformer` + `Pipeline` Workbench**: Encapsulates imputation, `StandardScaler`, and dense `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` strictly inside `sklearn.pipeline.Pipeline` fitted exclusively on `X_train` across **6 algorithms** (`LinearRegression`, `Ridge`, `RandomForest`, `LogisticRegression`, `SVC`, `GaussianNB`).
- **Temporal & Random Splitting + Multi-Model Arena**: Supports reproducible random/stratified splits and chronological timestamp-sorted splits (with proactive temporal look-ahead bias warnings), single-model diagnostics, and side-by-side **Multi-Model Arena** leaderboards on held-out test metrics (`MAE`, `RMSE`, `R²` or `Accuracy`, `Precision`, `Recall`, `F1`, `Confusion Matrix`).
- **Leak-Free AutoML Hyperparameter Tuning (CV)**: Optional `RandomizedSearchCV` toggle running strictly on `(X_train, y_train)` using `TimeSeriesSplit` for chronological splits and `StratifiedKFold`/`KFold` for random splits, surfacing CV strategy, best CV score, tuned parameters, and trial tables.
- **Explainable AI (XAI) & Interactive What-If Simulator**: Model-agnostic **Global Feature Importance** (held-out test permutation importance on raw original features) paired with a live-updating **Local Prediction Driver Waterfall** inside the dynamic What-If Simulator explaining how each input pushes predictions above or below the training baseline.

### Global Studio UX
- **Studio Settings Modal (`@st.dialog("Studio Settings")`)**: Accessible from the top header bar with persistent global preferences that survive dataset switches (`ui_theme`, `ui_lang`, `copilot_provider`, `copilot_model`, `copilot_api_key`).
- **Neutral Dark & Crisp Light Themes + High-Contrast Palette**: Switch seamlessly between Neutral Obsidian Dark (`#0B0C0E` / `#14161A`) and Crisp Light (`#F8FAFC` / `#FFFFFF`) with an 8-hue colorblind-friendly Plotly palette (`#38BDF8`, `#F97316`, `#10B981`, `#A855F7`, `#F59E0B`, `#F43F5E`, `#14B8A6`, `#EAB308`) and zero Unicode emojis (offline Lucide SVGs + native Material icons).
- **Bilingual EN / FR Interface**: Instant English / Français switching via `ui/i18n.py` across navigation, settings, sidebar slicers, and all 4 workspaces while preserving internal widget keys and data contracts.

---

## Architecture & Engineering Guarantees

PyBI Studio enforces strict architectural isolation between its pure-Python analytics engine (`core/`) and its Streamlit presentation layer (`ui/` and `app.py`), governed by [`GEMINI.md`](GEMINI.md) and documented phase-by-phase across 16 iterations in [`docs/prompt_traceability.md`](docs/prompt_traceability.md):

```text
pybi_studio/
├── .streamlit/
│   └── config.toml                # Neutral obsidian dark theme defaults
├── app.py                         # Entry point, Dark/Light CSS, Studio Settings dialog & 4-workspace router
├── GEMINI.md                      # Engineering, decoupling, ML integrity & defensive error rules
├── requirements.txt               # Pinned runtime & test dependencies
├── core/                          # Pure Python (ZERO streamlit imports, ZERO inplace=True, ZERO eval/exec)
│   ├── contracts.py               # Pydantic v2 contracts (CleaningStep, FilterSpec, KPISpec, ChartSpec, MLConfig, ReportConfig, SessionStateContract)
│   ├── exceptions.py              # Typed domain exception hierarchy (PyBIError subclasses)
│   ├── data_manager.py            # CSV/XLSX ingestion, regex-guarded type inference & automated profiler
│   ├── data_cleaner.py            # Non-destructive 9-op cleaning recipe engine & before/after deltas
│   ├── filter_engine.py           # Dynamic filtering & column filter-bounds inspector
│   ├── viz_engine.py              # KPI calculator & 7 core Plotly chart builders with guardrails
│   ├── canvas_layout.py           # Deterministic 2-column grid packing, reordering & resize helpers
│   ├── auto_bi.py                 # One-click Auto-Dashboard generator & Smart Narrative engine
│   ├── stream_engine.py           # Chronological sliding-window stream & rolling Z-Score anomaly radar
│   ├── nl_copilot.py              # Contract-only bilingual Offline Semantic Engine + NVIDIA/Gemini/Claude adapters
│   ├── persistence.py             # Row-free JSON ReportConfig persistence, compatibility validator & CSV export
│   ├── html_exporter.py           # Standalone offline interactive HTML executive brief builder
│   ├── ml_pipeline.py             # Leak-free Pipeline/ColumnTransformer, chronological split, AutoML CV & What-If inference
│   └── xai_engine.py              # Global permutation importance & additive local Waterfall explanations
├── ui/                            # Streamlit presentation layer & session lifecycle
│   ├── i18n.py                    # Bilingual EN / FR translation catalog & formatting helpers
│   ├── state_manager.py           # st.session_state sync & dataset-switch resets (preserving global settings)
│   ├── workspace_data.py          # Workspace 1: Data & Prep
│   ├── workspace_canvas.py        # Workspace 2: Visual Canvas, Copilot, Resizable Grid & Live Stream Mode
│   ├── workspace_reports.py       # Workspace 3: Report Builder (HTML / JSON / CSV)
│   ├── workspace_ml.py            # Workspace 4: ML Studio, Arena, AutoML & XAI What-If Simulator
│   └── components/
│       ├── chart_theme.py         # Dark/Light high-contrast 8-hue Plotly styling helper
│       ├── filter_sidebar.py      # Dynamic Power BI-style slicer sidebar
│       ├── icons.py               # Offline monochrome Lucide inline SVG icons & theme-aware section headers
│       └── kpi_cards.py           # Executive KPI & cleaning delta cards
├── data/                          # Bundled multi-domain sample datasets
│   ├── retail_sales.csv           # 205 rows (sales transactions, missing values, duplicates)
│   ├── student_performance.xlsx   # 154 rows (academic metrics, binary pass/fail target, Excel)
│   └── industrial_sensors.csv     # 246 rows (hourly ISO-8601 telemetry for streaming & chronological ML)
├── tests/                         # Automated unit & AppTest integration suite (129 tests)
│   ├── conftest.py
│   ├── test_data_manager.py
│   ├── test_data_cleaning.py
│   ├── test_analytics_bi.py
│   ├── test_auto_bi_and_html.py
│   ├── test_canvas_layout.py
│   ├── test_stream_engine.py
│   ├── test_nl_copilot.py
│   ├── test_persistence.py
│   ├── test_ml_pipeline.py
│   ├── test_xai_and_automl.py
│   ├── test_i18n.py
│   └── test_end_to_end.py
└── docs/
    ├── pybi_studio_technical_report.pdf   # Concise architectural, methodology & validation report (PDF)
    ├── pybi_studio_technical_report.tex   # LaTeX source for the technical report
    └── prompt_traceability.md             # Complete PROMPT-01 through PROMPT-16 engineering & audit log
```

### Key Engineering Guarantees
- **Strict Core/UI Decoupling**: Zero `streamlit` imports or references anywhere inside `core/` (verified automatically by unit tests).
- **Non-Destructive Immutability**: `inplace=True` is forbidden across the entire repository; every transformation copies input DataFrames and preserves `raw_df` intact.
- **Contract-Only Safe AI**: The Natural Language Copilot never invokes `eval()` or `exec()`. Every offline or LLM-generated response is strictly validated via Pydantic (`ChartSpec`, `KPISpec`, `FilterSpec`) and pre-validated against `apply_filters` / `build_chart`, with schema-only LLM payloads (zero raw rows sent).
- **Zero ML Data Leakage**: `target_col` cannot appear in `feature_cols`; all preprocessing and `RandomizedSearchCV` tuning execute strictly inside training splits (`X_train, y_train`), and evaluation metrics + permutation importance run exclusively on held-out test sets (`X_test, y_test`).
- **Zero Unhandled UI Crashes**: All core edge cases (empty frames, 0-row filters, 100% `NaN` columns, single-class test splits, malformed JSON, network failures) raise typed `PyBIError` subclasses caught cleanly in `ui/`.

---

## Quickstart & Verification

### 1. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch PyBI Studio
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### 3. Run the Full Automated Test Suite (129 Tests)
```bash
pytest -v
```
To run with Python warnings surfaced:
```bash
pytest -v -W default
```
