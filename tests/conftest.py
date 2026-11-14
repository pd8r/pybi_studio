"""Shared pytest fixtures for PyBI Studio tests."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the root directory of the PyBI Studio repository."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def data_dir(project_root: Path) -> Path:
    """Return the path to the sample datasets directory."""
    return project_root / "data"


@pytest.fixture(scope="session")
def sample_dataset_paths(data_dir: Path) -> dict[str, Path]:
    """Return paths to all three generated domain sample datasets."""
    return {
        "retail": data_dir / "retail_sales.csv",
        "student": data_dir / "student_performance.xlsx",
        "sensors": data_dir / "industrial_sensors.csv",
    }


@pytest.fixture
def empty_xlsx_bytes() -> bytes:
    """Create a valid empty .xlsx workbook containing only a header row."""
    buf = io.BytesIO()
    pd.DataFrame(columns=["col_a", "col_b"]).to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()
