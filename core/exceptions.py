"""Custom domain exceptions for PyBI Studio.

All core modules raise these typed exceptions so the UI layer can catch them
and render actionable, user-friendly feedback without unhandled tracebacks.
"""

from __future__ import annotations


class PyBIError(Exception):
    """Base exception for all PyBI Studio domain errors.

    Args:
        message: Human-readable error summary suitable for UI display.
        details: Optional technical context for diagnostics or logging.
    """

    def __init__(self, message: str, details: str | None = None) -> None:
        self.message: str = message
        self.details: str | None = details
        full_message = f"{message} ({details})" if details else message
        super().__init__(full_message)


class DatasetValidationError(PyBIError):
    """Raised when an input file or DataFrame fails structural or format validation."""


class EmptyDatasetError(PyBIError):
    """Raised when a dataset, file, or filtered result contains zero usable rows or columns."""


class IncompatibleSelectionError(PyBIError):
    """Raised when a user selection is incompatible with the selected columns or logical types."""


class MLConfigurationError(PyBIError):
    """Raised when a machine learning configuration violates integrity or validity constraints."""


class SchemaMismatchError(PyBIError):
    """Raised when a saved ReportConfig references columns missing from the active dataset."""
