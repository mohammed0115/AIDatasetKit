"""Contracts for general-purpose tabular transformations.

These types describe *what* to run and *what* came back. They do not know about
model preprocessing, schema contracts, or audit artifact schema versions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import pandas as pd

__all__ = [
    "SELECT_COLUMNS",
    "TransformLimits",
    "TransformOperation",
    "TransformResult",
    "select_columns_operation",
]

#: Defaults align with :class:`~aidatasetkit.ingestion.types.IngestionLimits`
#: so a table that fits the ingestion envelope can be transformed under the
#: same row/column/cell budget. This is not a second configuration framework.
_DEFAULT_MAX_ROWS = 1_000_000
_DEFAULT_MAX_COLUMNS = 1_000
_DEFAULT_MAX_CELLS = 10_000_000

SELECT_COLUMNS = "select_columns"


@dataclass(frozen=True, slots=True)
class TransformLimits:
    """Finite resource policy applied before an in-memory transform runs."""

    max_rows: int | None = _DEFAULT_MAX_ROWS
    max_columns: int | None = _DEFAULT_MAX_COLUMNS
    max_cells: int | None = _DEFAULT_MAX_CELLS

    def __post_init__(self) -> None:
        for name in ("max_rows", "max_columns", "max_cells"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer or None.")


@dataclass(frozen=True, slots=True)
class TransformOperation:
    """A declared transform: stable id plus explicit parameters.

    Parameters are stored behind :class:`types.MappingProxyType`. Nested
    mutable values are rejected at construction so recorded evidence cannot
    drift afterward. Callables are refused — no arbitrary execution channel.
    """

    operation_id: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("operation_id must be a non-empty string.")
        if not isinstance(self.parameters, Mapping):
            raise ValueError("parameters must be a mapping.")
        frozen = {str(key): _freeze(value) for key, value in self.parameters.items()}
        object.__setattr__(self, "parameters", MappingProxyType(frozen))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "parameters": {key: _jsonable(value) for key, value in self.parameters.items()},
        }


def select_columns_operation(columns: Sequence[str]) -> TransformOperation:
    """Build the G3-W1 vertical-slice operation: keep the named columns, in order."""
    if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
        raise ValueError("columns must be a sequence of column names.")
    names = tuple(columns)
    if not names:
        raise ValueError("columns must contain at least one column name.")
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise ValueError(f"columns[{index}] must be a non-empty string.")
    if len(set(names)) != len(names):
        raise ValueError("columns must contain unique names.")
    return TransformOperation(
        operation_id=SELECT_COLUMNS,
        parameters={"columns": names},
    )


@dataclass(frozen=True, slots=True)
class TransformResult:
    """Outcome of one transform execution.

    ``frame`` is a new table. :meth:`to_dict` never embeds cell values — only
    counts, fingerprints, declared parameter identifiers, and warnings.
    """

    frame: pd.DataFrame
    operation: TransformOperation
    input_row_count: int
    input_column_count: int
    output_row_count: int
    output_column_count: int
    input_fingerprint: str
    output_fingerprint: str
    input_schema_fingerprint: str
    output_schema_fingerprint: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Structured evidence without the data payload."""
        return {
            "operation": self.operation.to_dict(),
            "input_row_count": self.input_row_count,
            "input_column_count": self.input_column_count,
            "output_row_count": self.output_row_count,
            "output_column_count": self.output_column_count,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "input_schema_fingerprint": self.input_schema_fingerprint,
            "output_schema_fingerprint": self.output_schema_fingerprint,
            "warnings": list(self.warnings),
        }


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        raise ValueError("parameters must not contain set values.")
    if callable(value):
        raise ValueError("parameters must not contain callables.")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value
