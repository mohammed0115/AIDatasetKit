"""Execute a declared :class:`TransformOperation` against a DataFrame.

The executor is the only boundary that touches both validation and application.
It never mutates the caller's frame, never evaluates expressions, and never
embeds cell values in errors or evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import (
    ConfigurationError,
    SchemaError,
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.transform.types import (
    SELECT_COLUMNS,
    TransformLimits,
    TransformOperation,
    TransformResult,
)

__all__ = ["apply_transform"]

_Handler = Callable[[pd.DataFrame, Mapping[str, Any]], pd.DataFrame]


def apply_transform(
    frame: pd.DataFrame,
    operation: TransformOperation,
    *,
    limits: TransformLimits | None = None,
) -> TransformResult:
    """Validate and apply ``operation``, returning a new frame plus evidence.

    Args:
        frame: Source table. Read only; never modified.
        operation: Declared operation with explicit parameters.
        limits: Optional resource policy. Defaults match the ingestion envelope.

    Raises:
        ValidationError: ``frame`` is not a DataFrame or parameters are unusable.
        SchemaError: Duplicate column labels.
        ConfigurationError: Unknown ``operation_id``.
        TransformResourceLimitError: Shape exceeds configured limits.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )
    if not isinstance(operation, TransformOperation):
        raise ValidationError(
            f"A TransformOperation is required, got {type(operation).__name__}."
        )

    policy = limits if limits is not None else TransformLimits()
    _reject_duplicate_columns(frame)
    _enforce_limits(frame, policy)

    handler = _HANDLERS.get(operation.operation_id)
    if handler is None:
        raise ConfigurationError(
            f"Unknown transform operation {operation.operation_id!r}."
        )

    input_fp = dataset_fingerprint(frame)
    input_schema_fp = schema_fingerprint(frame)
    input_rows = int(len(frame))
    input_cols = int(frame.shape[1])

    try:
        output = handler(frame, operation.parameters)
    except Exception:
        # Failure must not leave the caller's frame altered.
        raise

    if not isinstance(output, pd.DataFrame):
        raise ValidationError(
            "Transform handler must return a pandas DataFrame, "
            f"got {type(output).__name__}."
        )
    if output is frame:
        raise ValidationError(
            "Transform handler must return a new DataFrame, not the input object."
        )

    return TransformResult(
        frame=output,
        operation=operation,
        input_row_count=input_rows,
        input_column_count=input_cols,
        output_row_count=int(len(output)),
        output_column_count=int(output.shape[1]),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(output),
        input_schema_fingerprint=input_schema_fp,
        output_schema_fingerprint=schema_fingerprint(output),
        warnings=(),
    )


def _reject_duplicate_columns(frame: pd.DataFrame) -> None:
    labels = [str(label) for label in frame.columns]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise SchemaError(
            f"Duplicate column labels are not supported: {duplicates}. "
            "Rename or drop them before transforming."
        )


def _enforce_limits(frame: pd.DataFrame, limits: TransformLimits) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"Frame exceeds the transform row limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TransformResourceLimitError(
            f"Frame exceeds the transform column limit ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    cells = rows * cols
    if limits.max_cells is not None and cols > 0 and cells > limits.max_cells:
        raise TransformResourceLimitError(
            f"Frame exceeds the transform cell limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )


def _select_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> pd.DataFrame:
    columns = parameters.get("columns")
    if not isinstance(columns, tuple) or not columns:
        raise ValidationError(
            "select_columns requires a non-empty 'columns' parameter."
        )
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        # Column names are identifiers from the caller's declaration; safe to cite.
        raise ValidationError(
            f"select_columns references missing column(s): {missing}."
        )
    # Copy so the result is independent of the source block manager.
    return frame.loc[:, list(columns)].copy()


_HANDLERS: dict[str, _Handler] = {
    SELECT_COLUMNS: _select_columns,
}
