"""Execute a declared :class:`TransformOperation` against a DataFrame.

The executor is the only boundary that touches both validation and application.
It never mutates the caller's frame, never evaluates expressions, and never
embeds cell values in default evidence.
"""

from __future__ import annotations

from types import MappingProxyType

import pandas as pd

from aidatasetkit.core.arguments import require_instance
from aidatasetkit.core.exceptions import (
    ConfigurationError,
    SchemaError,
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.transform.operations import get_handler
from aidatasetkit.transform.output import HandlerOutput
from aidatasetkit.transform.types import (
    FILTER_ROWS,
    GROUP_AGGREGATE,
    MAP_CATEGORIES,
    PIVOT,
    REPLACE_VALUES,
    TransformLimits,
    TransformOperation,
    TransformResult,
    UNPIVOT,
)

_LIMITED_OPS = frozenset(
    {
        FILTER_ROWS,
        REPLACE_VALUES,
        MAP_CATEGORIES,
        GROUP_AGGREGATE,
        PIVOT,
        UNPIVOT,
    }
)

__all__ = ["apply_transform"]


def apply_transform(
    frame: pd.DataFrame,
    operation: TransformOperation,
    *,
    limits: TransformLimits | None = None,
    timeout_seconds: float | None = None,
) -> TransformResult:
    """Validate and apply ``operation``, returning a new frame plus evidence.

    ``timeout_seconds`` installs a cooperative deadline (G11-09). Expiry raises
    :class:`~aidatasetkit.core.timeout.OperationTimeoutError` and does not return
    a successful partial frame. Cooperative checks run around handler execution;
    they do not hard-kill native code inside pandas.
    """
    from aidatasetkit.core.timeout import operation_deadline

    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )
    if not isinstance(operation, TransformOperation):
        raise ValidationError(
            f"A TransformOperation is required, got {type(operation).__name__}."
        )

    with operation_deadline(timeout_seconds):
        return _apply_transform_body(frame, operation, limits=limits)


def _apply_transform_body(
    frame: pd.DataFrame,
    operation: TransformOperation,
    *,
    limits: TransformLimits | None,
) -> TransformResult:
    from aidatasetkit.core.timeout import check_deadline

    policy = (
        TransformLimits()
        if limits is None
        else require_instance(limits, TransformLimits, name="limits")
    )
    _reject_duplicate_columns(frame)
    _enforce_limits(frame, policy)
    check_deadline()

    handler = get_handler(operation.operation_id)
    if handler is None:
        raise ConfigurationError(
            f"Unknown transform operation {operation.operation_id!r}."
        )

    input_fp = dataset_fingerprint(frame)
    input_schema_fp = schema_fingerprint(frame)
    input_rows = int(len(frame))
    input_cols = int(frame.shape[1])

    if operation.operation_id in _LIMITED_OPS:
        output = handler(frame, operation.parameters, limits=policy)
    else:
        output = handler(frame, operation.parameters)
    check_deadline()

    if not isinstance(output, HandlerOutput):
        raise ValidationError(
            "Transform handler must return HandlerOutput, "
            f"got {type(output).__name__}."
        )
    if not isinstance(output.frame, pd.DataFrame):
        raise ValidationError(
            "Transform handler must return a pandas DataFrame payload, "
            f"got {type(output.frame).__name__}."
        )
    if output.frame is frame:
        raise ValidationError(
            "Transform handler must return a new DataFrame, not the input object."
        )

    metrics = {
        str(key): int(value) for key, value in dict(output.metrics).items()
    }
    return TransformResult(
        frame=output.frame,
        operation=operation,
        input_row_count=input_rows,
        input_column_count=input_cols,
        output_row_count=int(len(output.frame)),
        output_column_count=int(output.frame.shape[1]),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(output.frame),
        input_schema_fingerprint=input_schema_fp,
        output_schema_fingerprint=schema_fingerprint(output.frame),
        warnings=tuple(output.warnings),
        metrics=MappingProxyType(metrics),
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
