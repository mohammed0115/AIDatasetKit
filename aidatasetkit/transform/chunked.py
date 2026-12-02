"""Chunked execution for row-partitionable transforms (G11-07).

Supported operations process independent row slices and concatenate results in
input order. Aggregation, pivot, sort, join, and duplicate-collapse operations
are **not** chunkable here — claiming otherwise would be incorrect.

Contract
--------
- Chunk boundaries: contiguous row ranges of at most ``chunk_rows``.
- Aggregation/merge: ``pandas.concat`` along axis 0; no reindexing beyond
  preserving the original index labels from each chunk.
- Ordering: input row order preserved.
- Dtypes / missing values: same handlers as :func:`apply_transform`.
- Numerical precision: identical to the non-chunked path for supported ops.
- Resource bounds: each chunk respects ``TransformLimits``; final frame size is
  checked against the same limits.
- Failure: first chunk failure aborts; no successful partial frame is returned.
- Empty input: delegates to :func:`apply_transform`.
- Exact equivalence: discrete outputs must ``equals`` the non-chunked result
  (verified in acceptance tests).
"""

from __future__ import annotations

from types import MappingProxyType

import pandas as pd

from aidatasetkit.core.exceptions import ConfigurationError, ValidationError
from aidatasetkit.core.timeout import check_deadline, operation_deadline
from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.types import (
    CAST_COLUMNS,
    CLEAN_NUMERIC,
    DROP_COLUMNS,
    DROP_MISSING,
    FILL_MISSING,
    MAP_CATEGORIES,
    NORMALIZE_TEXT,
    PARSE_DATES,
    RENAME_COLUMNS,
    REORDER_COLUMNS,
    REPLACE_VALUES,
    SELECT_COLUMNS,
    TransformLimits,
    TransformOperation,
    TransformResult,
)

__all__ = [
    "CHUNKABLE_OPERATIONS",
    "apply_transform_chunked",
    "is_chunkable_operation",
]

CHUNKABLE_OPERATIONS = frozenset(
    {
        NORMALIZE_TEXT,
        SELECT_COLUMNS,
        MAP_CATEGORIES,
        DROP_COLUMNS,
        DROP_MISSING,
        FILL_MISSING,
        REPLACE_VALUES,
        CAST_COLUMNS,
        CLEAN_NUMERIC,
        PARSE_DATES,
        RENAME_COLUMNS,
        REORDER_COLUMNS,
    }
)


def is_chunkable_operation(operation_id: str) -> bool:
    return operation_id in CHUNKABLE_OPERATIONS


def apply_transform_chunked(
    frame: pd.DataFrame,
    operation: TransformOperation,
    *,
    chunk_rows: int = 10_000,
    limits: TransformLimits | None = None,
    timeout_seconds: float | None = None,
) -> TransformResult:
    """Apply a row-partitionable transform in chunks.

    Raises:
        ConfigurationError: If ``operation`` is not in :data:`CHUNKABLE_OPERATIONS`.
        ValueError: If ``chunk_rows`` is not a positive integer.
        OperationTimeoutError: If a cooperative deadline expires between chunks.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )
    if not isinstance(operation, TransformOperation):
        raise ValidationError(
            f"A TransformOperation is required, got {type(operation).__name__}."
        )
    if operation.operation_id not in CHUNKABLE_OPERATIONS:
        raise ConfigurationError(
            f"Operation {operation.operation_id!r} is not safely chunkable. "
            f"Supported: {sorted(CHUNKABLE_OPERATIONS)}."
        )
    if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows < 1:
        raise ValueError("chunk_rows must be a positive integer.")

    with operation_deadline(timeout_seconds):
        if len(frame) <= chunk_rows:
            check_deadline()
            return apply_transform(frame, operation, limits=limits)

        input_fp = dataset_fingerprint(frame)
        input_schema_fp = schema_fingerprint(frame)
        input_rows = int(len(frame))
        input_cols = int(frame.shape[1])

        outputs: list[pd.DataFrame] = []
        warnings: list[str] = []
        metrics: dict[str, int] = {}
        for start in range(0, len(frame), chunk_rows):
            check_deadline()
            chunk = frame.iloc[start : start + chunk_rows]
            if len(chunk) == 0:
                continue
            result = apply_transform(chunk, operation, limits=limits)
            outputs.append(result.frame)
            warnings.extend(result.warnings)
            for key, value in dict(result.metrics).items():
                metrics[str(key)] = metrics.get(str(key), 0) + int(value)

        check_deadline()
        combined = pd.concat(outputs, axis=0)
        policy = limits if limits is not None else TransformLimits()
        from aidatasetkit.transform.executor import _enforce_limits

        _enforce_limits(combined, policy)

        return TransformResult(
            frame=combined,
            operation=operation,
            input_row_count=input_rows,
            input_column_count=input_cols,
            output_row_count=int(len(combined)),
            output_column_count=int(combined.shape[1]),
            input_fingerprint=input_fp,
            output_fingerprint=dataset_fingerprint(combined),
            input_schema_fingerprint=input_schema_fp,
            output_schema_fingerprint=schema_fingerprint(combined),
            warnings=tuple(dict.fromkeys(warnings)),
            metrics=MappingProxyType(metrics),
        )
