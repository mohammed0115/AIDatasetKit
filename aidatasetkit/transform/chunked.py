"""Chunked execution of row-local transforms (G11-07).

A transform may be chunked only when each output row depends on its own input
row alone. Then cutting the frame into row ranges, transforming each range
and concatenating the results gives exactly what :func:`apply_transform`
gives for the whole frame. Anything that looks at more than one row cannot be
chunked this way, and is refused rather than approximated:

* sort, group/aggregate, pivot/unpivot, joins, duplicate removal, scaling
  fits -- the operation ids outside :data:`CHUNKABLE_OPERATIONS`;
* ``fill_missing`` with ``mean``, ``median`` or ``mode`` (a whole-column
  statistic: averaging per-chunk means would be wrong) or ``ffill``/``bfill``
  (they carry values across rows, and so across chunk boundaries);
* ``cast_columns`` to ``date`` (the date parser infers one format from the
  values it is given, so two chunks may parse the same text differently).

Contract
--------
- Boundaries: contiguous row ranges of at most ``chunk_rows`` rows; no empty
  chunk is ever produced.
- Merge: concatenation in input order; the original index labels are kept.
- Limits: the whole input is checked against ``TransformLimits`` *before* any
  chunk is processed, so an oversized frame is refused before work starts.
- Metrics: every metric of a chunkable operation is a count, and counts are
  summed. Warnings are kept once each, in first-seen order.
- Dtypes: if chunks disagree on a column's dtype (for example a chunk whose
  text column is entirely missing), the chunked result cannot be proved equal
  to the whole-frame result. The whole frame is then transformed in one pass
  instead, and the result carries the warning ``chunked_fallback:dtype:<column>``.
- Missing values: in an ``object`` column pandas re-infers types per call, so
  a chunk whose column is entirely missing can come back with a different
  missing marker than the whole frame would give (pandas 2: ``nan`` instead
  of ``pd.NA``) while the dtype still agrees. If an ``object`` column is
  entirely missing in some chunks but not in others, or chunks use different
  missing markers (``None``, ``nan``, ``pd.NA``, ``NaT``) in it, the whole
  frame is transformed in one pass instead (``chunked_fallback:missing:<column>``).
- Failure: the first failing chunk raises; no partial frame is returned. The
  exception type is the whole-frame one; counts in its message refer to the
  chunk that failed.
- Deadline: ``timeout_seconds`` installs a cooperative deadline checked
  between chunks (see :mod:`aidatasetkit.core.timeout`).
- Memory: input and output are both held in memory, as in the whole-frame
  path; chunking bounds the operation's temporaries, not the result. Bounded
  memory for files larger than memory is
  :func:`aidatasetkit.profiling.chunked.profile_delimited_chunks`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

import pandas as pd

from aidatasetkit.core.arguments import is_option, require_instance
from aidatasetkit.core.exceptions import ConfigurationError, ValidationError
from aidatasetkit.core.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.core.timeout import check_deadline, operation_deadline
from aidatasetkit.transform.executor import (
    _enforce_limits,
    _reject_duplicate_columns,
    apply_transform,
)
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
    "chunking_refusal",
    "is_chunkable_operation",
]

#: Operation ids that are row-local for at least some parameters. Whether a
#: particular operation is chunkable also depends on its parameters: see
#: :func:`chunking_refusal`.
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


def chunking_refusal(operation: TransformOperation) -> str | None:
    """Why ``operation`` cannot be chunked exactly, or ``None`` when it can."""
    op_id = operation.operation_id
    if not is_option(op_id, CHUNKABLE_OPERATIONS, name="op_id"):
        return (
            f"operation {op_id!r} is not row-local; chunkable operations are "
            f"{sorted(CHUNKABLE_OPERATIONS)}"
        )
    parameters: Mapping[str, object] = operation.parameters
    if op_id == FILL_MISSING and parameters.get("strategy") != "constant":
        return (
            f"fill_missing strategy {parameters.get('strategy')!r} uses a whole-column "
            "statistic or carries values across rows; only 'constant' is row-local"
        )
    if op_id == CAST_COLUMNS:
        casts = parameters.get("casts")
        if isinstance(casts, tuple) and any(
            isinstance(item, Mapping) and item.get("to") == "date" for item in casts
        ):
            return "casting to date infers a format from the values seen, which differs by chunk"
    if op_id == PARSE_DATES:
        formats = parameters.get("formats")
        if isinstance(formats, tuple) and len(formats) > 1:
            return (
                "parse_dates with several formats reports mixed formats over the "
                "whole column, which no single chunk sees"
            )
    return None


#: Warnings of the form ``<prefix>:<column>:<count>`` whose counts add up across
#: chunks, so a chunked run reports the same totals as a whole-frame run.
_COUNTED_WARNINGS = frozenset(
    {
        "cast_failed",
        "cast_non_ascii_digits",
        "cast_phone_like",
        "parse_dates_failed",
    }
)


def _merge_counted(warnings: list[str]) -> tuple[str, ...]:
    """Deduplicate, summing the counts of :data:`_COUNTED_WARNINGS` per column."""
    totals: dict[str, int] = {}
    merged: list[str] = []
    for warning in warnings:
        prefix = warning.split(":", 1)[0]
        head, _, tail = warning.rpartition(":")
        if prefix in _COUNTED_WARNINGS and head and tail.isdigit():
            if head not in totals:
                merged.append(head)
                totals[head] = 0
            totals[head] += int(tail)
        elif warning not in merged:
            merged.append(warning)
    return tuple(f"{item}:{totals[item]}" if item in totals else item for item in merged)


def is_chunkable_operation(operation: TransformOperation | str) -> bool:
    """True when ``operation`` can be chunked exactly.

    Given an operation id, answers whether the id is ever chunkable; given a
    :class:`TransformOperation`, also checks its parameters.
    """
    if isinstance(operation, TransformOperation):
        return chunking_refusal(operation) is None
    return operation in CHUNKABLE_OPERATIONS


def apply_transform_chunked(
    frame: pd.DataFrame,
    operation: TransformOperation,
    *,
    chunk_rows: int = 10_000,
    limits: TransformLimits | None = None,
    timeout_seconds: float | None = None,
) -> TransformResult:
    """Apply a row-local transform in chunks; the result equals ``apply_transform``.

    Raises:
        ConfigurationError: ``operation`` cannot be chunked exactly (see
            :func:`chunking_refusal`).
        ValidationError: ``chunk_rows`` is not a positive integer.
        TransformResourceLimitError: the input exceeds ``limits`` (checked
            before any chunk runs).
        OperationTimeoutError: the cooperative deadline expired.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(f"A pandas DataFrame is required, got {type(frame).__name__}.")
    if not isinstance(operation, TransformOperation):
        raise ValidationError(
            f"A TransformOperation is required, got {type(operation).__name__}."
        )
    refusal = chunking_refusal(operation)
    if refusal is not None:
        raise ConfigurationError(f"Operation cannot be chunked exactly: {refusal}.")
    if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows < 1:
        raise ValidationError("chunk_rows must be a positive integer.")

    policy = (
        TransformLimits()
        if limits is None
        else require_instance(limits, TransformLimits, name="limits")
    )
    _reject_duplicate_columns(frame)
    _enforce_limits(frame, policy)

    with operation_deadline(timeout_seconds):
        if len(frame) <= chunk_rows:
            return apply_transform(frame, operation, limits=policy)

        outputs: list[pd.DataFrame] = []
        warnings: list[str] = []
        metrics: dict[str, int] = {}
        for start in range(0, len(frame), chunk_rows):
            check_deadline()
            result = apply_transform(
                frame.iloc[start : start + chunk_rows], operation, limits=policy
            )
            outputs.append(result.frame)
            warnings.extend(result.warnings)
            for key, value in result.metrics.items():
                if not isinstance(value, int) or isinstance(value, bool):
                    return _whole_frame(frame, operation, policy, f"metric:{key}")
                metrics[str(key)] = metrics.get(str(key), 0) + value

        for position, column in enumerate(outputs[0].columns):
            dtypes = {str(part.iloc[:, position].dtype) for part in outputs}
            if len(dtypes) > 1:
                return _whole_frame(frame, operation, policy, f"dtype:{column}")
            if dtypes == {"object"} and _missing_markers_disagree(
                [part.iloc[:, position] for part in outputs]
            ):
                return _whole_frame(frame, operation, policy, f"missing:{column}")

        check_deadline()
        combined = pd.concat(outputs, axis=0)
        del outputs
        _enforce_limits(combined, policy)
        return TransformResult(
            frame=combined,
            operation=operation,
            input_row_count=int(len(frame)),
            input_column_count=int(frame.shape[1]),
            output_row_count=int(len(combined)),
            output_column_count=int(combined.shape[1]),
            input_fingerprint=dataset_fingerprint(frame),
            output_fingerprint=dataset_fingerprint(combined),
            input_schema_fingerprint=schema_fingerprint(frame),
            output_schema_fingerprint=schema_fingerprint(combined),
            warnings=_merge_counted(warnings),
            metrics=MappingProxyType(metrics),
        )


def _missing_marker(value: object) -> str:
    if value is None:
        return "None"
    if value is pd.NA:
        return "NA"
    if value is pd.NaT:
        return "NaT"
    return "nan"


def _missing_markers_disagree(parts: list[pd.Series]) -> bool:
    """True if per-chunk inference could have changed how missing values look."""
    all_missing = [bool(part.isna().all()) for part in parts]
    if any(all_missing) and not all(all_missing):
        return True
    markers: set[str] = set()
    for part in parts:
        missing = part[part.isna()]
        markers.update(_missing_marker(value) for value in missing.tolist())
        if len(markers) > 1:
            return True
    return False


def _whole_frame(
    frame: pd.DataFrame, operation: TransformOperation, policy: TransformLimits, reason: str
) -> TransformResult:
    """Chunks could not be proved equal to the whole frame: run it in one pass."""
    check_deadline()
    result = apply_transform(frame, operation, limits=policy)
    return replace(result, warnings=(*result.warnings, f"chunked_fallback:{reason}"))
