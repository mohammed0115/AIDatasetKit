"""G3-11 foundational table joins (shared substrate for future G7-W2/W3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.transform.types import (
    JOIN_TABLES,
    TransformLimits,
    TransformOperation,
    _unique_names,
    operation_evidence,
)

__all__ = [
    "JoinResult",
    "join_tables_operation",
    "apply_join",
]

_JOIN_TYPES = frozenset({"inner", "left", "right", "outer"})
_NULL_KEY_POLICIES = frozenset({"drop", "error"})
_DUP_KEY_POLICIES = frozenset({"allow", "error"})
_COLLISION_POLICIES = frozenset({"error", "suffix"})


@dataclass(frozen=True, slots=True)
class JoinResult:
    frame: pd.DataFrame
    operation: TransformOperation
    left_row_count: int
    right_row_count: int
    output_row_count: int
    output_column_count: int
    left_fingerprint: str
    right_fingerprint: str
    output_fingerprint: str
    left_schema_fingerprint: str
    right_schema_fingerprint: str
    output_schema_fingerprint: str
    matched_row_count: int
    left_unmatched_row_count: int
    right_unmatched_row_count: int
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": operation_evidence(self.operation),
            "left_row_count": self.left_row_count,
            "right_row_count": self.right_row_count,
            "output_row_count": self.output_row_count,
            "output_column_count": self.output_column_count,
            "left_fingerprint": self.left_fingerprint,
            "right_fingerprint": self.right_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "left_schema_fingerprint": self.left_schema_fingerprint,
            "right_schema_fingerprint": self.right_schema_fingerprint,
            "output_schema_fingerprint": self.output_schema_fingerprint,
            "matched_row_count": self.matched_row_count,
            "left_unmatched_row_count": self.left_unmatched_row_count,
            "right_unmatched_row_count": self.right_unmatched_row_count,
            "warnings": list(self.warnings),
            "metrics": {str(k): int(v) for k, v in self.metrics.items()},
        }


def join_tables_operation(
    *,
    left_on: Sequence[str],
    right_on: Sequence[str],
    how: str = "inner",
    null_keys: str = "drop",
    duplicate_keys: str = "allow",
    collisions: str = "suffix",
    suffixes: tuple[str, str] = ("_x", "_y"),
) -> TransformOperation:
    """Declare a two-table join. Execute with :func:`apply_join`."""
    if how not in _JOIN_TYPES:
        raise ValueError(f"how must be one of {sorted(_JOIN_TYPES)}, got {how!r}.")
    if null_keys not in _NULL_KEY_POLICIES:
        raise ValueError(f"null_keys must be one of {sorted(_NULL_KEY_POLICIES)}.")
    if duplicate_keys not in _DUP_KEY_POLICIES:
        raise ValueError(
            f"duplicate_keys must be one of {sorted(_DUP_KEY_POLICIES)}."
        )
    if collisions not in _COLLISION_POLICIES:
        raise ValueError(f"collisions must be one of {sorted(_COLLISION_POLICIES)}.")
    left_keys = _unique_names(left_on, field="left_on", allow_empty=False)
    right_keys = _unique_names(right_on, field="right_on", allow_empty=False)
    if len(left_keys) != len(right_keys):
        raise ValueError("left_on and right_on must have the same length.")
    if not isinstance(suffixes, tuple) or len(suffixes) != 2:
        raise ValueError("suffixes must be a pair of strings.")
    if not all(isinstance(item, str) and item for item in suffixes):
        raise ValueError("suffixes must be non-empty strings.")
    if suffixes[0] == suffixes[1]:
        raise ValueError("suffixes must differ.")
    return TransformOperation(
        operation_id=JOIN_TABLES,
        parameters={
            "left_on": left_keys,
            "right_on": right_keys,
            "how": how,
            "null_keys": null_keys,
            "duplicate_keys": duplicate_keys,
            "collisions": collisions,
            "suffixes": suffixes,
            "key_count": len(left_keys),
        },
    )


def apply_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    operation: TransformOperation,
    *,
    limits: TransformLimits | None = None,
) -> JoinResult:
    """Execute a declared join with projected-size guards and multi-input evidence."""
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise ValidationError("apply_join requires two pandas DataFrames.")
    if not isinstance(operation, TransformOperation):
        raise ValidationError("apply_join requires a TransformOperation.")
    if operation.operation_id != JOIN_TABLES:
        raise ValidationError(
            f"apply_join expects operation_id {JOIN_TABLES!r}, "
            f"got {operation.operation_id!r}."
        )
    policy = limits if limits is not None else TransformLimits()
    _reject_duplicate_columns(left, "left")
    _reject_duplicate_columns(right, "right")

    params = operation.parameters
    left_on = list(params["left_on"])
    right_on = list(params["right_on"])
    _require(left, left_on, "left")
    _require(right, right_on, "right")
    _check_key_dtypes(left, right, left_on, right_on)

    left_work = left.copy()
    right_work = right.copy()
    left_dropped = right_dropped = 0
    if params["null_keys"] == "drop":
        before = len(left_work)
        left_work = left_work.dropna(subset=left_on)
        left_dropped = before - len(left_work)
        before = len(right_work)
        right_work = right_work.dropna(subset=right_on)
        right_dropped = before - len(right_work)
    else:
        if left_work[left_on].isna().any(axis=None) or right_work[right_on].isna().any(
            axis=None
        ):
            raise ValidationError(
                "join_tables null_keys='error' refused nulls in join keys "
                "(key values omitted from this message)."
            )

    if params["duplicate_keys"] == "error":
        if left_work.duplicated(subset=left_on).any():
            raise ValidationError(
                "join_tables duplicate_keys='error' refused duplicate left keys "
                "(values omitted)."
            )
        if right_work.duplicated(subset=right_on).any():
            raise ValidationError(
                "join_tables duplicate_keys='error' refused duplicate right keys "
                "(values omitted)."
            )

    # Projected size: for each left key multiplicity × right multiplicity.
    projected = _estimate_join_rows(left_work, right_work, left_on, right_on, params["how"])
    non_key_left = [c for c in left_work.columns if c not in left_on]
    non_key_right = [c for c in right_work.columns if c not in right_on]
    overlap = set(non_key_left) & set(non_key_right)
    if overlap and params["collisions"] == "error":
        raise ValidationError(
            f"join_tables column collisions refused: {sorted(overlap)}."
        )
    projected_cols = (
        len(left_on)
        + len(non_key_left)
        + len(non_key_right)
        + (len(overlap) if params["collisions"] == "suffix" else 0)
    )
    # Conservative column estimate
    projected_cols = len(left_work.columns) + len(
        [c for c in right_work.columns if c not in right_on]
    )
    _enforce_projected(projected, projected_cols, policy)

    how = params["how"]
    suffixes = tuple(params["suffixes"])
    merged = pd.merge(
        left_work,
        right_work,
        how=how,
        left_on=left_on,
        right_on=right_on,
        suffixes=suffixes,
        sort=False,
    ).copy()
    # Deterministic order: stable by left appearance then right
    merged = merged.reset_index(drop=True)
    if len(merged) > projected * 1.01 + 1:
        # Guard against estimator failure / cartesian surprise
        raise TransformResourceLimitError(
            f"join_tables materialised more rows than projected "
            f"({len(merged)} > {projected}).",
            limit_name="max_rows",
            configured_limit=policy.max_rows,
            observed_value=int(len(merged)),
        )
    _enforce_output(merged, policy)

    matched, left_unmatched, right_unmatched = _match_counts(
        left_work, right_work, left_on, right_on, how, merged
    )

    metrics = {
        "left_null_key_rows_dropped": int(left_dropped),
        "right_null_key_rows_dropped": int(right_dropped),
        "projected_row_count": int(projected),
        "key_count": int(params["key_count"]),
    }
    return JoinResult(
        frame=merged,
        operation=operation,
        left_row_count=int(len(left)),
        right_row_count=int(len(right)),
        output_row_count=int(len(merged)),
        output_column_count=int(merged.shape[1]),
        left_fingerprint=dataset_fingerprint(left),
        right_fingerprint=dataset_fingerprint(right),
        output_fingerprint=dataset_fingerprint(merged),
        left_schema_fingerprint=schema_fingerprint(left),
        right_schema_fingerprint=schema_fingerprint(right),
        output_schema_fingerprint=schema_fingerprint(merged),
        matched_row_count=int(matched),
        left_unmatched_row_count=int(left_unmatched),
        right_unmatched_row_count=int(right_unmatched),
        metrics=MappingProxyType(metrics),
    )


def _estimate_join_rows(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: list[str],
    right_on: list[str],
    how: str,
) -> int:
    left_counts = left.groupby(left_on, dropna=False, sort=False).size()
    right_counts = right.groupby(right_on, dropna=False, sort=False).size()
    # Align on key tuples
    left_keys = left_counts.index
    right_keys = right_counts.index
    common = left_keys.intersection(right_keys)
    matched = int((left_counts.reindex(common).fillna(0) * right_counts.reindex(common).fillna(0)).sum())
    if how == "inner":
        return matched
    left_only = int(left_counts.reindex(left_keys.difference(right_keys)).sum()) if how in {"left", "outer"} else 0
    right_only = int(right_counts.reindex(right_keys.difference(left_keys)).sum()) if how in {"right", "outer"} else 0
    if how == "left":
        return matched + left_only
    if how == "right":
        return matched + right_only
    return matched + left_only + right_only


def _match_counts(left, right, left_on, right_on, how, merged) -> tuple[int, int, int]:
    left_keys = left.groupby(left_on, dropna=False, sort=False).size()
    right_keys = right.groupby(right_on, dropna=False, sort=False).size()
    common = left_keys.index.intersection(right_keys.index)
    matched_left_rows = int(left_keys.reindex(common).fillna(0).sum())
    left_unmatched = int(left_keys.reindex(left_keys.index.difference(right_keys.index)).sum())
    right_unmatched = int(right_keys.reindex(right_keys.index.difference(left_keys.index)).sum())
    # Output matched contribution roughly for evidence
    return matched_left_rows, left_unmatched, right_unmatched


def _check_key_dtypes(left, right, left_on, right_on) -> None:
    for lcol, rcol in zip(left_on, right_on, strict=True):
        lnum = pd.api.types.is_numeric_dtype(left[lcol])
        rnum = pd.api.types.is_numeric_dtype(right[rcol])
        if lnum != rnum:
            raise ValidationError(
                "join_tables key dtype incompatibility between paired key columns "
                "(column names retained; values omitted)."
            )


def _require(frame, columns, side) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValidationError(f"join_tables {side} missing column(s): {missing}.")


def _reject_duplicate_columns(frame, side) -> None:
    labels = [str(c) for c in frame.columns]
    dups = sorted({c for c in labels if labels.count(c) > 1})
    if dups:
        raise ValidationError(f"join_tables {side} has duplicate columns: {dups}.")


def _enforce_projected(rows: int, cols: int, limits: TransformLimits) -> None:
    cells = rows * max(cols, 1)
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"join_tables projected rows exceed the limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TransformResourceLimitError(
            f"join_tables projected columns exceed the limit ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cells > limits.max_cells:
        raise TransformResourceLimitError(
            f"join_tables projected cells exceed the limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )


def _enforce_output(frame: pd.DataFrame, limits: TransformLimits) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    cells = rows * cols
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"join_tables output rows exceed the limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TransformResourceLimitError(
            f"join_tables output columns exceed the limit ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cols > 0 and cells > limits.max_cells:
        raise TransformResourceLimitError(
            f"join_tables output cells exceed the limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )
