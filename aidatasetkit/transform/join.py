"""G3-11 foundational table joins (shared substrate for future G7-W2/W3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.arguments import is_option, require_instance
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
    if not is_option(how, _JOIN_TYPES, name="how"):
        raise ValidationError(f"how must be one of {sorted(_JOIN_TYPES)}, got {how!r}.")
    if not is_option(null_keys, _NULL_KEY_POLICIES, name="null_keys"):
        raise ValidationError(f"null_keys must be one of {sorted(_NULL_KEY_POLICIES)}.")
    if not is_option(duplicate_keys, _DUP_KEY_POLICIES, name="duplicate_keys"):
        raise ValidationError(
            f"duplicate_keys must be one of {sorted(_DUP_KEY_POLICIES)}."
        )
    if not is_option(collisions, _COLLISION_POLICIES, name="collisions"):
        raise ValidationError(f"collisions must be one of {sorted(_COLLISION_POLICIES)}.")
    left_keys = _unique_names(left_on, field="left_on", allow_empty=False)
    right_keys = _unique_names(right_on, field="right_on", allow_empty=False)
    if len(left_keys) != len(right_keys):
        raise ValidationError("left_on and right_on must have the same length.")
    if not isinstance(suffixes, tuple) or len(suffixes) != 2:
        raise ValidationError("suffixes must be a pair of strings.")
    if not all(isinstance(item, str) and item for item in suffixes):
        raise ValidationError("suffixes must be non-empty strings.")
    if suffixes[0] == suffixes[1]:
        raise ValidationError("suffixes must differ.")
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
    policy = (
        TransformLimits()
        if limits is None
        else require_instance(limits, TransformLimits, name="limits")
    )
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

    # Projected size under pd.merge key equality (see _estimate_join_rows).
    projected = _estimate_join_rows(left_work, right_work, left_on, right_on, params["how"])
    non_key_right = [c for c in right_work.columns if c not in right_on]
    overlap = {c for c in left_work.columns if c not in left_on} & set(non_key_right)
    if overlap and params["collisions"] == "error":
        raise ValidationError(
            f"join_tables column collisions refused: {sorted(overlap)}."
        )
    # Conservative column estimate
    projected_cols = len(left_work.columns) + len(non_key_right)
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
    if len(merged) > projected:
        # Defence in depth: the projection follows pd.merge key equality, so
        # this cannot fire for supported key pairings. The projection itself is
        # the limit that was exceeded.
        raise TransformResourceLimitError(
            f"join_tables materialised more rows than projected "
            f"({len(merged)} > {projected}).",
            limit_name="projected_rows",
            configured_limit=int(projected),
            observed_value=int(len(merged)),
        )
    _enforce_output(merged, policy)

    matched, left_unmatched, right_unmatched = _match_counts(
        left_work, right_work, left_on, right_on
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
    """Exact output row count of ``pd.merge`` without materialising the join."""
    n_left, n_right = _key_count_table(left, right, left_on, right_on)
    both = (n_left > 0) & (n_right > 0)
    matched = sum(int(a) * int(b) for a, b in zip(n_left[both], n_right[both]))
    left_only = int(n_left[n_right == 0].sum())
    right_only = int(n_right[n_left == 0].sum())
    if how == "inner":
        return matched
    if how == "left":
        return matched + left_only
    if how == "right":
        return matched + right_only
    return matched + left_only + right_only


def _key_count_table(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: list[str],
    right_on: list[str],
) -> tuple[pd.Series, pd.Series]:
    """Per distinct key under ``pd.merge`` equality: (left rows, right rows).

    Each side is reduced to one row per distinct key with its multiplicity;
    the two count tables are then matched with pandas' own merge, so key
    equality (casting, categoricals, time zones) is pandas' by construction.
    Keys are first normalised the way ``pd.merge`` compares them (an integer
    key paired with a float key is compared as float64), so each distinct key
    on one side matches at most one distinct key on the other and the count
    table merge is bounded by ``len(left_counts) + len(right_counts)`` rows.
    Callers refuse unprojectable pairings first (:func:`_check_key_dtypes`).
    """
    lnorm, rnorm = _normalised_keys(left, right, left_on, right_on)
    names = list(lnorm.columns)
    ltable = (
        lnorm.groupby(names, dropna=False, sort=False, observed=True)
        .size().rename("n_left").reset_index()
    )
    rtable = (
        rnorm.groupby(names, dropna=False, sort=False, observed=True)
        .size().rename("n_right").reset_index()
    )
    try:
        counts = ltable.merge(rtable, on=names, how="outer", sort=False)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            "join_tables key dtype incompatibility between paired key columns: "
            "key equality cannot be projected (column names retained; values omitted)."
        ) from error
    if len(counts) > len(ltable) + len(rtable):
        raise ValidationError(
            "join_tables key equality is not one-to-one between distinct keys; "
            "the join size cannot be projected safely (values omitted)."
        )
    return (
        counts["n_left"].fillna(0).astype("int64"),
        counts["n_right"].fillna(0).astype("int64"),
    )


def _normalised_keys(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: list[str],
    right_on: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Key columns rewritten the way ``pd.merge`` compares each pair."""
    lcols: dict[str, pd.Series] = {}
    rcols: dict[str, pd.Series] = {}
    for index, (lname, rname) in enumerate(zip(left_on, right_on, strict=True)):
        lser = _decategorised(left[lname])
        rser = _decategorised(right[rname])
        if _key_class(lser) == "numeric" and (
            _is_float_key(lser) or _is_float_key(rser)
        ):
            lser = lser.astype("float64")
            rser = rser.astype("float64")
        lcols[f"k{index}"] = lser.reset_index(drop=True)
        rcols[f"k{index}"] = rser.reset_index(drop=True)
    return pd.DataFrame(lcols), pd.DataFrame(rcols)


def _decategorised(series: pd.Series) -> pd.Series:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.astype(series.dtype.categories.dtype)
    return series


def _is_float_key(series: pd.Series) -> bool:
    if pd.api.types.is_float_dtype(series.dtype):
        return True
    if series.dtype == object:
        return pd.api.types.infer_dtype(series, skipna=True) in {
            "floating", "mixed-integer-float", "decimal",
        }
    return False


def _key_class(series: pd.Series) -> str:
    """Equality family of a join key column.

    Keys join only within one family. ``bool`` never pairs with numbers
    (pandas would match ``True == 1``), naive and tz-aware datetimes never
    pair, and object columns are classified by their non-null values.
    """
    series = _decategorised(series)
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if isinstance(dtype, pd.DatetimeTZDtype):
        return "datetime_tz"
    if pd.api.types.is_datetime64_dtype(dtype):
        return "datetime"
    if pd.api.types.is_timedelta64_dtype(dtype):
        return "timedelta"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_string_dtype(dtype) and dtype != object:
        return "text"
    inferred = pd.api.types.infer_dtype(series, skipna=True)
    if inferred == "empty":
        return "empty"
    if inferred == "boolean":
        return "bool"
    if inferred in {"integer", "floating", "mixed-integer-float", "decimal"}:
        return "numeric"
    if inferred in {"string", "mixed", "mixed-integer"}:
        # Python equality between str/int/float objects is what both groupby
        # and merge use for object keys; it never pairs with typed columns.
        return "text" if inferred == "string" else "object"
    return f"object:{inferred}"


_COMPATIBLE_CLASSES = frozenset({("text", "object"), ("object", "text")})


def _match_counts(left, right, left_on, right_on) -> tuple[int, int, int]:
    """(left rows with a match, left rows without, right rows without)."""
    n_left, n_right = _key_count_table(left, right, left_on, right_on)
    matched_left_rows = int(n_left[n_right > 0].sum())
    left_unmatched = int(n_left[n_right == 0].sum())
    right_unmatched = int(n_right[n_left == 0].sum())
    return matched_left_rows, left_unmatched, right_unmatched


def _check_key_dtypes(left, right, left_on, right_on) -> None:
    """Refuse key pairings whose merge equality cannot be projected safely."""
    for lcol, rcol in zip(left_on, right_on, strict=True):
        lclass = _key_class(left[lcol])
        rclass = _key_class(right[rcol])
        if lclass == rclass or "empty" in (lclass, rclass):
            continue
        if (lclass, rclass) in _COMPATIBLE_CLASSES:
            continue
        raise ValidationError(
            "join_tables key dtype incompatibility between paired key columns "
            f"{lcol!r} ({lclass}) and {rcol!r} ({rclass}); pandas would compare "
            "them with different equality than either side (e.g. bool True == 1), "
            "so the join size cannot be projected. Cast explicitly first "
            "(values omitted)."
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
