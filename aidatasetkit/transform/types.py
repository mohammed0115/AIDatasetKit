"""Contracts for general-purpose tabular transformations.

These types describe *what* to run and *what* came back. They do not know about
model preprocessing, schema contracts, or audit artifact schema versions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import ValidationError

__all__ = [
    "SELECT_COLUMNS",
    "DROP_COLUMNS",
    "RENAME_COLUMNS",
    "REORDER_COLUMNS",
    "FILTER_ROWS",
    "SORT_ROWS",
    "CAST_COLUMNS",
    "DROP_DUPLICATES",
    "DERIVE_COLUMN",
    "DROP_MISSING",
    "FILL_MISSING",
    "REPLACE_VALUES",
    "NORMALIZE_TEXT",
    "MAP_CATEGORIES",
    "CLEAN_NUMERIC",
    "PARSE_DATES",
    "GROUP_AGGREGATE",
    "PIVOT",
    "UNPIVOT",
    "SCALE_COLUMNS",
    "JOIN_TABLES",
    "TransformLimits",
    "TransformOperation",
    "TransformResult",
    "select_columns_operation",
    "drop_columns_operation",
    "rename_columns_operation",
    "reorder_columns_operation",
    "filter_rows_operation",
    "sort_rows_operation",
    "cast_columns_operation",
    "drop_duplicates_operation",
    "derive_column_operation",
    "operation_evidence",
]

_DEFAULT_MAX_ROWS = 1_000_000
_DEFAULT_MAX_COLUMNS = 1_000
_DEFAULT_MAX_CELLS = 10_000_000
_DEFAULT_MAX_FILTER_VALUES = 10_000
_DEFAULT_MAX_MAPPING_ENTRIES = 10_000

SELECT_COLUMNS = "select_columns"
DROP_COLUMNS = "drop_columns"
RENAME_COLUMNS = "rename_columns"
REORDER_COLUMNS = "reorder_columns"
FILTER_ROWS = "filter_rows"
SORT_ROWS = "sort_rows"
CAST_COLUMNS = "cast_columns"
DROP_DUPLICATES = "drop_duplicates"
DERIVE_COLUMN = "derive_column"
DROP_MISSING = "drop_missing"
FILL_MISSING = "fill_missing"
REPLACE_VALUES = "replace_values"
NORMALIZE_TEXT = "normalize_text"
MAP_CATEGORIES = "map_categories"
CLEAN_NUMERIC = "clean_numeric"
PARSE_DATES = "parse_dates"
GROUP_AGGREGATE = "group_aggregate"
PIVOT = "pivot"
UNPIVOT = "unpivot"
SCALE_COLUMNS = "scale_columns"
JOIN_TABLES = "join_tables"

_FILTER_OPS = frozenset(
    {"eq", "ne", "gt", "ge", "lt", "le", "in", "not_in", "is_null", "is_not_null"}
)
_CAST_TYPES = frozenset({"text", "integer", "number", "boolean", "date"})
_DERIVE_OPS = frozenset({"add", "sub", "mul", "div"})
_SENSITIVE_PARAM_KEYS = frozenset(
    {
        "value",
        "values",
        "constant",
        "left_constant",
        "right_constant",
        "sentinels",
        "replacement",
        "mapping",
    }
)
@dataclass(frozen=True, slots=True)
class TransformLimits:
    """Finite resource policy applied before an in-memory transform runs."""

    max_rows: int | None = _DEFAULT_MAX_ROWS
    max_columns: int | None = _DEFAULT_MAX_COLUMNS
    max_cells: int | None = _DEFAULT_MAX_CELLS
    max_filter_values: int | None = _DEFAULT_MAX_FILTER_VALUES
    max_mapping_entries: int | None = _DEFAULT_MAX_MAPPING_ENTRIES

    def __post_init__(self) -> None:
        for name in (
            "max_rows",
            "max_columns",
            "max_cells",
            "max_filter_values",
            "max_mapping_entries",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValidationError(f"{name} must be a positive integer or None.")


@dataclass(frozen=True, slots=True)
class TransformOperation:
    """A declared transform: stable id plus explicit parameters.

    Parameters are frozen. Callables are refused — no arbitrary execution channel.
    """

    operation_id: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValidationError("operation_id must be a non-empty string.")
        if not isinstance(self.parameters, Mapping):
            raise ValidationError("parameters must be a mapping.")
        frozen = {str(key): _freeze(value) for key, value in self.parameters.items()}
        object.__setattr__(self, "parameters", MappingProxyType(frozen))

    def to_dict(self) -> dict[str, Any]:
        """Full parameter dump — may include literals. Prefer :func:`operation_evidence`."""
        return {
            "operation_id": self.operation_id,
            "parameters": {key: _jsonable(value) for key, value in self.parameters.items()},
        }


@dataclass(frozen=True, slots=True)
class TransformResult:
    """Outcome of one transform execution.

    :meth:`to_dict` never embeds cell values or filter/derive literals — only
    counts, fingerprints, structural identifiers, metrics, and warnings.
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
    metrics: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": operation_evidence(self.operation),
            "input_row_count": self.input_row_count,
            "input_column_count": self.input_column_count,
            "output_row_count": self.output_row_count,
            "output_column_count": self.output_column_count,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "input_schema_fingerprint": self.input_schema_fingerprint,
            "output_schema_fingerprint": self.output_schema_fingerprint,
            "warnings": list(self.warnings),
            "metrics": {str(key): int(value) for key, value in self.metrics.items()},
        }


def operation_evidence(operation: TransformOperation) -> dict[str, Any]:
    """Privacy-safe operation metadata for default evidence.

    Column names and operator identifiers are kept. Filter literals, membership
    lists, and derive constants are replaced with structural descriptors so
    sensitive values do not enter default artifacts.
    """
    if operation.operation_id == DERIVE_COLUMN:
        params = dict(operation.parameters)
        evidence = {
            "name": params.get("name"),
            "op": params.get("op"),
            "left_is_column": params.get("left_is_column"),
            "right_is_column": params.get("right_is_column"),
            "left": (
                params.get("left")
                if params.get("left_is_column")
                else {"redacted": True, "present": True}
            ),
            "right": (
                params.get("right")
                if params.get("right_is_column")
                else {"redacted": True, "present": True}
            ),
        }
        return {"operation_id": operation.operation_id, "parameters": evidence}
    if operation.operation_id == PIVOT:
        params = dict(operation.parameters)
        # Retain structural column *names* that the caller declared. Do not
        # invent or list data-derived pivot labels here — those exist only on
        # the result frame and are omitted from default evidence.
        evidence = {
            "index": list(params.get("index", ())),
            "columns": params.get("columns"),
            "values": params.get("values"),
            "aggfunc": params.get("aggfunc"),
            "missing_groups": params.get("missing_groups"),
            "generated_labels": {"redacted": True, "present": True},
        }
        return {"operation_id": operation.operation_id, "parameters": evidence}
    params = {
        key: _evidence_value(key, value)
        for key, value in operation.parameters.items()
    }
    return {"operation_id": operation.operation_id, "parameters": params}


def select_columns_operation(columns: Sequence[str]) -> TransformOperation:
    """Keep named columns in the given order.

    An empty ``columns`` sequence is allowed and yields a zero-column frame
    with the same row index (explicit empty selection).
    """
    names = _unique_names(columns, field="columns", allow_empty=True)
    return TransformOperation(operation_id=SELECT_COLUMNS, parameters={"columns": names})


def drop_columns_operation(columns: Sequence[str]) -> TransformOperation:
    """Drop named columns. Missing names are an error. Duplicates in the request are an error."""
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(operation_id=DROP_COLUMNS, parameters={"columns": names})


def rename_columns_operation(mapping: Mapping[str, str]) -> TransformOperation:
    """Rename columns via an explicit old→new mapping. Never silently overwrites."""
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValidationError("mapping must be a non-empty mapping of column names.")
    frozen: dict[str, str] = {}
    destinations: set[str] = set()
    for source, dest in mapping.items():
        if not isinstance(source, str) or not source:
            raise ValidationError("mapping keys must be non-empty strings.")
        if not isinstance(dest, str) or not dest:
            raise ValidationError("mapping values must be non-empty strings.")
        if dest in destinations:
            raise ValidationError(f"rename destination {dest!r} is used more than once.")
        destinations.add(dest)
        frozen[source] = dest
    return TransformOperation(
        operation_id=RENAME_COLUMNS,
        parameters={"mapping": frozen},
    )


def reorder_columns_operation(
    columns: Sequence[str],
    *,
    mode: str = "complete",
) -> TransformOperation:
    """Reorder columns.

    ``mode="complete"`` requires ``columns`` to be a permutation of all labels.
    ``mode="partial"`` places ``columns`` first; remaining labels keep relative order.
    """
    if not is_option(mode, {"complete", "partial"}, name="mode"):
        raise ValidationError("mode must be 'complete' or 'partial'.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=REORDER_COLUMNS,
        parameters={"columns": names, "mode": mode},
    )


def filter_rows_operation(predicates: Sequence[Mapping[str, Any]]) -> TransformOperation:
    """Keep rows matching all predicates (AND). Empty predicates keep all rows."""
    if not isinstance(predicates, Sequence) or isinstance(predicates, (str, bytes)):
        raise ValidationError("predicates must be a sequence of predicate mappings.")
    frozen: list[dict[str, Any]] = []
    for index, pred in enumerate(predicates):
        if not isinstance(pred, Mapping):
            raise ValidationError(f"predicates[{index}] must be a mapping.")
        column = pred.get("column")
        if not isinstance(column, str) or not column:
            raise ValidationError(f"predicates[{index}].column must be a non-empty string.")
        op = pred.get("op")
        if not is_option(op, _FILTER_OPS, name="op"):
            raise ValidationError(
                f"predicates[{index}].op must be one of {sorted(_FILTER_OPS)}, got {op!r}."
            )
        item: dict[str, Any] = {"column": column, "op": op}
        if op in {"is_null", "is_not_null"}:
            if "value" in pred or "values" in pred:
                raise ValidationError(
                    f"predicates[{index}] with op {op!r} must not include value/values."
                )
        elif op in {"in", "not_in"}:
            values = pred.get("values")
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValidationError(f"predicates[{index}].values must be a sequence.")
            if not values:
                raise ValidationError(f"predicates[{index}].values must be non-empty.")
            item["values"] = tuple(values)
        else:
            if "value" not in pred:
                raise ValidationError(f"predicates[{index}] requires 'value'.")
            item["value"] = pred["value"]
        frozen.append(item)
    return TransformOperation(
        operation_id=FILTER_ROWS,
        parameters={"predicates": tuple(frozen)},
    )


def sort_rows_operation(
    columns: Sequence[str],
    *,
    ascending: bool | Sequence[bool] = True,
    na_position: str = "last",
) -> TransformOperation:
    """Sort rows by one or more columns. Uses a stable sort."""
    names = _unique_names(columns, field="columns", allow_empty=False)
    if not is_option(na_position, {"first", "last"}, name="na_position"):
        raise ValidationError("na_position must be 'first' or 'last'.")
    if isinstance(ascending, bool):
        asc: Any = ascending
    else:
        if not isinstance(ascending, Sequence) or isinstance(ascending, (str, bytes)):
            raise ValidationError("ascending must be a bool or a sequence of bools.")
        flags = tuple(ascending)
        if len(flags) != len(names):
            raise ValidationError("ascending sequence length must match columns.")
        if not all(isinstance(flag, bool) for flag in flags):
            raise ValidationError("ascending sequence must contain only bools.")
        asc = flags
    return TransformOperation(
        operation_id=SORT_ROWS,
        parameters={
            "columns": names,
            "ascending": asc,
            "na_position": na_position,
        },
    )


def cast_columns_operation(
    casts: Sequence[Mapping[str, str]],
    *,
    on_error: str = "raise",
    normalize_digits: bool = False,
) -> TransformOperation:
    """Cast columns to logical types: text, integer, number, boolean, date.

    A value that fails a number or integer cast is counted, and the result
    carries the warning ``cast_failed:<column>:<n>`` (no raw value) when
    ``on_error='null'`` turned it into a missing value (ADK-1). Text written
    with Arabic-Indic or Eastern Arabic-Indic digits is such a failure unless
    ``normalize_digits=True``, which first rewrites those digits, the Arabic
    decimal separator and the Arabic thousands separator to ASCII
    (:func:`aidatasetkit.core.digits.normalize_digits`). Without it the
    warning ``cast_non_ascii_digits:<column>:<n>`` names how many failures
    were written with such digits.

    A phone-like value -- a ``+`` and 8 to 15 digits, such as ``+966512345678``
    -- is never cast to a number: it would lose its ``+`` (ADK-7). Under
    ``on_error='raise'`` the cast is refused; under ``'null'`` the value
    becomes missing and ``cast_phone_like:<column>:<n>`` is warned. Keep such a
    column as text.
    """
    if not is_option(on_error, {"raise", "null"}, name="on_error"):
        raise ValidationError("on_error must be 'raise' or 'null'.")
    if not isinstance(normalize_digits, bool):
        raise ValidationError("normalize_digits must be True or False.")
    if not isinstance(casts, Sequence) or isinstance(casts, (str, bytes)) or not casts:
        raise ValidationError("casts must be a non-empty sequence of mappings.")
    frozen: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(casts):
        if not isinstance(item, Mapping):
            raise ValidationError(f"casts[{index}] must be a mapping.")
        column = item.get("column")
        to_type = item.get("to")
        if not isinstance(column, str) or not column:
            raise ValidationError(f"casts[{index}].column must be a non-empty string.")
        if not is_option(to_type, _CAST_TYPES, name="to_type"):
            raise ValidationError(
                f"casts[{index}].to must be one of {sorted(_CAST_TYPES)}, got {to_type!r}."
            )
        if column in seen:
            raise ValidationError(f"column {column!r} appears more than once in casts.")
        seen.add(column)
        frozen.append({"column": column, "to": str(to_type)})
    return TransformOperation(
        operation_id=CAST_COLUMNS,
        # normalize_digits is recorded only when on, so operations built
        # before it existed keep their parameters and fingerprints.
        parameters={"casts": tuple(frozen), "on_error": on_error}
        | ({"normalize_digits": True} if normalize_digits else {}),
    )


def drop_duplicates_operation(
    *,
    subset: Sequence[str] | None = None,
    keep: str | bool = "first",
) -> TransformOperation:
    """Drop duplicate rows. ``keep`` is 'first', 'last', or False (drop all dupes)."""
    if not is_option(keep, {"first", "last", False}, name="keep"):
        raise ValidationError("keep must be 'first', 'last', or False.")
    params: dict[str, Any] = {"keep": keep}
    if subset is None:
        params["subset"] = None
    else:
        params["subset"] = _unique_names(subset, field="subset", allow_empty=False)
    return TransformOperation(operation_id=DROP_DUPLICATES, parameters=params)


def derive_column_operation(
    *,
    name: str,
    op: str,
    left: str | float | int,
    right: str | float | int,
    left_is_column: bool,
    right_is_column: bool,
) -> TransformOperation:
    """Create a column from a constrained arithmetic op (add/sub/mul/div)."""
    if not isinstance(name, str) or not name:
        raise ValidationError("name must be a non-empty string.")
    if not is_option(op, _DERIVE_OPS, name="op"):
        raise ValidationError(f"op must be one of {sorted(_DERIVE_OPS)}, got {op!r}.")
    if left_is_column:
        if not isinstance(left, str) or not left:
            raise ValidationError("left column name must be a non-empty string.")
    elif isinstance(left, bool) or not isinstance(left, (int, float)):
        raise ValidationError("left constant must be an int or float.")
    if right_is_column:
        if not isinstance(right, str) or not right:
            raise ValidationError("right column name must be a non-empty string.")
    elif isinstance(right, bool) or not isinstance(right, (int, float)):
        raise ValidationError("right constant must be an int or float.")
    return TransformOperation(
        operation_id=DERIVE_COLUMN,
        parameters={
            "name": name,
            "op": op,
            "left": left,
            "right": right,
            "left_is_column": left_is_column,
            "right_is_column": right_is_column,
        },
    )


def _unique_names(  # noqa: PLW0603 — shared helper for transform builders
    columns: Sequence[str],
    *,
    field: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    # Not merged with trends._validation.unique_names (ARCH-005, R4-C): this
    # one reports the offending index, refuses emptiness before inspecting
    # entries and words its messages differently. Merging would change the
    # public error text of every transform builder, which ARCH-005 does not
    # call for, so the difference is kept.
    if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of column names.")
    names = tuple(columns)
    if not names and not allow_empty:
        raise ValidationError(f"{field} must contain at least one column name.")
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{field}[{index}] must be a non-empty string.")
    if len(set(names)) != len(names):
        raise ValidationError(f"{field} must contain unique names.")
    return names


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
        raise ValidationError("parameters must not contain set values.")
    if callable(value):
        raise ValidationError("parameters must not contain callables.")
    return value


def _jsonable(value: Any) -> Any:
    """Recursively turn mappings into dicts and tuples into lists; leave scalars.

    One of three module-private ``_jsonable`` helpers with deliberately
    different contracts (ARCH-005, R4-C): this one only reshapes containers of
    already-validated operation parameters. ``trends.forecast._jsonable``
    converts numpy and Timestamp scalars; ``trends.segment_compare._jsonable``
    unwraps any ``.item()``. None of the three rejects or rewrites a non-finite
    float: ``inf``/``nan`` pass through, and the evidence serializer applies
    its own policy afterwards.
    """
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def _evidence_value(key: str, value: Any) -> Any:
    if key in _SENSITIVE_PARAM_KEYS:
        if isinstance(value, Mapping):
            return {"redacted": True, "count": len(value)}
        if isinstance(value, tuple):
            return {"redacted": True, "count": len(value)}
        return {"redacted": True, "present": True}
    if key == "predicates" and isinstance(value, tuple):
        return [_evidence_predicate(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _evidence_value(str(k), v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_evidence_value(key, item) for item in value]
    return _jsonable(value)


def _evidence_predicate(pred: Any) -> dict[str, Any]:
    if not isinstance(pred, Mapping):
        return {"redacted": True}
    out: dict[str, Any] = {
        "column": pred.get("column"),
        "op": pred.get("op"),
    }
    if "values" in pred:
        values = pred["values"]
        out["values"] = {
            "redacted": True,
            "count": len(values) if isinstance(values, tuple) else None,
        }
    if "value" in pred:
        out["value"] = {"redacted": True, "present": True}
    return out
