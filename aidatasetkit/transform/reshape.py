"""G3-W4 group-by, aggregation, pivot, and unpivot operations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.timeout import check_deadline
from aidatasetkit.transform.output import HandlerOutput
from aidatasetkit.transform.types import (
    GROUP_AGGREGATE,
    PIVOT,
    TransformLimits,
    TransformOperation,
    UNPIVOT,
    _unique_names,
)

__all__ = [
    "RESHAPE_HANDLERS",
    "group_aggregate_operation",
    "pivot_operation",
    "unpivot_operation",
]

_AGG_FNS = frozenset({"count", "sum", "mean", "median", "min", "max", "std"})
_EMPTY_GROUP_POLICIES = frozenset({"omit"})  # observed groups only
_MISSING_GROUP_POLICIES = frozenset({"keep", "drop"})


def group_aggregate_operation(
    group_by: Sequence[str],
    aggregations: Sequence[Mapping[str, str]],
    *,
    missing_groups: str = "drop",
    empty_groups: str = "omit",
) -> TransformOperation:
    """Aggregate rows by explicit group keys and named aggregation specs.

    Each aggregation mapping requires ``column``, ``fn``, and ``name`` (output
    column). ``fn`` is one of count/sum/mean/median/min/max/std.

    ``missing_groups='drop'`` excludes rows with nulls in any group key before
    aggregating. ``'keep'`` retains them as a null-keyed group (pandas NA group).

    ``empty_groups`` must be ``'omit'`` — only observed groups appear (no
    categorical expansion).
    """
    keys = _unique_names(group_by, field="group_by", allow_empty=False)
    if missing_groups not in _MISSING_GROUP_POLICIES:
        raise ValueError(
            f"missing_groups must be one of {sorted(_MISSING_GROUP_POLICIES)}."
        )
    if empty_groups not in _EMPTY_GROUP_POLICIES:
        raise ValueError(
            f"empty_groups must be one of {sorted(_EMPTY_GROUP_POLICIES)}."
        )
    specs = _freeze_aggregations(aggregations)
    overlap = {spec["name"] for spec in specs} & set(keys)
    if overlap:
        raise ValueError(
            f"aggregation output names collide with group_by keys: {sorted(overlap)}."
        )
    return TransformOperation(
        operation_id=GROUP_AGGREGATE,
        parameters={
            "group_by": keys,
            "aggregations": specs,
            "missing_groups": missing_groups,
            "empty_groups": empty_groups,
        },
    )


def pivot_operation(
    *,
    index: Sequence[str],
    columns: str,
    values: str,
    aggfunc: str = "sum",
    missing_groups: str = "drop",
) -> TransformOperation:
    """Pivot ``values`` into columns whose labels come from ``columns``.

    Rows are the *observed* combinations of the ``index`` columns, in order of
    first appearance; no row is fabricated for a combination of index values
    that never occurs together, and unused categorical categories never become
    rows or columns. A cell for an (index, label) pair that was not observed is
    null. The output shape (observed index rows x observed labels) is projected
    and checked against :class:`TransformLimits` before anything is allocated,
    and the cooperative deadline is checked between the reshaping steps.
    ``missing_groups='keep'`` keeps null index values / labels as their own
    row / column; ``'drop'`` (default) removes those rows first and counts
    them in ``dropped_missing_group_rows``.

    Generated column labels are data-derived. Default evidence redacts those
    labels and records only structural counts (see :func:`operation_evidence`).
    """
    index_cols = _unique_names(index, field="index", allow_empty=False)
    if not isinstance(columns, str) or not columns:
        raise ValueError("columns must be a non-empty string.")
    if not isinstance(values, str) or not values:
        raise ValueError("values must be a non-empty string.")
    if columns in index_cols:
        raise ValueError("columns must not appear in index.")
    if values in index_cols or values == columns:
        raise ValueError("values must be distinct from index and columns.")
    if aggfunc not in _AGG_FNS:
        raise ValueError(f"aggfunc must be one of {sorted(_AGG_FNS)}, got {aggfunc!r}.")
    if missing_groups not in _MISSING_GROUP_POLICIES:
        raise ValueError(
            f"missing_groups must be one of {sorted(_MISSING_GROUP_POLICIES)}."
        )
    return TransformOperation(
        operation_id=PIVOT,
        parameters={
            "index": index_cols,
            "columns": columns,
            "values": values,
            "aggfunc": aggfunc,
            "missing_groups": missing_groups,
        },
    )


def unpivot_operation(
    *,
    id_vars: Sequence[str],
    value_vars: Sequence[str],
    var_name: str = "variable",
    value_name: str = "value",
) -> TransformOperation:
    """Unpivot wide columns into long form (melt).

    ``var_name`` / ``value_name`` are caller-declared labels (not cell values).
    """
    ids = _unique_names(id_vars, field="id_vars", allow_empty=True)
    vals = _unique_names(value_vars, field="value_vars", allow_empty=False)
    overlap = set(ids) & set(vals)
    if overlap:
        raise ValueError(f"id_vars and value_vars overlap: {sorted(overlap)}.")
    if not isinstance(var_name, str) or not var_name:
        raise ValueError("var_name must be a non-empty string.")
    if not isinstance(value_name, str) or not value_name:
        raise ValueError("value_name must be a non-empty string.")
    if var_name == value_name:
        raise ValueError("var_name and value_name must differ.")
    reserved = set(ids)
    if var_name in reserved or value_name in reserved:
        raise ValueError("var_name/value_name must not collide with id_vars.")
    return TransformOperation(
        operation_id=UNPIVOT,
        parameters={
            "id_vars": ids,
            "value_vars": vals,
            "var_name": var_name,
            "value_name": value_name,
        },
    )


def group_aggregate(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    keys = parameters.get("group_by")
    aggregations = parameters.get("aggregations")
    missing_groups = parameters.get("missing_groups", "drop")
    if not isinstance(keys, tuple) or not keys:
        raise ValidationError("group_aggregate requires a non-empty group_by tuple.")
    if not isinstance(aggregations, tuple) or not aggregations:
        raise ValidationError("group_aggregate requires aggregations.")
    _require_columns(frame, keys, context="group_by")
    for spec in aggregations:
        if spec["column"] not in frame.columns:
            raise ValidationError(
                f"aggregation column {spec['column']!r} is missing."
            )
        if spec["name"] in frame.columns and spec["name"] not in keys:
            # Output may reuse a source name only when it is not a surviving key.
            pass
        if spec["name"] in keys:
            raise ValidationError(
                f"aggregation name {spec['name']!r} collides with a group key."
            )

    working = frame.copy()
    if missing_groups == "drop":
        before = len(working)
        working = working.dropna(subset=list(keys))
        dropped = before - len(working)
    else:
        dropped = 0

    grouped = working.groupby(list(keys), dropna=False, sort=False)
    pieces: dict[str, pd.Series] = {}
    for spec in aggregations:
        series = grouped[spec["column"]].agg(_pandas_agg(spec["fn"]))
        pieces[spec["name"]] = series

    out = pd.concat(pieces, axis=1).reset_index()
    # Stable column order: keys then aggregation names in declaration order.
    ordered = list(keys) + [spec["name"] for spec in aggregations]
    out = out.loc[:, ordered]
    _enforce_output_limits(out, limits, context="group_aggregate")
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "input_row_count": int(len(frame)),
                "grouped_row_count": int(len(working)),
                "dropped_missing_group_rows": int(dropped),
                "group_count": int(len(out)),
                "aggregation_count": int(len(aggregations)),
            }
        ),
    )


def pivot(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    index = parameters.get("index")
    columns = parameters.get("columns")
    values = parameters.get("values")
    aggfunc = parameters.get("aggfunc", "sum")
    missing_groups = parameters.get("missing_groups", "drop")
    if not isinstance(index, tuple) or not index:
        raise ValidationError("pivot requires a non-empty index tuple.")
    if not isinstance(columns, str) or not isinstance(values, str):
        raise ValidationError("pivot requires columns and values strings.")
    _require_columns(frame, (*index, columns, values), context="pivot")

    working = frame.copy()
    key_cols = list(index) + [columns]
    if missing_groups == "drop":
        before = len(working)
        working = working.dropna(subset=key_cols)
        dropped = before - len(working)
    else:
        dropped = 0

    # Projected output: one row per *observed* index combination and one
    # column per observed label. The allocation below produces exactly this
    # shape (no Cartesian product of index levels, no unused categories).
    n_index = working.loc[:, list(index)].drop_duplicates().shape[0]
    n_col_labels = int(working[columns].nunique(dropna=False))
    projected_cols = len(index) + n_col_labels
    projected_rows = n_index
    projected_cells = projected_rows * projected_cols
    _enforce_projected_limits(
        rows=projected_rows,
        columns=projected_cols,
        cells=projected_cells,
        limits=limits,
        context="pivot",
    )
    check_deadline()

    cells = working.groupby(
        key_cols, dropna=False, sort=False, observed=True
    )[values].agg(_pandas_agg(aggfunc))
    check_deadline()
    # Default (sorted) unstack: pandas' ``sort=False`` variant mislabels rows
    # for categorical index levels. First-appearance order is restored below.
    table = cells.unstack(columns)
    check_deadline()
    row_pos = table.index.get_indexer(cells.index.droplevel(columns).unique())
    col_pos = table.columns.get_indexer(cells.index.get_level_values(columns).unique())
    if (
        (row_pos < 0).any()
        or (col_pos < 0).any()
        or len(row_pos) != projected_rows
        or len(col_pos) != n_col_labels
        or table.shape != (projected_rows, n_col_labels)
    ):
        raise ValidationError(
            "pivot output does not match its projected observed shape; refused "
            "(labels omitted)."
        )
    table = table.iloc[row_pos, col_pos]
    if isinstance(table.columns, pd.MultiIndex):
        table.columns = [
            _label_to_str(level) for level in table.columns.to_flat_index()
        ]
    else:
        table.columns = [_label_to_str(label) for label in table.columns]
    out = table.reset_index()
    _enforce_output_limits(out, limits, context="pivot")
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "input_row_count": int(len(frame)),
                "grouped_row_count": int(len(working)),
                "dropped_missing_group_rows": int(dropped),
                "index_group_count": int(n_index),
                "pivoted_column_count": int(n_col_labels),
                "output_column_count": int(out.shape[1]),
            }
        ),
        # Generated labels are data-derived; never put them in warnings/metrics.
        warnings=(
            "pivot column labels are data-derived and omitted from default evidence",
        ),
    )


def unpivot(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    id_vars = parameters.get("id_vars")
    value_vars = parameters.get("value_vars")
    var_name = parameters.get("var_name", "variable")
    value_name = parameters.get("value_name", "value")
    if not isinstance(id_vars, tuple) or not isinstance(value_vars, tuple):
        raise ValidationError("unpivot requires id_vars and value_vars tuples.")
    _require_columns(frame, (*id_vars, *value_vars), context="unpivot")

    projected_rows = int(len(frame)) * int(len(value_vars))
    projected_cols = int(len(id_vars)) + 2
    _enforce_projected_limits(
        rows=projected_rows,
        columns=projected_cols,
        cells=projected_rows * projected_cols,
        limits=limits,
        context="unpivot",
    )

    out = frame.melt(
        id_vars=list(id_vars),
        value_vars=list(value_vars),
        var_name=var_name,
        value_name=value_name,
    )
    _enforce_output_limits(out, limits, context="unpivot")
    return HandlerOutput(
        frame=out.copy(),
        metrics=MappingProxyType(
            {
                "input_row_count": int(len(frame)),
                "value_var_count": int(len(value_vars)),
                "output_row_count": int(len(out)),
            }
        ),
    )


def _freeze_aggregations(
    aggregations: Sequence[Mapping[str, str]],
) -> tuple[dict[str, str], ...]:
    if not isinstance(aggregations, Sequence) or isinstance(aggregations, (str, bytes)):
        raise ValueError("aggregations must be a sequence of mappings.")
    if not aggregations:
        raise ValueError("aggregations must be non-empty.")
    frozen: list[dict[str, str]] = []
    names: set[str] = set()
    for index, item in enumerate(aggregations):
        if not isinstance(item, Mapping):
            raise ValueError(f"aggregations[{index}] must be a mapping.")
        column = item.get("column")
        fn = item.get("fn")
        name = item.get("name")
        if not isinstance(column, str) or not column:
            raise ValueError(f"aggregations[{index}].column must be a non-empty string.")
        if fn not in _AGG_FNS:
            raise ValueError(
                f"aggregations[{index}].fn must be one of {sorted(_AGG_FNS)}, got {fn!r}."
            )
        if not isinstance(name, str) or not name:
            raise ValueError(f"aggregations[{index}].name must be a non-empty string.")
        if name in names:
            raise ValueError(f"aggregation output name {name!r} is duplicated.")
        names.add(name)
        frozen.append({"column": column, "fn": fn, "name": name})
    return tuple(frozen)


def _pandas_agg(fn: str):
    if fn == "count":
        return "count"
    if fn == "sum":
        return "sum"
    if fn == "mean":
        return "mean"
    if fn == "median":
        return "median"
    if fn == "min":
        return "min"
    if fn == "max":
        return "max"
    if fn == "std":
        return "std"
    raise ValidationError(f"Unsupported aggregation {fn!r}.")


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"{context} references missing column(s): {missing}.")


def _label_to_str(label: Any) -> str:
    if isinstance(label, tuple):
        return "|".join("" if item is None or (isinstance(item, float) and np.isnan(item))
                        else str(item) for item in label)
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return ""
    return str(label)


def _enforce_projected_limits(
    *,
    rows: int,
    columns: int,
    cells: int,
    limits: TransformLimits,
    context: str,
) -> None:
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"{context} projected rows exceed the limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and columns > limits.max_columns:
        raise TransformResourceLimitError(
            f"{context} projected columns exceed the limit "
            f"({columns} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=columns,
        )
    if limits.max_cells is not None and cells > limits.max_cells:
        raise TransformResourceLimitError(
            f"{context} projected cells exceed the limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )


def _enforce_output_limits(
    frame: pd.DataFrame, limits: TransformLimits, *, context: str
) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    cells = rows * cols
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"{context} output rows exceed the limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TransformResourceLimitError(
            f"{context} output columns exceed the limit ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cols > 0 and cells > limits.max_cells:
        raise TransformResourceLimitError(
            f"{context} output cells exceed the limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )


RESHAPE_HANDLERS = {
    GROUP_AGGREGATE: group_aggregate,
    PIVOT: pivot,
    UNPIVOT: unpivot,
}
