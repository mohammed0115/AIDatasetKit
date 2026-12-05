"""G3-W4 group-by, aggregation, pivot, and unpivot operations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.timeout import check_deadline
from aidatasetkit.statistics.frequency import bool_number_overlap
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
# Arithmetic reductions: defined only on numbers (NUM-006). count/min/max are
# defined on any ordered type and stay available for text.
_NUMERIC_ONLY_FNS = frozenset({"sum", "mean", "median", "std"})
# Object columns whose non-null values are all numbers (incl. Decimal).
_OBJECT_NUMBER_KINDS = frozenset(
    {"integer", "floating", "mixed-integer-float", "decimal", "empty"}
)
_EMPTY_GROUP_POLICIES = frozenset({"omit"})  # observed groups only
_MISSING_GROUP_POLICIES = frozenset({"keep", "drop"})


def group_aggregate_operation(
    group_by: Sequence[str],
    aggregations: Sequence[Mapping[str, str]],
    *,
    missing_groups: str = "keep",
    empty_groups: str = "omit",
) -> TransformOperation:
    """Aggregate rows by explicit group keys and named aggregation specs.

    Each aggregation mapping requires ``column``, ``fn``, and ``name`` (output
    column). ``fn`` is one of count/sum/mean/median/min/max/std.

    Semantics (shared by every consumer of this engine: ``aggregate_by_period``,
    ``financial_trend``, ``cross_dataset_aggregate`` and ``pivot``):

    * ``sum``/``mean``/``median``/``std`` require a numeric, non-boolean
      column (timedelta, and object columns holding only numbers or
      ``Decimal``, are accepted). Text and booleans are refused with
      :class:`ValidationError`; cast explicitly first. ``count``/``min``/``max``
      accept any column.
    * Missing values are skipped, never treated as zero. A ``sum`` over a
      group with no observed value is null (unknown), not ``0``; the number of
      such groups is reported in ``metrics['sum_groups_without_observed_values']``
      and a ``sum_no_observed_values:<name>:<groups>`` warning, and the number
      of missing values a ``sum`` skipped in
      ``metrics['sum_missing_values_skipped']`` and a
      ``sum_skipped_missing_values:<name>:<rows>`` warning. ``count`` reports
      the observed (non-null) count, so ``0`` for such a group.
    * Non-finite inputs (``inf``) to a numeric reduction are counted in a
      ``non_finite_values:<name>:<rows>`` warning.

    ``missing_groups='keep'`` (default) retains rows with a null in any group
    key as their own null-keyed group, so totals are conserved; the count is
    reported in ``metrics['missing_group_key_rows']`` and a
    ``missing_group_key_rows_kept:<n>`` warning. ``'drop'`` excludes those
    rows; the count is reported in ``metrics['dropped_missing_group_rows']``
    and a ``dropped_missing_group_rows:<n>`` warning (never silent).

    ``empty_groups`` must be ``'omit'`` — only observed groups appear: unused
    categories of a categorical key never become groups, on every supported
    pandas version (``observed=True``).
    """
    keys = _unique_names(group_by, field="group_by", allow_empty=False)
    if not is_option(missing_groups, _MISSING_GROUP_POLICIES, name="missing_groups"):
        raise ValidationError(
            f"missing_groups must be one of {sorted(_MISSING_GROUP_POLICIES)}."
        )
    if not is_option(empty_groups, _EMPTY_GROUP_POLICIES, name="empty_groups"):
        raise ValidationError(
            f"empty_groups must be one of {sorted(_EMPTY_GROUP_POLICIES)}."
        )
    specs = _freeze_aggregations(aggregations)
    overlap = {spec["name"] for spec in specs} & set(keys)
    if overlap:
        raise ValidationError(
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
    row / column; ``'drop'`` (default) removes those rows first, counts them
    in ``dropped_missing_group_rows`` and warns
    ``dropped_missing_group_rows:<n>``. ``aggfunc`` follows the
    :func:`group_aggregate_operation` semantics: numeric reductions refuse text
    and booleans, and a ``sum`` cell with no observed value is null, not ``0``.

    Generated column labels are data-derived. Default evidence redacts those
    labels and records only structural counts (see :func:`operation_evidence`).
    """
    index_cols = _unique_names(index, field="index", allow_empty=False)
    if not isinstance(columns, str) or not columns:
        raise ValidationError("columns must be a non-empty string.")
    if not isinstance(values, str) or not values:
        raise ValidationError("values must be a non-empty string.")
    if columns in index_cols:
        raise ValidationError("columns must not appear in index.")
    if values in index_cols or values == columns:
        raise ValidationError("values must be distinct from index and columns.")
    if not is_option(aggfunc, _AGG_FNS, name="aggfunc"):
        raise ValidationError(f"aggfunc must be one of {sorted(_AGG_FNS)}, got {aggfunc!r}.")
    if not is_option(missing_groups, _MISSING_GROUP_POLICIES, name="missing_groups"):
        raise ValidationError(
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
        raise ValidationError(f"id_vars and value_vars overlap: {sorted(overlap)}.")
    if not isinstance(var_name, str) or not var_name:
        raise ValidationError("var_name must be a non-empty string.")
    if not isinstance(value_name, str) or not value_name:
        raise ValidationError("value_name must be a non-empty string.")
    if var_name == value_name:
        raise ValidationError("var_name and value_name must differ.")
    reserved = set(ids)
    if var_name in reserved or value_name in reserved:
        raise ValidationError("var_name/value_name must not collide with id_vars.")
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
    missing_groups = parameters.get("missing_groups", "keep")
    if not isinstance(keys, tuple) or not keys:
        raise ValidationError("group_aggregate requires a non-empty group_by tuple.")
    if not isinstance(aggregations, tuple) or not aggregations:
        raise ValidationError("group_aggregate requires aggregations.")
    if not is_option(missing_groups, _MISSING_GROUP_POLICIES, name="missing_groups"):
        raise ValidationError(
            f"missing_groups must be one of {sorted(_MISSING_GROUP_POLICIES)}."
        )
    _require_columns(frame, keys, context="group_by")
    for spec in aggregations:
        if spec["column"] not in frame.columns:
            raise ValidationError(
                f"aggregation column {spec['column']!r} is missing."
            )
        if spec["name"] in keys:
            raise ValidationError(
                f"aggregation name {spec['name']!r} collides with a group key."
            )
        _require_aggregable(frame[spec["column"]], spec["fn"], column=spec["column"])

    working, missing_key_rows, dropped, warnings = _apply_missing_groups(
        frame, list(keys), missing_groups
    )
    group_keys, tagged = _bool_safe_keys(working, keys)
    grouped = working.groupby(group_keys, dropna=False, sort=False, observed=True)
    pieces: dict[str, pd.Series] = {}
    unknown_sums = 0
    skipped = 0
    for spec in aggregations:
        column = spec["column"]
        pieces[spec["name"]] = _aggregate(grouped[column], spec["fn"])
        notes, groups_unknown, rows_skipped = _reduction_notes(
            working[column], grouped[column], spec
        )
        warnings.extend(notes)
        unknown_sums += groups_unknown
        skipped += rows_skipped

    out = _untag_bool_keys(pd.concat(pieces, axis=1).reset_index(), tagged)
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
                "missing_group_key_rows": int(missing_key_rows),
                "dropped_missing_group_rows": int(dropped),
                "group_count": int(len(out)),
                "aggregation_count": int(len(aggregations)),
                "sum_groups_without_observed_values": int(unknown_sums),
                "sum_missing_values_skipped": int(skipped),
            }
        ),
        warnings=tuple(warnings),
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
    if not is_option(aggfunc, _AGG_FNS, name="aggfunc"):
        raise ValidationError(f"Unsupported aggregation {aggfunc!r}.")
    _require_aggregable(frame[values], aggfunc, column=values)

    key_cols = list(index) + [columns]
    _refuse_bool_number_keys(frame, key_cols, context="pivot")
    working, _, dropped, drop_warnings = _apply_missing_groups(
        frame, key_cols, missing_groups
    )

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

    cells = _aggregate(
        working.groupby(key_cols, dropna=False, sort=False, observed=True)[values],
        aggfunc,
    )
    check_deadline()
    # Default (sorted) unstack: pandas' ``sort=False`` variant mislabels rows
    # for categorical index levels. First-appearance order is restored below.
    table = cells.unstack(columns)
    check_deadline()
    # Grouped by index levels plus the label column: always a MultiIndex.
    cell_index = cast(pd.MultiIndex, cells.index)
    row_pos = table.index.get_indexer(cell_index.droplevel(columns).unique())
    col_pos = table.columns.get_indexer(cell_index.get_level_values(columns).unique())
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
            *(w for w in drop_warnings if w.startswith("dropped_missing_group_rows")),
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


class _BoolKey:
    """A bool group key that no number equals, so ``True`` and ``1`` stay apart (D-064)."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value  # the caller's object (bool or numpy bool), put back after

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _BoolKey) and bool(other.value) == bool(self.value)

    def __hash__(self) -> int:
        return hash((_BoolKey, bool(self.value)))


def _bool_safe_keys(frame: pd.DataFrame, keys: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Group keys for ``frame`` under which a bool never shares a group with a number.

    ``groupby`` hashes values, and ``True == 1``, so ``[1, True]`` would be one
    group (NEW-R5B-001). A key column holding a bool and a number equal to it
    is replaced, for grouping only, by a copy whose bools are :class:`_BoolKey`;
    every other key stays a column label, so the grouping is unchanged. ``1``
    and ``1.0`` stay one group (one numeric value). Returns the keys and the
    labels of the key columns that were replaced.
    """
    group_keys: list[Any] = []
    tagged: list[Any] = []
    for key in keys:
        column = frame[key]
        if not bool_number_overlap(column):
            group_keys.append(key)
            continue
        wrapped = [
            _BoolKey(v) if isinstance(v, (bool, np.bool_)) else v for v in column.tolist()
        ]
        group_keys.append(pd.Series(wrapped, index=column.index, dtype=object, name=key))
        tagged.append(key)
    return group_keys, tagged


def _untag_bool_keys(out: pd.DataFrame, tagged: Sequence[Any]) -> pd.DataFrame:
    """Put the original bools back in the key columns :func:`_bool_safe_keys` replaced."""
    for key in tagged:
        restored = [v.value if isinstance(v, _BoolKey) else v for v in out[key].tolist()]
        out[key] = pd.Series(restored, index=out.index, dtype=object)
    return out


def _freeze_aggregations(
    aggregations: Sequence[Mapping[str, str]],
) -> tuple[dict[str, str], ...]:
    if not isinstance(aggregations, Sequence) or isinstance(aggregations, (str, bytes)):
        raise ValidationError("aggregations must be a sequence of mappings.")
    if not aggregations:
        raise ValidationError("aggregations must be non-empty.")
    frozen: list[dict[str, str]] = []
    names: set[str] = set()
    for index, item in enumerate(aggregations):
        if not isinstance(item, Mapping):
            raise ValidationError(f"aggregations[{index}] must be a mapping.")
        column = item.get("column")
        fn = item.get("fn")
        name = item.get("name")
        if not isinstance(column, str) or not column:
            raise ValidationError(f"aggregations[{index}].column must be a non-empty string.")
        if not is_option(fn, _AGG_FNS, name="fn"):
            raise ValidationError(
                f"aggregations[{index}].fn must be one of {sorted(_AGG_FNS)}, got {fn!r}."
            )
        if not isinstance(name, str) or not name:
            raise ValidationError(f"aggregations[{index}].name must be a non-empty string.")
        if name in names:
            raise ValidationError(f"aggregation output name {name!r} is duplicated.")
        names.add(name)
        frozen.append({"column": column, "fn": cast(str, fn), "name": name})
    return tuple(frozen)


def _pandas_agg(fn: str) -> tuple[str, dict[str, Any]]:
    """Map a declared aggregation to the pandas reduction and its options.

    ``sum`` uses ``min_count=1``: a sum over no observed value is null
    (unknown), never ``0`` (DEF-G12-002). Every reduction skips missing values.
    """
    if fn == "sum":
        return "sum", {"min_count": 1}
    if fn in _AGG_FNS:
        return fn, {}
    raise ValidationError(f"Unsupported aggregation {fn!r}.")


def _aggregate(grouped: Any, fn: str) -> pd.Series:
    """Apply one declared reduction to a grouped column (the shared engine)."""
    method, options = _pandas_agg(fn)
    return getattr(grouped, method)(**options)


def _refuse_bool_number_keys(
    frame: pd.DataFrame, key_cols: list[str], *, context: str
) -> None:
    """RV8-001 / D-064: a key column holding ``True`` and ``1`` (or ``False`` and ``0``).

    ``groupby`` and ``unstack`` would merge them into one key, and output column
    names are text, so they cannot stay apart: refuse (values are not echoed).
    """
    for name in key_cols:
        if bool_number_overlap(frame[name]):
            raise ValidationError(
                f"{context}: key column {name!r} holds a bool and a number equal to "
                "it (True/1 or False/0); they would be merged into one key (D-064). "
                "Cast the column to one type first."
            )


def _require_aggregable(series: pd.Series, fn: str, *, column: str) -> None:
    """Refuse arithmetic reductions on text and booleans (NUM-006).

    pandas ``sum`` concatenates strings ('100' + '200' -> '100200') and counts
    booleans; ``mean``/``median``/``std`` raise a raw ``TypeError`` on text.
    """
    if not is_option(fn, _NUMERIC_ONLY_FNS, name="fn"):
        return
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        accepted = False
    elif pd.api.types.is_timedelta64_dtype(dtype):
        accepted = True
    elif isinstance(dtype, pd.CategoricalDtype):
        accepted = False
    elif pd.api.types.is_numeric_dtype(dtype):
        accepted = True
    elif pd.api.types.is_object_dtype(dtype):
        accepted = pd.api.types.infer_dtype(series, skipna=True) in _OBJECT_NUMBER_KINDS
    else:
        accepted = False
    if not accepted:
        raise ValidationError(
            f"aggregation {fn!r} requires a numeric, non-boolean column; "
            f"{column!r} has dtype {str(dtype)!r} (values omitted). Cast it "
            "explicitly first."
        )


def _reduction_notes(
    values: pd.Series, grouped: Any, spec: Mapping[str, str]
) -> tuple[list[str], int, int]:
    """Warnings and counts that disclose how missing / non-finite values were used."""
    notes: list[str] = []
    fn = spec["fn"]
    name = spec["name"]
    if not is_option(fn, _NUMERIC_ONLY_FNS, name="fn"):
        return notes, 0, 0
    if pd.api.types.is_float_dtype(values.dtype):
        non_finite = int(np.isinf(values.to_numpy(dtype="float64", na_value=np.nan)).sum())
        if non_finite:
            notes.append(f"non_finite_values:{name}:{non_finite}")
    if fn != "sum":
        return notes, 0, 0
    skipped = int(values.isna().sum())
    if not skipped:
        return notes, 0, 0
    unknown = int((grouped.count() == 0).sum())
    if unknown:
        notes.append(f"sum_no_observed_values:{name}:{unknown}")
    notes.append(f"sum_skipped_missing_values:{name}:{skipped}")
    return notes, unknown, skipped


def _apply_missing_groups(
    frame: pd.DataFrame, keys: list[str], policy: str
) -> tuple[pd.DataFrame, int, int, list[str]]:
    """Apply the null-group-key policy; neither branch is silent."""
    missing = int(frame[keys].isna().any(axis=1).sum())
    if policy == "drop":
        working = frame.dropna(subset=keys)
        notes = [f"dropped_missing_group_rows:{missing}"] if missing else []
        return working, missing, missing, notes
    notes = [f"missing_group_key_rows_kept:{missing}"] if missing else []
    return frame.copy(), missing, 0, notes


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
