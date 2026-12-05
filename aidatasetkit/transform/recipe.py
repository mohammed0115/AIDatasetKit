"""Build transform operations from declared recipe steps (the CLI ``transform`` recipe).

A recipe step names an ``operation_id`` and its ``parameters`` as JSON. Each
step is built through the matching ``*_operation()`` builder, so an omitted
optional parameter takes the builder's documented default and a recipe is
validated exactly as the Python API validates the same call. A missing
required parameter, or a parameter the builder does not take, is refused with a
:class:`~aidatasetkit.core.exceptions.ValidationError` naming the step index,
the operation and the parameter; before NEW-DOC-001 such a step reached a
handler and failed as an unexplained ``KeyError``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from aidatasetkit.core.exceptions import ValidationError, ValidationTypeError
from aidatasetkit.transform.cleaning import (
    clean_numeric_operation,
    drop_missing_operation,
    fill_missing_operation,
    map_categories_operation,
    normalize_text_operation,
    parse_dates_operation,
    replace_values_operation,
)
from aidatasetkit.transform.reshape import (
    group_aggregate_operation,
    pivot_operation,
    unpivot_operation,
)
from aidatasetkit.transform.scaling import scale_columns_operation
from aidatasetkit.transform.types import (
    CAST_COLUMNS,
    CLEAN_NUMERIC,
    DERIVE_COLUMN,
    DROP_COLUMNS,
    DROP_DUPLICATES,
    DROP_MISSING,
    FILL_MISSING,
    FILTER_ROWS,
    GROUP_AGGREGATE,
    MAP_CATEGORIES,
    NORMALIZE_TEXT,
    PARSE_DATES,
    PIVOT,
    RENAME_COLUMNS,
    REORDER_COLUMNS,
    REPLACE_VALUES,
    SCALE_COLUMNS,
    SELECT_COLUMNS,
    SORT_ROWS,
    UNPIVOT,
    TransformOperation,
    cast_columns_operation,
    derive_column_operation,
    drop_columns_operation,
    drop_duplicates_operation,
    filter_rows_operation,
    rename_columns_operation,
    reorder_columns_operation,
    select_columns_operation,
    sort_rows_operation,
)

__all__ = ["RECIPE_BUILDERS", "operation_from_recipe_step"]

#: Every single-input operation a recipe may name -> its builder. The builders'
#: argument names are the operation's parameter keys. ``join_tables`` needs two
#: inputs and is not here.
RECIPE_BUILDERS: Mapping[str, Callable[..., TransformOperation]] = MappingProxyType(
    {
        SELECT_COLUMNS: select_columns_operation,
        DROP_COLUMNS: drop_columns_operation,
        RENAME_COLUMNS: rename_columns_operation,
        REORDER_COLUMNS: reorder_columns_operation,
        FILTER_ROWS: filter_rows_operation,
        SORT_ROWS: sort_rows_operation,
        CAST_COLUMNS: cast_columns_operation,
        DROP_DUPLICATES: drop_duplicates_operation,
        DERIVE_COLUMN: derive_column_operation,
        DROP_MISSING: drop_missing_operation,
        FILL_MISSING: fill_missing_operation,
        REPLACE_VALUES: replace_values_operation,
        NORMALIZE_TEXT: normalize_text_operation,
        MAP_CATEGORIES: map_categories_operation,
        CLEAN_NUMERIC: clean_numeric_operation,
        PARSE_DATES: parse_dates_operation,
        GROUP_AGGREGATE: group_aggregate_operation,
        PIVOT: pivot_operation,
        UNPIVOT: unpivot_operation,
        SCALE_COLUMNS: scale_columns_operation,
    }
)


def operation_from_recipe_step(
    index: int, operation_id: str, parameters: Mapping[str, Any]
) -> TransformOperation:
    """Build recipe step ``index`` through its operation's builder.

    Omitted optional parameters take the builder's defaults. A missing required
    parameter, an unknown parameter, or a value the builder refuses raises
    :class:`ValidationError` (:class:`ValidationTypeError` for a wrong kind of
    value) prefixed ``operations[<index>] (<operation_id>):``. An operation id
    with no builder is passed through unchanged, so the pipeline reports it as
    an unknown operation exactly as before.
    """
    builder = RECIPE_BUILDERS.get(operation_id)
    if builder is None:
        return TransformOperation(operation_id=operation_id, parameters=parameters)
    where = f"operations[{index}] ({operation_id})"
    accepted = inspect.signature(builder).parameters
    missing = [
        name
        for name, spec in accepted.items()
        if spec.default is inspect.Parameter.empty and name not in parameters
    ]
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise ValidationError(f"{where}: missing required parameter(s) {names}.")
    unknown = sorted(str(name) for name in parameters if name not in accepted)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        allowed = ", ".join(accepted)
        raise ValidationError(
            f"{where}: unknown parameter(s) {names}; this operation takes: {allowed}."
        )
    try:
        return builder(**parameters)
    except ValidationTypeError as error:
        raise ValidationTypeError(f"{where}: {error}") from error
    except ValidationError as error:
        raise ValidationError(f"{where}: {error}") from error
