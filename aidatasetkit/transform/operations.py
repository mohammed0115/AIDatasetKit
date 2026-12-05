"""Handlers for declared tabular transform operations."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.digits import PHONE_LIKE, has_non_ascii_digits, normalize_digits
from aidatasetkit.transform.output import HandlerOutput
from aidatasetkit.transform.types import (
    CAST_COLUMNS,
    DERIVE_COLUMN,
    DROP_COLUMNS,
    DROP_DUPLICATES,
    FILTER_ROWS,
    RENAME_COLUMNS,
    REORDER_COLUMNS,
    SELECT_COLUMNS,
    SORT_ROWS,
    TransformLimits,
)

__all__ = ["HandlerOutput", "get_handler"]

_HANDLERS: dict | None = None


def get_handler(operation_id: str):
    global _HANDLERS
    if _HANDLERS is None:
        _HANDLERS = _build_handlers()
    return _HANDLERS.get(operation_id)


def select_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = parameters.get("columns")
    if not isinstance(columns, tuple):
        raise ValidationError("select_columns requires a 'columns' tuple.")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"select_columns references missing column(s): {missing}.")
    if not columns:
        return HandlerOutput(frame=frame.iloc[:, 0:0].copy())
    return HandlerOutput(frame=frame.loc[:, list(columns)].copy())


def drop_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = parameters.get("columns")
    if not isinstance(columns, tuple) or not columns:
        raise ValidationError("drop_columns requires a non-empty 'columns' tuple.")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"drop_columns references missing column(s): {missing}.")
    return HandlerOutput(frame=frame.drop(columns=list(columns)).copy())


def rename_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    mapping = parameters.get("mapping")
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValidationError("rename_columns requires a non-empty 'mapping'.")
    missing = [name for name in mapping if name not in frame.columns]
    if missing:
        raise ValidationError(f"rename_columns references missing column(s): {missing}.")
    destinations = list(mapping.values())
    sources = set(mapping)
    existing = set(map(str, frame.columns))
    for dest in destinations:
        if dest in existing and dest not in sources:
            raise ValidationError(
                f"rename_columns would overwrite existing column {dest!r}."
            )
        # Renaming onto another source that is also being renamed away is OK;
        # renaming two sources onto one destination is rejected at build time.
    return HandlerOutput(frame=frame.rename(columns=dict(mapping)).copy())


def reorder_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = parameters.get("columns")
    mode = parameters.get("mode", "complete")
    if not isinstance(columns, tuple) or not columns:
        raise ValidationError("reorder_columns requires a non-empty 'columns' tuple.")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"reorder_columns references missing column(s): {missing}.")
    present = [str(label) for label in frame.columns]
    if mode == "complete":
        if set(columns) != set(present) or len(columns) != len(present):
            raise ValidationError(
                "reorder_columns mode='complete' requires a permutation of all columns."
            )
        order = list(columns)
    else:
        remainder = [name for name in present if name not in columns]
        order = list(columns) + remainder
    return HandlerOutput(frame=frame.loc[:, order].copy())


def filter_rows(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    predicates = parameters.get("predicates")
    if not isinstance(predicates, tuple):
        raise ValidationError("filter_rows requires a 'predicates' tuple.")
    if not predicates:
        return HandlerOutput(
            frame=frame.copy(),
            warnings=("filter_rows with empty predicates kept all rows",),
        )

    mask = pd.Series(True, index=frame.index)
    for index, pred in enumerate(predicates):
        if not isinstance(pred, Mapping):
            raise ValidationError(f"predicates[{index}] must be a mapping.")
        column = pred["column"]
        if column not in frame.columns:
            raise ValidationError(
                f"filter_rows references missing column {column!r}."
            )
        op = pred["op"]
        selected = frame[column]
        if not isinstance(selected, pd.Series):
            # Unreachable through the executor, which refuses duplicate column
            # labels before any handler runs; a duplicated label would select
            # a DataFrame here and the mask below would be meaningless.
            raise ValidationError(
                f"filter_rows column {column!r} selects more than one column."
            )
        series = selected
        if op == "is_null":
            clause = series.isna()
        elif op == "is_not_null":
            clause = series.notna()
        elif op in {"in", "not_in"}:
            values = pred.get("values")
            if not isinstance(values, tuple) or not values:
                raise ValidationError(
                    f"predicates[{index}].values must be a non-empty tuple."
                )
            if (
                limits.max_filter_values is not None
                and len(values) > limits.max_filter_values
            ):
                raise TransformResourceLimitError(
                    "filter_rows values list exceeds max_filter_values "
                    f"({len(values)} > {limits.max_filter_values}).",
                    limit_name="max_filter_values",
                    configured_limit=limits.max_filter_values,
                    observed_value=len(values),
                )
            try:
                membership = series.isin(list(values))
            except TypeError as error:
                raise ValidationError(
                    f"predicates[{index}] cannot evaluate membership on column {column!r}."
                ) from error
            clause = membership if op == "in" else ~membership
            # Nulls never satisfy membership comparisons.
            clause = clause.fillna(False)
        else:
            value = pred.get("value")
            try:
                if op == "eq":
                    clause = series == value
                elif op == "ne":
                    clause = series != value
                elif op == "gt":
                    clause = series > value
                elif op == "ge":
                    clause = series >= value
                elif op == "lt":
                    clause = series < value
                elif op == "le":
                    clause = series <= value
                else:
                    raise ValidationError(f"Unsupported filter op {op!r}.")
            except TypeError as error:
                raise ValidationError(
                    f"predicates[{index}] cannot compare column {column!r} with the "
                    "declared value under op "
                    f"{op!r}."
                ) from error
            clause = clause.fillna(False)

        mask = mask & clause.astype(bool)

    return HandlerOutput(frame=frame.loc[mask].copy())


def sort_rows(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = parameters.get("columns")
    if not isinstance(columns, tuple) or not columns:
        raise ValidationError("sort_rows requires a non-empty 'columns' tuple.")
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"sort_rows references missing column(s): {missing}.")
    ascending = parameters.get("ascending", True)
    na_position = parameters.get("na_position", "last")
    if isinstance(ascending, tuple):
        asc: bool | list[bool] = list(ascending)
    else:
        asc = bool(ascending)
    try:
        sorted_frame = frame.sort_values(
            by=list(columns),
            ascending=asc,
            na_position=na_position,
            kind="mergesort",
        )
    except TypeError as error:
        raise ValidationError(
            "sort_rows cannot compare the requested columns with the current dtypes."
        ) from error
    return HandlerOutput(frame=sorted_frame.copy())


def cast_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    casts = parameters.get("casts")
    on_error = parameters.get("on_error", "raise")
    if not isinstance(casts, tuple) or not casts:
        raise ValidationError("cast_columns requires a non-empty 'casts' tuple.")
    normalize = bool(parameters.get("normalize_digits", False))
    out = frame.copy()
    converted = 0
    nulled = 0
    warnings: list[str] = []
    for item in casts:
        column = item["column"]
        to_type = item["to"]
        if column not in out.columns:
            raise ValidationError(f"cast_columns references missing column {column!r}.")
        series = out[column]
        if to_type in ("number", "integer"):
            series = _prepare_numeric_text(
                series, column, on_error=on_error, normalize=normalize, warnings=warnings
            )
        new_series, n_ok, n_null = _cast_series(series, to_type, on_error=on_error)
        if to_type in ("number", "integer") and n_null:
            warnings.append(f"cast_failed:{column}:{n_null}")
        out[column] = new_series
        converted += n_ok
        nulled += n_null
    return HandlerOutput(
        frame=out,
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "cast_success_count": int(converted),
                "cast_null_count": int(nulled),
            }
        ),
    )


def drop_duplicates(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    subset = parameters.get("subset")
    keep = parameters.get("keep", "first")
    if subset is not None:
        if not isinstance(subset, tuple) or not subset:
            raise ValidationError("drop_duplicates subset must be a non-empty tuple or None.")
        missing = [name for name in subset if name not in frame.columns]
        if missing:
            raise ValidationError(
                f"drop_duplicates references missing column(s): {missing}."
            )
        subset_list: list[str] | None = list(subset)
    else:
        subset_list = None
    before = len(frame)
    result = frame.drop_duplicates(subset=subset_list, keep=keep)
    removed = before - len(result)
    return HandlerOutput(
        frame=result.copy(),
        metrics=MappingProxyType({"removed_row_count": int(removed)}),
    )


def derive_column(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    name = parameters["name"]
    if name in frame.columns:
        raise ValidationError(f"derive_column destination {name!r} already exists.")
    op = parameters["op"]
    left = _operand(
        frame,
        parameters["left"],
        is_column=bool(parameters["left_is_column"]),
        side="left",
    )
    right = _operand(
        frame,
        parameters["right"],
        is_column=bool(parameters["right_is_column"]),
        side="right",
    )
    try:
        if op == "add":
            series = left + right
        elif op == "sub":
            series = left - right
        elif op == "mul":
            series = left * right
        elif op == "div":
            with np.errstate(divide="ignore", invalid="ignore"):
                series = left / right
            # Division by zero → ±inf; leave as-is (explicit, not silent drop).
        else:
            raise ValidationError(f"Unsupported derive op {op!r}.")
    except TypeError as error:
        raise ValidationError(
            "derive_column operands are not compatible for the declared operation."
        ) from error
    out = frame.copy()
    out[name] = series
    return HandlerOutput(frame=out)


def _operand(
    frame: pd.DataFrame,
    value: Any,
    *,
    is_column: bool,
    side: str,
) -> pd.Series | float | int:
    if is_column:
        if not isinstance(value, str) or value not in frame.columns:
            raise ValidationError(f"derive_column {side} column {value!r} is missing.")
        return pd.to_numeric(frame[value], errors="coerce")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"derive_column {side} constant must be numeric.")
    return value


def _cast_series(
    series: pd.Series,
    to_type: str,
    *,
    on_error: str,
) -> tuple[pd.Series, int, int]:
    if to_type == "text":
        # Preserve nulls; stringify the rest without leaking via errors.
        out = series.astype("string")
        return out, int(series.notna().sum()), 0
    if to_type == "boolean":
        return _cast_boolean(series, on_error=on_error)
    if to_type == "integer":
        numeric, n_ok, n_null = _cast_number(series, on_error=on_error)
        fractional = numeric.notna() & (numeric % 1 != 0)
        if fractional.any():
            if on_error == "raise":
                raise ValidationError(
                    "cast_columns cannot cast column to integer without truncation "
                    f"({int(fractional.sum())} value(s))."
                )
            numeric = numeric.mask(fractional, pd.NA)
            n_null += int(fractional.sum())
            n_ok = max(0, n_ok - int(fractional.sum()))
        return numeric.astype("Int64"), n_ok, n_null
    if to_type == "number":
        return _cast_number(series, on_error=on_error)
    if to_type == "date":
        return _cast_date(series, on_error=on_error)
    raise ValidationError(f"Unsupported cast type {to_type!r}.")


def _prepare_numeric_text(
    series: pd.Series,
    column: str,
    *,
    on_error: str,
    normalize: bool,
    warnings: list[str],
) -> pd.Series:
    """Digit normalisation and the phone guard ahead of a numeric cast.

    Only object and string columns are inspected; a numeric column is returned
    as it is. Values are never quoted in a message or a warning.
    """
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return series
    present = series.dropna()
    if present.empty:
        return series
    texts = present[[isinstance(value, str) for value in present]]
    phone = texts.str.fullmatch(PHONE_LIKE.pattern)
    phone_count = int(phone.sum()) if len(texts) else 0
    if phone_count:
        if on_error == "raise":
            raise ValidationError(
                f"cast_columns will not cast column {column!r} to a number: "
                f"{phone_count} value(s) look like phone numbers (a '+' and 8 to 15 "
                "digits), which would lose the '+'. Keep the column as text."
            )
        series = series.mask(series.index.isin(phone[phone].index), pd.NA)
        warnings.append(f"cast_phone_like:{column}:{phone_count}")
    if normalize:
        return series.map(normalize_digits, na_action="ignore")
    arabic = int(sum(1 for value in texts if has_non_ascii_digits(value)))
    if arabic:
        if on_error == "raise":
            raise ValidationError(
                f"cast_columns could not convert {arabic} value(s) in column {column!r} "
                "to number: they are written with Arabic-Indic digits. Pass "
                "normalize_digits=True to read them."
            )
        warnings.append(f"cast_non_ascii_digits:{column}:{arabic}")
    return series


def _cast_number(
    series: pd.Series, *, on_error: str
) -> tuple[pd.Series, int, int]:
    converted = pd.to_numeric(series, errors="coerce")
    original_null = series.isna()
    failed = converted.isna() & ~original_null
    if failed.any() and on_error == "raise":
        raise ValidationError(
            f"cast_columns could not convert {int(failed.sum())} value(s) to number."
        )
    n_null = int(failed.sum()) if on_error == "null" else 0
    n_ok = int((~converted.isna()).sum())
    return converted.astype("float64"), n_ok, n_null


def _cast_boolean(
    series: pd.Series, *, on_error: str
) -> tuple[pd.Series, int, int]:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean"), int(series.notna().sum()), 0
    mapping = {
        True: True,
        False: False,  # 1 and 0 hash like True and False, so they map here too
        "true": True,
        "false": False,
        "True": True,
        "False": False,
        "1": True,
        "0": False,
    }
    out = series.map(lambda value: mapping.get(value, pd.NA) if not pd.isna(value) else pd.NA)
    failed = series.notna() & out.isna()
    if failed.any() and on_error == "raise":
        raise ValidationError(
            f"cast_columns could not convert {int(failed.sum())} value(s) to boolean."
        )
    return out.astype("boolean"), int(out.notna().sum()), int(failed.sum())


def _cast_date(
    series: pd.Series, *, on_error: str
) -> tuple[pd.Series, int, int]:
    converted = pd.to_datetime(series, errors="coerce", utc=False)
    original_null = series.isna()
    failed = converted.isna() & ~original_null
    if failed.any() and on_error == "raise":
        raise ValidationError(
            f"cast_columns could not convert {int(failed.sum())} value(s) to date."
        )
    return converted, int(converted.notna().sum()), int(failed.sum())


def _build_handlers() -> dict:
    from aidatasetkit.transform.cleaning import CLEANING_HANDLERS
    from aidatasetkit.transform.reshape import RESHAPE_HANDLERS
    from aidatasetkit.transform.scaling import SCALING_HANDLERS

    handlers = {
        SELECT_COLUMNS: select_columns,
        DROP_COLUMNS: drop_columns,
        RENAME_COLUMNS: rename_columns,
        REORDER_COLUMNS: reorder_columns,
        FILTER_ROWS: filter_rows,
        SORT_ROWS: sort_rows,
        CAST_COLUMNS: cast_columns,
        DROP_DUPLICATES: drop_duplicates,
        DERIVE_COLUMN: derive_column,
    }
    handlers.update(CLEANING_HANDLERS)
    handlers.update(RESHAPE_HANDLERS)
    handlers.update(SCALING_HANDLERS)
    return handlers
