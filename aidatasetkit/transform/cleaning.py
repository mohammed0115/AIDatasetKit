"""G3-W3 data-cleaning operations on the shared transform boundary."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.transform.output import HandlerOutput
from aidatasetkit.transform.types import (
    CLEAN_NUMERIC,
    DROP_MISSING,
    FILL_MISSING,
    MAP_CATEGORIES,
    NORMALIZE_TEXT,
    PARSE_DATES,
    REPLACE_VALUES,
    TransformLimits,
    TransformOperation,
    _unique_names,
)

__all__ = [
    "CLEANING_HANDLERS",
    "drop_missing_operation",
    "fill_missing_operation",
    "replace_values_operation",
    "normalize_text_operation",
    "map_categories_operation",
    "clean_numeric_operation",
    "parse_dates_operation",
]

_FILL_STRATEGIES = frozenset(
    {"constant", "mean", "median", "mode", "ffill", "bfill"}
)
_UNICODE_FORMS = frozenset({"none", "NFC", "NFKC", "NFD", "NFKD"})
_CASE_MODES = frozenset({"none", "lower", "upper"})
_UNKNOWN_POLICIES = frozenset({"keep", "null", "raise"})


def drop_missing_operation(
    columns: Sequence[str],
    *,
    how: str = "any",
) -> TransformOperation:
    """Drop rows with missing values in the selected columns.

    ``how='any'`` drops a row if any selected cell is missing.
    ``how='all'`` drops a row only if all selected cells are missing.
    Missing means ``isna`` — empty strings are not missing unless normalized first.
    """
    if not is_option(how, {"any", "all"}, name="how"):
        raise ValidationError("how must be 'any' or 'all'.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=DROP_MISSING,
        parameters={"columns": names, "how": how},
    )


def fill_missing_operation(
    columns: Sequence[str],
    *,
    strategy: str,
    value: Any = None,
    group_by: str | None = None,
) -> TransformOperation:
    """Fill missing values with an explicit strategy (never auto-selected)."""
    if not is_option(strategy, _FILL_STRATEGIES, name="strategy"):
        raise ValidationError(
            f"strategy must be one of {sorted(_FILL_STRATEGIES)}, got {strategy!r}."
        )
    names = _unique_names(columns, field="columns", allow_empty=False)
    if strategy == "constant" and value is None:
        raise ValidationError("constant fill requires an explicit value.")
    if strategy != "constant" and value is not None:
        raise ValidationError(f"strategy {strategy!r} must not include value.")
    if group_by is not None and (
        not isinstance(group_by, str) or not group_by
    ):
        raise ValidationError("group_by must be a non-empty string when provided.")
    if group_by is not None and strategy not in {"ffill", "bfill"}:
        raise ValidationError("group_by is only supported for ffill and bfill.")
    params: dict[str, Any] = {
        "columns": names,
        "strategy": strategy,
        "group_by": group_by,
    }
    if strategy == "constant":
        params["value"] = value
    return TransformOperation(operation_id=FILL_MISSING, parameters=params)


def replace_values_operation(
    columns: Sequence[str],
    *,
    sentinels: Sequence[Any],
    replacement: Any | None = None,
    replace_with_null: bool = True,
) -> TransformOperation:
    """Replace explicitly declared sentinel values.

    Default replacement is null (``pd.NA``). A non-null replacement requires
    ``replace_with_null=False``. Never silently drops rows.
    """
    names = _unique_names(columns, field="columns", allow_empty=False)
    if not isinstance(sentinels, Sequence) or isinstance(sentinels, (str, bytes)):
        raise ValidationError("sentinels must be a sequence.")
    if not sentinels:
        raise ValidationError("sentinels must be non-empty.")
    if replace_with_null and replacement is not None:
        raise ValidationError("replace_with_null=True must not include replacement.")
    if not replace_with_null and replacement is None:
        raise ValidationError("replace_with_null=False requires an explicit replacement.")
    return TransformOperation(
        operation_id=REPLACE_VALUES,
        parameters={
            "columns": names,
            "sentinels": tuple(sentinels),
            "replacement": replacement,
            "replace_with_null": replace_with_null,
        },
    )


def normalize_text_operation(
    columns: Sequence[str],
    *,
    strip: bool = True,
    collapse_whitespace: bool = False,
    case: str = "none",
    empty_to_null: bool = False,
    unicode_form: str = "none",
) -> TransformOperation:
    """Normalize text columns. Nulls stay null; never stringify missing values."""
    if not is_option(case, _CASE_MODES, name="case"):
        raise ValidationError(f"case must be one of {sorted(_CASE_MODES)}.")
    if not is_option(unicode_form, _UNICODE_FORMS, name="unicode_form"):
        raise ValidationError(f"unicode_form must be one of {sorted(_UNICODE_FORMS)}.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=NORMALIZE_TEXT,
        parameters={
            "columns": names,
            "strip": bool(strip),
            "collapse_whitespace": bool(collapse_whitespace),
            "case": case,
            "empty_to_null": bool(empty_to_null),
            "unicode_form": unicode_form,
        },
    )


def map_categories_operation(
    columns: Sequence[str],
    *,
    mapping: Mapping[Any, Any],
    unknown: str = "raise",
) -> TransformOperation:
    """Apply an explicit category mapping. No fuzzy or business defaults."""
    if not is_option(unknown, _UNKNOWN_POLICIES, name="unknown"):
        raise ValidationError(f"unknown must be one of {sorted(_UNKNOWN_POLICIES)}.")
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValidationError("mapping must be a non-empty mapping.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=MAP_CATEGORIES,
        parameters={
            "columns": names,
            "mapping": dict(mapping),
            "unknown": unknown,
        },
    )


def clean_numeric_operation(
    columns: Sequence[str],
    *,
    infinite_to_null: bool = False,
) -> TransformOperation:
    """Numeric hygiene that does not guess locales or truncate fractions.

    Locale-specific separators and currency symbols are unsupported — callers
    must pre-normalize strings or use an explicit cast after cleaning.
    """
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=CLEAN_NUMERIC,
        parameters={
            "columns": names,
            "infinite_to_null": bool(infinite_to_null),
        },
    )


def parse_dates_operation(
    columns: Sequence[str],
    *,
    format: str | None = None,
    formats: Sequence[str] | None = None,
    on_error: str = "raise",
    utc: bool = False,
) -> TransformOperation:
    """Parse dates with explicit formats. Day/month guessing is forbidden.

    Give exactly one of ``format`` (one strftime format) or ``formats`` (a
    list tried in order for each value; the first that parses it wins).

    Nothing fails silently (ADK-3). With ``on_error='null'`` a value no format
    parses becomes missing and the result warns
    ``parse_dates_failed:<column>:<n>``. With ``formats``, a column whose
    values need more than one of the formats warns
    ``mixed_date_formats:<column>:<i>=<n>,...`` (``i`` is the position in
    ``formats``), and a value that two formats both parse into *different*
    dates is ambiguous: refused under ``on_error='raise'``, kept as the first
    format's reading and warned as ``ambiguous_dates:<column>:<n>`` under
    ``'null'``. Warnings never quote a value.
    """
    if (format is None) == (formats is None):
        raise ValidationError("parse_dates takes exactly one of format or formats.")
    if format is not None and (not isinstance(format, str) or not format):
        raise ValidationError("format must be a non-empty strftime format string.")
    declared: tuple[str, ...] | None = None
    if formats is not None:
        if isinstance(formats, (str, bytes)) or not isinstance(formats, Sequence) or not formats:
            raise ValidationError("formats must be a non-empty list of strftime format strings.")
        if not all(isinstance(item, str) and item for item in formats):
            raise ValidationError("formats must hold non-empty strftime format strings.")
        if len(set(formats)) != len(formats):
            raise ValidationError("formats lists the same format more than once.")
        declared = tuple(formats)
    if not is_option(on_error, {"raise", "null"}, name="on_error"):
        raise ValidationError("on_error must be 'raise' or 'null'.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    parameters: dict[str, Any] = {"columns": names}
    # A single format keeps the parameter shape it always had, so existing
    # operations keep their fingerprints.
    if declared is None:
        parameters["format"] = format
    else:
        parameters["formats"] = declared
    parameters["on_error"] = on_error
    parameters["utc"] = bool(utc)
    return TransformOperation(operation_id=PARSE_DATES, parameters=parameters)


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #


def drop_missing(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "drop_missing")
    how = parameters["how"]
    before = len(frame)
    result = frame.dropna(subset=columns, how=how)
    removed = before - len(result)
    return HandlerOutput(
        frame=result.copy(),
        metrics=MappingProxyType(
            {
                "removed_row_count": int(removed),
                "affected_row_count": int(removed),
            }
        ),
    )


def fill_missing(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "fill_missing")
    strategy = parameters["strategy"]
    group_by = parameters.get("group_by")
    out = frame.copy()
    cells = 0
    rows_touched: set[Any] = set()

    for column in columns:
        series = out[column]
        original_missing = series.isna()
        if not original_missing.any():
            continue
        if strategy == "constant":
            out.loc[original_missing, column] = parameters["value"]
            filled_mask = original_missing
        elif strategy in {"mean", "median"}:
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().sum() == 0:
                raise ValidationError(
                    f"fill_missing strategy {strategy!r} requires at least one "
                    f"non-null numeric value in column {column!r}."
                )
            fill_value = (
                float(numeric.mean()) if strategy == "mean" else float(numeric.median())
            )
            out.loc[original_missing, column] = fill_value
            filled_mask = original_missing
        elif strategy == "mode":
            out.loc[original_missing, column] = _mode_value(series)
            filled_mask = original_missing
        elif strategy in {"ffill", "bfill"}:
            if group_by is not None:
                if group_by not in out.columns:
                    raise ValidationError(
                        f"fill_missing group_by column {group_by!r} is missing."
                    )
                grouped = series.groupby(out[group_by], sort=False, observed=True)
                filled = grouped.ffill() if strategy == "ffill" else grouped.bfill()
            else:
                filled = series.ffill() if strategy == "ffill" else series.bfill()
            filled_mask = original_missing & filled.notna()
            out.loc[filled_mask, column] = filled.loc[filled_mask]
        else:
            raise ValidationError(f"Unsupported fill strategy {strategy!r}.")

        cells += int(filled_mask.sum())
        rows_touched.update(out.index[filled_mask].tolist())

    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": int(len(rows_touched)),
            }
        ),
    )


def replace_values(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "replace_values")
    sentinels = parameters["sentinels"]
    if (
        limits.max_mapping_entries is not None
        and len(sentinels) > limits.max_mapping_entries
    ):
        raise TransformResourceLimitError(
            "replace_values sentinels exceed max_mapping_entries "
            f"({len(sentinels)} > {limits.max_mapping_entries}).",
            limit_name="max_mapping_entries",
            configured_limit=limits.max_mapping_entries,
            observed_value=len(sentinels),
        )
    replacement = pd.NA if parameters["replace_with_null"] else parameters["replacement"]
    out = frame.copy()
    cells = 0
    rows_touched: set[Any] = set()
    sentinel_set = list(sentinels)
    for column in columns:
        series = out[column]
        mask = series.isin(sentinel_set)
        # Also match NA sentinels explicitly if requested.
        if any(pd.isna(item) for item in sentinel_set):
            mask = mask | series.isna()
        count = int(mask.sum())
        if count:
            out.loc[mask, column] = replacement
            cells += count
            rows_touched.update(out.index[mask].tolist())
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": int(len(rows_touched)),
            }
        ),
    )


def normalize_text(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "normalize_text")
    out = frame.copy()
    cells = 0
    touched = None
    for column in columns:
        series = out[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValidationError(
                f"normalize_text refuses non-text column {column!r}."
            )
        non_null = series.notna()
        if non_null.any():
            # Prefer dtype inference (C-backed) over a default per-element Python scan.
            inferred = pd.api.types.infer_dtype(series, skipna=True)
            if inferred in {"string", "unicode", "empty"}:
                pass
            elif inferred.startswith("mixed"):
                sample = series.loc[non_null].to_numpy()
                if not all(isinstance(value, str) for value in sample):
                    raise ValidationError(
                        f"normalize_text requires string values in column {column!r}."
                    )
            else:
                raise ValidationError(
                    f"normalize_text requires string values in column {column!r}."
                )
        original = series.astype("string")
        text = original
        form = parameters["unicode_form"]
        if form != "none":
            text = text.map(
                lambda value, form=form: unicodedata.normalize(form, value)
                if isinstance(value, str)
                else value
            )
        if parameters["strip"]:
            text = text.str.strip()
        if parameters["collapse_whitespace"]:
            text = text.str.replace(r"\s+", " ", regex=True).str.strip()
        case = parameters["case"]
        if case == "lower":
            text = text.str.lower()
        elif case == "upper":
            text = text.str.upper()
        if parameters["empty_to_null"]:
            text = text.mask(text == "", pd.NA)
        changed = (original != text) & (series.notna() | text.notna())
        both_null = series.isna() & text.isna()
        changed = changed & ~both_null
        flag = changed.fillna(False)
        out[column] = text
        cells += int(flag.sum())
        touched = flag if touched is None else (touched | flag)
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": 0 if touched is None else int(touched.sum()),
            }
        ),
    )


def map_categories(
    frame: pd.DataFrame,
    parameters: Mapping[str, Any],
    *,
    limits: TransformLimits,
) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "map_categories")
    mapping = parameters["mapping"]
    if (
        limits.max_mapping_entries is not None
        and len(mapping) > limits.max_mapping_entries
    ):
        raise TransformResourceLimitError(
            "map_categories mapping exceeds max_mapping_entries "
            f"({len(mapping)} > {limits.max_mapping_entries}).",
            limit_name="max_mapping_entries",
            configured_limit=limits.max_mapping_entries,
            observed_value=len(mapping),
        )
    unknown = parameters["unknown"]
    out = frame.copy()
    cells = 0
    rows_touched: set[Any] = set()
    mapping_dict = dict(mapping)
    keys = list(mapping_dict.keys())
    for column in columns:
        series = out[column]
        null_mask = series.isna()
        in_map = series.isin(keys) & ~null_mask
        if unknown == "raise" and bool((~in_map & ~null_mask).any()):
            raise ValidationError(
                f"map_categories found an unmapped category in column {column!r}."
            )
        mapped = series.map(mapping_dict)
        if unknown == "keep":
            result = mapped.where(in_map, series)
        else:
            # null unknown values (and raise already validated)
            result = mapped.where(in_map | null_mask, pd.NA)
            result = result.mask(null_mask, pd.NA)
        changed = ~(
            (result.isna() & series.isna())
            | ((result == series) & result.notna() & series.notna())
        )
        out[column] = result
        cells += int(changed.fillna(True).sum())
        rows_touched.update(out.index[changed.fillna(True)].tolist())
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": int(len(rows_touched)),
            }
        ),
    )


def clean_numeric(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "clean_numeric")
    out = frame.copy()
    cells = 0
    rows_touched: set[Any] = set()
    for column in columns:
        series = out[column]
        # Do not silently replace original non-numeric with zero; leave NaN only where
        # the original was already null OR infinite_to_null path applies to inf.
        if not pd.api.types.is_numeric_dtype(series):
            raise ValidationError(
                f"clean_numeric requires a numeric dtype for column {column!r}; "
                "use cast_columns for string-to-number conversion."
            )
        if parameters["infinite_to_null"]:
            values = series.to_numpy(dtype=float, copy=True)
            inf_mask = np.isinf(values)
            count = int(inf_mask.sum())
            if count:
                values[inf_mask] = np.nan
                out[column] = values
                cells += count
                rows_touched.update(out.index[inf_mask].tolist())
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": int(len(rows_touched)),
            }
        ),
    )


def parse_dates(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    columns = list(parameters["columns"])
    _require_columns(frame, columns, "parse_dates")
    formats = (
        tuple(parameters["formats"]) if "formats" in parameters else (parameters["format"],)
    )
    on_error = parameters["on_error"]
    utc = parameters["utc"]
    out = frame.copy()
    cells = 0
    rows_touched: set[Any] = set()
    warnings: list[str] = []
    for column in columns:
        series = out[column]
        original_null = series.isna()
        readings = [_parse_with(series, column, fmt, utc) for fmt in formats]
        converted = readings[0]
        matched = [readings[0].notna()]
        for reading in readings[1:]:
            take = converted.isna() & reading.notna()
            converted = converted.mask(take, reading)
            matched.append(take)
        failed = converted.isna() & ~original_null
        if failed.any() and on_error == "raise":
            raise ValidationError(
                f"parse_dates could not parse {int(failed.sum())} value(s) "
                f"in column {column!r}."
            )
        if len(readings) > 1:
            ambiguous = _ambiguous(readings)
            if ambiguous:
                if on_error == "raise":
                    raise ValidationError(
                        f"parse_dates: {ambiguous} value(s) in column {column!r} parse "
                        "under more than one of the declared formats into different "
                        "dates; the formats do not decide them. Narrow the formats."
                    )
                warnings.append(f"ambiguous_dates:{column}:{ambiguous}")
            used = [(i, int(mask.sum())) for i, mask in enumerate(matched) if mask.any()]
            if len(used) > 1:
                summary = ",".join(f"{i}={n}" for i, n in used)
                warnings.append(f"mixed_date_formats:{column}:{summary}")
        if failed.any():
            warnings.append(f"parse_dates_failed:{column}:{int(failed.sum())}")
        out[column] = converted
        # Count cells that changed representation (successful parses + nulls from coerce)
        changed = ~original_null
        cells += int(changed.sum())
        rows_touched.update(out.index[changed].tolist())
    return HandlerOutput(
        frame=out,
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "affected_cell_count": int(cells),
                "affected_row_count": int(len(rows_touched)),
            }
        ),
    )


def _parse_with(series: pd.Series, column: str, fmt: str, utc: bool) -> pd.Series:
    try:
        return pd.to_datetime(series, format=fmt, errors="coerce", utc=utc)
    except (TypeError, ValueError) as error:
        raise ValidationError(
            f"parse_dates failed for column {column!r} with the declared format."
        ) from error


def _ambiguous(readings: list[pd.Series]) -> int:
    """Values two formats both parse, into different instants."""
    disagree = pd.Series(False, index=readings[0].index)
    for position, first in enumerate(readings):
        for second in readings[position + 1 :]:
            both = first.notna() & second.notna()
            disagree |= both & (first != second)
    return int(disagree.sum())


def _require_columns(frame: pd.DataFrame, columns: list[str], op: str) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"{op} references missing column(s): {missing}.")


def _mode_value(series: pd.Series) -> Any:
    present = series.dropna()
    if present.empty:
        raise ValidationError(
            "fill_missing strategy 'mode' requires at least one non-null value."
        )
    counts = present.value_counts(dropna=True)
    max_count = int(counts.iloc[0])
    # Deterministic tie-break: among values with max count, pick the first in
    # sorted order of their string keys then native order.
    candidates = [value for value, count in counts.items() if int(count) == max_count]
    try:
        return sorted(candidates, key=lambda item: (str(type(item)), str(item)))[0]
    except TypeError:
        return candidates[0]


CLEANING_HANDLERS = {
    DROP_MISSING: drop_missing,
    FILL_MISSING: fill_missing,
    REPLACE_VALUES: replace_values,
    NORMALIZE_TEXT: normalize_text,
    MAP_CATEGORIES: map_categories,
    CLEAN_NUMERIC: clean_numeric,
    PARSE_DATES: parse_dates,
}
