"""Observation-based rolling metrics and moving averages (G5-04, G5-05).

Windows are counted in ordered observations, not calendar months, unless the
caller first aggregates with ``aggregate_by_period``. Trailing windows never
consume future rows. Centered windows are non-causal and labeled as such.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
import numbers
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option, missing_labels, require_instance
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
    ValidationTypeError,
)
from aidatasetkit.core.fingerprint import dataset_fingerprint
from aidatasetkit.trends.types import TemporalLimits
from aidatasetkit.trends._validation import require_frame as _require_frame, unique_names as _unique_names

__all__ = [
    "ROLLING_METRICS",
    "MOVING_AVERAGE",
    "ROLLING_METRIC_FNS",
    "RollingResult",
    "rolling_metrics",
    "moving_average",
]

ROLLING_METRICS = "rolling_metrics"
MOVING_AVERAGE = "moving_average"
ROLLING_METRIC_FNS = frozenset({"mean", "sum", "std", "min", "max", "count"})


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class RollingResult:
    frame: pd.DataFrame
    operation_id: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    input_row_count: int
    output_row_count: int
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "input_row_count": self.input_row_count,
            "output_row_count": self.output_row_count,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
        }


def rolling_metrics(
    frame: pd.DataFrame,
    *,
    value_column: str,
    window: int,
    metrics: Sequence[str] = ("mean",),
    min_periods: int | None = None,
    order_by: str,
    group_by: Sequence[str] | None = None,
    center: bool = False,
    limits: TemporalLimits | None = None,
) -> RollingResult:
    """Compute trailing (or explicitly centered) observation-window metrics.

    ``window`` is an observation count after sorting by ``order_by`` within each
    group. This is not a calendar-month span unless the input rows are already
    one observation per calendar period.

    The value column must be numeric: text, bytes and booleans are refused,
    never coerced (NEW-R7-001). A window that holds ``+inf`` or ``-inf`` has no
    finite mean, sum, std, min or max, so those metrics are ``NaN`` for it and
    the result warns ``non_finite_values:<column>:<n>``; ``count`` still counts
    every non-missing observation. Missing values are skipped, as before.

    Raises:
        ValidationError: For a non-numeric or boolean value column and for
            invalid window arguments.
    """
    _require_frame(frame)
    policy, min_obs = _window_arguments(window, min_periods, center, limits)

    fns = _unique_metric_fns(metrics)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    _enforce_input_limits(frame, policy)

    warnings: list[str] = []
    assumptions = [
        "observation_window_not_calendar_span",
        "group_isolated_windows",
        "partial_windows_null_until_min_periods",
    ]
    if center:
        warnings.append("centered_window_non_causal_uses_future_observations")
        assumptions.append("centered_window_non_causal")
    else:
        assumptions.append("trailing_window_no_future_leakage")

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    sort_cols = [*groups, order_by]
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    values = _numeric_values(work[value_column], value_column)
    non_finite = int(np.isinf(values.to_numpy()).sum())
    if non_finite:
        warnings.append(f"non_finite_values:{value_column}:{non_finite}")

    def _apply(series: pd.Series, fn: str) -> pd.Series:
        return _rolling_series(series, fn, window=window, min_obs=min_obs, center=center)

    for fn in fns:
        col = f"rolling_{fn}_{window}"
        if groups:
            keys = [work[g] for g in groups]
            work[col] = values.groupby(keys, sort=False, dropna=False, observed=True).transform(
                lambda s, f=fn: _apply(s, f)
            )
        else:
            work[col] = _apply(values, fn)

    params = MappingProxyType(
        {
            "value_column": value_column,
            "window": window,
            "metrics": list(fns),
            "min_periods": min_obs,
            "order_by": order_by,
            "group_by": list(groups),
            "center": center,
            "window_kind": "observation",
        }
    )
    return RollingResult(
        frame=work,
        operation_id=ROLLING_METRICS,
        parameters=params,
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(work),
        input_row_count=int(len(frame)),
        output_row_count=int(len(work)),
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(work)),
                "window": int(window),
                "metric_count": int(len(fns)),
            }
        ),
        assumptions=tuple(assumptions),
    )


def moving_average(
    frame: pd.DataFrame,
    *,
    value_column: str,
    window: int,
    min_periods: int | None = None,
    order_by: str,
    group_by: Sequence[str] | None = None,
    center: bool = False,
    limits: TemporalLimits | None = None,
) -> RollingResult:
    """Simple moving average (G5-05) — observation-window mean."""
    result = rolling_metrics(
        frame,
        value_column=value_column,
        window=window,
        metrics=("mean",),
        min_periods=min_periods,
        order_by=order_by,
        group_by=group_by,
        center=center,
        limits=limits,
    )
    params = dict(result.parameters)
    return RollingResult(
        frame=result.frame,
        operation_id=MOVING_AVERAGE,
        parameters=MappingProxyType(params),
        input_fingerprint=result.input_fingerprint,
        output_fingerprint=result.output_fingerprint,
        input_row_count=result.input_row_count,
        output_row_count=result.output_row_count,
        warnings=result.warnings,
        metrics=result.metrics,
        assumptions=result.assumptions + ("moving_average_is_rolling_mean",),
    )


def _window_arguments(
    window: int, min_periods: int | None, center: bool, limits: TemporalLimits | None
) -> tuple[TemporalLimits, int]:
    """Validate the window arguments; return the limits policy and ``min_periods``."""
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValidationError("window must be a positive integer (observation count).")
    if not isinstance(center, bool):
        raise ValidationTypeError(f"center must be a bool, got {type(center).__name__}.")
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    if policy.max_window is not None and window > policy.max_window:
        raise TrendsResourceLimitError(
            f"window exceeds max_window ({window} > {policy.max_window}).",
            limit_name="max_window",
            configured_limit=policy.max_window,
            observed_value=window,
        )
    min_obs = window if min_periods is None else min_periods
    if not isinstance(min_obs, int) or isinstance(min_obs, bool) or min_obs < 1:
        raise ValidationError("min_periods must be a positive integer.")
    if min_obs > window:
        raise ValidationError("min_periods cannot exceed window.")
    return policy, min_obs


def _numeric_values(series: pd.Series, column: str) -> pd.Series:
    """``series`` as float64, refusing text, bytes and booleans (NEW-R7-001).

    Missing values stay ``NaN``; ``+-inf`` is kept so the caller can mark the
    windows that hold it.
    """
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValidationError(f"Column {column!r} must be numeric; booleans are not numbers.")
    if not pd.api.types.is_numeric_dtype(series.dtype):
        bad = sum(
            1
            for value in series.tolist()
            if not _is_missing(value)
            and (
                isinstance(value, (bool, np.bool_, str, bytes, bytearray))
                or not isinstance(value, (numbers.Real, Decimal))
            )
        )
        if bad:
            raise ValidationError(
                f"Column {column!r} contains {bad} non-numeric value(s); text, bytes "
                "and booleans are never coerced to numbers."
            )
    out = pd.Series(
        [np.nan if _is_missing(v) else float(v) for v in series.tolist()]
        if not pd.api.types.is_numeric_dtype(series.dtype)
        else series.astype("float64").to_numpy(),
        index=series.index,
        dtype="float64",
    )
    return out


def _is_missing(value: Any) -> bool:
    return value is None or value is pd.NA or value is pd.NaT or (
        isinstance(value, float) and value != value
    )


def _rolling_series(
    series: pd.Series, fn: str, *, window: int, min_obs: int, center: bool
) -> pd.Series:
    """One rolling metric; value metrics are NaN for windows holding +-inf."""
    roller = series.rolling(window=window, min_periods=min_obs, center=center)
    if fn == "count":
        return roller.count().astype("float64")
    if fn == "mean":
        out = roller.mean()
    elif fn == "sum":
        out = roller.sum()
    elif fn == "std":
        out = roller.std(ddof=1)
    elif fn == "min":
        out = roller.min()
    else:
        out = roller.max()
    inf_flags = pd.Series(np.isinf(series.to_numpy()).astype("float64"), index=series.index)
    has_inf = inf_flags.rolling(window=window, min_periods=1, center=center).sum() > 0
    return out.mask(has_inf)


def _unique_metric_fns(metrics: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(metrics, Sequence) or isinstance(metrics, (str, bytes)):
        raise ValidationError("metrics must be a sequence of metric names.")
    if not metrics:
        raise ValidationError("metrics must not be empty.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in metrics:
        if not is_option(name, ROLLING_METRIC_FNS, name="name"):
            raise ValidationError(
                f"Unsupported rolling metric {name!r}; "
                f"allowed={sorted(ROLLING_METRIC_FNS)}."
            )
        if name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    return tuple(cleaned)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = missing_labels(frame.columns, columns, name="column")
    if missing:
        raise SchemaError(f"Missing required columns: {missing}.")


def _enforce_input_limits(frame: pd.DataFrame, limits: TemporalLimits) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    cells = rows * cols
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_rows ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_columns ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cells > limits.max_cells:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_cells ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )
