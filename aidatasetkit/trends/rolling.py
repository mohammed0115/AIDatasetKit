"""Observation-based rolling metrics and moving averages (G5-04, G5-05).

Windows are counted in ordered observations, not calendar months, unless the
caller first aggregates with ``aggregate_by_period``. Trailing windows never
consume future rows. Centered windows are non-causal and labeled as such.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.arguments import is_option, missing_labels, require_instance
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
    ValidationTypeError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.trends.types import TemporalLimits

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
    """
    _require_frame(frame)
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

    def _apply(series: pd.Series, fn: str) -> pd.Series:
        roller = series.rolling(window=window, min_periods=min_obs, center=center)
        if fn == "mean":
            return roller.mean()
        if fn == "sum":
            return roller.sum()
        if fn == "std":
            return roller.std(ddof=1)
        if fn == "min":
            return roller.min()
        if fn == "max":
            return roller.max()
        return roller.count().astype("float64")

    if groups:
        for fn in fns:
            col = f"rolling_{fn}_{window}"
            work[col] = (
                work.groupby(list(groups), sort=False, dropna=False, observed=True)[value_column]
                .transform(lambda s, f=fn: _apply(s, f))
            )
    else:
        for fn in fns:
            work[f"rolling_{fn}_{window}"] = _apply(work[value_column], fn)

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


def _require_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )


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


def _unique_names(
    names: Sequence[str],
    *,
    field: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{field} entries must be non-empty strings.")
        if name in seen:
            raise ValidationError(f"Duplicate {field} entry {name!r}.")
        seen.add(name)
        cleaned.append(name)
    if not cleaned and not allow_empty:
        raise ValidationError(f"{field} must not be empty.")
    return tuple(cleaned)
