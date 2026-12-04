"""Trend, temporal anomaly, and seasonality indicators (G5-07/08/09).

These are descriptive indicators over ordered observations. They are not
forecasts, causal explanations, or automatic data-cleaning actions.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import missing_labels, require_instance
from aidatasetkit.core.exceptions import (
    DomainError,
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.statistics import StatisticsEngine
from aidatasetkit.trends.types import TemporalLimits

__all__ = [
    "DETECT_TREND",
    "TEMPORAL_ANOMALY_CANDIDATES",
    "SEASONALITY_INDICATORS",
    "TREND_UP",
    "TREND_DOWN",
    "TREND_FLAT",
    "TREND_INSUFFICIENT",
    "STATUS_VALID",
    "STATUS_INSUFFICIENT",
    "STATUS_CONSTANT",
    "STATUS_UNDEFINED_NONFINITE",
    "TrendResult",
    "AnomalyResult",
    "SeasonalityResult",
    "detect_trend",
    "temporal_anomaly_candidates",
    "seasonality_indicators",
]

DETECT_TREND = "detect_trend"
TEMPORAL_ANOMALY_CANDIDATES = "temporal_anomaly_candidates"
SEASONALITY_INDICATORS = "seasonality_indicators"

TREND_UP = "up"
TREND_DOWN = "down"
TREND_FLAT = "flat"
TREND_INSUFFICIENT = "insufficient_data"

STATUS_VALID = "valid"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_CONSTANT = "constant_series"
STATUS_UNDEFINED_NONFINITE = "undefined_nonfinite"

# Time axes for detect_trend (NUM-003).
_AXIS_NUMERIC = "numeric"
_AXIS_DATETIME = "datetime"
_AXIS_PERIOD = "period"
_AXIS_ROW_POSITION = "row_position"
_SECONDS_PER_DAY = 86400.0


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class TrendResult:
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


@dataclass(frozen=True, slots=True)
class AnomalyResult:
    frame: pd.DataFrame
    operation_id: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    input_row_count: int
    output_row_count: int
    candidate_count: int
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
            "candidate_count": self.candidate_count,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True, slots=True)
class SeasonalityResult:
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


def detect_trend(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    group_by: Sequence[str] | None = None,
    min_observations: int = 3,
    flat_epsilon: float = 1e-12,
    method: str = "ols_slope",
    limits: TemporalLimits | None = None,
) -> TrendResult:
    """Descriptive trend direction and magnitude per group (G5-07).

    ``method='ols_slope'`` fits a least-squares slope of the value against the
    real time axis of ``order_by`` (NUM-003), so missing values and absent rows
    keep their true position:

    - numeric ``order_by``: the order values themselves (slope per order unit);
    - datetime ``order_by`` (naive or tz-aware): elapsed days (slope per day);
    - ``Period`` ``order_by``: period ordinals (slope per period);
    - any other ``order_by`` (text labels, booleans): the row position in the
      sorted group, missing-value rows included. Absent rows cannot be seen on
      this axis; the warning ``trend_time_axis_row_position`` says so.

    Missing values are excluded and counted in
    ``missing_observations_in_series:<k>``. A group holding +/-inf is
    ``undefined_nonfinite``; a group whose time axis has zero variance is
    ``insufficient_data`` with ``degenerate_time_axis_zero_variance``. A
    series is ``constant_series`` only when all its values are exactly equal
    (NUM-002). Magnitude is the slope; direction is up/down/flat/
    insufficient_data. This is historical description, not a prediction.
    """
    if method != "ols_slope":
        raise ValidationError("method must be 'ols_slope'.")
    if not isinstance(min_observations, int) or min_observations < 2:
        raise ValidationError("min_observations must be an integer >= 2.")
    if not isinstance(flat_epsilon, (int, float)) or flat_epsilon < 0:
        raise ValidationError("flat_epsilon must be a non-negative number.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)

    axis_kind = _time_axis_kind(work[order_by])
    rows: list[dict[str, Any]] = []
    counts = {"missing": 0, "nonfinite": 0, "degenerate": 0}
    grouped: Iterable[tuple[Hashable, pd.DataFrame]]
    if groups:
        grouped = work.groupby(list(groups), sort=False, dropna=False, observed=True)
    else:
        grouped = [((), work)]

    for key, part in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        values = pd.to_numeric(part[value_column], errors="coerce").to_numpy(dtype=float)
        x = _time_axis(part[order_by], axis_kind)
        has_inf = bool(np.isinf(values).any())
        usable = np.isfinite(values) & np.isfinite(x)
        counts["missing"] += int((~usable & ~np.isinf(values)).sum())
        if has_inf:
            counts["nonfinite"] += int(np.isinf(values).sum())
            status, direction, magnitude = (
                STATUS_UNDEFINED_NONFINITE,
                TREND_INSUFFICIENT,
                None,
            )
        else:
            status, direction, magnitude, degenerate = _trend_from_values(
                x[usable],
                values[usable],
                min_observations=min_observations,
                flat_epsilon=float(flat_epsilon),
            )
            counts["degenerate"] += int(degenerate)
        row: dict[str, Any] = {
            "trend_status": status,
            "trend_direction": direction,
            "trend_magnitude": magnitude,
            "observation_count": int(usable.sum()),
            "kind": "calculated_statistic",
        }
        for name, value in zip(groups, key_tuple, strict=False):
            row[name] = value
        rows.append(row)

    out = pd.DataFrame(rows)
    if groups:
        out = out.sort_values(list(groups), kind="mergesort").reset_index(drop=True)

    if policy.max_groups is not None and len(out) > policy.max_groups:
        raise TrendsResourceLimitError(
            f"Trend groups exceed max_groups ({len(out)} > {policy.max_groups}).",
            limit_name="max_groups",
            configured_limit=policy.max_groups,
            observed_value=int(len(out)),
        )

    return TrendResult(
        frame=out,
        operation_id=DETECT_TREND,
        parameters=MappingProxyType(
            {
                "value_column": value_column,
                "order_by": order_by,
                "group_by": list(groups),
                "min_observations": min_observations,
                "flat_epsilon": float(flat_epsilon),
                "method": method,
                "time_axis": axis_kind,
                "time_unit": _time_unit(work[order_by], axis_kind),
            }
        ),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        input_row_count=int(len(frame)),
        output_row_count=int(len(out)),
        warnings=_signal_warnings(
            ["historical_trend_not_a_forecast"],
            missing=counts["missing"],
            nonfinite=counts["nonfinite"],
            extra=(
                ("degenerate_time_axis_zero_variance", counts["degenerate"] > 0),
                ("trend_time_axis_row_position", axis_kind == _AXIS_ROW_POSITION),
            ),
        ),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(out)),
                "insufficient_groups": int(
                    (out["trend_status"] == STATUS_INSUFFICIENT).sum()
                ),
                "missing_observations": counts["missing"],
                "nonfinite_values": counts["nonfinite"],
            }
        ),
        assumptions=(
            "ols_slope_on_row_position_order_by_not_temporal"
            if axis_kind == _AXIS_ROW_POSITION
            else "ols_slope_on_order_by_time_axis",
            "missing_values_excluded_positions_kept",
            "descriptive_not_predictive",
            "no_causal_claim",
            "trailing_history_only_no_future_rows",
        ),
    )


def temporal_anomaly_candidates(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    group_by: Sequence[str] | None = None,
    method: str = "zscore",
    threshold: float = 3.0,
    min_observations: int = 8,
    limits: TemporalLimits | None = None,
) -> AnomalyResult:
    """Flag time-ordered anomaly *candidates* without removing rows (G5-08).

    ``method='zscore'`` uses the group's sample mean/std via StatisticsEngine
    (ddof=1). Constant series yield no candidates with status noted in warnings.
    Distinct from G2 quality outlier cleaning — observations are retained.

    Because each z-score includes the point itself, no |z| can exceed
    ``(n-1)/sqrt(n)`` for ``n`` finite observations (2.47, 2.67 and 2.85 for
    n = 8, 9, 10). When that bound is below ``threshold`` the group cannot
    yield a candidate: it is ``insufficient_data`` with the warning
    ``threshold_unreachable_for_group_size`` (NUM-012). A group holding
    +/-inf is ``undefined_nonfinite`` and yields no candidates.
    """
    if method != "zscore":
        raise ValidationError("method must be 'zscore'.")
    if not isinstance(threshold, (int, float)) or threshold <= 0:
        raise ValidationError("threshold must be a positive number.")
    if not isinstance(min_observations, int) or min_observations < 3:
        raise ValidationError("min_observations must be an integer >= 3.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)
    work["anomaly_score"] = pd.NA
    work["is_anomaly_candidate"] = False
    work["anomaly_status"] = STATUS_INSUFFICIENT

    warnings: list[str] = ["anomaly_candidate_not_automatic_error"]
    iterator: Iterable[tuple[Hashable, pd.DataFrame]]
    if groups:
        iterator = work.groupby(list(groups), sort=False, dropna=False, observed=True)
    else:
        iterator = [(None, work)]

    missing_total = 0
    nonfinite_total = 0
    unreachable_groups = 0
    for _, part in iterator:
        idx = part.index
        values = pd.to_numeric(part[value_column], errors="coerce").astype(float)
        raw = values.to_numpy(dtype=float)
        inf_count = int(np.isinf(raw).sum())
        missing_total += int(np.isnan(raw).sum())
        if inf_count:
            nonfinite_total += inf_count
            work.loc[idx, "anomaly_status"] = STATUS_UNDEFINED_NONFINITE
            continue
        finite_mask = values.notna() & np.isfinite(raw)
        finite_vals = values.loc[finite_mask]
        if len(finite_vals) < min_observations:
            work.loc[idx, "anomaly_status"] = STATUS_INSUFFICIENT
            continue
        try:
            engine = StatisticsEngine(finite_vals.to_numpy(dtype=float), nan_policy="omit")
            mean = engine.mean()
            std = engine.std(ddof=1)
        except (DomainError, ValidationError):
            work.loc[idx, "anomaly_status"] = STATUS_CONSTANT
            warnings.append("constant_or_undefined_dispersion_no_candidates")
            continue
        if std == 0 or not np.isfinite(std):
            work.loc[idx, "anomaly_status"] = STATUS_CONSTANT
            warnings.append("constant_series_no_anomaly_candidates")
            continue
        scores = (values - mean) / std
        candidates = scores.abs() >= float(threshold)
        work.loc[idx, "anomaly_score"] = scores
        work.loc[idx, "is_anomaly_candidate"] = candidates.fillna(False)
        n_finite = len(finite_vals)
        if (n_finite - 1) / np.sqrt(n_finite) < float(threshold):
            unreachable_groups += 1
            work.loc[idx, "anomaly_status"] = STATUS_INSUFFICIENT
            continue
        work.loc[idx, "anomaly_status"] = STATUS_VALID

    if unreachable_groups:
        warnings.append("threshold_unreachable_for_group_size")
    warnings = list(_signal_warnings(warnings, missing=missing_total, nonfinite=nonfinite_total))
    candidate_count = int(work["is_anomaly_candidate"].fillna(False).sum())
    return AnomalyResult(
        frame=work,
        operation_id=TEMPORAL_ANOMALY_CANDIDATES,
        parameters=MappingProxyType(
            {
                "value_column": value_column,
                "order_by": order_by,
                "group_by": list(groups),
                "method": method,
                "threshold": float(threshold),
                "min_observations": min_observations,
            }
        ),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(work),
        input_row_count=int(len(frame)),
        output_row_count=int(len(work)),
        candidate_count=candidate_count,
        warnings=tuple(dict.fromkeys(warnings)),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(work)),
                "candidate_count": candidate_count,
                "threshold_unreachable_groups": unreachable_groups,
                "missing_observations": missing_total,
                "nonfinite_values": nonfinite_total,
            }
        ),
        assumptions=(
            "zscore_against_group_sample_stats",
            "zscore_bound_n_minus_1_over_sqrt_n",
            "rows_never_removed",
            "time_ordered_but_global_group_stats",
            "not_g2_outlier_cleaning",
        ),
    )


def seasonality_indicators(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    seasonal_period: int,
    group_by: Sequence[str] | None = None,
    min_cycles: int = 2,
    limits: TemporalLimits | None = None,
) -> SeasonalityResult:
    """Descriptive seasonality strength at an *explicit* lag (G5-09).

    ``seasonal_period`` is an observation lag (e.g. 12 for monthly data already
    period-aggregated). Strength is the Pearson correlation between the series
    and its seasonal lag. Insufficient cycles → status insufficient_data.
    Does not invent a seasonal period.

    The lag counts row positions in the sorted group. Missing values keep their
    position and the pairs (y_t, y_t+lag) that involve one are dropped pairwise
    (NUM-003), as pandas ``Series.corr(Series.shift(lag))`` does; the count is
    reported as ``missing_observations_in_series:<k>``. Absent rows are not
    inserted: when a numeric or datetime ``order_by`` is irregularly spaced the
    warning ``irregular_order_spacing_lag_is_positional`` is raised. A group
    holding +/-inf is ``undefined_nonfinite``.
    """
    if not isinstance(seasonal_period, int) or isinstance(seasonal_period, bool) or seasonal_period < 2:
        raise ValidationError("seasonal_period must be an integer >= 2 (observation lag).")
    if not isinstance(min_cycles, int) or min_cycles < 2:
        raise ValidationError("min_cycles must be an integer >= 2.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    warnings: list[str] = ["seasonality_indicator_not_forecasting_model"]
    iterator: Iterable[tuple[Hashable, pd.DataFrame]]
    if groups:
        iterator = work.groupby(list(groups), sort=False, dropna=False, observed=True)
    else:
        iterator = [((), work)]

    axis_kind = _time_axis_kind(work[order_by])
    missing_total = 0
    nonfinite_total = 0
    irregular = False
    for key, part in iterator:
        key_tuple = key if isinstance(key, tuple) else (key,)
        values = pd.to_numeric(part[value_column], errors="coerce").to_numpy(dtype=float)
        if axis_kind in (_AXIS_NUMERIC, _AXIS_DATETIME, _AXIS_PERIOD):
            irregular = irregular or _irregular_spacing(_time_axis(part[order_by], axis_kind))
        finite_mask = np.isfinite(values)
        finite = values[finite_mask]
        missing_total += int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        n = int(len(finite))
        needed = seasonal_period * min_cycles
        row: dict[str, Any] = {
            "seasonal_period": seasonal_period,
            "observation_count": n,
            "min_cycles_required": min_cycles,
            "kind": "descriptive_indicator",
        }
        for name, value in zip(groups, key_tuple, strict=False):
            row[name] = value
        if inf_count:
            nonfinite_total += inf_count
            row.update(
                {
                    "seasonality_status": STATUS_UNDEFINED_NONFINITE,
                    "seasonality_strength": None,
                    "cycles_observed": n // seasonal_period,
                }
            )
            rows.append(row)
            continue
        if n < needed:
            row.update(
                {
                    "seasonality_status": STATUS_INSUFFICIENT,
                    "seasonality_strength": None,
                    "cycles_observed": n // seasonal_period,
                }
            )
            rows.append(row)
            continue
        pair_mask = finite_mask[:-seasonal_period] & finite_mask[seasonal_period:]
        lagged = values[seasonal_period:][pair_mask]
        base = values[:-seasonal_period][pair_mask]
        if len(base) < 2 or np.std(base) == 0 or np.std(lagged) == 0:
            row.update(
                {
                    "seasonality_status": STATUS_CONSTANT,
                    "seasonality_strength": None,
                    "cycles_observed": n // seasonal_period,
                }
            )
            rows.append(row)
            continue
        strength = float(np.corrcoef(base, lagged)[0, 1])
        row.update(
            {
                "seasonality_status": STATUS_VALID,
                "seasonality_strength": strength,
                "cycles_observed": n // seasonal_period,
            }
        )
        rows.append(row)

    out = pd.DataFrame(rows)
    if groups and len(out):
        out = out.sort_values(list(groups), kind="mergesort").reset_index(drop=True)

    return SeasonalityResult(
        frame=out,
        operation_id=SEASONALITY_INDICATORS,
        parameters=MappingProxyType(
            {
                "value_column": value_column,
                "order_by": order_by,
                "group_by": list(groups),
                "seasonal_period": seasonal_period,
                "min_cycles": min_cycles,
            }
        ),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        input_row_count=int(len(frame)),
        output_row_count=int(len(out)),
        warnings=_signal_warnings(
            warnings,
            missing=missing_total,
            nonfinite=nonfinite_total,
            extra=(("irregular_order_spacing_lag_is_positional", irregular),),
        ),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(out)),
                "insufficient_groups": int(
                    (out["seasonality_status"] == STATUS_INSUFFICIENT).sum()
                )
                if len(out)
                else 0,
                "missing_observations": missing_total,
                "nonfinite_values": nonfinite_total,
            }
        ),
        assumptions=(
            "explicit_seasonal_period_required",
            "lag_correlation_strength",
            "lag_in_row_positions_missing_pairs_dropped_pairwise",
            "not_a_seasonal_forecast_model",
            "insufficient_cycles_not_claimed",
        ),
    )


def _trend_from_values(
    x: np.ndarray,
    values: np.ndarray,
    *,
    min_observations: int,
    flat_epsilon: float,
) -> tuple[str, str, float | None, bool]:
    """OLS slope of ``values`` on the time axis ``x``; the bool flags a degenerate axis."""
    if len(values) < min_observations:
        return STATUS_INSUFFICIENT, TREND_INSUFFICIENT, None, False
    xc = x - x.mean()
    sxx = float(np.dot(xc, xc))
    if not sxx > 0.0:
        return STATUS_INSUFFICIENT, TREND_INSUFFICIENT, None, True
    # NUM-002: constant means exactly equal, not "close"; flatness is flat_epsilon's job.
    if np.ptp(values) == 0:
        return STATUS_CONSTANT, TREND_FLAT, 0.0, False
    with np.errstate(over="ignore", invalid="ignore"):
        slope = float(np.dot(xc, values - values.mean()) / sxx)
    if not np.isfinite(slope):
        return STATUS_UNDEFINED_NONFINITE, TREND_INSUFFICIENT, None, False
    if abs(slope) <= flat_epsilon:
        return STATUS_VALID, TREND_FLAT, slope, False
    if slope > 0:
        return STATUS_VALID, TREND_UP, slope, False
    return STATUS_VALID, TREND_DOWN, slope, False


def _time_axis_kind(order: pd.Series) -> str:
    dtype = order.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return _AXIS_ROW_POSITION
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return _AXIS_DATETIME
    if isinstance(dtype, pd.PeriodDtype):
        return _AXIS_PERIOD
    if pd.api.types.is_numeric_dtype(dtype):
        return _AXIS_NUMERIC
    return _AXIS_ROW_POSITION


def _time_unit(order: pd.Series, kind: str) -> str:
    if kind == _AXIS_DATETIME:
        return "day"
    dtype = order.dtype
    if kind == _AXIS_PERIOD and isinstance(dtype, pd.PeriodDtype):
        return str(dtype)
    if kind == _AXIS_NUMERIC:
        return "order_by_unit"
    return "row_position"


def _time_axis(order: pd.Series, kind: str) -> np.ndarray:
    """Float time coordinate per row (NaN where the order value is missing)."""
    if kind == _AXIS_DATETIME:
        if order.isna().all():
            return np.full(len(order), np.nan)
        elapsed = (order - order.min()).dt.total_seconds()
        return elapsed.to_numpy(dtype=float, na_value=np.nan) / _SECONDS_PER_DAY
    if kind == _AXIS_PERIOD:
        ordinals = np.asarray(order.array.asi8, dtype=float)
        ordinals[order.isna().to_numpy()] = np.nan
        return ordinals
    if kind == _AXIS_NUMERIC:
        return pd.to_numeric(order, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return np.arange(len(order), dtype=float)


def _irregular_spacing(x: np.ndarray) -> bool:
    steps = np.diff(x[np.isfinite(x)])
    if len(steps) < 2:
        return False
    return not bool(np.allclose(steps, steps[0], rtol=1e-9, atol=0.0))


def _signal_warnings(
    base: Sequence[str],
    *,
    missing: int,
    nonfinite: int,
    extra: Sequence[tuple[str, bool]] = (),
) -> tuple[str, ...]:
    out = list(base)
    if missing:
        out.append(f"missing_observations_in_series:{missing}")
    if nonfinite:
        out.append(f"nonfinite_values_in_series:{nonfinite}")
    out.extend(code for code, present in extra if present)
    return tuple(dict.fromkeys(out))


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
