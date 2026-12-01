"""Trend, temporal anomaly, and seasonality indicators (G5-07/08/09).

These are descriptive indicators over ordered observations. They are not
forecasts, causal explanations, or automatic data-cleaning actions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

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

    ``method='ols_slope'`` fits a least-squares slope against observation index
    0..n-1 after chronological sort. Magnitude is the slope; direction is
    up/down/flat/insufficient_data. This is historical description, not a
    prediction.
    """
    if method != "ols_slope":
        raise ValueError("method must be 'ols_slope'.")
    if not isinstance(min_observations, int) or min_observations < 2:
        raise ValueError("min_observations must be an integer >= 2.")
    if not isinstance(flat_epsilon, (int, float)) or flat_epsilon < 0:
        raise ValueError("flat_epsilon must be a non-negative number.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = limits if limits is not None else TemporalLimits()
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    if groups:
        grouped = work.groupby(list(groups), sort=False, dropna=False)
    else:
        grouped = [((), work)]

    for key, part in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        values = pd.to_numeric(part[value_column], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        status, direction, magnitude = _trend_from_values(
            finite, min_observations=min_observations, flat_epsilon=float(flat_epsilon)
        )
        row: dict[str, Any] = {
            "trend_status": status,
            "trend_direction": direction,
            "trend_magnitude": magnitude,
            "observation_count": int(len(finite)),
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
            }
        ),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        input_row_count=int(len(frame)),
        output_row_count=int(len(out)),
        warnings=("historical_trend_not_a_forecast",),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(out)),
                "insufficient_groups": int(
                    (out["trend_status"] == STATUS_INSUFFICIENT).sum()
                ),
            }
        ),
        assumptions=(
            "ols_slope_on_observation_index",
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
    """
    if method != "zscore":
        raise ValueError("method must be 'zscore'.")
    if not isinstance(threshold, (int, float)) or threshold <= 0:
        raise ValueError("threshold must be a positive number.")
    if not isinstance(min_observations, int) or min_observations < 3:
        raise ValueError("min_observations must be an integer >= 3.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = limits if limits is not None else TemporalLimits()
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)
    work["anomaly_score"] = pd.NA
    work["is_anomaly_candidate"] = False
    work["anomaly_status"] = STATUS_INSUFFICIENT

    warnings: list[str] = ["anomaly_candidate_not_automatic_error"]
    if groups:
        iterator = work.groupby(list(groups), sort=False, dropna=False)
    else:
        iterator = [(None, work)]

    for _, part in iterator:
        idx = part.index
        values = pd.to_numeric(part[value_column], errors="coerce")
        finite_mask = values.notna() & np.isfinite(values.to_numpy(dtype=float))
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
        work.loc[idx, "anomaly_status"] = STATUS_VALID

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
            }
        ),
        assumptions=(
            "zscore_against_group_sample_stats",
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
    """
    if not isinstance(seasonal_period, int) or isinstance(seasonal_period, bool) or seasonal_period < 2:
        raise ValueError("seasonal_period must be an integer >= 2 (observation lag).")
    if not isinstance(min_cycles, int) or min_cycles < 2:
        raise ValueError("min_cycles must be an integer >= 2.")

    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [value_column, order_by, *groups])
    policy = limits if limits is not None else TemporalLimits()
    _enforce_input_limits(frame, policy)

    input_fp = dataset_fingerprint(frame)
    work = frame.copy()
    work = work.sort_values([*groups, order_by], kind="mergesort").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    warnings: list[str] = ["seasonality_indicator_not_forecasting_model"]
    if groups:
        iterator = work.groupby(list(groups), sort=False, dropna=False)
    else:
        iterator = [((), work)]

    for key, part in iterator:
        key_tuple = key if isinstance(key, tuple) else (key,)
        values = pd.to_numeric(part[value_column], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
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
        lagged = finite[seasonal_period:]
        base = finite[:-seasonal_period]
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
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "output_rows": int(len(out)),
                "insufficient_groups": int(
                    (out["seasonality_status"] == STATUS_INSUFFICIENT).sum()
                )
                if len(out)
                else 0,
            }
        ),
        assumptions=(
            "explicit_seasonal_period_required",
            "lag_correlation_strength",
            "not_a_seasonal_forecast_model",
            "insufficient_cycles_not_claimed",
        ),
    )


def _trend_from_values(
    values: np.ndarray,
    *,
    min_observations: int,
    flat_epsilon: float,
) -> tuple[str, str, float | None]:
    if len(values) < min_observations:
        return STATUS_INSUFFICIENT, TREND_INSUFFICIENT, None
    if np.allclose(values, values[0]):
        return STATUS_CONSTANT, TREND_FLAT, 0.0
    x = np.arange(len(values), dtype=float)
    # np.polyfit degree 1 — deterministic OLS slope
    slope = float(np.polyfit(x, values, 1)[0])
    if abs(slope) <= flat_epsilon:
        return STATUS_VALID, TREND_FLAT, slope
    if slope > 0:
        return STATUS_VALID, TREND_UP, slope
    return STATUS_VALID, TREND_DOWN, slope


def _require_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [name for name in columns if name not in frame.columns]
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
        raise ValueError(f"{field} must be a sequence of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{field} entries must be non-empty strings.")
        if name in seen:
            raise ValueError(f"Duplicate {field} entry {name!r}.")
        seen.add(name)
        cleaned.append(name)
    if not cleaned and not allow_empty:
        raise ValueError(f"{field} must not be empty.")
    return tuple(cleaned)
