"""Deterministic baseline forecasting (G5-15 / G5-W3F).

Authorized methods: naive and seasonal-naive. No ARIMA/Prophet/DL. No new
dependencies. Forecasts never consume observations after ``train_cutoff``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option, missing_labels, require_instance, require_int
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.timeout import check_deadline
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.trends.types import PERIOD_FREQUENCIES, PeriodSpec, TemporalLimits
from aidatasetkit.trends._validation import require_frame as _require_frame

__all__ = [
    "METHOD_NAIVE",
    "METHOD_SEASONAL_NAIVE",
    "FORECAST",
    "BACKTEST_FORECAST",
    "STATUS_VALID",
    "STATUS_INSUFFICIENT",
    "STATUS_UNDEFINED",
    "ForecastResult",
    "BacktestResult",
    "naive_forecast",
    "seasonal_naive_forecast",
    "forecast",
    "backtest_forecast",
    "mean_absolute_error",
    "root_mean_squared_error",
    "mean_absolute_percentage_error",
]

METHOD_NAIVE = "naive"
METHOD_SEASONAL_NAIVE = "seasonal_naive"
FORECAST = "forecast"
BACKTEST_FORECAST = "backtest_forecast"
STATUS_VALID = "valid"
STATUS_INSUFFICIENT = "insufficient_data"
STATUS_UNDEFINED = "undefined"

MissingPolicy = Literal["raise", "drop"]


def _empty_metrics() -> Mapping[str, int | float | None]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ForecastResult:
    """Typed forecast output with explicit historical vs predicted separation."""

    frame: pd.DataFrame
    operation_id: str
    method: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    train_cutoff: Any
    training_row_count: int
    forecast_row_count: int
    status: str
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int | float | None] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "method": self.method,
            "parameters": dict(self.parameters),
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "train_cutoff": _jsonable(self.train_cutoff),
            "training_row_count": self.training_row_count,
            "forecast_row_count": self.forecast_row_count,
            "status": self.status,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "kind": "forecast_estimate",
        }


@dataclass(frozen=True, slots=True)
class BacktestResult:
    frame: pd.DataFrame
    operation_id: str
    method: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    valid_evaluation_count: int
    mae: float | None
    rmse: float | None
    mape: float | None
    mape_status: str
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int | float | None] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "method": self.method,
            "parameters": dict(self.parameters),
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "valid_evaluation_count": self.valid_evaluation_count,
            "mae": self.mae,
            "rmse": self.rmse,
            "mape": self.mape,
            "mape_status": self.mape_status,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "kind": "evaluation_metric",
        }


def mean_absolute_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    a, p = _paired_finite(actual, predicted)
    if len(a) == 0:
        raise ValidationError("MAE requires at least one finite actual/prediction pair.")
    return float(np.mean(np.abs(a - p)))


def root_mean_squared_error(
    actual: Sequence[float], predicted: Sequence[float]
) -> float:
    a, p = _paired_finite(actual, predicted)
    if len(a) == 0:
        raise ValidationError("RMSE requires at least one finite actual/prediction pair.")
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mean_absolute_percentage_error(
    actual: Sequence[float], predicted: Sequence[float]
) -> tuple[float | None, str, int]:
    """Return ``(mape_or_none, status, excluded_zero_actual_count)``.

    MAPE is undefined when any included actual is zero under the approved policy
    that refuses zero-actual percentage errors (never report fake 0%).
    """
    a_all = np.asarray(list(actual), dtype=float)
    p_all = np.asarray(list(predicted), dtype=float)
    if a_all.shape != p_all.shape:
        raise ValidationError("actual and predicted must have the same length.")
    mask = np.isfinite(a_all) & np.isfinite(p_all)
    a = a_all[mask]
    p = p_all[mask]
    if len(a) == 0:
        return None, STATUS_UNDEFINED, 0
    zero_mask = a == 0.0
    excluded = int(zero_mask.sum())
    if excluded:
        return None, STATUS_UNDEFINED, excluded
    return float(np.mean(np.abs((a - p) / a)) * 100.0), STATUS_VALID, 0


def naive_forecast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    horizon: int,
    train_cutoff: Any,
    frequency: str | None = None,
    week_anchor: str = "MON",
    missing_target: MissingPolicy = "raise",
    limits: TemporalLimits | None = None,
) -> ForecastResult:
    """Last-observation-carried-forward forecast (naive)."""
    return forecast(
        frame,
        value_column=value_column,
        order_by=order_by,
        method=METHOD_NAIVE,
        horizon=horizon,
        train_cutoff=train_cutoff,
        frequency=frequency,
        week_anchor=week_anchor,
        missing_target=missing_target,
        limits=limits,
    )


def seasonal_naive_forecast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    horizon: int,
    train_cutoff: Any,
    seasonal_period: int,
    min_cycles: int = 2,
    frequency: str | None = None,
    week_anchor: str = "MON",
    missing_target: MissingPolicy = "raise",
    limits: TemporalLimits | None = None,
) -> ForecastResult:
    """Seasonal naive forecast with explicit ``seasonal_period``."""
    return forecast(
        frame,
        value_column=value_column,
        order_by=order_by,
        method=METHOD_SEASONAL_NAIVE,
        horizon=horizon,
        train_cutoff=train_cutoff,
        seasonal_period=seasonal_period,
        min_cycles=min_cycles,
        frequency=frequency,
        week_anchor=week_anchor,
        missing_target=missing_target,
        limits=limits,
    )


def forecast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    method: str,
    horizon: int,
    train_cutoff: Any,
    seasonal_period: int | None = None,
    min_cycles: int = 2,
    frequency: str | None = None,
    week_anchor: str = "MON",
    missing_target: MissingPolicy = "raise",
    limits: TemporalLimits | None = None,
) -> ForecastResult:
    """Generate deterministic baseline forecasts without future leakage."""
    policy = _check_forecast_request(
        frame,
        value_column=value_column,
        order_by=order_by,
        method=method,
        horizon=horizon,
        missing_target=missing_target,
        frequency=frequency,
        limits=limits,
    )

    input_fp = dataset_fingerprint(frame)
    train = _training_slice(
        frame,
        order_by=order_by,
        value_column=value_column,
        train_cutoff=train_cutoff,
        missing_target=missing_target,
    )
    values = train[value_column].to_numpy(dtype=float)
    stamps = train[order_by].tolist()
    n = len(values)
    warnings: list[str] = []
    limitations = [
        "deterministic_baseline_not_causal_model",
        "no_prediction_intervals",
        "accuracy_not_guaranteed",
    ]
    if frequency is not None:
        _assert_calendar_continuity(
            train[order_by], frequency=frequency, week_anchor=week_anchor
        )

    preds, assumptions, extra_limitations = _baseline_predictions(
        values,
        method=method,
        horizon=horizon,
        seasonal_period=seasonal_period,
        min_cycles=min_cycles,
        policy=policy,
    )
    limitations.extend(extra_limitations)

    future_stamps = _future_stamps(
        last_stamp=stamps[-1],
        horizon=horizon,
        frequency=frequency,
        week_anchor=week_anchor,
    )
    out = pd.DataFrame(
        {
            "forecast_timestamp": future_stamps,
            "forecast_value": preds,
            "method": method,
            "train_cutoff": train_cutoff,
            "kind": "forecast",
            "status": STATUS_VALID,
        }
    )
    params = {
        "value_column": value_column,
        "order_by": order_by,
        "method": method,
        "horizon": horizon,
        "train_cutoff": _jsonable(train_cutoff),
        "seasonal_period": seasonal_period,
        "min_cycles": min_cycles,
        "frequency": frequency,
        "week_anchor": week_anchor,
        "missing_target": missing_target,
        "training_row_count": n,
    }
    return ForecastResult(
        frame=out,
        operation_id=FORECAST,
        method=method,
        parameters=MappingProxyType(params),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        train_cutoff=train_cutoff,
        training_row_count=n,
        forecast_row_count=horizon,
        status=STATUS_VALID,
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "training_row_count": n,
                "forecast_row_count": horizon,
                "input_rows": int(len(frame)),
            }
        ),
        assumptions=assumptions,
        limitations=tuple(limitations),
    )


def _check_forecast_request(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    method: str,
    horizon: int,
    missing_target: str,
    frequency: str | None,
    limits: TemporalLimits | None,
) -> TemporalLimits:
    """Request-level checks of :func:`forecast`, in the order it has always made them."""
    if not is_option(method, {METHOD_NAIVE, METHOD_SEASONAL_NAIVE}, name="method"):
        raise ValidationError(
            f"method must be {METHOD_NAIVE!r} or {METHOD_SEASONAL_NAIVE!r}."
        )
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValidationError("horizon must be a positive integer.")
    if not is_option(missing_target, {"raise", "drop"}, name="missing_target"):
        raise ValidationError("missing_target must be 'raise' or 'drop'.")
    if frequency is not None and not is_option(frequency, PERIOD_FREQUENCIES, name="frequency"):
        raise ValidationError(
            f"frequency must be one of {sorted(PERIOD_FREQUENCIES)} or None."
        )

    _require_frame(frame)
    _require_columns(frame, [value_column, order_by])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)
    if policy.max_horizon is not None and horizon > policy.max_horizon:
        raise TrendsResourceLimitError(
            f"horizon exceeds max_horizon ({horizon} > {policy.max_horizon}).",
            limit_name="max_horizon",
            configured_limit=policy.max_horizon,
            observed_value=horizon,
        )
    return policy


def _baseline_predictions(
    values: np.ndarray,
    *,
    method: str,
    horizon: int,
    seasonal_period: int | None,
    min_cycles: int,
    policy: TemporalLimits,
) -> tuple[list[float], tuple[str, ...], list[str]]:
    """Method checks and point forecasts from the ordered training ``values``."""
    n = len(values)
    if method == METHOD_NAIVE:
        if n < 1:
            raise ValidationError("Naive forecast requires at least one training observation.")
        naive = [float(values[-1])] * horizon
        naive_assumptions: tuple[str, ...] = (
            "naive_last_observation_carried_forward",
            "train_cutoff_inclusive_no_future_rows",
        )
        return naive, naive_assumptions, []
    if seasonal_period is None:
        raise ValidationError("seasonal_naive requires seasonal_period.")
    if (
        not isinstance(seasonal_period, int)
        or isinstance(seasonal_period, bool)
        or seasonal_period < 2
    ):
        raise ValidationError("seasonal_period must be an integer >= 2.")
    if not isinstance(min_cycles, int) or min_cycles < 2:
        raise ValidationError("min_cycles must be an integer >= 2.")
    needed = seasonal_period * min_cycles
    if n < needed:
        raise ValidationError(
            f"Seasonal-naive requires at least {needed} finite training "
            f"observations (seasonal_period*{min_cycles}); got {n}."
        )
    if policy.max_window is not None and seasonal_period > policy.max_window:
        raise TrendsResourceLimitError(
            f"seasonal_period exceeds max_window "
            f"({seasonal_period} > {policy.max_window}).",
            limit_name="max_window",
            configured_limit=policy.max_window,
            observed_value=seasonal_period,
        )
    seasonal = _seasonal_naive_values(
        stamps=(),
        values=values,
        horizon=horizon,
        seasonal_period=seasonal_period,
        frequency=None,
        week_anchor="MON",
    )
    seasonal_assumptions = (
        "seasonal_naive_explicit_period",
        "seasonal_period_never_auto_inferred",
        "train_cutoff_inclusive_no_future_rows",
        "calendar_continuity_required_when_frequency_set",
    )
    return seasonal, seasonal_assumptions, ["explicit_seasonal_assumption"]


def _prefix_walk_supported(stamps: pd.Series) -> bool:
    """True when ``stamps <= stamps[i]`` selects exactly positions ``0..i``.

    That holds for a strictly increasing numeric or datetime column without
    missing values -- what :func:`_prepare_series` leaves for those dtypes.
    Any other column takes the general path, which re-slices per origin.
    """
    dtype = stamps.dtype
    numeric_or_time = (
        pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_integer_dtype(dtype)
        or pd.api.types.is_float_dtype(dtype)
    ) and not pd.api.types.is_bool_dtype(dtype)
    return bool(
        numeric_or_time
        and not stamps.isna().any()
        and stamps.is_monotonic_increasing
        and stamps.is_unique
    )


def backtest_forecast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    order_by: str,
    method: str,
    horizon: int = 1,
    seasonal_period: int | None = None,
    min_cycles: int = 2,
    frequency: str | None = None,
    week_anchor: str = "MON",
    missing_target: MissingPolicy = "raise",
    min_train: int | None = None,
    step: int = 1,
    limits: TemporalLimits | None = None,
) -> BacktestResult:
    """Walk-forward backtest using the same ``forecast`` function (no duplicated logic).

    For each origin index ``i`` (0-based in the ordered series) with sufficient
    history, train on observations ``[: i+1]`` (cutoff = stamp at ``i``) and
    evaluate horizon-1..h against actual future stamps when present.
    """
    if require_int(step, name="step") < 1:
        raise ValidationError("step must be a positive integer.")
    if min_train is not None:
        require_int(min_train, name="min_train")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValidationError("horizon must be a positive integer.")
    _require_frame(frame)
    _require_columns(frame, [value_column, order_by])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    # Horizon gate before series prep / walk-forward loop (CTO-019).
    if policy.max_horizon is not None and horizon > policy.max_horizon:
        raise TrendsResourceLimitError(
            f"horizon exceeds max_horizon ({horizon} > {policy.max_horizon}).",
            limit_name="max_horizon",
            configured_limit=policy.max_horizon,
            observed_value=horizon,
        )
    _enforce_input_limits(frame, policy)

    ordered = _prepare_series(
        frame, order_by=order_by, value_column=value_column, missing_target=missing_target
    )
    n = len(ordered)
    if method == METHOD_NAIVE:
        default_min = 1
    else:
        if seasonal_period is None:
            raise ValidationError("seasonal_naive backtest requires seasonal_period.")
        default_min = seasonal_period * min_cycles
    required = default_min if min_train is None else min_train
    if required < default_min:
        raise ValidationError(
            f"min_train must be >= method minimum ({default_min})."
        )

    input_fp = dataset_fingerprint(frame)
    rows: list[dict[str, Any]] = []
    origins = list(range(required - 1, n - 1, step))
    # Need at least one future actual for horizon evaluation start
    origins = [i for i in origins if i + 1 < n]
    if policy.max_backtest_origins is not None and len(origins) > policy.max_backtest_origins:
        raise TrendsResourceLimitError(
            f"Backtest origins exceed max_backtest_origins "
            f"({len(origins)} > {policy.max_backtest_origins}).",
            limit_name="max_backtest_origins",
            configured_limit=policy.max_backtest_origins,
            observed_value=len(origins),
        )
    projected = len(origins) * horizon
    if (
        policy.max_backtest_evaluations is not None
        and projected > policy.max_backtest_evaluations
    ):
        raise TrendsResourceLimitError(
            f"Projected backtest evaluations exceed max_backtest_evaluations "
            f"({projected} > {policy.max_backtest_evaluations}).",
            limit_name="max_backtest_evaluations",
            configured_limit=policy.max_backtest_evaluations,
            observed_value=projected,
        )

    # PERF-G5-001: every origin trains on a prefix of the same prepared series.
    # When that prefix is exactly positions 0..origin (_prefix_walk_supported),
    # values, stamps and the calendar check are computed once for the series
    # instead of once per origin. The request checks and the predictions are
    # the functions forecast() uses, called in the same order; what is gone is
    # the repeated preparation, the per-stamp calendar loop per origin, and the
    # per-origin input fingerprint backtesting never read.
    prefix_walk = _prefix_walk_supported(ordered[order_by])
    first_gap: int | None = None
    if prefix_walk and frequency is not None and origins:
        try:
            first_gap = _first_calendar_gap(
                ordered[order_by], frequency=frequency, week_anchor=week_anchor
            )
        except Exception:  # noqa: BLE001
            # A stamp the calendar cannot read: the general path raises the
            # same error at the same origin as before, so let it.
            prefix_walk = False
    all_values = ordered[value_column].to_numpy(dtype=float) if prefix_walk else None
    all_stamps = ordered[order_by].tolist() if prefix_walk else []

    # NUM-004: forecast stamps are period labels when a frequency is declared,
    # so actuals are matched by the period of each stamp (month-end, weekly and
    # intraday stamps included), not by raw equality with the label.
    match_keys = (
        _period_labels(ordered[order_by], frequency=frequency, week_anchor=week_anchor)
        if frequency is not None
        else ordered[order_by]
    )

    for origin in origins:
        check_deadline()
        cutoff = ordered.iloc[origin][order_by]
        steps: list[tuple[int, tuple[Any, Any]]]
        if all_values is not None:
            origin_policy = _check_forecast_request(
                ordered,
                value_column=value_column,
                order_by=order_by,
                method=method,
                horizon=horizon,
                missing_target=missing_target,
                frequency=frequency,
                limits=policy,
            )
            if first_gap is not None and origin >= first_gap:
                raise ValidationError(_CALENDAR_GAP_MESSAGE)
            predictions, _, _ = _baseline_predictions(
                all_values[: origin + 1],
                method=method,
                horizon=horizon,
                seasonal_period=seasonal_period,
                min_cycles=min_cycles,
                policy=origin_policy,
            )
            stamps_ahead = _future_stamps(
                last_stamp=all_stamps[origin],
                horizon=horizon,
                frequency=frequency,
                week_anchor=week_anchor,
            )
            steps = list(enumerate(zip(stamps_ahead, predictions, strict=True)))
        else:
            # Build a frame that includes future rows for actuals, but forecast()
            # will only train on <= cutoff.
            result = forecast(
                ordered,
                value_column=value_column,
                order_by=order_by,
                method=method,
                horizon=horizon,
                train_cutoff=cutoff,
                seasonal_period=seasonal_period,
                min_cycles=min_cycles,
                frequency=frequency,
                week_anchor=week_anchor,
                missing_target=missing_target,
                limits=policy,
            )
            predicted_frame = result.frame
            steps = [
                (int(step_h), (stamp, value))
                for step_h, stamp, value in zip(
                    predicted_frame.index.tolist(),
                    predicted_frame["forecast_timestamp"].tolist(),
                    predicted_frame["forecast_value"].tolist(),
                    strict=True,
                )
            ]
        for step_h, (ts, predicted) in steps:
            pred = float(predicted)
            actual_rows = ordered.loc[(match_keys == ts).to_numpy(dtype=bool), value_column]
            if len(actual_rows) > 1:
                raise ValidationError(
                    f"{len(actual_rows)} rows of {order_by!r} fall in forecast period {ts!r}; "
                    "aggregate to one row per period before backtesting."
                )
            if len(actual_rows) == 0:
                actual = np.nan
                skipped = "missing_actual"
            else:
                actual = float(actual_rows.iloc[0])
                skipped = None
            rows.append(
                {
                    "origin_timestamp": cutoff,
                    "forecast_timestamp": ts,
                    "horizon_step": int(step_h) + 1,
                    "predicted": pred,
                    "actual": actual,
                    "method": method,
                    "skip_reason": skipped,
                    "kind": "backtest_prediction",
                }
            )

    out = pd.DataFrame(rows)
    actuals = out["actual"].tolist() if len(out) else []
    preds = out["predicted"].tolist() if len(out) else []
    valid_mask = [
        np.isfinite(a) and np.isfinite(p) for a, p in zip(actuals, preds, strict=False)
    ]
    valid_count = int(sum(valid_mask))
    warnings: list[str] = []
    limitations = [
        "oos_metrics_only",
        "no_automatic_model_selection",
        "no_prediction_intervals",
    ]
    mae = rmse = mape = None
    mape_status = STATUS_UNDEFINED
    if valid_count == 0:
        warnings.append("insufficient_valid_evaluation_points")
        limitations.append("metrics_undefined_insufficient_evaluation")
    else:
        va = [a for a, ok in zip(actuals, valid_mask, strict=False) if ok]
        vp = [p for p, ok in zip(preds, valid_mask, strict=False) if ok]
        mae = mean_absolute_error(va, vp)
        rmse = root_mean_squared_error(va, vp)
        mape, mape_status, excluded = mean_absolute_percentage_error(va, vp)
        if mape_status != STATUS_VALID:
            warnings.append(f"mape_undefined_zero_or_missing_actuals:{excluded}")

    params = MappingProxyType(
        {
            "value_column": value_column,
            "order_by": order_by,
            "method": method,
            "horizon": horizon,
            "seasonal_period": seasonal_period,
            "min_cycles": min_cycles,
            "frequency": frequency,
            "min_train": required,
            "step": step,
            "origin_count": len(origins),
        }
    )
    return BacktestResult(
        frame=out,
        operation_id=BACKTEST_FORECAST,
        method=method,
        parameters=params,
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out if len(out) else pd.DataFrame({"_": []})),
        valid_evaluation_count=valid_count,
        mae=mae,
        rmse=rmse,
        mape=mape,
        mape_status=mape_status,
        warnings=tuple(dict.fromkeys(warnings)),
        metrics=MappingProxyType(
            {
                "origin_count": len(origins),
                "prediction_rows": int(len(out)),
                "valid_evaluation_count": valid_count,
                "mae": mae,
                "rmse": rmse,
                "mape": mape,
            }
        ),
        assumptions=(
            "reuses_forecast_function",
            "origin_cutoff_inclusive_history_only",
            "identical_methods_comparable_on_shared_origins",
        ),
        limitations=tuple(limitations),
    )


def _training_slice(
    frame: pd.DataFrame,
    *,
    order_by: str,
    value_column: str,
    train_cutoff: Any,
    missing_target: MissingPolicy,
) -> pd.DataFrame:
    ordered = _prepare_series(
        frame, order_by=order_by, value_column=value_column, missing_target=missing_target
    )
    # Inclusive cutoff, compared in the order column's own type (NEW-CAP-002).
    series = ordered[order_by]
    cutoff = _coerce_cutoff(series, train_cutoff, order_by=order_by)
    mask = (series <= cutoff).fillna(False).astype(bool)
    train = ordered.loc[mask].copy()
    if train.empty:
        raise ValidationError(
            "No training rows remain at or before train_cutoff."
        )
    # Leakage guard (unconditional): no retained stamp may sort after the cutoff.
    if bool((train[order_by] > cutoff).any()):
        raise ValidationError("Internal leakage: training slice contains post-cutoff rows.")
    return train.reset_index(drop=True)


def _prepare_series(
    frame: pd.DataFrame,
    *,
    order_by: str,
    value_column: str,
    missing_target: MissingPolicy,
) -> pd.DataFrame:
    work = frame[[order_by, value_column]].copy()
    if work[order_by].duplicated().any():
        raise ValidationError(
            f"Duplicate timestamps in {order_by!r} are not supported for forecasting."
        )
    work = work.sort_values(order_by, kind="mergesort").reset_index(drop=True)
    missing = work[value_column].isna() | ~np.isfinite(
        pd.to_numeric(work[value_column], errors="coerce")
    )
    if missing.any():
        if missing_target == "raise":
            raise ValidationError(
                f"Target {value_column!r} contains {int(missing.sum())} missing/non-finite "
                "value(s). Use missing_target='drop' to exclude them (never zero-filled)."
            )
        work = work.loc[~missing].reset_index(drop=True)
    work[value_column] = pd.to_numeric(work[value_column], errors="raise")
    return work


def _seasonal_naive_values(
    *,
    stamps: Sequence[Any],
    values: np.ndarray,
    horizon: int,
    seasonal_period: int,
    frequency: str | None,
    week_anchor: str,
) -> list[float]:
    """Seasonal-naive predictions with wrap-around within the last cycle.

    When ``frequency`` is set, the caller must have asserted calendar continuity
    so positional lag preserves seasonal phase (no silent gap compression).
    """
    del stamps, frequency, week_anchor  # continuity enforced by caller when calendar
    n = len(values)
    return [
        float(values[n - seasonal_period + ((h - 1) % seasonal_period)])
        for h in range(1, horizon + 1)
    ]


_CALENDAR_GAP_MESSAGE = (
    "Training history has calendar gaps under the declared frequency. "
    "Refusing to compress seasonal phase by dropping missing periods."
)


def _first_calendar_gap(
    stamps: pd.Series | Sequence[Any],
    *,
    frequency: str,
    week_anchor: str,
) -> int | None:
    """Index of the first stamp whose period does not follow the previous one.

    The period of a stamp is ``pd.Period(str(stamp), freq)``. For a tz-naive
    datetime column without missing values that equals the column's
    ``dt.to_period(freq)``, computed in one vectorised pass (the equivalence is
    a unit test). Every other input uses the per-stamp form.
    """
    if len(stamps) < 2:
        return None
    freq = PeriodSpec(frequency=frequency, week_anchor=week_anchor).pandas_freq()
    series = stamps if isinstance(stamps, pd.Series) else None
    if (
        series is not None
        and isinstance(series.dtype, np.dtype)
        and series.dtype.kind == "M"
        and not series.isna().any()
    ):
        ordinals = np.asarray(series.dt.to_period(freq).array.asi8)
        breaks = np.flatnonzero(np.diff(ordinals) != 1)
        return None if len(breaks) == 0 else int(breaks[0]) + 1
    values = series.tolist() if series is not None else list(stamps)
    periods = [pd.Period(str(stamp), freq=freq) for stamp in values]
    for index in range(1, len(periods)):
        if periods[index] != periods[index - 1] + 1:
            return index
    return None


def _period_labels(
    stamps: pd.Series,
    *,
    frequency: str,
    week_anchor: str,
) -> pd.Series:
    """``str(pd.Period(str(stamp), freq))`` per stamp: the label ``_future_stamps`` emits."""
    freq = PeriodSpec(frequency=frequency, week_anchor=week_anchor).pandas_freq()
    if (
        isinstance(stamps.dtype, np.dtype)
        and stamps.dtype.kind == "M"
        and not stamps.isna().any()
    ):
        return stamps.dt.to_period(freq).astype(str).reset_index(drop=True).set_axis(stamps.index)
    labels = [
        None if _is_missing_stamp(stamp) else str(pd.Period(str(stamp), freq=freq))
        for stamp in stamps.tolist()
    ]
    return pd.Series(labels, index=stamps.index, dtype=object)


def _is_missing_stamp(stamp: Any) -> bool:
    try:
        return bool(pd.isna(stamp))
    except (TypeError, ValueError):
        return False


def _assert_calendar_continuity(
    stamps: pd.Series | Sequence[Any],
    *,
    frequency: str,
    week_anchor: str,
) -> None:
    """Refuse training histories with calendar gaps when frequency is declared."""
    if _first_calendar_gap(stamps, frequency=frequency, week_anchor=week_anchor) is not None:
        raise ValidationError(_CALENDAR_GAP_MESSAGE)


def _future_stamps(
    *,
    last_stamp: Any,
    horizon: int,
    frequency: str | None,
    week_anchor: str,
) -> list[Any]:
    if frequency is not None:
        spec = PeriodSpec(frequency=frequency, week_anchor=week_anchor)
        period = pd.Period(str(last_stamp), freq=spec.pandas_freq())
        return [str(period + h) for h in range(1, horizon + 1)]
    if isinstance(last_stamp, (pd.Timestamp, np.datetime64)):
        # Observation-step without calendar frequency: refuse ambiguous datetime steps
        raise ValidationError(
            "Datetime order_by requires an explicit calendar frequency for forecast timestamps."
        )
    if isinstance(last_stamp, (int, np.integer)):
        base = int(last_stamp)
        return [base + h for h in range(1, horizon + 1)]
    # Period-like / string labels without frequency — require frequency
    raise ValidationError(
        "Non-integer order_by requires frequency= (PeriodSpec) to generate forecast timestamps."
    )


def _paired_finite(
    actual: Sequence[float], predicted: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(list(actual), dtype=float)
    p = np.asarray(list(predicted), dtype=float)
    if a.shape != p.shape:
        raise ValidationError("actual and predicted must have the same length.")
    mask = np.isfinite(a) & np.isfinite(p)
    return a[mask], p[mask]


def _refuse_cutoff(train_cutoff: Any, order_by: str, why: str) -> ValidationError:
    return ValidationError(
        f"train_cutoff {train_cutoff!r} cannot be compared with order_by {order_by!r}: "
        f"{why}. Pass a cutoff of the column's own type (no string fallback)."
    )


def _coerce_cutoff(series: pd.Series, train_cutoff: Any, *, order_by: str) -> Any:
    """Return ``train_cutoff`` in the type of ``series`` or raise ``ValidationError``.

    - numeric column: a real number (not bool, not text, not NaN);
    - datetime column: anything ``pd.Timestamp`` parses, with the same
      tz-awareness as the column (tz-aware values are compared as instants;
      a tz-naive cutoff on tz-aware stamps, or the reverse, is ambiguous);
    - period column: a ``pd.Period`` (or label) of the column's frequency;
    - text labels: a ``str`` (compared lexicographically, the same order the
      series is sorted in).
    Anything else is refused; there is no lexicographic fallback.
    """
    if train_cutoff is None or isinstance(train_cutoff, (bytes, bytearray)):
        raise _refuse_cutoff(train_cutoff, order_by, "missing or binary value")
    try:
        missing = bool(pd.isna(train_cutoff))
    except (TypeError, ValueError):
        missing = False  # array-like: refused by the type checks below
    # Raised outside the ``try``: ValidationError is a ValueError (R3-B), so
    # raising it inside would be swallowed by the handler above.
    if missing:
        raise _refuse_cutoff(train_cutoff, order_by, "missing value")
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise _refuse_cutoff(train_cutoff, order_by, "boolean order column")
    if pd.api.types.is_numeric_dtype(dtype):
        if isinstance(train_cutoff, (bool, np.bool_)) or not isinstance(
            train_cutoff, (int, float, np.integer, np.floating)
        ):
            raise _refuse_cutoff(train_cutoff, order_by, "numeric order column needs a number")
        return train_cutoff
    if pd.api.types.is_datetime64_any_dtype(dtype):
        if isinstance(train_cutoff, (bool, np.bool_, int, float, np.integer, np.floating)):
            raise _refuse_cutoff(train_cutoff, order_by, "datetime order column needs a timestamp")
        try:
            stamp = pd.Timestamp(train_cutoff)
        except (TypeError, ValueError) as exc:
            raise _refuse_cutoff(train_cutoff, order_by, "not a timestamp") from exc
        if pd.isna(stamp):
            raise _refuse_cutoff(train_cutoff, order_by, "missing value")
        column_tz = getattr(dtype, "tz", None)
        if (column_tz is None) != (stamp.tz is None):
            raise _refuse_cutoff(
                train_cutoff,
                order_by,
                "tz-aware and tz-naive timestamps are ambiguous to compare",
            )
        return stamp
    if isinstance(dtype, pd.PeriodDtype):
        try:
            return pd.Period(train_cutoff, freq=cast(Any, dtype.freq))
        except (TypeError, ValueError) as exc:
            raise _refuse_cutoff(train_cutoff, order_by, "not a period of the column") from exc
    non_null = series.dropna()
    if len(non_null) and pd.api.types.infer_dtype(non_null, skipna=True) == "string":
        if not isinstance(train_cutoff, str):
            raise _refuse_cutoff(train_cutoff, order_by, "text order column needs a str label")
        return train_cutoff
    try:
        _ = series <= train_cutoff
    except TypeError as exc:
        raise _refuse_cutoff(train_cutoff, order_by, "values are not comparable") from exc
    return train_cutoff


def _jsonable(value: Any) -> Any:
    """Convert numpy / Timestamp scalars to plain Python; leave others.

    Deliberately not the same helper as ``transform.types._jsonable`` or
    ``trends.segment_compare._jsonable`` (ARCH-005, R4-C): it is not recursive
    and touches only the scalar kinds a forecast row holds. Non-finite floats
    pass through unchanged.
    """
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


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
