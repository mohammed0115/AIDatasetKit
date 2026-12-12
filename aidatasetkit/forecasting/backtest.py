"""Rolling-origin backtest with a leakage guarantee and baselines always scored (FOR-03/05).

At each origin the model is fitted on the observations strictly before it and
scored on the ``horizon`` observations from it. Origins advance by ``step``;
the training window either grows (``"expanding"``) or keeps the length
``min_train_size`` (``"sliding"``). Only origins with a full horizon of
actual values are used.

Leakage guarantee: the training values are sliced once per origin as
``values[start:position]`` -- a copy that ends before the origin -- and that
copy is the only data handed to the model and to the baselines
(:mod:`aidatasetkit.forecasting.models`). A test wraps those functions and
checks, for every origin, that no observation at or after it was passed.

The naive and seasonal-naive baselines (Gen I ``trends.forecast``) are scored
on exactly the same origins and points. The model is called better than a
baseline only when the percentile bootstrap interval (SciPy, via
``statistics.bootstrap_mean_interval``) of the mean per-origin difference in
scaled error lies wholly above zero.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ForecastingError, InternalError
import aidatasetkit.forecasting.models as _models
from aidatasetkit.forecasting._guidance import backtest_guidance
from aidatasetkit.forecasting.metrics import metrics_from_points, naive_scale
from aidatasetkit.forecasting.requests import (
    WINDOWS,
    check_history,
    check_request,
    check_whole_number,
)
from aidatasetkit.forecasting.series import PreparedSeries, prepare_series
from aidatasetkit.forecasting.specs import MIN_SEASONS, ModelSpec, minimum_history
from aidatasetkit.forecasting.types import BacktestOrigin, BacktestReport, BaselineGap, finite
from aidatasetkit.statistics.bootstrap import bootstrap_mean_interval

__all__ = [
    "COMPARISON_LEVEL",
    "COMPARISON_RESAMPLES",
    "DEFAULT_MAX_ORIGINS",
    "MIN_ORIGINS_FOR_INTERVAL",
    "plan_origins",
    "rolling_backtest",
    "run_backtest",
]

#: Guard on the number of origins (each one fits the model): raise ``step`` or ``max_origins``.
DEFAULT_MAX_ORIGINS = 200

#: Fewer origins than this and no interval is drawn for the baseline gap (rule of thumb).
MIN_ORIGINS_FOR_INTERVAL = 5

#: Confidence level and resamples of the gap interval.
COMPARISON_LEVEL = 0.95
COMPARISON_RESAMPLES = 2000


@dataclass(frozen=True, slots=True)
class _Settings:
    model: ModelSpec
    horizon: int
    step: int
    window: str
    min_train_size: int
    seasonal_period: int | None
    interval: float
    max_origins: int
    random_state: int


def plan_origins(
    length: int, *, horizon: int, step: int, min_train_size: int, window: str
) -> list[tuple[int, int]]:
    """``(train_start, position)`` of every origin, oldest first.

    ``position`` is the index of the first forecast observation; training is
    ``[train_start, position)``. Only origins with ``horizon`` actual values
    after them are planned.
    """
    positions = range(min_train_size, length - horizon + 1, step)
    if window == "expanding":
        return [(0, position) for position in positions]
    return [(position - min_train_size, position) for position in positions]


def rolling_backtest(
    frame: pd.DataFrame,
    *,
    value_column: Hashable,
    time_column: Hashable,
    model: Any,
    horizon: int = 1,
    step: int = 1,
    min_train_size: int | None = None,
    window: str = "expanding",
    seasonal_period: int | None = None,
    frequency: str | None = None,
    week_anchor: str = "MON",
    interval: float = 0.9,
    max_origins: int = DEFAULT_MAX_ORIGINS,
    random_state: int = 0,
) -> BacktestReport:
    """Rolling-origin backtest of ``model`` against the naive baselines (G2-FOR-03/05).

    Args:
        frame: One row per period, sorted by ``time_column``.
        value_column: The series to forecast.
        time_column: Datetime, integer, or (with ``frequency=``) period labels.
        model: :class:`~aidatasetkit.forecasting.ETS` or :class:`~aidatasetkit.forecasting.ARIMA`.
        horizon: Steps forecast at each origin.
        step: Observations between successive origins.
        min_train_size: Training observations at the first origin (window
            length when sliding). Default: what the model needs, and at least
            two seasons so the seasonal-naive baseline is available.
        window: ``"expanding"`` or ``"sliding"``.
        seasonal_period: Period of the seasonal model, the seasonal-naive
            baseline and the MASE scale. Never inferred.
        frequency: ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or
            ``"year"`` to read the time column as calendar periods; ``"hour"`` or
            ``"minute"`` for a sub-daily series of timestamps one hour (one minute)
            apart, usual seasonal periods 24 and 168 (60), and a length limit of
            ``SUB_DAILY_MAX_OBSERVATIONS`` instead of ``MAX_OBSERVATIONS`` (W13, D-154).
        week_anchor: Last day of a week when ``frequency="week"``.
        interval: Prediction-interval level, for example ``0.9``.
        max_origins: Guard on the number of fits.
        random_state: Seed of simulated ETS intervals and of the gap interval.

    Raises:
        ForecastingError: The series or a setting is refused (see
            :func:`~aidatasetkit.forecasting.series.prepare_series`), or the
            model fails to fit at an origin.
        MissingDependencyError: statsmodels is not installed.
    """
    series = prepare_series(frame, value_column=value_column, time_column=time_column,
                            frequency=frequency, week_anchor=week_anchor)
    return run_backtest(series, model, horizon=horizon, step=step,
                        min_train_size=min_train_size, window=window,
                        seasonal_period=seasonal_period, interval=interval,
                        max_origins=max_origins, random_state=random_state)


def run_backtest(
    series: PreparedSeries,
    model: Any,
    *,
    horizon: int,
    step: int,
    min_train_size: int | None,
    window: str,
    seasonal_period: int | None,
    interval: float,
    max_origins: int,
    random_state: int,
) -> BacktestReport:
    """:func:`rolling_backtest` on an already prepared series."""
    settings = _settings(series, model, horizon=horizon, step=step,
                         min_train_size=min_train_size, window=window,
                         seasonal_period=seasonal_period, interval=interval,
                         max_origins=max_origins, random_state=random_state)
    plan = plan_origins(len(series), horizon=settings.horizon, step=settings.step,
                        min_train_size=settings.min_train_size, window=settings.window)
    if not plan:
        raise ForecastingError(
            f"No origin fits: {len(series)} observations leave no room for "
            f"{settings.min_train_size} training and {settings.horizon} test observations. "
            "Lower horizon or min_train_size, or collect more history."
        )
    if len(plan) > settings.max_origins:
        raise ForecastingError(
            f"The backtest would fit the model at {len(plan)} origins, more than "
            f"max_origins={settings.max_origins}. Raise step= (or max_origins=)."
        )
    baselines = _available_baselines(settings)
    runs = [_run_origin(series, settings, start, position, baselines) for start, position in plan]
    return _report(series, settings, runs, baselines)


def _settings(series: PreparedSeries, model: Any, **options: Any) -> _Settings:
    spec, horizon, interval, period = check_request(
        model, horizon=options["horizon"], interval=options["interval"],
        seasonal_period=options["seasonal_period"],
    )
    step = check_whole_number(options["step"], "step", 1)
    max_origins = check_whole_number(options["max_origins"], "max_origins", 1)
    random_state = check_whole_number(options["random_state"], "random_state", 0)
    window = options["window"]
    if window not in WINDOWS:
        raise ForecastingError(
            f"window must be 'expanding' or 'sliding', got {window!r}. A shuffled or "
            "random split is never offered for a time series: it trains on the future."
        )
    requested = options["min_train_size"]
    if requested is None:
        seasons = MIN_SEASONS * period if period is not None else 0
        min_train = max(minimum_history(spec, period), seasons)
    else:
        min_train = check_whole_number(requested, "min_train_size", 1)
    check_history(spec, series.values, period, available=min_train,
                  role=f"The first training window (min_train_size={min_train})")
    return _Settings(spec, horizon, step, window, min_train, period, interval,
                     max_origins, random_state)


def _available_baselines(settings: _Settings) -> dict[str, str | None]:
    """Each baseline -> ``None`` if it can be scored, else the reason it cannot."""
    period = settings.seasonal_period
    reason: str | None = None
    if period is None:
        reason = "no seasonal_period given"
    elif settings.min_train_size < MIN_SEASONS * period:
        reason = (
            f"the training windows ({settings.min_train_size} observations) hold fewer "
            f"than {MIN_SEASONS} seasons of period {period}"
        )
    return {"naive": None, "seasonal_naive": reason}


@dataclass(frozen=True, slots=True)
class _OriginRun:
    start: int
    position: int
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]
    output: _models.ModelOutput
    scale: float | None


def _run_origin(
    series: PreparedSeries,
    settings: _Settings,
    start: int,
    position: int,
    baselines: dict[str, str | None],
) -> _OriginRun:
    training = series.values[start:position].copy()
    if training.shape[0] != position - start:
        raise InternalError("A training window does not end at its origin.")
    period = settings.seasonal_period
    try:
        output = _models.fit_predict(
            settings.model, training, horizon=settings.horizon, seasonal_period=period,
            interval=settings.interval, random_state=settings.random_state,
        )
    except ForecastingError as error:
        raise ForecastingError(
            f"At the origin after {series.stamps[position - 1]!r} ({position - start} "
            f"training observations): {error}"
        ) from error
    forecasts = {"model": output.mean}
    for name, reason in baselines.items():
        if reason is None:
            forecasts[name] = _models.baseline_predict(
                name, training, horizon=settings.horizon,
                seasonal_period=period if name == "seasonal_naive" else None,
            )
    actual = series.values[position:position + settings.horizon].copy()
    return _OriginRun(start, position, actual, forecasts, output,
                      naive_scale(training, period or 1))


def _report(
    series: PreparedSeries,
    settings: _Settings,
    runs: list[_OriginRun],
    baselines: dict[str, str | None],
) -> BacktestReport:
    scaled_ok = all(run.scale is not None for run in runs)
    loss = "mase" if scaled_ok else "mae"
    methods = ["model", *(name for name, reason in baselines.items() if reason is None)]
    origins = tuple(_origin(series, run, methods, scaled_ok) for run in runs)
    metrics = {name: _method_metrics(runs, name, settings, scaled_ok) for name in methods}
    comparisons = tuple(
        _compare(name, reason, origins, metrics, loss, settings.random_state)
        for name, reason in baselines.items()
    )
    compared = [gap for gap in comparisons if gap.status == "compared"]
    beats = bool(compared) and all(gap.verdict == "better" for gap in compared)
    counter: Counter[str] = Counter()
    for run in runs:
        counter.update(run.output.fit_warnings)
    fit_warnings = tuple(counter.items())
    non_converged = sum(1 for run in runs if run.output.converged is False)
    guidance = backtest_guidance(
        model=settings.model, series=series, horizon=settings.horizon, step=settings.step,
        window=settings.window, seasonal_period=settings.seasonal_period,
        origins=len(origins), metrics=metrics, comparisons=comparisons, beats=beats,
        fit_warnings=fit_warnings, non_converged=non_converged,
        interval_method=runs[0].output.interval_method,
    )
    return BacktestReport(
        model=settings.model, horizon=settings.horizon, step=settings.step,
        window=settings.window, min_train_size=settings.min_train_size,
        seasonal_period=settings.seasonal_period, frequency=series.frequency,
        interval=settings.interval, origins=origins, metrics=metrics,
        comparisons=comparisons, beats_baselines=beats, fit_warnings=fit_warnings,
        non_converged_origins=non_converged, guidance=guidance,
        predictions=_predictions(series, runs, methods),
    )


def _origin(
    series: PreparedSeries, run: _OriginRun, methods: list[str], scaled_ok: bool
) -> BacktestOrigin:
    losses: dict[str, float | None] = {}
    for name in methods:
        errors = np.abs(run.actual - run.forecasts[name])
        value = float(np.mean(errors))
        losses[name] = value / run.scale if scaled_ok and run.scale else value
    return BacktestOrigin(
        position=run.position,
        train_start=run.start,
        train_size=run.position - run.start,
        last_training_stamp=series.stamps[run.position - 1],
        first_forecast_stamp=series.stamps[run.position],
        losses=losses,
        converged=run.output.converged,
        fit_warnings=run.output.fit_warnings,
    )


def _method_metrics(
    runs: list[_OriginRun], name: str, settings: _Settings, scaled_ok: bool
) -> Any:
    actual = np.concatenate([run.actual for run in runs])
    predicted = np.concatenate([run.forecasts[name] for run in runs])
    scaled = (
        np.concatenate([np.abs(run.actual - run.forecasts[name]) / run.scale for run in runs
                        if run.scale is not None])
        if scaled_ok else None
    )
    m = settings.seasonal_period or 1
    kind = "naive" if m == 1 else f"seasonal-naive (period {m})"
    label = (
        f"mean absolute in-sample {kind} error of each origin's training window"
        if scaled_ok
        else f"undefined: some training window has no non-zero in-sample {kind} error"
    )
    bounds: dict[str, Any] = {}
    if name == "model":
        bounds = {
            "lower": np.concatenate([run.output.lower for run in runs]),
            "upper": np.concatenate([run.output.upper for run in runs]),
            "interval": settings.interval,
        }
    return metrics_from_points(actual, predicted, scaled=scaled, mase_scale=label, **bounds)


def _compare(
    baseline: str,
    reason: str | None,
    origins: tuple[BacktestOrigin, ...],
    metrics: dict[str, Any],
    loss: str,
    random_state: int,
) -> BaselineGap:
    if reason is not None:
        return BaselineGap(baseline, "unavailable", reason, loss, None, None, None, None,
                           None, "unavailable")
    score = (lambda m: m.mase) if loss == "mase" else (lambda m: m.mae)
    model_score, baseline_score = score(metrics["model"]), score(metrics[baseline])
    gap = None if model_score is None or baseline_score is None else baseline_score - model_score
    relative = None if gap is None or not baseline_score else gap / baseline_score
    diffs = np.asarray([o.losses[baseline] - o.losses["model"] for o in origins])  # type: ignore[operator]
    if len(diffs) < MIN_ORIGINS_FOR_INTERVAL:
        return BaselineGap(baseline, "compared", None, loss, model_score, baseline_score,
                           finite(gap), finite(relative), None, "too few origins")
    interval = bootstrap_mean_interval(diffs, confidence_level=COMPARISON_LEVEL,
                                       n_resamples=COMPARISON_RESAMPLES,
                                       random_state=random_state)
    if interval.low > 0.0:
        verdict = "better"
    elif interval.high < 0.0:
        verdict = "worse"
    else:
        verdict = "not distinguishable"
    return BaselineGap(baseline, "compared", None, loss, model_score, baseline_score,
                       finite(gap), finite(relative), interval, verdict)


def _predictions(
    series: PreparedSeries, runs: list[_OriginRun], methods: list[str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        for offset, actual in enumerate(run.actual):
            row: dict[str, Any] = {
                "origin": series.stamps[run.position - 1],
                "stamp": series.stamps[run.position + offset],
                "step": offset + 1,
                "actual": float(actual),
                "lower": float(run.output.lower[offset]),
                "upper": float(run.output.upper[offset]),
            }
            for name in methods:
                row[name] = float(run.forecasts[name][offset])
            rows.append(row)
    return pd.DataFrame(rows)
