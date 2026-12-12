"""Fit a model on the whole series and forecast, with baselines and an evaluation (FOR-01/02/05)."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import ForecastingError
import aidatasetkit.forecasting.models as _models
from aidatasetkit.forecasting._guidance import forecast_guidance
from aidatasetkit.forecasting.backtest import run_backtest
from aidatasetkit.forecasting.requests import check_history, check_request, check_whole_number
from aidatasetkit.forecasting.series import PreparedSeries, prepare_series
from aidatasetkit.forecasting.specs import MIN_SEASONS, ModelSpec, minimum_history
from aidatasetkit.forecasting.types import BacktestReport, ModelForecast

__all__ = ["DEFAULT_EVALUATION_ORIGINS", "fit_forecast"]

#: Most recent origins backtested by default to compare the model with the baselines.
DEFAULT_EVALUATION_ORIGINS = 12


def fit_forecast(
    frame: pd.DataFrame,
    *,
    value_column: Hashable,
    time_column: Hashable,
    model: Any,
    horizon: int,
    seasonal_period: int | None = None,
    frequency: str | None = None,
    week_anchor: str = "MON",
    interval: float = 0.9,
    evaluate: bool = True,
    evaluation_origins: int = DEFAULT_EVALUATION_ORIGINS,
    random_state: int = 0,
) -> ModelForecast:
    """Forecast ``horizon`` steps with ETS or ARIMA, intervals and baselines (G2-FOR-01/02/05).

    The model is fitted by statsmodels on every observation. The naive and
    seasonal-naive forecasts (Gen I ``trends.forecast``) are added beside it.
    With ``evaluate=True`` (default) the same model is backtested over the
    ``evaluation_origins`` most recent origins with the same horizon (an
    expanding window), so the result says whether it beats the baselines
    beyond noise; when the history is too short for that, the result says so.

    Args:
        frame: One row per period, sorted by ``time_column``.
        value_column: The series to forecast.
        time_column: Datetime, integer, or (with ``frequency=``) period labels.
        model: :class:`~aidatasetkit.forecasting.ETS` or :class:`~aidatasetkit.forecasting.ARIMA`.
        horizon: Steps to forecast.
        seasonal_period: Period of a seasonal model, the seasonal-naive
            baseline and the MASE scale. Never inferred.
        frequency: ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or
            ``"year"`` to read the time column as calendar periods; ``"hour"`` or
            ``"minute"`` for a sub-daily series of timestamps one hour (one minute)
            apart, usual seasonal periods 24 and 168 (60), and a length limit of
            ``SUB_DAILY_MAX_OBSERVATIONS`` instead of ``MAX_OBSERVATIONS`` (W13, D-154).
        week_anchor: Last day of a week when ``frequency="week"``.
        interval: Prediction-interval level, for example ``0.9``.
        evaluate: Backtest against the baselines.
        evaluation_origins: How many of the most recent origins to backtest.
        random_state: Seed of simulated ETS intervals and the gap interval.

    Raises:
        ForecastingError: The series or a setting is refused, including a
            seasonal model with fewer than two full seasons of history.
        MissingDependencyError: statsmodels is not installed.
    """
    series = prepare_series(frame, value_column=value_column, time_column=time_column,
                            frequency=frequency, week_anchor=week_anchor)
    spec, steps, level, period = check_request(model, horizon=horizon, interval=interval,
                                               seasonal_period=seasonal_period)
    if not isinstance(evaluate, bool):
        raise ForecastingError("evaluate must be True or False.")
    origins = check_whole_number(evaluation_origins, "evaluation_origins", 1)
    seed = check_whole_number(random_state, "random_state", 0)
    check_history(spec, series.values, period, available=len(series), role="The series")
    output = _models.fit_predict(spec, series.values.copy(), horizon=steps,
                                 seasonal_period=period, interval=level, random_state=seed)
    table = _forecast_table(series, output, steps, period)
    evaluation, note = (
        _evaluate(series, spec, steps, period, level, origins, seed)
        if evaluate else (None, "evaluate=False was passed.")
    )
    stamps = table["stamp"].tolist()
    guidance = forecast_guidance(
        model=spec, series=series, horizon=steps, interval=level, seasonal_period=period,
        first_stamp=stamps[0], last_stamp=stamps[-1], converged=output.converged,
        fit_warnings=output.fit_warnings, evaluation=evaluation, evaluation_note=note,
    )
    return ModelForecast(
        model=spec, horizon=steps, interval=level, seasonal_period=period,
        frequency=series.frequency, train_size=len(series), last_stamp=series.stamps[-1],
        interval_method=output.interval_method, parameters=output.parameters,
        converged=output.converged, fit_warnings=output.fit_warnings,
        evaluation=evaluation, evaluation_note=note, guidance=guidance, forecast=table,
    )


def _forecast_table(
    series: PreparedSeries, output: _models.ModelOutput, horizon: int, period: int | None
) -> pd.DataFrame:
    columns: dict[str, Any] = {
        "stamp": series.stamps_after_end(horizon),
        "forecast": output.mean,
        "lower": output.lower,
        "upper": output.upper,
        "naive": _models.baseline_predict("naive", series.values.copy(), horizon=horizon),
    }
    if period is not None and len(series) >= MIN_SEASONS * period:
        columns["seasonal_naive"] = _models.baseline_predict(
            "seasonal_naive", series.values.copy(), horizon=horizon, seasonal_period=period
        )
    return pd.DataFrame(columns)


def _evaluate(
    series: PreparedSeries,
    spec: ModelSpec,
    horizon: int,
    period: int | None,
    interval: float,
    origins: int,
    seed: int,
) -> tuple[BacktestReport | None, str | None]:
    needed = max(minimum_history(spec, period), MIN_SEASONS * period if period else 0)
    first = len(series) - horizon - origins + 1
    min_train = max(needed, first)
    if len(series) - horizon < needed:
        return None, (
            f"{len(series)} observations leave fewer than {needed} for training once "
            f"{horizon} are held out, so the model cannot be backtested against the baselines."
        )
    report = run_backtest(series, spec, horizon=horizon, step=1, min_train_size=min_train,
                          window="expanding", seasonal_period=period, interval=interval,
                          max_origins=origins, random_state=seed)
    return report, None
