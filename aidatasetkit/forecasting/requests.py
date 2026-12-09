"""Request checks shared by :func:`fit_forecast` and :func:`rolling_backtest`.

Every refusal names what is wrong and the fix, and is raised before any model
is fitted.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import ForecastingError
from aidatasetkit.forecasting.specs import ARIMA, ETS, MIN_SEASONS, ModelSpec, minimum_history

__all__ = ["WINDOWS", "check_history", "check_request", "check_whole_number"]

#: Training windows of a rolling-origin backtest. There is deliberately no
#: shuffled or random option: on a time series it would train on the future.
WINDOWS: tuple[str, ...] = ("expanding", "sliding")


def check_whole_number(value: Any, name: str, minimum: int) -> int:
    """``value`` as an int if it is a whole number ``>= minimum``, else refuse."""
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ForecastingError(f"{name} must be a whole number >= {minimum}, got {value!r}.")
    return int(value)


def check_request(
    model: Any, *, horizon: Any, interval: Any, seasonal_period: Any
) -> tuple[ModelSpec, int, float, int | None]:
    """Check the model, horizon, interval level and seasonal period."""
    if not isinstance(model, (ETS, ARIMA)):
        raise ForecastingError(
            "model must be aidatasetkit.forecasting.ETS(...) or ARIMA(...), "
            f"got {type(model).__name__}."
        )
    steps = check_whole_number(horizon, "horizon", 1)
    if (
        not isinstance(interval, (int, float, np.floating))
        or isinstance(interval, bool)
        or not 0.0 < float(interval) < 1.0
    ):
        raise ForecastingError(
            f"interval is the prediction-interval level, between 0 and 1 (for example 0.9); "
            f"got {interval!r}."
        )
    period = None
    if seasonal_period is not None:
        period = check_whole_number(seasonal_period, "seasonal_period", 2)
    if model.is_seasonal and period is None:
        raise ForecastingError(
            f"{model.label} is seasonal and needs seasonal_period= (for example 12 for "
            "monthly data with a yearly pattern). The period is never guessed."
        )
    return model, steps, float(interval), period


def check_history(
    model: ModelSpec, values: np.ndarray, seasonal_period: int | None, *, available: int,
    role: str,
) -> int:
    """Refuse a training window too short for ``model``; return the minimum it needs.

    ``available`` is how many observations the window holds; ``role`` says what
    it is, for the message.
    """
    needed = minimum_history(model, seasonal_period)
    if model.is_seasonal and seasonal_period is not None:
        seasons = available / seasonal_period
        if available < MIN_SEASONS * seasonal_period:
            raise ForecastingError(
                f"{role} holds {available} observations, {seasons:.1f} seasons of period "
                f"{seasonal_period}: fewer than {MIN_SEASONS} full seasons of history, so the "
                f"seasonal model {model.label} is refused (its seasonal pattern could not be "
                "estimated reliably). Use a non-seasonal model or collect more history."
            )
    if available < needed:
        raise ForecastingError(
            f"{role} holds {available} observations; {model.label} needs at least {needed} "
            "(a stated guard: too few to separate level, trend, season and noise)."
        )
    if model.multiplicative and bool((values <= 0).any()):
        raise ForecastingError(
            f"{model.label} has a multiplicative component and needs strictly positive "
            "values; the series has zeros or negatives. Use additive components."
        )
    return needed
