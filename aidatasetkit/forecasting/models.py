"""Fit one model on one training window and forecast ``horizon`` steps ahead.

The single place where a model sees data. Both :func:`fit_predict` (ETS and
ARIMA through statsmodels) and :func:`baseline_predict` (naive and
seasonal-naive through the Gen I :func:`aidatasetkit.trends.forecast`) receive
only the training values, as an array, and return only the forecasts. The
backtest calls them through this module, so a test can wrap them and see
every array a model was ever fitted on (FOR-03 leakage property).

* ETS: ``statsmodels.tsa.exponential_smoothing.ets.ETSModel`` -- chosen over
  ``holtwinters.ExponentialSmoothing`` because it is the state-space form with
  prediction intervals (``get_prediction(...).summary_frame(alpha)``): exact
  for the linear (all-additive) models, simulated with a fixed seed otherwise.
* ARIMA / SARIMA: ``statsmodels.tsa.arima.model.ARIMA``, intervals from
  ``get_forecast(h).conf_int(alpha)``.

The series is handed to statsmodels as a ``pandas.Series`` on a
``RangeIndex`` (statsmodels' ETS prediction needs an index; a positional one
avoids date-frequency warnings). No fitted model object leaves this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ForecastingError
from aidatasetkit.forecasting._backend import capture_warnings, require_statsmodels, seed_keyword
from aidatasetkit.forecasting.specs import ARIMA, ETS, ModelSpec

__all__ = ["BASELINES", "ModelOutput", "SIMULATION_REPETITIONS", "baseline_predict", "fit_predict"]

#: The baselines reported with every model: Gen I methods, never re-implemented.
BASELINES: tuple[str, ...] = ("naive", "seasonal_naive")

#: Simulated paths for ETS intervals that have no closed form.
SIMULATION_REPETITIONS = 1000


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Forecasts of one fit.

    Attributes:
        mean: Point forecasts, one per step.
        lower: Lower interval bounds.
        upper: Upper interval bounds.
        interval_method: ``"exact"``, ``"simulated"`` (ETS) or ``"state space"`` (ARIMA).
        parameters: Fitted parameters by statsmodels name.
        converged: The optimiser's own flag, or ``None`` when it reports none.
        fit_warnings: Warnings raised while fitting and forecasting, as text.
    """

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    interval_method: str
    parameters: dict[str, float]
    converged: bool | None
    fit_warnings: tuple[str, ...]


def fit_predict(
    spec: ModelSpec,
    values: np.ndarray,
    *,
    horizon: int,
    seasonal_period: int | None,
    interval: float,
    random_state: int = 0,
) -> ModelOutput:
    """Fit ``spec`` on ``values`` (oldest first) and forecast ``horizon`` steps.

    Raises:
        MissingDependencyError: statsmodels is not installed.
        ForecastingError: statsmodels refused or failed to fit the model.
    """
    endog = pd.Series(np.asarray(values, dtype="float64"))
    try:
        if isinstance(spec, ETS):
            return _ets(spec, endog, horizon, seasonal_period, interval, random_state)
        return _arima(spec, endog, horizon, seasonal_period, interval)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ForecastingError(
            f"statsmodels could not fit {spec.label} on {len(endog)} observations: {error}"
        ) from error


def _ets(
    spec: ETS,
    endog: pd.Series,
    horizon: int,
    seasonal_period: int | None,
    interval: float,
    random_state: int,
) -> ModelOutput:
    ets = require_statsmodels("tsa.exponential_smoothing.ets")
    n = len(endog)

    def run() -> tuple[Any, Any]:
        model = ets.ETSModel(
            endog,
            error=spec.error,
            trend=spec.trend,
            damped_trend=spec.damped_trend,
            seasonal=spec.seasonal,
            seasonal_periods=seasonal_period if spec.is_seasonal else None,
        )
        results = model.fit(disp=False)
        # A seeded RandomState, not the int: statsmodels 0.15 warns
        # (FutureWarning) that an int will later mean default_rng(int), and the
        # warning read like a fit problem (05-T4, D-124). RandomState(seed) is
        # what the int means today, so the simulated intervals are unchanged.
        seed = {seed_keyword(results.simulate): np.random.RandomState(random_state)}
        prediction = results.get_prediction(
            start=n, end=n + horizon - 1,
            simulate_repetitions=SIMULATION_REPETITIONS, **seed,
        )
        return results, prediction

    (results, prediction), messages = capture_warnings(run)
    frame = prediction.summary_frame(alpha=1.0 - interval)
    return ModelOutput(
        mean=frame["mean"].to_numpy(dtype="float64"),
        lower=frame["pi_lower"].to_numpy(dtype="float64"),
        upper=frame["pi_upper"].to_numpy(dtype="float64"),
        interval_method=str(prediction.method),
        parameters=_parameters(results),
        converged=_converged(results),
        fit_warnings=messages,
    )


def _arima(
    spec: ARIMA,
    endog: pd.Series,
    horizon: int,
    seasonal_period: int | None,
    interval: float,
) -> ModelOutput:
    arima = require_statsmodels("tsa.arima.model")
    seasonal = (*spec.seasonal_order, seasonal_period) if spec.is_seasonal else (0, 0, 0, 0)

    def run() -> tuple[Any, Any]:
        model = arima.ARIMA(endog, order=spec.order, seasonal_order=seasonal, trend=spec.trend)
        results = model.fit()
        return results, results.get_forecast(steps=horizon)

    (results, forecast), messages = capture_warnings(run)
    bounds = np.asarray(forecast.conf_int(alpha=1.0 - interval), dtype="float64")
    return ModelOutput(
        mean=np.asarray(forecast.predicted_mean, dtype="float64"),
        lower=bounds[:, 0],
        upper=bounds[:, 1],
        interval_method="state space",
        parameters=_parameters(results),
        converged=_converged(results),
        fit_warnings=messages,
    )


def _parameters(results: Any) -> dict[str, float]:
    params = results.params
    names = list(getattr(results.model, "param_names", None) or getattr(params, "index", []))
    numbers = np.asarray(params, dtype="float64").ravel()
    if len(names) != len(numbers):
        names = [f"param_{i}" for i in range(len(numbers))]
    return {str(name): float(value) for name, value in zip(names, numbers, strict=True)}


def _converged(results: Any) -> bool | None:
    retvals = getattr(results, "mle_retvals", None)
    if isinstance(retvals, dict) and "converged" in retvals:
        return bool(retvals["converged"])
    return None


def baseline_predict(
    method: str,
    values: np.ndarray,
    *,
    horizon: int,
    seasonal_period: int | None = None,
) -> np.ndarray:
    """Naive or seasonal-naive forecasts from the Gen I engine.

    Calls :func:`aidatasetkit.trends.forecast` on a positional frame of the
    training values with the cutoff at the last one, so the Gen I leakage guard
    and seasonal rules (``seasonal_period >= 2``, two full cycles) apply.
    """
    from aidatasetkit.trends import forecast

    frame = pd.DataFrame({"t": np.arange(len(values)), "y": np.asarray(values, dtype="float64")})
    result = forecast(
        frame,
        value_column="y",
        order_by="t",
        method=method,
        horizon=horizon,
        train_cutoff=len(values) - 1,
        seasonal_period=seasonal_period,
    )
    return result.frame["forecast_value"].to_numpy(dtype="float64")
