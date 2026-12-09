"""Forecasting: ETS and ARIMA through statsmodels, backtested against naive baselines (Gen II, E09).

Layer L05 in the import-boundary test (beside the other Gen II engines, below
the facade). A guide over statsmodels, not a replacement: statsmodels fits
every model and computes every prediction interval; this package decides
whether a request is sound, evaluates honestly, and says what the numbers mean.

What it does:

* :func:`fit_forecast` fits :class:`ETS` (``statsmodels`` ``ETSModel``) or
  :class:`ARIMA` (``statsmodels`` ``ARIMA``, seasonal orders included) on a
  regular series and returns forecasts with prediction intervals, the naive
  and seasonal-naive forecasts beside them, and -- by default -- a backtest
  over the most recent origins that says whether the model beats those
  baselines beyond noise -- G2-FOR-01/02/05;
* :func:`rolling_backtest` scores a model at rolling origins (horizon, step,
  minimum training size, expanding or sliding window) with the guarantee that
  no observation at or after an origin is used to fit at that origin --
  G2-FOR-03;
* :func:`forecast_metrics` scores forecasts: MAE and RMSE (scikit-learn),
  MASE, sMAPE, interval coverage and width, coverage tested with
  ``scipy.stats.binomtest`` -- G2-FOR-04;
* refuses series that are out of order, repeated, irregular or incomplete,
  and seasonal models with fewer than two full seasons of history, with the
  reason and the fix.

What it does not do:

* sort, fill, resample or aggregate a series (use ``aidatasetkit.trends``);
* guess a seasonal period or search for model orders (D-103);
* save a fitted forecasting model (D-103: a refit is cheap and statsmodels
  results are not in the safe-persistence trust list);
* re-implement the naive baselines: they are the Gen I
  :func:`aidatasetkit.trends.forecast`.

**Algorithm exception (D-103):** MASE and sMAPE are a few lines each here,
because no scikit-learn, SciPy or statsmodels function computes them.

statsmodels is the optional extra ``forecasting``; it is imported only when a
model is fitted, and its absence raises ``MissingDependencyError`` naming
``pip install 'aidatasetkit[forecasting]'``. Nothing below the facade imports
this package.
"""

from aidatasetkit.forecasting.backtest import (
    DEFAULT_MAX_ORIGINS,
    MIN_ORIGINS_FOR_INTERVAL,
    plan_origins,
    rolling_backtest,
)
from aidatasetkit.forecasting.forecast import DEFAULT_EVALUATION_ORIGINS, fit_forecast
from aidatasetkit.forecasting.metrics import forecast_metrics, mase, naive_scale, smape
from aidatasetkit.forecasting.series import PreparedSeries, prepare_series
from aidatasetkit.forecasting.specs import ARIMA, ETS, minimum_history
from aidatasetkit.forecasting.types import (
    BACKTEST_SCHEMA,
    COVERAGE_VERDICTS,
    FORECAST_SCHEMA,
    GAP_VERDICTS,
    METRICS_SCHEMA,
    BacktestOrigin,
    BacktestReport,
    BaselineGap,
    ForecastMetrics,
    ModelForecast,
)

__all__ = [
    "ARIMA",
    "BACKTEST_SCHEMA",
    "COVERAGE_VERDICTS",
    "DEFAULT_EVALUATION_ORIGINS",
    "DEFAULT_MAX_ORIGINS",
    "ETS",
    "FORECAST_SCHEMA",
    "GAP_VERDICTS",
    "METRICS_SCHEMA",
    "MIN_ORIGINS_FOR_INTERVAL",
    "BacktestOrigin",
    "BacktestReport",
    "BaselineGap",
    "ForecastMetrics",
    "ModelForecast",
    "PreparedSeries",
    "fit_forecast",
    "forecast_metrics",
    "mase",
    "minimum_history",
    "naive_scale",
    "plan_origins",
    "prepare_series",
    "rolling_backtest",
    "smape",
]
