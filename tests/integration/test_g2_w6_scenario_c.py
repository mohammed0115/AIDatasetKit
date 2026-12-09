"""Scenario C (GEN2_EXECUTION_PLAN §3): a monthly sales forecast.

Daily orders -> monthly totals (Gen I ``aggregate_by_period``) -> a random
split is refused -> ETS and seasonal ARIMA backtested at rolling origins
against the naive and seasonal-naive baselines, MASE reported versus
seasonal-naive -> a forecast with prediction intervals. Every result is JSON
with a schema and a guidance block. The statsmodels steps skip where the
``forecasting`` extra is not installed.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import CrossValidationError, ForecastingError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.forecasting import ARIMA, ETS, fit_forecast, rolling_backtest
from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.validation import cross_validate


def _monthly_sales() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    days = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    month = days.month.to_numpy()
    level = 40 + 0.02 * np.arange(len(days)) + 12 * np.sin(2 * np.pi * (month - 1) / 12)
    orders = pd.DataFrame({"ordered_at": days, "amount": rng.poisson(level).astype(float)})
    return aggregate_by_period(
        orders, time_column="ordered_at", frequency="month",
        aggregations=[{"column": "amount", "fn": "sum", "name": "sales"}],
        missing_periods="complete",
    ).frame


def test_a_random_split_of_the_months_is_refused() -> None:
    monthly = _monthly_sales()
    features = monthly.assign(
        month_start=pd.PeriodIndex(monthly["period"], freq="M").to_timestamp(),
        last_month=monthly["sales"].shift(1).bfill(),
    )[["month_start", "last_month", "sales"]]
    with pytest.raises(CrossValidationError, match="past and future"):
        cross_validate(features, target="sales", model="linear_regression",
                       strategy="kfold", time_column="month_start")
    with pytest.raises(ForecastingError, match="never offered for a time series"):
        rolling_backtest(monthly, value_column="sales", time_column="period",
                         frequency="month", model=ETS(), window="shuffled")
    shuffled = monthly.sample(frac=1.0, random_state=0)
    with pytest.raises(ForecastingError, match="is not sorted"):
        rolling_backtest(shuffled, value_column="sales", time_column="period",
                         frequency="month", model=ETS())


def test_scenario_c_end_to_end() -> None:
    pytest.importorskip("statsmodels")
    monthly = _monthly_sales()
    assert len(monthly) == 60 and monthly["period"].iloc[0] == "2020-01"
    before = monthly.copy(deep=True)

    ets = rolling_backtest(monthly, value_column="sales", time_column="period",
                           frequency="month", model=ETS(trend="add", seasonal="add"),
                           horizon=3, step=3, seasonal_period=12, min_train_size=36)
    sarima = rolling_backtest(monthly, value_column="sales", time_column="period",
                              frequency="month",
                              model=ARIMA(order=(1, 0, 0), seasonal_order=(0, 1, 1)),
                              horizon=3, step=3, seasonal_period=12, min_train_size=36)
    for report in (ets, sarima):
        seasonal = report.comparison("seasonal_naive")
        assert seasonal.status == "compared" and seasonal.loss == "mase"
        assert seasonal.baseline_score == report.metrics["seasonal_naive"].mase
        assert seasonal.model_score == report.metrics["model"].mase
        assert report.metrics["model"].coverage is not None
        assert "seasonal-naive forecast" in report.guidance.summary
        assert len(report.origins) == 8
    assert ets.beats_baselines, ets.guidance.to_dict()

    forecast = fit_forecast(monthly, value_column="sales", time_column="period",
                            frequency="month", model=ETS(trend="add", seasonal="add"),
                            horizon=6, seasonal_period=12, interval=0.9,
                            evaluation_origins=6)
    assert forecast.forecast["stamp"].tolist()[:2] == ["2025-01", "2025-02"]
    assert (forecast.forecast["lower"] < forecast.forecast["upper"]).all()
    assert forecast.evaluation is not None
    assert forecast.evaluation.comparison("seasonal_naive").status == "compared"
    pd.testing.assert_frame_equal(monthly, before)

    for result in (ets, sarima, forecast):
        payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        assert payload["schema"].startswith("aidatasetkit.forecasting.")
        assert payload["guidance"]["summary"]


def test_the_facade_delegates_to_the_engine() -> None:
    pytest.importorskip("statsmodels")
    facade = AIDataFacade.for_analytics()
    monthly = _monthly_sales()
    report = facade.rolling_backtest(monthly, value_column="sales", time_column="period",
                                     frequency="month", model=ETS(), horizon=1, step=6)
    assert report.comparison("naive").status == "compared"
    forecast = facade.fit_forecast(monthly, value_column="sales", time_column="period",
                                   frequency="month", model=ETS(), horizon=2, evaluate=False)
    assert len(forecast.forecast) == 2


def test_importing_the_package_loads_no_backend_and_not_the_engine() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna', 'shap', 'skops',"
        " 'statsmodels') for m in sys.modules));"
        "print('aidatasetkit.forecasting' in sys.modules);"
        "import aidatasetkit.forecasting;"
        "print(any(m.split('.')[0] == 'statsmodels' for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False", "False"]


def test_the_lazy_root_names_resolve_to_the_engine() -> None:
    import aidatasetkit
    import aidatasetkit.forecasting as forecasting

    for name in ("ETS", "ARIMA", "ModelForecast", "BacktestReport", "ForecastMetrics",
                 "fit_forecast", "rolling_backtest", "forecast_metrics"):
        assert getattr(aidatasetkit, name) is getattr(forecasting, name)
        assert name in aidatasetkit.__all__
