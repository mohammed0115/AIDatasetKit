"""G2-FOR-01/02: ETS and ARIMA forecasts equal statsmodels called directly.

Oracle: the same statsmodels classes called by hand on the same fixed series.
The comparison is exact (same calls, same inputs). Skipped where the
``forecasting`` extra is not installed (the core floor stack); the
missing-dependency message is checked everywhere in test_g2_w6_backtest.py.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from statsmodels.tsa.arima.model import ARIMA as SmARIMA  # noqa: E402
from statsmodels.tsa.exponential_smoothing.ets import ETSModel  # noqa: E402

import aidatasetkit.forecasting.models as models  # noqa: E402
from aidatasetkit.core.exceptions import ForecastingError  # noqa: E402
from aidatasetkit.forecasting import ARIMA, ETS, fit_forecast, rolling_backtest  # noqa: E402


def _series(n: int = 48, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 200 + 1.2 * t + 18 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, n)


def _frame(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"month": pd.date_range("2021-01-01", periods=len(values), freq="MS"),
                         "sales": values})


def _quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@pytest.mark.parametrize(
    ("spec", "period"),
    [
        (ETS(), None),
        (ETS(trend="add", damped_trend=True), None),
        (ETS(trend="add", seasonal="add"), 12),
        (ETS(error="mul", trend="add", seasonal="mul"), 12),
    ],
    ids=lambda value: getattr(value, "label", str(value)),
)
def test_ets_equals_statsmodels_called_directly(spec: ETS, period: int | None) -> None:
    y = _series()
    result = fit_forecast(_frame(y), value_column="sales", time_column="month", model=spec,
                          horizon=6, seasonal_period=period, interval=0.9, evaluate=False,
                          random_state=7)

    def direct():
        fitted = ETSModel(pd.Series(y), error=spec.error, trend=spec.trend,
                          damped_trend=spec.damped_trend, seasonal=spec.seasonal,
                          seasonal_periods=period).fit(disp=False)
        keyword = "rng" if "rng" in inspect.signature(fitted.simulate).parameters else (
            "random_state")
        prediction = fitted.get_prediction(start=48, end=53, simulate_repetitions=1000,
                                           **{keyword: 7})
        return fitted, prediction

    fitted, prediction = _quiet(direct)
    expected = prediction.summary_frame(alpha=0.1)
    # Exact for the analytic intervals. Simulated intervals (multiplicative
    # models) come from the same seed but statsmodels' simulation may differ in
    # the last bit between two calls on some BLAS builds, so 1e-12 relative.
    check = (
        np.testing.assert_array_equal
        if prediction.method == "exact"
        else lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)
    )
    check(result.forecast["forecast"].to_numpy(), expected["mean"])
    check(result.forecast["lower"].to_numpy(), expected["pi_lower"])
    check(result.forecast["upper"].to_numpy(), expected["pi_upper"])
    assert result.interval_method == prediction.method
    assert list(result.parameters.values()) == list(np.asarray(fitted.params, dtype=float))
    assert list(result.parameters) == list(fitted.model.param_names)
    assert (result.forecast["lower"] < result.forecast["forecast"]).all()
    assert (result.forecast["forecast"] < result.forecast["upper"]).all()
    assert result.forecast["stamp"].iloc[0] == pd.Timestamp("2025-01-01")


@pytest.mark.parametrize(
    ("spec", "period"),
    [
        (ARIMA(order=(1, 0, 0), trend="c"), None),
        (ARIMA(order=(0, 1, 1)), None),
        (ARIMA(order=(1, 0, 0), seasonal_order=(0, 1, 1)), 12),
    ],
    ids=lambda value: getattr(value, "label", str(value)),
)
def test_arima_equals_statsmodels_called_directly(spec: ARIMA, period: int | None) -> None:
    y = _series(60, seed=3)
    result = fit_forecast(_frame(y), value_column="sales", time_column="month", model=spec,
                          horizon=5, seasonal_period=period, interval=0.8, evaluate=False)
    seasonal = (*spec.seasonal_order, period) if period else (0, 0, 0, 0)
    fitted = _quiet(lambda: SmARIMA(pd.Series(y), order=spec.order, seasonal_order=seasonal,
                                    trend=spec.trend).fit())
    forecast = _quiet(lambda: fitted.get_forecast(steps=5))
    bounds = np.asarray(forecast.conf_int(alpha=0.2))
    np.testing.assert_array_equal(result.forecast["forecast"].to_numpy(),
                                  np.asarray(forecast.predicted_mean))
    np.testing.assert_array_equal(result.forecast["lower"].to_numpy(), bounds[:, 0])
    np.testing.assert_array_equal(result.forecast["upper"].to_numpy(), bounds[:, 1])
    assert list(result.parameters) == list(fitted.model.param_names)
    assert result.interval_method == "state space"


def test_a_wider_level_gives_wider_intervals() -> None:
    y = _series()
    narrow, wide = (
        fit_forecast(_frame(y), value_column="sales", time_column="month", model=ETS(),
                     horizon=3, interval=level, evaluate=False)
        for level in (0.5, 0.95)
    )
    assert ((wide.forecast["upper"] - wide.forecast["lower"])
            > (narrow.forecast["upper"] - narrow.forecast["lower"])).all()


def test_fewer_than_two_seasons_refuses_a_seasonal_model() -> None:
    y = _series(18)
    for spec in (ETS(seasonal="add"), ARIMA(seasonal_order=(0, 1, 1))):
        with pytest.raises(ForecastingError, match=r"1\.5 seasons .* seasonal model .* refused"):
            fit_forecast(_frame(y), value_column="sales", time_column="month", model=spec,
                         horizon=3, seasonal_period=12)
    plain = fit_forecast(_frame(y), value_column="sales", time_column="month", model=ETS(),
                         horizon=3, seasonal_period=12, evaluate=False)
    assert "seasonal_naive" not in plain.forecast.columns


def test_fit_warnings_are_captured_and_reported_not_raised() -> None:
    # Too few observations for seasonal starting parameters: statsmodels warns.
    y = _series(30, seed=5)
    before = list(warnings.filters)
    result = fit_forecast(_frame(y), value_column="sales", time_column="month",
                          model=ARIMA(order=(1, 0, 0), seasonal_order=(0, 1, 1)),
                          horizon=2, seasonal_period=12, evaluate=False)
    assert list(warnings.filters) == before
    assert any("Too few observations" in w for w in result.fit_warnings), result.fit_warnings
    assert any("statsmodels raised warnings while fitting" in c for c in result.guidance.caveats)


def test_a_statsmodels_refusal_becomes_a_forecasting_error() -> None:
    with pytest.raises(ForecastingError, match="statsmodels could not fit"):
        models.fit_predict(ARIMA(order=(0, 1, 0), trend="c"), _series(), horizon=2,
                           seasonal_period=None, interval=0.9)


def test_the_real_backtest_keeps_the_leakage_guarantee(monkeypatch) -> None:
    y = _series(40, seed=9)
    seen: list[np.ndarray] = []
    real = models.fit_predict

    def spy(spec, values, **kwargs):
        seen.append(np.array(values, copy=True))
        return real(spec, values, **kwargs)

    monkeypatch.setattr(models, "fit_predict", spy)
    report = rolling_backtest(_frame(y), value_column="sales", time_column="month",
                              model=ETS(trend="add"), horizon=3, step=4, window="sliding",
                              min_train_size=20)
    assert len(seen) == len(report.origins)
    for origin, values in zip(report.origins, seen, strict=True):
        np.testing.assert_array_equal(values, y[origin.train_start:origin.position])
    assert report.metrics["model"].coverage is not None


def test_ets_beats_both_baselines_on_a_strong_seasonal_trend() -> None:
    y = _series(60, seed=0)
    report = rolling_backtest(_frame(y), value_column="sales", time_column="month",
                              model=ETS(trend="add", seasonal="add"), horizon=3, step=3,
                              seasonal_period=12, min_train_size=30)
    assert report.beats_baselines, report.guidance.to_dict()
    assert report.metrics["model"].mase < report.metrics["seasonal_naive"].mase
    assert "beats every available baseline" in report.guidance.summary
