"""G2-FOR-04: forecast metrics -- MASE, sMAPE, MAE/RMSE, interval coverage.

Oracles: scikit-learn (MAE, RMSE), SciPy (binomtest), hand-computed values, and
the defining property of MASE: the in-sample seasonal-naive forecast of the
training data scores exactly 1. No statsmodels needed.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from aidatasetkit.core.exceptions import ForecastingError
from aidatasetkit.forecasting import METRICS_SCHEMA, forecast_metrics, mase, naive_scale, smape


def _seasonal(n: int = 48, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 100 + 0.8 * t + 15 * np.sin(2 * np.pi * t / m) + rng.normal(0, 3, n)


@pytest.mark.parametrize("m", [1, 4, 12])
def test_mase_of_the_seasonal_naive_forecast_on_its_own_data_is_one(m: int) -> None:
    y = _seasonal(m=max(m, 2))
    in_sample_seasonal_naive = y[:-m]
    assert mase(y[m:], in_sample_seasonal_naive, training=y, seasonal_period=m) == pytest.approx(
        1.0, rel=1e-12
    )


def test_mase_equals_the_hand_computed_value() -> None:
    training = np.array([10.0, 12.0, 11.0, 15.0])  # naive errors 2, 1, 4 -> scale 7/3
    actual, predicted = np.array([16.0, 14.0]), np.array([15.0, 15.0])
    assert naive_scale(training) == pytest.approx(7 / 3)
    assert mase(actual, predicted, training=training) == pytest.approx(1.0 / (7 / 3))


def test_mase_is_undefined_on_a_constant_training_series() -> None:
    assert naive_scale([5.0, 5.0, 5.0]) is None
    assert mase([5.0], [4.0], training=[5.0, 5.0, 5.0]) is None
    result = forecast_metrics([5.0], [4.0], training=[5.0, 5.0, 5.0])
    assert result.mase is None and "undefined" in result.mase_scale
    assert any("MASE is undefined" in c for c in result.guidance.caveats)


def test_smape_equals_the_hand_computed_value_and_skips_both_zero_pairs() -> None:
    value, excluded = smape([100.0, 0.0, 50.0], [110.0, 0.0, 40.0])
    expected = 100.0 * np.mean([2 * 10 / 210, 2 * 10 / 90])
    assert value == pytest.approx(expected) and excluded == 1
    assert smape([0.0], [0.0]) == (None, 1)
    assert smape([0.0], [3.0])[0] == pytest.approx(200.0)


def test_mae_and_rmse_equal_scikit_learn() -> None:
    rng = np.random.default_rng(4)
    actual, predicted = rng.normal(50, 5, 30), rng.normal(50, 5, 30)
    result = forecast_metrics(actual, predicted)
    assert result.mae == mean_absolute_error(actual, predicted)
    assert result.rmse == root_mean_squared_error(actual, predicted)
    assert result.coverage is None and result.coverage_verdict == "not computed"


def test_coverage_width_and_binomial_test_equal_scipy() -> None:
    actual = np.arange(40, dtype=float)
    predicted = actual.copy()
    predicted[::4] += 5.0  # every 4th interval misses its actual value
    lower, upper = predicted - 1.0, predicted + 1.0
    result = forecast_metrics(actual, predicted, lower=lower, upper=upper, interval=0.9)
    inside = int(((actual >= lower) & (actual <= upper)).sum())
    assert inside == 30
    assert result.coverage == pytest.approx(0.75)
    assert result.mean_interval_width == pytest.approx(float(np.mean(upper - lower)))
    assert result.coverage_p_value == pytest.approx(binomtest(30, 40, 0.9).pvalue)
    assert result.coverage_verdict == "too narrow"
    assert any("Interval coverage 75% vs nominal 90%" in c and "too narrow" in c
               for c in result.guidance.caveats)


def test_intervals_that_are_too_wide_and_consistent_are_named() -> None:
    actual = np.zeros(50)
    wide = forecast_metrics(actual, actual, lower=actual - 1, upper=actual + 1, interval=0.5)
    assert wide.coverage == 1.0 and wide.coverage_verdict == "too wide"
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 400)
    fair = forecast_metrics(noise, np.zeros(400), lower=np.full(400, -1.6449),
                            upper=np.full(400, 1.6449), interval=0.9)
    assert fair.coverage_verdict == "consistent"


def test_few_points_are_not_judged() -> None:
    result = forecast_metrics([1.0, 2.0], [1.0, 2.0], lower=[0.0, 3.0], upper=[2.0, 4.0],
                              interval=0.9)
    assert result.coverage == 0.5 and result.coverage_verdict == "too few points"
    assert result.coverage_p_value is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"actual": [1.0, 2.0], "predicted": [1.0]}, "same, non-zero length"),
        ({"actual": [], "predicted": []}, "same, non-zero length"),
        ({"actual": [1.0, np.nan], "predicted": [1.0, 2.0]}, "finite"),
        ({"actual": [1.0], "predicted": [1.0], "lower": [0.0]}, "together"),
        ({"actual": [1.0], "predicted": [1.0], "lower": [0.0], "upper": [2.0], "interval": 1.0},
         "between 0 and 1"),
        ({"actual": [1.0], "predicted": [1.0], "training": [1.0, 2.0], "seasonal_period": 0},
         "seasonal_period"),
    ],
)
def test_bad_inputs_are_refused(kwargs: dict, match: str) -> None:
    with pytest.raises(ForecastingError, match=match):
        forecast_metrics(**kwargs)


def test_metrics_serialise_to_json_with_schema_and_guidance() -> None:
    y = _seasonal()
    result = forecast_metrics(y[36:], y[24:36], training=y[:36], seasonal_period=12,
                              lower=y[24:36] - 5, upper=y[24:36] + 5, interval=0.8)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["schema"] == METRICS_SCHEMA
    assert payload["backends"]["mae"] == "sklearn.metrics.mean_absolute_error"
    assert payload["guidance"]["summary"].startswith("MAE ")
    assert "MASE" in payload["guidance"]["summary"]
