"""Forecast accuracy: MAE and RMSE from scikit-learn, MASE and sMAPE here, interval coverage.

**Algorithm exception (D-103):** scikit-learn has MAE, RMSE and MAPE but no
MASE or sMAPE, and SciPy/statsmodels have no public function for either, so
both are written here, a few lines each:

* MASE (Hyndman and Koehler, 2006): absolute forecast errors divided by the
  mean absolute error of the in-sample naive forecast of the training data,
  ``mean(|y_t - y_{t-m}|)`` for ``t >= m`` -- seasonal naive with period ``m``,
  plain naive when ``m = 1``. By construction the in-sample seasonal-naive
  forecast of the training data has MASE exactly 1.
* sMAPE: ``100 * mean(2 |F - A| / (|A| + |F|))`` in percent (0 to 200), the
  form used in the M3/M4 competitions; a pair where both are zero has no
  defined term and is left out and counted.

Interval coverage is a share of actual values inside ``[lower, upper]``; it
is compared with the nominal level by ``scipy.stats.binomtest``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import ForecastingError
from aidatasetkit.evidence.guidance import Guidance, build_guidance
from aidatasetkit.forecasting.types import ForecastMetrics, finite

__all__ = [
    "COVERAGE_ALPHA",
    "MIN_COVERAGE_POINTS",
    "forecast_metrics",
    "mase",
    "naive_scale",
    "scaled_errors",
    "smape",
]

#: Fewer scored points than this and the coverage is not judged (rule of thumb).
MIN_COVERAGE_POINTS = 10

#: Significance level of the coverage test.
COVERAGE_ALPHA = 0.05


def _array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype="float64").ravel()
    if not np.all(np.isfinite(array)):
        raise ForecastingError(f"{name} must hold finite numbers only.")
    return array


def _pair(actual: Any, predicted: Any) -> tuple[np.ndarray, np.ndarray]:
    a, p = _array(actual, "actual"), _array(predicted, "predicted")
    if a.shape != p.shape or a.size == 0:
        raise ForecastingError(
            f"actual and predicted need the same, non-zero length (got {a.size} and {p.size})."
        )
    return a, p


def naive_scale(training: Any, seasonal_period: int = 1) -> float | None:
    """``mean(|y_t - y_{t-m}|)`` over the training values, or ``None`` if undefined or zero."""
    y = _array(training, "training")
    m = _period(seasonal_period)
    if y.size <= m:
        return None
    scale = float(np.mean(np.abs(y[m:] - y[:-m])))
    return scale if scale > 0.0 else None


def scaled_errors(actual: Any, predicted: Any, scale: float) -> np.ndarray:
    """Absolute errors divided by ``scale``."""
    a, p = _pair(actual, predicted)
    return np.abs(a - p) / float(scale)


def mase(actual: Any, predicted: Any, *, training: Any, seasonal_period: int = 1) -> float | None:
    """Mean absolute scaled error, or ``None`` when the training scale is zero or undefined."""
    scale = naive_scale(training, seasonal_period)
    if scale is None:
        return None
    return float(np.mean(scaled_errors(actual, predicted, scale)))


def smape(actual: Any, predicted: Any) -> tuple[float | None, int]:
    """sMAPE in percent and how many both-zero pairs were left out."""
    a, p = _pair(actual, predicted)
    denominator = np.abs(a) + np.abs(p)
    keep = denominator > 0.0
    excluded = int((~keep).sum())
    if not keep.any():
        return None, excluded
    terms = 2.0 * np.abs(p[keep] - a[keep]) / denominator[keep]
    return float(100.0 * np.mean(terms)), excluded


def _period(seasonal_period: Any) -> int:
    if (
        not isinstance(seasonal_period, (int, np.integer))
        or isinstance(seasonal_period, bool)
        or seasonal_period < 1
    ):
        raise ForecastingError(f"seasonal_period must be a whole number >= 1, got {seasonal_period!r}.")
    return int(seasonal_period)


def forecast_metrics(
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
    *,
    training: Sequence[float] | np.ndarray | None = None,
    seasonal_period: int = 1,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    interval: float | None = None,
) -> ForecastMetrics:
    """Score forecasts against actual values (G2-FOR-04).

    Args:
        actual: Observed values.
        predicted: Forecasts, aligned with ``actual``.
        training: The values the forecasts were made from; needed for MASE.
        seasonal_period: ``m`` of the MASE scale (1 = plain naive).
        lower: Lower interval bounds, aligned with ``actual``.
        upper: Upper interval bounds.
        interval: Nominal level of the interval, for example ``0.9``.

    Raises:
        ForecastingError: Unequal lengths, non-finite values, half an interval,
            or a level outside (0, 1).
    """
    a, p = _pair(actual, predicted)
    scale = None if training is None else naive_scale(training, seasonal_period)
    scaled = None if scale is None else scaled_errors(a, p, scale)
    label = _scale_label(training, seasonal_period, scale)
    return metrics_from_points(a, p, scaled=scaled, mase_scale=label,
                               lower=lower, upper=upper, interval=interval)


def _scale_label(training: Any, seasonal_period: int, scale: float | None) -> str:
    if training is None:
        return "not computed: no training values given"
    kind = "naive" if seasonal_period == 1 else f"seasonal-naive (period {seasonal_period})"
    if scale is None:
        return f"undefined: the in-sample {kind} errors of the training data are all zero or absent"
    return f"mean absolute in-sample {kind} error of the training data ({scale:.6g})"


def metrics_from_points(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    scaled: np.ndarray | None,
    mase_scale: str,
    lower: Any = None,
    upper: Any = None,
    interval: float | None = None,
) -> ForecastMetrics:
    """Build :class:`ForecastMetrics` from aligned points and their scaled errors."""
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    a, p = _pair(actual, predicted)
    smape_value, excluded = smape(a, p)
    coverage = _coverage(a, lower, upper, interval)
    mase_value = None if scaled is None else float(np.mean(scaled))
    metrics = ForecastMetrics(
        points=int(a.size),
        mae=finite(mean_absolute_error(a, p)),
        rmse=finite(root_mean_squared_error(a, p)),
        mase=finite(mase_value),
        mase_scale=mase_scale,
        smape=finite(smape_value),
        smape_excluded=excluded,
        coverage=coverage[0],
        nominal_coverage=coverage[1],
        mean_interval_width=coverage[2],
        coverage_p_value=coverage[3],
        coverage_verdict=coverage[4],
        guidance=Guidance(summary=""),
    )
    return _with_guidance(metrics)


def _coverage(
    actual: np.ndarray, lower: Any, upper: Any, interval: float | None
) -> tuple[float | None, float | None, float | None, float | None, str]:
    if lower is None and upper is None:
        return None, None, None, None, "not computed"
    if lower is None or upper is None or interval is None:
        raise ForecastingError("Interval coverage needs lower=, upper= and interval= together.")
    if not 0.0 < float(interval) < 1.0:
        raise ForecastingError(f"interval must be between 0 and 1, got {interval!r}.")
    lo, hi = _array(lower, "lower"), _array(upper, "upper")
    if lo.shape != actual.shape or hi.shape != actual.shape:
        raise ForecastingError("lower and upper must be as long as actual.")
    inside = int(((actual >= lo) & (actual <= hi)).sum())
    share = inside / actual.size
    width = float(np.mean(hi - lo))
    if actual.size < MIN_COVERAGE_POINTS:
        return share, float(interval), width, None, "too few points"
    from scipy.stats import binomtest

    p_value = float(binomtest(inside, actual.size, float(interval)).pvalue)
    if p_value >= COVERAGE_ALPHA:
        verdict = "consistent"
    else:
        verdict = "too narrow" if share < interval else "too wide"
    return share, float(interval), width, p_value, verdict


def coverage_caveat(metrics: ForecastMetrics) -> str | None:
    """The plain-language warning for a miscalibrated interval, or ``None``."""
    verdict = metrics.coverage_verdict
    if verdict not in {"too narrow", "too wide"}:
        return None
    assert metrics.coverage is not None and metrics.nominal_coverage is not None
    meaning = (
        "the intervals are too narrow: more actual values fall outside them than "
        "promised, so the uncertainty is understated"
        if verdict == "too narrow"
        else "the intervals are wider than needed: the uncertainty is overstated"
    )
    return (
        f"Interval coverage {metrics.coverage:.0%} vs nominal {metrics.nominal_coverage:.0%} "
        f"over {metrics.points} points (binomial test p = {metrics.coverage_p_value:.3g}): "
        f"{meaning}. Points from overlapping horizons are not independent, so the test "
        "is approximate."
    )


def _with_guidance(metrics: ForecastMetrics) -> ForecastMetrics:
    parts = [f"MAE {metrics.mae:.4g}, RMSE {metrics.rmse:.4g} over {metrics.points} points"]
    if metrics.mase is not None:
        side = "better" if metrics.mase < 1 else "not better"
        parts.append(
            f"MASE {metrics.mase:.3f} ({side} than the in-sample naive benchmark, which scores 1)"
        )
    if metrics.smape is not None:
        parts.append(f"sMAPE {metrics.smape:.2f}%")
    if metrics.coverage is not None:
        parts.append(
            f"interval coverage {metrics.coverage:.0%} vs nominal {metrics.nominal_coverage:.0%}"
        )
    caveats = [
        coverage_caveat(metrics),
        None if metrics.mase is not None else f"MASE is {metrics.mase_scale}.",
        (
            f"{metrics.smape_excluded} pair(s) with actual and forecast both zero are left "
            "out of sMAPE."
            if metrics.smape_excluded else None
        ),
        (
            f"Only {metrics.points} points: coverage is not judged below {MIN_COVERAGE_POINTS}."
            if metrics.coverage_verdict == "too few points" else None
        ),
    ]
    steps = [
        "Compare with the naive and seasonal-naive baselines on the same points before "
        "trusting any score.",
        (
            "Treat the intervals with care: widen them or check the model's assumptions."
            if metrics.coverage_verdict == "too narrow" else None
        ),
    ]
    guidance = build_guidance("; ".join(parts) + ".", caveats, steps)
    return replace(metrics, guidance=guidance)
