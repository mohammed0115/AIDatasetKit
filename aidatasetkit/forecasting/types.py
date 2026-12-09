"""Result records of the forecasting engine.

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe (no NaN or
infinity: undefined numbers are ``None``), states its ``schema`` (or belongs to
one that does) and carries or belongs to a record with a guidance block.
Frames are attributes for the caller and are not compared for equality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from aidatasetkit.core.types import jsonable
from aidatasetkit.evidence.guidance import Guidance
from aidatasetkit.forecasting.specs import ModelSpec
from aidatasetkit.statistics.bootstrap import BootstrapInterval

__all__ = [
    "BACKTEST_SCHEMA",
    "COVERAGE_VERDICTS",
    "FORECAST_SCHEMA",
    "GAP_VERDICTS",
    "METRICS_SCHEMA",
    "BacktestOrigin",
    "BacktestReport",
    "BaselineGap",
    "ForecastMetrics",
    "ModelForecast",
]

FORECAST_SCHEMA = "aidatasetkit.forecasting.forecast/1"
BACKTEST_SCHEMA = "aidatasetkit.forecasting.backtest/1"
METRICS_SCHEMA = "aidatasetkit.forecasting.metrics/1"

#: How the observed interval coverage compares with the nominal level.
COVERAGE_VERDICTS: tuple[str, ...] = (
    "not computed", "too few points", "consistent", "too narrow", "too wide",
)

#: How the model compares with one baseline.
GAP_VERDICTS: tuple[str, ...] = (
    "better", "worse", "not distinguishable", "too few origins", "unavailable",
)


def finite(value: Any) -> float | None:
    """``float(value)``, or ``None`` for ``None``, NaN and infinities."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _stamp(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return jsonable(value)


@dataclass(frozen=True, slots=True)
class ForecastMetrics:
    """Accuracy of forecasts against actual values, and of their intervals.

    Attributes:
        points: Pairs of actual and forecast value scored.
        mae: Mean absolute error (``sklearn.metrics.mean_absolute_error``).
        rmse: Root mean squared error (``sklearn.metrics.root_mean_squared_error``).
        mase: Mean absolute scaled error: absolute errors divided by the mean
            absolute error of the in-sample (seasonal-)naive forecast of the
            training data. Below 1 = better than that naive forecast was in
            sample. ``None`` when the scale is zero or undefined.
        mase_scale: How the scale was computed, in words.
        smape: Symmetric MAPE in percent (0-200); pairs where actual and
            forecast are both zero are left out and counted.
        smape_excluded: Pairs left out of sMAPE.
        coverage: Share of actual values inside the interval, or ``None``.
        nominal_coverage: The interval's stated level, or ``None``.
        mean_interval_width: Mean of upper minus lower, or ``None``.
        coverage_p_value: Two-sided ``scipy.stats.binomtest`` of the inside
            count against the nominal level, or ``None``.
        coverage_verdict: One of :data:`COVERAGE_VERDICTS`.
        guidance: Plain-language reading of the numbers.
    """

    points: int
    mae: float | None
    rmse: float | None
    mase: float | None
    mase_scale: str
    smape: float | None
    smape_excluded: int
    coverage: float | None
    nominal_coverage: float | None
    mean_interval_width: float | None
    coverage_p_value: float | None
    coverage_verdict: str
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with ``schema``."""
        return {
            "schema": METRICS_SCHEMA,
            "points": self.points,
            "mae": self.mae,
            "rmse": self.rmse,
            "mase": self.mase,
            "mase_scale": self.mase_scale,
            "smape": self.smape,
            "smape_excluded": self.smape_excluded,
            "coverage": self.coverage,
            "nominal_coverage": self.nominal_coverage,
            "mean_interval_width": self.mean_interval_width,
            "coverage_p_value": self.coverage_p_value,
            "coverage_verdict": self.coverage_verdict,
            "backends": {
                "mae": "sklearn.metrics.mean_absolute_error",
                "rmse": "sklearn.metrics.root_mean_squared_error",
                "coverage_test": "scipy.stats.binomtest",
                "mase": "aidatasetkit (algorithm exception D-103)",
                "smape": "aidatasetkit (algorithm exception D-103)",
            },
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BaselineGap:
    """How the model compares with one baseline over the same backtest origins.

    Attributes:
        baseline: ``"naive"`` or ``"seasonal_naive"``.
        status: ``"compared"`` or ``"unavailable"``.
        reason: Why the baseline is unavailable, or ``None``.
        loss: The score compared: ``"mase"`` (or ``"mae"`` when a training
            window had no naive error to scale by).
        model_score: The model's score over all points.
        baseline_score: The baseline's score over the same points.
        gap: ``baseline_score - model_score``: positive = the model is better.
        relative_gap: ``gap / baseline_score`` (share of the baseline's error removed).
        interval: Percentile bootstrap interval (``scipy.stats.bootstrap``) of
            the mean per-origin difference, baseline minus model, or ``None``.
        verdict: One of :data:`GAP_VERDICTS`: ``"better"`` / ``"worse"`` only
            when the whole interval is on one side of zero.
    """

    baseline: str
    status: str
    reason: str | None
    loss: str
    model_score: float | None
    baseline_score: float | None
    gap: float | None
    relative_gap: float | None
    interval: BootstrapInterval | None
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "baseline": self.baseline,
            "status": self.status,
            "reason": self.reason,
            "loss": self.loss,
            "model_score": self.model_score,
            "baseline_score": self.baseline_score,
            "gap": self.gap,
            "relative_gap": self.relative_gap,
            "interval": None if self.interval is None else self.interval.to_dict(),
            "verdict": self.verdict,
        }


@dataclass(frozen=True, slots=True)
class BacktestOrigin:
    """One forecast origin of a rolling-origin backtest.

    Attributes:
        position: Index of the first forecast observation; training ends just before it.
        train_start: Index of the first training observation.
        train_size: Training observations (``position - train_start``).
        last_training_stamp: Time of the last observation the model saw.
        first_forecast_stamp: Time of the first forecast observation.
        losses: Mean absolute scaled error at this origin per method (or the
            mean absolute error when the scale is undefined).
        converged: The model optimiser's flag at this origin, or ``None``.
        fit_warnings: Warnings statsmodels raised at this origin.
    """

    position: int
    train_start: int
    train_size: int
    last_training_stamp: Any
    first_forecast_stamp: Any
    losses: dict[str, float | None]
    converged: bool | None
    fit_warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "position": self.position,
            "train_start": self.train_start,
            "train_size": self.train_size,
            "last_training_stamp": _stamp(self.last_training_stamp),
            "first_forecast_stamp": _stamp(self.first_forecast_stamp),
            "losses": {k: finite(v) for k, v in self.losses.items()},
            "converged": self.converged,
            "fit_warnings": list(self.fit_warnings),
        }


@dataclass(frozen=True, slots=True)
class BacktestReport:
    """A rolling-origin backtest of one model against the naive baselines.

    Attributes:
        model: The fitted model's spec.
        horizon: Steps forecast at each origin.
        step: Observations between successive origins.
        window: ``"expanding"`` or ``"sliding"``.
        min_train_size: Training observations at the first origin (and the
            window length when sliding).
        seasonal_period: The period used by the model, the seasonal-naive
            baseline and the MASE scale, or ``None``.
        frequency: The series frequency, as text.
        interval: Nominal level of the model's prediction intervals.
        origins: Every origin, oldest first.
        metrics: :class:`ForecastMetrics` per method (``"model"``,
            ``"naive"``, ``"seasonal_naive"`` when available).
        comparisons: One :class:`BaselineGap` per baseline.
        beats_baselines: ``True`` only when the model is ``"better"`` than
            every available baseline.
        fit_warnings: Each distinct warning statsmodels raised, with the
            number of origins it was raised at.
        non_converged_origins: Origins where the optimiser reported no convergence.
        guidance: What the backtest means and what to do next.
        predictions: One row per origin and step (``origin``, ``stamp``,
            ``step``, ``actual``, ``model``, ``lower``, ``upper`` and a column
            per baseline). Not serialised.
    """

    model: ModelSpec
    horizon: int
    step: int
    window: str
    min_train_size: int
    seasonal_period: int | None
    frequency: str
    interval: float
    origins: tuple[BacktestOrigin, ...]
    metrics: dict[str, ForecastMetrics]
    comparisons: tuple[BaselineGap, ...]
    beats_baselines: bool
    fit_warnings: tuple[tuple[str, int], ...]
    non_converged_origins: int
    guidance: Guidance
    predictions: pd.DataFrame = field(compare=False, repr=False)

    def comparison(self, baseline: str) -> BaselineGap:
        """The :class:`BaselineGap` for ``baseline``."""
        for gap in self.comparisons:
            if gap.baseline == baseline:
                return gap
        raise KeyError(baseline)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with ``schema`` (the predictions frame is not included)."""
        return {
            "schema": BACKTEST_SCHEMA,
            "model": self.model.to_dict(),
            "horizon": self.horizon,
            "step": self.step,
            "window": self.window,
            "min_train_size": self.min_train_size,
            "seasonal_period": self.seasonal_period,
            "frequency": self.frequency,
            "interval": self.interval,
            "origin_count": len(self.origins),
            "origins": [origin.to_dict() for origin in self.origins],
            "metrics": {name: m.to_dict() for name, m in self.metrics.items()},
            "comparisons": [gap.to_dict() for gap in self.comparisons],
            "beats_baselines": self.beats_baselines,
            "fit_warnings": [{"message": m, "origins": c} for m, c in self.fit_warnings],
            "non_converged_origins": self.non_converged_origins,
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ModelForecast:
    """Forecasts of a model fitted on the whole series, with baselines and evaluation.

    Attributes:
        model: The fitted model's spec.
        horizon: Steps forecast.
        interval: Nominal level of the prediction intervals.
        seasonal_period: The period used, or ``None``.
        frequency: The series frequency, as text.
        train_size: Observations the model was fitted on (all of them).
        last_stamp: Time of the last observation.
        interval_method: ``"exact"``, ``"simulated"`` or ``"state space"``.
        parameters: Fitted parameters by statsmodels name.
        converged: The optimiser's flag, or ``None``.
        fit_warnings: Warnings statsmodels raised while fitting, as text.
        evaluation: A rolling-origin backtest over the most recent origins
            (the baseline comparison), or ``None`` when the history is too
            short or ``evaluate=False``.
        evaluation_note: Why there is no evaluation, or ``None``.
        guidance: What the forecast means and what to do next.
        forecast: One row per step: ``stamp``, ``forecast``, ``lower``,
            ``upper`` and a column per available baseline.
    """

    model: ModelSpec
    horizon: int
    interval: float
    seasonal_period: int | None
    frequency: str
    train_size: int
    last_stamp: Any
    interval_method: str
    parameters: dict[str, float]
    converged: bool | None
    fit_warnings: tuple[str, ...]
    evaluation: BacktestReport | None
    evaluation_note: str | None
    guidance: Guidance
    forecast: pd.DataFrame = field(compare=False, repr=False)

    @property
    def comparisons(self) -> tuple[BaselineGap, ...]:
        """The evaluation's baseline comparisons (empty without an evaluation)."""
        return () if self.evaluation is None else self.evaluation.comparisons

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with ``schema``, the forecast rows included."""
        rows = [
            {str(k): (_stamp(v) if k == "stamp" else finite(v)) for k, v in row.items()}
            for row in self.forecast.to_dict(orient="records")
        ]
        return {
            "schema": FORECAST_SCHEMA,
            "model": self.model.to_dict(),
            "horizon": self.horizon,
            "interval": self.interval,
            "seasonal_period": self.seasonal_period,
            "frequency": self.frequency,
            "train_size": self.train_size,
            "last_stamp": _stamp(self.last_stamp),
            "interval_method": self.interval_method,
            "parameters": {k: finite(v) for k, v in self.parameters.items()},
            "converged": self.converged,
            "fit_warnings": list(self.fit_warnings),
            "forecast": rows,
            "evaluation": None if self.evaluation is None else self.evaluation.to_dict(),
            "evaluation_note": self.evaluation_note,
            "guidance": self.guidance.to_dict(),
        }
