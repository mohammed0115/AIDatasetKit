"""Plain-language guidance for backtests and forecasts (G2-GUI-01 helper, ``evidence.guidance``).

Words only: every number here was measured by the engine before.
"""

from __future__ import annotations

from collections.abc import Sequence

from aidatasetkit.evidence.guidance import Guidance, build_guidance
from aidatasetkit.forecasting.metrics import coverage_caveat
from aidatasetkit.forecasting.series import PreparedSeries
from aidatasetkit.forecasting.specs import ModelSpec
from aidatasetkit.forecasting.types import BacktestReport, BaselineGap, ForecastMetrics

__all__ = ["FEW_ORIGINS", "backtest_guidance", "forecast_guidance", "gap_sentence"]

#: Fewer origins than this and the comparison is called thin (rule of thumb).
FEW_ORIGINS = 10

_NAMES = {"naive": "the naive forecast", "seasonal_naive": "the seasonal-naive forecast"}


def gap_sentence(label: str, gap: BaselineGap) -> str:
    """One sentence on how the model compares with one baseline."""
    name = _NAMES.get(gap.baseline, gap.baseline)
    if gap.status != "compared":
        return f"{name.capitalize()} was not scored: {gap.reason}."
    scores = f"{gap.loss.upper()} {_num(gap.model_score)} vs {_num(gap.baseline_score)}"
    if gap.verdict == "too few origins":
        return (f"{label} vs {name}: {scores}; too few origins to tell a real difference "
                "from noise.")
    assert gap.interval is not None
    span = f"{gap.interval.low:.3g} to {gap.interval.high:.3g}"
    if gap.verdict == "better":
        return (f"{label} beats {name} beyond noise ({scores}; the 95% interval of the "
                f"per-origin improvement, {span}, is above zero).")
    if gap.verdict == "worse":
        return (f"{label} is worse than {name} beyond noise ({scores}; the 95% interval "
                f"of the per-origin improvement, {span}, is below zero).")
    return (f"{label} does not beat {name} beyond noise ({scores}; the 95% interval of "
            f"the per-origin improvement, {span}, contains zero).")


def _num(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def period_caveat(series: PreparedSeries, seasonal_period: int | None) -> str | None:
    """Fires when the seasonal period is missing or unusual for the frequency."""
    usual = series.usual_period
    if usual is None:
        return None
    if seasonal_period is None:
        return (
            f"The data is at frequency {series.frequency!r}, where a period of {usual} is "
            "usual, but no seasonal_period was given: no seasonal model or seasonal-naive "
            f"baseline was used. Pass seasonal_period={usual} if there is such a pattern."
        )
    if seasonal_period != usual:
        return (
            f"seasonal_period={seasonal_period} at frequency {series.frequency!r}, where "
            f"{usual} is usual. Check that the period is the one you mean."
        )
    return None


def backtest_guidance(
    *,
    model: ModelSpec,
    series: PreparedSeries,
    horizon: int,
    step: int,
    window: str,
    seasonal_period: int | None,
    origins: int,
    metrics: dict[str, ForecastMetrics],
    comparisons: Sequence[BaselineGap],
    beats: bool,
    fit_warnings: Sequence[tuple[str, int]],
    non_converged: int,
    interval_method: str,
) -> Guidance:
    """Guidance of a :class:`BacktestReport`."""
    label = model.label
    loss = comparisons[0].loss.upper() if comparisons else "MASE"
    scores = ", ".join(
        f"{_num(gap.baseline_score)} for {_NAMES[gap.baseline]}"
        for gap in comparisons if gap.status == "compared"
    )
    model_score = next((g.model_score for g in comparisons if g.status == "compared"), None)
    verdict = (
        "It beats every available baseline beyond noise."
        if beats
        else "It does not beat every available baseline beyond noise."
    )
    summary = (
        f"Over {origins} rolling origins (horizon {horizon}, {window} window), {label} "
        f"scored {loss} {_num(model_score)} against {scores}. {verdict}"
    )
    caveats: list[str | None] = [gap_sentence(label, gap) for gap in comparisons]
    caveats += [
        period_caveat(series, seasonal_period),
        coverage_caveat(metrics["model"]),
        (f"Only {origins} origins: the comparison rests on few forecasts." if origins < FEW_ORIGINS
         else None),
        (f"Forecasts from neighbouring origins overlap (horizon {horizon} > step {step}), so "
         "origins are not independent and the bootstrap interval is optimistic."
         if horizon > step else None),
        (f"The optimiser did not report convergence at {non_converged} of {origins} origins; "
         "those forecasts may be poor." if non_converged else None),
        (f"statsmodels raised {len(fit_warnings)} distinct warning(s) while fitting, for "
         f"example at {fit_warnings[0][1]} origin(s): {fit_warnings[0][0]!r}. They are listed "
         "in fit_warnings." if fit_warnings else None),
        (f"The {model.label} intervals are simulated (statsmodels, fixed seed): they move "
         "slightly with the seed." if interval_method == "simulated" else None),
    ]
    best = min(
        (gap for gap in comparisons if gap.status == "compared" and gap.baseline_score is not None),
        key=lambda gap: gap.baseline_score or 0.0, default=None,
    )
    steps = [
        (f"Prefer {_NAMES[best.baseline]} unless another model beats it here: {label} adds "
         "complexity without a demonstrated gain." if not beats and best is not None else None),
        ("Fit on the whole series with fit_forecast, and re-run this backtest as new data "
         "arrives." if beats else None),
        ("Do not rely on the intervals as stated; they understate the uncertainty."
         if metrics["model"].coverage_verdict == "too narrow" else None),
    ]
    return build_guidance(summary, caveats, steps)


def forecast_guidance(
    *,
    model: ModelSpec,
    series: PreparedSeries,
    horizon: int,
    interval: float,
    seasonal_period: int | None,
    first_stamp: object,
    last_stamp: object,
    converged: bool | None,
    fit_warnings: Sequence[str],
    evaluation: BacktestReport | None,
    evaluation_note: str | None,
) -> Guidance:
    """Guidance of a :class:`ModelForecast`."""
    summary = (
        f"{model.label} fitted on all {len(series)} observations forecasts {horizon} step(s) "
        f"({first_stamp} to {last_stamp}) with {interval:.0%} prediction intervals. "
    )
    if evaluation is None:
        summary += f"No baseline comparison: {evaluation_note}"
        caveats: list[str | None] = [period_caveat(series, seasonal_period)]
        steps: list[str | None] = [
            "Collect more history and backtest against the naive baselines before relying "
            "on this forecast."
        ]
    else:
        summary += evaluation.guidance.summary
        caveats = list(evaluation.guidance.caveats)
        steps = list(evaluation.guidance.next_steps)
    caveats += [
        ("The optimiser did not report convergence on the full series; the forecast may be "
         "poor." if converged is False else None),
        (f"statsmodels raised warnings while fitting: {list(fit_warnings)}."
         if fit_warnings else None),
        "A forecast extrapolates past patterns; it cannot see changes that have not "
        "happened yet, and the intervals assume the model is right.",
    ]
    return build_guidance(summary, caveats, steps)
