"""G2-FOR-03/05: series checks, rolling-origin backtest, leakage property, baselines.

Most tests replace the statsmodels fit with a small fake (so they run on every
stack, statsmodels or not) and keep the real Gen I baselines. The leakage
property is checked by instrumenting the inputs of every fit: for each origin,
no observation at or after it is ever handed to the model or a baseline.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import aidatasetkit.forecasting.models as models
from aidatasetkit.core.exceptions import ForecastingError, MissingDependencyError
from aidatasetkit.forecasting import (
    ARIMA,
    BACKTEST_SCHEMA,
    ETS,
    fit_forecast,
    plan_origins,
    prepare_series,
    rolling_backtest,
)
from aidatasetkit.forecasting.models import ModelOutput


def _frame(values: np.ndarray, *, kind: str = "int") -> pd.DataFrame:
    n = len(values)
    if kind == "month":
        stamps = pd.period_range("2020-01", periods=n, freq="M").astype(str)
    elif kind == "datetime":
        stamps = pd.date_range("2020-01-01", periods=n, freq="MS")
    else:
        stamps = np.arange(n) * 10
    return pd.DataFrame({"t": stamps, "y": values})


def _fake(kind: str = "last", calls: list | None = None):
    """A model stand-in: last value, drift line, or zeros; records its inputs."""

    def fit_predict(spec, values, *, horizon, seasonal_period, interval, random_state=0):
        if calls is not None:
            calls.append(("model", np.array(values, copy=True)))
        if kind == "drift":
            slope = (values[-1] - values[0]) / max(len(values) - 1, 1)
            mean = values[-1] + slope * np.arange(1, horizon + 1)
        elif kind == "zeros":
            mean = np.zeros(horizon)
        else:
            mean = np.full(horizon, values[-1])
        return ModelOutput(mean=mean, lower=mean - 1.0, upper=mean + 1.0,
                           interval_method="exact", parameters={"fake": 1.0},
                           converged=True, fit_warnings=())

    return fit_predict


# --------------------------------------------------------------------------- #
# Series checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("frame", "kwargs", "match"),
    [
        (pd.DataFrame({"t": [0, 2, 1, 3], "y": [1.0, 2, 3, 4]}), {}, "is not sorted"),
        (pd.DataFrame({"t": [0, 1, 1, 2], "y": [1.0, 2, 3, 4]}), {}, "repeats"),
        (pd.DataFrame({"t": [0, 1, 3, 4], "y": [1.0, 2, 3, 4]}), {}, "not evenly spaced"),
        (pd.DataFrame({"t": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-04-01",
                                            "2020-05-01"]), "y": [1.0, 2, 3, 4]}), {},
         "not evenly spaced"),
        (pd.DataFrame({"t": ["2020-01", "2020-02", "2020-04"], "y": [1.0, 2, 3]}),
         {"frequency": "month"}, "a month is missing"),
        (pd.DataFrame({"t": ["2020-01-03", "2020-01-20"], "y": [1.0, 2]}),
         {"frequency": "month"}, "repeats"),
        (pd.DataFrame({"t": ["2020-02", "2020-01"], "y": [1.0, 2]}),
         {"frequency": "month"}, "is not sorted"),
        (pd.DataFrame({"t": [0, 1, 2], "y": [1.0, np.nan, 3]}), {}, "missing or non-finite"),
        (pd.DataFrame({"t": [0, 1, 2], "y": ["a", "b", "c"]}), {}, "must be numeric"),
        (pd.DataFrame({"t": ["a", "b", "c"], "y": [1.0, 2, 3]}), {}, "pass frequency="),
        (pd.DataFrame({"t": [0, None, 2], "y": [1.0, 2, 3]}), {}, "missing timestamp"),
        (pd.DataFrame({"t": [0, 1, 2], "y": [1.0, 2, 3]}), {"frequency": "fortnight"},
         "frequency must be one of"),
        (pd.DataFrame({"y": [1.0, 2, 3]}), {}, "is not a column"),
    ],
)
def test_bad_series_are_refused_with_the_fix(frame, kwargs, match) -> None:
    with pytest.raises(ForecastingError, match=match):
        prepare_series(frame, value_column="y", time_column="t", **kwargs)


def test_a_frame_is_required() -> None:
    with pytest.raises(ForecastingError, match="DataFrame is required"):
        prepare_series([1, 2, 3], value_column="y", time_column="t")


def test_regular_series_and_their_next_stamps() -> None:
    months = prepare_series(_frame(np.arange(5.0), kind="month"), value_column="y",
                            time_column="t", frequency="month")
    assert months.frequency == "month" and months.usual_period == 12
    assert months.stamps_after_end(2) == ["2020-06", "2020-07"]
    dates = prepare_series(_frame(np.arange(5.0), kind="datetime"), value_column="y",
                           time_column="t")
    assert dates.frequency == "MS" and dates.usual_period == 12
    assert dates.stamps_after_end(1) == [pd.Timestamp("2020-06-01")]
    steps = prepare_series(_frame(np.arange(5.0)), value_column="y", time_column="t")
    assert steps.frequency == "step 10" and steps.stamps_after_end(2) == [50, 60]


# --------------------------------------------------------------------------- #
# Origins and the leakage property
# --------------------------------------------------------------------------- #


def test_plan_origins_expanding_and_sliding() -> None:
    assert plan_origins(10, horizon=2, step=3, min_train_size=4, window="expanding") == [
        (0, 4), (0, 7)
    ]
    assert plan_origins(10, horizon=2, step=1, min_train_size=7, window="sliding") == [
        (0, 7), (1, 8)
    ]


@pytest.mark.parametrize("seed", range(16))
def test_no_observation_at_or_after_an_origin_is_used_for_fitting(seed, monkeypatch) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(30, 70))
    period = [None, 4, 6][int(rng.integers(0, 3))]
    horizon = int(rng.integers(1, 6))
    step = int(rng.integers(1, 4))
    window = ["expanding", "sliding"][int(rng.integers(0, 2))]
    minimum = 8 if period is None else max(8, 2 * period)
    min_train = int(rng.integers(minimum, minimum + 8))
    # Strictly increasing values: every fitted value maps back to one position.
    values = 100.0 + np.cumsum(rng.uniform(0.5, 1.5, n))
    calls: list = []
    real_baseline = models.baseline_predict

    def spy_baseline(method, training, **kwargs):
        calls.append((method, np.array(training, copy=True)))
        return real_baseline(method, training, **kwargs)

    monkeypatch.setattr(models, "fit_predict", _fake("last", calls))
    monkeypatch.setattr(models, "baseline_predict", spy_baseline)
    report = rolling_backtest(_frame(values), value_column="y", time_column="t", model=ETS(),
                              horizon=horizon, step=step, min_train_size=min_train,
                              window=window, seasonal_period=period)
    plan = plan_origins(n, horizon=horizon, step=step, min_train_size=min_train, window=window)
    assert [(o.train_start, o.position) for o in report.origins] == plan
    per_origin = 2 if period is None else 3
    assert len(calls) == per_origin * len(plan)
    for index, origin in enumerate(report.origins):
        for name, seen in calls[index * per_origin:(index + 1) * per_origin]:
            positions = np.searchsorted(values, seen)
            assert np.array_equal(values[positions], seen), name
            assert positions.max() < origin.position, (name, origin.position)
            assert list(positions) == list(range(origin.train_start, origin.position))
        assert origin.last_training_stamp == (origin.position - 1) * 10
    rows = report.predictions
    assert (rows["actual"].to_numpy() == np.concatenate(
        [values[o.position:o.position + horizon] for o in report.origins])).all()
    assert (rows["stamp"] > rows["origin"]).all()


def test_the_window_is_never_random_and_the_origin_guard_holds(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake())
    frame = _frame(np.arange(40.0))
    with pytest.raises(ForecastingError, match="never offered for a time series"):
        rolling_backtest(frame, value_column="y", time_column="t", model=ETS(), window="random")
    with pytest.raises(ForecastingError, match="more than max_origins=5"):
        rolling_backtest(frame, value_column="y", time_column="t", model=ETS(), max_origins=5)
    with pytest.raises(ForecastingError, match="No origin fits"):
        rolling_backtest(frame, value_column="y", time_column="t", model=ETS(), horizon=30,
                         min_train_size=20)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"model": "ets"}, "model must be"),
        ({"horizon": 0}, "horizon must be"),
        ({"interval": 1.5}, "prediction-interval level"),
        ({"interval": True}, "prediction-interval level"),
        ({"model": ETS(seasonal="add")}, "needs seasonal_period"),
        ({"seasonal_period": 1}, "seasonal_period must be"),
        ({"step": 0}, "step must be"),
        ({"min_train_size": 3}, "needs at least 8"),
        ({"model": ETS(seasonal="add"), "seasonal_period": 12, "min_train_size": 18},
         "fewer than 2 full seasons"),
        ({"model": ARIMA(seasonal_order=(0, 1, 1)), "seasonal_period": 12,
          "min_train_size": 20}, "fewer than 2 full seasons"),
    ],
)
def test_bad_requests_are_refused_before_any_fit(kwargs, match, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("fitted despite a refusal")

    monkeypatch.setattr(models, "fit_predict", refuse)
    options = {"model": ETS(), **kwargs}
    with pytest.raises(ForecastingError, match=match):
        rolling_backtest(_frame(np.arange(1.0, 41.0)), value_column="y", time_column="t",
                         **options)


def test_multiplicative_models_need_positive_values(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake())
    with pytest.raises(ForecastingError, match="strictly positive"):
        fit_forecast(_frame(np.arange(30.0)), value_column="y", time_column="t",
                     model=ETS(error="mul"), horizon=2)


# --------------------------------------------------------------------------- #
# Baselines always reported, and the gap verdicts
# --------------------------------------------------------------------------- #


def _seasonal(n: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 200 + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, n)


def test_a_model_equal_to_naive_is_not_distinguishable(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("last"))
    report = rolling_backtest(_frame(_seasonal()), value_column="y", time_column="t",
                              model=ETS(), horizon=3, step=3, seasonal_period=12)
    naive = report.comparison("naive")
    assert naive.gap == 0.0 and naive.verdict == "not distinguishable"
    assert naive.interval is not None and naive.interval.low == naive.interval.high == 0.0
    assert report.comparison("seasonal_naive").verdict == "worse"
    assert not report.beats_baselines
    assert "does not beat every available baseline" in report.guidance.summary
    assert any("Prefer the seasonal-naive forecast" in s for s in report.guidance.next_steps)
    assert set(report.metrics) == {"model", "naive", "seasonal_naive"}


def test_a_better_model_beats_the_baselines_beyond_noise(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("drift"))
    trend = 50.0 + 2.0 * np.arange(40) + np.random.default_rng(2).normal(0, 0.1, 40)
    report = rolling_backtest(_frame(trend), value_column="y", time_column="t", model=ETS(),
                              horizon=2, step=2, seasonal_period=4)
    assert [g.verdict for g in report.comparisons] == ["better", "better"]
    assert report.beats_baselines
    gap = report.comparison("naive")
    assert gap.gap == pytest.approx(gap.baseline_score - gap.model_score)
    assert gap.relative_gap == pytest.approx(gap.gap / gap.baseline_score)
    assert "beats the naive forecast beyond noise" in " ".join(report.guidance.caveats)


def test_without_a_period_seasonal_naive_is_reported_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("zeros"))
    report = rolling_backtest(_frame(_seasonal(), kind="month"), value_column="y",
                              time_column="t", frequency="month", model=ETS(), horizon=1,
                              step=6)
    seasonal = report.comparison("seasonal_naive")
    assert seasonal.status == "unavailable" and seasonal.reason == "no seasonal_period given"
    assert report.comparison("naive").verdict == "worse"
    assert any("pass seasonal_period=12" in c.lower() for c in report.guidance.caveats)


def test_few_origins_give_no_verdict(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("drift"))
    report = rolling_backtest(_frame(_seasonal(30)), value_column="y", time_column="t",
                              model=ETS(), horizon=2, step=8)
    assert len(report.origins) < 5
    assert report.comparison("naive").verdict == "too few origins"
    assert report.comparison("naive").interval is None


def test_the_report_is_json_deterministic_and_leaves_the_frame_alone(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("drift"))
    frame = _frame(_seasonal(), kind="datetime")
    before = frame.copy(deep=True)
    first = rolling_backtest(frame, value_column="y", time_column="t", model=ETS(),
                             horizon=3, seasonal_period=12, window="sliding")
    second = rolling_backtest(frame, value_column="y", time_column="t", model=ETS(),
                              horizon=3, seasonal_period=12, window="sliding")
    pd.testing.assert_frame_equal(frame, before)
    payload = json.loads(json.dumps(first.to_dict(), allow_nan=False))
    assert payload == second.to_dict()
    assert payload["schema"] == BACKTEST_SCHEMA and payload["window"] == "sliding"
    assert payload["origins"][0]["last_training_stamp"].startswith("2021-12-01")
    assert {"model", "naive", "seasonal_naive"} == set(payload["metrics"])
    assert payload["guidance"]["summary"].startswith("Over ")


def test_fit_forecast_reports_baselines_and_an_evaluation(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("last"))
    result = fit_forecast(_frame(_seasonal(), kind="month"), value_column="y", time_column="t",
                          frequency="month", model=ETS(), horizon=4, seasonal_period=12)
    assert list(result.forecast.columns) == [
        "stamp", "forecast", "lower", "upper", "naive", "seasonal_naive"
    ]
    assert result.forecast["stamp"].tolist() == ["2025-01", "2025-02", "2025-03", "2025-04"]
    assert result.evaluation is not None and len(result.evaluation.origins) == 12
    assert result.evaluation.origins[-1].position == 60 - 4
    assert [g.baseline for g in result.comparisons] == ["naive", "seasonal_naive"]
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["forecast"][0]["stamp"] == "2025-01" and payload["evaluation_note"] is None


def test_fit_forecast_says_when_the_history_is_too_short_to_evaluate(monkeypatch) -> None:
    monkeypatch.setattr(models, "fit_predict", _fake("last"))
    result = fit_forecast(_frame(np.arange(1.0, 11.0)), value_column="y", time_column="t",
                          model=ETS(), horizon=4)
    assert result.evaluation is None and result.comparisons == ()
    assert "cannot be backtested" in result.evaluation_note
    assert "No baseline comparison" in result.guidance.summary
    skipped = fit_forecast(_frame(np.arange(1.0, 11.0)), value_column="y", time_column="t",
                           model=ETS(), horizon=1, evaluate=False)
    assert skipped.evaluation_note == "evaluate=False was passed."


def test_a_fit_failure_names_the_origin(monkeypatch) -> None:
    def failing(spec, values, **_kwargs):
        if len(values) > 12:
            raise ForecastingError("statsmodels could not fit")
        return _fake()(spec, values, **_kwargs)

    monkeypatch.setattr(models, "fit_predict", failing)
    with pytest.raises(ForecastingError, match=r"At the origin after 120 \(13 training"):
        rolling_backtest(_frame(np.arange(1.0, 41.0)), value_column="y", time_column="t",
                         model=ETS(), min_train_size=10)


def test_without_statsmodels_the_error_names_the_extra(monkeypatch) -> None:
    for name in ("statsmodels", "statsmodels.tsa", "statsmodels.tsa.exponential_smoothing",
                 "statsmodels.tsa.exponential_smoothing.ets", "statsmodels.tsa.arima",
                 "statsmodels.tsa.arima.model"):
        monkeypatch.setitem(sys.modules, name, None)
    for model in (ETS(), ARIMA()):
        with pytest.raises(MissingDependencyError, match=r"aidatasetkit\[forecasting\]"):
            fit_forecast(_frame(np.arange(1.0, 31.0)), value_column="y", time_column="t",
                         model=model, horizon=2, evaluate=False)


def test_no_global_warning_filter_is_changed(monkeypatch) -> None:
    def noisy(spec, values, **kwargs):
        from aidatasetkit.forecasting._backend import capture_warnings

        def run():
            warnings.warn("optimiser did not converge", RuntimeWarning, stacklevel=1)
            return _fake()(spec, values, **kwargs)

        output, messages = capture_warnings(run)
        return ModelOutput(output.mean, output.lower, output.upper, "exact", {}, False,
                           messages)

    monkeypatch.setattr(models, "fit_predict", noisy)
    before = list(warnings.filters)
    report = rolling_backtest(_frame(_seasonal()), value_column="y", time_column="t",
                              model=ETS(), horizon=2, step=6)
    assert list(warnings.filters) == before
    assert report.fit_warnings == (("RuntimeWarning: optimiser did not converge",
                                    len(report.origins)),)
    assert report.non_converged_origins == len(report.origins)
    joined = " ".join(report.guidance.caveats)
    assert "did not report convergence" in joined and "optimiser did not converge" in joined
