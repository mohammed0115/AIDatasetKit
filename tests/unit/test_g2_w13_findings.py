"""Gen II W13: the four findings deferred from W12 (05-T2, 02-F4, 06-H6, 13-D6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import CrossValidationError, ForecastingError
from aidatasetkit.forecasting.series import (
    MAX_OBSERVATIONS,
    SUB_DAILY_MAX_OBSERVATIONS,
    prepare_series,
    usual_period,
)
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.preprocessing.plan import ONEHOT_COLUMN_LIMIT, resolve_sentinel
from aidatasetkit.training.comparison import boosting_tuning_advice
from aidatasetkit.validation import tuning_advice
from aidatasetkit.validation.runner import cross_validate


def _hourly(hours: int, start: str = "2026-01-01") -> pd.DataFrame:
    stamps = pd.date_range(start, periods=hours, freq="h")
    hour = np.arange(hours) % 24
    rng = np.random.RandomState(0)
    load = 100 + 20 * np.sin(2 * np.pi * hour / 24) + rng.randn(hours)
    return pd.DataFrame({"time": stamps, "load": load})


class TestSubDailyForecasting:
    """05-T2 (D-154)."""

    def test_hour_and_minute_frequencies(self):
        series = prepare_series(_hourly(48), value_column="load", time_column="time",
                                frequency="hour")
        assert series.frequency == "hour" and series.usual_period == 24
        assert series.stamps_after_end(2)[0] == pd.Timestamp("2026-01-03 00:00")
        minutes = pd.DataFrame({"t": pd.date_range("2026-01-01", periods=90, freq="min"),
                                "v": np.arange(90.0)})
        prepared = prepare_series(minutes, value_column="v", time_column="t", frequency="minute")
        assert prepared.usual_period == 60
        assert usual_period("hour") == 24

    def test_text_timestamps_are_read(self):
        frame = _hourly(30)
        frame["time"] = frame["time"].dt.strftime("%Y-%m-%d %H:%M")
        assert len(prepare_series(frame, value_column="load", time_column="time",
                                  frequency="hour")) == 30

    def test_a_missing_hour_is_refused(self):
        frame = _hourly(30).drop(index=7)
        with pytest.raises(ForecastingError, match="evenly spaced"):
            prepare_series(frame, value_column="load", time_column="time", frequency="hour")

    def test_the_limit_is_raised_for_sub_daily_series_only(self):
        assert SUB_DAILY_MAX_OBSERVATIONS > MAX_OBSERVATIONS
        long = _hourly(MAX_OBSERVATIONS + 5_000)
        assert len(prepare_series(long, value_column="load", time_column="time")) == len(long)
        daily = pd.DataFrame({"t": np.arange(MAX_OBSERVATIONS + 1), "v": 1.0})
        with pytest.raises(ForecastingError, match="aggregate_by_period"):
            prepare_series(daily, value_column="v", time_column="t")

    def test_above_the_sub_daily_limit_the_advice_is_chunked_aggregation(self):
        huge = pd.DataFrame({
            "t": pd.date_range("2020-01-01", periods=SUB_DAILY_MAX_OBSERVATIONS + 1, freq="min"),
            "v": 0.0,
        })
        with pytest.raises(ForecastingError, match="resample"):
            prepare_series(huge, value_column="v", time_column="t", frequency="minute")

    def test_fit_and_backtest_with_periods_24_and_168(self):
        pytest.importorskip("statsmodels")
        from aidatasetkit.forecasting import ETS, fit_forecast, rolling_backtest

        frame = _hourly(24 * 7 * 3)
        result = fit_forecast(frame, value_column="load", time_column="time",
                              model=ETS(seasonal="add"), horizon=24, seasonal_period=24, frequency="hour",
                              evaluate=False)
        assert result.horizon == 24 and result.frequency == "hour"
        assert result.seasonal_period == 24
        backtest = rolling_backtest(_hourly(24 * 7 * 2 + 48), value_column="load", time_column="time",
                                    model=ETS(seasonal="add"), horizon=24, step=24,
                                    seasonal_period=168,
                                    frequency="hour", max_origins=2,
                                    min_train_size=24 * 7 * 2)
        assert backtest.seasonal_period == 168

    def test_the_unknown_frequency_lists_the_sub_daily_ones(self):
        with pytest.raises(ForecastingError, match="hour"):
            prepare_series(_hourly(10), value_column="load", time_column="time",
                           frequency="second")


class TestBoostingTuningAdvice:
    """02-F4 (D-155): advice only."""

    def test_a_gap_above_a_tenth_gets_advice_naming_optimize(self):
        advice = boosting_tuning_advice({
            "hist_gradient_boosting_classifier": 0.774, "logistic_regression": 0.968,
        })
        assert len(advice) == 1
        assert "optimize()" in advice[0]
        for knob in ("learning_rate", "max_leaf_nodes", "class_weight"):
            assert knob in advice[0]

    def test_the_external_boosters_get_it_too(self):
        """Experiment 16: LightGBM at its defaults scored 0.45 on the fraud data."""
        advice = boosting_tuning_advice({"lightgbm_classifier": 0.45,
                                         "logistic_regression": 0.97})
        assert len(advice) == 1 and advice[0].startswith("lightgbm_classifier")

    @pytest.mark.parametrize("scores", [
        {"hist_gradient_boosting_classifier": 0.90, "logistic_regression": 0.95},
        {"hist_gradient_boosting_classifier": 0.70},
        {"hist_gradient_boosting_classifier": None, "logistic_regression": 0.95},
    ])
    def test_no_advice_otherwise(self, scores):
        assert boosting_tuning_advice(scores) == ()

    def test_across_cross_validations(self):
        rng = np.random.RandomState(0)
        X = rng.randn(400, 3)
        frame = pd.DataFrame(X, columns=["a", "b", "c"])
        frame["y"] = np.where(X[:, 0] + 0.2 * rng.randn(400) > 0, "yes", "no")
        results = [
            cross_validate(frame, target="y", model=name, strategy="stratified", n_splits=3,
                           positive_label="yes", metrics=["f1", "roc_auc"],
                           model_params=params)
            for name, params in (
                ("logistic_regression", None),
                ("hist_gradient_boosting_classifier", {"max_iter": 1, "max_depth": 1}),
            )
        ]
        gap = (results[0].summary_for("roc_auc").mean - results[1].summary_for("roc_auc").mean)
        advice = tuning_advice(results)
        assert bool(advice) == (gap > 0.1)


class TestFoldParallelCrossValidation:
    """06-H6 (D-152)."""

    def test_identical_to_sequential(self):
        rng = np.random.RandomState(1)
        frame = pd.DataFrame(rng.randn(300, 4), columns=list("abcd"))
        frame["y"] = np.where(frame["a"] + rng.randn(300) * 0.5 > 0, "yes", "no")
        kwargs = dict(target="y", model="random_forest", strategy="stratified", n_splits=4,
                      positive_label="yes", task="classification")
        sequential = cross_validate(frame, **kwargs)
        parallel = cross_validate(frame, n_jobs=2, **kwargs)
        assert [f.metrics for f in sequential.folds] == [f.metrics for f in parallel.folds]
        assert sequential.summary_for("f1").mean == parallel.summary_for("f1").mean
        assert sequential.leakage == parallel.leakage

    def test_workers_keep_the_parent_thread_counts(self):
        """Experiment 17: lbfgs gave other digits under loky's reduced thread share."""
        from aidatasetkit.validation.runner import _parent_threads

        rng = np.random.RandomState(2)
        X = rng.randn(400, 60)
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(60)])
        frame["y"] = np.where(X[:, :5].sum(axis=1) + rng.randn(400) > 0, "yes", "no")
        kwargs = dict(target="y", model="logistic_regression", strategy="stratified",
                      n_splits=3, positive_label="yes", metrics=["f1", "roc_auc"])
        assert [f.metrics for f in cross_validate(frame, **kwargs).folds] == [
            f.metrics for f in cross_validate(frame, n_jobs=3, **kwargs).folds]
        assert all(count >= 1 for count in _parent_threads().values())

    @pytest.mark.parametrize("bad", [0, -2, 1.5, True])
    def test_n_jobs_is_checked(self, bad):
        frame = pd.DataFrame({"a": range(20), "y": [0, 1] * 10})
        with pytest.raises(CrossValidationError, match="n_jobs"):
            cross_validate(frame, target="y", model="dummy", task="classification", n_jobs=bad)

    def test_the_sentinel_is_the_one_the_old_loop_chose(self):
        frame = pd.DataFrame({
            "n": np.arange(50.0), "b": [True, False] * 25,
            "t": pd.date_range("2026-01-01", periods=50),
            "s": ["__missing__", "x"] * 25,
        })

        def old(columns, wanted):
            existing = {str(v) for c in columns for v in frame[c].dropna().unique()}
            while wanted in existing:
                wanted += "_"
            return wanted

        for wanted in ("__missing__", "0.0", "True", "x", "2026-01-01 00:00:00"):
            assert resolve_sentinel(frame, list(frame.columns), wanted) == old(
                list(frame.columns), wanted)


class TestOneHotExplosionGuard:
    """13-D6 (D-153)."""

    def _frame(self, levels: int) -> pd.DataFrame:
        rng = np.random.RandomState(0)
        rows = levels * 3
        return pd.DataFrame({
            "code": [f"L{i % levels}" for i in range(rows)],
            "x": rng.randn(rows),
            "y": rng.randn(rows),
        })

    def _plan(self, frame, **config):
        from aidatasetkit.core.types import PreprocessingProfile
        from aidatasetkit.preprocessing import PreprocessingPlanner
        from aidatasetkit.profiling import DataProfiler

        return PreprocessingPlanner(PreprocessingConfig(**config)).plan(
            frame, DataProfiler().profile(frame), PreprocessingProfile(True, True, False),
            target="y")

    def test_more_than_the_limit_is_held_back_with_frequency_advice(self):
        plan = self._plan(self._frame(ONEHOT_COLUMN_LIMIT + 50), high_cardinality_policy="onehot")
        decision = plan.decision_for("code")
        assert decision.reason_code == "onehot_explosion"
        assert "frequency" in decision.reason
        assert decision.details["cardinality"] == ONEHOT_COLUMN_LIMIT + 50

    def test_at_the_limit_it_is_encoded(self):
        plan = self._plan(self._frame(ONEHOT_COLUMN_LIMIT), high_cardinality_policy="onehot")
        assert "onehot_encoding" in plan.decision_for("code").steps

    def test_frequency_encoding_and_force_include_are_unaffected(self):
        frame = self._frame(ONEHOT_COLUMN_LIMIT + 50)
        frequency = self._plan(frame, high_cardinality_policy="frequency")
        assert "frequency_encoding" in frequency.decision_for("code").steps
        forced = self._plan(frame, high_cardinality_policy="onehot", force_include=("code",))
        assert "onehot_encoding" in forced.decision_for("code").steps


class TestThousandsSeparatedNumbers:
    """Experiment 14 (D-156): "400,000" got no numeric hint at all."""

    def test_reported_with_the_cleaning_step(self):
        from aidatasetkit.profiling import DataProfiler, DataQualityInspector

        frame = pd.DataFrame({
            "value": [f"{n:,}" for n in range(1_000, 41_000, 1_000)] + ["(D)"],
            "year": range(41),
        })
        report = DataQualityInspector().inspect(frame, profile=DataProfiler().profile(frame))
        issue = next(i for i in report.issues if i.code == "possible_numeric_with_markup")
        assert issue.column == "value"
        assert issue.details["pattern_shares"]["thousands_separated"] > 0.9
        assert "thousands=','" in issue.recommendation
