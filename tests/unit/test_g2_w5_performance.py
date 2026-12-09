"""G2-MON-02 and G2-MON-03: prediction drift, performance degradation, and no retraining.

Degradation is flagged only when the bootstrap interval excludes the baseline on
the worse side; both sides and both metric directions are tested. The point
estimate equals the library's own evaluation; the interval equals
``scipy.stats.bootstrap`` on the same pairs.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import bootstrap
from sklearn.metrics import f1_score

import aidatasetkit.monitoring as monitoring
from aidatasetkit.core.exceptions import HeldOutRowsError, MonitoringError
from aidatasetkit.governance import data_card, fairness_report
from aidatasetkit.monitoring import (
    PERFORMANCE_CHECK_SCHEMA,
    PREDICTION_DRIFT_SCHEMA,
    check_performance,
    detect_drift,
    prediction_drift,
)
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult
from aidatasetkit.validation import cross_validate


def _rows(n: int, seed: int, shift: float = 0.0, flip: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure": rng.normal(30 + shift, 10, n),
        "spend": rng.normal(100, 20, n),
        "plan": rng.choice(["basic", "plus"], n),
        "region": rng.choice(["north", "south"], n),
    })
    churn = (frame["tenure"] + rng.normal(0, 4, n)) < 28
    flipped = rng.random(n) < flip
    frame["churn"] = np.where(churn ^ flipped, "yes", "no")
    return frame


def _classifier(frame: pd.DataFrame) -> TrainingResult:
    profile = TaskDetector().detect(frame["churn"], target_name="churn", positive_label="yes")
    return ModelTrainer().train(frame, target="churn", model="logistic_regression",
                                target_profile=profile)


def _regressor(frame: pd.DataFrame) -> TrainingResult:
    data = frame.drop(columns=["churn"]).assign(
        value=frame["tenure"] * 2 + np.random.default_rng(0).normal(0, 3, len(frame)))
    profile = TaskDetector().detect(data["value"], target_name="value")
    return ModelTrainer().train(data, target="value", model="linear_regression",
                                target_profile=profile)


@pytest.fixture(scope="module")
def model() -> TrainingResult:
    return _classifier(_rows(600, seed=1))


# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #


def test_the_point_estimate_equals_the_library_evaluation(model: TrainingResult) -> None:
    rows = _rows(300, seed=2)
    check = check_performance(model, rows, target="churn", baseline=0.5, n_resamples=200)
    report = ModelTrainer().evaluate(model, rows, target="churn")
    expected = next(m.value for m in report if m.name == "f1")
    assert check.metric == "f1" and check.current == pytest.approx(expected, abs=1e-15)
    for metric in ("accuracy", "precision", "recall"):
        point = check_performance(model, rows, target="churn", baseline=0.5, metric=metric,
                                  n_resamples=50).current
        assert point == pytest.approx(next(m.value for m in report if m.name == metric))


def test_the_interval_equals_scipy_bootstrap_on_the_same_pairs(model: TrainingResult) -> None:
    rows = _rows(200, seed=3)
    check = check_performance(model, rows, target="churn", baseline=0.5, n_resamples=300,
                              random_state=7)
    encoding = model.target_encoding.encoding
    truth = np.asarray(model.target_encoding.transform(rows["churn"]))
    predicted = model.predict(rows.drop(columns=["churn"]))
    code = int(encoding.positive_label_encoded)
    keyword = "rng" if "rng" in inspect.signature(bootstrap).parameters else "random_state"
    reference = bootstrap(
        (truth, predicted),
        lambda t, p: f1_score(t, p, pos_label=code, average="binary", zero_division=0.0),
        paired=True, vectorized=False, n_resamples=300, method="percentile",
        **{keyword: np.random.default_rng(7)},
    ).confidence_interval
    assert (check.interval.low, check.interval.high) == pytest.approx(
        (reference.low, reference.high), abs=1e-15)


def test_degradation_is_flagged_only_when_the_interval_excludes_the_baseline(
    model: TrainingResult,
) -> None:
    rows = _rows(300, seed=4)
    probe = check_performance(model, rows, target="churn", baseline=0.5, n_resamples=200)
    low, high = probe.interval.low, probe.interval.high
    above = check_performance(model, rows, target="churn", baseline=high + 0.01, n_resamples=200)
    inside = check_performance(model, rows, target="churn", baseline=(low + high) / 2,
                               n_resamples=200)
    below = check_performance(model, rows, target="churn", baseline=low - 0.01, n_resamples=200)
    assert (above.decision, above.degraded) == ("degraded", True)
    assert (inside.decision, inside.degraded) == ("no_change_detected", False)
    assert (below.decision, below.degraded) == ("improved", False)
    # The interval itself does not depend on the baseline.
    assert (above.interval, inside.interval) == (probe.interval, probe.interval)
    assert "Nothing is retrained automatically" in above.guidance.next_steps[0]


def test_a_lower_is_better_metric_flips_the_sides() -> None:
    train = _rows(500, seed=5)
    regressor = _regressor(train)
    rows = _rows(300, seed=6)
    rows = rows.drop(columns=["churn"]).assign(
        value=rows["tenure"] * 2 + np.random.default_rng(1).normal(0, 3, len(rows)))
    probe = check_performance(regressor, rows, target="value", baseline=1.0, n_resamples=200)
    assert probe.metric == "rmse" and probe.direction == "lower_is_better"
    low, high = probe.interval.low, probe.interval.high
    assert check_performance(regressor, rows, target="value", baseline=low - 0.05,
                             n_resamples=200).decision == "degraded"
    assert check_performance(regressor, rows, target="value", baseline=high + 0.05,
                             n_resamples=200).decision == "improved"
    assert check_performance(regressor, rows, target="value", baseline=(low + high) / 2,
                             n_resamples=200).decision == "no_change_detected"
    report = ModelTrainer().evaluate(regressor, rows, target="value")
    assert probe.current == pytest.approx(next(m.value for m in report if m.name == "rmse"))


def test_a_drifted_population_degrades_against_the_cross_validated_baseline() -> None:
    train = _rows(600, seed=7)
    cv = cross_validate(train, target="churn", model="logistic_regression",
                        positive_label="yes")
    fitted = _classifier(train)
    noisy = _rows(400, seed=8, flip=0.35)
    check = check_performance(fitted, noisy, target="churn", baseline=cv, n_resamples=300)
    assert check.baseline_source.endswith(":mean") and "cross_validation" in check.baseline_source
    assert check.decision == "degraded"
    with pytest.raises(MonitoringError, match="No 'accuracy' baseline"):
        check_performance(fitted, noisy, target="churn", baseline=cv, metric="accuracy")


def test_baselines_from_a_summary_and_from_a_loaded_models_manifest(tmp_path: Path) -> None:
    fitted = _classifier(_rows(600, seed=9))
    rows = _rows(200, seed=10)
    summary = {"schema": "aidatasetkit.optimization.holdout_selection/1", "metric": "f1",
               "holdout_score": 0.8, "cv_estimate": 0.7}
    check = check_performance(fitted, rows, target="churn", baseline=summary, n_resamples=50)
    assert (check.baseline, check.baseline_source) == (
        0.8, "aidatasetkit.optimization.holdout_selection/1:holdout_score")
    with pytest.raises(MonitoringError, match="No baseline"):
        check_performance(fitted, rows, target="churn")
    pytest.importorskip("skops")
    from aidatasetkit.lifecycle import load_model, save_model

    cv = cross_validate(_rows(600, seed=9), target="churn", model="logistic_regression",
                        positive_label="yes")
    loaded = load_model(save_model(fitted, tmp_path / "m", evidence=[cv]).path)
    from_manifest = check_performance(loaded, rows, target="churn", n_resamples=50)
    recorded = loaded.manifest.evidence[0]
    assert from_manifest.baseline == pytest.approx(recorded["mean"])
    assert from_manifest.baseline_source == "aidatasetkit.validation.cross_validation/1:mean"
    assert from_manifest.rows_also_in_training is None


def test_guards_unlabelled_rows_small_samples_and_training_rows(model: TrainingResult) -> None:
    rows = _rows(100, seed=11)
    rows.loc[rows.index[:80], "churn"] = None
    check = check_performance(model, rows, target="churn", baseline=0.5)
    assert check.n_rows == 20 and check.decision == "insufficient" and check.interval is None
    assert any("80 row(s) have no label" in c for c in check.guidance.caveats)
    with pytest.raises(MonitoringError, match="target column"):
        check_performance(model, rows.drop(columns=["churn"]), target="churn", baseline=0.5)
    with pytest.raises(MonitoringError, match="not supported"):
        check_performance(model, _rows(50, 1), target="churn", baseline=0.5, metric="roc_auc")
    with pytest.raises(MonitoringError, match="finite"):
        check_performance(model, _rows(50, 1), target="churn", baseline=float("nan"))
    with pytest.raises(HeldOutRowsError):
        check_performance(model, _rows(600, seed=1), target="churn", baseline=0.5)
    with pytest.raises(MonitoringError, match="fitted model"):
        check_performance(object(), _rows(50, 1), target="churn", baseline=0.5)


def test_the_check_is_json_with_schema(model: TrainingResult) -> None:
    check = check_performance(model, _rows(100, seed=12), target="churn", baseline=0.5,
                              n_resamples=50)
    payload = json.loads(json.dumps(check.to_dict(), allow_nan=False))
    assert payload["schema"] == PERFORMANCE_CHECK_SCHEMA
    assert payload["interval"]["backend"] == "scipy.stats.bootstrap"
    assert payload["guidance"]["summary"]


# --------------------------------------------------------------------------- #
# Prediction drift
# --------------------------------------------------------------------------- #


def test_prediction_drift_flags_moved_outputs_and_not_stable_ones(model: TrainingResult) -> None:
    reference = _rows(400, seed=13)
    same = prediction_drift(model, reference, _rows(400, seed=14))
    moved = prediction_drift(model, reference, _rows(400, seed=15, shift=-12.0))
    assert [o.name for o in same.outputs] == ["predicted_label", "probability_yes"]
    assert not same.drifted
    assert moved.drifted and {o.level for o in moved.outputs} == {"major"}
    payload = json.loads(json.dumps(moved.to_dict(), allow_nan=False))
    assert payload["schema"] == PREDICTION_DRIFT_SCHEMA and payload["drifted"]
    assert "check_performance" in moved.guidance.next_steps[0]


def test_prediction_drift_of_a_regressor_compares_predicted_values() -> None:
    regressor = _regressor(_rows(400, seed=16))
    reference = _rows(300, seed=17).drop(columns=["churn"])
    drift = prediction_drift(regressor, reference, _rows(300, seed=18, shift=15.0))
    assert [o.name for o in drift.outputs] == ["predicted_value"]
    assert drift.outputs[0].test == "ks_2samp" and drift.drifted
    with pytest.raises(MonitoringError):
        prediction_drift(regressor, reference.iloc[:0], reference)


def test_a_report_folds_in_prediction_and_performance(model: TrainingResult) -> None:
    reference = _rows(400, seed=19)
    current = _rows(400, seed=20, shift=-12.0, flip=0.4)
    outputs = prediction_drift(model, reference, current)
    check = check_performance(model, current, target="churn", baseline=0.9, n_resamples=200)
    report = detect_drift(reference, current, exclude=["churn"], prediction=outputs,
                          performance=check)
    assert report.severity == "high" and report.recommendation == "consider retraining"
    assert "tenure" in report.recommendation_detail
    assert "does not retrain" in report.recommendation_detail
    held = check_performance(model, reference, target="churn", baseline=0.1, n_resamples=50)
    calm = detect_drift(reference, _rows(400, seed=21), exclude=["churn"], performance=held)
    assert calm.recommendation in ("none", "investigate")


# --------------------------------------------------------------------------- #
# MON-03: no code path retrains
# --------------------------------------------------------------------------- #


def test_no_monitoring_or_governance_call_fits_anything(
    model: TrainingResult, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def forbid(name: str):
        def refuse(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} was called")
        return refuse

    import sklearn.base

    monkeypatch.setattr(ModelTrainer, "train", forbid("ModelTrainer.train"))
    monkeypatch.setattr(sklearn.base, "clone", forbid("sklearn.base.clone"))
    for owner in {type(model.estimator), type(model.preprocessor)}:
        for method in ("fit", "fit_transform", "partial_fit"):
            if hasattr(owner, method):
                monkeypatch.setattr(owner, method, forbid(f"{owner.__name__}.{method}"))

    reference, current = _rows(300, seed=22), _rows(300, seed=23, shift=-10.0, flip=0.3)
    outputs = prediction_drift(model, reference, current)
    check = check_performance(model, current, target="churn", baseline=0.9, n_resamples=50)
    detect_drift(reference, current, prediction=outputs, performance=check)
    detect_drift(model, current)
    fairness_report(model, current, target="churn", sensitive="region")
    data_card(current)
    assert calls == []


#: Attribute calls that would fit or train a model.
_FITTING = {"fit", "fit_transform", "fit_predict", "partial_fit", "train", "refit"}
#: Library entry points that fit models.
_FITTING_IMPORTS = {"ModelTrainer", "ModelComparator", "cross_validate", "tune",
                    "nested_cross_validate", "select_then_evaluate", "calibrate_probabilities",
                    "clone"}


@pytest.mark.parametrize("package", ["monitoring", "governance"])
def test_no_source_line_in_the_package_can_fit(package: str) -> None:
    root = Path(monitoring.__file__).parent.parent / package
    found: list[str] = []
    for path in sorted(root.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (
                node.func.attr in _FITTING
            ):
                found.append(f"{path.name}:{node.lineno} .{node.func.attr}(")
            if isinstance(node, ast.ImportFrom):
                found += [f"{path.name}:{node.lineno} import {a.name}" for a in node.names
                          if a.name in _FITTING_IMPORTS]
    assert found == []
