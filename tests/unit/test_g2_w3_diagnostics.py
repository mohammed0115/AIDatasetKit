"""G2-CAL-01..03 and G2-EVA-01: calibration, thresholds and subgroups on held-out rows."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold

from aidatasetkit.core.exceptions import (
    CrossValidationError,
    DiagnosticsError,
    HeldOutRowsError,
)
from aidatasetkit.diagnostics import (
    MISSING_GROUP,
    CostMatrix,
    apply_threshold,
    calibrate_probabilities,
    calibration_from_scores,
    calibration_report,
    evaluate_subgroups,
    select_threshold,
    threshold_from_scores,
)
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult


def _churn(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure": rng.normal(30, 10, n),
        "spend": rng.normal(100, 20, n),
        "region": rng.choice(["north", "south", "east"], n, p=[0.5, 0.4, 0.1]),
    })
    score = -(frame["tenure"] - 30) / 10 + rng.normal(scale=0.8, size=n)
    frame["churn"] = np.where(score > 0.5, "yes", "no")
    return frame


def _fit(frame: pd.DataFrame, model: str = "logistic_regression", target: str = "churn",
         positive="yes") -> TrainingResult:
    kwargs = {} if positive is None else {"positive_label": positive}
    profile = TaskDetector().detect(frame[target], target_name=target, **kwargs)
    return ModelTrainer().train(frame, target=target, model=model, target_profile=profile)


def _perfectly_calibrated() -> tuple[np.ndarray, np.ndarray]:
    """Ten probability levels, 100 rows each, with exactly p*100 positives at level p."""
    truth, prob = [], []
    for p in np.arange(0.05, 1.0, 0.1):
        positives = int(round(p * 100))
        truth += [1] * positives + [0] * (100 - positives)
        prob += [p] * 100
    return np.asarray(truth), np.asarray(prob)


# --------------------------------------------------------------------------- #
# G2-CAL-01 calibration curve, Brier score, ECE
# --------------------------------------------------------------------------- #


def test_ece_of_perfectly_calibrated_scores_is_zero() -> None:
    truth, prob = _perfectly_calibrated()
    report = calibration_from_scores(truth, prob, n_bins=10)
    assert report.expected_calibration_error == pytest.approx(0.0, abs=1e-12)
    assert report.max_calibration_error == pytest.approx(0.0, abs=1e-12)
    assert sum(b.count for b in report.bins) == len(prob)
    assert "well calibrated" in report.guidance.summary


def test_ece_of_overconfident_scores_is_the_analytic_gap() -> None:
    truth = np.asarray([1, 0] * 100)
    report = calibration_from_scores(truth, np.full(200, 0.9))
    assert report.expected_calibration_error == pytest.approx(0.4, abs=1e-12)
    assert report.brier_score == pytest.approx(0.5 * 0.01 + 0.5 * 0.81, abs=1e-12)
    assert report.brier_reference == pytest.approx(0.25)
    assert "poorly calibrated" in report.guidance.summary


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_the_curve_and_brier_are_scikit_learns(strategy: str) -> None:
    rng = np.random.default_rng(2)
    prob = rng.uniform(size=500)
    truth = (rng.uniform(size=500) < prob**1.5).astype(int)
    report = calibration_from_scores(truth, prob, n_bins=8, strategy=strategy)
    observed, predicted = calibration_curve(truth, prob, n_bins=8, strategy=strategy)
    assert [b.observed_rate for b in report.bins] == pytest.approx(list(observed), abs=1e-12)
    assert [b.mean_predicted for b in report.bins] == pytest.approx(list(predicted), abs=1e-12)
    assert report.brier_score == pytest.approx(brier_score_loss(truth, prob), abs=1e-12)
    weights = np.asarray([b.count for b in report.bins]) / 500
    assert report.expected_calibration_error == pytest.approx(
        float(np.sum(weights * np.abs(observed - predicted))), abs=1e-12
    )


def test_calibration_report_reads_the_positive_label_on_held_out_rows() -> None:
    frame = _churn()
    train, held = frame.iloc[:400], frame.iloc[400:]
    result = _fit(train)
    report = calibration_report(result, held, target="churn", n_bins=5)
    probability = result.predict_proba(held.drop(columns=["churn"]))
    assert probability is not None
    code = result.target_encoding.encoding.positive_label_encoded
    expected = brier_score_loss((held["churn"] == "yes").astype(int), probability[:, code])
    assert report.brier_score == pytest.approx(expected, abs=1e-12)
    assert report.positive_label == "yes" and report.n_rows == 200
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["schema"] == "aidatasetkit.diagnostics.calibration/1"
    with pytest.raises(HeldOutRowsError):
        calibration_report(result, train, target="churn")


def test_calibration_refusals() -> None:
    with pytest.raises(DiagnosticsError, match="0 \\(negative\\) and 1"):
        calibration_from_scores([0, 2], [0.1, 0.2])
    with pytest.raises(DiagnosticsError, match="probabilities"):
        calibration_from_scores([0, 1], [0.1, 1.2])
    with pytest.raises(DiagnosticsError, match="n_bins"):
        calibration_from_scores([0, 1], [0.1, 0.2], n_bins=1)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame({"a": rng.normal(size=100)})
    prices["y"] = prices["a"] * 2.0 + rng.normal(size=100)
    regression = _fit(prices.iloc[:70], "linear_regression", "y", None)
    with pytest.raises(DiagnosticsError, match="classifier"):
        calibration_report(regression, prices.iloc[70:], target="y")
    three = _churn().assign(churn=rng.choice(["a", "b", "c"], 600))
    multi = _fit(three.iloc[:300], positive=None)
    with pytest.raises(DiagnosticsError, match="two classes"):
        calibration_report(multi, three.iloc[300:], target="churn")


# --------------------------------------------------------------------------- #
# G2-CAL-02 calibration fitted on training rows only
# --------------------------------------------------------------------------- #


def _rows(matrix: np.ndarray) -> set[tuple[float, ...]]:
    return {tuple(np.round(row, 9)) for row in np.asarray(matrix, dtype="float64")}


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_the_calibrator_never_sees_an_evaluation_row(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _churn()
    train, held = frame.iloc[:400], frame.iloc[400:]
    seen: list[np.ndarray] = []
    calibrator_fit = CalibratedClassifierCV.fit
    estimator_fit = LogisticRegression.fit

    def recording_calibrator(self, X, y, **kwargs):
        seen.append(np.asarray(X, dtype="float64"))
        return calibrator_fit(self, X, y, **kwargs)

    def recording_estimator(self, X, y, **kwargs):
        seen.append(np.asarray(X, dtype="float64"))
        return estimator_fit(self, X, y, **kwargs)

    monkeypatch.setattr(CalibratedClassifierCV, "fit", recording_calibrator)
    monkeypatch.setattr(LogisticRegression, "fit", recording_estimator)
    calibrated = calibrate_probabilities(train, target="churn", model="logistic_regression",
                                         method=method, positive_label="yes")
    calibration_report(calibrated.training, held, target="churn")
    preprocessor = calibrated.training.preprocessor
    train_rows = _rows(np.asarray(preprocessor.transform(train.drop(columns=["churn"]))))
    held_rows = _rows(np.asarray(preprocessor.transform(held.drop(columns=["churn"]))))
    assert len(seen) >= 2 and held_rows.isdisjoint(train_rows)
    for matrix in seen:
        assert _rows(matrix) <= train_rows
        assert _rows(matrix).isdisjoint(held_rows)


def test_calibrated_probabilities_are_scikit_learns() -> None:
    frame = _churn()
    train, held = frame.iloc[:400], frame.iloc[400:]
    calibrated = calibrate_probabilities(train, target="churn", model="logistic_regression",
                                         positive_label="yes", cv=4)
    plain = calibrated.uncalibrated
    matrix = plain.preprocessor.transform(train.drop(columns=["churn"]))
    y = plain.target_encoding.transform(train["churn"])
    reference = CalibratedClassifierCV(
        LogisticRegression(**plain.estimator.get_params()), method="sigmoid",
        cv=StratifiedKFold(4, shuffle=True, random_state=42),
    ).fit(matrix, y)
    features = held.drop(columns=["churn"])
    expected = reference.predict_proba(plain.preprocessor.transform(features))
    assert calibrated.training.predict_proba(features) == pytest.approx(expected, abs=1e-12)
    assert calibrated.method == "sigmoid" and calibrated.train_rows == 400
    payload = json.loads(json.dumps(calibrated.to_dict()))
    assert payload["schema"] == "aidatasetkit.diagnostics.calibrated_model/1"
    assert "no other row" in payload["guidance"]["summary"]
    from aidatasetkit.core.exceptions import ExplanationError
    from aidatasetkit.explain import native_importance

    with pytest.raises(ExplanationError, match="uncalibrated"):
        native_importance(calibrated.training)


def test_calibration_refusals_before_fitting() -> None:
    frame = _churn()
    with pytest.raises(DiagnosticsError, match="method"):
        calibrate_probabilities(frame, target="churn", model="logistic_regression", method="beta")
    with pytest.raises(DiagnosticsError, match="cv"):
        calibrate_probabilities(frame, target="churn", model="logistic_regression", cv=1)
    rare = frame.iloc[:60].assign(churn=["yes"] * 3 + ["no"] * 57)
    with pytest.raises(DiagnosticsError, match="rarest class"):
        calibrate_probabilities(rare, target="churn", model="logistic_regression", cv=5)
    with pytest.raises(DiagnosticsError, match="sample_weight"):
        calibrate_probabilities(frame, target="churn", model="gradient_boosting",
                                class_weight="balanced")
    prices = frame.assign(churn=frame["tenure"] * 3.0)
    with pytest.raises((DiagnosticsError, CrossValidationError)):
        calibrate_probabilities(prices, target="churn", model="linear_regression")


# --------------------------------------------------------------------------- #
# G2-CAL-03 threshold on validation rows, applied once on a holdout
# --------------------------------------------------------------------------- #


def _graded_scores() -> tuple[np.ndarray, np.ndarray]:
    """Scores 0.1..0.9, 100 rows each, with exactly score*100 positives."""
    truth, scores = [], []
    for s in np.round(np.arange(0.1, 1.0, 0.1), 10):
        positives = int(round(s * 100))
        truth += [1] * positives + [0] * (100 - positives)
        scores += [s] * 100
    return np.asarray(truth), np.asarray(scores)


@pytest.mark.parametrize(
    ("false_positive", "false_negative", "expected"),
    [(1.0, 3.0, 0.3), (3.0, 1.0, 0.8), (1.0, 1.0, 0.6)],
)
def test_the_chosen_threshold_is_the_analytic_one(
    false_positive: float, false_negative: float, expected: float
) -> None:
    """On calibrated scores the optimum is the first grid score above c_fp/(c_fp+c_fn)."""
    truth, scores = _graded_scores()
    costs = CostMatrix(false_positive=false_positive, false_negative=false_negative)
    threshold, confusion, _, none_positive = threshold_from_scores(truth, scores, costs)
    assert threshold == pytest.approx(expected, abs=1e-12)
    assert not none_positive
    assert costs.bayes_threshold == pytest.approx(false_positive / (false_positive + false_negative))
    assert confusion.total == len(truth)


def test_the_threshold_minimises_the_cost_over_every_candidate() -> None:
    rng = np.random.default_rng(4)
    scores = rng.uniform(size=300)
    truth = (rng.uniform(size=300) < scores).astype(int)
    costs = CostMatrix(false_positive=2.0, false_negative=5.0, true_positive=-1.0)
    threshold, confusion, _, _ = threshold_from_scores(truth, scores, costs)

    def cost(t: float) -> float:
        predicted = scores >= t
        tp = np.sum(predicted & (truth == 1))
        fp = np.sum(predicted & (truth == 0))
        fn = np.sum(~predicted & (truth == 1))
        return float(-1.0 * tp + 2.0 * fp + 5.0 * fn)

    best = min(cost(t) for t in np.append(np.unique(scores), 2.0))
    assert cost(threshold) == pytest.approx(best)
    assert costs.total(confusion) == pytest.approx(best)


def test_select_then_apply_never_retunes_on_the_holdout() -> None:
    frame = _churn(900)
    train, validation, holdout = frame.iloc[:500], frame.iloc[500:700], frame.iloc[700:]
    result = _fit(train)
    selection = select_threshold(result, validation, target="churn",
                                 costs={"false_positive": 1, "false_negative": 4})
    evaluation = apply_threshold(selection, result, holdout, target="churn")
    assert "costs" not in inspect.signature(apply_threshold).parameters
    assert evaluation.threshold == selection.threshold
    probability = result.predict_proba(holdout.drop(columns=["churn"]))
    assert probability is not None
    code = result.target_encoding.encoding.positive_label_encoded
    predicted = probability[:, code] >= selection.threshold
    truth = (holdout["churn"] == "yes").to_numpy()
    assert evaluation.confusion.true_positive == int(np.sum(predicted & truth))
    assert evaluation.confusion.false_positive == int(np.sum(predicted & ~truth))
    manual = float(np.sum(predicted & ~truth) + 4 * np.sum(~predicted & truth))
    assert evaluation.total_cost == pytest.approx(manual)
    best_on_holdout = threshold_from_scores(truth.astype(int), probability[:, code],
                                            selection.costs)[0]
    if best_on_holdout != selection.threshold:  # the holdout's own optimum is never used
        assert evaluation.threshold != best_on_holdout
    for record in (selection, evaluation):
        payload = json.loads(json.dumps(record.to_dict()))
        assert payload["guidance"]["summary"]


def test_threshold_refusals() -> None:
    frame = _churn(900)
    train, validation, holdout = frame.iloc[:500], frame.iloc[500:700], frame.iloc[700:]
    result = _fit(train)
    selection = select_threshold(result, validation, target="churn")
    with pytest.raises(HeldOutRowsError, match="chose the threshold"):
        apply_threshold(selection, result, validation, target="churn")
    with pytest.raises(HeldOutRowsError):
        select_threshold(result, train, target="churn")
    other = _fit(train, "random_forest")
    with pytest.raises(DiagnosticsError, match="chosen for"):
        apply_threshold(selection, other, holdout, target="churn")
    mixed = pd.concat([holdout, validation.iloc[:5]])
    assert apply_threshold(selection, result, mixed, target="churn").rows_also_in_validation == 5
    one_class = validation.loc[validation["churn"] == "no"]
    with pytest.raises(DiagnosticsError, match="one class"):
        select_threshold(result, one_class, target="churn")
    with pytest.raises(DiagnosticsError, match="cost more"):
        CostMatrix(false_positive=0.0, true_negative=1.0)
    with pytest.raises(DiagnosticsError, match="unknown key"):
        select_threshold(result, validation, target="churn", costs={"fp": 1})


# --------------------------------------------------------------------------- #
# G2-EVA-01 subgroup evaluation
# --------------------------------------------------------------------------- #


def test_group_counts_sum_to_the_overall_and_metrics_are_scikit_learns() -> None:
    frame = _churn(900)
    train, held = frame.iloc[:500], frame.iloc[500:]
    result = _fit(train)
    report = evaluate_subgroups(result, held, target="churn", by="region")
    assert {g.value for g in report.groups} == set(held["region"])
    assert sum(g.n_rows for g in report.groups) == report.overall.n_rows == len(held)
    assert sum(g.correct or 0 for g in report.groups) == report.overall.correct
    for label in ("yes", "no"):
        assert sum((g.class_counts or {}).get(label, 0) for g in report.groups) == (
            (report.overall.class_counts or {})[label]
        )
    for group in report.groups:
        rows = held.loc[held["region"] == group.value]
        labels = result.predict(rows.drop(columns=["churn"]))
        truth = result.target_encoding.transform(rows["churn"])
        positive = result.target_encoding.encoding.positive_label_encoded
        if group.metrics["f1"] is not None:
            assert group.metrics["f1"] == pytest.approx(
                f1_score(truth, labels, pos_label=positive), abs=1e-12
            )
    assert report.primary_metric == "f1"
    json.loads(json.dumps(report.to_dict()))


def test_regression_squared_errors_add_up() -> None:
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"area": rng.uniform(40, 200, 400),
                          "zone": rng.choice(["a", "b"], 400)})
    frame["price"] = 2.0 * frame["area"] + rng.normal(0, 10, 400)
    result = _fit(frame.iloc[:250], "linear_regression", "price", None)
    held = frame.iloc[250:]
    report = evaluate_subgroups(result, held, target="price", by="zone")
    total = sum(g.sum_squared_error or 0.0 for g in report.groups)
    assert total == pytest.approx(report.overall.sum_squared_error)
    predicted = result.predict(held.drop(columns=["price"]))
    assert report.overall.metrics["rmse"] == pytest.approx(
        np.sqrt(mean_squared_error(held["price"], predicted)), abs=1e-9
    )


def test_small_and_missing_groups_and_a_column_outside_the_model() -> None:
    frame = _churn(900)
    train, held = frame.iloc[:500], frame.iloc[500:].copy()
    result = _fit(train.drop(columns=["region"]))
    held.loc[held.index[:7], "region"] = None
    report = evaluate_subgroups(result, held, target="churn", by="region", min_group_rows=40)
    missing = next(g for g in report.groups if g.value == MISSING_GROUP)
    assert missing.n_rows == 7 and missing.small
    assert sum(g.n_rows for g in report.groups) == len(held)
    assert any("fewer than 40 rows" in c for c in report.guidance.caveats)
    assert any("infers nothing" in c for c in report.guidance.caveats)


def test_subgroup_refusals() -> None:
    frame = _churn(900)
    train, held = frame.iloc[:500], frame.iloc[500:]
    result = _fit(train)
    with pytest.raises(DiagnosticsError, match="distinct values"):
        evaluate_subgroups(result, held, target="churn", by="tenure")
    with pytest.raises(DiagnosticsError, match="target"):
        evaluate_subgroups(result, held, target="churn", by="churn")
    with pytest.raises(DiagnosticsError, match="not a column"):
        evaluate_subgroups(result, held, target="churn", by="age")
    with pytest.raises(HeldOutRowsError):
        evaluate_subgroups(result, train, target="churn", by="region")
