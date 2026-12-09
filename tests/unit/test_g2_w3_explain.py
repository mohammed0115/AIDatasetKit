"""G2-EXP-01..05: explanations on held-out rows, checked against scikit-learn, SciPy and analytic answers."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance as sklearn_permutation_importance

from aidatasetkit.core.exceptions import (
    CrossValidationError,
    ExplanationError,
    HeldOutRowsError,
    MissingDependencyError,
)
from aidatasetkit.explain import (
    EXPLANATION_SCHEMA,
    Explanation,
    ExplanationMethod,
    explanation_stability,
    native_importance,
    partial_dependence,
    permutation_importance,
    shap_values,
)
from aidatasetkit.explain.adapter import frame_model
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult
from aidatasetkit.validation import plan_validation


def _churn(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure": rng.normal(30, 10, n),
        "spend": rng.normal(100, 20, n),
        "noise": rng.normal(size=n),
        "city": rng.choice(["riyadh", "jeddah", "dammam"], n),
    })
    score = (
        -(frame["tenure"] - 30) / 10 + (frame["spend"] - 100) / 40
        + 0.5 * (frame["city"] == "riyadh") + rng.normal(scale=0.5, size=n)
    )
    frame["churn"] = np.where(score > 0.2, "yes", "no")
    return frame


def _fit(frame: pd.DataFrame, target: str, model: str, positive=None, **kwargs) -> TrainingResult:
    profile = TaskDetector().detect(
        frame[target], target_name=target,
        **({} if positive is None else {"positive_label": positive}),
    )
    return ModelTrainer().train(frame, target=target, model=model, target_profile=profile, **kwargs)


def _split(frame: pd.DataFrame, cut: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame.iloc[:cut], frame.iloc[cut:]


def _linear(n: int = 200, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"x1": rng.uniform(0, 10, n), "x2": rng.uniform(-5, 5, n)})
    frame["y"] = 3.0 * frame["x1"] - 2.0 * frame["x2"] + 7.0
    return frame


# --------------------------------------------------------------------------- #
# G2-EXP-01 permutation importance
# --------------------------------------------------------------------------- #


def test_permutation_importance_equals_sklearn_on_the_same_transformed_rows() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    ours = permutation_importance(result, held, target="churn", level="transformed",
                                  n_repeats=7, random_state=3)
    features = held.drop(columns=["churn"])
    matrix = np.asarray(result.preprocessor.transform(features), dtype="float64")
    y = result.target_encoding.transform(held["churn"])
    reference = sklearn_permutation_importance(
        result.estimator, matrix, y, scoring="balanced_accuracy", n_repeats=7, random_state=3
    )
    for index, name in enumerate(result.feature_names):
        assert ours.importance_of(name) == pytest.approx(reference.importances_mean[index], abs=1e-12)
    assert ours.scoring == "balanced_accuracy" and ours.n_repeats == 7
    assert ours.computed_on == "evaluation rows" and ours.n_rows == len(held)


def test_original_level_equals_transformed_level_when_no_column_expands() -> None:
    train, held = _split(_linear(300), 200)
    result = _fit(train, "y", "linear_regression")
    original = permutation_importance(result, held, target="y")
    transformed = permutation_importance(result, held, target="y", level="transformed")
    for name in ("x1", "x2"):
        assert original.importance_of(name) == pytest.approx(transformed.importance_of(name), abs=1e-9)
    assert original.features[0] == "x1"
    assert original.scoring == "neg_root_mean_squared_error"


def test_a_one_hot_column_is_shuffled_as_one_original_column() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    explanation = permutation_importance(result, held, target="churn")
    assert set(explanation.features) == {"tenure", "spend", "noise", "city"}
    city = next(i for i in explanation.importances if i.feature == "city")
    assert set(city.sources) == {n for n in result.feature_names if n.startswith("city")}
    assert explanation.features[0] == "tenure"


def test_training_rows_are_refused_and_a_partial_overlap_is_a_caveat() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    with pytest.raises(HeldOutRowsError, match="trained on"):
        permutation_importance(result, train, target="churn")
    with pytest.raises(HeldOutRowsError):
        permutation_importance(result, train.iloc[:50], target="churn")
    mixed = pd.concat([held, train.iloc[:10]])
    explanation = permutation_importance(result, mixed, target="churn")
    assert explanation.rows_also_in_training == 10
    assert any("10 of the" in c for c in explanation.guidance.caveats)


def test_the_result_carries_method_caveats_and_is_json() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    before = held.copy()
    explanation = permutation_importance(result, held, target="churn")
    pd.testing.assert_frame_equal(held, before)
    payload = json.loads(json.dumps(explanation.to_dict()))
    assert payload["schema"] == EXPLANATION_SCHEMA
    assert payload["method"] == "permutation" and payload["scope"] == "global"
    assert any("not causation" in a for a in payload["assumptions"])
    assert any("Correlated features split importance" in a for a in payload["assumptions"])
    assert payload["guidance"]["summary"].startswith("By permutation importance")
    assert list(explanation.to_frame().columns) == ["feature", "importance", "std", "rank"]


def test_invalid_permutation_options_are_refused() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    with pytest.raises(ExplanationError, match="n_repeats"):
        permutation_importance(result, held, target="churn", n_repeats=0)
    with pytest.raises(ExplanationError, match="level"):
        permutation_importance(result, held, target="churn", level="raw")
    with pytest.raises(ExplanationError, match="target"):
        permutation_importance(result, held.drop(columns=["churn"]), target="churn")
    with pytest.raises(ExplanationError, match="lacks"):
        permutation_importance(result, held.drop(columns=["spend"]), target="churn")


def test_the_inspection_adapter_cannot_refit() -> None:
    train, _ = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    with pytest.raises(ExplanationError, match="never refits"):
        frame_model(result).fit(train.drop(columns=["churn"]), train["churn"])


# --------------------------------------------------------------------------- #
# G2-EXP-02 partial dependence and ICE
# --------------------------------------------------------------------------- #


def test_partial_dependence_of_a_linear_model_has_the_coefficient_as_slope() -> None:
    train, held = _split(_linear(300), 200)
    result = _fit(train, "y", "linear_regression")
    for feature, slope in (("x1", 3.0), ("x2", -2.0)):
        curve = partial_dependence(result, held, feature=feature)
        grid = np.asarray(curve.grid, dtype="float64")
        assert np.polyfit(grid, np.asarray(curve.average), 1)[0] == pytest.approx(slope, abs=1e-9)
        assert curve.individual is not None
        for line in curve.individual:  # every ICE line is parallel to the average
            assert np.polyfit(grid, np.asarray(line), 1)[0] == pytest.approx(slope, abs=1e-9)
    assert curve.output == "prediction"


def test_classifier_partial_dependence_is_the_probability_of_the_chosen_class() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    yes = partial_dependence(result, held, feature="tenure", ice=False)
    no = partial_dependence(result, held, feature="tenure", ice=False, target_class="no")
    assert yes.target_class == "yes" and yes.individual is None
    assert np.asarray(yes.average) + np.asarray(no.average) == pytest.approx(1.0, abs=1e-12)
    assert yes.average[0] > yes.average[-1]  # longer tenure, less churn
    assert "never increasing" in yes.guidance.summary


def test_an_integer_column_gets_a_grid_of_its_values() -> None:
    frame = _linear(300).assign(x1=lambda f: f["x1"].round().astype("int64"))
    frame["y"] = 3.0 * frame["x1"] - 2.0 * frame["x2"]
    train, held = _split(frame, 200)
    result = _fit(train, "y", "linear_regression")
    curve = partial_dependence(result, held, feature="x1", grid_resolution=50)
    assert set(curve.grid) <= set(float(v) for v in held["x1"])
    slope = np.polyfit(np.asarray(curve.grid, dtype=float), np.asarray(curve.average), 1)[0]
    assert slope == pytest.approx(3.0, abs=1e-9)
    assert held["x1"].dtype == "int64"


def test_categorical_partial_dependence_uses_the_categories() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    curve = partial_dependence(result, held, feature="city")
    assert curve.categorical and set(curve.grid) == {"riyadh", "jeddah", "dammam"}
    assert curve.grid[int(np.argmax(curve.average))] == "riyadh"
    json.dumps(curve.to_dict())


def test_partial_dependence_refusals() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    with pytest.raises(ExplanationError, match="not one of the columns"):
        partial_dependence(result, held, feature="churn")
    with pytest.raises(ExplanationError, match="not a class"):
        partial_dependence(result, held, feature="tenure", target_class="maybe")
    with pytest.raises(HeldOutRowsError):
        partial_dependence(result, train, feature="tenure")
    rng = np.random.default_rng(1)
    three = _churn().assign(churn=rng.choice(["a", "b", "c"], 300))
    multi = _fit(three.iloc[:200], "churn", "logistic_regression")
    with pytest.raises(ExplanationError, match="3 classes"):
        partial_dependence(multi, three.iloc[200:], feature="tenure")


# --------------------------------------------------------------------------- #
# G2-EXP-03 native importance
# --------------------------------------------------------------------------- #


def test_coefficients_are_read_and_summed_back_to_the_original_column() -> None:
    train, _ = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    coef = result.estimator.coef_[0]
    if result.target_encoding.encoding.positive_label_encoded == 0:
        coef = -coef
    transformed = native_importance(result, level="transformed")
    for index, name in enumerate(result.feature_names):
        item = next(i for i in transformed.importances if i.feature == name)
        assert item.importance == pytest.approx(abs(coef[index]), abs=1e-12)
        assert item.signed_value == pytest.approx(coef[index], abs=1e-12)
    original = native_importance(result)
    city = [i for i, n in enumerate(result.feature_names) if n.startswith("city")]
    assert original.importance_of("city") == pytest.approx(np.abs(coef[city]).sum(), abs=1e-12)
    assert original.method is ExplanationMethod.COEFFICIENTS
    assert original.computed_on.startswith("fitted model")
    assert any("standardised" in a for a in original.assumptions)
    assert any("not causation" in a for a in original.assumptions)


def test_the_sign_points_to_the_positive_label_whichever_it_is() -> None:
    train, _ = _split(_churn())
    yes = native_importance(_fit(train, "churn", "logistic_regression", "yes"), level="transformed")
    no = native_importance(_fit(train, "churn", "logistic_regression", "no"), level="transformed")
    tenure_yes = next(i for i in yes.importances if i.feature == "tenure").signed_value
    tenure_no = next(i for i in no.importances if i.feature == "tenure").signed_value
    assert tenure_yes is not None and tenure_no is not None
    assert tenure_yes < 0 < tenure_no
    assert tenure_yes == pytest.approx(-tenure_no, abs=1e-9)


def test_impurity_importances_are_mapped_and_keep_their_total() -> None:
    train, _ = _split(_churn())
    result = _fit(train, "churn", "random_forest", "yes")
    original = native_importance(result)
    assert original.method is ExplanationMethod.IMPURITY
    assert sum(i.importance for i in original.importances) == pytest.approx(
        float(np.sum(result.estimator.feature_importances_)), abs=1e-12
    )
    assert any("biased towards" in a for a in original.assumptions)


def test_a_model_without_native_importance_is_refused() -> None:
    train, _ = _split(_churn())
    with pytest.raises(ExplanationError, match="permutation_importance"):
        native_importance(_fit(train, "churn", "knn", "yes"))


# --------------------------------------------------------------------------- #
# G2-EXP-04 SHAP adapter (extra "explain")
# --------------------------------------------------------------------------- #


def test_shap_values_are_additive_for_a_classifier() -> None:
    pytest.importorskip("shap")
    train, held = _split(_churn())
    result = _fit(train, "churn", "random_forest", "yes")
    rows = held.iloc[:40]
    explained = shap_values(result, rows)
    values = np.asarray(explained.values)
    probability = result.predict_proba(rows.drop(columns=["churn"]))
    code = result.target_encoding.encoding.positive_label_encoded
    assert probability is not None
    assert np.asarray(explained.outputs) == pytest.approx(probability[:, code], abs=1e-12)
    assert explained.base_value + values.sum(axis=1) == pytest.approx(
        probability[:, code], abs=1e-9
    )
    assert explained.additivity_error < 1e-9
    assert explained.algorithm == "exact" and explained.features[0] == "tenure"
    transformed = shap_values(result, rows, level="transformed")
    assert np.asarray(transformed.values).sum(axis=1) == pytest.approx(values.sum(axis=1), abs=1e-9)
    assert json.loads(json.dumps(explained.to_dict()))["schema"] == "aidatasetkit.explain.shap/1"


def test_shap_values_are_additive_for_a_regressor_with_many_columns() -> None:
    pytest.importorskip("shap")
    rng = np.random.default_rng(5)
    frame = _linear(160).assign(**{f"z{i}": rng.normal(size=160) for i in range(11)})
    train, held = _split(frame, 120)
    result = _fit(train, "y", "linear_regression")
    explained = shap_values(result, held.iloc[:15], background=train)
    assert explained.algorithm == "permutation"
    values = np.asarray(explained.values)
    predicted = result.predict(held.iloc[:15].drop(columns=["y"]))
    assert explained.base_value + values.sum(axis=1) == pytest.approx(predicted, abs=1e-8)


def test_shap_refuses_large_frames_and_training_rows() -> None:
    pytest.importorskip("shap")
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    with pytest.raises(ExplanationError, match="max_rows"):
        shap_values(result, held, max_rows=20)
    with pytest.raises(HeldOutRowsError):
        shap_values(result, train.iloc[:20])


def test_missing_shap_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(MissingDependencyError, match=r"pip install aidatasetkit\[explain\]"):
        shap_values(result, held.iloc[:10])


# --------------------------------------------------------------------------- #
# G2-EXP-05 stability across folds and seeds
# --------------------------------------------------------------------------- #


def test_a_strong_signal_gives_a_stable_ranking_measured_by_spearman() -> None:
    frame = _churn(400)
    stability = explanation_stability(frame, target="churn", model="logistic_regression",
                                      positive_label="yes", strategy="stratified", n_splits=4)
    assert stability.n_runs == 4 and not stability.unstable
    matrix = np.asarray([
        [run.importance_of(name) for name in stability.features] for run in stability.runs
    ])
    for i in range(4):
        for j in range(4):
            assert stability.rank_correlations[i][j] == pytest.approx(
                float(spearmanr(matrix[i], matrix[j])[0]), abs=1e-12
            )
    plan = plan_validation(frame, target="churn", strategy="stratified", n_splits=4)
    assert stability.fold_fingerprints == tuple(f.fingerprint for f in plan.folds)
    for run, fold in zip(stability.runs, plan.folds):
        assert run.n_rows == len(fold.evaluation_positions)  # each run: that fold's held-out rows
    assert stability.per_feature[0].feature == "tenure"
    json.dumps(stability.to_dict())


def test_pure_noise_is_flagged_unstable() -> None:
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({f"n{i}": rng.normal(size=240) for i in range(6)})
    frame["label"] = rng.choice(["a", "b"], 240)
    stability = explanation_stability(frame, target="label", model="logistic_regression",
                                      strategy="repeated", n_splits=3, n_repeats=2)
    assert stability.n_runs == 6
    assert stability.unstable
    assert stability.mean_rank_correlation is None or stability.mean_rank_correlation < 0.7
    assert any("changes between folds" in c for c in stability.guidance.caveats)


def test_native_stability_and_refusals() -> None:
    frame = _churn(300)
    native = explanation_stability(frame, target="churn", model="random_forest", method="native",
                                   strategy="stratified", n_splits=3)
    assert native.method is ExplanationMethod.IMPURITY and native.runs[0].n_rows == 0
    with pytest.raises(ExplanationError, match="method"):
        explanation_stability(frame, target="churn", model="logistic_regression", method="lime")
    with pytest.raises(ExplanationError, match="threshold"):
        explanation_stability(frame, target="churn", model="logistic_regression", threshold=2)
    with pytest.raises(ExplanationError, match="two features"):
        explanation_stability(frame[["tenure", "churn"]], target="churn",
                              model="logistic_regression", strategy="stratified", n_splits=3)
    with pytest.raises(CrossValidationError):
        explanation_stability(frame, target="churn", model="logistic_regression",
                              strategy="group")


def test_every_explanation_is_an_explanation_record() -> None:
    train, held = _split(_churn())
    result = _fit(train, "churn", "logistic_regression", "yes")
    for item in (permutation_importance(result, held, target="churn"), native_importance(result)):
        assert isinstance(item, Explanation)
        assert item.guidance.next_steps
        assert item.scope == "global"
