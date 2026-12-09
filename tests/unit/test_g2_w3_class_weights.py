"""G2-IMB-01: class weights where the model supports them, refused where it does not."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from aidatasetkit.core.exceptions import IncompatibleModelError, TrainingError
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer
from aidatasetkit.validation import cross_validate


def _imbalanced(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    score = frame["a"] + rng.normal(scale=0.6, size=n)
    frame["fraud"] = np.where(score > np.quantile(score, 0.93), "yes", "no")
    return frame


def _train(frame: pd.DataFrame, model: str, **kwargs):
    profile = TaskDetector().detect(frame["fraud"], target_name="fraud", positive_label="yes")
    return ModelTrainer().train(frame, target="fraud", model=model, target_profile=profile, **kwargs)


def test_balanced_weights_reach_logistic_regression_as_its_own_parameter() -> None:
    frame = _imbalanced()
    result = _train(frame, "logistic_regression", class_weight="balanced")
    assert result.class_weighting is not None
    assert result.class_weighting.mechanism == "class_weight"
    assert result.estimator.get_params()["class_weight"] == "balanced"
    matrix = result.preprocessor.transform(frame.drop(columns=["fraud"]))
    y = result.target_encoding.transform(frame["fraud"])
    params = {**result.estimator.get_params(), "class_weight": "balanced"}
    reference = LogisticRegression(**params).fit(matrix, y)
    assert result.estimator.coef_ == pytest.approx(reference.coef_, abs=1e-12)
    expected = compute_class_weight("balanced", classes=np.unique(y), y=y)
    mapping = result.target_encoding.encoding.mapping
    for label in ("yes", "no"):
        assert result.class_weighting.weights[label] == pytest.approx(expected[mapping[label]])


def test_a_mapping_of_labels_is_translated_to_encoded_classes() -> None:
    frame = _imbalanced()
    result = _train(frame, "logistic_regression", class_weight={"yes": 5.0})
    mapping = result.target_encoding.encoding.mapping
    assert result.estimator.get_params()["class_weight"] == {mapping["yes"]: 5.0, mapping["no"]: 1.0}
    assert result.class_weighting is not None
    assert result.class_weighting.weights == {"no": 1.0, "yes": 5.0}
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["class_weighting"]["mechanism"] == "class_weight"
    assert payload["class_weighting"]["requested"] == {"yes": 5.0}


def test_a_model_without_class_weight_receives_sample_weights() -> None:
    frame = _imbalanced()
    result = _train(frame, "gradient_boosting", class_weight="balanced")
    assert result.class_weighting is not None
    assert result.class_weighting.mechanism == "sample_weight"
    matrix = result.preprocessor.transform(frame.drop(columns=["fraud"]))
    y = result.target_encoding.transform(frame["fraud"])
    reference = GradientBoostingClassifier(**result.estimator.get_params()).fit(
        matrix, y, sample_weight=compute_sample_weight("balanced", y)
    )
    assert result.estimator.predict_proba(matrix) == pytest.approx(
        reference.predict_proba(matrix), abs=1e-12
    )
    unweighted = _train(frame, "gradient_boosting")
    assert unweighted.class_weighting is None
    assert not np.allclose(unweighted.estimator.predict_proba(matrix), reference.predict_proba(matrix))


def test_models_that_cannot_be_weighted_are_refused() -> None:
    frame = _imbalanced()
    with pytest.raises(IncompatibleModelError, match="neither a class_weight"):
        _train(frame, "knn", class_weight="balanced")


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("auto", "use 'balanced'"),
        ({}, "non-empty mapping"),
        ({"maybe": 2.0}, "not classes"),
        ({"yes": 0.0}, "finite number > 0"),
        ({"yes": float("inf")}, "finite number > 0"),
    ],
)
def test_malformed_weights_are_refused(spec, match: str) -> None:
    with pytest.raises(TrainingError, match=match):
        _train(_imbalanced(), "logistic_regression", class_weight=spec)


def test_weights_given_twice_or_for_regression_are_refused() -> None:
    frame = _imbalanced()
    with pytest.raises(TrainingError, match="both"):
        _train(frame, "logistic_regression", class_weight="balanced",
               model_params={"class_weight": "balanced"})
    prices = frame.assign(price=frame["a"] * 3.0).drop(columns=["fraud"])
    profile = TaskDetector().detect(prices["price"], target_name="price")
    with pytest.raises(TrainingError, match="classification only"):
        ModelTrainer().train(prices, target="price", model="linear_regression",
                             target_profile=profile, class_weight="balanced")


def test_cross_validation_weights_every_fold_and_suggests_weights_for_rare_classes() -> None:
    frame = _imbalanced(500)
    plain = cross_validate(frame, target="fraud", model="logistic_regression",
                           strategy="stratified", positive_label="yes")
    assert any("class_weight='balanced'" in step for step in plain.guidance.next_steps)
    weighted = cross_validate(frame, target="fraud", model="logistic_regression",
                              strategy="stratified", positive_label="yes",
                              class_weight="balanced")
    assert weighted.config_summary["class_weight"] == "balanced"
    assert all(
        f.training is not None and f.training.class_weighting is not None for f in weighted.folds
    )
    assert not any("class_weight='balanced'" in step for step in weighted.guidance.next_steps)
    assert weighted.summary_for("recall").mean > plain.summary_for("recall").mean
