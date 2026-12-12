"""G2-GOV-01 fairness metrics (hand-computed) and G2-GOV-02 data cards (traceable, private)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import GovernanceError, HeldOutRowsError
from aidatasetkit.governance import (
    DATA_CARD_SCHEMA,
    FAIRNESS_SCHEMA,
    MISSING_GROUP,
    card_value,
    data_card,
    fairness_from_predictions,
    fairness_report,
)
from aidatasetkit.ingestion import load_table
from aidatasetkit.profiling import DataProfiler, TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult

# --------------------------------------------------------------------------- #
# Fairness: a table small enough to compute by hand
# --------------------------------------------------------------------------- #
#
# group a (4 rows): truth y y n n, predicted y n y n -> TP1 FN1 FP1 TN1
#   selection 2/4 = 0.5, TPR 1/2 = 0.5, FPR 1/2 = 0.5
# group b (5 rows): truth y y y n n, predicted y y y y n -> TP3 FN0 FP1 TN1
#   selection 4/5 = 0.8, TPR 3/3 = 1.0, FPR 1/2 = 0.5
# group c (2 rows): truth y n, predicted n n -> TP0 FN1 FP0 TN1 (small at min 3)

_TRUTH = ["y", "y", "n", "n", "y", "y", "y", "n", "n", "y", "n"]
_PRED = ["y", "n", "y", "n", "y", "y", "y", "y", "n", "n", "n"]
_GROUP = ["a"] * 4 + ["b"] * 5 + ["c"] * 2


def test_fairness_metrics_equal_the_hand_computation() -> None:
    # min_group_positives=1: the hand table has one to three positives per group
    # (D-132 leaves groups with fewer than 30 out of the rate gaps by default).
    report = fairness_from_predictions(_TRUTH, _PRED, _GROUP, positive_label="y",
                                       sensitive="group", min_group_rows=3,
                                       min_group_positives=1)
    a, b, c = report.group("a"), report.group("b"), report.group("c")
    assert (a.true_positives, a.false_negatives, a.false_positives, a.true_negatives) == (1, 1, 1, 1)
    assert (a.selection_rate, a.true_positive_rate, a.false_positive_rate) == (0.5, 0.5, 0.5)
    assert (b.true_positives, b.false_negatives, b.false_positives, b.true_negatives) == (3, 0, 1, 1)
    assert (b.selection_rate, b.true_positive_rate, b.false_positive_rate) == (0.8, 1.0, 0.5)
    assert c.small and not a.small and not b.small
    assert c.selection_rate == 0.0 and c.true_positive_rate == 0.0 and c.false_positive_rate == 0.0
    assert report.demographic_parity_difference == pytest.approx(0.3)
    assert report.demographic_parity_ratio == pytest.approx(0.5 / 0.8)
    assert report.equal_opportunity_difference == pytest.approx(0.5)
    assert report.false_positive_rate_difference == pytest.approx(0.0)
    assert report.equalized_odds_difference == pytest.approx(0.5)
    assert [g.value for g in report.groups] == ["b", "a", "c"]
    assert report.n_rows == 11
    assert any("fewer than 3 rows" in c for c in report.guidance.caveats)
    assert any("four-fifths" in c for c in report.guidance.caveats)


def test_small_groups_are_left_out_and_undefined_rates_stay_undefined() -> None:
    report = fairness_from_predictions(_TRUTH, _PRED, _GROUP, positive_label="y")
    assert all(g.small for g in report.groups)
    assert report.demographic_parity_difference is None
    assert report.demographic_parity_ratio is None and report.equalized_odds_difference is None
    only_negatives = fairness_from_predictions(["n", "n"], ["y", "n"], ["a", "a"],
                                               positive_label="y", min_group_rows=1)
    assert only_negatives.groups[0].true_positive_rate is None
    assert only_negatives.groups[0].false_positive_rate == 0.5


def test_missing_group_values_form_their_own_group_and_limits_hold() -> None:
    report = fairness_from_predictions(["y", "n", "y"], ["y", "n", "n"], ["a", None, None],
                                       positive_label="y", min_group_rows=1)
    assert {g.value for g in report.groups} == {"a", MISSING_GROUP}
    with pytest.raises(GovernanceError, match="max_groups"):
        fairness_from_predictions(_TRUTH, _PRED, _GROUP, positive_label="y", max_groups=2)
    with pytest.raises(GovernanceError):
        fairness_from_predictions(_TRUTH, _PRED[:-1], _GROUP, positive_label="y")
    with pytest.raises(GovernanceError):
        fairness_from_predictions(_TRUTH, _PRED, _GROUP, positive_label="y", min_group_rows=0)


def _people(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "income": rng.normal(50, 15, n),
        "debt": rng.normal(20, 8, n),
        "group": rng.choice(["g1", "g2", "g3"], n, p=[0.5, 0.45, 0.05]),
    })
    frame["approved"] = np.where(frame["income"] - frame["debt"] + rng.normal(0, 8, n) > 30,
                                 "yes", "no")
    return frame


@pytest.fixture(scope="module")
def model() -> TrainingResult:
    train = _people(600, seed=1).drop(columns=["group"])
    profile = TaskDetector().detect(train["approved"], target_name="approved",
                                    positive_label="yes")
    return ModelTrainer().train(train, target="approved", model="logistic_regression",
                                target_profile=profile)


def test_a_model_report_equals_the_array_report_on_its_predictions(model: TrainingResult) -> None:
    rows = _people(400, seed=2)
    report = fairness_report(model, rows, target="approved", sensitive="group")
    predicted = model.target_encoding.inverse_transform(
        model.predict(rows.drop(columns=["approved", "group"])))
    arrays = fairness_from_predictions(rows["approved"], predicted, rows["group"],
                                       positive_label="yes", sensitive="group")
    assert report.positive_label == "yes" and report.model_name == "logistic_regression"
    assert [g.to_dict() for g in report.groups] == [g.to_dict() for g in arrays.groups]
    assert report.equal_opportunity_difference == arrays.equal_opportunity_difference
    assert report.sensitive_is_model_input is False
    assert report.group("g3").small
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["schema"] == FAIRNESS_SCHEMA and payload["guidance"]["summary"]


def test_the_attribute_is_never_inferred_and_held_out_rows_are_required(
    model: TrainingResult,
) -> None:
    rows = _people(100, seed=3)
    with pytest.raises(GovernanceError, match="never infers"):
        fairness_report(model, rows, target="approved", sensitive="")
    with pytest.raises(GovernanceError, match="not a column"):
        fairness_report(model, rows, target="approved", sensitive="gender")
    with pytest.raises(GovernanceError, match="is the target"):
        fairness_report(model, rows, target="approved", sensitive="approved")
    train = _people(600, seed=1)
    with pytest.raises(HeldOutRowsError):
        fairness_report(model, train, target="approved", sensitive="group")


def test_only_two_class_classifiers_are_assessed() -> None:
    frame = _people(300, seed=4)
    data = frame.drop(columns=["approved", "group"]).assign(score=frame["income"] * 2)
    regressor = ModelTrainer().train(
        data, target="score", model="linear_regression",
        target_profile=TaskDetector().detect(data["score"], target_name="score"))
    with pytest.raises(GovernanceError, match="two-class"):
        fairness_report(regressor, data.assign(group="a"), target="score", sensitive="group")


# --------------------------------------------------------------------------- #
# Data card
# --------------------------------------------------------------------------- #


def _records(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "email": [f"person{i}@example.org" for i in range(n)],
        "salary": rng.normal(5000, 900, n).round(0),
        "city": rng.choice(["Riyadh", "Jeddah"], n),
        "joined": pd.date_range("2024-01-01", periods=n, freq="D"),
    })


def test_every_card_field_traces_to_the_profile_or_provenance() -> None:
    frame = _records()
    card = data_card(frame, name="staff")
    profile = DataProfiler().profile(frame).to_dict()
    assert card.fields()
    for field in card.fields():
        assert card_value(card.source, field.key) == field.value, field.key
        assert f"`{field.key}`" in card.markdown
        if field.key.startswith("profile/"):
            assert card_value({"profile": profile}, field.key) == field.value
    provenance = card.source["provenance"]
    assert provenance["dataset_fingerprint"].startswith("sha256/pandas-hash-v1:")
    assert provenance["environment"]["pandas"] == pd.__version__
    payload = json.loads(json.dumps(card.to_dict()))
    assert payload["schema"] == DATA_CARD_SCHEMA and payload["guidance"]["summary"]


def test_the_card_holds_no_raw_values_by_default() -> None:
    frame = _records()
    card = data_card(frame, name="staff")
    text = json.dumps(card.to_dict()) + card.markdown
    assert "@example.org" not in text and "person0" not in text
    salary = card.source["profile"]["column_profiles"][1]
    assert "minimum" not in salary["numeric"] and "histogram_bins" not in salary["numeric"]
    assert str(int(frame["salary"].max())) not in text
    assert "profile/column_profiles/1/numeric/maximum" in card.withheld
    assert "profile/column_profiles/0/dominant_value" in card.withheld
    assert "2024-01-01" not in text  # first timestamp withheld
    assert any("column name can be" in c for c in card.guidance.caveats)


def test_opting_out_of_redaction_shows_extremes_but_never_the_most_frequent_value() -> None:
    frame = _records()
    card = data_card(frame, redact_values=False)
    keys = {f.key: f.value for f in card.fields()}
    assert keys["profile/column_profiles/1/numeric/maximum"] == frame["salary"].max()
    assert all("dominant_value" not in k for k in keys)
    assert "@example.org" not in json.dumps(card.to_dict())
    assert any("redact_values=False" in c for c in card.guidance.caveats)


def test_a_profile_or_a_loaded_table_can_be_described(tmp_path) -> None:
    frame = _records()
    from_profile = data_card(DataProfiler().profile(frame))
    assert from_profile.source["provenance"]["dataset_fingerprint"] is None
    assert any("no dataset fingerprint" in c for c in from_profile.guidance.caveats)
    path = tmp_path / "staff.csv"
    frame.to_csv(path, index=False)
    card = data_card(load_table(path), name="staff.csv")
    assert card_value(card.source, "provenance/load/format") == "csv"
    assert any(f.key == "provenance/load/format" for f in card.fields())
    with pytest.raises(GovernanceError):
        data_card([1, 2, 3])
    with pytest.raises(GovernanceError):
        data_card(frame, load_metadata="file.csv")
    pd.testing.assert_frame_equal(frame, _records())
