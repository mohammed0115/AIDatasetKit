"""G2-LIF-03/04: input signature checks and chunked prediction (no skops needed).

The signature comes from what training recorded about its columns; every
inference frame is checked against it before any row reaches the model, and
chunked predictions equal one-shot predictions from the library's single
inference path (``prediction.predict_frame``).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    InputSignatureError,
    MissingDependencyError,
    ModelArtifactError,
    PredictionValidationError,
    RowLimitError,
    ValidationTypeError,
)
from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.lifecycle import (
    BATCH_PREDICTION_SCHEMA,
    SIGNATURE_REPORT_SCHEMA,
    check_frame,
    predict_batch,
    save_model,
    signature_from_training,
)
from aidatasetkit.prediction import predict_frame
from aidatasetkit.preprocessing.types import FeatureAction, FeatureDecision, FeatureRole
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult
from aidatasetkit.training.inputs import MAX_LISTED_CATEGORIES


#: Chunked and one-shot outputs are compared with this tolerance: a BLAS routine
#: may block rows differently for a different batch size, which moves the last
#: bit of a float (measured: at most 1 ulp, about 1e-16). Labels must be equal.
CLOSE = {"rtol": 1e-12, "atol": 1e-14}


def _churn(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "customer": [f"c{i:04d}" for i in range(n)],
        "tenure": rng.normal(30, 10, n),
        "spend": rng.normal(100, 20, n),
        "city": rng.choice(["riyadh", "jeddah", "dammam"], n),
        "constant": 1,
    })
    score = -(frame["tenure"] - 30) / 10 + (frame["city"] == "riyadh") + rng.normal(0, 0.5, n)
    frame["churn"] = np.where(score > 0.3, "yes", "no")
    return frame


def _fit(frame: pd.DataFrame, target: str = "churn", model: str = "logistic_regression",
         positive: object = "yes") -> TrainingResult:
    options = {} if positive is None else {"positive_label": positive}
    profile = TaskDetector().detect(frame[target], target_name=target, **options)
    return ModelTrainer().train(frame, target=target, model=model, target_profile=profile)


@pytest.fixture(scope="module")
def trained() -> tuple[TrainingResult, pd.DataFrame, pd.DataFrame]:
    frame = _churn()
    train, held = frame.iloc[:160].reset_index(drop=True), frame.iloc[160:].reset_index(drop=True)
    return _fit(train), train, held


# --------------------------------------------------------------------------- #
# What training records
# --------------------------------------------------------------------------- #


def test_training_records_each_column_without_its_rows(trained) -> None:
    result, train, _ = trained
    profile = {entry.name: entry for entry in result.input_profile}
    assert list(profile) == [c for c in train.columns if c != "churn"]
    assert profile["tenure"].kind == "numeric"
    assert profile["tenure"].minimum == pytest.approx(train["tenure"].min(), abs=0, rel=0)
    assert profile["tenure"].maximum == train["tenure"].max()
    assert profile["city"].kind == "categorical"
    assert profile["city"].categories == ("dammam", "jeddah", "riyadh")
    assert profile["customer"].kind == "unused" and profile["customer"].categories is None
    assert profile["constant"].kind == "unused"
    assert "input_profile" not in result.to_dict()


def test_a_long_category_list_is_counted_not_copied() -> None:
    rng = np.random.default_rng(1)
    n = 3 * MAX_LISTED_CATEGORIES
    frame = pd.DataFrame({
        "code": [f"k{i % (MAX_LISTED_CATEGORIES + 50)}" for i in range(n)],
        "x": rng.normal(size=n),
    })
    frame["y"] = np.where(frame["x"] > 0, "a", "b")
    from aidatasetkit.preprocessing import PreprocessingConfig

    profile = TaskDetector().detect(frame["y"], target_name="y")
    result = ModelTrainer(
        preprocessing_config=PreprocessingConfig(nominal_features=("code",),
                                                 high_cardinality_policy="onehot")
    ).train(frame, target="y", model="logistic_regression", target_profile=profile)
    entry = next(e for e in result.input_profile if e.name == "code")
    assert entry.kind == "categorical"
    assert entry.categories is None and entry.category_count == MAX_LISTED_CATEGORIES + 50


def test_the_plan_keeps_its_enum_members_through_state_round_trips(trained) -> None:
    plan = trained[0].preprocessor.plan
    assert copy.deepcopy(plan) == plan
    assert copy.deepcopy(plan).fingerprint == plan.fingerprint
    decision = FeatureDecision.__new__(FeatureDecision)
    decision.__setstate__(["tenure", "numeric", "include", "code", "reason", (), False, {}])
    assert decision.action is FeatureAction.INCLUDE and decision.role is FeatureRole.NUMERIC
    rebuilt = type(plan).__new__(type(plan))
    state = [getattr(plan, name) for name in type(plan).__dataclass_fields__]
    state[3] = {key: (str(value) if isinstance(value, str) else value)
                for key, value in plan.config.items()}
    rebuilt.__setstate__(state)
    assert rebuilt.fingerprint == plan.fingerprint


# --------------------------------------------------------------------------- #
# Signature checks (G2-LIF-03)
# --------------------------------------------------------------------------- #


def test_missing_columns_are_refused_with_the_whole_list(trained) -> None:
    result, _, held = trained
    signature = signature_from_training(result)
    with pytest.raises(InputSignatureError) as caught:
        check_frame(signature, held.drop(columns=["tenure", "city"]))
    assert "['tenure', 'city']" in str(caught.value)
    with pytest.raises(InputSignatureError):
        predict_batch(result, held.drop(columns=["spend"]))


def test_extra_and_target_columns_are_ignored_and_unused_columns_may_be_absent(trained) -> None:
    result, _, held = trained
    rows = held.drop(columns=["customer", "constant"]).assign(note="x", score=1.0)
    batch = predict_batch(result, rows)
    report = batch.signature
    assert report.extra_columns == ("note", "score")
    assert report.target_present
    assert report.absent_unused == ("customer", "constant")
    expected = predict_frame(result, held).predictions
    assert np.array_equal(batch.predictions, expected)


def test_numbers_stored_as_text_are_parsed_by_the_stated_rule(trained) -> None:
    result, _, held = trained
    as_text = held.assign(tenure=held["tenure"].map(repr))
    before = as_text.copy()
    batch = predict_batch(result, as_text, with_probabilities=True)
    assert as_text.equals(before) and (as_text.dtypes == before.dtypes).all()
    assert [c[0] for c in batch.signature.coerced] == ["tenure"]
    assert "to_numeric" in batch.signature.coerced[0][3]
    reference = predict_frame(result, held, with_probabilities=True)
    assert np.array_equal(batch.predictions, reference.predictions)
    np.testing.assert_allclose(batch.probabilities.to_numpy(),
                               reference.probabilities.to_numpy(), **CLOSE)


def test_text_that_is_not_a_number_and_timestamps_are_refused(trained) -> None:
    result, _, held = trained
    broken = held.assign(tenure=held["tenure"].astype(object))
    broken.loc[3, "tenure"] = "twelve"
    with pytest.raises(InputSignatureError, match="twelve"):
        predict_batch(result, broken)
    stamped = held.assign(tenure=pd.Timestamp("2026-01-01"))
    with pytest.raises(InputSignatureError, match="timestamps"):
        predict_batch(result, stamped)


def test_out_of_range_unseen_and_new_missing_values_are_counted_not_refused(trained) -> None:
    result, train, held = trained
    rows = held.copy()
    for column in ("tenure", "spend"):
        rows[column] = rows[column].clip(train[column].min(), train[column].max())
    rows.loc[0, "tenure"] = train["tenure"].max() + 50
    rows.loc[1, "tenure"] = train["tenure"].min() - 50
    rows.loc[1, "spend"] = train["spend"].max() + 1
    rows.loc[2, "city"] = "mecca"
    rows.loc[3, "city"] = "mecca"
    rows.loc[4, "city"] = "abha"
    rows.loc[5, "spend"] = np.nan
    batch = predict_batch(result, rows, chunk_size=7)
    report = batch.signature
    assert report.rows_out_of_range == 2
    assert {c: (lo, hi) for c, lo, hi in report.out_of_range} == {
        "tenure": (1, 1), "spend": (0, 1),
    }
    assert report.unseen_categories == (("city", 3, 2, ("abha", "mecca")),)
    assert report.new_missing == (("spend", 1),)
    assert batch.row_count == len(rows)
    assert any("outside the training range: 2 of" in c for c in batch.guidance.caveats)
    assert "Inputs outside the training range: 2 row(s)" in batch.guidance.summary
    natural = predict_batch(result, held)
    expected = int(sum(
        ((held[c] < train[c].min()) | (held[c] > train[c].max())) for c in ("tenure", "spend")
    ).astype(bool).sum())
    assert natural.signature.rows_out_of_range == expected


# --------------------------------------------------------------------------- #
# Batch inference (G2-LIF-04)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", [1, 7, 33, 80, 1000])
def test_chunked_predictions_equal_one_shot_predictions(trained, chunk_size: int) -> None:
    result, _, held = trained
    one_shot = predict_frame(result, held, id_column="customer", with_probabilities=True)
    batch = predict_batch(result, held, chunk_size=chunk_size, id_column="customer",
                          with_probabilities=True)
    assert batch.chunk_count == -(-len(held) // chunk_size)
    assert np.array_equal(batch.predictions, one_shot.predictions)
    assert np.array_equal(batch.ids, one_shot.ids)
    np.testing.assert_allclose(batch.probabilities.to_numpy(),
                               one_shot.probabilities.to_numpy(), **CLOSE)
    assert list(batch.probabilities.columns) == list(one_shot.probabilities.columns)
    whole = predict_batch(result, held, chunk_size=len(held))
    assert batch.signature.to_dict() == whole.signature.to_dict()


def test_regression_chunks_equal_one_shot() -> None:
    frame = _churn().drop(columns=["churn"])
    frame["value"] = 3 * frame["tenure"] - frame["spend"] + 5
    result = _fit(frame.iloc[:150], target="value", model="ridge_regression", positive=None)
    held = frame.iloc[150:]
    batch = predict_batch(result, held, chunk_size=11)
    np.testing.assert_allclose(batch.predictions, predict_frame(result, held).predictions,
                               **CLOSE)
    assert batch.probabilities is None


def test_an_iterable_of_frames_and_a_csv_path_are_accepted(trained, tmp_path: Path) -> None:
    result, _, held = trained
    pieces = [held.iloc[:25], held.iloc[25:26], held.iloc[26:0], held.iloc[26:]]
    from_pieces = predict_batch(result, iter(pieces), chunk_size=10)
    assert np.array_equal(from_pieces.predictions, predict_frame(result, held).predictions)
    path = tmp_path / "rows.csv"
    held.to_csv(path, index=False)
    from_file = predict_batch(result, path, chunk_size=9, with_probabilities=True)
    reference = predict_frame(result, load_table(path).frame, with_probabilities=True)
    assert np.array_equal(from_file.predictions, reference.predictions)
    np.testing.assert_allclose(from_file.probabilities.to_numpy(),
                               reference.probabilities.to_numpy(), **CLOSE)


def test_a_file_is_read_within_the_ingestion_limits(trained, tmp_path: Path) -> None:
    result, _, held = trained
    path = tmp_path / "rows.csv"
    held.to_csv(path, index=False)
    with pytest.raises(RowLimitError):
        predict_batch(result, path, limits=IngestionLimits(max_rows=5))


@pytest.mark.parametrize(
    ("rows", "chunk_size", "error"),
    [
        ("rows.csv", 10, ValidationTypeError),
        (pd.DataFrame(), 10, PredictionValidationError),
        ([{"tenure": 1}], 10, ValidationTypeError),
        (42, 10, ValidationTypeError),
        (None, 0, ValidationTypeError),
        (None, True, ValidationTypeError),
    ],
)
def test_bad_rows_and_chunk_sizes_are_refused(trained, rows, chunk_size, error) -> None:
    result, _, held = trained
    with pytest.raises(error):
        predict_batch(result, held if rows is None else rows, chunk_size=chunk_size)


def test_a_result_without_an_input_description_is_refused(trained) -> None:
    import dataclasses

    result = dataclasses.replace(trained[0], input_profile=())
    with pytest.raises(ModelArtifactError, match="no description"):
        predict_batch(result, trained[2])
    with pytest.raises(ModelArtifactError):
        predict_batch(object(), trained[2])


def test_reports_are_json_records_with_guidance(trained) -> None:
    result, _, held = trained
    batch = predict_batch(result, held)
    payload = json.loads(json.dumps(batch.to_dict()))
    assert payload["schema"] == BATCH_PREDICTION_SCHEMA
    assert payload["signature"]["schema"] == SIGNATURE_REPORT_SCHEMA
    assert payload["guidance"]["summary"] and payload["signature"]["guidance"]["summary"]
    frame = batch.to_frame()
    assert list(frame.columns)[:1] == ["prediction"] and len(frame) == len(held)


def test_saving_without_skops_names_the_extra(trained, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "skops", None)
    monkeypatch.setitem(sys.modules, "skops.io", None)
    with pytest.raises(MissingDependencyError, match=r"aidatasetkit\[persistence\]") as caught:
        save_model(trained[0], tmp_path / "model")
    assert "pickle" in str(caught.value)
    assert not (tmp_path / "model").exists()
