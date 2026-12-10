"""G2-INT-01 (W9): the DatasetReference / TensorBatch protocols and alignment by sample id.

Protocol conformance with duck-typed objects that import nothing from this
library, value checks with typed refusals, alignment, folds drawn once over
sample ids, split consistency, no mutation and determinism.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from aidatasetkit.core.exceptions import AlignmentError, InteropError
from aidatasetkit.deep import batch_targets, flatten_batch
from aidatasetkit.interop import (
    ArrayBatch,
    DatasetRef,
    DatasetReference,
    TensorBatch,
    align_samples,
    check_dataset_reference,
    check_sample_ids,
    check_split_consistency,
    check_tensor_batch,
    split_by_sample,
)


class ForeignBatch:
    """What another library might hand over: no import of aidatasetkit."""

    def __init__(self, values: np.ndarray, ids: list[str]) -> None:
        self._values = values
        self.sample_ids = ids

    @property
    def shape(self) -> tuple[int, ...]:
        return self._values.shape

    @property
    def dtype(self) -> Any:
        return self._values.dtype

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return self._values if dtype is None else self._values.astype(dtype)


@dataclass(frozen=True)
class ForeignReference:
    id: str = "other.records"
    version: str = "3.2.1"
    fingerprint: str = "f" * 64
    modality: str = "image"
    sample_id_column: str = "image_id"


def _ids(n: int, prefix: str = "s") -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(n)]


# --------------------------------------------------------------------------- #
# Protocols
# --------------------------------------------------------------------------- #


def test_foreign_objects_satisfy_the_protocols() -> None:
    batch = ForeignBatch(np.zeros((3, 2, 2), dtype=np.uint8), _ids(3))
    assert isinstance(batch, TensorBatch)
    assert isinstance(ForeignReference(), DatasetReference)
    values = check_tensor_batch(batch)
    assert values.shape == (3, 2, 2)
    check_dataset_reference(ForeignReference())


def test_the_ready_made_classes_satisfy_the_protocols() -> None:
    batch = ArrayBatch(np.arange(12).reshape(3, 4), tuple(_ids(3)))
    reference = DatasetRef("fake.images", "1", "a" * 64, "image", "sample_id")
    assert isinstance(batch, TensorBatch) and isinstance(reference, DatasetReference)
    assert batch.shape == (3, 4) and len(batch) == 3
    assert np.asarray(batch, dtype=np.float32).dtype == np.float32
    assert json.loads(json.dumps(reference.to_dict()))["modality"] == "image"


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (object(), "needs 'shape'"),
        (ForeignBatch(np.zeros((3, 2)), _ids(2)), "3 sample"),
        (ForeignBatch(np.zeros((2, 2)), ["a", "a"]), "repeat"),
        (ForeignBatch(np.zeros((2, 2)), ["a", ""]), "non-empty string"),
        (ForeignBatch(np.zeros((2, 2)), "ab"), "not one string"),  # type: ignore[arg-type]
    ],
)
def test_batch_refusals(batch: Any, message: str) -> None:
    with pytest.raises(InteropError, match=message):
        check_tensor_batch(batch)


def test_a_batch_whose_array_disagrees_with_its_declaration_is_refused() -> None:
    class Liar(ForeignBatch):
        @property
        def shape(self) -> tuple[int, ...]:
            return (5, 2)

    with pytest.raises(InteropError, match="declares shape"):
        check_tensor_batch(Liar(np.zeros((2, 2)), _ids(2)))

    class WrongType(ForeignBatch):
        @property
        def dtype(self) -> Any:
            return np.float64

    with pytest.raises(InteropError, match="declares dtype"):
        check_tensor_batch(WrongType(np.zeros((2, 2), dtype=np.float32), _ids(2)))


@pytest.mark.parametrize(
    ("change", "message"),
    [({"id": ""}, "'id'"), ({"modality": "Image!"}, "lower-case identifier"),
     ({"fingerprint": None}, "'fingerprint'")],
)
def test_reference_refusals(change: dict[str, Any], message: str) -> None:
    with pytest.raises(InteropError, match=message):
        check_dataset_reference(ForeignReference(**change))
    with pytest.raises(InteropError, match=message):
        DatasetRef(**{**ForeignReference().__dict__, **change})


def test_array_batch_copies_and_freezes_its_values() -> None:
    source = np.ones((2, 3))
    batch = ArrayBatch(source, ("a", "b"))
    source[:] = 7
    assert np.asarray(batch).max() == 1.0
    with pytest.raises(ValueError):
        np.asarray(batch)[0, 0] = 5
    with pytest.raises(InteropError, match="numbers"):
        ArrayBatch(np.array([["x"], ["y"]]), ("a", "b"))
    with pytest.raises(InteropError, match="2 sample"):
        ArrayBatch(np.ones((2, 3)), ("a",))


def test_check_sample_ids_returns_a_tuple_of_text() -> None:
    assert check_sample_ids(["a", "b"]) == ("a", "b")
    with pytest.raises(InteropError, match="position"):
        check_sample_ids(["a", 3])


# --------------------------------------------------------------------------- #
# deep consumes a TensorBatch
# --------------------------------------------------------------------------- #


def test_flatten_batch_gives_float32_rows_without_touching_the_batch() -> None:
    values = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
    batch = ForeignBatch(values.copy(), ["x", "y"])
    flat = flatten_batch(batch, reference=ForeignReference())
    assert flat.shape == (2, 48) and flat.dtype == np.float32 and flat.flags.c_contiguous
    np.testing.assert_array_equal(flat[1], values[1].reshape(-1).astype(np.float32))
    flat[:] = 0
    np.testing.assert_array_equal(np.asarray(batch), values)
    assert flatten_batch(ArrayBatch(np.arange(3.0), ("a", "b", "c"))).shape == (3, 1)


@pytest.mark.parametrize(
    ("values", "message"),
    [(np.array([[np.nan, 1.0]]), "NaN or infinite"),
     (np.array([[1 + 2j, 1.0]]), "Complex"),
     (np.array([["a", "b"]]), "numeric"),
     (np.zeros((1, 0)), "no values")],
)
def test_flatten_batch_refusals(values: np.ndarray, message: str) -> None:
    with pytest.raises(InteropError, match=message):
        flatten_batch(ForeignBatch(values, ["a"]))


def test_flatten_batch_checks_the_reference() -> None:
    batch = ForeignBatch(np.zeros((1, 2)), ["a"])
    with pytest.raises(InteropError, match="modality"):
        flatten_batch(batch, reference=ForeignReference(modality=""))


def test_batch_targets_follow_the_batch_order() -> None:
    batch = ForeignBatch(np.zeros((3, 1)), ["c", "a", "b"])
    labels = {"a": 1, "b": 2, "c": 3, "d": 4}
    np.testing.assert_array_equal(batch_targets(batch, labels), [3, 1, 2])
    with pytest.raises(InteropError, match="no label"):
        batch_targets(batch, {"a": 1})


# --------------------------------------------------------------------------- #
# Alignment, folds and split consistency
# --------------------------------------------------------------------------- #


def _two_modalities() -> tuple[ForeignBatch, list[str]]:
    image_ids = _ids(10)
    text_ids = list(reversed(_ids(12)))[1:]  # s010 .. s000 without s011, reversed
    images = ForeignBatch(np.arange(10, dtype=np.float64)[:, None], image_ids)
    return images, text_ids


def test_alignment_keeps_shared_ids_in_one_order() -> None:
    images, text_ids = _two_modalities()
    alignment = align_samples({"image": images, "text": text_ids})
    assert alignment.sample_ids == tuple(_ids(10))
    assert alignment.unmatched == {"image": 0, "text": 1}
    reordered = alignment.take("text", np.array(text_ids))
    assert tuple(reordered) == alignment.sample_ids
    assert tuple(alignment.take("image", images)[:, 0]) == tuple(range(10))
    payload = json.loads(json.dumps(alignment.to_dict()))
    assert payload["aligned_samples"] == 10 and payload["guidance"]["summary"]


@pytest.mark.parametrize(
    ("sources", "kwargs", "message"),
    [
        ({"image": ["a"]}, {}, "at least two"),
        ({"image": ["a", "a"], "text": ["a"]}, {}, "repeat"),
        ({"image": ["a"], "text": ["b"]}, {}, "No sample id is shared"),
        ({"image": ["a", "b"], "text": ["a"]}, {"require_complete": True}, "missing"),
        ({"image": {"a": 1}, "text": ["a"]}, {}, "not a mapping"),
    ],
)
def test_alignment_refusals(sources: Any, kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(InteropError, match=message):
        align_samples(sources, **kwargs)


def test_take_refuses_values_of_another_length() -> None:
    images, text_ids = _two_modalities()
    alignment = align_samples({"image": images, "text": text_ids})
    with pytest.raises(AlignmentError, match="11 samples"):
        alignment.take("text", np.zeros(5))
    with pytest.raises(AlignmentError, match="Unknown modality"):
        alignment.take("audio", np.zeros(5))


def test_folds_are_drawn_once_and_shared_by_every_modality() -> None:
    images, text_ids = _two_modalities()
    alignment = align_samples({"image": images, "text": text_ids})
    groups = {s: f"g{int(s[1:]) // 2}" for s in alignment.sample_ids}
    folds = split_by_sample(alignment, groups=groups, n_splits=5)
    assert folds.strategy == "group_kfold" and folds.group_aware
    seen: list[str] = []
    for fold in range(5):
        evaluate = folds.sample_ids(fold)
        train = folds.sample_ids(fold, side="train")
        assert not set(evaluate) & set(train)
        assert not {groups[s] for s in evaluate} & {groups[s] for s in train}
        for modality, ids in (("image", images.sample_ids), ("text", text_ids)):
            train_pos, eval_pos = folds.positions(modality, fold)
            assert {ids[p] for p in eval_pos} == set(evaluate)
            assert {ids[p] for p in train_pos} == set(train)
        seen.extend(evaluate)
    assert sorted(seen) == sorted(alignment.sample_ids)
    assert json.loads(json.dumps(folds.to_dict()))["evaluation_fold_sizes"] == [2] * 5


def test_folds_without_groups_are_seeded_and_say_so() -> None:
    images, text_ids = _two_modalities()
    alignment = align_samples({"image": images, "text": text_ids})
    first = split_by_sample(alignment, n_splits=3, random_state=3)
    second = split_by_sample(alignment, n_splits=3, random_state=3)
    np.testing.assert_array_equal(first.fold_of, second.fold_of)
    assert first.strategy == "kfold" and not first.group_aware
    assert any("No groups" in c for c in first.guidance.caveats)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"n_splits": 1}, "n_splits"), ({"n_splits": 11}, "cannot fill"),
     ({"groups": {"s000": "g"}}, "have no group"),
     ({"groups": {s: "same" for s in _ids(10)}, "n_splits": 2}, "1 group")],
)
def test_fold_refusals(kwargs: dict[str, Any], message: str) -> None:
    images, text_ids = _two_modalities()
    alignment = align_samples({"image": images, "text": text_ids})
    with pytest.raises(AlignmentError, match=message):
        split_by_sample(alignment, **kwargs)
    folds = split_by_sample(alignment, n_splits=2)
    with pytest.raises(AlignmentError, match="fold must be"):
        folds.sample_ids(2)
    with pytest.raises(AlignmentError, match="side"):
        folds.sample_ids(0, side="test")


def test_split_consistency_finds_samples_and_groups_on_two_sides() -> None:
    assignments = {
        "image": {"s1": "train", "s2": "train", "s3": "test", "s4": ""},
        "text": {"s1": "train", "s2": "test", "s3": "test"},
    }
    groups = {"s1": "g1", "s2": "g2", "s3": "g1", "s4": "g3"}
    report = check_split_consistency(assignments, groups=groups)
    assert not report.consistent
    assert report.conflicting_samples == 1 and dict(report.conflict_examples) == {
        "s2": {"image": "train", "text": "test"}}
    assert report.groups_across_splits == 2
    assert dict(report.group_examples) == {"g1": ("test", "train"), "g2": ("test", "train")}
    with pytest.raises(AlignmentError, match="Inconsistent"):
        report.raise_if_inconsistent()
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["consistent"] is False and payload["guidance"]["next_steps"]


def test_split_consistency_passes_a_consistent_assignment() -> None:
    assignments = {"image": {"s1": "train", "s2": "test"}, "audio": {"s1": "train"}}
    report = check_split_consistency(assignments, groups={"s1": "g1", "s2": "g2"})
    assert report.consistent and report.samples == 2 and report.groups == 2
    report.raise_if_inconsistent()
    with pytest.raises(AlignmentError):
        check_split_consistency({})
    with pytest.raises(AlignmentError, match="map sample ids"):
        check_split_consistency({"image": ["s1"]})  # type: ignore[dict-item]
