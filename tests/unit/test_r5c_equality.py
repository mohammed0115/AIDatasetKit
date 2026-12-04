"""R5-C: values and labels that Python treats as equal are never merged silently.

NEW-R5B-001 (policy D-064): ``True == 1`` and ``False == 0``, so a dict,
``value_counts`` or ``groupby`` counts them as one value. A bool is never the
same category as a number. Results keyed by value in a dict (``FrequencyTable``,
``TaskDetector`` class counts, ``multi_value_frequencies`` denominators) cannot
hold both keys, so they refuse; ``group_aggregate`` returns a frame and keeps
them as separate groups. Numbers of different types that are equal (``1`` and
``1.0``) are one numeric value and merge, as documented.

NEW-R5B-002: categorical segments are text labels, so ``0`` and ``"0"`` are
refused; ``deterministic_score`` records zero-filled counts by real label.

NEW-R5B-003: ``compare_datasets`` matches columns by text, so labels sharing a
text form are refused with a library error, never a raw ``KeyError``.

Oracle: plain Python, ``collections.Counter`` keyed by ``(type is bool, value)``
(D-064), computed from the input directly.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import AIDatasetKitError, SchemaError, ValidationError
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.segmentation import assign_categorical_segments, deterministic_score
from aidatasetkit.statistics.frequency import FrequencyTable, bool_number_overlap
from aidatasetkit.transform import apply_transform, group_aggregate_operation, multi_value_frequencies
from aidatasetkit.trends import compare_datasets


def _key(value: Any) -> tuple[bool, Any]:
    """D-064 identity: a bool never equals a number; 1 and 1.0 are one number."""
    return (isinstance(value, (bool, np.bool_)), value)


def _oracle_counts(values: list[Any]) -> Counter[tuple[bool, Any]]:
    return Counter(_key(v) for v in values)


def _keyed(mapping: dict[Any, int]) -> Counter[tuple[bool, Any]]:
    return Counter({_key(k): v for k, v in mapping.items()})


MIXED_CASES = [
    pytest.param([1, True, 1, True, 0], id="1-True"),
    pytest.param([0, False, 0, 2], id="0-False"),
    pytest.param([np.True_, np.int64(1), 3], id="numpy-bool-int"),
    pytest.param([True, 1.0, 2.5], id="True-1.0"),
    pytest.param([True, Decimal(1), "a"], id="True-Decimal-text"),
]

SAFE_CASES = [
    pytest.param([True, 2, 3, True], id="True-2"),
    pytest.param([True, False, True], id="bools"),
    pytest.param([1, 2, 2, 3], id="ints"),
    pytest.param([True, "1", "1"], id="True-text"),
]


# --------------------------------------------------------------------------- #
# The shared detector.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("values", MIXED_CASES)
def test_overlap_detects_bool_equal_to_number(values: list[Any]) -> None:
    series = pd.Series(values, dtype=object)
    expected = {bool(v) for v in values if isinstance(v, (bool, np.bool_))} & {
        flag for flag in (False, True)
        for v in values
        if not isinstance(v, (bool, np.bool_, str)) and v == int(flag)
    }
    assert bool_number_overlap(series) == expected and expected


@pytest.mark.parametrize("values", SAFE_CASES)
def test_overlap_empty_without_equal_pair(values: list[Any]) -> None:
    assert bool_number_overlap(pd.Series(values, dtype=object)) == frozenset()


def test_overlap_ignores_typed_columns() -> None:
    assert bool_number_overlap(pd.Series([True, False])) == frozenset()
    assert bool_number_overlap(pd.Series([1, 0])) == frozenset()
    assert bool_number_overlap(pd.Series([1, True, None], dtype=object)) == {True}


# --------------------------------------------------------------------------- #
# FrequencyTable.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("values", MIXED_CASES)
def test_frequency_table_refuses_bool_and_equal_number(values: list[Any]) -> None:
    with pytest.raises(ValidationError, match="boolean and a number equal to it"):
        FrequencyTable(values)
    with pytest.raises(ValidationError):
        FrequencyTable(pd.Series(values, dtype=object))


@pytest.mark.parametrize("values", SAFE_CASES)
def test_frequency_table_counts_match_oracle(values: list[Any]) -> None:
    assert _keyed(FrequencyTable(values).counts()) == _oracle_counts(values)


def test_frequency_table_merges_one_and_one_float() -> None:
    """D-064: 1 and 1.0 are one numeric value (documented)."""
    table = FrequencyTable(pd.Series([1, 1.0, 2], dtype=object))
    assert table.counts() == {1: 2, 2: 1}


def test_frequency_table_refusal_with_missing_included() -> None:
    with pytest.raises(ValidationError):
        FrequencyTable(pd.Series([1, True, None], dtype=object), nan_policy="include")


# --------------------------------------------------------------------------- #
# TaskDetector.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("values", [[1, True, 1, True, 0], [0, False, 1, 0, False, 1]])
def test_task_detector_refuses_bool_and_number_classes(values: list[Any]) -> None:
    with pytest.raises(ValidationError, match="classification target"):
        TaskDetector().detect(pd.Series(values, dtype=object, name="y"))
    with pytest.raises(ValidationError):
        TaskDetector().detect(pd.Series(values, dtype=object), hint="classification")


@pytest.mark.parametrize(
    "values",
    [[True, False, True, False], [0, 1, 0, 1, 1], ["a", "b", "a"], [True, "x", True, "x"]],
)
def test_task_detector_class_counts_match_oracle(values: list[Any]) -> None:
    profile = TaskDetector().detect(pd.Series(values, dtype=object, name="y"))
    assert _keyed(dict(profile.class_counts or {})) == _oracle_counts(values)


def test_task_detector_merges_one_and_one_float() -> None:
    profile = TaskDetector().detect(pd.Series([0, 1, 1.0, 0], dtype=object, name="y"))
    assert dict(profile.class_counts or {}) == {0: 2, 1: 2}


# --------------------------------------------------------------------------- #
# multi_value_frequencies(by=).
# --------------------------------------------------------------------------- #


def _mv_frame(groups: list[Any]) -> pd.DataFrame:
    tags = ["a;b", "a", "b", "a;c", "c"][: len(groups)]
    return pd.DataFrame({"s": tags, "g": pd.Series(groups, dtype=object)})


@pytest.mark.parametrize("groups", [[1, True, 1, True, 0], [0, False, 2, 0, 2]])
def test_multi_value_refuses_bool_and_number_groups(groups: list[Any]) -> None:
    with pytest.raises(ValidationError, match="Grouping column 'g'"):
        multi_value_frequencies(_mv_frame(groups), "s", by="g")


@pytest.mark.parametrize("groups", [[True, 2, True, 2, 3], [True, False, True, "x", "x"]])
def test_multi_value_denominators_match_oracle(groups: list[Any]) -> None:
    result = multi_value_frequencies(_mv_frame(groups), "s", by="g")
    assert _keyed(dict(result.denominators)) == _oracle_counts(groups)


def test_multi_value_ungrouped_unchanged() -> None:
    result = multi_value_frequencies(_mv_frame([1, True, 1, True, 0]), "s")
    assert dict(result.denominators) == {None: 5}


# --------------------------------------------------------------------------- #
# group_aggregate: separate groups, by the oracle.
# --------------------------------------------------------------------------- #


def _aggregate(frame: pd.DataFrame, keys: list[str], **params: Any) -> pd.DataFrame:
    aggs = [{"column": "v", "fn": "sum", "name": "t"}, {"column": "v", "fn": "count", "name": "n"}]
    return apply_transform(frame, group_aggregate_operation(keys, aggs, **params)).frame


def _oracle_sums(keys: list[tuple[Any, ...]], values: list[float]) -> dict[Any, tuple[float, int]]:
    sums: dict[Any, float] = defaultdict(float)
    counts: Counter[Any] = Counter()
    for key, value in zip(keys, values):
        ident = tuple(_key(k) for k in key)
        sums[ident] += value
        counts[ident] += 1
    return {k: (sums[k], counts[k]) for k in counts}


@pytest.mark.parametrize("values", MIXED_CASES + SAFE_CASES)
def test_group_aggregate_one_key_matches_oracle(values: list[Any]) -> None:
    v = [float(i + 1) for i in range(len(values))]
    frame = pd.DataFrame({"k": pd.Series(values, dtype=object), "v": v})
    out = _aggregate(frame, ["k"])
    got = {(_key(k),): (float(t), int(n)) for k, t, n in zip(out["k"], out["t"], out["n"])}
    oracle = {k: v for k, v in _oracle_sums([(x,) for x in values], v).items()}
    # 1 and 1.0 (and numpy scalars) are one number, as in the oracle's dict.
    assert got == oracle
    assert len(out) == len(oracle)


def test_group_aggregate_keeps_bools_as_bools_in_first_appearance_order() -> None:
    frame = pd.DataFrame({"k": pd.Series([1, True, 0, False, 1], dtype=object),
                          "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = _aggregate(frame, ["k"])
    assert [(type(k), k) for k in out["k"]] == [(int, 1), (bool, True), (int, 0), (bool, False)]
    assert out["t"].tolist() == [6.0, 2.0, 3.0, 4.0]


def test_group_aggregate_two_keys_and_missing_key_matches_oracle() -> None:
    k1 = [1, True, 1, True, None, 1.0]
    k2 = ["a", "a", "b", "a", "a", "a"]
    v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    frame = pd.DataFrame({"k1": pd.Series(k1, dtype=object), "k2": k2, "v": v})
    out = _aggregate(frame, ["k1", "k2"])
    got = {}
    for a, b, t, n in zip(out["k1"], out["k2"], out["t"], out["n"]):
        a = None if pd.isna(a) else a
        got[(_key(a), _key(b))] = (float(t), int(n))
    assert got == _oracle_sums(list(zip(k1, k2)), v)
    dropped = _aggregate(frame, ["k1", "k2"], missing_groups="drop")
    assert len(dropped) == len(out) - 1


def test_group_aggregate_can_aggregate_the_key_column() -> None:
    frame = pd.DataFrame({"k": pd.Series([1, True, 1, True], dtype=object), "v": [1.0] * 4})
    out = apply_transform(frame, group_aggregate_operation(
        ["k"], [{"column": "k", "fn": "count", "name": "c"}])).frame
    assert out["c"].tolist() == [2, 2]


def test_group_aggregate_without_collision_matches_plain_groupby() -> None:
    frame = pd.DataFrame({"k": ["x", "y", "x", None], "v": [1.0, 2.0, 3.0, 4.0]})
    out = _aggregate(frame, ["k"])
    plain = frame.groupby("k", dropna=False, sort=False, observed=True)["v"].sum()
    assert out["t"].tolist() == plain.tolist()


# --------------------------------------------------------------------------- #
# NEW-R5B-002: segmentation.
# --------------------------------------------------------------------------- #


def test_categorical_segments_refuse_zero_and_text_zero() -> None:
    frame = pd.DataFrame({"k": pd.Series([0, "0", 0, "0", 1], dtype=object)})
    with pytest.raises(SchemaError, match="read the same as text"):
        assign_categorical_segments(frame, "k")


def test_categorical_segments_keep_one_and_true_apart() -> None:
    values = [1, True, 1, True, 0]
    frame = pd.DataFrame({"k": pd.Series(values, dtype=object)})
    sizes = dict(assign_categorical_segments(frame, "k").segment_sizes)
    assert sizes == {str(v): n for (_, v), n in _oracle_counts(values).items()}


@pytest.mark.parametrize(
    "values",
    [[1, np.int64(1), 2], ["a", np.str_("a"), "b"], [1.5, np.float64(1.5), None]],
)
def test_categorical_segments_equal_values_of_one_kind_still_one_segment(values: list[Any]) -> None:
    frame = pd.DataFrame({"k": pd.Series(values, dtype=object)})
    result = assign_categorical_segments(frame, "k")
    assert len(result.segment_sizes) == 2


def test_categorical_segments_typed_columns_unchanged() -> None:
    frame = pd.DataFrame({"k": [0, 1, 0, 2]})
    assert dict(assign_categorical_segments(frame, "k").segment_sizes) == {"0": 2, "1": 1, "2": 1}


def test_zero_filled_counts_keyed_by_real_label() -> None:
    frame = pd.DataFrame({0: [1.0, np.nan, np.nan], "0": [np.nan, 2.0, 3.0]})
    scored = deterministic_score(frame, {0: 1.0, "0": 2.0}, missing="zero")
    oracle = {label: int(frame[label].isna().sum()) for label in (0, "0")}
    assert scored.attrs["missing_values_treated_as_zero"] == oracle == {0: 2, "0": 1}
    assert scored["score"].tolist() == [1.0, 4.0, 6.0]


def test_zero_filled_counts_text_labels_unchanged() -> None:
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0]})
    scored = deterministic_score(frame, {"a": 1.0, "b": 1.0}, missing="zero")
    assert scored.attrs["missing_values_treated_as_zero"] == {"a": 1}


# --------------------------------------------------------------------------- #
# NEW-R5B-003: compare_datasets.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (pd.DataFrame({0: [1.0, 2.0]}), pd.DataFrame({"0": [5.0, 6.0]})),
        (pd.DataFrame({"0": [1.0, 2.0]}), pd.DataFrame({0: [5.0, 6.0]})),
        (pd.DataFrame({0: [1.0, 2.0], "0": [3.0, 4.0]}), pd.DataFrame({"a": [5.0, 6.0]})),
        (pd.DataFrame({True: [1.0]}), pd.DataFrame({"True": [1.0]})),
    ],
)
def test_compare_datasets_refuses_shared_text_labels(left: pd.DataFrame, right: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="matches columns by text") as caught:
        compare_datasets(left, right)
    assert isinstance(caught.value, AIDatasetKitError)
    assert not isinstance(caught.value, KeyError)


def test_compare_datasets_same_int_label_on_both_sides() -> None:
    left = pd.DataFrame({0: [1.0, 2.0], "a": [1.0, 1.0]})
    right = pd.DataFrame({0: [5.0, 7.0], "a": [2.0, 2.0]})
    result = compare_datasets(left, right)
    rows = result.frame.set_index("column")
    assert rows.loc["0", "A_value"] == pytest.approx(float(np.mean([1.0, 2.0])))
    assert rows.loc["0", "B_value"] == pytest.approx(float(np.mean([5.0, 7.0])))
    assert result.parameters["shared_column_count"] == 2


def test_compare_datasets_text_labels_unchanged() -> None:
    left = pd.DataFrame({"x": [1.0, 3.0], "only_l": [1.0, 1.0]})
    right = pd.DataFrame({"x": [2.0, 4.0], "only_r": [1.0, 1.0]})
    result = compare_datasets(left, right)
    assert result.parameters["only_left_columns"] == ["only_l"]
    assert result.parameters["only_right_columns"] == ["only_r"]
    assert result.frame.set_index("column").loc["x", "absolute_change"] == pytest.approx(1.0)
