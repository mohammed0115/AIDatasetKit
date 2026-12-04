"""R5-B label-collision sweep: RV4-001..003 and every site the sweep found.

Policy (R4-B ARCH-011, R4-C NEW-R4B-001, R5-B): distinct labels are never
merged silently. In-memory results are keyed by the real label; a JSON or
evidence mapping keyed by text refuses labels that share a text form (``0``
and ``"0"``) with a library error. Oracles are numpy / plain Python, computed
from the input directly.

``1`` and ``True`` are *equal* in Python, so dicts, ``value_counts`` and
``groupby`` treat them as one key. Where the library still merges them the
case is a recorded residual (NEW-R5B-001), marked ``xfail(strict=True)`` so a
fix shows up; likewise the segmentation and trends sites outside R5-B
ownership (NEW-R5B-002, NEW-R5B-003).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import AIDatasetKitError, SerializationError
from aidatasetkit.core.schema import detect_column_kinds
from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.builder import AuditBuilder
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.segmentation import assign_categorical_segments, deterministic_score
from aidatasetkit.statistics.frequency import FrequencyTable
from aidatasetkit.transform import apply_transform, group_aggregate_operation, multi_value_frequencies
from aidatasetkit.trends import compare_datasets
from aidatasetkit.visualization import VisualizationService
from aidatasetkit.visualization.preparation import ChartPreparer
from aidatasetkit.visualization.types import ChartSpec, ChartType, VisualizationReason

ZERO = pd.Series([0, "0", 0, "0", 1], dtype=object)  # 0 x2, "0" x2, 1 x1
ONE_TRUE = pd.Series([1, True, 1, True, 0], dtype=object)  # 1 x2, True x2, 0 x1


def _typed_counts(values: Any) -> Counter[tuple[str, str]]:
    """Plain-Python oracle: counts keyed by (type, text), so nothing merges."""
    return Counter((type(v).__name__, str(v)) for v in values)


# --------------------------------------------------------------------------- #
# RV4-001: facade.statistics keyed by the real label.
# --------------------------------------------------------------------------- #


def test_rv4_001_statistics_keeps_both_columns() -> None:
    frame = pd.DataFrame({0: [1.0, 2.0, 3.0], "0": [10.0, 20.0, 30.0]})
    stats = AIDataFacade(task="clustering").load(frame).statistics()
    assert list(stats) == [0, "0"]
    for label in (0, "0"):
        assert stats[label].mean == pytest.approx(float(np.mean(frame[label].to_numpy())))


def test_rv4_001_string_labels_unchanged() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [3.0, 5.0, 7.0]})
    stats = AIDataFacade(task="clustering").load(frame).statistics()
    assert {k: v.mean for k, v in stats.items()} == {"a": pytest.approx(7 / 3), "b": 5.0}


# --------------------------------------------------------------------------- #
# RV4-002: class counts are refused, not merged, in JSON and evidence.
# --------------------------------------------------------------------------- #


def _profile(classes: tuple[Any, ...], counts: dict[Any, int]) -> TargetProfile:
    total = sum(counts.values())
    return TargetProfile(
        task_type=TaskType.CLASSIFICATION, target_name="y", n_classes=len(classes),
        classes=classes, class_counts=counts,
        class_ratios={k: v / total for k, v in counts.items()},
    )


def test_rv4_002_to_dict_and_evidence_refuse_shared_text() -> None:
    profile = _profile((0, "0"), {0: 4, "0": 7})
    assert dict(profile.class_counts or {}) == {0: 4, "0": 7}  # in memory: both kept
    with pytest.raises(SerializationError, match="target.class_counts"):
        profile.to_dict()
    with pytest.raises(SerializationError, match="target.class_"):
        AuditBuilder._target_evidence(profile)


def test_rv4_002_distinct_text_unchanged() -> None:
    profile = _profile((0, 1), {0: 4, 1: 7})
    payload = profile.to_dict()
    assert payload["class_counts"] == {"0": 4, "1": 7}
    assert payload["class_ratios"] == {"0": 4 / 11, "1": 7 / 11}
    evidence = AuditBuilder._target_evidence(profile)
    assert evidence is not None
    assert evidence.class_labels == ("0", "1") and dict(evidence.class_counts) == {"0": 4, "1": 7}


# --------------------------------------------------------------------------- #
# RV4-003: chart categories.
# --------------------------------------------------------------------------- #


def _spec(chart: ChartType, *columns: Any) -> ChartSpec:
    return ChartSpec(chart_type=chart, columns=columns, title="t",
                     reason=VisualizationReason(code="t", message="t"))


def test_rv4_003_category_counts_refuse_shared_text() -> None:
    with pytest.raises(AIDatasetKitError, match="read the same"):
        ChartPreparer()._category_counts(ZERO)
    frame = pd.DataFrame({"k": ZERO, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
    service = VisualizationService()
    with pytest.raises(AIDatasetKitError, match="read the same"):
        service.prepare(frame, _spec(ChartType.BAR, "k"))


def test_rv4_003_one_and_true_stay_separate_bars() -> None:
    labels, counts, folded, total = ChartPreparer()._category_counts(ONE_TRUE)
    oracle = {text: n for (_, text), n in _typed_counts(ONE_TRUE).items()}
    assert dict(zip(labels, counts)) == oracle and total == 5 and folded == 0


def test_grouped_bar_keeps_one_and_true_apart() -> None:
    frame = pd.DataFrame({
        "seg": pd.Series(["a", "b", "a", "b", "a", "b"], dtype=object),
        "cls": pd.Series([1, True, 1, 0, True, 0], dtype=object),
    })
    service = VisualizationService()
    context = service.context(frame, target="cls")
    prepared = service.prepare(frame, _spec(ChartType.GROUPED_BAR, "seg", "cls"), context=context)
    oracle = Counter((str(s), str(c)) for s, c in zip(frame["seg"], frame["cls"]))
    assert sorted(prepared.data["class_labels"]) == ["0", "1", "True"]
    for label, row in zip(prepared.data["labels"], prepared.data["counts"], strict=True):
        assert row == [oracle[(label, cls)] for cls in prepared.data["class_labels"]]


def test_grouped_bar_refuses_target_with_shared_text() -> None:
    frame = pd.DataFrame({"seg": ["a", "b", "a", "b", "a"], "cls": ZERO})
    service = VisualizationService()
    context = service.context(frame, target="cls")
    with pytest.raises(AIDatasetKitError, match="read the same"):
        service.prepare(frame, _spec(ChartType.GROUPED_BAR, "seg", "cls"), context=context)


# --------------------------------------------------------------------------- #
# Sweep: every public entry point found, fed 0/"0" (and 1/True).
# --------------------------------------------------------------------------- #

_COLS = pd.DataFrame({0: [1.0, 2.0, 3.0, 4.0], "0": [10.0, 20.0, 30.0, 40.0]})
_VALS = pd.DataFrame({"k": ZERO, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
_BOOLS = pd.DataFrame({"k": ONE_TRUE, "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
_GROUPED_SUM_ZERO = {("int", "0"): 4.0, ("str", "0"): 6.0, ("int", "1"): 5.0}
_GROUPED_SUM_BOOL = {("int", "1"): 4.0, ("bool", "True"): 6.0, ("int", "0"): 5.0}


class _Result:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "synthetic"}


def _group_sums(frame: pd.DataFrame) -> dict[tuple[str, str], float]:
    out = apply_transform(
        frame, group_aggregate_operation(["k"], [{"column": "v", "fn": "sum", "name": "t"}])
    ).frame
    return {(type(k).__name__, str(k)): float(t) for k, t in zip(out["k"], out["t"])}


def _mv(groups: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"s": ["a", "a", "b", "a", "b"], "g": groups})


def _mv_denominators(groups: pd.Series) -> dict[tuple[str, str], int]:
    result = multi_value_frequencies(_mv(groups), "s", by="g")
    return {(type(k).__name__, str(k)): v for k, v in result.denominators.items()}


def _target_counts(series: pd.Series) -> dict[tuple[str, str], int]:
    profile = TaskDetector().detect(series.rename("y"), target_name="y")
    return {(type(k).__name__, str(k)): v for k, v in (profile.class_counts or {}).items()}


def _segment_sizes(frame: pd.DataFrame) -> int:
    return len(assign_categorical_segments(frame, "k").segment_sizes)


def _zero_filled() -> dict[Any, int]:
    frame = pd.DataFrame({0: [1.0, np.nan], "0": [np.nan, 2.0]})
    scored = deterministic_score(frame, {0: 1.0, "0": 1.0}, missing="zero")
    return dict(scored.attrs["missing_values_treated_as_zero"])


R5B_001 = "NEW-R5B-001: 1 == True, so equality-keyed counting merges them"
R5B_002 = "NEW-R5B-002: segmentation (not R5-B ownership)"
R5B_003 = "NEW-R5B-003: compare_datasets matches columns by text (trends, not R5-B ownership)"

# name -> (call, expected); expected is "refused" or the oracle value.
CASES: dict[str, tuple[Callable[[], Any], Any]] = {
    "facade.statistics 0/'0' columns": (
        lambda: {k: v.mean for k, v in AIDataFacade(task="clustering").load(_COLS).statistics().items()},
        {0: 2.5, "0": 25.0},
    ),
    "ColumnKinds.to_dict 0/'0' columns": (lambda: detect_column_kinds(_COLS).to_dict(), "refused"),
    "result_payload 0/'0' columns": (lambda: result_payload(_Result(_COLS)), "refused"),
    "TargetProfile.to_dict 0/'0' classes": (
        lambda: _profile((0, "0"), {0: 4, "0": 7}).to_dict(), "refused"),
    "TaskDetector 0/'0' target": (lambda: _target_counts(ZERO), {
        k: v for k, v in _typed_counts(ZERO).items()}),
    "FrequencyTable.to_dict 0/'0'": (lambda: FrequencyTable(ZERO).to_dict(), "refused"),
    "multi_value_frequencies by 0/'0' (memory)": (
        lambda: _mv_denominators(pd.Series([0, "0", 0, "0", 1], dtype=object)),
        {("int", "0"): 2, ("str", "0"): 2, ("int", "1"): 1}),
    "multi_value_frequencies by 0/'0' (to_dict)": (
        lambda: multi_value_frequencies(
            _mv(pd.Series([0, "0", 0, "0", 1], dtype=object)), "s", by="g").to_dict(),
        "refused"),
    "ChartPreparer categories 0/'0'": (lambda: ChartPreparer()._category_counts(ZERO), "refused"),
    "ChartPreparer categories 1/True": (
        lambda: dict(zip(*ChartPreparer()._category_counts(ONE_TRUE)[:2])),
        {"1": 2, "True": 2, "0": 1}),
    "group_aggregate 0/'0' keys": (lambda: _group_sums(_VALS), _GROUPED_SUM_ZERO),
    "TaskDetector 1/True target": (
        pytest.param(lambda: _target_counts(ONE_TRUE), marks=pytest.mark.xfail(strict=True, reason=R5B_001)),
        _typed_counts(ONE_TRUE)),
    "FrequencyTable 1/True": (
        pytest.param(lambda: {(type(v).__name__, str(v)): int(c) for v, c in zip(
            FrequencyTable(ONE_TRUE).to_frame()["value"], FrequencyTable(ONE_TRUE).to_frame()["count"])},
            marks=pytest.mark.xfail(strict=True, reason=R5B_001)),
        _typed_counts(ONE_TRUE)),
    "multi_value_frequencies by 1/True": (
        pytest.param(lambda: _mv_denominators(pd.Series([1, True, 1, True, 0], dtype=object)),
                     marks=pytest.mark.xfail(strict=True, reason=R5B_001)),
        {("int", "1"): 2, ("bool", "True"): 2, ("int", "0"): 1}),
    "group_aggregate 1/True keys": (
        pytest.param(lambda: _group_sums(_BOOLS), marks=pytest.mark.xfail(strict=True, reason=R5B_001)),
        _GROUPED_SUM_BOOL),
    "assign_categorical_segments 0/'0'": (
        pytest.param(lambda: _segment_sizes(_VALS), marks=pytest.mark.xfail(strict=True, reason=R5B_002)),
        3),
    "deterministic_score zero_filled 0/'0' columns": (
        pytest.param(_zero_filled, marks=pytest.mark.xfail(strict=True, reason=R5B_002)),
        {0: 1, "0": 1}),
    "compare_datasets 0 vs '0' columns": (
        pytest.param(lambda: compare_datasets(pd.DataFrame({0: [1.0, 2.0]}),
                                              pd.DataFrame({"0": [5.0, 6.0]})).to_dict(),
                     marks=pytest.mark.xfail(strict=True, reason=R5B_003)),
        "refused"),
}


def _params() -> list[Any]:
    params = []
    for name, (call, expected) in CASES.items():
        if isinstance(call, type(pytest.param(None))):
            params.append(pytest.param(call.values[0], expected, id=name, marks=call.marks))
        else:
            params.append(pytest.param(call, expected, id=name))
    return params


@pytest.mark.parametrize(("call", "expected"), _params())
def test_no_silent_merge(call: Callable[[], Any], expected: Any) -> None:
    if expected == "refused":
        with pytest.raises(AIDatasetKitError):
            call()
        return
    assert call() == expected
