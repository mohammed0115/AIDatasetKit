"""R3-C: context budget omission (AI-004, AI-005), privacy follow-up (CTO-039 B)
and segment-comparison values (DEF-G12-003).

Oracles: serialized sizes of the contexts built without a section (AI-004);
the empty-context size (AI-005); the presence of a synthetic identifier's text
anywhere in the serialized context; the compared means computed with numpy.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import AIDatasetKitError, ContextResourceLimitError
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_types import ContextLimits, SectionStatus
from aidatasetkit.trends.segment_compare import compare_segments

STATS = {"s": "x" * 900}
TEMPORAL = {"t": "y" * 1200}

# -------------------------------------------------------------------- AI-004


def test_only_the_section_that_must_go_is_omitted() -> None:
    without_temporal = build_analytical_context(statistics=STATS).serialized_size_bytes()
    full = build_analytical_context(statistics=STATS, temporal=TEMPORAL).serialized_size_bytes()
    budget = without_temporal + 300
    assert budget < full
    context = build_analytical_context(statistics=STATS, temporal=TEMPORAL,
                                       limits=ContextLimits(budget))
    assert context.sections["statistics"].status is SectionStatus.PRESENT
    assert context.sections["temporal"].status is SectionStatus.OMITTED
    assert context.resource["omitted_sections"] == ["temporal"]
    assert context.serialized_size_bytes() <= budget


def test_a_budget_too_small_for_either_still_omits_both() -> None:
    neither = build_analytical_context().serialized_size_bytes()
    context = build_analytical_context(statistics=STATS, temporal=TEMPORAL,
                                       limits=ContextLimits(neither + 200))
    assert context.sections["statistics"].status is SectionStatus.OMITTED
    assert context.sections["temporal"].status is SectionStatus.OMITTED


def test_a_later_large_section_goes_and_earlier_small_ones_stay() -> None:
    payloads = {"statistics": {"a": "x" * 700}, "temporal": {"b": "y" * 300},
                "segments": {"c": "z" * 1500}}
    without_segments = build_analytical_context(
        statistics=payloads["statistics"], temporal=payloads["temporal"]
    ).serialized_size_bytes()
    budget = without_segments + 300  # room for the omission notes, not for segments
    context = build_analytical_context(**payloads, limits=ContextLimits(budget))
    assert context.sections["statistics"].status is SectionStatus.PRESENT
    assert context.sections["temporal"].status is SectionStatus.PRESENT
    assert context.sections["segments"].status is SectionStatus.OMITTED
    assert context.resource["omitted_sections"] == ["segments"]


# -------------------------------------------------------------------- AI-005


def test_a_sub_floor_budget_is_a_library_error() -> None:
    with pytest.raises(AIDatasetKitError):
        ContextLimits(1023)
    with pytest.raises(AIDatasetKitError):
        ContextLimits(True)  # type: ignore[arg-type]


def test_a_budget_below_the_empty_context_names_the_minimum() -> None:
    empty = build_analytical_context().serialized_size_bytes()
    with pytest.raises(ContextResourceLimitError) as caught:
        build_analytical_context(limits=ContextLimits(1024))
    assert "smallest context" in str(caught.value)
    assert caught.value.actual_value >= empty - 16
    assert build_analytical_context(limits=ContextLimits(empty + 64)).serialized_size_bytes() <= empty + 64


# -------------------------------------------------------------------- CTO-039 B


class _Result:
    def __init__(self, frame: pd.DataFrame, extra: dict | None = None) -> None:
        self.frame = frame
        self.extra = extra or {}

    def to_dict(self) -> dict:
        return {"operation_id": "probe", **self.extra}


ID = "12345678901"  # synthetic


def _text(**sections) -> str:
    return json.dumps(build_analytical_context(**sections).to_dict(), ensure_ascii=False)


def test_a_withheld_table_value_is_withheld_in_every_section() -> None:
    segments = _Result(pd.DataFrame({"customer": [ID, "98765432109"], "revenue": [1.0, 2.0]}))
    assert ID not in _text(segments=segments, statistics={"top_customer": ID})
    measures = _Result(pd.DataFrame({"revenue": [12.5, 12345678901]}))
    assert ID not in _text(segments=measures, comparisons={"best": 12345678901})


@pytest.mark.parametrize("text", ["call 0912345678 today", "رقم الهاتف 0912345678",
                                  "id:+249912345678"])
def test_digit_runs_inside_text_are_redacted(text: str) -> None:
    assert "912345678" not in _text(statistics={"note": text, "mean": 1.0})


@pytest.mark.parametrize("key,value", [("name", "لينا أحمد"), ("customer_name", "Lina Ahmed"),
                                       ("الاسم", "لينا أحمد")])
def test_names_stay_redacted_nested(key: str, value: str) -> None:
    assert value not in _text(statistics={"by": [{"owner": {key: value}}]})


@pytest.mark.parametrize("text", ["2026-01-01T10:15:30Z", "20261204T111704441628Z-ab12",
                                  "sha256:1234567890abcdef1234", "revenue_2026"])
def test_timestamps_digests_and_decimals_in_text_survive(text: str) -> None:
    context = build_analytical_context(statistics={"note": text})
    assert context.sections["statistics"].payload["note"] == text


def test_safe_aggregates_survive() -> None:
    stats = {"mean": 3.5, "count": 120, "total": 1250000.75, "column_name": "revenue",
             "max": 99999999}
    assert build_analytical_context(statistics=stats).sections["statistics"].payload == stats
    frame = pd.DataFrame({"revenue": [12.5, 1500000.0, 250.25]})
    assert [row["revenue"] for row in result_payload(_Result(frame))["results"]] == \
        [12.5, 1500000.0, 250.25]


def test_documented_limit_eight_digit_numbers_in_inferred_measures() -> None:
    """Honest residual: the nine-digit rule does not cover shorter identifiers."""
    frame = pd.DataFrame({"revenue": [12.5, 12345678]})
    rows = result_payload(_Result(frame))["results"]
    assert rows[1]["revenue"] == 12345678  # in clear; default-deny by column is the control


# -------------------------------------------------------------------- DEF-G12-003


def test_segment_comparison_values_are_reachable_and_signposted() -> None:
    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, 3.0, 10.0, 30.0]})
    result = compare_segments(frame, segment_column="s", segment_a="a", segment_b="b",
                              value_columns=["v"])
    assert "result_payload" in result.to_dict()["values_location"]
    rows = [r for r in result_payload(result)["results"] if r["metric"] == "v"]
    assert rows[0]["a_value"] == np.mean([1.0, 3.0])
    assert rows[0]["b_value"] == np.mean([10.0, 30.0])
    context = build_analytical_context(comparisons=result)
    assert context.sections["comparisons"].payload["values_location"].startswith("frame")
