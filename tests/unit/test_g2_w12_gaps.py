"""Gen II W12: the findings still open after the W11 re-run (D-127..).

Every test rebuilds one finding's *mechanism* on synthetic data -- no public
dataset is read. The finding IDs (``01-L2``...) are those of the examples
repository's ``FINDINGS_INDEX.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from aidatasetkit.profiling import DataQualityInspector

SEED = 12


def _issues(frame: pd.DataFrame, **kwargs):
    return DataQualityInspector().inspect(frame, **kwargs)


def _leak(report, column):
    found = [i for i in report.by_code("possible_target_leakage") if i.column == column]
    return found[0] if found else None


# --------------------------------------------------------------------------- #
# 1. A name signal must refer to this target (D-127): 01-L2
# --------------------------------------------------------------------------- #


def _puzzles(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    lo = rng.integers(1, 50, n)
    hi = lo + rng.integers(1, 500, n)
    return pd.DataFrame(
        {
            "min_target": lo,
            "max_target": hi,
            "target_span_log10": np.log10(hi - lo + 1),
            "noise": rng.normal(size=n),
            "steps_above_lb": rng.integers(0, 100, n),
        }
    )


def test_the_domain_word_target_is_not_a_leak_name() -> None:
    report = _issues(_puzzles(), target="steps_above_lb")
    for column in ("min_target", "max_target", "target_span_log10"):
        assert _leak(report, column) is None, column


def test_the_word_target_still_counts_when_the_target_is_named_target() -> None:
    frame = _puzzles().rename(columns={"steps_above_lb": "target"})
    issue = _leak(_issues(frame, target="target"), "min_target")
    assert issue is not None
    assert "name_contains_target" in issue.details["signals"]


def test_outcome_words_and_the_target_name_still_count() -> None:
    frame = _puzzles()
    frame["churned"] = np.random.default_rng(SEED).integers(0, 2, len(frame))
    frame["steps_above_lb_v2"] = frame["noise"]
    report = _issues(frame, target="steps_above_lb")
    assert _leak(report, "churned").details["signals"] == ["post_outcome_name"]
    assert "name_contains_target" in _leak(report, "steps_above_lb_v2").details["signals"]


# --------------------------------------------------------------------------- #
# 2. ISO 8601 with a space separator is a strict timestamp (D-128): 05-T5
# --------------------------------------------------------------------------- #


def test_space_separated_iso_timestamps_are_inferred() -> None:
    from aidatasetkit.profiling.date_inference import infer_strict_iso

    stamps = pd.date_range("2002-12-31 01:00", periods=50, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    facts = infer_strict_iso(pd.DataFrame({"Datetime": stamps}))
    assert [c.column for c in facts.columns] == ["Datetime"]
    assert facts.columns[0].inferred_semantic_type == "datetime"


def test_two_spaces_or_a_bad_hour_are_still_refused() -> None:
    from aidatasetkit.profiling.date_inference import infer_strict_iso

    for value in ("2024-01-31  13:45:00", "2024-01-31 25:00:00", "2024-01-31 13:45"):
        assert infer_strict_iso(pd.DataFrame({"t": [value] * 10})).columns == ()
