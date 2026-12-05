"""ADK-8: a declared id_column is checked for uniqueness. Generated data only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from aidatasetkit.evidence import AuditBuilder
from aidatasetkit.profiling import DataProfiler, DataQualityInspector


def _issues(frame, id_column="rid"):
    report = DataQualityInspector().inspect(frame, id_column=id_column)
    return list(report.by_code("id_column_not_unique"))


def test_a_unique_declared_id_is_not_reported():
    frame = pd.DataFrame({"rid": [f"R{i:04d}" for i in range(50)], "x": np.arange(50.0)})
    assert _issues(frame) == []


def test_repeated_and_missing_identifiers_are_counted():
    ids = [f"R{i:04d}" for i in range(20)] + ["R0001", "R0001", "R0002", None]
    frame = pd.DataFrame({"rid": ids, "x": np.arange(len(ids), dtype=float)})
    (issue,) = _issues(frame)
    assert {
        k: issue.details[k]
        for k in ("repeated_value_count", "duplicate_row_count", "missing_count", "row_count")
    } == {"repeated_value_count": 2, "duplicate_row_count": 3, "missing_count": 1, "row_count": 24}
    assert issue.requires_review is True
    assert issue.affected_row_count == 4


def test_without_a_declared_id_nothing_is_checked():
    frame = pd.DataFrame({"rid": ["a", "a", "b"], "x": [1.0, 2.0, 3.0]})
    report = DataQualityInspector().inspect(frame)
    assert not report.by_code("id_column_not_unique")


def test_integer_ids_work_and_values_never_reach_the_artifact():
    frame = pd.DataFrame({"rid": [900111, 900111, 900222, 900333], "x": [1.0, 2.0, 3.0, 4.0]})
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile, id_column="rid")
    (issue,) = quality.by_code("id_column_not_unique")
    assert "900111" not in issue.message
    artifact = AuditBuilder().build(frame, profile=profile, quality=quality)
    (finding,) = [f for f in artifact.findings if f.code == "id_column_not_unique"]
    assert "900111" not in json.dumps(finding.to_dict())
    assert artifact.verdict.value == "review_required"
