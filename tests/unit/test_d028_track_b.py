"""Focused acceptance for D-028 Track B (G4/G6 residuals)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.segmentation import (
    assign_categorical_segments,
    assign_numeric_bins,
    assign_rule_segments,
    compare_assigned_segments,
    composite_metric,
    deterministic_score,
    percentile_ranks,
    profile_segments,
    scale_frame,
    weighted_metric,
)
from aidatasetkit.statistics import (
    build_eda_report,
    categorical_association,
    mann_whitney_u,
    multivariate_summary,
    ttest_independent,
)
from aidatasetkit.profiling import DataProfiler


def test_g4_association_comparison_multivariate_eda() -> None:
    frame = pd.DataFrame(
        {
            "branch": ["N", "N", "S", "S", "E", "E", "N", "S"],
            "tier": ["g", "s", "g", "b", "s", "g", "b", "s"],
            "spend": [10.0, 12.0, 20.0, 8.0, 15.0, 22.0, 9.0, 11.0],
            "age": [30.0, 32.0, 40.0, 22.0, 35.0, 38.0, 28.0, 25.0],
        }
    )
    assoc = categorical_association(frame, "branch", "tier")
    assert assoc.kind == "categorical_association"
    assert assoc.status in {"ok", "undefined"}
    multi = multivariate_summary(frame, columns=["spend", "age"])
    assert multi.status == "ok"
    assert multi.correlation_matrix[0][0] == 1.0
    t_res = ttest_independent([1, 2, 3, 4], [10, 11, 12, 13])
    assert t_res.status == "ok"
    assert t_res.p_value is not None
    mw = mann_whitney_u([1, 2, 3], [8, 9, 10])
    assert mw.status == "ok"
    profile = DataProfiler().profile(frame)
    report = build_eda_report(profile, multivariate=multi)
    assert "Exploratory" in report.markdown
    assert report.kind == "eda_report"


def test_g6_segmentation_scoring() -> None:
    frame = pd.DataFrame(
        {
            "branch": ["N", "N", "S", "S", "E"],
            "spend": [10.0, 40.0, 20.0, 80.0, 30.0],
            "weight": [1.0, 1.0, 2.0, 1.0, 1.0],
        }
    )
    original = frame.copy()
    cat = assign_categorical_segments(frame, "branch")
    assert set(cat.segment_sizes) == {"N", "S", "E"}
    bins = assign_numeric_bins(frame, "spend", bins=2)
    assert bins.status == "ok"
    rules = assign_rule_segments(
        frame,
        rules=[{"name": "high", "column": "spend", "op": "ge", "value": 40}],
    )
    assert "high" in rules.segment_sizes
    profiles = profile_segments(cat, value_columns=["spend"])
    assert len(profiles) == 3
    compared = compare_assigned_segments(
        cat, value_columns=["spend"], segment_a="N", segment_b="S"
    )
    assert compared.to_dict()["kind"] == "calculated_statistic"
    scaled, scaler = scale_frame(frame, columns=["spend"], method="minmax")
    assert scaler.method == "minmax"
    assert scaled["spend"].min() == 0.0
    ranks = percentile_ranks([1, 2, 3, 4])
    assert ranks.shape == (4,)
    weighted = weighted_metric(frame["spend"], frame["weight"])
    assert weighted.status == "ok"
    expected = float(np.average(frame["spend"], weights=frame["weight"]))
    assert weighted.value == pytest.approx(expected)
    composite = composite_metric({"a": 2.0, "b": 4.0}, {"a": 0.5, "b": 0.5})
    assert composite.value == 3.0
    scored = deterministic_score(frame, weights={"spend": 0.5, "weight": 0.5})
    assert "score" in scored.columns
    pd.testing.assert_frame_equal(frame, original)
