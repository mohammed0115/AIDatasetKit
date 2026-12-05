"""NEW-CF-003: exact linear dependence is found when VIF declines (D-071).

Above ``_VIF_MAX_COLUMNS`` numeric features the variance-inflation check
declines; a thin-SVD rank check still reports an exact dependence such as
histogram bins summing to one. Generated data only.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from aidatasetkit.evidence import AuditBuilder
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.profiling.checks import (
    _RANK_MAX_COLUMNS,
    _VIF_MAX_COLUMNS,
    check_multicollinearity,
)
from aidatasetkit.profiling.quality import DataQualityInspector


def _codes(frame: pd.DataFrame) -> dict[str, list]:
    report = DataQualityInspector().inspect(frame)
    found: dict[str, list] = {}
    for issue in report.issues:
        found.setdefault(issue.code, []).append(issue)
    return found


def _composition(rows: int, parts: int, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet(np.full(parts, 0.5), size=rows)
    return pd.DataFrame(shares, columns=[f"bin_{i}" for i in range(parts)])


def test_bins_summing_to_one_are_reported_above_the_vif_limit():
    frame = _composition(400, _VIF_MAX_COLUMNS + 10)
    frame["noise"] = np.random.default_rng(1).normal(size=len(frame))
    found = _codes(frame)
    assert "multicollinearity_not_assessed" in found
    (issue,) = found["possible_linear_dependence"]
    details = issue.details
    assert details["rank_deficit"] == 1
    assert details["columns_tested"] == _VIF_MAX_COLUMNS + 11
    assert details["rank"] == _VIF_MAX_COLUMNS + 10
    assert details["involved_count"] == _VIF_MAX_COLUMNS + 10
    assert "noise" not in details["dependent_columns"]
    assert issue.requires_review is True


def test_two_independent_dependencies_give_a_deficit_of_two():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(300, 60)), columns=[f"f{i}" for i in range(60)])
    frame["total"] = frame["f0"] + frame["f1"] + frame["f2"]
    frame["diff"] = frame["f10"] - 2.0 * frame["f11"]
    (issue,) = _codes(frame)["possible_linear_dependence"]
    assert issue.details["rank_deficit"] == 2
    assert set(issue.details["dependent_columns"]) == {
        "f0",
        "f1",
        "f2",
        "total",
        "f10",
        "f11",
        "diff",
    }


def test_independent_wide_features_are_not_reported():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(300, 80)), columns=[f"f{i}" for i in range(80)])
    assert "possible_linear_dependence" not in _codes(frame)


def test_strong_but_inexact_correlation_is_not_an_exact_dependence():
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(size=(300, 60)), columns=[f"f{i}" for i in range(60)])
    frame["near"] = frame["f0"] + rng.normal(scale=1e-3, size=300)
    assert "possible_linear_dependence" not in _codes(frame)


def test_fewer_rows_than_columns_reports_nothing():
    frame = _composition(40, _VIF_MAX_COLUMNS + 10)
    assert "possible_linear_dependence" not in _codes(frame)


def test_at_or_below_the_vif_limit_the_vif_check_still_owns_it():
    frame = _composition(300, 12)
    found = _codes(frame)
    assert "possible_linear_dependence" not in found
    assert "possible_multicollinearity" in found


def test_above_the_rank_column_limit_it_declines_and_says_so():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        rng.normal(size=(20, _RANK_MAX_COLUMNS + 1)),
        columns=[f"f{i}" for i in range(_RANK_MAX_COLUMNS + 1)],
    )
    profile = DataProfiler().profile(frame)
    inspector = DataQualityInspector()
    from aidatasetkit.profiling.context import QualityContext

    context = QualityContext(profile=profile, config=inspector.config)
    issues = check_multicollinearity(frame, context)
    assert [issue.code for issue in issues] == ["multicollinearity_not_assessed"]
    assert issues[0].details["rank_checked"] is False


def test_the_cost_is_bounded_on_a_long_wide_frame():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.normal(size=(30_000, 120)), columns=[f"f{i}" for i in range(120)])
    frame["sum"] = frame.iloc[:, :5].sum(axis=1)
    started = time.perf_counter()
    (issue,) = _codes(frame)["possible_linear_dependence"]
    assert time.perf_counter() - started < 120
    assert issue.details["rows_available"] == 30_000
    assert issue.details["rows_used"] * issue.details["columns_tested"] <= 2_000_000 + 121


def test_dependent_column_names_survive_redaction():
    frame = _composition(200, _VIF_MAX_COLUMNS + 5)
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    artifact = AuditBuilder().build(frame, profile=profile, quality=quality)
    (finding,) = [f for f in artifact.findings if f.code == "possible_linear_dependence"]
    assert "bin_0" in finding.details["dependent_columns"]
