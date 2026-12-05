"""NEW-CF-002: informational findings never raise the verdict (D-070).

A clean, balanced table whose features include zero-inflated shares used to come
back ``review_required`` because every ``possible_outliers`` finding (info
severity) was a verdict reason. Generated data only.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.types import Severity
from aidatasetkit.evidence import read_current
from aidatasetkit.evidence.policy import decide_verdict
from aidatasetkit.evidence.types import FindingEvidence, Verdict
from aidatasetkit.profiling.quality import DataQualityInspector


def _balanced_shares(seed: int = 7) -> pd.DataFrame:
    """10 labels x 10 rows, one normal column, 8 Dirichlet-histogram bins."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {
        "label": np.repeat([f"c{i}" for i in range(10)], 10),
        "length": rng.normal(100.0, 15.0, 100),
    }
    shares = rng.dirichlet(np.full(12, 0.3), size=100)
    for position in range(8):
        data[f"bin_{position}"] = shares[:, position]
    return pd.DataFrame(data)


def _finding(severity: Severity, requires_review: bool, code: str = "x") -> FindingEvidence:
    return FindingEvidence(
        code=code, severity=severity, message="m", requires_review=requires_review
    )


class TestPolicy:
    def test_an_info_finding_flagged_for_review_does_not_raise_the_verdict(self):
        verdict, reasons = decide_verdict([_finding(Severity.INFO, True)])
        assert verdict is Verdict.READY
        assert reasons == ("no finding above informational severity",)

    def test_a_warning_flagged_for_review_still_requires_review(self):
        verdict, reasons = decide_verdict(
            [_finding(Severity.INFO, True, "noise"), _finding(Severity.WARNING, True, "real")]
        )
        assert verdict is Verdict.REVIEW_REQUIRED
        assert reasons == ("real needs a decision",)

    def test_an_info_finding_beside_a_warning_gives_ready_with_warnings(self):
        verdict, reasons = decide_verdict(
            [_finding(Severity.INFO, True), _finding(Severity.WARNING, False, "w")]
        )
        assert verdict is Verdict.READY_WITH_WARNINGS
        assert reasons == ("warning finding w",)

    def test_errors_still_block(self):
        verdict, _ = decide_verdict([_finding(Severity.ERROR, False)])
        assert verdict is Verdict.BLOCKED


class TestBoundedOutliers:
    def test_unit_interval_columns_are_reported_but_not_flagged_for_review(self):
        frame = _balanced_shares()
        report = DataQualityInspector().inspect(frame, target="label")
        by_column = {issue.column: issue for issue in report.by_code("possible_outliers")}
        bounded = [name for name in by_column if str(name).startswith("bin_")]
        assert bounded, "the generated shares should have Tukey outliers"
        for name in bounded:
            issue = by_column[name]
            assert issue.severity is Severity.INFO
            assert issue.requires_review is False
            assert issue.details["bounded_unit_interval"] is True
            assert 0.0 <= issue.details["lower_bound"] <= issue.details["upper_bound"] <= 1.0
            assert issue.details["tukey_lower"] < 0.0

    def test_an_unbounded_column_keeps_the_review_flag(self):
        rng = np.random.default_rng(1)
        values = np.concatenate([rng.normal(0.0, 1.0, 200), [25.0, -30.0]])
        report = DataQualityInspector().inspect(pd.DataFrame({"x": values}))
        issue = report.by_code("possible_outliers")[0]
        assert issue.requires_review is True
        assert "bounded_unit_interval" not in issue.details

    def test_a_column_just_outside_the_unit_interval_is_not_bounded(self):
        values = np.concatenate([np.linspace(0.0, 0.2, 100), [0.9, 1.2]])
        report = DataQualityInspector().inspect(pd.DataFrame({"x": values}))
        issue = report.by_code("possible_outliers")[0]
        assert issue.requires_review is True


@pytest.mark.parametrize("seed", [7, 11])
def test_the_reported_repro_is_not_review_required(tmp_path, seed):
    csv = tmp_path / "balanced10.csv"
    _balanced_shares(seed).to_csv(csv, index=False)
    output = tmp_path / "out10"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aidatasetkit.cli.main import main; raise SystemExit(main())",
            "audit",
            str(csv),
            "--target",
            "label",
            "--task",
            "classification",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    artifact = json.loads(read_current(output).text("audit.json"))
    assert artifact["verdict"] in {"ready", "ready_with_warnings"}
    assert not any("possible_outliers" in reason for reason in artifact["verdict_reasons"])
    assert not any(f["code"] == "class_imbalance" for f in artifact["findings"])
    # Still reported, never hidden.
    assert any(f["code"] == "possible_outliers" for f in artifact["findings"])
