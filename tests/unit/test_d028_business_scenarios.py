"""Reusable synthetic business scenarios for D-028 (A–I)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.profiling.context import DomainRule
from aidatasetkit.segmentation import assign_categorical_segments, profile_segments
from aidatasetkit.statistics import categorical_association, multivariate_summary
from aidatasetkit.visualization.exports import export_csv, write_markdown_report
from aidatasetkit.visualization.service import VisualizationService

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "d028_business"


def test_scenario_a_ingestion() -> None:
    customers = load_table(FIXTURES / "customers.csv")
    sales = load_table(FIXTURES / "sales.csv")
    assert customers.metadata.format.value == "csv"
    assert len(customers.frame) == 10
    assert len(sales.frame) == 12


def test_scenario_b_quality_no_silent_repair() -> None:
    frame = load_table(FIXTURES / "quality_defects.csv").frame
    original = frame.copy()
    report = DataQualityInspector().inspect(
        frame,
        domain_rules=[DomainRule(column="age", minimum=0, maximum=100)],
    )
    assert report.by_code("domain_rule_violation")
    assert report.by_code("negative_values") or report.by_code("zero_values")
    pd.testing.assert_frame_equal(frame, original)


def test_scenario_c_statistics() -> None:
    frame = load_table(FIXTURES / "customers.csv").frame
    multi = multivariate_summary(frame, columns=["age", "spend"])
    assert multi.status == "ok"
    assoc = categorical_association(frame, "branch", "segment_hint")
    assert assoc.kind == "categorical_association"


def test_scenario_d_segmentation() -> None:
    frame = load_table(FIXTURES / "customers.csv").frame
    assignment = assign_categorical_segments(frame, "branch")
    profiles = profile_segments(assignment, value_columns=["spend"])
    assert sum(p.row_count for p in profiles) == len(frame)


def test_scenario_f_visualization(tmp_path: Path) -> None:
    frame = load_table(FIXTURES / "customers.csv").frame
    service = VisualizationService()
    prepared = service.bar(frame, "branch")
    assert prepared.data["labels"]
    export_csv(frame, tmp_path / "customers_out.csv")
    write_markdown_report(
        tmp_path / "journey.md",
        title="Business journey",
        sections=[("Customers", f"rows={len(frame)}")],
    )


def test_scenario_g_resource_protection() -> None:
    with pytest.raises(Exception):
        load_table(
            FIXTURES / "customers.csv",
            limits=IngestionLimits(max_rows=1),
        )


def test_scenario_h_privacy_defaults() -> None:
    frame = load_table(FIXTURES / "customers.csv").frame
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    from aidatasetkit.statistics import build_eda_report

    report = build_eda_report(profile, quality=quality)
    blob = report.markdown + str(quality.to_dict())
    # Default quality/EDA surfaces must not echo raw customer emails.
    assert "alice@example.com" not in blob
    assert "@example.com" not in blob


def test_scenario_i_analytical_journey() -> None:
    customers = load_table(FIXTURES / "customers.csv").frame
    profile = DataProfiler().profile(customers)
    quality = DataQualityInspector().inspect(customers, profile=profile)
    assignment = assign_categorical_segments(customers, "branch")
    assert profile.row_count == 10
    assert quality.issue_count >= 0
    assert assignment.status == "ok"
