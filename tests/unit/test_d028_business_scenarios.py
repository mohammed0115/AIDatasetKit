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


def test_scenario_e_branch_performance() -> None:
    """Explicit Scenario E: multi-branch sales isolation and comparisons."""
    from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
    from aidatasetkit.segmentation import compare_assigned_segments
    from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate

    customers = load_table(FIXTURES / "customers.csv").frame
    sales = load_table(FIXTURES / "sales.csv").frame
    original_customers = customers.copy()
    original_sales = sales.copy()

    # Branch-level spend profiles must partition the population exactly once.
    assignment = assign_categorical_segments(customers, "branch")
    profiles = profile_segments(assignment, value_columns=["spend"])
    by_branch = {p.segment: p for p in profiles}
    assert set(by_branch) == {"North", "South", "East", "West"}
    assert sum(p.row_count for p in profiles) == len(customers)
    north_spend = float(customers.loc[customers["branch"] == "North", "spend"].sum())
    south_spend = float(customers.loc[customers["branch"] == "South", "spend"].sum())
    assert by_branch["North"].metrics["spend.mean"] == pytest.approx(
        north_spend / by_branch["North"].row_count
    )
    assert by_branch["South"].metrics["spend.mean"] == pytest.approx(
        south_spend / by_branch["South"].row_count
    )

    # Segment comparison reuses G5; North vs South absolute totals differ as expected.
    compared = compare_assigned_segments(
        assignment,
        value_columns=["spend"],
        segment_a="North",
        segment_b="South",
    )
    spend_row = compared.frame.loc[compared.frame["metric"] == "spend"].iloc[0]
    assert float(spend_row["a_value"]) == pytest.approx(
        north_spend / by_branch["North"].row_count
    )
    assert float(spend_row["b_value"]) == pytest.approx(
        south_spend / by_branch["South"].row_count
    )

    # Relationship join grain: customer 1:N sales; aggregate sales amounts by branch
    # without double-counting rows across branches.
    contract = RelationshipContract(
        left_on=("customer_id",),
        right_on=("customer_id",),
        cardinality=Cardinality.ONE_TO_MANY,
        how="inner",
        duplicate_keys="allow",
    )
    aggregated = cross_dataset_aggregate(
        customers[["customer_id", "branch"]],
        sales[["customer_id", "amount"]],
        contract,
        group_by=["branch"],
        aggregations=[{"column": "amount", "fn": "sum", "name": "sales_total"}],
        fact_side="right",
    )
    totals = {
        str(row.branch): float(row.sales_total)
        for row in aggregated.frame.itertuples()
    }
    # Sales already carries branch; use it as the independent expected partition.
    expected = sales.groupby("branch", sort=True)["amount"].sum().astype(float).to_dict()
    assert totals == pytest.approx(expected)
    assert sum(totals.values()) == pytest.approx(float(sales["amount"].sum()))
    # Wrong grain (fact on customer side) must refuse rather than double-count.
    from aidatasetkit.core.exceptions import ValidationError

    with pytest.raises(ValidationError, match="analytical_grain"):
        cross_dataset_aggregate(
            customers[["customer_id", "branch"]],
            sales[["customer_id", "amount"]],
            contract,
            group_by=["branch"],
            aggregations=[{"column": "amount", "fn": "sum", "name": "sales_total"}],
            fact_side="left",
        )

    # Source frames remain isolated / unmodified.
    pd.testing.assert_frame_equal(customers, original_customers)
    pd.testing.assert_frame_equal(sales, original_sales)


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
