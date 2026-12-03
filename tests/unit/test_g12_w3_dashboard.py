"""G12-09: command-centre dashboard export consumes computed results only."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from aidatasetkit import AIDataFacade
from aidatasetkit.core.exceptions import InvalidVisualizationRequest, ValidationError
from aidatasetkit.transform import MultiValuePolicy, multi_value_frequencies
from aidatasetkit.trends import aggregate_by_period, compare_segments, financial_trend
from aidatasetkit.visualization.dashboard import (
    DashboardLimits,
    build_dashboard,
    export_dashboard_json,
    panel_from_comparison,
    panel_from_financial,
    panel_from_frequencies,
    panel_from_temporal,
)
from aidatasetkit.visualization.dashboard import _panel as raw_panel


@pytest.fixture
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-03-10", "2026-03-11"]),
            "region": ["north", "south", "north", "south"],
            "revenue": [100.0, 40.0, 70.0, 0.0],
            "cost": [60.0, 10.0, 30.0, 5.0],
            "customer_email": ["a@x.test", "b@x.test", "c@x.test", "d@x.test"],
            "products": ["p1|p2", "p2", "p1", "p3|p1"],
        }
    )


def test_dashboard_matches_source_results_exactly(sales: pd.DataFrame, tmp_path) -> None:
    fin = financial_trend(sales, time_column="date", frequency="month", revenue_column="revenue",
                          cost_column="cost", missing_periods="complete")
    by_region = aggregate_by_period(sales, time_column="date", frequency="month", group_by=["region"],
                                    aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue"}])
    cmp = compare_segments(sales, segment_column="region", segment_a="north", segment_b="south",
                           value_columns=["revenue"])
    freq = multi_value_frequencies(sales, "products", policy=MultiValuePolicy(delimiters="|"))

    dash = build_dashboard(
        "Sales command centre",
        [
            panel_from_financial(fin, panel_id="fin", title="Revenue, cost, margin",
                                 value_columns=("revenue", "cost", "margin", "margin_ratio"),
                                 currency_unit="SAR"),
            panel_from_temporal(by_region, panel_id="region", title="Revenue by region",
                                value_columns=["revenue"], units={"revenue": "SAR"}),
            panel_from_comparison(cmp, panel_id="cmp", title="North vs south"),
            # NEW-PRIV-002 (CTO-037 R1-B): category labels are digested by default;
            # this panel opts in to clear product names explicitly.
            panel_from_frequencies(freq, panel_id="products", title="Products per order",
                                   label_policy="clear"),
        ],
    )
    doc = json.loads(dash.to_json())
    assert doc["schema_version"] == "1.0"
    panels = {p["id"]: p for p in doc["panels"]}
    assert [p["id"] for p in doc["panels"]] == ["fin", "region", "cmp", "products"]

    # Financial panel: Jan 140/70/70/0.5, Feb gap -> nulls, Mar 70/35/35/0.5
    fin_rows = panels["fin"]["rows"]
    assert [r["period"] for r in fin_rows] == ["2026-01", "2026-02", "2026-03"]
    assert fin_rows[0] == {"period": "2026-01", "revenue": 140.0, "cost": 70.0, "margin": 70.0,
                           "margin_ratio": 0.5}
    assert fin_rows[1] == {"period": "2026-02", "revenue": None, "cost": None, "margin": None,
                           "margin_ratio": None}
    assert fin_rows[2]["margin_ratio"] == 0.5
    assert panels["fin"]["units"] == {"revenue": "SAR", "cost": "SAR", "margin": "SAR",
                                      "margin_ratio": "ratio"}
    # Panel values equal the source result cell for cell (no recomputation).
    for row, (_, src) in zip(fin_rows, fin.table.iterrows()):
        for column in ("revenue", "cost", "margin"):
            expected = None if pd.isna(src[column]) else float(src[column])
            assert row[column] == expected

    assert panels["region"]["series"] == "region"
    assert panels["region"]["source"]["output_fingerprint"] == by_region.output_fingerprint
    cmp_row = panels["cmp"]["rows"][1]
    assert cmp_row["metric"] == "revenue" and cmp_row["a_value"] == 85.0 and cmp_row["b_value"] == 20.0
    assert {r["value"]: r["rows"] for r in panels["products"]["rows"]} == {"p1": 3, "p2": 2, "p3": 1}

    # Privacy: undeclared columns (customer_email) never reach the export.
    assert "x.test" not in dash.to_json()

    exported = export_dashboard_json(dash, tmp_path / "dash.json")
    raw = (tmp_path / "dash.json").read_bytes()
    assert f"sha256={hashlib.sha256(raw).hexdigest()}" in exported.assumptions
    assert json.loads(raw.decode("utf-8")) == doc


def test_dashboard_is_deterministic(sales: pd.DataFrame) -> None:
    def make() -> str:
        fin = financial_trend(sales, time_column="date", frequency="month",
                              revenue_column="revenue", cost_column="cost")
        return build_dashboard("d", [panel_from_financial(fin, panel_id="f", title="t")]).digest()
    assert make() == make()


def test_unicode_titles_round_trip(sales: pd.DataFrame) -> None:
    fin = financial_trend(sales, time_column="date", frequency="month",
                          revenue_column="revenue", cost_column="cost")
    dash = build_dashboard("لوحة المبيعات", [panel_from_financial(fin, panel_id="f", title="الإيرادات")])
    assert json.loads(dash.to_json())["panels"][0]["title"] == "الإيرادات"


def test_budgets_and_refusals(sales: pd.DataFrame) -> None:
    frame = pd.DataFrame({"x": range(10), "y": np.arange(10.0)})
    panel = raw_panel(frame, panel_id="p", title="t", kind="line", x="x", y=["y"], units=None, source={})
    with pytest.raises(ValidationError, match="max_points_per_panel"):
        build_dashboard("d", [panel], limits=DashboardLimits(max_points_per_panel=5))
    with pytest.raises(ValidationError, match="max_panels"):
        build_dashboard("d", [panel, panel], limits=DashboardLimits(max_panels=1))
    with pytest.raises(ValidationError, match="unique"):
        build_dashboard("d", [panel, panel])
    with pytest.raises(ValidationError, match="max_bytes"):
        build_dashboard("d", [panel], limits=DashboardLimits(max_bytes=50))
    with pytest.raises(ValidationError, match="at least one panel"):
        build_dashboard("d", [])
    with pytest.raises(ValidationError, match="non-finite"):
        raw_panel(frame.assign(y=np.inf), panel_id="p", title="t", kind="line", x="x", y=["y"],
                  units=None, source={})
    with pytest.raises(ValidationError, match="numeric"):
        raw_panel(sales, panel_id="p", title="t", kind="bar", x="region", y=["customer_email"],
                  units=None, source={})
    with pytest.raises(ValidationError, match="undeclared"):
        raw_panel(frame, panel_id="p", title="t", kind="line", x="x", y=["y"],
                  units={"z": "SAR"}, source={})
    with pytest.raises(InvalidVisualizationRequest):
        raw_panel(frame, panel_id="p", title="t", kind="pie", x="x", y=["y"], units=None, source={})


def test_facade_delegates(sales: pd.DataFrame, tmp_path) -> None:
    facade = AIDataFacade(target="revenue")
    fin = facade.financial_trend(sales, time_column="date", frequency="month",
                                 revenue_column="revenue", cost_column="cost")
    dash = facade.build_dashboard("d", [panel_from_financial(fin, panel_id="f", title="t")])
    result = facade.export_dashboard_json(dash, tmp_path / "d.json")
    assert result.kind == "dashboard_json"
