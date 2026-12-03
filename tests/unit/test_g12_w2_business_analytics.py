"""G12-W2 business analytics: G12-02, 03, 05, 06, 08.

Expected values are computed by hand in the comments next to each assertion.
Existing engines (G3/G4/G5/G6) are reused; only G12-05 inputs and G12-06
financial definitions are new.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from aidatasetkit import AIDataFacade
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.segmentation import deterministic_score, prepare_scoring_inputs
from aidatasetkit.statistics import mann_whitney_u
from aidatasetkit.transform import MultiValuePolicy, multi_value_frequencies
from aidatasetkit.trends import (
    aggregate_by_period,
    compare_segments,
    detect_trend,
    financial_trend,
    period_over_period,
)

# --------------------------------------------------------------------------- #
# G12-06 revenue, cost, margin
# --------------------------------------------------------------------------- #


@pytest.fixture
def ledger() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-01-05", "2026-01-20", "2026-02-10", "2026-04-02", "2026-04-15"]
            ),
            "revenue": [100.0, 50.0, 0.0, 80.0, -10.0],
            "cost": [60.0, 30.0, 20.0, np.nan, 5.0],
            "currency": ["SAR"] * 5,
            "unit": ["A", "B", "A", "A", "B"],
        }
    )


def test_financial_trend_exact_values(ledger: pd.DataFrame) -> None:
    before = ledger.copy(deep=True)
    result = financial_trend(
        ledger, time_column="date", frequency="month", revenue_column="revenue",
        cost_column="cost", currency_column="currency", missing_periods="complete",
    )
    rows = {r["period"]: r for r in result.to_dict()["periods"]}
    # Jan: revenue 100+50=150, cost 60+30=90, margin 60, ratio 60/150=0.4
    assert rows["2026-01"]["revenue"] == 150.0
    assert rows["2026-01"]["cost"] == 90.0
    assert rows["2026-01"]["margin"] == 60.0
    assert rows["2026-01"]["margin_ratio"] == pytest.approx(0.4)
    assert rows["2026-01"]["incomplete"] is False
    # Feb: revenue 0 -> margin -20, ratio undefined (zero denominator), not inf
    assert rows["2026-02"]["margin"] == -20.0
    assert rows["2026-02"]["margin_ratio"] is None
    # Mar: calendar gap -> unknown, never zero
    assert rows["2026-03"]["missing_period"] is True
    assert rows["2026-03"]["revenue"] is None and rows["2026-03"]["cost"] is None
    # Apr: revenue 80-10=70 fully observed; one cost missing -> cost/margin unknown
    assert rows["2026-04"]["revenue"] == 70.0
    assert rows["2026-04"]["cost"] is None
    assert rows["2026-04"]["margin"] is None
    assert rows["2026-04"]["incomplete"] is True
    assert result.zero_revenue_periods == ("2026-02",)
    assert result.incomplete_periods == ("2026-04",)
    assert result.negative_revenue_rows == 1
    assert result.currency == "SAR"
    pd.testing.assert_frame_equal(ledger, before)


def test_financial_trend_by_group(ledger: pd.DataFrame) -> None:
    result = financial_trend(
        ledger, time_column="date", frequency="quarter", revenue_column="revenue",
        cost_column="cost", group_by=["unit"],
    )
    rows = {(r["unit"], r["period"]): r for r in result.to_dict()["periods"]}
    # Unit A Q1: revenue 100+0=100, cost 60+20=80, margin 20, ratio 0.2
    assert rows[("A", "2026Q1")]["margin"] == 20.0
    assert rows[("A", "2026Q1")]["margin_ratio"] == pytest.approx(0.2)
    # Unit B Q2: revenue -10, cost 5, margin -15. R2-A / NUM-022: -15/-10 = 1.5
    # would read as a 150% margin, so the ratio is undefined (None) for a
    # negative-revenue period and the period is listed instead.
    assert rows[("B", "2026Q2")]["margin"] == -15.0
    assert rows[("B", "2026Q2")]["margin_ratio"] is None
    assert "B|2026Q2" in result.to_dict()["negative_revenue_periods"]


def test_financial_trend_refusals(ledger: pd.DataFrame) -> None:
    mixed = ledger.assign(currency=["SAR", "USD", "SAR", "SAR", "SAR"])
    kwargs = dict(time_column="date", frequency="month", revenue_column="revenue", cost_column="cost")
    with pytest.raises(ValidationError, match="2 currencies"):
        financial_trend(mixed, currency_column="currency", **kwargs)
    with pytest.raises(ValidationError, match="missing"):
        financial_trend(ledger.assign(currency=[None, "SAR", "SAR", "SAR", "SAR"]),
                        currency_column="currency", **kwargs)
    with pytest.raises(ValidationError, match="numeric"):
        financial_trend(ledger.assign(revenue=["1"] * 5), **kwargs)
    with pytest.raises(ValidationError, match="infinite"):
        financial_trend(ledger.assign(cost=[1.0, np.inf, 1.0, 1.0, 1.0]), **kwargs)
    # Grouping by currency makes each currency its own scope.
    by_currency = financial_trend(mixed, currency_column="currency", group_by=["currency"], **kwargs)
    assert by_currency.currency is None
    assert {r["currency"] for r in by_currency.to_dict()["periods"]} == {"SAR", "USD"}


# --------------------------------------------------------------------------- #
# G12-05 deterministic scoring inputs
# --------------------------------------------------------------------------- #


@pytest.fixture
def candidates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["a", "b", "c", "d"],
            "years": [1.0, 4.0, 7.0, 10.0],
            "price": [400.0, 300.0, 200.0, 100.0],
            "rating": [4.0, np.nan, 3.0, 5.0],
        }
    )


def test_minmax_inputs_and_weighted_score(candidates: pd.DataFrame) -> None:
    inputs = prepare_scoring_inputs(
        candidates, {"years": "higher", "price": "lower"}, method="minmax"
    )
    # years 1..10 -> (x-1)/9*100; price lower-better -> (400-x)/300*100
    assert inputs.frame["years__input"].tolist() == pytest.approx([0.0, 100 / 3, 200 / 3, 100.0])
    assert inputs.frame["price__input"].tolist() == pytest.approx([0.0, 100 / 3, 200 / 3, 100.0])
    scored = inputs.score({"years": 3, "price": 1})
    # weights normalised to 0.75/0.25; both inputs equal -> score equals input
    assert scored["score"].tolist() == pytest.approx([0.0, 100 / 3, 200 / 3, 100.0])
    assert any("not probabilities" in item for item in inputs.limitations)


def test_percentile_inputs_with_ties() -> None:
    frame = pd.DataFrame({"x": [5.0, 5.0, 1.0, 9.0]})
    inputs = prepare_scoring_inputs(frame, {"x": "higher"})
    # ranks (average): 1->1, 5,5->2.5, 9->4 ; pct = rank/4*100
    assert inputs.frame["x__input"].tolist() == [62.5, 62.5, 25.0, 100.0]


def test_missing_policy_refuse_and_exclude(candidates: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="missing"):
        prepare_scoring_inputs(candidates, {"rating": "higher"})
    inputs = prepare_scoring_inputs(candidates, {"rating": "higher"}, missing="exclude")
    assert inputs.excluded_rows == (1,)
    assert inputs.frame["name"].tolist() == ["a", "c", "d"]
    # 4,3,5 -> ranks 2,1,3 of 3 -> 66.67, 33.33, 100
    assert inputs.frame["rating__input"].tolist() == pytest.approx([200 / 3, 100 / 3, 100.0])


def test_raw_deterministic_score_zero_fill_is_why_inputs_exist(candidates: pd.DataFrame) -> None:
    # P14 recorded that a missing value used to count as zero in the raw score
    # (DEF-G12-001). R2-C: the default now refuses, and zero-filling is an
    # explicit, counted opt-in. prepare_scoring_inputs never zero-fills.
    with pytest.raises(ValidationError, match="missing"):
        deterministic_score(candidates, {"rating": 1.0})
    raw = deterministic_score(candidates, {"rating": 1.0}, missing="zero")
    assert raw["score"].tolist() == [4.0, 0.0, 3.0, 5.0]
    assert raw.attrs["missing_values_treated_as_zero"] == {"rating": 1}


@pytest.mark.parametrize(
    ("criteria", "kwargs", "message"),
    [
        ({"name": "higher"}, {}, "numeric"),
        ({"years": "up"}, {}, "Direction"),
        ({"nope": "higher"}, {}, "not in the frame"),
        ({"years": "higher"}, {"method": "zscore"}, "method"),
        ({"years": "higher"}, {"missing": "fill"}, "missing"),
        ({}, {}, "non-empty"),
    ],
)
def test_scoring_input_refusals(candidates: pd.DataFrame, criteria: dict, kwargs: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        prepare_scoring_inputs(candidates, criteria, **kwargs)


def test_constant_minmax_and_bad_weights(candidates: pd.DataFrame) -> None:
    with pytest.raises(ValidationError, match="constant"):
        prepare_scoring_inputs(candidates.assign(k=1.0), {"k": "higher"}, method="minmax")
    inputs = prepare_scoring_inputs(candidates, {"years": "higher"})
    for weights in ({"years": -1}, {"years": 0}, {"price": 1}, {"years": float("nan")}):
        with pytest.raises(ValidationError):
            inputs.score(weights)


# --------------------------------------------------------------------------- #
# G12-02 history / patterns, G12-03 success vs unsuccessful, G12-08 content
# --------------------------------------------------------------------------- #


@pytest.fixture
def deals() -> pd.DataFrame:
    months = pd.to_datetime(
        ["2026-01-10", "2026-01-25", "2026-02-08", "2026-02-20", "2026-03-03",
         "2026-03-17", "2026-04-04", "2026-04-28"]
    )
    return pd.DataFrame(
        {
            "closed_at": months,
            "outcome": ["lost", "won", "lost", "won", "won", "won", "lost", "won"],
            "bid": [30.0, 10.0, 28.0, 12.0, 14.0, 16.0, 26.0, 18.0],
            "response_days": [9, 3, 10, 4, 5, 2, 11, 3],
        }
    )


def test_history_and_pattern_discovery(deals: pd.DataFrame) -> None:
    deals = deals.assign(won=(deals["outcome"] == "won").astype(int))
    monthly = aggregate_by_period(
        deals, time_column="closed_at", frequency="month",
        aggregations=[{"column": "won", "fn": "sum", "name": "wins"},
                      {"column": "won", "fn": "count", "name": "deals"}],
    ).frame
    # Jan 1/2, Feb 1/2, Mar 2/2, Apr 1/2
    assert monthly["wins"].tolist() == [1, 1, 2, 1]
    assert monthly["deals"].tolist() == [2, 2, 2, 2]
    trend = detect_trend(
        monthly.assign(idx=range(len(monthly))), value_column="wins", order_by="idx"
    ).frame.iloc[0]
    # OLS slope of 1,1,2,1 on 0..3: x̄=1.5, ȳ=1.25, Sxy=0.5, Sxx=5 -> 0.1
    assert trend["trend_direction"] == "up"
    assert trend["trend_magnitude"] == pytest.approx(0.1)
    pop = period_over_period(monthly, value_column="wins", frequency="month").frame
    changes = pop["absolute_change"].tolist()
    assert math.isnan(changes[0]) or changes[0] is None
    assert changes[1:] == [0.0, 1.0, -1.0]


def test_success_vs_unsuccessful_is_descriptive(deals: pd.DataFrame) -> None:
    result = compare_segments(
        deals, segment_column="outcome", segment_a="won", segment_b="lost",
        value_columns=["bid", "response_days"],
    )
    rows = {r["metric"]: r for r in result.frame.to_dict(orient="records")}
    # won bids 10,12,14,16,18 -> 14 ; lost 30,28,26 -> 28
    assert rows["bid"]["a_value"] == 14.0 and rows["bid"]["b_value"] == 28.0
    # won days 3,4,5,2,3 -> 3.4 ; lost 9,10,11 -> 10
    assert rows["response_days"]["a_value"] == pytest.approx(3.4)
    assert rows["response_days"]["b_value"] == 10.0
    assert "descriptive_not_causal" in result.to_dict()["assumptions"]
    test = mann_whitney_u(
        deals.loc[deals.outcome == "won", "bid"], deals.loc[deals.outcome == "lost", "bid"]
    )
    # Complete separation, n=5 vs 3: U=0, exact two-sided p = 2/C(8,3) = 2/56
    assert test.statistic == 0.0
    assert test.p_value == pytest.approx(2 / 56)
    assert any("causation" in a for a in test.assumptions)


def test_content_performance() -> None:
    posts = pd.DataFrame(
        {
            "published": pd.to_datetime(
                ["2026-03-02", "2026-03-04", "2026-03-10", "2026-03-11", "2026-03-18"]
            ),
            "format": ["video", "article", "video", "article", "video"],
            "views": [1000, 400, 1400, 600, 1200],
            "engagements": [100, 20, 140, 30, 60],
            "tags": ["ai|data", "data", "ai", "careers|data", "ai|careers"],
        }
    )
    facade = AIDataFacade(target="views")
    weekly = facade.aggregate_by_period(
        posts, time_column="published", frequency="week", group_by=["format"],
        aggregations=[{"column": "views", "fn": "sum", "name": "views"},
                      {"column": "engagements", "fn": "sum", "name": "engagements"}],
    ).frame
    video = weekly[weekly["format"] == "video"]
    # Weeks starting Mon 2026-03-02, 03-09, 03-16: 1000, 1400, 1200
    assert video["views"].tolist() == [1000, 1400, 1200]
    comparison = facade.compare_segments(
        posts, segment_column="format", segment_a="video", segment_b="article",
        value_columns=["views"],
    ).frame
    row = comparison[comparison["metric"] == "views"].iloc[0]
    assert row["a_value"] == 1200.0 and row["b_value"] == 500.0  # (1000+1400+1200)/3, (400+600)/2
    tags = multi_value_frequencies(posts, "tags", policy=MultiValuePolicy(delimiters="|"))
    assert {r["value"]: r["rows"] for r in tags.to_records()} == {"ai": 3, "data": 3, "careers": 2}
    rate = posts["engagements"].sum() / posts["views"].sum()
    assert rate == pytest.approx(350 / 4600)
