"""R1-C / NUM-009: null group keys never silently remove observations.

Policy under test (``missing_groups``), shared by every consumer of
``aggregate_by_period``:

* ``"keep"`` (default): rows whose group key is missing form their own group
  (the key is null); totals are conserved and the count is reported.
* ``"refuse"``: a typed :class:`ValidationError` naming only counts.

Oracles: exact :class:`fractions.Fraction` sums of the input amounts and
hand-counted rows. The library output is never used as its own oracle.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from aidatasetkit import AIDataFacade
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.trends import aggregate_by_period, financial_trend


def _v10() -> pd.DataFrame:
    """docs/audit/independent/evidence/p1_numeric/v10_num009.py fixture."""
    return pd.DataFrame({
        "t": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]),
        "region": ["N", None, "N"],
        "rev": [100.0, 1000.0, 100.0],
        "cost": [50.0, 50.0, 50.0],
    })


def _mixed() -> pd.DataFrame:
    return pd.DataFrame({
        "t": pd.to_datetime([
            "2024-01-03", "2024-01-09", "2024-02-01", "2024-02-11", "2024-03-15",
            "2024-03-20", "2024-03-21",
        ]),
        "region": ["N", np.nan, "S", None, "S", "N", None],
        "branch": ["b1", "b1", None, "b2", "b2", "b1", None],
        "rev": [10.25, 0.1, 3.3, 7.0, 1e-3, 2.5, 99.75],
        "cost": [1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    })


def _fsum(values) -> Fraction:
    return sum((Fraction(float(v)) for v in values if not pd.isna(v)), Fraction(0))


def _totals_by_group(frame: pd.DataFrame, period: str, keys: list[str], col: str):
    out = {}
    for row in frame[[period, *keys, col]].itertuples(index=False, name=None):
        *k, value = row
        out[tuple(None if pd.isna(x) else x for x in k)] = value
    return out


# --------------------------------------------------------------------------- #
# aggregate_by_period
# --------------------------------------------------------------------------- #

def test_aggregate_by_period_default_keeps_null_group_and_conserves_total():
    frame = _v10()
    result = aggregate_by_period(
        frame, time_column="t", frequency="month",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    out = result.frame
    assert _fsum(out["rev"]) == _fsum(frame["rev"]) == Fraction(1200)
    totals = _totals_by_group(out, "period", ["region"], "rev")
    assert totals == {("2024-01", "N"): 200.0, ("2024-01", None): 1000.0}
    assert result.metrics["missing_group_key_rows"] == 1
    assert any(w.startswith("missing_group_key_rows_kept:1") for w in result.warnings)
    assert result.parameters["missing_groups"] == "keep"


def test_aggregate_by_period_refuse_policy():
    with pytest.raises(ValidationError, match="1 row"):
        aggregate_by_period(
            _v10(), time_column="t", frequency="month", missing_groups="refuse",
            aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
        )


def test_aggregate_by_period_refuse_accepts_complete_keys():
    frame = _v10().assign(region=["N", "S", "N"])
    result = aggregate_by_period(
        frame, time_column="t", frequency="month", missing_groups="refuse",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    assert result.metrics["missing_group_key_rows"] == 0
    assert not any("missing_group" in w for w in result.warnings)


def test_aggregate_by_period_rejects_unknown_policy():
    with pytest.raises(ValueError, match="missing_groups"):
        aggregate_by_period(
            _v10(), time_column="t", frequency="month", missing_groups="drop",
            aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
        )


@pytest.mark.parametrize("missing_periods", ["omit", "complete"])
def test_composite_group_keys_conserve_every_amount(missing_periods):
    frame = _mixed()
    result = aggregate_by_period(
        frame, time_column="t", frequency="month", missing_periods=missing_periods,
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"},
                      {"column": "rev", "fn": "count", "name": "n"}],
        group_by=["region", "branch"],
    )
    out = result.frame
    # Every input row (hand count: 7) is represented in exactly one output group.
    assert int(out["n"].fillna(0).sum()) == 7
    # NaN/None mixes form one missing-key group per period.
    assert result.metrics["missing_group_key_rows"] == 4
    # Exact reconciliation with Fraction: per-group float sums vs exact input total.
    oracle = _fsum(frame["rev"])
    assert abs(_fsum(out["rev"]) - oracle) <= Fraction(1, 10**12)
    # Hand oracle per (period, region, branch)
    expected = {
        ("2024-01", "N", "b1"): 10.25, ("2024-01", None, "b1"): 0.1,
        ("2024-02", "S", None): 3.3, ("2024-02", None, "b2"): 7.0,
        ("2024-03", "S", "b2"): 1e-3, ("2024-03", "N", "b1"): 2.5,
        ("2024-03", None, None): 99.75,
    }
    got = {k: v for k, v in _totals_by_group(out, "period", ["region", "branch"], "rev").items()
           if not pd.isna(v)}
    if missing_periods == "complete":
        got = {k: v for k, v in got.items() if k in expected or v != 0}
    assert got == pytest.approx(expected)


@pytest.mark.skipif(
    int(pd.__version__.split(".")[0]) < 3,
    reason="pandas<3 groupby observed=False default: NEW-CAP-003 (group_aggregate, owned by R2)",
)
def test_categorical_group_with_missing_key_is_kept():
    frame = _v10().assign(region=pd.Categorical(["N", None, "N"], categories=["N", "S"]))
    result = aggregate_by_period(
        frame, time_column="t", frequency="month",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    assert _fsum(result.frame["rev"]) == Fraction(1200)
    # no fabricated row for the unused category "S"
    assert len(result.frame) == 2


def test_facade_aggregate_by_period_uses_same_policy():
    facade = AIDataFacade(target="rev")
    result = facade.aggregate_by_period(
        _v10(), time_column="t", frequency="month",
        aggregations=[{"column": "rev", "fn": "sum", "name": "rev"}], group_by=["region"],
    )
    assert _fsum(result.frame["rev"]) == Fraction(1200)


# --------------------------------------------------------------------------- #
# financial_trend
# --------------------------------------------------------------------------- #

def test_financial_trend_default_keeps_null_region_and_reconciles():
    frame = _v10()
    result = financial_trend(frame, time_column="t", frequency="month", revenue_column="rev",
                             cost_column="cost", group_by=["region"])
    table = result.table
    assert _fsum(table["revenue"]) == _fsum(frame["rev"]) == Fraction(1200)
    assert _fsum(table["cost"]) == _fsum(frame["cost"]) == Fraction(150)
    assert int(table["rows"].sum()) == len(frame)
    null_row = table[table["region"].isna()].iloc[0]
    assert float(null_row["revenue"]) == 1000.0
    assert float(null_row["margin"]) == 950.0
    assert result.missing_group_key_rows == 1
    assert "missing_group_key_rows_kept:1" in result.warnings
    payload = result.to_dict()
    assert payload["missing_group_key_rows"] == 1
    assert sum(p["revenue"] for p in payload["periods"]) == 1200.0


def test_financial_trend_refuse_policy():
    with pytest.raises(ValidationError):
        financial_trend(_v10(), time_column="t", frequency="month", revenue_column="rev",
                        cost_column="cost", group_by=["region"], missing_groups="refuse")


def test_financial_trend_unknown_amount_in_null_group_is_never_zero():
    frame = _v10()
    frame.loc[1, "rev"] = np.nan
    result = financial_trend(frame, time_column="t", frequency="month", revenue_column="rev",
                             cost_column="cost", group_by=["region"])
    null_row = result.table[result.table["region"].isna()].iloc[0]
    assert pd.isna(null_row["revenue"])
    assert pd.isna(null_row["margin"])
    assert bool(null_row["incomplete"]) is True
    # the null group's period is reported incomplete, not silently complete
    assert any(label.endswith("2024-01") for label in result.incomplete_periods)
    assert len(result.incomplete_periods) == 1


def test_financial_trend_without_group_by_unchanged():
    result = financial_trend(_v10(), time_column="t", frequency="month", revenue_column="rev",
                             cost_column="cost")
    assert float(result.table["revenue"].iloc[0]) == 1200.0
    assert result.missing_group_key_rows == 0
    assert result.warnings == ()


def test_facade_financial_trend_default_keeps_null_group():
    result = AIDataFacade(target="rev").financial_trend(
        _v10(), time_column="t", frequency="month", revenue_column="rev",
        cost_column="cost", group_by=["region"])
    assert _fsum(result.table["revenue"]) == Fraction(1200)
