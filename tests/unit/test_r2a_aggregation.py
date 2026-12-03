"""R2-A: aggregation semantics (NUM-006, DEF-G12-002, NUM-007, NEW-CAP-003,
NUM-024, NUM-025, NUM-022, NUM-028, NEW-R1C-001, missing_groups default).

Acceptance criteria come from the independent audit
(docs/audit/independent/evidence/p1_numeric/REPORT.md,
numeric_other/REPORT.md, capabilities/reconciliation.csv). Oracles are
external only: hand arithmetic, :class:`fractions.Fraction`, plain pandas
primitives (``sum(min_count=1)``, ``pd.merge``). The library output is never
its own oracle.
"""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.contracts import Cardinality, RelationshipContract, validate_relationship
from aidatasetkit.contracts.relationship import RelationshipStatus
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform import (
    apply_transform,
    apply_validated_join,
    cross_dataset_aggregate,
    group_aggregate_operation,
    pivot_operation,
)
from aidatasetkit.trends import aggregate_by_period, financial_trend

nan = np.nan
_NUMERIC_FNS = ("sum", "mean", "median", "std")


def _agg(column: str, fn: str, name: str) -> dict[str, str]:
    return {"column": column, "fn": fn, "name": name}


def _records(frame: pd.DataFrame) -> list[dict]:
    out = []
    for row in frame.to_dict("records"):
        out.append({k: (None if (not isinstance(v, str) and pd.isna(v)) else v)
                    for k, v in row.items()})
    return out


# ---------------------------------------------------------------- NUM-006


@pytest.mark.parametrize("dtype", ["object", "string"])
@pytest.mark.parametrize("fn", _NUMERIC_FNS)
def test_num006_group_aggregate_refuses_text_for_numeric_fns(dtype, fn):
    """v07_num006: sum on text returned '100200'; mean/median/std raised TypeError."""
    frame = pd.DataFrame({"k": ["a", "a", "b"],
                          "amt": pd.Series(["100", "200", "5"], dtype=dtype)})
    with pytest.raises(ValidationError, match="amt"):
        apply_transform(frame, group_aggregate_operation(["k"], [_agg("amt", fn, "s")]))


@pytest.mark.parametrize("fn", _NUMERIC_FNS)
def test_num006_aggregate_by_period_refuses_text(fn):
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06"]),
                          "amt": ["100", "200"]})
    with pytest.raises(ValidationError):
        aggregate_by_period(frame, time_column="t", frequency="month",
                            aggregations=[_agg("amt", fn, "s")])


@pytest.mark.parametrize("fn", _NUMERIC_FNS)
def test_num006_pivot_refuses_text(fn):
    frame = pd.DataFrame({"i": ["r1", "r1"], "c": ["x", "x"], "v": ["1", "2"]})
    with pytest.raises(ValidationError):
        apply_transform(frame, pivot_operation(index=["i"], columns="c", values="v", aggfunc=fn))


def test_num006_bool_is_not_summed_silently():
    frame = pd.DataFrame({"k": ["a", "a"], "flag": [True, True]})
    with pytest.raises(ValidationError, match="flag"):
        apply_transform(frame, group_aggregate_operation(["k"], [_agg("flag", "sum", "s")]))


def test_num006_numeric_control_after_explicit_cast():
    """Acceptance: a numeric column gives 300.0 (= float('100') + float('200'))."""
    frame = pd.DataFrame({"k": ["a", "a", "b"],
                          "amt": pd.Series(["100", "200", "5"]).astype("float64")})
    out = apply_transform(frame, group_aggregate_operation(["k"], [_agg("amt", "sum", "s")]))
    assert _records(out.frame) == [{"k": "a", "s": float("100") + float("200")},
                                   {"k": "b", "s": 5.0}]


@pytest.mark.parametrize("fn", ["count", "min", "max"])
def test_num006_count_min_max_still_accept_text(fn):
    frame = pd.DataFrame({"k": ["a", "a"], "txt": ["b", "a"]})
    out = apply_transform(frame, group_aggregate_operation(["k"], [_agg("txt", fn, "s")]))
    expected = {"count": 2, "min": "a", "max": "b"}[fn]
    assert out.frame["s"].tolist() == [expected]


def test_num006_object_numbers_and_timedelta_still_aggregate():
    from decimal import Decimal

    frame = pd.DataFrame({"k": ["a", "a"],
                          "d": pd.Series([Decimal("0.10"), Decimal("0.20")], dtype=object),
                          "td": pd.to_timedelta([1, 2], unit="h")})
    out = apply_transform(frame, group_aggregate_operation(
        ["k"], [_agg("d", "sum", "d_sum"), _agg("td", "sum", "td_sum")]))
    assert out.frame["d_sum"].iloc[0] == Decimal("0.30")
    assert out.frame["td_sum"].iloc[0] == pd.Timedelta(hours=3)


def test_num006_cross_dataset_refuses_text_measure():
    dim = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
    facts = pd.DataFrame({"cid": [1, 1, 2], "amt": ["10", "20", "5"]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_MANY)
    with pytest.raises(ValidationError):
        cross_dataset_aggregate(dim, facts, contract, group_by=["region"],
                                aggregations=[_agg("amt", "sum", "rev")])


# ------------------------------------------------------------ DEF-G12-002


def _a2_group_frame() -> pd.DataFrame:
    return pd.DataFrame({"g": ["a", "a", "b", "b", "c"], "v": [1.0, nan, nan, nan, 3.0]})


def test_def_g12_002_group_aggregate_all_missing_sum_is_unknown():
    """a2 P1: b had sum 0.0; oracle pandas sum(min_count=1) -> NaN."""
    frame = _a2_group_frame()
    oracle = frame.groupby("g").v.sum(min_count=1).to_dict()
    out = apply_transform(frame, group_aggregate_operation(
        ["g"], [_agg("v", "sum", "s"), _agg("v", "mean", "m"), _agg("v", "count", "n")]))
    got = {row["g"]: row for row in _records(out.frame)}
    for key, value in oracle.items():
        assert (got[key]["s"] is None) == pd.isna(value)
        if not pd.isna(value):
            assert got[key]["s"] == value
    assert got["b"] == {"g": "b", "s": None, "m": None, "n": 0}
    # The observed count is reported: 1 group without any observed value,
    # 3 missing values skipped in total.
    assert out.metrics["sum_groups_without_observed_values"] == 1
    assert out.metrics["sum_missing_values_skipped"] == 3
    assert "sum_no_observed_values:s:1" in out.warnings
    assert "sum_skipped_missing_values:s:3" in out.warnings


def test_def_g12_002_fully_observed_sum_has_no_warning():
    frame = pd.DataFrame({"g": ["a", "a"], "v": [1, 2]})
    out = apply_transform(frame, group_aggregate_operation(["g"], [_agg("v", "sum", "s")]))
    assert out.frame["s"].tolist() == [3]
    assert out.frame["s"].dtype == np.int64
    assert out.warnings == ()
    assert out.metrics["sum_groups_without_observed_values"] == 0


def test_def_g12_002_aggregate_by_period():
    """a2 P2: Jan and Mar had s=0.0."""
    frame = pd.DataFrame({
        "t": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-03", "2024-03-04"]),
        "v": [nan, nan, 5.0, nan]})
    result = aggregate_by_period(frame, time_column="t", frequency="month",
                                 aggregations=[_agg("v", "sum", "s"), _agg("v", "count", "n")])
    assert _records(result.frame) == [
        {"period": "2024-01", "s": None, "n": 0},
        {"period": "2024-02", "s": 5.0, "n": 1},
        {"period": "2024-03", "s": None, "n": 0},
    ]
    assert "sum_no_observed_values:s:2" in result.warnings


def test_def_g12_002_pivot_sum_cell_without_observed_values():
    """a2 P3: cell (r1, x) had 0.0; count stays 0 (a count of nothing is 0)."""
    frame = pd.DataFrame({"i": ["r1", "r1", "r2"], "x": ["x", "x", "y"], "v": [nan, nan, 2.0]})
    out = apply_transform(frame, pivot_operation(index=["i"], columns="x", values="v",
                                                 aggfunc="sum"))
    assert _records(out.frame) == [{"i": "r1", "x": None, "y": None},
                                   {"i": "r2", "x": None, "y": 2.0}]
    counted = apply_transform(frame, pivot_operation(index=["i"], columns="x", values="v",
                                                     aggfunc="count"))
    assert counted.frame.loc[0, "x"] == 0


def test_def_g12_002_cross_dataset_left_join():
    """a2 P4: B (all-NaN fact) and E (no fact) had rev 0.0."""
    cust = pd.DataFrame({"cid": ["A", "B", "E"], "seg": ["s1", "s1", "s2"]})
    fact = pd.DataFrame({"cid": ["A", "A", "B"], "rev": [10.0, 5.0, nan]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_MANY, how="left",
                                    duplicate_keys="allow")
    out = cross_dataset_aggregate(cust, fact, contract, group_by=["cid"],
                                  aggregations=[_agg("rev", "sum", "rev"), _agg("rev", "count", "n")])
    assert _records(out.frame) == [{"cid": "A", "rev": 15.0, "n": 2},
                                   {"cid": "B", "rev": None, "n": 0},
                                   {"cid": "E", "rev": None, "n": 0}]
    by_seg = cross_dataset_aggregate(cust, fact, contract, group_by=["seg"],
                                     aggregations=[_agg("rev", "sum", "rev")])
    assert _records(by_seg.frame) == [{"seg": "s1", "rev": 15.0}, {"seg": "s2", "rev": None}]


# ------------------------------------------------------- missing_groups default


def test_group_aggregate_default_keeps_missing_group_keys():
    """CTO-037 §21: the default must not silently produce misleading totals."""
    frame = pd.DataFrame({"r": ["N", None, "N"], "v": [100.0, 1000.0, 100.0]})
    out = apply_transform(frame, group_aggregate_operation(["r"], [_agg("v", "sum", "s")]))
    total = sum(Fraction(x) for x in out.frame["s"])
    assert total == Fraction(1200)
    assert out.operation.parameters["missing_groups"] == "keep"
    assert out.metrics["missing_group_key_rows"] == 1
    assert "missing_group_key_rows_kept:1" in out.warnings


def test_group_aggregate_explicit_drop_is_reported():
    frame = pd.DataFrame({"r": ["N", None, "N"], "v": [100.0, 1000.0, 100.0]})
    out = apply_transform(frame, group_aggregate_operation(
        ["r"], [_agg("v", "sum", "s")], missing_groups="drop"))
    assert out.frame["s"].tolist() == [200.0]
    assert out.metrics["dropped_missing_group_rows"] == 1
    assert "dropped_missing_group_rows:1" in out.warnings


def test_pivot_drop_is_reported():
    frame = pd.DataFrame({"i": ["r1", None], "c": ["x", "x"], "v": [1.0, 2.0]})
    out = apply_transform(frame, pivot_operation(index=["i"], columns="c", values="v"))
    assert "dropped_missing_group_rows:1" in out.warnings


# ------------------------------------------------------------ NEW-CAP-003


def _categorical_frame() -> pd.DataFrame:
    return pd.DataFrame({"region": pd.Categorical(["N", "N", "S"], categories=["N", "S", "W"]),
                         "v": [1.0, 2.0, 5.0]})


def test_new_cap_003_group_aggregate_has_no_phantom_categories():
    """nc003: on pandas 2.1.4 an extra W row (sum 0.0, n 0) and a FutureWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = apply_transform(_categorical_frame(), group_aggregate_operation(
            ("region",), [_agg("v", "sum", "s"), _agg("v", "count", "n")]))
    assert [(str(r), s, n) for r, s, n in out.frame.itertuples(index=False)] == [
        ("N", 3.0, 2), ("S", 5.0, 1)]


def test_new_cap_003_aggregate_by_period_and_financial_trend():
    frame = _categorical_frame()
    t = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]),
                      "region": frame["region"], "revenue": [1.0, 2.0, 5.0],
                      "cost": [0.5, 0.5, 1.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        agg = aggregate_by_period(t, time_column="t", frequency="month", group_by=["region"],
                                  aggregations=[_agg("revenue", "sum", "rev")])
        fin = financial_trend(t, time_column="t", frequency="month", revenue_column="revenue",
                              cost_column="cost", group_by=["region"])
    assert [str(r) for r in agg.frame["region"]] == ["N", "S"]
    assert agg.frame["rev"].tolist() == [3.0, 5.0]
    assert [str(r) for r in fin.table["region"]] == ["N", "S"]
    assert fin.table["missing_period"].tolist() == [False, False]


def test_new_cap_003_categorical_with_missing_key_is_kept():
    frame = pd.DataFrame({"region": pd.Categorical(["N", None, "S"], categories=["N", "S", "W"]),
                          "v": [1.0, 7.0, 5.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = apply_transform(frame, group_aggregate_operation(("region",),
                                                               [_agg("v", "sum", "s")]))
    assert sorted(out.frame["s"].tolist()) == [1.0, 5.0, 7.0]


def test_new_cap_003_cross_dataset_categorical_group():
    dim = pd.DataFrame({"cid": [1, 2], "region": pd.Categorical(["N", "S"],
                                                                categories=["N", "S", "W"])})
    facts = pd.DataFrame({"cid": [1, 1, 2], "amt": [1.0, 2.0, 5.0]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_MANY)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = cross_dataset_aggregate(dim, facts, contract, group_by=["region"],
                                      aggregations=[_agg("amt", "sum", "rev")])
    assert [str(r) for r in out.frame["region"]] == ["N", "S"]
    assert out.frame["rev"].tolist() == [3.0, 5.0]


# ---------------------------------------------------------------- NUM-007


def _v08():
    cust = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"], "credit_limit": [1000., 500.]})
    orders = pd.DataFrame({"cid": [1, 1, 1, 2], "amount": [10., 20, 30, 40]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_MANY,
                                    duplicate_keys="allow")
    return cust, orders, contract


@pytest.mark.parametrize("fn", ["sum", "count", "mean", "median", "std"])
def test_num007_dimension_measure_refused(fn):
    """v08_num007: credit N=3000 (fan-out x3); oracle at customer grain is 1000."""
    cust, orders, contract = _v08()
    with pytest.raises(ValidationError, match="credit_limit"):
        cross_dataset_aggregate(cust, orders, contract, group_by=["region"],
                                aggregations=[_agg("amount", "sum", "rev"),
                                              _agg("credit_limit", fn, "credit")],
                                fact_side="right")


def test_num007_fact_side_sums_unchanged_and_min_max_allowed():
    cust, orders, contract = _v08()
    oracle = cust.merge(orders, on="cid").groupby("region").amount.sum().to_dict()
    out = cross_dataset_aggregate(cust, orders, contract, group_by=["region"],
                                  aggregations=[_agg("amount", "sum", "rev"),
                                                _agg("credit_limit", "max", "credit_max")],
                                  fact_side="right")
    assert dict(zip(out.frame["region"], out.frame["rev"], strict=True)) == oracle
    assert out.frame["credit_max"].tolist() == [1000.0, 500.0]


def test_num007_dimension_measure_refused_many_to_one_and_suffixed():
    orders = pd.DataFrame({"cid": [1, 1, 2], "amount": [10., 20, 40], "note": [1.0, 1.0, 1.0]})
    cust = pd.DataFrame({"cid": [1, 2], "note": [7.0, 8.0]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.MANY_TO_ONE)
    with pytest.raises(ValidationError):
        cross_dataset_aggregate(orders, cust, contract, group_by=["cid"],
                                aggregations=[_agg("note_y", "sum", "n")], fact_side="left")
    out = cross_dataset_aggregate(orders, cust, contract, group_by=["cid"],
                                  aggregations=[_agg("note", "sum", "n")], fact_side="left")
    assert out.frame["n"].tolist() == [2.0, 1.0]


def test_num007_one_to_one_dimension_measure_allowed():
    left = pd.DataFrame({"cid": [1, 2], "credit": [1000.0, 500.0]})
    right = pd.DataFrame({"cid": [1, 2], "amount": [5.0, 7.0]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_ONE)
    out = cross_dataset_aggregate(left, right, contract, group_by=["cid"],
                                  aggregations=[_agg("credit", "sum", "c")])
    assert out.frame["c"].tolist() == [1000.0, 500.0]


# ---------------------------------------------------------------- NUM-024


def test_num024_one_to_many_default_is_valid_on_one_to_many_data():
    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame({"k": [1, 1, 2, 2, 2, 3], "v": range(6)})
    contract = RelationshipContract(left_on=("k",), right_on=("k",),
                                    cardinality=Cardinality.ONE_TO_MANY)
    report = validate_relationship(left, right, contract)
    assert report.status is RelationshipStatus.VERIFIED
    assert report.observed_cardinality == "one_to_many"
    # The "one" side is still enforced: duplicated left keys are refused.
    bad = validate_relationship(right, left, RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY))
    assert bad.status is RelationshipStatus.INVALID


def test_num024_many_to_one_default_and_explicit_error_kept():
    many = pd.DataFrame({"k": [1, 1, 2]})
    one = pd.DataFrame({"k": [1, 2]})
    ok = validate_relationship(many, one, RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.MANY_TO_ONE))
    assert ok.status is RelationshipStatus.VERIFIED
    explicit = validate_relationship(many, one, RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.MANY_TO_ONE,
        duplicate_keys="error"))
    assert explicit.status is RelationshipStatus.INVALID
    one_to_one = validate_relationship(many, one, RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_ONE))
    assert one_to_one.status is RelationshipStatus.INVALID


def test_num024_resolved_policy_is_recorded():
    contract = RelationshipContract(left_on=("k",), right_on=("k",),
                                    cardinality=Cardinality.ONE_TO_MANY)
    assert contract.duplicate_keys == "allow"
    assert contract.to_dict()["duplicate_keys"] == "allow"
    m2m = RelationshipContract(left_on=("k",), right_on=("k",),
                               cardinality=Cardinality.MANY_TO_MANY)
    assert m2m.duplicate_keys == "error"
    with pytest.raises(ValueError):
        RelationshipContract(left_on=("k",), right_on=("k",),
                             cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="maybe")


# ---------------------------------------------------------------- NUM-025


def test_num025_completed_period_count_is_zero_and_sum_unknown():
    """a4: inserted Feb row had n=NaN; a count over zero rows is 0."""
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-03-04"]), "v": [1.0, 2.0]})
    result = aggregate_by_period(frame, time_column="t", frequency="month",
                                 missing_periods="complete",
                                 aggregations=[_agg("v", "sum", "s"), _agg("v", "count", "n")])
    assert _records(result.frame) == [
        {"period": "2024-01", "s": 1.0, "n": 1},
        {"period": "2024-02", "s": None, "n": 0},
        {"period": "2024-03", "s": 2.0, "n": 1},
    ]
    assert result.frame["n"].dtype == np.int64
    assert "missing_periods_completed_with_nulls:1" in result.warnings


# ---------------------------------------------------------------- NUM-022


def test_num022_margin_ratio_undefined_for_negative_revenue():
    """a3: rev -100 cost 50 gave margin_ratio 1.5."""
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-02-05"]),
                          "rev": [-100.0, 200.0], "cost": [50.0, 50.0]})
    result = financial_trend(frame, time_column="t", frequency="month",
                             revenue_column="rev", cost_column="cost")
    rows = _records(result.table)
    assert rows[0]["margin"] == -150.0
    assert rows[0]["margin_ratio"] is None
    assert rows[1]["margin_ratio"] == (200.0 - 50.0) / 200.0
    assert result.negative_revenue_periods == ("2024-01",)
    assert result.to_dict()["negative_revenue_periods"] == ["2024-01"]


# ---------------------------------------------------------------- NUM-028


def test_num028_float_precision_is_disclosed():
    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-05"]), "rev": [1.0], "cost": [0.0]})
    result = financial_trend(frame, time_column="t", frequency="month",
                             revenue_column="rev", cost_column="cost")
    assert any("float64" in item for item in result.limitations)


# ------------------------------------------------------- panel_from_financial


def test_panel_from_financial_propagates_warnings():
    from aidatasetkit.visualization.dashboard import panel_from_financial

    frame = pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-01-06"]),
                          "region": ["N", None], "rev": [100.0, 1000.0], "cost": [1.0, 1.0]})
    result = financial_trend(frame, time_column="t", frequency="month",
                             revenue_column="rev", cost_column="cost", group_by=["region"])
    panel = panel_from_financial(result, panel_id="p", title="t")
    assert "missing_group_key_rows_kept:1" in panel.notes


# ------------------------------------------------------------ NEW-R1C-001


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("empty_side", ["left", "right"])
def test_new_r1c_001_empty_valid_join_follows_how(how, empty_side):
    dim = pd.DataFrame({"cid": pd.Series([], dtype="int64"),
                        "region": pd.Series([], dtype=object)})
    facts = pd.DataFrame({"cid": [1, 2], "amount": [5.0, 7.0]})
    left, right = (dim, facts) if empty_side == "left" else (facts, dim)
    card = Cardinality.ONE_TO_MANY if empty_side == "left" else Cardinality.MANY_TO_ONE
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=card,
                                    how=how)
    result = apply_validated_join(left, right, contract)
    oracle = pd.merge(left, right, on="cid", how=how)
    assert result.relationship.status is RelationshipStatus.EMPTY_VALID
    assert len(result.frame) == len(oracle)
    assert set(result.frame.columns) == set(oracle.columns)
    assert sorted(result.frame["cid"].tolist()) == sorted(oracle["cid"].tolist())
    assert "empty_valid_join_result" in result.join.warnings


def test_new_r1c_001_cross_dataset_right_join_keeps_facts():
    dim = pd.DataFrame({"cid": pd.Series([], dtype="int64"),
                        "region": pd.Series([], dtype=object)})
    facts = pd.DataFrame({"cid": [1, 2], "amount": [5.0, 7.0]})
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.ONE_TO_MANY, how="right")
    out = cross_dataset_aggregate(dim, facts, contract, group_by=["region"],
                                  aggregations=[_agg("amount", "sum", "rev")])
    assert out.frame["rev"].tolist() == [12.0]
    assert out.metrics["unmatched_fact_rows_retained"] == 2
    assert out.status == "fact_coverage_incomplete"


@pytest.mark.parametrize("how", ["inner", "right"])
def test_new_r1c_001_empty_valid_join_enforces_declared_key_policies(how):
    """The empty-side join runs through the same engine, so the declared
    duplicate_keys / null_keys policies apply to the non-empty side as for any
    other join (the shortcut used to skip them)."""
    empty = pd.DataFrame({"k": pd.Series([], dtype="int64")})
    for other in (pd.DataFrame({"k": [1, 1]}), pd.DataFrame({"k": [1.0, None]})):
        contract = RelationshipContract(left_on=("k",), right_on=("k",),
                                        cardinality=Cardinality.ONE_TO_ONE, how=how)
        with pytest.raises(ValidationError):
            apply_validated_join(empty, other, contract)
