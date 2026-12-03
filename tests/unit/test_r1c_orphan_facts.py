"""R1-C / NEW-NUMOTHER-001: unmatched fact rows are counted, reconciled and never ``verified``.

Fixture from docs/audit/independent/evidence/numeric_other/c2_new_candidates.py
(X1): 5 orders totalling 1070, of which 2 orders (1000) have no customer.

Policy under test (``unmatched_facts``):

* ``"report"`` (default): the aggregation follows the declared join; unmatched
  fact rows that the join keeps form a missing-key group, the ones it excludes
  are counted and totalled; ``status`` is ``fact_coverage_incomplete``.
* ``"refuse"``: a typed :class:`ValidationError` naming only counts.

Oracle: exact :class:`fractions.Fraction` sums and hand counts.
"""

from __future__ import annotations

from fractions import Fraction

import pandas as pd
import pytest

from aidatasetkit import AIDataFacade
from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.transform import cross_dataset as cross_module
from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate

HOWS = ("inner", "left", "right", "outer")


def _customers() -> pd.DataFrame:
    return pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})


def _orders() -> pd.DataFrame:
    return pd.DataFrame({"cid": [1, 1, 2, 3, 3], "amount": [10.0, 20, 40, 500, 500]})


def _contract(how: str, **kw) -> RelationshipContract:
    return RelationshipContract(left_on=("cid",), right_on=("cid",),
                                cardinality=Cardinality.ONE_TO_MANY,
                                duplicate_keys="allow", how=how, **kw)


def _agg(**kw):
    base = dict(group_by=["region"], fact_side="right",
                aggregations=[{"column": "amount", "fn": "sum", "name": "rev"},
                              {"column": "amount", "fn": "count", "name": "n"}])
    base.update(kw)
    return base


def _fsum(values) -> Fraction:
    return sum((Fraction(float(v)) for v in values if not pd.isna(v)), Fraction(0))


INPUT_TOTAL = Fraction(1070)


@pytest.mark.parametrize("how", HOWS)
def test_report_policy_accounts_for_every_fact_row(how):
    orders = _orders()
    result = cross_dataset_aggregate(_customers(), orders, _contract(how), **_agg())
    m = result.metrics
    assert m["fact_input_rows"] == 5
    assert m["unmatched_fact_rows"] == 2
    kept = how in {"right", "outer"}
    assert m["unmatched_fact_rows_retained"] == (2 if kept else 0)
    assert m["unmatched_fact_rows_excluded"] == (0 if kept else 2)
    assert m["fact_rows_aggregated"] == (5 if kept else 3)
    assert m["fact_rows_aggregated"] + m["unmatched_fact_rows_excluded"] == m["fact_input_rows"]
    # grain: every fact row counted at most once
    assert int(result.frame["n"].sum()) == m["fact_rows_aggregated"]
    # status is never verified while fact coverage is violated
    assert result.status == "fact_coverage_incomplete"
    assert result.to_dict()["status"] == "fact_coverage_incomplete"
    assert any(w.startswith("unmatched_fact_rows:2") for w in result.warnings)
    # exact reconciliation: input = aggregated (incl. missing-key group) + excluded
    rec = result.reconciliation["rev"]
    assert Fraction(rec["input_known_total"]) == INPUT_TOTAL == _fsum(orders["amount"])
    assert _fsum(result.frame["rev"]) == Fraction(rec["aggregated_known_total"])
    assert Fraction(rec["aggregated_known_total"]) + Fraction(rec["excluded_known_total"]) == INPUT_TOTAL
    assert Fraction(rec["excluded_known_total"]) == (Fraction(0) if kept else Fraction(1000))
    assert result.to_dict()["reconciliation"]["rev"] == rec


@pytest.mark.parametrize("how", ["right", "outer"])
def test_kept_orphans_form_missing_key_group(how):
    result = cross_dataset_aggregate(_customers(), _orders(), _contract(how), **_agg())
    totals = {(None if pd.isna(r.region) else r.region): float(r.rev)
              for r in result.frame.itertuples()}
    assert totals == {"N": 30.0, "S": 40.0, None: 1000.0}


@pytest.mark.parametrize("how", HOWS)
def test_refuse_policy(how):
    with pytest.raises(ValidationError, match="2 fact row"):
        cross_dataset_aggregate(_customers(), _orders(), _contract(how),
                                **_agg(unmatched_facts="refuse"))


@pytest.mark.parametrize("how", HOWS)
def test_full_coverage_is_verified(how):
    orders = _orders().iloc[:3]
    result = cross_dataset_aggregate(_customers(), orders, _contract(how),
                                     **_agg(unmatched_facts="refuse"))
    assert result.status == "verified"
    assert result.metrics["unmatched_fact_rows"] == 0
    assert Fraction(result.reconciliation["rev"]["excluded_known_total"]) == 0
    assert _fsum(result.frame["rev"]) == Fraction(70)


def test_left_join_dimension_rows_without_facts_are_not_counted_as_facts():
    customers = pd.DataFrame({"cid": [1, 2, 4], "region": ["N", "S", "W"]})
    orders = _orders().iloc[:3]
    result = cross_dataset_aggregate(customers, orders, _contract("left"), **_agg())
    assert result.metrics["fact_rows_aggregated"] == 3
    assert result.metrics["unmatched_fact_rows"] == 0
    assert result.status == "verified"
    assert int(result.frame["n"].sum()) == 3


def test_null_fact_keys_dropped_by_contract_are_unmatched():
    orders = pd.DataFrame({"cid": [1.0, 2.0, None], "amount": [10.0, 40.0, 7.5]})
    customers = pd.DataFrame({"cid": [1.0, 2.0], "region": ["N", "S"]})
    result = cross_dataset_aggregate(customers, orders, _contract("right", null_keys="drop"),
                                     **_agg())
    assert result.metrics["unmatched_fact_rows"] == 1
    assert result.metrics["unmatched_fact_rows_excluded"] == 1
    assert Fraction(result.reconciliation["rev"]["excluded_known_total"]) == Fraction(15, 2)
    assert result.status == "fact_coverage_incomplete"


def test_fact_side_left_many_to_one():
    orders = _orders()
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",),
                                    cardinality=Cardinality.MANY_TO_ONE,
                                    duplicate_keys="allow", how="left")
    result = cross_dataset_aggregate(orders, _customers(), contract, **_agg(fact_side="left"))
    assert result.metrics["unmatched_fact_rows"] == 2
    assert result.metrics["unmatched_fact_rows_retained"] == 2
    assert _fsum(result.frame["rev"]) == INPUT_TOTAL
    assert result.status == "fact_coverage_incomplete"


def test_unknown_amounts_are_not_reported_as_zero():
    orders = pd.DataFrame({"cid": [1, 3], "amount": [10.0, None]})
    result = cross_dataset_aggregate(_customers(), orders, _contract("inner"), **_agg())
    rec = result.reconciliation["rev"]
    # the excluded amount is unknown: it is counted, never summed as zero
    assert rec["excluded_unknown_rows"] == 1
    assert rec["input_unknown_rows"] == 1
    assert rec["aggregated_unknown_rows"] == 0
    assert rec["excluded_known_total"] == 0.0
    assert result.metrics["unmatched_fact_rows_excluded"] == 1
    assert result.status == "fact_coverage_incomplete"


def test_duplicated_fact_rows_are_refused(monkeypatch):
    """Defence in depth: a join that repeats a fact row must not be aggregated."""
    real = cross_module.apply_validated_join

    def duplicating(left, right, contract, *, limits=None):
        joined = real(left, right, contract, limits=limits)
        frame = pd.concat([joined.frame, joined.frame.iloc[:1]], ignore_index=True)

        class _Joined:
            pass

        out = _Joined()
        out.frame = frame
        return out

    monkeypatch.setattr(cross_module, "apply_validated_join", duplicating)
    with pytest.raises(ValidationError, match="double"):
        cross_dataset_aggregate(_customers(), _orders().iloc[:3], _contract("inner"), **_agg())


def test_unknown_policy_rejected():
    with pytest.raises(ValueError, match="unmatched_facts"):
        cross_dataset_aggregate(_customers(), _orders(), _contract("inner"),
                                **_agg(unmatched_facts="ignore"))


def test_facade_and_agent_payload_carry_status():
    result = AIDataFacade(target="amount").cross_dataset_aggregate(_customers(), _orders(), _contract("inner"),
                                                    **_agg())
    assert result.status == "fact_coverage_incomplete"
    payload = result_payload(result)
    assert payload["evidence"]["status"] == "fact_coverage_incomplete"
    assert payload["evidence"]["metrics"]["unmatched_fact_rows"] == 2
