"""Independent-review findings RV-001, RV-002 and RV-003 (R1/R2 review, Grok 4.7).

Oracles are hand-written expectations from the reviewer's reproductions in
``docs/review/R1_R2/repro/`` on branch ``review/r1-r2-independent``. Synthetic
data only.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from aidatasetkit.contracts.relationship import (
    Cardinality,
    RelationshipContract,
    validate_relationship,
)
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import (
    AnalyticalKind,
    build_analytical_context,
    derive_relationship_kind,
)

SECRET = 12345678901  # synthetic 11-digit identifier


class _Result:
    def __init__(self, frame: pd.DataFrame, evidence: dict | None = None) -> None:
        self.frame = frame
        self._evidence = evidence or {}

    def to_dict(self) -> dict:
        return {"operation_id": "probe", **self._evidence}


# --- RV-001: an inferred measure never exports an identifier-like integer ----------


def test_rv001_mixed_measure_column_does_not_leak_the_identifier():
    frame = pd.DataFrame({"revenue": [12.5, float(SECRET)]})
    payload = result_payload(_Result(frame))
    text = json.dumps(payload)
    assert str(SECRET) not in text and str(float(SECRET)) not in text
    assert payload["results"][0] == {"revenue": 12.5}
    assert payload["results"][1] == {"revenue": "[redacted]"}
    assert payload["result_privacy"]["redacted_cell_count"] == 1


def test_rv001_identifier_repeated_in_evidence_is_scrubbed():
    frame = pd.DataFrame({"revenue": [12.5, SECRET]})
    payload = result_payload(_Result(frame, {"top": {"max": SECRET}}))
    assert str(SECRET) not in json.dumps(payload)


@pytest.mark.parametrize("value", [99_999_999, 123_456_789.5, 4.2e12 + 0.25])
def test_rv001_ordinary_and_fractional_measures_stay_clear(value):
    frame = pd.DataFrame({"revenue": [12.5, value]})
    payload = result_payload(_Result(frame))
    assert payload["results"][1] == {"revenue": value}


def test_rv001_a_declared_measure_exports_large_integers_in_clear():
    frame = pd.DataFrame({"revenue": [12.5, float(SECRET)]})
    payload = result_payload(_Result(frame), column_roles={"revenue": "measure"})
    assert payload["results"][1] == {"revenue": float(SECRET)}


# --- RV-002: a validation-shaped flag is not a verified relationship -----------------


def _real_report() -> dict:
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame({"k": [1, 2, 2]})
    contract = RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY
    )
    return validate_relationship(left, right, contract).to_dict()


@pytest.mark.parametrize(
    "forged",
    [
        {"kind": "relationship_validation", "status": "verified"},
        {"kind": "relationship_validation", "status": "verified", "violations": []},
        {"kind": "relationship_validation", "status": "verified", "violations": None},
    ],
)
def test_rv002_forged_flags_are_insufficient_evidence(forged):
    payload = {"blob": forged}
    assert derive_relationship_kind(payload) is AnalyticalKind.INSUFFICIENT_EVIDENCE
    context = build_analytical_context(relationships=payload)
    assert context.sections["relationships"].kind is AnalyticalKind.INSUFFICIENT_EVIDENCE


def test_rv002_a_real_report_is_still_verified():
    report = _real_report()
    assert report["status"] == "verified"
    # CTO-039 (R3-C): a complete to_dict() is plain data of unverifiable origin; it
    # counts as a candidate. Only the report object validate_relationship issued
    # in this process is verified evidence.
    assert derive_relationship_kind({"r": report}) is AnalyticalKind.CANDIDATE_RELATIONSHIP
    left = pd.DataFrame({"k": [1, 2]})
    right = pd.DataFrame({"k": [1, 2, 2]})
    contract = RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY
    )
    issued = validate_relationship(left, right, contract)
    assert derive_relationship_kind({"r": issued}) is AnalyticalKind.VERIFIED_RELATIONSHIP


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("violations"),
        lambda r: r.pop("contract"),
        lambda r: r["contract"].update(left_on=[]),
        lambda r: r.update(matched_key_count="2"),
        lambda r: r.update(left_row_count=-1),
        lambda r: r.update(projected_join_rows=True),
        lambda r: r.pop("observed_cardinality"),
    ],
)
def test_rv002_an_incomplete_report_is_not_verified(mutate):
    report = _real_report()
    mutate(report)
    assert derive_relationship_kind({"r": report}) is AnalyticalKind.INSUFFICIENT_EVIDENCE


# --- RV-003: a name under an unlisted name key is redacted ---------------------------


@pytest.mark.parametrize("key", ["arabic_name", "name", "displayName", "patron_name"])
def test_rv003_name_text_is_redacted_and_numbers_survive(key):
    person = "لينا أحمد"  # synthetic
    context = build_analytical_context(statistics={key: person, "mean": 3.5})
    payload = context.sections["statistics"].payload
    assert person not in json.dumps(payload, ensure_ascii=False)
    assert payload["mean"] == 3.5


@pytest.mark.parametrize("key", ["column_name", "metric_name", "test_name", "dataset_name"])
def test_rv003_structural_names_are_kept(key):
    context = build_analytical_context(statistics={key: "revenue", "mean": 3.5})
    assert context.sections["statistics"].payload[key] == "revenue"
