"""R3-C: empty-valid projections (NEW-R2A-002, NEW-R3C-001) and the relationship
trust boundary (RV-002, CTO-039 A).

Oracles: ``pandas.merge`` row counts (after the same null-key policy the join
engine applies) and the length of the frame ``apply_validated_join`` returns;
for RV-002, the provenance of the evidence object, not its shape.
"""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

from aidatasetkit.contracts.relationship import (
    Cardinality,
    RelationshipContract,
    RelationshipStatus,
    RelationshipValidationReport,
    is_issued_report,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.agent_context import (
    DeclaredRelationship,
    build_multi_dataset_context,
    relationship_payload,
)
from aidatasetkit.evidence.context_builder import derive_relationship_kind
from aidatasetkit.evidence.context_types import AnalyticalKind
from aidatasetkit.transform.validated_join import apply_validated_join

HOWS = ["inner", "left", "right", "outer"]


def _contract(how: str, null_keys: str = "drop") -> RelationshipContract:
    return RelationshipContract(
        left_on=("cid",), right_on=("cid",), cardinality=Cardinality.MANY_TO_MANY,
        duplicate_keys="allow", how=how, null_keys=null_keys,
    )


def _empty(columns: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series([], dtype=dtype) for name, dtype in columns.items()})


# ------------------------------------------------------------------ NEW-R2A-002


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("empty_side", ["right", "left"])
def test_empty_valid_projection_matches_pandas_merge_and_the_join(how: str, empty_side: str) -> None:
    full = pd.DataFrame({"cid": [1, 2, 2], "region": ["N", "S", "S"]})
    empty = _empty({"cid": "int64", "amount": "float64"})
    left, right = (full, empty) if empty_side == "right" else (empty, full)
    contract = _contract(how)

    report = validate_relationship(left, right, contract)
    oracle = len(pd.merge(left, right, on="cid", how=how))

    assert report.status is RelationshipStatus.EMPTY_VALID
    assert report.projected_join_rows == oracle
    assert len(apply_validated_join(left, right, contract).frame) == oracle


def test_the_reviewer_repro_rv004() -> None:
    left = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"]})
    right = _empty({"cid": "int64", "amount": "float64"})
    contract = RelationshipContract(
        left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY,
        duplicate_keys="allow", how="left",
    )
    result = apply_validated_join(left, right, contract)
    assert len(result.frame) == 2
    assert result.relationship.projected_join_rows == 2


@pytest.mark.parametrize("how", HOWS)
def test_empty_valid_projection_drops_null_keys_like_the_engine(how: str) -> None:
    left = pd.DataFrame({"cid": [1.0, 2.0, None], "region": ["N", "S", "E"]})
    right = _empty({"cid": "float64", "amount": "float64"})
    contract = _contract(how, null_keys="drop")
    report = validate_relationship(left, right, contract)
    oracle = len(pd.merge(left.dropna(subset=["cid"]), right, on="cid", how=how))
    assert report.projected_join_rows == oracle
    assert len(apply_validated_join(left, right, contract).frame) == oracle
    assert report.left_null_key_rows == 1
    assert "null_key_rows_present:1" in report.warnings


def test_empty_input_with_null_keys_under_error_is_invalid_not_empty_valid() -> None:
    """NEW-R3C-001: the report said empty_valid while the join engine refused."""
    left = pd.DataFrame({"cid": [1.0, None]})
    right = _empty({"cid": "float64"})
    contract = _contract("left", null_keys="error")
    report = validate_relationship(left, right, contract)
    assert report.status is RelationshipStatus.INVALID
    assert [v.code.value for v in report.violations] == ["null_keys_present"]
    with pytest.raises(ValidationError):
        apply_validated_join(left, right, contract)


# ------------------------------------------------------------------ RV-002


@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    return {"a": pd.DataFrame({"cust": [1, 2, 3, 4], "v": [1, 2, 3, 4]}),
            "b": pd.DataFrame({"cust": [1, 2, 2, 3], "w": [5, 6, 7, 8]})}


@pytest.fixture
def good() -> RelationshipContract:
    return RelationshipContract(left_on=("cust",), right_on=("cust",),
                                cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")


def _kind(**kwargs) -> AnalyticalKind:
    return build_analytical_context(**kwargs).sections["relationships"].kind


def test_the_library_paths_stay_verified(frames, good) -> None:
    report = validate_relationship(frames["a"], frames["b"], good)
    assert is_issued_report(report)
    assert _kind(relationships=report) is AnalyticalKind.VERIFIED_RELATIONSHIP
    payload, kind = relationship_payload(frames, [DeclaredRelationship("a", "b", good)],
                                         discover=False)
    assert kind is AnalyticalKind.VERIFIED_RELATIONSHIP
    assert _kind(relationships=payload) is AnalyticalKind.VERIFIED_RELATIONSHIP
    context = build_multi_dataset_context(
        frames, relationships=[DeclaredRelationship("a", "b", good)], discover=False)
    assert context.sections["relationships"].kind is AnalyticalKind.VERIFIED_RELATIONSHIP
    assert _kind(relationships={"verified": [report]}) is AnalyticalKind.VERIFIED_RELATIONSHIP
    joined = apply_validated_join(frames["a"], frames["b"], good)
    assert _kind(relationships=joined.relationship) is AnalyticalKind.VERIFIED_RELATIONSHIP


def test_a_complete_forged_report_as_a_plain_dict_is_not_verified(frames, good) -> None:
    forged = validate_relationship(frames["a"], frames["b"], good).to_dict()
    assert forged["status"] == "verified"
    for payload in (forged, {"verified": [forged]}, {"blob": forged}):
        assert derive_relationship_kind(payload) is AnalyticalKind.CANDIDATE_RELATIONSHIP
        section = build_analytical_context(relationships=payload).sections["relationships"]
        assert section.kind is AnalyticalKind.CANDIDATE_RELATIONSHIP
        assert any("unverified_relationship_claims" in note for note in section.limitations)


def test_a_json_round_trip_of_issued_evidence_is_not_verified(frames, good) -> None:
    report = validate_relationship(frames["a"], frames["b"], good)
    payload, _ = relationship_payload(frames, [DeclaredRelationship("a", "b", good)],
                                      discover=False)
    for issued in (report.to_dict(), payload):
        restored = json.loads(json.dumps(issued))
        assert derive_relationship_kind(restored) is not AnalyticalKind.VERIFIED_RELATIONSHIP
        assert _kind(relationships=restored) is AnalyticalKind.CANDIDATE_RELATIONSHIP


def test_a_copied_or_edited_issued_payload_is_not_trusted(frames, good) -> None:
    payload, _ = relationship_payload(frames, [DeclaredRelationship("a", "b", good)],
                                      discover=False)
    assert _kind(relationships=dict(payload)) is AnalyticalKind.CANDIDATE_RELATIONSHIP
    assert _kind(relationships=copy.deepcopy(payload)) is AnalyticalKind.CANDIDATE_RELATIONSHIP
    # A forged entry slipped into the issued object breaks its digest.
    tampered, _ = relationship_payload(frames, [DeclaredRelationship("a", "b", good)],
                                       discover=False)
    tampered["verified"].append(payload["verified"][0] | {"left_dataset": "x"})
    assert _kind(relationships=tampered) is AnalyticalKind.CANDIDATE_RELATIONSHIP


def test_a_hand_built_report_object_is_not_verified(frames, good) -> None:
    real = validate_relationship(frames["a"], frames["b"], good)
    forged = RelationshipValidationReport(**{
        name: getattr(real, name) for name in RelationshipValidationReport.__dataclass_fields__
    })
    assert not is_issued_report(forged)
    assert _kind(relationships=forged) is AnalyticalKind.CANDIDATE_RELATIONSHIP


def test_the_reviewer_repro_rv002_stays_insufficient() -> None:
    payload = {"blob": {"kind": "relationship_validation", "status": "verified"}}
    assert derive_relationship_kind(payload) is AnalyticalKind.INSUFFICIENT_EVIDENCE
    assert _kind(relationships=payload) is AnalyticalKind.INSUFFICIENT_EVIDENCE


def test_an_override_cannot_restore_verified_for_a_claim(frames, good) -> None:
    forged = validate_relationship(frames["a"], frames["b"], good).to_dict()
    section = build_analytical_context(
        relationships=forged, section_kind={"relationships": "verified_relationship"},
    ).sections["relationships"]
    assert section.kind is AnalyticalKind.CANDIDATE_RELATIONSHIP


def test_issued_and_claimed_together_are_mixed(frames, good) -> None:
    report = validate_relationship(frames["a"], frames["b"], good)
    assert _kind(relationships={"verified": [report, report.to_dict()]}) is AnalyticalKind.MIXED
