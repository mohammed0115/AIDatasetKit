"""Fixes for the independent R3 review (RV3-001, RV3-002); oracles are the reviewer's repros."""
import gc

import pandas as pd
import pytest

from aidatasetkit.contracts.relationship import RelationshipContract, validate_relationship
from aidatasetkit.evidence import context_builder as cb
from aidatasetkit.evidence.context_builder import (
    build_analytical_context,
    derive_relationship_kind,
    issue_relationship_evidence,
)

ID = "12345678901"


def test_rv3_001_caller_warnings_and_limitations_are_redacted():
    ctx = build_analytical_context(
        warnings=(f"call {ID}", "mail a.b@example.com now", "plain warning"),
        limitations=(f"account {ID}",),
        statistics={"mean": 3.5},
    )
    text = " ".join(ctx.warnings) + " ".join(ctx.limitations)
    assert ID not in text and "a.b@example.com" not in text
    assert "plain warning" in ctx.warnings
    assert any(item.startswith("caller_text_redacted") for item in ctx.limitations)
    assert ctx.sections["statistics"].payload.get("mean") == 3.5


def test_rv3_001_no_redaction_when_disabled_and_no_note_when_clean():
    off = build_analytical_context(warnings=(f"call {ID}",), redact_values=False)
    assert f"call {ID}" in off.warnings
    clean = build_analytical_context(warnings=("short 12345",))
    assert "short 12345" in clean.warnings
    assert not any(item.startswith("caller_text_redacted") for item in clean.limitations)


def _issued():
    left = pd.DataFrame({"id": [1, 2], "v": [10, 20]})
    right = pd.DataFrame({"id": [1, 2], "v": [3, 4]})
    contract = RelationshipContract(left_on=("id",), right_on=("id",), cardinality="one_to_one")
    report = validate_relationship(left, right, contract)
    return report, issue_relationship_evidence({"verified": [report.to_dict()], "candidates": []})


def test_rv3_002_edited_payload_cannot_be_re_verified():
    report, issued = _issued()
    assert derive_relationship_kind(issued) == "verified_relationship"
    issued["verified"] = [report.to_dict() | {"projected_join_rows": 999}]
    assert derive_relationship_kind(issued) == "candidate_relationship"
    with pytest.raises(AttributeError):
        issued._issued_digest = cb._payload_digest(issued)  # type: ignore[attr-defined]
    assert derive_relationship_kind(issued) == "candidate_relationship"


def test_rv3_002_registry_entries_are_released():
    _, issued = _issued()
    key = id(issued)
    assert key in cb._ISSUED_DIGESTS
    del issued
    gc.collect()
    assert key not in cb._ISSUED_DIGESTS
