"""Human approval of gated plan steps (G2-ORC-01).

:func:`approve` validates the plan, then records who approved which gated
steps of *this exact plan*: the record holds the plan hash, so a plan changed
after approval no longer matches and :func:`aidatasetkit.orchestration.execute`
refuses it. The record also carries ``record_hash`` (SHA-256 of its other
fields) so an approval file edited after it was issued is refused.

What it does not do: authenticate the approver. ``record_hash`` detects
accidental or careless edits; it is not a signature, because anyone holding
the file can recompute it. Who may approve is the caller's decision.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aidatasetkit.core.exceptions import ApprovalError, PlanError, PlanValidationError
from aidatasetkit.orchestration.plan import Plan, canonical_json
from aidatasetkit.orchestration.validate import as_plan, validate_plan

__all__ = ["APPROVAL_SCHEMA", "Approval", "approve"]

APPROVAL_SCHEMA = "aidatasetkit.orchestration.approval/1"


@dataclass(frozen=True, slots=True)
class Approval:
    """A person's sign-off on gated steps of one version of a plan.

    ``approved_at`` is informational (UTC, ISO 8601); it is covered by
    ``record_hash`` but plays no part in matching the plan.
    """

    plan_hash: str
    plan_name: str
    approver: str
    steps: tuple[str, ...]
    reasons: Mapping[str, tuple[str, ...]]
    approved_at: str
    note: str = ""

    def _fields(self) -> dict[str, Any]:
        return {
            "schema": APPROVAL_SCHEMA,
            "plan_hash": self.plan_hash,
            "plan_name": self.plan_name,
            "approver": self.approver,
            "steps": list(self.steps),
            "reasons": {step: list(why) for step, why in sorted(self.reasons.items())},
            "approved_at": self.approved_at,
            "note": self.note,
        }

    @property
    def record_hash(self) -> str:
        """SHA-256 of the canonical JSON of every other field."""
        return hashlib.sha256(canonical_json(self._fields()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key and ``record_hash``."""
        return {**self._fields(), "record_hash": self.record_hash}

    def covers(self, plan: Plan, step_id: str) -> bool:
        """Whether this approval names ``step_id`` of exactly ``plan``."""
        return self.plan_hash == plan.plan_hash and step_id in self.steps

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Approval:
        """Read an approval record, refusing one edited after it was issued.

        Raises:
            ApprovalError: For a document that is not an approval or whose
                ``record_hash`` does not match its content.
        """
        try:
            if document.get("schema") != APPROVAL_SCHEMA:
                raise ApprovalError(f"Not an approval record (schema {APPROVAL_SCHEMA!r}).")
            approval = cls(
                plan_hash=str(document["plan_hash"]),
                plan_name=str(document["plan_name"]),
                approver=str(document["approver"]),
                steps=tuple(str(step) for step in document["steps"]),
                reasons={str(k): tuple(str(r) for r in v)
                         for k, v in dict(document["reasons"]).items()},
                approved_at=str(document["approved_at"]),
                note=str(document.get("note", "")),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ApprovalError(f"Malformed approval record: {error!r}.") from error
        if document.get("record_hash") != approval.record_hash:
            raise ApprovalError("The approval record was changed after it was issued "
                                "(record_hash does not match); ask for a new approval.")
        return approval


def approve(
    plan: Plan | Mapping[str, Any] | str,
    approver: str,
    steps: Iterable[str] | None = None,
    *,
    note: str = "",
) -> Approval:
    """Record ``approver``'s approval of gated steps of a valid plan.

    Args:
        plan: The plan (object, document or JSON text).
        approver: Who approves; a non-empty name.
        steps: Step ids to approve. ``None``: every gated step.
        note: Free text kept in the record.

    Raises:
        PlanValidationError: When the plan breaks a rule (nothing is approved).
        PlanError: For an empty approver or a step id the plan does not have.
    """
    if not isinstance(approver, str) or not approver.strip():
        raise PlanError("An approval needs the approver's name.")
    parsed = as_plan(plan)
    report = validate_plan(parsed)
    if not report.valid:
        raise PlanValidationError(
            "An invalid plan cannot be approved: " + "; ".join(report.codes),
            issues=tuple(issue.to_dict() for issue in report.issues),
        )
    chosen = tuple(report.gated) if steps is None else tuple(dict.fromkeys(steps))
    known = {step.id for step in parsed.steps}
    unknown = [step for step in chosen if step not in known]
    if unknown:
        raise PlanError(f"The plan has no step(s) {unknown}.")
    return Approval(
        plan_hash=parsed.plan_hash,
        plan_name=parsed.name,
        approver=approver.strip(),
        steps=chosen,
        reasons={step: tuple(report.gated.get(step, ())) for step in chosen},
        approved_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        note=note,
    )
