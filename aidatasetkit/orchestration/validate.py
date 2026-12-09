"""``validate_plan``: every finding about a plan, before anything runs (G2-ORC-01/02).

The result lists the issues (stable codes from :data:`~.rules.RULES`), the
steps that need a person's approval and why, and the plan hash an approval
must name. It carries a guidance block like every Gen II result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aidatasetkit.capabilities import list_capabilities
from aidatasetkit.core.exceptions import PlanError
from aidatasetkit.core.guidance import Guidance, build_guidance
from aidatasetkit.orchestration.plan import Plan
from aidatasetkit.orchestration.rules import PlanIssue, check_plan, step_gates

__all__ = ["PLAN_VALIDATION_SCHEMA", "PlanValidation", "as_plan", "gated_steps", "validate_plan"]

PLAN_VALIDATION_SCHEMA = "aidatasetkit.orchestration.plan_validation/1"


def as_plan(plan: Plan | Mapping[str, Any] | str) -> Plan:
    """A :class:`Plan` from a plan, a plan document, or its JSON text.

    A :class:`Plan` built directly is re-read through its document, so the same
    schema checks apply however it was made.
    """
    if isinstance(plan, Plan):
        return Plan.from_dict(plan.to_dict())
    if isinstance(plan, str):
        return Plan.from_json(plan)
    if isinstance(plan, Mapping):
        return Plan.from_dict(plan)
    raise PlanError(f"A plan must be a Plan, a mapping or JSON text, got {type(plan).__name__}.")


def gated_steps(plan: Plan) -> dict[str, list[str]]:
    """``{step id: reasons}`` for every step that needs approval."""
    registry = {capability.id: capability for capability in list_capabilities()}
    gates: dict[str, list[str]] = {}
    for step in plan.steps:
        capability = registry.get(step.capability)
        if capability is None:
            continue
        reasons = step_gates(plan, step, capability)
        if reasons:
            gates[step.id] = reasons
    return gates


@dataclass(frozen=True, slots=True)
class PlanValidation:
    """The outcome of :func:`validate_plan`."""

    plan_name: str
    plan_hash: str | None
    issues: tuple[PlanIssue, ...]
    gated: Mapping[str, tuple[str, ...]]
    guidance: Guidance

    @property
    def valid(self) -> bool:
        """True when no rule refused the plan."""
        return not self.issues

    @property
    def codes(self) -> tuple[str, ...]:
        """The distinct issue codes, in order of first appearance."""
        return tuple(dict.fromkeys(issue.code for issue in self.issues))

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": PLAN_VALIDATION_SCHEMA,
            "plan_name": self.plan_name,
            "plan_hash": self.plan_hash,
            "valid": self.valid,
            "issues": [issue.to_dict() for issue in self.issues],
            "gated_steps": {step: list(reasons) for step, reasons in self.gated.items()},
            "guidance": self.guidance.to_dict(),
        }


def validate_plan(plan: Plan | Mapping[str, Any] | str) -> PlanValidation:
    """Check a plan's structure and scientific rules; run nothing.

    A document that is not a plan at all is reported as one ``PLAN_SCHEMA``
    issue rather than raised, so an agent always gets a result to read.
    """
    try:
        parsed = as_plan(plan)
    except PlanError as error:
        name = plan.get("name", "") if isinstance(plan, Mapping) else ""
        issue = PlanIssue(code="PLAN_SCHEMA", step=None, message=str(error),
                          fix="Match aidatasetkit.orchestration.plan_json_schema().")
        return PlanValidation(plan_name=str(name), plan_hash=None, issues=(issue,), gated={},
                              guidance=_guidance((issue,), {}))
    issues = tuple(check_plan(parsed))
    gates = {step: tuple(reasons) for step, reasons in gated_steps(parsed).items()}
    return PlanValidation(plan_name=parsed.name, plan_hash=parsed.plan_hash, issues=issues,
                          gated=gates, guidance=_guidance(issues, gates))


def _guidance(issues: tuple[PlanIssue, ...], gates: Mapping[str, Any]) -> Guidance:
    if issues:
        codes = sorted({issue.code for issue in issues})
        return build_guidance(
            f"The plan is refused: {len(issues)} issue(s) ({', '.join(codes)}). Nothing ran.",
            caveats=("Each issue names its step and a fix; the rules check the plan, the "
                     "engines still check the data when each step runs.",),
            next_steps=tuple(dict.fromkeys(issue.fix for issue in issues))[:5],
        )
    if gates:
        return build_guidance(
            f"The plan is valid. {len(gates)} step(s) need a person's approval before it "
            f"runs: {sorted(gates)}.",
            caveats=("An approval names this exact plan (its hash); any later change voids it.",),
            next_steps=("Show the gated steps and their reasons to the approver.",
                        "Call approve(plan, approver) and pass the approval to execute()."),
        )
    return build_guidance(
        "The plan is valid and needs no approval.",
        caveats=("A valid plan can still fail on the data; read each step's guidance.",),
        next_steps=("Call execute(plan, data=...) with a table for every declared role.",),
    )
