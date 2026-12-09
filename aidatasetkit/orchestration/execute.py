"""``execute``: run a validated, approved plan step by step (G2-ORC-01).

Order of checks, all before the first step runs:

1. the plan is read and validated (:func:`validate_plan`); any issue raises
   :class:`~aidatasetkit.core.exceptions.PlanValidationError`;
2. every approval is read (an edited record is refused) and must name this
   exact plan (its hash); every gated step must be named by one, or
   :class:`~aidatasetkit.core.exceptions.ApprovalError` is raised;
3. a table is bound to every declared role the steps read.

Then each step's arguments are converted (:mod:`aidatasetkit.capabilities.convert`)
and the registered function is called. Only registered capabilities run: the
step's capability id is looked up in the registry, never imported. A step that
raises ends the run (``failed``; later steps ``skipped``). A leakage pre-check
that finds a column equal to the target blocks every later training step on
that table (``blocked``). Tables are passed as given and never modified.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aidatasetkit.capabilities import Capability, DataUsage, installed_extras
from aidatasetkit.capabilities import list_capabilities
from aidatasetkit.capabilities.convert import convert_argument
from aidatasetkit.core.exceptions import ApprovalError, PlanError, PlanValidationError
from aidatasetkit.core.guidance import Guidance, build_guidance
from aidatasetkit.orchestration.approval import Approval
from aidatasetkit.orchestration.plan import Plan, PlanStep
from aidatasetkit.orchestration.report import RunReport, StepOutcome, jsonable_result
from aidatasetkit.orchestration.validate import as_plan, validate_plan

__all__ = ["execute"]

_TRAINING_USAGES = (DataUsage.FIT, DataUsage.SELECT)


def _read_approvals(approvals: Iterable[Approval | Mapping[str, Any]]) -> list[Approval]:
    read: list[Approval] = []
    for item in approvals:
        read.append(item if isinstance(item, Approval) else Approval.from_dict(item))
    return read


def _check_approvals(plan: Plan, approvals: list[Approval], gated: Mapping[str, Any]
                     ) -> dict[str, tuple[str, ...]]:
    stale = [a.approver for a in approvals if a.plan_hash != plan.plan_hash]
    if stale:
        raise ApprovalError(
            f"Approval(s) by {stale} were given for another version of this plan (its hash "
            "differs); the plan changed after approval. Ask for a new approval.")
    approved_by = {step: tuple(a.approver for a in approvals if a.covers(plan, step))
                   for step in gated}
    missing = sorted(step for step, names in approved_by.items() if not names)
    if missing:
        reasons = {step: list(gated[step]) for step in missing}
        raise ApprovalError(f"Gated step(s) {missing} have no approval; nothing ran. "
                            f"Reasons: {reasons}")
    return approved_by


def _bind_data(plan: Plan, data: Mapping[str, Any] | None) -> dict[str, Any]:
    import pandas as pd

    bound = dict(data or {})
    used = {value["$data"] for step in plan.steps for value in _values(step.params)
            if isinstance(value, Mapping) and isinstance(value.get("$data"), str)}
    missing = sorted(role for role in used if role not in bound)
    if missing:
        raise PlanError(f"No table was passed for role(s) {missing}: execute(..., data={{role: "
                        "DataFrame}}).")
    wrong = sorted(role for role in used if not isinstance(bound[role], pd.DataFrame))
    if wrong:
        raise PlanError(f"Role(s) {wrong} must be bound to pandas DataFrames.")
    return bound


def _values(params: Mapping[str, Any]) -> Iterable[Any]:
    for value in params.values():
        if isinstance(value, list):
            yield from value
        else:
            yield value


def _arguments(step: PlanStep, capability: Capability, data: Mapping[str, Any],
               outputs: Mapping[str, Any], workspace: str | Path | None) -> dict[str, Any]:
    return {
        spec.name: convert_argument(spec, step.params[spec.name], data=data.__getitem__,
                                    step=outputs.__getitem__, workspace=workspace)
        for spec in capability.params if spec.name in step.params
    }


def _training_roles(step: PlanStep, capability: Capability) -> set[str]:
    roles = set()
    for spec in capability.params:
        value = step.params.get(spec.name)
        if spec.usage in _TRAINING_USAGES and isinstance(value, Mapping) and "$data" in value:
            roles.add(value["$data"])
    return roles


def _guidance_of(result: Any) -> Mapping[str, Any] | None:
    guidance = getattr(result, "guidance", None)
    return guidance.to_dict() if isinstance(guidance, Guidance) else None


@dataclass(frozen=True)
class _Base:
    id: str
    capability: str
    gated: bool
    approved_by: tuple[str, ...]

    def outcome(self, *, status: str, seconds: float | None, result: Any,
                guidance: Mapping[str, Any] | None,
                error: Mapping[str, str] | None = None) -> StepOutcome:
        return StepOutcome(id=self.id, capability=self.capability, status=status,
                           gated=self.gated, approved_by=self.approved_by, seconds=seconds,
                           result=result, guidance=guidance, error=error)


def _run_steps(plan: Plan, registry: Mapping[str, Capability], bound: Mapping[str, Any],
               approved_by: Mapping[str, tuple[str, ...]], workspace: str | Path | None
               ) -> tuple[list[StepOutcome], dict[str, Any], str]:
    outcomes: list[StepOutcome] = []
    outputs: dict[str, Any] = {}
    blocked: dict[str, str] = {}
    status = "completed"
    for step in plan.steps:
        capability = registry[step.capability]
        base = _Base(step.id, step.capability, step.id in approved_by,
                     approved_by.get(step.id, ()))
        if status != "completed":
            outcomes.append(base.outcome(status="skipped", seconds=None, result=None,
                                        guidance=None))
            continue
        hit = sorted(_training_roles(step, capability) & set(blocked)) if capability.trains else []
        if hit:
            status = "blocked"
            reason = (f"the leakage pre-check {blocked[hit[0]]!r} found a column equal to the "
                      f"target in {hit[0]!r}")
            outcomes.append(base.outcome(status="blocked", seconds=None, result=None,
                                        guidance=None,
                                        error={"type": "LeakageBlocked", "message": reason}))
            continue
        started = time.perf_counter()
        try:
            arguments = _arguments(step, capability, bound, outputs, workspace)
            assert capability.call is not None
            result = capability.call(**arguments)
        except Exception as error:  # noqa: BLE001 - reported as a failed step, never as success
            status = "failed"
            outcomes.append(base.outcome(
                status="failed", seconds=round(time.perf_counter() - started, 6),
                result=None, guidance=None,
                error={"type": type(error).__name__, "message": str(error)}))
            continue
        outputs[step.id] = result
        if capability.checks_leakage and getattr(result, "blocking", False):
            role = step.params.get("frame", {}).get("$data")
            if role:
                blocked[role] = step.id
        outcomes.append(base.outcome(
            status="completed", seconds=round(time.perf_counter() - started, 6),
            result=jsonable_result(result), guidance=_guidance_of(result)))
    return outcomes, outputs, status


def execute(
    plan: Plan | Mapping[str, Any] | str,
    approvals: Iterable[Approval | Mapping[str, Any]] = (),
    data: Mapping[str, Any] | None = None,
    *,
    workspace: str | Path | None = None,
) -> RunReport:
    """Run ``plan`` with ``data`` bound to its roles; refuse unapproved gated steps.

    Args:
        plan: A :class:`Plan`, a plan document or its JSON text.
        approvals: :class:`Approval` objects or their ``to_dict()`` documents.
        data: ``{role: pandas.DataFrame}`` for every role the steps read.
        workspace: Directory that every ``path`` argument is relative to;
            required by steps that save, load or read model files.

    Returns:
        A :class:`RunReport`; ``status`` is ``completed`` only when every step
        completed.

    Raises:
        PlanValidationError: The plan breaks a rule; nothing ran.
        ApprovalError: A gated step has no approval for this exact plan, or an
            approval record was edited; nothing ran.
        PlanError: A declared role has no table; nothing ran.
    """
    from aidatasetkit import __version__

    parsed = as_plan(plan)
    report = validate_plan(parsed)
    if not report.valid:
        raise PlanValidationError(
            "The plan is refused: " + "; ".join(report.codes) + ". Nothing ran.",
            issues=tuple(issue.to_dict() for issue in report.issues),
        )
    read = _read_approvals(approvals)
    approved_by = _check_approvals(parsed, read, report.gated)
    bound = _bind_data(parsed, data)
    registry = {capability.id: capability for capability in list_capabilities()}
    outcomes, outputs, status = _run_steps(parsed, registry, bound, approved_by, workspace)
    return RunReport(
        plan_name=parsed.name,
        plan_hash=parsed.plan_hash,
        status=status,
        steps=tuple(outcomes),
        approvals=tuple({"approver": a.approver, "steps": list(a.steps),
                         "plan_hash": a.plan_hash, "record_hash": a.record_hash} for a in read),
        environment={"library_version": __version__, "extras": installed_extras()},
        guidance=_run_guidance(outcomes, status),
        outputs=outputs,
    )


def _run_guidance(outcomes: list[StepOutcome], status: str) -> Guidance:
    done = [o for o in outcomes if o.status == "completed"]
    stopped = next((o for o in outcomes if o.status in ("failed", "blocked")), None)
    if stopped is None:
        summary = f"All {len(outcomes)} step(s) completed."
    else:
        assert stopped.error is not None
        summary = (f"{len(done)} of {len(outcomes)} step(s) completed; step {stopped.id!r} "
                   f"{stopped.status}: {stopped.error['type']}: {stopped.error['message']}")
    last = next((o.guidance for o in reversed(done) if o.guidance), None)
    return build_guidance(
        summary,
        caveats=(
            "Each step's own guidance block holds its caveats; read them before acting.",
            "The run stopped at the first failed or blocked step; later steps did not run."
            if status != "completed" else None,
        ),
        next_steps=tuple(last["next_steps"]) if last else (),
    )
