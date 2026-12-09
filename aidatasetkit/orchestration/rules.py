"""Plan rules: structural checks and scientific rules (G2-ORC-01 / G2-ORC-02).

Every rule has a stable code (:data:`RULES`). A finding is a
:class:`PlanIssue` with the code, the step it concerns, what is wrong, and how
to fix it. The scientific rules encode the guard-rails the engines apply one
call at a time, but across the whole plan, before anything runs:

* the final holdout is read once, after every selection step, and never used
  to fit or to choose anything;
* a time-ordered table is never split at random;
* a leakage pre-check on the same rows and target precedes any training;
* fairness names its sensitive column; monitoring has a reference; a forecast
  runs on a table declared with its time column.

What it does not do: look at data. The rules reason on the plan document,
the capability declarations (what each argument is used for) and the model
registry; the engines still check the data itself when each step runs.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from aidatasetkit.capabilities import Capability, DataUsage, ParamKind, list_capabilities
from aidatasetkit.capabilities import validate_instance
from aidatasetkit.capabilities.convert import extra_problem, model_name_problem
from aidatasetkit.orchestration.plan import Plan, PlanStep

__all__ = ["RULES", "PlanIssue", "check_plan", "step_gates"]

#: Stable rule codes -> what each one refuses.
RULES: dict[str, str] = {
    "PLAN_SCHEMA": "the document is not a plan (it does not match plan_json_schema())",
    "DUPLICATE_STEP_ID": "two steps share an id",
    "UNKNOWN_CAPABILITY": "a step names a capability that is not registered",
    "CAPABILITY_NOT_PLANNABLE": "a step names a capability that plans may not call",
    "CAPABILITY_UNAVAILABLE": "a step needs an optional extra that is not installed",
    "PARAMS_INVALID": "a step's arguments do not match the capability's input schema",
    "UNKNOWN_DATA_ROLE": "a step reads a table role the plan does not declare",
    "STEP_REFERENCE_INVALID": "a step uses the result of a step that does not run before it",
    "MODEL_UNKNOWN": "a step names a model the model registry does not know",
    "PATH_UNSAFE": "a path is absolute or leaves the workspace",
    "HOLDOUT_USED_FOR_TUNING": "the final holdout is used to choose a model, "
                               "hyper-parameters or a threshold",
    "HOLDOUT_USED_FOR_TRAINING": "a model is fitted on the final holdout",
    "HOLDOUT_BEFORE_SELECTION": "the final holdout is read before model selection is finished",
    "HOLDOUT_USED_TWICE": "the final holdout is read by more than one step",
    "TEMPORAL_RANDOM_SPLIT": "a time-ordered table is split at random or shuffled",
    "LEAKAGE_CHECK_MISSING": "a model is trained on a table with no earlier leakage "
                             "pre-check of the same rows and target",
    "FAIRNESS_SENSITIVE_MISSING": "a fairness step does not name its sensitive column",
    "MONITORING_REFERENCE_MISSING": "a monitoring step has no reference to compare with",
    "FORECAST_TIME_ORDER_MISSING": "a forecasting step runs on a table without a declared "
                                   "time column, or with another one",
}

_FIT_USAGES = (DataUsage.FIT, DataUsage.SELECT)
_STRATEGY_PARAMS = ("strategy", "outer", "inner")
_FAIRNESS = ("governance.fairness_report", "governance.fairness_from_predictions")
_DRIFT = ("monitoring.detect_drift", "monitoring.prediction_drift")


@dataclass(frozen=True, slots=True)
class PlanIssue:
    """One reason a plan is refused."""

    code: str
    step: str | None
    message: str
    fix: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"code": self.code, "step": self.step, "message": self.message,
                "fix": self.fix}


def _registry() -> dict[str, Capability]:
    return {capability.id: capability for capability in list_capabilities()}


def _data_refs(step: PlanStep, capability: Capability) -> Iterator[tuple[str, str, str | None]]:
    """``(argument, role, usage)`` of every table the step reads."""
    for spec in capability.params:
        value = step.params.get(spec.name)
        if isinstance(value, Mapping) and isinstance(value.get("$data"), str):
            yield spec.name, value["$data"], spec.usage


def _step_refs(value: Any) -> Iterator[str]:
    if isinstance(value, Mapping):
        if isinstance(value.get("$step"), str):
            yield value["$step"]
    elif isinstance(value, list):
        for item in value:
            yield from _step_refs(item)


def step_gates(plan: Plan, step: PlanStep, capability: Capability) -> list[str]:
    """Why ``step`` needs a person's approval (empty when it does not)."""
    reasons = [capability.gate_reason] if capability.gated else []
    for name, role, _ in _data_refs(step, capability):
        dataset = plan.datasets.get(role)
        if dataset is not None and dataset.kind == "final_holdout":
            reasons.append(f"reads the final holdout ({name} = {role!r})")
    for spec in capability.params:
        if spec.kind == ParamKind.MODEL_NAME and spec.name in step.params:
            _, _, deep = model_name_problem(step.params[spec.name])
            if deep:
                reasons.append("trains a deep-learning model (long CPU work)")
    return list(dict.fromkeys(reasons))


def _issue(code: str, step: str | None, message: str, fix: str) -> PlanIssue:
    return PlanIssue(code=code, step=step, message=message, fix=fix)


def _structure(plan: Plan, registry: Mapping[str, Capability]) -> list[PlanIssue]:
    issues: list[PlanIssue] = []
    seen: set[str] = set()
    for step in plan.steps:
        if step.id in seen:
            issues.append(_issue("DUPLICATE_STEP_ID", step.id,
                                 f"Step id {step.id!r} is used twice.", "Give each step its own id."))
        capability = registry.get(step.capability)
        if capability is None:
            issues.append(_issue(
                "UNKNOWN_CAPABILITY", step.id, f"{step.capability!r} is not a registered capability.",
                "Pick an id from list_capabilities(); plans call registered capabilities only."))
        else:
            issues.extend(_step_structure(plan, step, capability, seen))
        seen.add(step.id)
    return issues


def _step_structure(
    plan: Plan, step: PlanStep, capability: Capability, earlier: set[str]
) -> list[PlanIssue]:
    sid = step.id
    if not capability.plannable:
        return [_issue("CAPABILITY_NOT_PLANNABLE", sid,
                       f"{capability.id} cannot be called from a plan: "
                       f"{capability.not_plannable_reason}.", "Remove the step.")]
    issues = [
        _issue("PARAMS_INVALID", sid, problem, "Match the capability's 'inputs' schema.")
        for problem in validate_instance(capability.input_schema, dict(step.params))[:10]
    ]
    for name, role, _ in _data_refs(step, capability):
        if role not in plan.datasets:
            issues.append(_issue("UNKNOWN_DATA_ROLE", sid,
                                 f"{name} reads role {role!r}, which the plan does not declare.",
                                 "Declare it under 'datasets' or use a declared role."))
    for ref in _step_refs(list(step.params.values())):
        if ref not in earlier:
            issues.append(_issue("STEP_REFERENCE_INVALID", sid,
                                 f"{{'$step': {ref!r}}} is not a step that runs earlier.",
                                 "Reference only steps listed before this one."))
    issues.extend(_requirements(step, capability))
    return issues


def _requirements(step: PlanStep, capability: Capability) -> list[PlanIssue]:
    sid = step.id
    issues: list[PlanIssue] = []
    needs = [capability.extra]
    for name, by_value in capability.param_extras.items():
        needs.append(by_value.get(str(step.params.get(name))))
    for spec in capability.params:
        value = step.params.get(spec.name)
        if spec.kind == ParamKind.MODEL_NAME and value is not None:
            problem, extra, _ = model_name_problem(value)
            if problem:
                issues.append(_issue("MODEL_UNKNOWN", sid, problem,
                                     "Use a name from the model registry."))
            needs.append(extra)
        if spec.kind == ParamKind.PATH and isinstance(value, str) and _unsafe_path(value):
            issues.append(_issue("PATH_UNSAFE", sid, f"{spec.name} = {value!r} is not a plain "
                                 "relative path.", "Use a relative path without '..'."))
    for extra in dict.fromkeys(needs):
        problem = extra_problem(extra)
        if problem:
            issues.append(_issue("CAPABILITY_UNAVAILABLE", sid, f"{capability.id} {problem}.",
                                 f"Install the '{extra}' extra or remove the step."))
    return issues


def _unsafe_path(value: str) -> bool:
    parts = value.replace("\\", "/").split("/")
    return value.startswith(("/", "\\")) or ":" in value or any(p in ("..", "") for p in parts)


def check_plan(plan: Plan) -> list[PlanIssue]:
    """Every structural and scientific finding about ``plan``, in a stable order."""
    registry = _registry()
    issues = _structure(plan, registry)
    known = [(step, registry[step.capability]) for step in plan.steps
             if step.capability in registry and registry[step.capability].plannable]
    issues.extend(_holdout_rules(plan, known))
    issues.extend(_temporal_rules(plan, known))
    issues.extend(_leakage_rule(known))
    issues.extend(_domain_rules(plan, known))
    return issues


def _holdout_rules(plan: Plan, known: list[tuple[PlanStep, Capability]]) -> list[PlanIssue]:
    issues: list[PlanIssue] = []
    readers: list[int] = []
    for index, (step, capability) in enumerate(known):
        holdout = [(name, usage) for name, role, usage in _data_refs(step, capability)
                   if role in plan.datasets and plan.datasets[role].kind == "final_holdout"]
        if not holdout:
            continue
        readers.append(index)
        for name, usage in holdout:
            if usage == DataUsage.SELECT:
                issues.append(_issue(
                    "HOLDOUT_USED_FOR_TUNING", step.id,
                    f"{capability.id} chooses on {name}, which is the final holdout.",
                    "Choose on development or validation rows; score the holdout once at the end."))
            elif usage == DataUsage.FIT:
                issues.append(_issue(
                    "HOLDOUT_USED_FOR_TRAINING", step.id,
                    f"{capability.id} fits a model on {name}, which is the final holdout.",
                    "Fit on development rows; the holdout is for one final score."))
        later = [s.id for s, c in known[index + 1:] if c.selects_model]
        if later:
            issues.append(_issue(
                "HOLDOUT_BEFORE_SELECTION", step.id,
                f"The final holdout is read before selection step(s) {later} have run.",
                "Move every selection step before the first step that reads the holdout."))
    for index in readers[1:]:
        issues.append(_issue(
            "HOLDOUT_USED_TWICE", known[index][0].id,
            "The final holdout is already read by step "
            f"{known[readers[0]][0].id!r}; a second look turns it into a selection set.",
            "Read the holdout in one step only; use validation rows for everything else."))
    return issues


def _temporal_rules(plan: Plan, known: list[tuple[PlanStep, Capability]]) -> list[PlanIssue]:
    issues: list[PlanIssue] = []
    for step, capability in known:
        temporal = [plan.datasets[role] for _, role, usage in _data_refs(step, capability)
                    if usage in _FIT_USAGES and role in plan.datasets
                    and plan.datasets[role].time_column]
        if step.params.get("shuffle") is True and temporal:
            issues.append(_issue("TEMPORAL_RANDOM_SPLIT", step.id, "shuffle=True on a "
                                 "time-ordered table.", "Remove shuffle."))
        if not temporal:
            continue
        time_column = temporal[0].time_column
        problem = _split_problem(step, capability, time_column)
        if problem:
            issues.append(_issue(
                "TEMPORAL_RANDOM_SPLIT", step.id, problem,
                f"Use strategy='time_series' (or 'auto') with time_column={time_column!r}."))
    return issues


def _split_problem(step: PlanStep, capability: Capability, time_column: str | None) -> str | None:
    if capability.id == "diagnostics.calibrate_probabilities":
        return ("calibrate_probabilities uses internal folds that are not time-ordered, on a "
                "time-ordered table.")
    for name in _STRATEGY_PARAMS:
        spec = capability.param(name)
        if spec is None:
            continue
        value = step.params.get(name, spec.schema.get("default", "auto"))
        if value not in ("time_series", "auto"):
            return f"{name}={value!r} splits a time-ordered table without regard to time."
        if step.params.get("time_column") != time_column:
            return (f"{name}={value!r} without time_column={time_column!r} on a time-ordered "
                    "table: the folds would not respect time.")
    return None


def _leakage_rule(known: list[tuple[PlanStep, Capability]]) -> list[PlanIssue]:
    issues: list[PlanIssue] = []
    checked: set[tuple[str, Any]] = set()
    for step, capability in known:
        refs = list(_data_refs(step, capability))
        if capability.checks_leakage:
            checked.update((role, step.params.get("target")) for _, role, _ in refs)
            continue
        if not capability.trains:
            continue
        target = step.params.get("target")
        for _, role, usage in refs:
            if usage in _FIT_USAGES and (role, target) not in checked:
                issues.append(_issue(
                    "LEAKAGE_CHECK_MISSING", step.id,
                    f"{capability.id} trains on {role!r} (target {target!r}) with no earlier "
                    "leakage pre-check of those rows.",
                    f"Add a 'profiling.check_leakage' step on {{'$data': {role!r}}} with the "
                    "same target before it."))
    return issues


def _domain_rules(plan: Plan, known: list[tuple[PlanStep, Capability]]) -> list[PlanIssue]:
    issues: list[PlanIssue] = []
    producers = {step.id: capability.id for step, capability in known}
    for step, capability in known:
        params = step.params
        if capability.id in _FAIRNESS:
            sensitive = params.get("sensitive")
            if not isinstance(sensitive, str) or not sensitive.strip():
                issues.append(_issue("FAIRNESS_SENSITIVE_MISSING", step.id,
                                     "No sensitive column is named explicitly.",
                                     "Pass sensitive='<column>'; it is never guessed."))
            elif sensitive == params.get("target"):
                issues.append(_issue("FAIRNESS_SENSITIVE_MISSING", step.id,
                                     "The sensitive column is the target.",
                                     "Name the attribute the groups are defined by."))
        if capability.id in _DRIFT:
            issues.extend(_reference_problem(step))
        if capability.id == "monitoring.check_performance" and params.get("baseline") is None:
            source = params.get("model", {})
            ref = source.get("$step") if isinstance(source, Mapping) else None
            origin = producers.get(ref) if isinstance(ref, str) else None
            if origin != "lifecycle.load_model":
                issues.append(_issue(
                    "MONITORING_REFERENCE_MISSING", step.id,
                    "No baseline, and the model is not a loaded model with one in its manifest.",
                    "Pass baseline (a number or an evidence step) or load the saved model."))
        issues.extend(_forecast_problem(plan, step, capability))
    return issues


def _reference_problem(step: PlanStep) -> list[PlanIssue]:
    reference, current = step.params.get("reference"), step.params.get("current")
    if reference is None:
        return [_issue("MONITORING_REFERENCE_MISSING", step.id, "No reference is given.",
                       "Pass reference: training-time rows or a loaded model.")]
    if isinstance(reference, Mapping) and isinstance(current, Mapping) and \
            reference.get("$data") is not None and reference.get("$data") == current.get("$data"):
        return [_issue("MONITORING_REFERENCE_MISSING", step.id,
                       "The reference and the current rows are the same table.",
                       "Compare with rows from the reference period.")]
    return []


def _forecast_problem(plan: Plan, step: PlanStep, capability: Capability) -> list[PlanIssue]:
    for _, role, usage in _data_refs(step, capability):
        if usage != DataUsage.SERIES or role not in plan.datasets:
            continue
        declared = plan.datasets[role].time_column
        given = step.params.get("time_column")
        if not declared:
            return [_issue("FORECAST_TIME_ORDER_MISSING", step.id,
                           f"Table {role!r} is not declared with a time column.",
                           f"Declare datasets.{role}.time_column.")]
        if given != declared:
            return [_issue("FORECAST_TIME_ORDER_MISSING", step.id,
                           f"time_column={given!r} differs from the declared {declared!r}.",
                           "Use the declared time column.")]
    return []
