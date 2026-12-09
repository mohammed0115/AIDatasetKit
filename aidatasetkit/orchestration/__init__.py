"""Plans for agents: validate, approve, execute, report (Gen II, E19, G2-ORC-01..03).

The top layer of the library. An agent (or a person) discovers capabilities
(:mod:`aidatasetkit.capabilities`), writes a :class:`Plan` of steps over them,
and then:

1. :func:`validate_plan` -- structural checks and the scientific rules
   (:data:`RULES`, stable codes): the final holdout read once and only after
   selection, never used to fit or choose; no random split of time-ordered
   rows; a leakage pre-check before training; fairness with a named
   sensitive column; monitoring with a reference; forecasting on a table with
   a declared time column;
2. :func:`approve` -- a person signs off the gated steps (final holdout, model
   files, long searches, deep learning) of this exact plan (its hash);
3. :func:`execute` -- refuses an invalid plan or a gated step without a
   matching approval, then runs the steps in order and returns a
   :class:`RunReport` with each step's result, guidance and timing.

What it does not do: implement an algorithm, import a step's code from the
plan, or run anything that is not a registered capability. Every number in a
report comes from an engine.
"""

from __future__ import annotations

from aidatasetkit.orchestration.approval import APPROVAL_SCHEMA, Approval, approve
from aidatasetkit.orchestration.execute import execute
from aidatasetkit.orchestration.plan import (
    DATASET_KINDS,
    PLAN_SCHEMA,
    DatasetSpec,
    Plan,
    PlanStep,
    build_plan,
    plan_json_schema,
)
from aidatasetkit.orchestration.report import (
    RUN_REPORT_SCHEMA,
    RunReport,
    StepOutcome,
)
from aidatasetkit.orchestration.rules import RULES, PlanIssue
from aidatasetkit.orchestration.validate import (
    PLAN_VALIDATION_SCHEMA,
    PlanValidation,
    gated_steps,
    validate_plan,
)

__all__ = [
    "APPROVAL_SCHEMA",
    "DATASET_KINDS",
    "PLAN_SCHEMA",
    "PLAN_VALIDATION_SCHEMA",
    "RULES",
    "RUN_REPORT_SCHEMA",
    "Approval",
    "DatasetSpec",
    "Plan",
    "PlanIssue",
    "PlanStep",
    "PlanValidation",
    "RunReport",
    "StepOutcome",
    "approve",
    "build_plan",
    "execute",
    "gated_steps",
    "plan_json_schema",
    "validate_plan",
]
