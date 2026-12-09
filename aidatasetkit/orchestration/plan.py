"""The plan document: ordered steps over registered capabilities (G2-ORC-01).

A :class:`Plan` names the tables it needs by *role* (``development``,
``holdout``, ``reference``, ...) and lists steps. Each step names one
capability id and gives its arguments as JSON: plain values, ``{"$data":
"<role>"}`` for a table, ``{"$step": "<id>"}`` for an earlier result. A plan
holds no data and no code, so it can be written by an agent, read by a
person, stored, diffed and hashed.

The hash (:attr:`Plan.plan_hash`) is the SHA-256 of the canonical JSON (keys
sorted, no whitespace, UTF-8). An approval records it, and any change to the
plan afterwards -- one argument, one step, one dataset declaration -- changes
the hash and voids the approval.

What it does not do: check that the plan is sensible (:mod:`.rules`), or run
it (:mod:`.execute`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from aidatasetkit.capabilities import DIALECT, validate_instance
from aidatasetkit.capabilities.introspect import REFERENCE_PATTERN
from aidatasetkit.core.exceptions import PlanError

__all__ = [
    "DATASET_KINDS",
    "PLAN_SCHEMA",
    "DatasetSpec",
    "Plan",
    "PlanStep",
    "build_plan",
    "canonical_json",
    "plan_json_schema",
]

PLAN_SCHEMA = "aidatasetkit.orchestration.plan/1"

#: What a declared table is. ``final_holdout`` is the one the plan rules guard.
DATASET_KINDS: tuple[str, ...] = ("table", "final_holdout", "reference", "current")


def canonical_json(value: Any) -> str:
    """Compact, key-sorted JSON; non-finite numbers are refused."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def plan_json_schema() -> dict[str, Any]:
    """JSON Schema of a plan document (the subset of :mod:`aidatasetkit.capabilities`)."""
    name = {"type": "string", "pattern": REFERENCE_PATTERN}
    dataset = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(DATASET_KINDS)},
            "time_column": {"type": ["string", "null"]},
            "description": {"type": "string"},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    step = {
        "type": "object",
        "properties": {
            "id": name,
            "capability": {"type": "string", "pattern": r"^[a-z_]+\.[a-z_]+$"},
            "params": {"type": "object"},
            "note": {"type": "string"},
        },
        "required": ["id", "capability", "params"],
        "additionalProperties": False,
    }
    return {
        "$schema": DIALECT,
        "title": PLAN_SCHEMA,
        "type": "object",
        "properties": {
            "schema": {"const": PLAN_SCHEMA},
            "name": {"type": "string", "minLength": 1, "maxLength": 200},
            "description": {"type": "string"},
            "datasets": {"type": "object", "additionalProperties": dataset},
            "steps": {"type": "array", "items": step, "minItems": 1},
        },
        "required": ["schema", "name", "datasets", "steps"],
        "additionalProperties": False,
    }


def _json_copy(value: Any, where: str) -> Any:
    try:
        return json.loads(canonical_json(value))
    except (TypeError, ValueError) as error:
        raise PlanError(f"{where} must be plain JSON: {error}") from error


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """A table the plan needs, by role.

    Attributes:
        kind: ``table``, ``final_holdout`` (scored once, after selection),
            ``reference`` or ``current`` (monitoring).
        time_column: The column that orders rows in time; set it for any
            time-ordered table, so the rules refuse a random split on it.
    """

    kind: str = "table"
    time_column: str | None = None
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"kind": self.kind, "time_column": self.time_column,
                "description": self.description}


@dataclass(frozen=True, slots=True)
class PlanStep:
    """One call of a registered capability with JSON arguments."""

    id: str
    capability: str
    params: Mapping[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (arguments copied through canonical JSON)."""
        return {"id": self.id, "capability": self.capability,
                "params": _json_copy(dict(self.params), f"step {self.id!r} params"),
                "note": self.note}


@dataclass(frozen=True, slots=True)
class Plan:
    """An inspectable workflow: tables by role and ordered capability steps."""

    name: str
    datasets: Mapping[str, DatasetSpec]
    steps: tuple[PlanStep, ...]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """The plan document, JSON-safe, with a ``schema`` key."""
        return {
            "schema": PLAN_SCHEMA,
            "name": self.name,
            "description": self.description,
            "datasets": {role: spec.to_dict() for role, spec in sorted(self.datasets.items())},
            "steps": [step.to_dict() for step in self.steps],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """The plan document as JSON text (keys sorted, so it is reproducible)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, ensure_ascii=False,
                          allow_nan=False)

    @property
    def plan_hash(self) -> str:
        """SHA-256 of the canonical JSON of :meth:`to_dict`."""
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    def step(self, step_id: str) -> PlanStep:
        """The step with this id.

        Raises:
            PlanError: When the plan has no such step.
        """
        for item in self.steps:
            if item.id == step_id:
                return item
        raise PlanError(f"The plan has no step {step_id!r}.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Plan:
        """Read a plan document (for example parsed JSON from an agent).

        Raises:
            PlanError: When the document does not match :func:`plan_json_schema`
                (every problem is listed).
        """
        problems = validate_instance(plan_json_schema(), _json_copy(document, "the plan"))
        if problems:
            raise PlanError("Not a plan document: " + "; ".join(problems[:10]))
        datasets = {
            role: DatasetSpec(kind=spec["kind"], time_column=spec.get("time_column"),
                              description=spec.get("description", ""))
            for role, spec in document["datasets"].items()
        }
        steps = tuple(
            PlanStep(id=item["id"], capability=item["capability"],
                     params=_json_copy(item["params"], f"step {item['id']!r} params"),
                     note=item.get("note", ""))
            for item in document["steps"]
        )
        return cls(name=document["name"], datasets=datasets, steps=steps,
                   description=document.get("description", ""))

    @classmethod
    def from_json(cls, text: str) -> Plan:
        """Read a plan from JSON text.

        Raises:
            PlanError: For text that is not JSON or not a plan document.
        """
        try:
            document = json.loads(text)
        except json.JSONDecodeError as error:
            raise PlanError(f"The plan is not valid JSON: {error.msg} (line {error.lineno}).")\
                from error
        if not isinstance(document, Mapping):
            raise PlanError("A plan document must be a JSON object.")
        return cls.from_dict(document)


def build_plan(
    name: str,
    *,
    datasets: Mapping[str, Mapping[str, Any] | DatasetSpec],
    steps: Sequence[Mapping[str, Any] | PlanStep],
    description: str = "",
) -> Plan:
    """A plan from plain mappings, checked like :meth:`Plan.from_dict`."""
    document = {
        "schema": PLAN_SCHEMA,
        "name": name,
        "description": description,
        "datasets": {
            role: spec.to_dict() if isinstance(spec, DatasetSpec) else dict(spec)
            for role, spec in datasets.items()
        },
        "steps": [step.to_dict() if isinstance(step, PlanStep) else dict(step)
                  for step in steps],
    }
    return Plan.from_dict(document)
