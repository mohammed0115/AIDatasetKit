"""The capability record (G2-CAP-01): what one public engine function offers an agent.

A :class:`Capability` is built from the function itself (its signature,
docstring and annotations, read by :mod:`aidatasetkit.capabilities.introspect`)
plus a short declaration in :mod:`aidatasetkit.capabilities.catalog` (engine,
output schema id, extra, gate, preconditions, example, and how each data or
object argument is supplied). It is never a hand-written copy of the signature.

What it does not do: run anything. :mod:`aidatasetkit.orchestration` executes
capabilities; this record only describes them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CAPABILITY_SCHEMA", "Capability", "ParamSpec", "ParamKind", "DataUsage"]

#: Schema id of :meth:`Capability.to_dict`.
CAPABILITY_SCHEMA = "aidatasetkit.capability/1"


class ParamKind:
    """How a plan supplies one argument. Plain strings, so they serialise as is."""

    #: A JSON value checked against the generated schema and passed unchanged.
    VALUE = "value"
    #: ``{"$data": "<role>"}``: a table the caller binds to a role at execution.
    DATA = "data"
    #: ``{"$step": "<id>"}``: the result object of an earlier step.
    STEP = "step"
    #: A list of ``{"$step": "<id>"}`` references.
    STEPS = "steps"
    #: A ``{"$data": ...}`` table or a ``{"$step": ...}`` result (a loaded model).
    DATA_OR_STEP = "data_or_step"
    #: A number, or a ``{"$step": ...}`` evidence record.
    VALUE_OR_STEP = "value_or_step"
    #: A model name from the model registry (never an object or an import path).
    MODEL_NAME = "model_name"
    #: ``{"kind": "ets" | "arima", ...}``: built into a forecasting spec.
    FORECAST_MODEL = "forecast_model"
    #: ``{"max_trials": int, "max_seconds": number}``: built into a search budget.
    BUDGET = "budget"
    #: ``{"<parameter>": [values, ...]}``: a categorical search space.
    SEARCH_SPACE = "search_space"
    #: MLP training settings (missing keys take the estimator defaults).
    MLP_SETTINGS = "mlp_settings"
    #: A plain relative path inside the run's workspace directory.
    PATH = "path"
    #: An array of JSON values passed as a NumPy array.
    ARRAY = "array"


class DataUsage:
    """What a step does with a table it reads; the plan rules reason on these."""

    #: Rows a model is fitted on (training, cross-validation).
    FIT = "fit"
    #: Rows a model or its hyper-parameters are chosen on (search).
    SELECT = "select"
    #: Rows a fitted model is scored on (held-out evaluation, explanation).
    EVALUATE = "evaluate"
    #: The final holdout slot of a select-then-evaluate step (scored once,
    #: after selection, inside the same step).
    FINAL_EVALUATION = "final_evaluation"
    #: Rows predicted for (no label needed).
    SCORE = "score"
    #: Reference rows of a monitoring comparison.
    REFERENCE = "reference"
    #: Current rows of a monitoring comparison.
    CURRENT = "current"
    #: A time-ordered series.
    SERIES = "series"
    #: Rows described only (profile, signature check, leakage check).
    DESCRIBE = "describe"


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """One argument of a capability as a plan supplies it."""

    name: str
    kind: str
    schema: dict[str, Any]
    required: bool
    usage: str | None = None
    description: str = ""
    annotation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "name": self.name,
            "kind": self.kind,
            "required": self.required,
            "usage": self.usage,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class Capability:
    """One public engine function, described for discovery, planning and execution.

    Attributes:
        id: Stable ``<engine>.<function>`` identifier.
        engine: Owning package (``validation``, ``optimization``, ...).
        function: Dotted path of the callable (for reading, never imported from).
        summary: First line of the function's docstring.
        params: Arguments a plan may supply, in signature order.
        hidden: Arguments left at their defaults (not plannable), with the reason.
        output_schema: Schema id of the result's ``to_dict()`` (or a value type).
        extra: Optional extra the capability always needs, or ``None``.
        param_extras: ``{param: {value: extra}}`` for extras only some values need.
        gated: True when every use needs a human approval.
        gate_reason: Why it is gated (empty when not).
        preconditions: Scientific preconditions, in plain words.
        example: Arguments of a minimal valid step.
        trains: Fits at least one model on its ``fit``/``select`` data.
        selects_model: Chooses a model or hyper-parameters.
        checks_leakage: Is a leakage pre-check (satisfies the plan rule).
        plannable: False when no plan may call it (``not_plannable_reason`` says why).
        matrix_ids: Rows of the Gen II capability matrix it implements.
        certification: Certification state (never set to certified here).
    """

    id: str
    engine: str
    function: str
    summary: str
    params: tuple[ParamSpec, ...]
    hidden: Mapping[str, str]
    output_schema: str
    extra: str | None
    param_extras: Mapping[str, Mapping[str, str]]
    gated: bool
    gate_reason: str
    preconditions: tuple[str, ...]
    example: Mapping[str, Any]
    trains: bool = False
    selects_model: bool = False
    checks_leakage: bool = False
    plannable: bool = True
    not_plannable_reason: str = ""
    matrix_ids: tuple[str, ...] = ()
    certification: str = "NOT_CERTIFIED"
    call: Callable[..., Any] | None = field(default=None, repr=False, compare=False)

    @property
    def input_schema(self) -> dict[str, Any]:
        """JSON Schema (draft 2020-12 subset) of the arguments object."""
        return {
            "type": "object",
            "properties": {spec.name: spec.schema for spec in self.params},
            "required": [spec.name for spec in self.params if spec.required],
            "additionalProperties": False,
        }

    def param(self, name: str) -> ParamSpec | None:
        """The plannable argument called ``name``, if any."""
        for spec in self.params:
            if spec.name == name:
                return spec
        return None

    def to_dict(self, *, available: bool | None = None) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; ``available`` when known."""
        return {
            "schema": CAPABILITY_SCHEMA,
            "id": self.id,
            "engine": self.engine,
            "function": self.function,
            "summary": self.summary,
            "inputs": self.input_schema,
            "parameters": [spec.to_dict() for spec in self.params],
            "hidden_parameters": dict(self.hidden),
            "output_schema": self.output_schema,
            "extra": self.extra,
            "param_extras": {k: dict(v) for k, v in self.param_extras.items()},
            "available": available,
            "gated": self.gated,
            "gate_reason": self.gate_reason,
            "preconditions": list(self.preconditions),
            "example": dict(self.example),
            "trains": self.trains,
            "selects_model": self.selects_model,
            "checks_leakage": self.checks_leakage,
            "plannable": self.plannable,
            "not_plannable_reason": self.not_plannable_reason,
            "matrix_ids": list(self.matrix_ids),
            "certification": self.certification,
        }
