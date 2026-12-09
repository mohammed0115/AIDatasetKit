"""The run report: what each step did, its evidence, guidance and timing (G2-ORC-01).

Step results are recorded as their own ``to_dict()`` (every Gen II result has
a ``schema`` and a guidance block); plain values are converted to JSON here.
Non-finite numbers are written as ``null`` so the report is strict JSON.
Timings are informational only: they differ between machines and runs and
are no part of any result.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.guidance import Guidance

__all__ = ["RUN_REPORT_SCHEMA", "RunReport", "StepOutcome", "jsonable_result"]

RUN_REPORT_SCHEMA = "aidatasetkit.orchestration.run_report/1"

TIMINGS_NOTE = ("Timings are informational: they vary between machines and runs and are "
                "not part of any result.")

_MAX_ARRAY = 10_000


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _convert(value: Any) -> Any:
    if hasattr(value, "to_dict") and not isinstance(value, (pd.DataFrame, pd.Series)):
        return value.to_dict()
    if isinstance(value, pd.DataFrame):
        return {"type": "DataFrame", "rows": len(value),
                "columns": [str(column) for column in value.columns]}
    if isinstance(value, np.ndarray):
        if value.size > _MAX_ARRAY:
            return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _convert(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_convert(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        scalars = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return {"type": type(value).__name__,
                **{k: _convert(v) for k, v in scalars.items()
                   if v is None or isinstance(v, (bool, int, float, str, np.generic))}}
    return {"type": type(value).__name__}


def jsonable_result(value: Any) -> Any:
    """A step result as strict JSON (``to_dict()`` when it has one)."""
    return _finite(_convert(value))


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """One step of a run.

    ``status`` is ``completed``, ``failed`` (the function raised; ``error``
    says what), ``blocked`` (a guard stopped it before it ran) or ``skipped``
    (an earlier step failed or was blocked).
    """

    id: str
    capability: str
    status: str
    gated: bool
    approved_by: tuple[str, ...]
    seconds: float | None
    result: Any
    guidance: Mapping[str, Any] | None
    error: Mapping[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "id": self.id,
            "capability": self.capability,
            "status": self.status,
            "gated": self.gated,
            "approved_by": list(self.approved_by),
            "seconds": self.seconds,
            "result": self.result,
            "guidance": None if self.guidance is None else dict(self.guidance),
            "error": None if self.error is None else dict(self.error),
        }


@dataclass(frozen=True, slots=True)
class RunReport:
    """Everything a run did, step by step. Never reports a failure as success.

    ``outputs`` holds the result objects of completed steps (fitted models,
    reports) for an in-process caller; it is not serialised.
    """

    plan_name: str
    plan_hash: str
    status: str
    steps: tuple[StepOutcome, ...]
    approvals: tuple[Mapping[str, Any], ...]
    environment: Mapping[str, Any]
    guidance: Guidance
    outputs: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def succeeded(self) -> bool:
        """True only when every step completed."""
        return self.status == "completed"

    def result(self, step_id: str) -> Any:
        """The result object of a completed step.

        Raises:
            KeyError: When the step did not complete.
        """
        return self.outputs[step_id]

    def to_dict(self) -> dict[str, Any]:
        """Strict-JSON mapping with a ``schema`` key."""
        return {
            "schema": RUN_REPORT_SCHEMA,
            "plan": {"name": self.plan_name, "hash": self.plan_hash},
            "status": self.status,
            "steps": [step.to_dict() for step in self.steps],
            "approvals": [dict(item) for item in self.approvals],
            "environment": dict(self.environment),
            "timings_note": TIMINGS_NOTE,
            "guidance": self.guidance.to_dict(),
        }
