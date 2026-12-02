"""Uniform operation / run records (G10-04, G10-05).

Additive evidence helpers. Does not bump audit schema 1.6 and does not invent
lineage: records only what callers supply from existing producers
(``TransformResult.operation_evidence``, pipeline steps, context assembly).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from aidatasetkit.evidence.serialization import canonical

__all__ = [
    "OperationRecord",
    "RunRecord",
    "operation_from_transform_result",
    "operation_from_mapping",
]

OperationStatus = Literal["success", "failed", "refused"]


@dataclass(frozen=True, slots=True)
class OperationRecord:
    """One public operation with privacy-safe parameters and result metadata."""

    operation: str
    status: OperationStatus
    parameters: Mapping[str, Any] = field(default_factory=dict)
    result: Mapping[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "status": self.status,
            "parameters": canonical(dict(self.parameters), path="operation.parameters"),
            "result": (
                None
                if self.result is None
                else canonical(dict(self.result), path="operation.result")
            ),
            "error_type": self.error_type,
            "error_message": self.error_message,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class RunRecord:
    """Ordered operation history for one session or explicit assembly."""

    schema_kind: str = "run_record"
    schema_version: str = "1.0"
    operations: tuple[OperationRecord, ...] = ()
    limitations: tuple[str, ...] = (
        "Run records never fabricate lineage or execution evidence.",
        "Parameters are privacy-filtered; raw frames are never embedded.",
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_kind": self.schema_kind,
            "schema_version": self.schema_version,
            "operations": [item.to_dict() for item in self.operations],
            "limitations": list(self.limitations),
            "operation_count": len(self.operations),
        }


def operation_from_mapping(
    operation: str,
    *,
    status: OperationStatus,
    parameters: Mapping[str, Any] | None = None,
    result: Mapping[str, Any] | None = None,
    error: BaseException | None = None,
    limitations: Sequence[str] = (),
) -> OperationRecord:
    """Build an :class:`OperationRecord` from caller-supplied mappings."""
    return OperationRecord(
        operation=operation,
        status=status,
        parameters=dict(parameters or {}),
        result=None if result is None else dict(result),
        error_type=None if error is None else type(error).__name__,
        error_message=None if error is None else str(error),
        limitations=tuple(limitations),
    )


def operation_from_transform_result(
    result: Any,
    *,
    operation: str | None = None,
) -> OperationRecord:
    """Derive a record from a :class:`~aidatasetkit.transform.types.TransformResult`.

    Uses ``operation_evidence()`` when present so transform history stays aligned
    with the existing transform evidence architecture.
    """
    name = operation
    params: dict[str, Any] = {}
    payload: dict[str, Any] | None = None
    evidence = getattr(result, "operation_evidence", None)
    if callable(evidence):
        payload = dict(evidence())
        name = name or str(payload.get("operation") or "transform")
        params = dict(payload.get("parameters") or {})
    elif hasattr(result, "to_dict") and callable(result.to_dict):
        payload = dict(result.to_dict())
        name = name or "transform"
    else:
        name = name or "transform"
        payload = {"type": type(result).__name__}
    return OperationRecord(
        operation=str(name),
        status="success",
        parameters=params,
        result=payload,
        limitations=("Derived from existing transform evidence; not recomputed.",),
    )
