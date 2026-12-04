"""Declared schema contracts and structured violation reports.

A contract is what a caller claims about a table. The validator compares a
frame to that claim and returns a report. It never mutates the frame, never
prints cell values, and never invents a readiness claim broader than the
checks that ran.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from aidatasetkit.core.exceptions import ValidationError

__all__ = [
    "DEFAULT_MAX_EXAMPLE_ROWS",
    "AllowedValues",
    "ColumnRole",
    "ConditionalRequirement",
    "ContractColumn",
    "ContractVerdict",
    "ExpectedType",
    "ExtraColumnsPolicy",
    "SchemaContract",
    "SchemaContractReport",
    "ViolationCode",
    "ContractViolation",
    "WhenClause",
]

DEFAULT_MAX_EXAMPLE_ROWS = 20


class ExpectedType(StrEnum):
    """Declared type a contract column must satisfy."""

    TEXT = "text"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    DATE = "date"
    CATEGORY = "category"


class ColumnRole(StrEnum):
    REQUIRED = "required"
    OPTIONAL = "optional"


class ExtraColumnsPolicy(StrEnum):
    """What to do when the frame has columns the contract does not name."""

    ALLOW = "allow"
    REPORT = "report"
    REFUSE = "refuse"


class ViolationCode(StrEnum):
    """Stable machine-readable codes for every contract violation."""

    MISSING_REQUIRED_COLUMN = "missing_required_column"
    MISSING_REQUIRED_VALUE = "missing_required_value"
    WRONG_TYPE = "wrong_type"
    DUPLICATE_KEY = "duplicate_key"
    VALUE_NOT_ALLOWED = "value_not_allowed"
    CONDITIONAL_REQUIRED_MISSING = "conditional_required_missing"
    UNEXPECTED_COLUMN = "unexpected_column"


class ContractVerdict(StrEnum):
    """Same ladder as the audit verdict; owned here so contracts stay below evidence."""

    READY = "ready"
    READY_WITH_WARNINGS = "ready_with_warnings"
    REVIEW_REQUIRED = "review_required"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class WhenClause:
    """Predicate that makes another column required for matching rows."""

    column: str
    allowed_in: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "in": list(self.allowed_in)}


@dataclass(frozen=True, slots=True)
class ConditionalRequirement:
    """``column`` is required on rows where ``when`` matches."""

    column: str
    when: WhenClause

    def to_dict(self) -> dict[str, Any]:
        return {"column": self.column, "when": self.when.to_dict()}


@dataclass(frozen=True, slots=True)
class ContractColumn:
    """One named column in a schema contract."""

    name: str
    role: ColumnRole
    expected_type: ExpectedType
    allowed_values: tuple[Any, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "role": self.role.value,
            "type": self.expected_type.value,
        }
        if self.allowed_values is not None:
            payload["allowed_values"] = list(self.allowed_values)
        return payload


@dataclass(frozen=True, slots=True)
class SchemaContract:
    """Caller-declared expectations for one table.

    ``columns`` is ordered by declaration order. ``key`` names one or more
    columns that must be present, non-null, and unique as a composite.
    """

    columns: tuple[ContractColumn, ...]
    key: tuple[str, ...] = ()
    extra_columns: ExtraColumnsPolicy = ExtraColumnsPolicy.ALLOW
    conditional_requirements: tuple[ConditionalRequirement, ...] = ()
    max_example_rows: int = DEFAULT_MAX_EXAMPLE_ROWS

    def __post_init__(self) -> None:
        if self.max_example_rows < 1:
            raise ValidationError("max_example_rows must be a positive integer")
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValidationError("contract column names must be unique")
        known = set(names)
        for part in self.key:
            if part not in known:
                raise ValidationError(f"key column {part!r} is not declared in columns")
        for rule in self.conditional_requirements:
            if rule.column not in known:
                raise ValidationError(
                    f"conditional column {rule.column!r} is not declared in columns"
                )
            if rule.when.column not in known:
                raise ValidationError(
                    f"conditional when-column {rule.when.column!r} "
                    "is not declared in columns"
                )

    @property
    def by_name(self) -> Mapping[str, ContractColumn]:
        return {column.name: column for column in self.columns}

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": [column.to_dict() for column in self.columns],
            "key": list(self.key),
            "extra_columns": self.extra_columns.value,
            "conditional_requirements": [
                rule.to_dict() for rule in self.conditional_requirements
            ],
            "max_example_rows": self.max_example_rows,
        }


#: Alias kept for callers who think in closed lists rather than column fields.
AllowedValues = tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class ContractViolation:
    """One structured violation. Cell values are never included."""

    code: ViolationCode
    column: str | None
    field_path: str
    affected_row_count: int
    example_rows: tuple[int, ...]
    message: str
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "column": self.column,
            "field_path": self.field_path,
            "affected_row_count": self.affected_row_count,
            "example_rows": list(self.example_rows),
            "message": self.message,
            "severity": self.severity,
        }


@dataclass(frozen=True, slots=True)
class SchemaContractReport:
    """Deterministic contract check result for one frame."""

    verdict: ContractVerdict
    verdict_reasons: tuple[str, ...]
    violations: tuple[ContractViolation, ...]
    contract: Mapping[str, Any]
    checked_row_count: int
    checked_column_count: int
    max_example_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "verdict_reasons": list(self.verdict_reasons),
            "violations": [item.to_dict() for item in self.violations],
            "contract": dict(self.contract),
            "checked_row_count": self.checked_row_count,
            "checked_column_count": self.checked_column_count,
            "max_example_rows": self.max_example_rows,
        }
