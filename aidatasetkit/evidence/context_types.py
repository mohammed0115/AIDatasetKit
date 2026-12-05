"""G9 analytical-context vocabulary (distinct from audit schema 1.6).

The audit artifact remains the certified evidence record at schema 1.6. This
module defines the separate AI-ready analytical context document that may embed
an audit snapshot plus optional producer results without recomputing them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence.serialization import canonical, canonical_json

__all__ = [
    "CONTEXT_SCHEMA_ID",
    "CONTEXT_SCHEMA_VERSION",
    "DEFAULT_MAX_CONTEXT_BYTES",
    "SECTION_KEYS",
    "OMITTABLE_SECTION_KEYS",
    "AnalyticalKind",
    "SectionStatus",
    "ContextLimits",
    "ContextSection",
    "AnalyticalContext",
    "as_mapping",
]


#: Published schema identifier for the G9 analytical context document.
CONTEXT_SCHEMA_ID = "https://aidatasetkit.org/schemas/analytical-context/v1"

#: G9 context schema version. Distinct from :data:`ARTIFACT_SCHEMA_VERSION`.
CONTEXT_SCHEMA_VERSION = "1.0"

#: Default UTF-8 byte budget for the compact canonical JSON serialization.
DEFAULT_MAX_CONTEXT_BYTES = 262_144

#: Ordered section keys in the unified context document.
SECTION_KEYS: tuple[str, ...] = (
    "audit",
    "statistics",
    "temporal",
    "forecasts",
    "segments",
    "comparisons",
    "relationships",
    "visualization_plan",
)

#: Optional analytical sections that may be omitted under a size budget.
OMITTABLE_SECTION_KEYS: tuple[str, ...] = (
    "statistics",
    "temporal",
    "forecasts",
    "segments",
    "comparisons",
    "relationships",
    "visualization_plan",
)


class SectionStatus(StrEnum):
    """Whether a context section carries a payload."""

    PRESENT = "present"
    ABSENT = "absent"
    UNAVAILABLE = "unavailable"
    UNDEFINED = "undefined"
    OMITTED = "omitted"
    FAILED = "failed"


class AnalyticalKind(StrEnum):
    """Machine-readable truth class for a section payload."""

    OBSERVED_FACT = "observed_fact"
    CALCULATED_STATISTIC = "calculated_statistic"
    QUALITY_FINDING = "quality_finding"
    HISTORICAL_TREND = "historical_trend"
    FORECAST_ESTIMATE = "forecast_estimate"
    ANALYTICAL_ASSUMPTION = "analytical_assumption"
    CANDIDATE_RELATIONSHIP = "candidate_relationship"
    VERIFIED_RELATIONSHIP = "verified_relationship"
    UNDEFINED_METRIC = "undefined_metric"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_INTERPRETATION = "unsupported_interpretation"
    VISUALIZATION_SPECIFICATION = "visualization_specification"
    MIXED = "mixed"


@dataclass(frozen=True, slots=True)
class ContextLimits:
    """Declared resource budget for one analytical context document.

    The floor is 1024 bytes, but the mandatory fields of even an empty context
    serialize to about 1.9 KB, so a budget below that is accepted here and
    refused at assembly with :class:`ContextResourceLimitError`, whose message
    states the smallest size the given inputs allow (AI-005). The floor is not
    raised to the empty-context size because existing callers rely on small
    budgets producing that resource-limit refusal.
    """

    max_serialized_bytes: int = DEFAULT_MAX_CONTEXT_BYTES

    def __post_init__(self) -> None:
        value = self.max_serialized_bytes
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValidationError("max_serialized_bytes must be an int")
        if value < 1_024:
            raise ValidationError(
                "max_serialized_bytes must be at least 1024; negative and "
                "sub-kilobyte budgets are refused. Raising the limit expands the "
                "caller trust boundary and does not alone guarantee multi-tenant "
                "SaaS safety."
            )


@dataclass(frozen=True, slots=True)
class ContextSection:
    """One named analytical section with explicit status semantics."""

    status: SectionStatus
    kind: AnalyticalKind | None = None
    payload: Mapping[str, Any] | None = None
    limitations: tuple[str, ...] = ()
    error: str | None = None

    def __post_init__(self) -> None:
        _require_string_tuple(self, "limitations")

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical mapping for this section."""
        return {
            "status": self.status.value,
            "kind": None if self.kind is None else self.kind.value,
            "payload": (
                None
                if self.payload is None
                else canonical(dict(self.payload), path="section.payload")
            ),
            "limitations": list(self.limitations),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class AnalyticalContext:
    """Unified G9 analytical context for external AI consumers.

    Does not embed an autonomous agent. Does not call external model providers.
    Assembly never recomputes analytics; it only records producer results.
    """

    schema_id: str
    schema_version: str
    sections: Mapping[str, ContextSection]
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    resource: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    truth_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("limitations", "warnings", "truth_notes"):
            _require_string_tuple(self, name)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical context mapping (JSON-safe)."""
        return {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "sections": {
                key: self.sections[key].to_dict()
                for key in SECTION_KEYS
                if key in self.sections
            },
            "limitations": list(self.limitations),
            "warnings": list(self.warnings),
            "resource": canonical(dict(self.resource), path="resource"),
            "provenance": canonical(dict(self.provenance), path="provenance"),
            "truth_notes": list(self.truth_notes),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        """Return canonical JSON text for the context."""
        return canonical_json(self.to_dict(), indent=indent)

    def serialized_size_bytes(self) -> int:
        """Return the UTF-8 byte length of the compact canonical JSON form.

        A method, not a property: call ``context.serialized_size_bytes()``. The
        number is the length of ``to_json(indent=None)`` encoded as UTF-8, the
        same measure :class:`ContextLimits.max_serialized_bytes` is enforced
        against; an indented ``to_json(indent=2)`` is larger.
        """
        return len(self.to_json(indent=None).encode("utf-8"))

    def section(self, key: str) -> ContextSection:
        """Return one named section."""
        return self.sections[key]


def _require_string_tuple(instance: Any, name: str) -> None:
    """Refuse a bare string (or any non-sequence) where a tuple of strings belongs.

    A bare ``str`` would otherwise serialise as one item per character
    (TD-MYPY-004). Lists of strings are normalised to tuples.
    """
    value = getattr(instance, name)
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValidationError(
            f"{type(instance).__name__}.{name} must be a sequence of strings, "
            f"not {type(value).__name__}."
        )
    if not all(isinstance(item, str) for item in value):
        raise ValidationError(f"{type(instance).__name__}.{name} must contain only strings.")
    if isinstance(value, list):
        object.__setattr__(instance, name, tuple(value))


def as_mapping(value: Any, *, path: str) -> Mapping[str, Any] | None:
    """Convert a producer result to a mapping without recomputing it."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if not isinstance(payload, Mapping):
            raise ValidationError(f"{path}.to_dict() must return a mapping")
        return dict(payload)
    raise ValidationError(
        f"{path} must be a mapping or expose to_dict(); got {type(value).__name__}"
    )
