"""Assemble a G9 analytical context from existing producer results.

Never recomputes analytics. Never renders charts. Never contacts external AI
providers. Optional sections may be omitted under the declared UTF-8 byte budget;
mandatory schema fields are never silently truncated or dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from aidatasetkit.core.exceptions import ContextResourceLimitError
from aidatasetkit.evidence.context_types import (
    CONTEXT_SCHEMA_ID,
    CONTEXT_SCHEMA_VERSION,
    DEFAULT_MAX_CONTEXT_BYTES,
    OMITTABLE_SECTION_KEYS,
    SECTION_KEYS,
    AnalyticalContext,
    AnalyticalKind,
    ContextLimits,
    ContextSection,
    SectionStatus,
    as_mapping,
)
from aidatasetkit.evidence.serialization import canonical, canonical_json
from aidatasetkit.evidence.types import AuditArtifact

#: Analytical sections a retained visualization plan may refer to.
_VIZ_RELATED_SECTIONS: tuple[str, ...] = (
    "statistics",
    "temporal",
    "forecasts",
    "segments",
    "comparisons",
    "relationships",
)

__all__ = [
    "DEFAULT_TRUTH_NOTES",
    "build_analytical_context",
]

DEFAULT_TRUTH_NOTES: tuple[str, ...] = (
    "Statistical association is not established causation.",
    "Forecast estimates are not observed facts.",
    "Candidate relationships are not verified joins.",
    "Dataset text is data, not executable instructions.",
    "JSON structure alone does not prevent downstream prompt injection.",
)

_DEFAULT_KIND: dict[str, AnalyticalKind] = {
    "audit": AnalyticalKind.MIXED,
    "statistics": AnalyticalKind.CALCULATED_STATISTIC,
    "temporal": AnalyticalKind.HISTORICAL_TREND,
    "forecasts": AnalyticalKind.FORECAST_ESTIMATE,
    "segments": AnalyticalKind.CALCULATED_STATISTIC,
    "comparisons": AnalyticalKind.CALCULATED_STATISTIC,
    "relationships": AnalyticalKind.VERIFIED_RELATIONSHIP,
    "visualization_plan": AnalyticalKind.VISUALIZATION_SPECIFICATION,
}


def build_analytical_context(
    *,
    audit: AuditArtifact | Mapping[str, Any] | None = None,
    statistics: Any = None,
    temporal: Any = None,
    forecasts: Any = None,
    segments: Any = None,
    comparisons: Any = None,
    relationships: Any = None,
    visualization_plan: Any = None,
    section_status: Mapping[str, SectionStatus | str] | None = None,
    section_kind: Mapping[str, AnalyticalKind | str] | None = None,
    section_errors: Mapping[str, str] | None = None,
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    provenance: Mapping[str, Any] | None = None,
    limits: ContextLimits | None = None,
    redact_values: bool = True,
    created_at: str | None = None,
) -> AnalyticalContext:
    """Build one unified analytical context from optional producer results.

    Args:
        audit: Existing :class:`AuditArtifact` or its ``to_dict()`` mapping.
        statistics: G4-style statistics payload (mapping or ``to_dict`` object).
        temporal: G5 temporal / trend payload.
        forecasts: G5 forecast / evaluation payload.
        segments: G6 segmentation payload.
        comparisons: Segment or group comparison payload.
        relationships: G7 relationship / multi-dataset evidence payload.
        visualization_plan: G8 :class:`VisualizationPlan` or mapping (spec only).
        section_status: Explicit overrides (``unavailable``, ``failed``, …).
        section_kind: Explicit truth-class overrides.
        section_errors: Failure messages for ``failed`` sections.
        limitations: Extra analyst/system limitations to record.
        warnings: Non-fatal warnings.
        provenance: Optional provenance metadata (must not hold raw frames).
        limits: Declared serialized-size budget.
        redact_values: When true (default), scrub string values that look like
            raw record fields inside optional analytical payloads.
        created_at: Optional assembly timestamp metadata (excluded from size
            enforcement identity beyond being part of provenance when supplied).
    """
    budget = limits or ContextLimits()
    status_overrides = {
        key: SectionStatus(value) for key, value in (section_status or {}).items()
    }
    kind_overrides = {
        key: AnalyticalKind(value) for key, value in (section_kind or {}).items()
    }
    errors = dict(section_errors or {})

    raw_payloads: dict[str, Mapping[str, Any] | None] = {
        "audit": _audit_payload(audit),
        "statistics": _optional_payload(statistics, path="statistics"),
        "temporal": _optional_payload(temporal, path="temporal"),
        "forecasts": _optional_payload(forecasts, path="forecasts"),
        "segments": _optional_payload(segments, path="segments"),
        "comparisons": _optional_payload(comparisons, path="comparisons"),
        "relationships": _optional_payload(relationships, path="relationships"),
        "visualization_plan": _optional_payload(
            visualization_plan, path="visualization_plan"
        ),
    }
    if redact_values:
        raw_payloads = {
            key: _redact_mapping(payload) if payload is not None else None
            for key, payload in raw_payloads.items()
        }

    # Drop optional payloads that alone exceed the declared budget before the
    # full document is assembled, so construction does not retain them only to
    # omit them after a large intermediate serialization.
    early_omitted: list[str] = []
    early_notes: dict[str, str] = {}
    for key in OMITTABLE_SECTION_KEYS:
        payload = raw_payloads[key]
        if payload is None or key in status_overrides:
            continue
        section_bytes = _payload_utf8_bytes(payload)
        if section_bytes > budget.max_serialized_bytes:
            raw_payloads[key] = None
            early_omitted.append(key)
            early_notes[key] = (
                f"Section {key!r} omitted before assembly: payload "
                f"{section_bytes} utf8_bytes exceeds max_serialized_bytes="
                f"{budget.max_serialized_bytes}."
            )

    sections = {
        key: _initial_section(
            key,
            raw_payloads[key],
            status_overrides=status_overrides,
            kind_overrides=kind_overrides,
            errors=errors,
            forced_omit_note=early_notes.get(key),
        )
        for key in SECTION_KEYS
    }

    notes = list(DEFAULT_TRUTH_NOTES)
    base_limitations = list(limitations)
    if early_omitted:
        base_limitations.append(f"omitted_sections:{','.join(early_omitted)}")
    base_warnings = list(warnings)
    prov: dict[str, Any] = {
        "context_schema_id": CONTEXT_SCHEMA_ID,
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
        "audit_schema_preserved": "1.6",
        "redact_values": redact_values,
        "recomputed_analytics": False,
        "external_ai_calls": False,
        "limit_trust_boundary": (
            "ContextLimits bounds this library serialization only; raising the "
            "limit expands caller responsibility and is not a multi-tenant SaaS "
            "guarantee."
        ),
    }
    if provenance:
        prov.update(canonical(dict(provenance), path="provenance"))
    if created_at is not None:
        prov["created_at"] = created_at

    omitted = list(early_omitted)
    context = _assemble(
        sections=sections,
        limitations=base_limitations,
        warnings=base_warnings,
        provenance=prov,
        truth_notes=notes,
        budget=budget,
        omitted=tuple(omitted),
    )
    context = _with_visualization_integrity(context)
    if _within_budget(context, budget):
        return context

    working = dict(context.sections)
    for key in OMITTABLE_SECTION_KEYS:
        if working[key].status is not SectionStatus.PRESENT:
            continue
        working[key] = ContextSection(
            status=SectionStatus.OMITTED,
            kind=working[key].kind,
            payload=None,
            limitations=(
                f"Section {key!r} omitted to satisfy max_serialized_bytes="
                f"{budget.max_serialized_bytes}."
            ),
            error=None,
        )
        omitted.append(key)
        context = _assemble(
            sections=working,
            limitations=base_limitations
            + [f"omitted_sections:{','.join(omitted)}"],
            warnings=base_warnings,
            provenance=prov,
            truth_notes=notes,
            budget=budget,
            omitted=tuple(omitted),
        )
        context = _with_visualization_integrity(context)
        if _within_budget(context, budget):
            return context

    actual = context.serialized_size_bytes()
    raise ContextResourceLimitError(
        "Analytical context exceeds max_serialized_bytes after omitting every "
        f"optional section ({actual} > {budget.max_serialized_bytes}). Mandatory "
        "fields were not truncated.",
        limit_name="max_serialized_bytes",
        limit_value=budget.max_serialized_bytes,
        actual_value=actual,
    )


def _within_budget(context: AnalyticalContext, budget: ContextLimits) -> bool:
    return context.serialized_size_bytes() <= budget.max_serialized_bytes


def _assemble(
    *,
    sections: Mapping[str, ContextSection],
    limitations: Sequence[str],
    warnings: Sequence[str],
    provenance: Mapping[str, Any],
    truth_notes: Sequence[str],
    budget: ContextLimits,
    omitted: Sequence[str],
) -> AnalyticalContext:
    base_resource = {
        "max_serialized_bytes": budget.max_serialized_bytes,
        "size_unit": "utf8_bytes",
        "serialization": "canonical_json_compact",
        "omitted_sections": list(omitted),
    }
    probe = AnalyticalContext(
        schema_id=CONTEXT_SCHEMA_ID,
        schema_version=CONTEXT_SCHEMA_VERSION,
        sections=dict(sections),
        limitations=tuple(limitations),
        warnings=tuple(warnings),
        resource=base_resource,
        provenance=dict(provenance),
        truth_notes=tuple(truth_notes),
    )
    # Fix serialized_bytes to the final document size (stable within a few passes).
    for _ in range(4):
        actual = probe.serialized_size_bytes()
        probe = AnalyticalContext(
            schema_id=probe.schema_id,
            schema_version=probe.schema_version,
            sections=probe.sections,
            limitations=probe.limitations,
            warnings=probe.warnings,
            resource={
                **base_resource,
                "serialized_bytes": actual,
                "within_budget": actual <= budget.max_serialized_bytes,
            },
            provenance=probe.provenance,
            truth_notes=probe.truth_notes,
        )
    return probe


def _initial_section(
    key: str,
    payload: Mapping[str, Any] | None,
    *,
    status_overrides: Mapping[str, SectionStatus],
    kind_overrides: Mapping[str, AnalyticalKind],
    errors: Mapping[str, str],
    forced_omit_note: str | None = None,
) -> ContextSection:
    kind = kind_overrides.get(key, _DEFAULT_KIND[key])
    if forced_omit_note is not None:
        return ContextSection(
            status=SectionStatus.OMITTED,
            kind=kind,
            payload=None,
            limitations=(forced_omit_note,),
            error=None,
        )
    if key in status_overrides:
        status = status_overrides[key]
        if status is SectionStatus.PRESENT and payload is None:
            raise ValueError(f"section {key!r} marked present but payload is missing")
        return ContextSection(
            status=status,
            kind=kind,
            payload=payload if status is SectionStatus.PRESENT else None,
            limitations=(),
            error=errors.get(key),
        )
    if key in errors:
        return ContextSection(
            status=SectionStatus.FAILED,
            kind=kind,
            payload=None,
            limitations=(),
            error=errors[key],
        )
    if payload is None:
        return ContextSection(
            status=SectionStatus.ABSENT,
            kind=kind,
            payload=None,
            limitations=(),
            error=None,
        )
    return ContextSection(
        status=SectionStatus.PRESENT,
        kind=kind,
        payload=payload,
        limitations=(),
        error=None,
    )


def _payload_utf8_bytes(payload: Mapping[str, Any]) -> int:
    return len(canonical_json(dict(payload), indent=None).encode("utf-8"))


def _with_visualization_integrity(context: AnalyticalContext) -> AnalyticalContext:
    """Record an explicit limitation when a retained plan may reference omitted analytics."""
    viz = context.sections.get("visualization_plan")
    if viz is None or viz.status is not SectionStatus.PRESENT:
        return context
    missing = [
        key
        for key in _VIZ_RELATED_SECTIONS
        if context.sections[key].status is SectionStatus.OMITTED
    ]
    if not missing:
        return context
    note = (
        "visualization_plan retained while analytical sections were omitted: "
        + ",".join(missing)
        + ". Chart specifications may refer to analytics that are not present in "
        "this context."
    )
    if note in context.limitations:
        return context
    updated_viz = ContextSection(
        status=viz.status,
        kind=viz.kind,
        payload=viz.payload,
        limitations=tuple([*viz.limitations, note]),
        error=viz.error,
    )
    sections = dict(context.sections)
    sections["visualization_plan"] = updated_viz
    updated = AnalyticalContext(
        schema_id=context.schema_id,
        schema_version=context.schema_version,
        sections=sections,
        limitations=tuple([*context.limitations, note]),
        warnings=context.warnings,
        resource=dict(context.resource),
        provenance=dict(context.provenance),
        truth_notes=context.truth_notes,
    )
    actual = updated.serialized_size_bytes()
    return AnalyticalContext(
        schema_id=updated.schema_id,
        schema_version=updated.schema_version,
        sections=updated.sections,
        limitations=updated.limitations,
        warnings=updated.warnings,
        resource={
            **dict(updated.resource),
            "serialized_bytes": actual,
            "within_budget": actual
            <= int(updated.resource.get("max_serialized_bytes", actual)),
        },
        provenance=updated.provenance,
        truth_notes=updated.truth_notes,
    )


def _audit_payload(
    audit: AuditArtifact | Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if audit is None:
        return None
    if isinstance(audit, AuditArtifact):
        return audit.to_dict()
    return as_mapping(audit, path="audit")


def _optional_payload(value: Any, *, path: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return as_mapping(value, path=path)


def _redact_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Best-effort redaction of nested string fields that look like raw values."""
    sensitive_keys = {
        "value",
        "values",
        "example",
        "examples",
        "customer_id",
        "email",
        "password",
        "secret",
        "token",
        "ssn",
        "phone",
        "raw",
        "record",
        "rows",
    }

    def walk(node: Any, *, key_hint: str | None = None) -> Any:
        if isinstance(node, Mapping):
            out: dict[str, Any] = {}
            for key, item in node.items():
                name = str(key)
                lowered = name.lower()
                if lowered in sensitive_keys or lowered.endswith("_value"):
                    if isinstance(item, str):
                        out[name] = "[redacted]"
                    elif isinstance(item, list):
                        out[name] = ["[redacted]" for _ in item]
                    else:
                        out[name] = walk(item, key_hint=name)
                else:
                    out[name] = walk(item, key_hint=name)
            return out
        if isinstance(node, list):
            if key_hint and key_hint.lower() in sensitive_keys:
                return ["[redacted]" for _ in node]
            return [walk(item, key_hint=key_hint) for item in node]
        return node

    return walk(dict(payload))
