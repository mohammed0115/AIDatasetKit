"""Published G9 analytical-context JSON Schema loader and validator.

Uses no third-party JSON Schema engine. The packaged schema document is the
authoritative contract; validation here covers the approved structural rules
required for G9-11 acceptance without adding a new runtime dependency.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from typing import Any

from aidatasetkit.core.exceptions import ContextSchemaError
from aidatasetkit.evidence.context_types import (
    CONTEXT_SCHEMA_ID,
    CONTEXT_SCHEMA_VERSION,
    SECTION_KEYS,
    AnalyticalKind,
    SectionStatus,
)

__all__ = [
    "context_schema_document",
    "context_schema_path_name",
    "validate_analytical_context",
]

_SCHEMA_RESOURCE = "analytical_context_v1.json"
_REQUIRED_ROOT = (
    "schema_id",
    "schema_version",
    "sections",
    "limitations",
    "warnings",
    "resource",
    "provenance",
    "truth_notes",
)
_REQUIRED_SECTION = ("status", "kind", "payload", "limitations", "error")
_REQUIRED_RESOURCE = (
    "max_serialized_bytes",
    "size_unit",
    "serialization",
    "omitted_sections",
)


def context_schema_path_name() -> str:
    """Return the packaged schema filename."""
    return _SCHEMA_RESOURCE


@lru_cache(maxsize=1)
def context_schema_document() -> dict[str, Any]:
    """Load the published analytical-context JSON Schema from package data."""
    root = resources.files("aidatasetkit.schemas")
    text = (root / _SCHEMA_RESOURCE).read_text(encoding="utf-8")
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ContextSchemaError("Packaged analytical context schema must be an object")
    return document


def validate_analytical_context(payload: Mapping[str, Any]) -> None:
    """Validate a serialized analytical context against the published contract.

    Raises:
        ContextSchemaError: On any structural or type violation.
    """
    if not isinstance(payload, Mapping):
        raise ContextSchemaError("Analytical context must be a JSON object")

    for key in _REQUIRED_ROOT:
        if key not in payload:
            raise ContextSchemaError(f"Missing required property {key!r}")

    if payload.get("schema_id") != CONTEXT_SCHEMA_ID:
        raise ContextSchemaError(
            f"Unsupported schema_id {payload.get('schema_id')!r}; "
            f"expected {CONTEXT_SCHEMA_ID!r}"
        )
    if payload.get("schema_version") != CONTEXT_SCHEMA_VERSION:
        raise ContextSchemaError(
            f"Unsupported schema_version {payload.get('schema_version')!r}; "
            f"expected {CONTEXT_SCHEMA_VERSION!r}"
        )

    sections = payload["sections"]
    if not isinstance(sections, Mapping):
        raise ContextSchemaError("'sections' must be an object")
    for key in SECTION_KEYS:
        if key not in sections:
            raise ContextSchemaError(f"Missing required section {key!r}")
        _validate_section(key, sections[key])
    for key in sections:
        if key not in SECTION_KEYS:
            raise ContextSchemaError(f"Unexpected section {key!r}")

    for name in ("limitations", "warnings", "truth_notes"):
        value = payload[name]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ContextSchemaError(f"{name!r} must be an array of strings")

    resource = payload["resource"]
    if not isinstance(resource, Mapping):
        raise ContextSchemaError("'resource' must be an object")
    for key in _REQUIRED_RESOURCE:
        if key not in resource:
            raise ContextSchemaError(f"Missing resource property {key!r}")
    if not isinstance(resource["max_serialized_bytes"], int):
        raise ContextSchemaError("'resource.max_serialized_bytes' must be an integer")
    if resource["size_unit"] != "utf8_bytes":
        raise ContextSchemaError("'resource.size_unit' must be 'utf8_bytes'")
    if resource["serialization"] != "canonical_json_compact":
        raise ContextSchemaError(
            "'resource.serialization' must be 'canonical_json_compact'"
        )
    omitted = resource["omitted_sections"]
    if not isinstance(omitted, list) or not all(isinstance(item, str) for item in omitted):
        raise ContextSchemaError("'resource.omitted_sections' must be an array of strings")

    if not isinstance(payload["provenance"], Mapping):
        raise ContextSchemaError("'provenance' must be an object")

    _reject_nonfinite(payload, path="$")


def _validate_section(name: str, section: Any) -> None:
    if not isinstance(section, Mapping):
        raise ContextSchemaError(f"Section {name!r} must be an object")
    for key in _REQUIRED_SECTION:
        if key not in section:
            raise ContextSchemaError(f"Section {name!r} missing {key!r}")
    try:
        status = SectionStatus(section["status"])
    except ValueError as exc:
        raise ContextSchemaError(
            f"Section {name!r} has invalid status {section['status']!r}"
        ) from exc
    kind = section["kind"]
    if kind is not None:
        try:
            AnalyticalKind(kind)
        except ValueError as exc:
            raise ContextSchemaError(
                f"Section {name!r} has invalid kind {kind!r}"
            ) from exc
    payload = section["payload"]
    if status is SectionStatus.PRESENT:
        if not isinstance(payload, Mapping):
            raise ContextSchemaError(
                f"Section {name!r} status=present requires an object payload"
            )
    elif payload is not None:
        raise ContextSchemaError(
            f"Section {name!r} status={status.value} requires payload=null"
        )
    limitations = section["limitations"]
    if not isinstance(limitations, list) or not all(
        isinstance(item, str) for item in limitations
    ):
        raise ContextSchemaError(f"Section {name!r} limitations must be string array")
    error = section["error"]
    if error is not None and not isinstance(error, str):
        raise ContextSchemaError(f"Section {name!r} error must be string or null")
    if status is SectionStatus.FAILED and not error:
        raise ContextSchemaError(f"Section {name!r} status=failed requires error text")


def _reject_nonfinite(value: Any, *, path: str) -> None:
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ContextSchemaError(
                f"{path} contains a non-finite number; use null or a structured "
                "undefined representation instead of NaN/Infinity"
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _reject_nonfinite(item, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite(item, path=f"{path}[{index}]")
