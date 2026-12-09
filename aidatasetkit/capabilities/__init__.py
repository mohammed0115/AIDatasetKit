"""Capability registry for agents and tools (Gen II, E19, G2-CAP-01 / G2-ORC-03).

What it does:

* lists one :class:`Capability` per public function of every Gen II engine
  (validation, optimization, explain, diagnostics, lifecycle, monitoring,
  governance, forecasting, deep) plus two plan-step adapters of Generation I
  operations (:func:`fit_model`, :func:`check_leakage`);
* builds each entry from the code (signature, annotations, docstring) and a
  short declaration (engine, output schema, extra, gate, preconditions,
  example), so it cannot drift from the functions it describes;
* reports which capabilities can run *now*: :func:`available` drops those whose
  optional extra is not installed, asked with :func:`importlib.util.find_spec`
  so no optional backend is imported;
* exports the argument schemas as plain JSON Schema or as tool definitions
  (:func:`tool_definitions`) and checks arguments against them
  (:func:`validate_arguments`).

What it does not do: execute anything, or decide whether a sequence of steps
is scientifically valid. Plans, rules, approvals and execution belong to
:mod:`aidatasetkit.orchestration`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aidatasetkit.capabilities.availability import (
    EXTRA_PACKAGES,
    extra_installed,
    installed_extras,
)
from aidatasetkit.capabilities.catalog import ENGINE_MODULES, build_capabilities
from aidatasetkit.capabilities.schema_subset import (
    DIALECT,
    SUPPORTED_KEYWORDS,
    check_schema,
    validate_instance,
)
from aidatasetkit.capabilities.steps import (
    FITTED_MODEL_SCHEMA,
    LEAKAGE_CHECK_SCHEMA,
    FittedModel,
    LeakageCheck,
    check_leakage,
    fit_model,
)
from aidatasetkit.capabilities.tools import (
    TOOL_FORMATS,
    capability_id_for_tool,
    tool_definitions,
    tool_name,
)
from aidatasetkit.capabilities.types import (
    CAPABILITY_SCHEMA,
    Capability,
    DataUsage,
    ParamKind,
    ParamSpec,
)
from aidatasetkit.core.exceptions import PlanError

__all__ = [
    "CAPABILITY_SCHEMA",
    "DIALECT",
    "ENGINE_MODULES",
    "EXTRA_PACKAGES",
    "FITTED_MODEL_SCHEMA",
    "LEAKAGE_CHECK_SCHEMA",
    "SUPPORTED_KEYWORDS",
    "TOOL_FORMATS",
    "Capability",
    "DataUsage",
    "FittedModel",
    "LeakageCheck",
    "ParamKind",
    "ParamSpec",
    "available",
    "capability_id_for_tool",
    "check_leakage",
    "check_schema",
    "describe_capabilities",
    "export_tools",
    "extra_installed",
    "fit_model",
    "get_capability",
    "installed_extras",
    "is_available",
    "list_capabilities",
    "tool_name",
    "validate_arguments",
    "validate_instance",
]


def list_capabilities() -> tuple[Capability, ...]:
    """Every capability, installed or not, sorted by id."""
    return build_capabilities()


def get_capability(capability_id: str) -> Capability:
    """The capability with this id.

    Raises:
        PlanError: When no capability has that id (the message lists close ids).
    """
    for capability in build_capabilities():
        if capability.id == capability_id:
            return capability
    import difflib

    known = [c.id for c in build_capabilities()]
    close = difflib.get_close_matches(str(capability_id), known, n=3, cutoff=0.6)
    hint = f" Did you mean {close}?" if close else ""
    raise PlanError(f"No capability is registered as {capability_id!r}.{hint}")


def is_available(capability: Capability) -> bool:
    """Whether the capability's own extra is installed now."""
    return extra_installed(capability.extra)


def available() -> tuple[Capability, ...]:
    """The capabilities that can run in this environment now.

    A capability whose extra is missing is left out; it is still listed by
    :func:`list_capabilities`, marked ``"available": false``.
    """
    return tuple(c for c in build_capabilities() if is_available(c))


def describe_capabilities(*, available_only: bool = False) -> dict[str, Any]:
    """JSON-safe listing: every capability with its availability and the extras."""
    chosen = available() if available_only else build_capabilities()
    return {
        "schema": "aidatasetkit.capability_list/1",
        "extras": installed_extras(),
        "capabilities": [c.to_dict(available=is_available(c)) for c in chosen],
    }


def export_tools(format: str = "json_schema", *, available_only: bool = True) -> Any:
    """The (available, plannable) capabilities as tool definitions.

    ``format`` is one of :data:`TOOL_FORMATS`.

    Raises:
        PlanError: For an unknown ``format``.
    """
    chosen = available() if available_only else build_capabilities()
    return tool_definitions(chosen, format)


def validate_arguments(capability_id: str, arguments: Mapping[str, Any]) -> list[str]:
    """Every way ``arguments`` violates the capability's input schema."""
    return validate_instance(get_capability(capability_id).input_schema, dict(arguments))
