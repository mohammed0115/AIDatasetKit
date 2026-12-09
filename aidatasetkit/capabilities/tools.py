"""Capabilities as JSON tool definitions for agents (G2-ORC-03).

Three shapes of the same information, all vendor-neutral:

* ``"json_schema"`` -- ``{capability id: input JSON Schema}``, the plain form;
* ``"function_parameters"`` -- a list of
  ``{"type": "function", "function": {"name", "description", "parameters"}}``
  objects, the shape used by tool-calling interfaces that wrap a function
  declaration;
* ``"input_schema"`` -- a list of ``{"name", "description", "input_schema"}``
  objects, the shape used by tool-calling interfaces that take the schema
  directly.

A tool name is the capability id with ``.`` replaced by ``__`` (letters,
digits, ``_`` and ``-`` only, as most tool interfaces require);
:func:`capability_id_for_tool` reverses it. Every schema passes
:func:`aidatasetkit.capabilities.schema_subset.check_schema`.

What it does not do: call a tool. A tool call becomes a plan step, and plans
run through :mod:`aidatasetkit.orchestration` with its rules and approvals.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from aidatasetkit.capabilities.schema_subset import DIALECT
from aidatasetkit.capabilities.types import Capability
from aidatasetkit.core.exceptions import PlanError

__all__ = ["TOOL_FORMATS", "capability_id_for_tool", "tool_definitions", "tool_name"]

TOOL_FORMATS: tuple[str, ...] = ("json_schema", "function_parameters", "input_schema")


def tool_name(capability_id: str) -> str:
    """The tool name of a capability id (``validation.cross_validate`` ->
    ``validation__cross_validate``)."""
    return capability_id.replace(".", "__")


def capability_id_for_tool(name: str) -> str:
    """The capability id of a tool name (the reverse of :func:`tool_name`)."""
    return name.replace("__", ".", 1)


def _description(capability: Capability) -> str:
    parts = [capability.summary]
    if capability.gated:
        parts.append(f"Needs a person's approval before it runs: {capability.gate_reason}.")
    if capability.extra:
        parts.append(f"Needs the '{capability.extra}' extra.")
    if capability.preconditions:
        parts.append("Preconditions: " + "; ".join(capability.preconditions) + ".")
    parts.append(
        'Pass tables as {"$data": "<role>"} and earlier results as {"$step": "<step id>"}.'
    )
    return " ".join(parts)


def _schema(capability: Capability) -> dict[str, Any]:
    return {"$schema": DIALECT, "title": capability.id, **capability.input_schema}


def tool_definitions(capabilities: Iterable[Capability], format: str = "json_schema") -> Any:
    """The capabilities in one of :data:`TOOL_FORMATS`.

    Raises:
        PlanError: For an unknown ``format``.
    """
    plannable = [c for c in capabilities if c.plannable]
    if format == "json_schema":
        return {c.id: _schema(c) for c in plannable}
    if format == "function_parameters":
        return [
            {"type": "function",
             "function": {"name": tool_name(c.id), "description": _description(c),
                          "parameters": c.input_schema}}
            for c in plannable
        ]
    if format == "input_schema":
        return [
            {"name": tool_name(c.id), "description": _description(c),
             "input_schema": c.input_schema}
            for c in plannable
        ]
    raise PlanError(f"Unknown tool format {format!r}; use one of {list(TOOL_FORMATS)}.")
