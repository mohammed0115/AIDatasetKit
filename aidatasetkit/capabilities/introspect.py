"""Build a capability's argument schema from the function itself (G2-CAP-01).

The signature gives the names, the defaults and which arguments are required;
the annotations (strings, since every engine module uses postponed evaluation)
give the JSON types; the ``Args:`` section of the docstring gives each
argument's description. A short declaration says only what the code cannot:
how a table or a result object is supplied, and which arguments stay at their
defaults.

What it does not do: import an annotation's module or evaluate an annotation.
Names are looked up in the function's own module namespace, and only
enumerations are read from it (for their member values).
"""

from __future__ import annotations

import enum
import inspect
import re
from collections.abc import Callable, Mapping
from typing import Any

from aidatasetkit.capabilities.types import ParamKind, ParamSpec

__all__ = [
    "PATH_PATTERN",
    "REFERENCE_PATTERN",
    "annotation_schema",
    "docstring_args",
    "kind_schema",
    "param_specs",
    "summary_line",
]

#: Data roles and step ids: short lower-case identifiers.
REFERENCE_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"

#: A relative path of plain segments; ``.`` and ``..`` segments are refused.
PATH_PATTERN = r"^(?!.*(^|/)\.{1,2}(/|$))[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$"

_SIMPLE: dict[str, dict[str, Any]] = {
    "None": {"type": "null"},
    "int": {"type": "integer"},
    "float": {"type": "number"},
    "bool": {"type": "boolean"},
    "str": {"type": "string"},
    "Hashable": {"type": "string"},
    "Any": {},
    "np.ndarray": {"type": "array", "items": {"type": "number"}},
}
_SEQUENCES = frozenset({"list", "Sequence", "Iterable", "tuple", "set", "frozenset"})
_MAPPINGS = frozenset({"dict", "Mapping"})


def _split_top(text: str, separator: str) -> list[str]:
    """Split ``text`` on ``separator`` outside brackets."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _enum_schema(name: str, namespace: Mapping[str, Any]) -> dict[str, Any] | None:
    found = namespace.get(name)
    if isinstance(found, type) and issubclass(found, enum.Enum):
        return {"type": "string", "enum": [str(member.value) for member in found]}
    return None


def _generic_schema(text: str, namespace: Mapping[str, Any]) -> dict[str, Any] | None:
    head, _, rest = text.partition("[")
    inner = _split_top(rest[:-1], ",")
    if head in _SEQUENCES:
        if head == "tuple" and inner and inner[-1] != "...":
            items = [annotation_schema(part, namespace) for part in inner]
            if any(item is None for item in items) or any(i != items[0] for i in items):
                return None
            assert items[0] is not None
            return {"type": "array", "items": items[0], "minItems": len(inner),
                    "maxItems": len(inner)}
        item = annotation_schema(inner[0], namespace) if inner else {}
        return None if item is None else {"type": "array", "items": item}
    if head in _MAPPINGS and len(inner) == 2 and inner[0] == "str":
        value = annotation_schema(inner[1], namespace)
        return None if value is None else {"type": "object", "additionalProperties": value}
    return None


def _one(text: str, namespace: Mapping[str, Any]) -> dict[str, Any] | None:
    if text in _SIMPLE:
        return dict(_SIMPLE[text])
    if text.endswith("]") and "[" in text:
        return _generic_schema(text, namespace)
    return _enum_schema(text, namespace)


def annotation_schema(text: str, namespace: Mapping[str, Any]) -> dict[str, Any] | None:
    """JSON Schema of an annotation string, or ``None`` when no JSON value fits it.

    Alternatives that cannot be JSON (a callable, a config object) are dropped
    from a union; a plain ``str`` beside an enumeration is dropped because the
    enumeration is the stricter contract.
    """
    options = [_one(part, namespace) for part in _split_top(text.strip(), "|")]
    usable = [option for option in options if option is not None]
    if not usable:
        return None
    if any(option == {} for option in usable):
        return {}
    if any("enum" in option for option in usable):
        usable = [option for option in usable if option != {"type": "string"}]
    unique: list[dict[str, Any]] = []
    for option in usable:
        if option not in unique:
            unique.append(option)
    if len(unique) == 1:
        return unique[0]
    if all(set(option) == {"type"} for option in unique):
        return {"type": [option["type"] for option in unique]}
    return {"anyOf": unique}


def _reference(key: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {key: {"type": "string", "pattern": REFERENCE_PATTERN}},
        "required": [key],
        "additionalProperties": False,
    }


def _forecast_model_schema() -> dict[str, Any]:
    order = {"type": "array", "items": {"type": "integer", "minimum": 0},
             "minItems": 3, "maxItems": 3}
    ets = {
        "type": "object",
        "properties": {
            "kind": {"const": "ets"},
            "error": {"type": "string", "enum": ["add", "mul"]},
            "trend": {"type": ["string", "null"], "enum": ["add", "mul", None]},
            "damped_trend": {"type": "boolean"},
            "seasonal": {"type": ["string", "null"], "enum": ["add", "mul", None]},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    arima = {
        "type": "object",
        "properties": {
            "kind": {"const": "arima"},
            "order": order,
            "seasonal_order": order,
            "trend": {"type": ["string", "null"]},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }
    return {"anyOf": [ets, arima]}


def _mlp_settings_schema() -> dict[str, Any]:
    import dataclasses

    from aidatasetkit.deep import MLPSettings

    properties: dict[str, Any] = {}
    for item in dataclasses.fields(MLPSettings):
        schema = annotation_schema(str(item.type), {})
        properties[item.name] = {} if schema is None else schema
    return {"type": "object", "properties": properties, "additionalProperties": False}


def kind_schema(kind: str) -> dict[str, Any] | None:
    """The schema a declared argument kind imposes (``None`` for plain values)."""
    builders: dict[str, Callable[[], dict[str, Any]]] = {
        ParamKind.DATA: lambda: _reference("$data"),
        ParamKind.STEP: lambda: _reference("$step"),
        ParamKind.STEPS: lambda: {"type": "array", "items": _reference("$step")},
        ParamKind.DATA_OR_STEP: lambda: {"anyOf": [_reference("$data"), _reference("$step")]},
        ParamKind.VALUE_OR_STEP: lambda: {"anyOf": [{"type": "number"}, _reference("$step")]},
        ParamKind.MODEL_NAME: lambda: {"type": "string", "pattern": r"^[A-Za-z0-9_-]{1,64}$"},
        ParamKind.FORECAST_MODEL: _forecast_model_schema,
        ParamKind.BUDGET: lambda: {
            "type": "object",
            "properties": {
                "max_trials": {"type": ["integer", "null"], "minimum": 1},
                "max_seconds": {"type": ["number", "null"], "exclusiveMinimum": 0},
            },
            "additionalProperties": False,
        },
        ParamKind.SEARCH_SPACE: lambda: {
            "type": "object",
            "additionalProperties": {"type": "array", "minItems": 1},
            "minProperties": 1,
        },
        ParamKind.MLP_SETTINGS: _mlp_settings_schema,
        ParamKind.PATH: lambda: {"type": "string", "pattern": PATH_PATTERN, "maxLength": 255},
        ParamKind.ARRAY: lambda: {"type": "array"},
    }
    builder = builders.get(kind)
    return None if builder is None else builder()


#: How a plan supplies each declared kind, put before the docstring text.
_KIND_TEXT: dict[str, str] = {
    ParamKind.DATA: 'Plan form: {"$data": "<role>"} (a table bound at execution).',
    ParamKind.STEP: 'Plan form: {"$step": "<earlier step id>"}.',
    ParamKind.STEPS: 'Plan form: a list of {"$step": "<earlier step id>"}.',
    ParamKind.DATA_OR_STEP: 'Plan form: {"$data": "<role>"} or {"$step": "<step id>"}.',
    ParamKind.VALUE_OR_STEP: 'Plan form: a number or {"$step": "<step id>"}.',
    ParamKind.MODEL_NAME: "Plan form: a registered model name (never an object or a path).",
    ParamKind.FORECAST_MODEL: 'Plan form: {"kind": "ets", ...} or {"kind": "arima", ...}.',
    ParamKind.BUDGET: 'Plan form: {"max_trials": int, "max_seconds": number}.',
    ParamKind.SEARCH_SPACE: 'Plan form: {"<parameter>": [candidate values]}.',
    ParamKind.MLP_SETTINGS: "Plan form: MLP settings; omitted keys take the defaults.",
    ParamKind.PATH: "Plan form: a relative path inside the run's workspace.",
    ParamKind.ARRAY: "Plan form: a JSON array.",
}


def summary_line(function: Callable[..., Any]) -> str:
    """The first line of ``function``'s docstring."""
    doc = inspect.getdoc(function) or ""
    return doc.splitlines()[0].strip() if doc else ""


def _args_section(function: Callable[..., Any]) -> list[str]:
    lines: list[str] = []
    inside = False
    for line in (inspect.getdoc(function) or "").splitlines():
        if line.strip() in {"Args:", "Arguments:", "Parameters:"}:
            inside = True
            continue
        if inside and line and not line.startswith(" "):
            break
        if inside:
            lines.append(line)
    return lines


def docstring_args(function: Callable[..., Any]) -> dict[str, str]:
    """``{argument: description}`` from the ``Args:`` section of the docstring.

    Entries may name several arguments (``a, b, c: As for ...``), and the list
    of names may wrap onto the next line.
    """
    found: dict[str, str] = {}
    group: list[str] = []
    pending = ""
    for line in _args_section(function):
        text = line.strip()
        starts_entry = line.startswith("    ") and not line.startswith("     ")
        if pending or starts_entry:
            head = f"{pending} {text}".strip() if pending else text
            match = re.match(r"^(\w+(?:, *\w+)*)(?: \([^)]*\))?: ?(.*)$", head)
            if match:
                group = [name.strip() for name in match.group(1).split(",")]
                for name in group:
                    found[name] = match.group(2).strip()
                pending = ""
                continue
            if re.match(r"^\w+(?:, *\w+)*,$", head):
                pending = head
                continue
        if group and text:
            for name in group:
                found[name] = f"{found[name]} {text}".strip()
    return found


def _jsonable_default(value: Any) -> tuple[bool, Any]:
    if isinstance(value, enum.Enum):
        value = value.value
    if value is None or isinstance(value, (bool, int, float, str)):
        return True, value
    if isinstance(value, tuple) and all(isinstance(v, (int, float, str)) for v in value):
        return True, list(value)
    return False, None


def param_specs(
    function: Callable[..., Any],
    *,
    kinds: Mapping[str, tuple[str, str | None]],
    hidden: Mapping[str, str],
) -> tuple[tuple[ParamSpec, ...], list[str]]:
    """The plannable arguments of ``function`` and the problems found.

    ``kinds`` maps an argument to ``(kind, usage)``; every other argument is a
    plain JSON value typed from its annotation. ``hidden`` arguments must have
    defaults. A required argument that no JSON value fits and that is neither
    declared nor hidden is a problem, so the registry cannot drift from the code.
    """
    namespace = getattr(function, "__globals__", {})
    described = docstring_args(function)
    specs: list[ParamSpec] = []
    problems: list[str] = []
    signature = inspect.signature(function)
    for name in [*kinds, *hidden]:
        if name not in signature.parameters:
            problems.append(f"declared argument {name!r} is not in the signature")
    for name, parameter in signature.parameters.items():
        required = parameter.default is inspect.Parameter.empty
        if name in hidden:
            if required:
                problems.append(f"{name!r} is hidden but has no default")
            continue
        kind, usage = kinds.get(name, (ParamKind.VALUE, None))
        schema = kind_schema(kind)
        if schema is None:
            schema = annotation_schema(str(parameter.annotation), namespace)
        if schema is None:
            problems.append(f"{name!r} ({parameter.annotation}) has no JSON form; declare it")
            continue
        schema = _with_default(schema, parameter.default, kind)
        text = " ".join(part for part in (_KIND_TEXT.get(kind, ""), described.get(name, ""))
                        if part)
        if text:
            schema["description"] = text
        specs.append(ParamSpec(name=name, kind=kind, schema=schema, required=required,
                               usage=usage, description=text,
                               annotation=str(parameter.annotation)))
    return tuple(specs), problems


def _with_default(schema: dict[str, Any], default: Any, kind: str) -> dict[str, Any]:
    schema = dict(schema)
    if default is inspect.Parameter.empty or kind != ParamKind.VALUE:
        return schema
    ok, value = _jsonable_default(default)
    if not ok:
        return schema
    if isinstance(value, str) and "enum" in schema and value not in schema["enum"]:
        schema["enum"] = [*schema["enum"], value]
    for option in schema.get("anyOf", ()):
        if isinstance(value, str) and "enum" in option and value not in option["enum"]:
            option["enum"] = [*option["enum"], value]
    schema["default"] = value
    return schema
