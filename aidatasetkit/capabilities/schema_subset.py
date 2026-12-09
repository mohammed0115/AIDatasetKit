"""A small JSON Schema checker for the schemas this package generates (G2-ORC-03).

The library has no third-party JSON Schema engine as a runtime dependency (the
G9 analytical-context validator in :mod:`aidatasetkit.evidence.context_schema`
is hand-written for the same reason), and adding one for tool schemas would
widen the install for every user. The capability and plan schemas use a small,
fixed subset of JSON Schema (draft 2020-12 keywords, same meaning); this module
checks documents against that subset and nothing more.

What it does:

* :func:`check_schema` refuses a schema that uses a keyword outside
  :data:`SUPPORTED_KEYWORDS` or a malformed value for one of them, so a
  generated schema can never silently rely on a keyword nobody checks;
* :func:`validate_instance` returns every violation of an instance as
  ``"<path>: <message>"`` strings (empty when valid).

What it does not do: resolve ``$ref``, formats, conditionals, or any keyword
not listed. ``$schema``, ``$id``, ``title``, ``description``, ``default`` and
``examples`` are annotations only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

__all__ = ["DIALECT", "SUPPORTED_KEYWORDS", "check_schema", "validate_instance"]

#: The dialect whose keyword meanings the subset follows.
DIALECT = "https://json-schema.org/draft/2020-12/schema"

#: Keywords a generated schema may use. Everything else is refused.
SUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "$schema", "$id", "title", "description", "default", "examples",
        "type", "enum", "const", "anyOf",
        "properties", "required", "additionalProperties", "minProperties",
        "items", "minItems", "maxItems",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
        "minLength", "maxLength", "pattern",
    }
)

_TYPES = frozenset({"null", "boolean", "integer", "number", "string", "array", "object"})


def check_schema(schema: Any, path: str = "$") -> list[str]:
    """Problems with ``schema`` itself (unknown keywords, malformed values)."""
    if isinstance(schema, bool):
        return []
    if not isinstance(schema, Mapping):
        return [f"{path}: a schema must be an object or a boolean"]
    problems = [
        f"{path}: unsupported keyword {key!r}" for key in schema if key not in SUPPORTED_KEYWORDS
    ]
    problems.extend(_check_type_keyword(schema, path))
    for key in ("properties",):
        if key in schema:
            value = schema[key]
            if not isinstance(value, Mapping):
                problems.append(f"{path}.{key}: must be an object")
            else:
                for name, sub in value.items():
                    problems.extend(check_schema(sub, f"{path}.{key}.{name}"))
    for key in ("items", "additionalProperties"):
        if key in schema:
            problems.extend(check_schema(schema[key], f"{path}.{key}"))
    if "anyOf" in schema:
        options = schema["anyOf"]
        if not isinstance(options, list) or not options:
            problems.append(f"{path}.anyOf: must be a non-empty array")
        else:
            for index, sub in enumerate(options):
                problems.extend(check_schema(sub, f"{path}.anyOf[{index}]"))
    if "required" in schema and not _string_list(schema["required"]):
        problems.append(f"{path}.required: must be an array of strings")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        problems.append(f"{path}.enum: must be a non-empty array")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except (TypeError, re.error):
            problems.append(f"{path}.pattern: not a regular expression")
    return problems


def _check_type_keyword(schema: Mapping[str, Any], path: str) -> list[str]:
    if "type" not in schema:
        return []
    kinds = schema["type"]
    names = kinds if isinstance(kinds, list) else [kinds]
    if not names or any(name not in _TYPES for name in names):
        return [f"{path}.type: unknown type {kinds!r}"]
    return []


def _string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate_instance(schema: Any, instance: Any, path: str = "$") -> list[str]:
    """Every way ``instance`` violates ``schema`` (empty list when it conforms)."""
    if schema is True or schema == {}:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    if "anyOf" in schema:
        if not any(not validate_instance(sub, instance, path) for sub in schema["anyOf"]):
            return [f"{path}: matches none of the allowed forms"]
    if "type" in schema and not _has_type(instance, schema["type"]):
        return [f"{path}: expected {schema['type']}, got {_json_type(instance)}"]
    problems: list[str] = []
    if "const" in schema and instance != schema["const"]:
        problems.append(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and not any(_same(instance, item) for item in schema["enum"]):
        problems.append(f"{path}: must be one of {schema['enum']!r}")
    problems.extend(_number_problems(schema, instance, path))
    problems.extend(_string_problems(schema, instance, path))
    if isinstance(instance, list):
        problems.extend(_array_problems(schema, instance, path))
    if isinstance(instance, Mapping):
        problems.extend(_object_problems(schema, instance, path))
    return problems


def _same(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right or (
        _is_number(left) and _is_number(right) and left == right
    )


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_type(value: Any, kinds: Any) -> bool:
    names = kinds if isinstance(kinds, list) else [kinds]
    actual = _json_type(value)
    for name in names:
        if name == actual:
            return True
        if name == "number" and actual == "integer":
            return True
        if name == "integer" and actual == "number" and float(value).is_integer():
            return True
    return False


def _number_problems(schema: Mapping[str, Any], value: Any, path: str) -> list[str]:
    if not _is_number(value):
        return []
    problems = []
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{path}: must be a finite number")
    bounds = (
        ("minimum", lambda v, b: v >= b, ">="),
        ("maximum", lambda v, b: v <= b, "<="),
        ("exclusiveMinimum", lambda v, b: v > b, ">"),
        ("exclusiveMaximum", lambda v, b: v < b, "<"),
    )
    for key, ok, sign in bounds:
        if key in schema and not ok(value, schema[key]):
            problems.append(f"{path}: must be {sign} {schema[key]}")
    return problems


def _string_problems(schema: Mapping[str, Any], value: Any, path: str) -> list[str]:
    if not isinstance(value, str):
        return []
    problems = []
    if "minLength" in schema and len(value) < schema["minLength"]:
        problems.append(f"{path}: shorter than {schema['minLength']} characters")
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        problems.append(f"{path}: longer than {schema['maxLength']} characters")
    if "pattern" in schema and re.search(schema["pattern"], value) is None:
        problems.append(f"{path}: does not match {schema['pattern']!r}")
    return problems


def _array_problems(schema: Mapping[str, Any], value: list[Any], path: str) -> list[str]:
    problems = []
    if "minItems" in schema and len(value) < schema["minItems"]:
        problems.append(f"{path}: fewer than {schema['minItems']} items")
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        problems.append(f"{path}: more than {schema['maxItems']} items")
    if "items" in schema:
        for index, item in enumerate(value):
            problems.extend(validate_instance(schema["items"], item, f"{path}[{index}]"))
    return problems


def _object_problems(schema: Mapping[str, Any], value: Mapping[str, Any], path: str) -> list[str]:
    problems = [
        f"{path}: missing required property {name!r}"
        for name in schema.get("required", ())
        if name not in value
    ]
    if "minProperties" in schema and len(value) < schema["minProperties"]:
        problems.append(f"{path}: fewer than {schema['minProperties']} properties")
    properties = schema.get("properties", {})
    extra = schema.get("additionalProperties", True)
    for key, item in value.items():
        where = f"{path}.{key}"
        if not isinstance(key, str):
            problems.append(f"{where}: property names must be strings")
        elif key in properties:
            problems.extend(validate_instance(properties[key], item, where))
        elif extra is False:
            problems.append(f"{path}: unexpected property {key!r}")
        elif isinstance(extra, Mapping):
            problems.extend(validate_instance(extra, item, where))
    return problems
