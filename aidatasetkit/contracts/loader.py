"""Load a :class:`SchemaContract` from a JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aidatasetkit.contracts.types import (
    DEFAULT_MAX_EXAMPLE_ROWS,
    ColumnRole,
    ConditionalRequirement,
    ContractColumn,
    ExpectedType,
    ExtraColumnsPolicy,
    SchemaContract,
    WhenClause,
)
from aidatasetkit.core.exceptions import SchemaError, ValidationError

__all__ = ["load_schema_contract", "schema_contract_from_mapping"]


def load_schema_contract(path: str | Path) -> SchemaContract:
    """Read and validate a schema contract JSON file.

    Raises:
        SchemaError: The path is missing, not a file, or not valid JSON.
        ValidationError: The JSON is well-formed but does not describe a contract.
    """
    target = Path(path)
    if not target.exists():
        raise SchemaError(f"Schema contract file not found: {target}")
    if not target.is_file():
        raise SchemaError(f"Schema contract path is not a file: {target}")
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as error:
        raise SchemaError(f"Could not read schema contract file {target}: {error}") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise SchemaError(
            f"Schema contract file {target} is not valid JSON: {error.msg} "
            f"(line {error.lineno}, column {error.colno})."
        ) from error
    if not isinstance(payload, dict):
        raise ValidationError(
            f"Schema contract file {target} must contain a JSON object, "
            f"got {type(payload).__name__}."
        )
    try:
        return schema_contract_from_mapping(payload)
    except (ValidationError, ValueError) as error:
        raise ValidationError(
            f"Schema contract file {target} is invalid: {error}"
        ) from error


def schema_contract_from_mapping(payload: dict[str, Any]) -> SchemaContract:
    """Build a :class:`SchemaContract` from an already-parsed mapping."""
    if not isinstance(payload, dict):
        raise ValidationError(
            f"Schema contract must be a mapping, got {type(payload).__name__}."
        )

    required = _string_list(payload.get("required_columns", []), "required_columns")
    optional = _string_list(payload.get("optional_columns", []), "optional_columns")
    if not required and not optional:
        # Also accept the compact columns list form.
        columns_payload = payload.get("columns")
        if isinstance(columns_payload, list):
            return _from_columns_list(payload, columns_payload)
        raise ValidationError(
            "Schema contract must declare required_columns and/or optional_columns "
            "(or a columns list)."
        )

    overlap = sorted(set(required) & set(optional))
    if overlap:
        raise ValidationError(
            f"Columns cannot be both required and optional: {overlap}."
        )

    types_map = payload.get("types")
    if not isinstance(types_map, dict):
        raise ValidationError("Schema contract field 'types' must be an object.")

    allowed_map = payload.get("allowed_values", {})
    if allowed_map is None:
        allowed_map = {}
    if not isinstance(allowed_map, dict):
        raise ValidationError("Schema contract field 'allowed_values' must be an object.")

    columns: list[ContractColumn] = []
    for name in required:
        columns.append(
            _column(name, ColumnRole.REQUIRED, types_map, allowed_map)
        )
    for name in optional:
        columns.append(
            _column(name, ColumnRole.OPTIONAL, types_map, allowed_map)
        )

    key = _string_list(payload.get("key", []), "key")
    extra = _extra_policy(payload.get("extra_columns", "allow"))
    conditionals = _conditionals(payload.get("conditional_requirements", []))
    max_examples = payload.get("max_example_rows", DEFAULT_MAX_EXAMPLE_ROWS)
    if not isinstance(max_examples, int) or isinstance(max_examples, bool) or max_examples < 1:
        raise ValidationError("max_example_rows must be a positive integer.")

    try:
        return SchemaContract(
            columns=tuple(columns),
            key=tuple(key),
            extra_columns=extra,
            conditional_requirements=tuple(conditionals),
            max_example_rows=max_examples,
        )
    except ValueError as error:
        raise ValidationError(str(error)) from error


def _from_columns_list(
    payload: dict[str, Any], columns_payload: list[Any]
) -> SchemaContract:
    columns: list[ContractColumn] = []
    for index, entry in enumerate(columns_payload):
        if not isinstance(entry, dict):
            raise ValidationError(
                f"columns[{index}] must be an object, got {type(entry).__name__}."
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValidationError(f"columns[{index}].name must be a non-empty string.")
        role_raw = entry.get("role", "required")
        try:
            role = ColumnRole(role_raw)
        except ValueError as error:
            raise ValidationError(
                f"columns[{index}].role must be 'required' or 'optional', got {role_raw!r}."
            ) from error
        type_raw = entry.get("type")
        type_message = (
            f"columns[{index}].type must be one of "
            f"{[item.value for item in ExpectedType]}, got {type_raw!r}."
        )
        if not isinstance(type_raw, str):
            # The same refusal ExpectedType(type_raw) gives for a non-string;
            # checked first so the value reaching ExpectedType is typed str.
            raise ValidationError(type_message)
        try:
            expected = ExpectedType(type_raw)
        except ValueError as error:
            raise ValidationError(type_message) from error
        allowed = entry.get("allowed_values")
        if allowed is not None and not isinstance(allowed, list):
            raise ValidationError(
                f"columns[{index}].allowed_values must be a list when present."
            )
        columns.append(
            ContractColumn(
                name=name,
                role=role,
                expected_type=expected,
                allowed_values=None if allowed is None else tuple(allowed),
            )
        )

    key = _string_list(payload.get("key", []), "key")
    extra = _extra_policy(payload.get("extra_columns", "allow"))
    conditionals = _conditionals(payload.get("conditional_requirements", []))
    max_examples = payload.get("max_example_rows", DEFAULT_MAX_EXAMPLE_ROWS)
    if not isinstance(max_examples, int) or isinstance(max_examples, bool) or max_examples < 1:
        raise ValidationError("max_example_rows must be a positive integer.")
    try:
        return SchemaContract(
            columns=tuple(columns),
            key=tuple(key),
            extra_columns=extra,
            conditional_requirements=tuple(conditionals),
            max_example_rows=max_examples,
        )
    except ValueError as error:
        raise ValidationError(str(error)) from error


def _column(
    name: str,
    role: ColumnRole,
    types_map: dict[str, Any],
    allowed_map: dict[str, Any],
) -> ContractColumn:
    if name not in types_map:
        raise ValidationError(f"Column {name!r} is missing from types.")
    try:
        expected = ExpectedType(types_map[name])
    except ValueError as error:
        raise ValidationError(
            f"types[{name!r}] must be one of {[item.value for item in ExpectedType]}, "
            f"got {types_map[name]!r}."
        ) from error
    allowed = allowed_map.get(name)
    if allowed is not None and not isinstance(allowed, list):
        raise ValidationError(f"allowed_values[{name!r}] must be a list.")
    if expected is ExpectedType.CATEGORY and allowed is None:
        # Closed lists are optional; an open category is still typed.
        pass
    return ContractColumn(
        name=name,
        role=role,
        expected_type=expected,
        allowed_values=None if allowed is None else tuple(allowed),
    )


def _string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationError(f"{field_name} must be a list of strings.")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValidationError(
                f"{field_name}[{index}] must be a non-empty string."
            )
        result.append(item)
    return result


def _extra_policy(value: Any) -> ExtraColumnsPolicy:
    try:
        return ExtraColumnsPolicy(value)
    except ValueError as error:
        raise ValidationError(
            "extra_columns must be one of 'allow', 'report', or 'refuse', "
            f"got {value!r}."
        ) from error


def _conditionals(value: Any) -> list[ConditionalRequirement]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationError("conditional_requirements must be a list.")
    rules: list[ConditionalRequirement] = []
    for index, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise ValidationError(
                f"conditional_requirements[{index}] must be an object."
            )
        column = entry.get("column")
        if not isinstance(column, str) or not column:
            raise ValidationError(
                f"conditional_requirements[{index}].column must be a non-empty string."
            )
        when = entry.get("when")
        if not isinstance(when, dict):
            raise ValidationError(
                f"conditional_requirements[{index}].when must be an object."
            )
        when_column = when.get("column")
        if not isinstance(when_column, str) or not when_column:
            raise ValidationError(
                f"conditional_requirements[{index}].when.column must be a "
                "non-empty string."
            )
        allowed = when.get("in")
        if not isinstance(allowed, list) or not allowed:
            raise ValidationError(
                f"conditional_requirements[{index}].when.in must be a non-empty list."
            )
        rules.append(
            ConditionalRequirement(
                column=column,
                when=WhenClause(column=when_column, allowed_in=tuple(allowed)),
            )
        )
    return rules
