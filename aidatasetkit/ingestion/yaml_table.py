"""Restricted YAML table reader without PyYAML (G1-11).

Supports only a flat list of mappings with scalar values::

    - name: alice
      age: 34
    - name: bob
      age: 29

Anchors, tags, merge keys, nested maps/lists, and flow collections are refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    EmptyInputError,
    EncodingError,
    InvalidIngestionOptionsError,
    MalformedInputError,
    RecordLimitError,
)
from aidatasetkit.ingestion.text_values import is_code_token
from aidatasetkit.ingestion.types import IngestionLimits, LoadOptions, SourceKind

__all__ = ["read_yaml_table"]


def read_yaml_table(
    path: Path,
    options: LoadOptions,
    limits: IngestionLimits,
) -> tuple[list[Mapping[str, Any]], list[str], str, tuple[str, ...]]:
    """Parse a restricted YAML table into checked records."""
    if options.delimiter is not None:
        raise InvalidIngestionOptionsError(
            "delimiter LoadOptions apply to delimited text, not YAML."
        )
    try:
        text = path.read_text(encoding=options.encoding)
    except UnicodeDecodeError as error:
        raise EncodingError(
            f"{path.name} could not be decoded as {options.encoding}: {error}."
        ) from None

    records, names = _parse_restricted_yaml(text, path.name, limits)
    if not records:
        raise EmptyInputError(f"{path.name} has no records; there is no table to load.")
    return records, names, options.encoding, ()


def _parse_restricted_yaml(
    text: str, source_name: str, limits: IngestionLimits
) -> tuple[list[Mapping[str, Any]], list[str]]:
    lines = text.splitlines()
    records: list[Mapping[str, Any]] = []
    names: list[str] = []
    seen: set[str] = set()
    current: dict[str, Any] | None = None

    for lineno, raw in enumerate(lines, start=1):
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        stripped = line.strip()
        if stripped in {"---", "..."}:
            continue
        if any(token in stripped for token in ("&", "*", "!", "<<", "[", "{", "]", "}")):
            raise MalformedInputError(
                f"{source_name}:{lineno} uses unsupported YAML constructs. "
                "Only a flat list of scalar mappings is accepted."
            )
        if stripped.startswith("- "):
            # This item is record number len(records) + 2 when one is still open
            # (``current``), else len(records) + 1. Counting only the closed ones
            # let one record past the limit through (TD-MYPY-003).
            starting = len(records) + (2 if current is not None else 1)
            if limits.max_records is not None and starting > limits.max_records:
                raise RecordLimitError(
                    f"{source_name} exceeds the record limit ({starting} > {limits.max_records}).",
                    limit_name="max_records",
                    configured_limit=limits.max_records,
                    observed_value=starting,
                    input_kind=SourceKind.FILE.value,
                )
            if current is not None:
                records.append(current)
            current = {}
            body = stripped[2:].strip()
            if body:
                key, value = _split_pair(body, source_name, lineno)
                current[key] = value
                if key not in seen:
                    seen.add(key)
                    names.append(key)
            continue
        if current is None:
            raise MalformedInputError(
                f"{source_name}:{lineno} expected a list item starting with '- '."
            )
        if not line.startswith("  "):
            raise MalformedInputError(
                f"{source_name}:{lineno} mapping fields must be indented under '- '."
            )
        key, value = _split_pair(stripped, source_name, lineno)
        if key in current:
            raise MalformedInputError(
                f"{source_name}:{lineno} repeats field {key!r} in one record."
            )
        current[key] = value
        if key not in seen:
            seen.add(key)
            names.append(key)

    if current is not None:
        records.append(current)
    return records, names


def _split_pair(body: str, source_name: str, lineno: int) -> tuple[str, Any]:
    if ":" not in body:
        raise MalformedInputError(
            f"{source_name}:{lineno} expected 'key: value' in a YAML mapping."
        )
    key, raw_value = body.split(":", 1)
    key = key.strip()
    if not key:
        raise MalformedInputError(f"{source_name}:{lineno} has an empty key.")
    value = raw_value.strip()
    if value == "" or value.lower() in {"null", "~"}:
        return key, None
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        return key, value[1:-1]
    if is_code_token(value, float_column=False):
        # 00123, 0123 and 123 are three codes; as numbers they would be one (NEW-R6-007).
        return key, value
    lowered = value.lower()
    if lowered == "true":
        return key, True
    if lowered == "false":
        return key, False
    try:
        if "." in value:
            return key, float(value)
        return key, int(value)
    except ValueError:
        return key, value
