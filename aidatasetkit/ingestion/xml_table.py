"""Safe flat XML table reader (G1-10).

Reads a document whose root holds repeated row elements with either attributes
or scalar child elements. External entities, DTD resolution, and nested object
graphs are refused. Resource limits reuse :class:`IngestionLimits`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    EmptyInputError,
    InvalidIngestionOptionsError,
    MalformedInputError,
    RecordLimitError,
)
from aidatasetkit.ingestion.types import IngestionLimits, LoadOptions

__all__ = ["read_xml_table"]

_MAX_DEPTH = 3


def read_xml_table(
    path: Path,
    options: LoadOptions,
    limits: IngestionLimits,
) -> tuple[list[Mapping[str, Any]], list[str], tuple[str, ...]]:
    """Parse a flat XML table into checked records."""
    if not options.is_default and (
        options.delimiter is not None or options.header is not True
    ):
        raise InvalidIngestionOptionsError(
            "delimiter/header LoadOptions apply to delimited text, not XML."
        )
    try:
        # ElementTree does not resolve external entities by default.
        tree = ET.parse(path)
    except ET.ParseError as error:
        raise MalformedInputError(
            f"{path.name} is not well-formed XML: {error}."
        ) from None

    root = tree.getroot()
    rows: list[Mapping[str, Any]] = []
    names: list[str] = []
    seen: set[str] = set()

    children = list(root)
    if not children:
        raise EmptyInputError(f"{path.name} has no row elements; there is no table.")

    max_records = limits.max_records
    for index, element in enumerate(children):
        if max_records is not None and index >= max_records:
            raise RecordLimitError(
                f"{path.name} exceeds max_records={max_records}."
            )
        record = _row_record(element, path.name)
        for key in record:
            if key not in seen:
                seen.add(key)
                names.append(key)
        rows.append(record)

    if not rows:
        raise EmptyInputError(f"{path.name} has no row elements; there is no table.")
    return rows, names, ()


def _row_record(element: ET.Element, source_name: str) -> dict[str, Any]:
    if len(list(element)) > 0 and any(len(list(child)) > 0 for child in element):
        raise MalformedInputError(
            f"{source_name} contains nested XML deeper than a flat table row."
        )
    record: dict[str, Any] = {}
    for key, value in element.attrib.items():
        record[str(key)] = value
    for child in element:
        if len(list(child)) > 0:
            raise MalformedInputError(
                f"{source_name} row element {element.tag!r} is not flat."
            )
        tag = str(child.tag)
        if tag in record:
            raise MalformedInputError(
                f"{source_name} repeats field {tag!r} in one row."
            )
        record[tag] = None if child.text is None else str(child.text)
    if not record:
        raise MalformedInputError(
            f"{source_name} row element {element.tag!r} has no attributes or fields."
        )
    return record
