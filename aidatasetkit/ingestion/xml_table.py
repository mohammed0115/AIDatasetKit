"""Safe flat XML table reader (G1-10).

Reads a document whose root holds repeated row elements with either attributes
or scalar child elements. External entities, DTD resolution, and nested object
graphs are refused. Resource limits reuse :class:`IngestionLimits`; the
document is streamed, so ``max_records`` stops the parse at the first row past
the limit instead of after the whole tree is built (SEC-004).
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
from aidatasetkit.ingestion.types import IngestionLimits, LoadOptions, SourceKind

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
    rows: list[Mapping[str, Any]] = []
    names: list[str] = []
    seen: set[str] = set()
    max_records = limits.max_records
    depth = 0
    root: ET.Element | None = None
    try:
        # ElementTree does not resolve external entities, and the expat it uses
        # refuses entity-expansion bombs; iterparse keeps both. Streaming lets the
        # record limit stop the parse at the first row past it, and each row is
        # released once read.
        for event, element in ET.iterparse(path, events=("start", "end")):
            if event == "start":
                depth += 1
                if depth == 1:
                    root = element
                elif depth == 2 and max_records is not None and len(rows) >= max_records:
                    raise RecordLimitError(
                        f"{path.name} exceeds the record limit ({len(rows) + 1} > {max_records}).",
                        limit_name="max_records",
                        configured_limit=max_records,
                        observed_value=len(rows) + 1,
                        input_kind=SourceKind.FILE.value,
                    )
                elif depth > _MAX_DEPTH:
                    raise MalformedInputError(
                        f"{path.name} contains nested XML deeper than a flat table row."
                    )
                continue
            depth -= 1
            if depth == 1:
                record = _row_record(element, path.name)
                for key in record:
                    if key not in seen:
                        seen.add(key)
                        names.append(key)
                rows.append(record)
                if root is not None:
                    root.remove(element)
    except ET.ParseError as error:
        raise MalformedInputError(
            f"{path.name} is not well-formed XML: {error}."
        ) from None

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
