"""Nested structured records -> flat records for :func:`load_table` (G12-01, G12-07).

Opportunity and professional-profile records often nest attributes::

    {"id": "J1", "status": "open",
     "experience": {"min_years": 2, "level": "mid"},
     "skills": ["Python", "SQL"]}

:func:`flatten_records` turns each record into a flat mapping
(``experience.min_years``, ``experience.level``) without changing the analytical
grain: one input record is always one output record. Lists of scalars are kept
as one list cell, to be exploded explicitly with
:func:`aidatasetkit.transform.split_multi_value`. Because list cells cannot be
profiled (they are unhashable), ``list_join`` may instead encode each list as
delimited text; that encoding is lossless because an element containing the
delimiter is refused, so splitting on the same delimiter recovers the list. Lists of mappings would need
a second table (a different grain) and are refused, never silently expanded.

The input records are read, never modified. No value is interpreted: text that
looks like a date or a number stays as given until an explicit cast.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.arguments import require_instance, require_iterator
from aidatasetkit.core.exceptions import (
    KeyLimitError,
    MalformedInputError,
    RecordLimitError,
    ValidationError,
)

__all__ = ["FlattenLimits", "FlattenedRecords", "flatten_records"]

_SCALARS = (str, int, float, bool, type(None))


@dataclass(frozen=True, slots=True)
class FlattenLimits:
    """Bounds on nesting and size, checked while flattening."""

    max_records: int = 1_000_000
    max_depth: int = 5
    max_keys_per_record: int = 1_000
    max_list_length: int = 1_000

    def __post_init__(self) -> None:
        for name in ("max_records", "max_depth", "max_keys_per_record", "max_list_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValidationError(f"FlattenLimits.{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class FlattenedRecords:
    """Flat records plus a description of what flattening did."""

    records: tuple[dict[str, Any], ...]
    columns: tuple[str, ...]
    nested_columns: tuple[str, ...]
    list_columns: tuple[str, ...]

    def summary(self) -> dict[str, Any]:
        """Shape only; no record values."""
        return {
            "record_count": len(self.records),
            "columns": list(self.columns),
            "nested_columns": list(self.nested_columns),
            "list_columns": list(self.list_columns),
        }


def flatten_records(
    records: Iterable[Mapping[str, Any]],
    *,
    separator: str = ".",
    list_join: str | None = None,
    limits: FlattenLimits | None = None,
) -> FlattenedRecords:
    """Flatten nested mappings inside each record into dotted column names.

    Raises:
        MalformedInputError: a record is not a mapping, a key is not text or
            contains ``separator``, two paths collide, a list holds a mapping or
            list, or a value is not a plain scalar.
        RecordLimitError / KeyLimitError: a configured limit is exceeded.
    """
    if not isinstance(separator, str) or separator == "":
        raise MalformedInputError("separator must be a non-empty string.")
    if list_join is not None and (not isinstance(list_join, str) or list_join == ""):
        raise MalformedInputError("list_join must be a non-empty string or None.")
    limits = (
        FlattenLimits()
        if limits is None
        else require_instance(limits, FlattenLimits, name="limits")
    )
    out: list[dict[str, Any]] = []
    columns: dict[str, None] = {}
    nested: dict[str, None] = {}
    lists: dict[str, None] = {}
    for position, record in enumerate(require_iterator(records, name="records")):
        if position >= limits.max_records:
            raise RecordLimitError(
                f"Records exceed the record limit ({limits.max_records}).",
                limit_name="max_records",
                configured_limit=limits.max_records,
                observed_value=position + 1,
                input_kind="records",
            )
        if not isinstance(record, Mapping):
            raise MalformedInputError(
                f"Record {position} is a {type(record).__name__}, not a mapping."
            )
        flat: dict[str, Any] = {}
        _walk(record, (), flat, nested, lists, position, separator, list_join, limits)
        for key in flat:
            columns.setdefault(key, None)
        out.append(flat)
    return FlattenedRecords(
        records=tuple(out),
        columns=tuple(columns),
        nested_columns=tuple(nested),
        list_columns=tuple(lists),
    )


def _walk(
    mapping: Mapping[str, Any],
    prefix: tuple[str, ...],
    flat: dict[str, Any],
    nested: dict[str, None],
    lists: dict[str, None],
    position: int,
    separator: str,
    list_join: str | None,
    limits: FlattenLimits,
) -> None:
    if len(prefix) >= limits.max_depth:
        raise MalformedInputError(
            f"Record {position} nests deeper than max_depth={limits.max_depth}."
        )
    for key, value in mapping.items():
        if not isinstance(key, str) or key == "":
            raise MalformedInputError(f"Record {position} has a non-text or empty key.")
        if separator in key:
            raise MalformedInputError(
                f"Record {position} key {key!r} contains the separator {separator!r}; "
                "choose another separator."
            )
        path = (*prefix, key)
        name = separator.join(path)
        if isinstance(value, Mapping):
            nested.setdefault(name, None)
            _walk(value, path, flat, nested, lists, position, separator, list_join, limits)
            continue
        if name in flat:
            raise MalformedInputError(f"Record {position} produces column {name!r} twice.")
        if len(flat) >= limits.max_keys_per_record:
            raise KeyLimitError(
                f"Record {position} exceeds the flattened key limit.",
                limit_name="max_keys_per_record",
                configured_limit=limits.max_keys_per_record,
                observed_value=len(flat) + 1,
                input_kind="records",
            )
        if isinstance(value, (list, tuple)):
            if len(value) > limits.max_list_length:
                raise KeyLimitError(
                    f"Record {position} list {name!r} exceeds max_list_length.",
                    limit_name="max_list_length",
                    configured_limit=limits.max_list_length,
                    observed_value=len(value),
                    input_kind="records",
                )
            for element in value:
                if not isinstance(element, _SCALARS):
                    raise MalformedInputError(
                        f"Record {position} list {name!r} holds a {type(element).__name__}; "
                        "nested records change the table grain and must be loaded as "
                        "their own table."
                    )
            lists.setdefault(name, None)
            flat[name] = list(value) if list_join is None else _join(
                value, list_join, name, position
            )
            continue
        if not isinstance(value, _SCALARS) and not _is_temporal(value):
            raise MalformedInputError(
                f"Record {position} field {name!r} holds an unsupported "
                f"{type(value).__name__} value."
            )
        flat[name] = value


def _join(values: Any, delimiter: str, name: str, position: int) -> str:
    """Encode a list of text as one cell; refuse anything that would be lossy.

    An empty list becomes ``""`` (present, no values), distinct from a missing
    field, which stays missing. A list holding one empty string cannot be told
    apart from an empty list after joining, so it is refused.
    """
    if len(values) == 1 and values[0] == "":
        raise MalformedInputError(
            f"Record {position} list {name!r} holds only an empty string; "
            "list_join cannot encode it losslessly."
        )
    parts: list[str] = []
    for element in values:
        if not isinstance(element, str):
            raise MalformedInputError(
                f"Record {position} list {name!r} holds a {type(element).__name__}; "
                "list_join encodes text lists only."
            )
        if delimiter in element:
            raise MalformedInputError(
                f"Record {position} list {name!r} has an element containing the "
                f"list_join delimiter {delimiter!r}; joining would be lossy."
            )
        parts.append(element)
    return delimiter.join(parts)


def _is_temporal(value: Any) -> bool:
    import datetime as _dt

    return isinstance(value, (_dt.date, _dt.datetime, _dt.time))
