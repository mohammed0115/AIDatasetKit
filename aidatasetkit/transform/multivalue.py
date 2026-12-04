"""Multi-value text cells: explicit split, explode and frequency analysis (G12-04).

A cell such as ``"Python, SQL, Excel"`` holds several values. This module turns
such a column into one row per value under an explicit, declared policy and
counts how often each value occurs. It never guesses: the delimiter is a
literal string (no regular expressions), non-text cells are refused rather than
coerced, and every exploded value carries the position of the row it came from.

What this is not: tokenisation of free prose, stemming, synonym matching or any
semantic interpretation. ``"ML"`` and ``"Machine Learning"`` remain two values.
The input frame is never modified.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import pandas as pd

from aidatasetkit.core.arguments import is_option, require_instance, require_label
from aidatasetkit.core.exceptions import TransformResourceLimitError, ValidationError

__all__ = [
    "MultiValueLimits",
    "MultiValuePolicy",
    "MultiValueSplit",
    "MultiValueFrequencies",
    "split_multi_value",
    "multi_value_frequencies",
]

_UNICODE_FORMS = frozenset({"none", "NFC", "NFKC", "NFD", "NFKD"})
_NormalForm = Literal["NFC", "NFD", "NFKC", "NFKD"]


@dataclass(frozen=True, slots=True)
class MultiValueLimits:
    """Finite budget checked before and while values are produced."""

    max_rows: int = 1_000_000
    max_values_per_cell: int = 1_000
    max_total_values: int = 5_000_000
    max_cell_length: int = 100_000

    def __post_init__(self) -> None:
        for name in ("max_rows", "max_values_per_cell", "max_total_values", "max_cell_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValidationError(f"MultiValueLimits.{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class MultiValuePolicy:
    """How one cell becomes several values. Every choice is explicit.

    Attributes:
        delimiters: One or more literal separators (not regular expressions).
        strip: Trim surrounding whitespace from each value.
        casefold: Compare and report values case-insensitively (``str.casefold``).
            Scripts without case, such as Arabic, are unaffected.
        unicode_form: Unicode normalization applied to each value, or ``"none"``.
        drop_empty: Discard values that are empty after stripping
            (``"a,,b"`` -> ``a``, ``b``); the number dropped is reported.
        dedupe_within_row: Keep only the first occurrence of a value inside one
            cell; the number removed is reported.
    """

    delimiters: tuple[str, ...] = (",",)
    strip: bool = True
    casefold: bool = False
    unicode_form: str = "NFC"
    drop_empty: bool = True
    dedupe_within_row: bool = True

    def __post_init__(self) -> None:
        delimiters = self.delimiters
        if isinstance(delimiters, str):
            delimiters = (delimiters,)
            object.__setattr__(self, "delimiters", delimiters)
        if (
            not isinstance(delimiters, tuple)
            or not delimiters
            or any(not isinstance(d, str) or d == "" for d in delimiters)
        ):
            raise ValidationError("MultiValuePolicy.delimiters must be non-empty literal strings.")
        if not is_option(self.unicode_form, _UNICODE_FORMS, name="unicode_form"):
            raise ValidationError(
                f"MultiValuePolicy.unicode_form must be one of {sorted(_UNICODE_FORMS)}."
            )
        for name in ("strip", "casefold", "drop_empty", "dedupe_within_row"):
            if type(getattr(self, name)) is not bool:
                raise ValidationError(f"MultiValuePolicy.{name} must be a boolean.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "delimiters": list(self.delimiters),
            "strip": self.strip,
            "casefold": self.casefold,
            "unicode_form": self.unicode_form,
            "drop_empty": self.drop_empty,
            "dedupe_within_row": self.dedupe_within_row,
        }


@dataclass(frozen=True, slots=True)
class MultiValueSplit:
    """One row per value, with provenance back to the source row.

    ``values`` columns: ``source_row`` (positional index in the input frame),
    ``source_index`` (the input frame's index label), optional ``id_column``
    copy, ``position`` (0-based order inside the cell) and ``value``.
    """

    column: str
    policy: MultiValuePolicy
    values: pd.DataFrame
    row_count: int
    missing_rows: int
    rows_without_values: int
    value_count: int
    empty_values_dropped: int
    duplicates_removed: int
    distinct_value_count: int
    limitations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def rows_with_values(self) -> int:
        return self.row_count - self.missing_rows - self.rows_without_values

    def summary(self) -> dict[str, Any]:
        """Aggregate counts only; no source values (privacy-safe)."""
        return {
            "column": self.column,
            "policy": self.policy.to_dict(),
            "row_count": self.row_count,
            "missing_rows": self.missing_rows,
            "rows_without_values": self.rows_without_values,
            "rows_with_values": self.rows_with_values,
            "value_count": self.value_count,
            "empty_values_dropped": self.empty_values_dropped,
            "duplicates_removed": self.duplicates_removed,
            "distinct_value_count": self.distinct_value_count,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class MultiValueFrequencies:
    """How often each value occurs, overall or per group.

    ``table`` columns: optional ``group``, ``value``, ``occurrences`` (number of
    times the value appears), ``rows`` (number of source rows that contain it)
    and ``row_share`` (``rows`` divided by the rows of that group that hold at
    least one value). With ``dedupe_within_row`` on, ``occurrences == rows``.
    Ordering is deterministic: group, then ``rows`` descending, then value.
    """

    split: MultiValueSplit
    group_column: str | None
    table: pd.DataFrame
    denominators: dict[Hashable, int]
    rows_missing_group: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Evidence without the value table (see :meth:`to_records` for rows)."""
        return {
            "operation_id": "multi_value_frequencies",
            "group_column": self.group_column,
            "denominators": {str(key): value for key, value in self.denominators.items()},
            "rows_missing_group": self.rows_missing_group,
            "split": self.split.summary(),
        }

    def to_records(self) -> list[dict[str, Any]]:
        return [
            {
                str(key): (value.item() if hasattr(value, "item") else value)
                for key, value in row.items()
            }
            for row in self.table.to_dict(orient="records")
        ]


def _normalise(value: str, policy: MultiValuePolicy) -> str:
    if policy.unicode_form != "none":
        value = unicodedata.normalize(cast(_NormalForm, policy.unicode_form), value)
    if policy.strip:
        value = value.strip()
    if policy.casefold:
        value = value.casefold()
    return value


def _split_cell(text: str, delimiters: Sequence[str]) -> list[str]:
    parts = [text]
    for delimiter in delimiters:
        parts = [piece for part in parts for piece in part.split(delimiter)]
    return parts


def _cell_pieces(
    cell: Any,
    column: str,
    row_number: int,
    policy: MultiValuePolicy,
    limits: MultiValueLimits,
) -> list[str]:
    """Text is split on the delimiters; a list or tuple is already split.

    List elements must be text; a missing element becomes an empty piece and is
    then handled by ``drop_empty``. Delimiters are not applied inside list
    elements, because a structured list already states its own boundaries.
    """
    if isinstance(cell, str):
        if len(cell) > limits.max_cell_length:
            raise TransformResourceLimitError(
                f"Row {row_number} exceeds the multi-value cell length limit.",
                limit_name="max_cell_length",
                configured_limit=limits.max_cell_length,
                observed_value=len(cell),
            )
        return _split_cell(cell, policy.delimiters)
    if isinstance(cell, (list, tuple)):
        if len(cell) > limits.max_values_per_cell:
            raise TransformResourceLimitError(
                f"Row {row_number} yields more values than allowed.",
                limit_name="max_values_per_cell",
                configured_limit=limits.max_values_per_cell,
                observed_value=len(cell),
            )
        pieces: list[str] = []
        for element in cell:
            if _is_missing(element):
                pieces.append("")
            elif isinstance(element, str):
                if len(element) > limits.max_cell_length:
                    raise TransformResourceLimitError(
                        f"Row {row_number} exceeds the multi-value cell length limit.",
                        limit_name="max_cell_length",
                        configured_limit=limits.max_cell_length,
                        observed_value=len(element),
                    )
                pieces.append(element)
            else:
                raise ValidationError(
                    f"Column {column!r} row {row_number} lists a {type(element).__name__}, "
                    "not text; cast it explicitly before splitting."
                )
        return pieces
    raise ValidationError(
        f"Column {column!r} row {row_number} holds a {type(cell).__name__}, "
        "not text; cast it explicitly before splitting."
    )


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def split_multi_value(
    frame: pd.DataFrame,
    column: str,
    *,
    policy: MultiValuePolicy | None = None,
    id_column: str | None = None,
    limits: MultiValueLimits | None = None,
) -> MultiValueSplit:
    """Explode one multi-value text column into one row per value.

    Missing cells (``None``/``NaN``/``pd.NA``) produce no values and are
    counted in ``missing_rows``. A present cell that yields no value after the
    policy (for example ``""`` or ``" , "``) is counted in
    ``rows_without_values``. A list or tuple of text (as produced by structured
    records) is taken as already split. Other non-text cells are refused with
    :class:`ValidationError` rather than silently converted.

    Raises:
        ValidationError: unknown column, duplicate columns, non-text cells.
        TransformResourceLimitError: a configured limit is exceeded.
    """
    policy = (
        MultiValuePolicy()
        if policy is None
        else require_instance(policy, MultiValuePolicy, name="policy")
    )
    limits = (
        MultiValueLimits()
        if limits is None
        else require_instance(limits, MultiValueLimits, name="limits")
    )
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("split_multi_value requires a pandas DataFrame.")
    if frame.columns.duplicated().any():
        raise ValidationError("split_multi_value requires unique column names.")
    require_label(column, name="column")
    for name in (column, id_column):
        if name is not None and require_label(name, name="column") not in frame.columns:
            raise ValidationError(f"Column {name!r} is not in the frame.")
    rows = len(frame)
    if rows > limits.max_rows:
        raise TransformResourceLimitError(
            f"Frame exceeds the multi-value row limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )

    source_rows: list[int] = []
    source_index: list[Any] = []
    ids: list[Any] = []
    positions: list[int] = []
    values: list[str] = []
    missing = without = empty_dropped = duplicates = 0
    id_values = frame[id_column].tolist() if id_column is not None else None

    for row_number, (label, cell) in enumerate(frame[column].items()):
        if _is_missing(cell):
            missing += 1
            continue
        pieces = _cell_pieces(cell, column, row_number, policy, limits)
        seen: set[str] = set()
        kept: list[str] = []
        for raw in pieces:
            value = _normalise(raw, policy)
            if value == "" and policy.drop_empty:
                empty_dropped += 1
                continue
            if policy.dedupe_within_row:
                if value in seen:
                    duplicates += 1
                    continue
                seen.add(value)
            kept.append(value)
        if len(kept) > limits.max_values_per_cell:
            raise TransformResourceLimitError(
                f"Row {row_number} yields more values than allowed.",
                limit_name="max_values_per_cell",
                configured_limit=limits.max_values_per_cell,
                observed_value=len(kept),
            )
        if not kept:
            without += 1
            continue
        if len(values) + len(kept) > limits.max_total_values:
            raise TransformResourceLimitError(
                "Exploded value count exceeds the configured total.",
                limit_name="max_total_values",
                configured_limit=limits.max_total_values,
                observed_value=len(values) + len(kept),
            )
        for position, value in enumerate(kept):
            source_rows.append(row_number)
            source_index.append(label)
            if id_values is not None:
                ids.append(id_values[row_number])
            positions.append(position)
            values.append(value)

    data: dict[str, Any] = {"source_row": source_rows, "source_index": source_index}
    if id_column is not None:
        data[id_column] = ids
    data["position"] = positions
    data["value"] = values
    exploded = pd.DataFrame(data)
    exploded["source_row"] = exploded["source_row"].astype("int64")
    exploded["position"] = exploded["position"].astype("int64")
    exploded["value"] = exploded["value"].astype(object)

    limitations = [
        "Values are split on literal delimiters only; no semantic matching or synonym merging.",
    ]
    if not policy.casefold:
        limitations.append("Case-sensitive: values differing only in case are distinct.")
    return MultiValueSplit(
        column=column,
        policy=policy,
        values=exploded,
        row_count=rows,
        missing_rows=missing,
        rows_without_values=without,
        value_count=len(values),
        empty_values_dropped=empty_dropped,
        duplicates_removed=duplicates,
        distinct_value_count=len(set(values)),
        limitations=tuple(limitations),
    )


def multi_value_frequencies(
    frame: pd.DataFrame,
    column: str,
    *,
    by: str | None = None,
    policy: MultiValuePolicy | None = None,
    limits: MultiValueLimits | None = None,
    top: int | None = None,
) -> MultiValueFrequencies:
    """Count values of a multi-value column, overall or within groups of ``by``.

    Rows whose ``by`` value is missing form no group: they are excluded from
    grouped counts and their number is reported in ``rows_missing_group``. ``top`` keeps the first ``top`` values per group
    after deterministic ordering.
    """
    if by is not None and require_label(by, name="by") not in frame.columns:
        raise ValidationError(f"Column {by!r} is not in the frame.")
    if by is not None and by == column:
        raise ValidationError("The grouping column must differ from the value column.")
    if top is not None and (type(top) is not int or top < 1):
        raise ValidationError("top must be a positive integer.")
    split = split_multi_value(frame, column, policy=policy, limits=limits)
    exploded = split.values

    groups: list[Any]
    missing_group_rows: set[int] = set()
    if by is None:
        groups = [None] * len(exploded)
        rows_per_group: dict[Hashable, set[int]] = {None: set(exploded["source_row"])}
    else:
        group_values = frame[by].tolist()
        groups = [group_values[row] for row in exploded["source_row"]]
        rows_per_group = {}
        for row, group in zip(exploded["source_row"], groups):
            if _is_missing(group):
                missing_group_rows.add(int(row))
                continue
            rows_per_group.setdefault(group, set()).add(int(row))

    occurrences: Counter[tuple[Any, str]] = Counter()
    containing: dict[tuple[Any, str], set[int]] = {}
    for row, group, value in zip(exploded["source_row"], groups, exploded["value"]):
        if by is not None and _is_missing(group):
            continue
        key = (group, value)
        occurrences[key] += 1
        containing.setdefault(key, set()).add(int(row))

    denominators = {group: len(rows) for group, rows in rows_per_group.items()}
    records = [
        {
            "group": group,
            "value": value,
            "occurrences": count,
            "rows": len(containing[(group, value)]),
            "row_share": len(containing[(group, value)]) / denominators[group],
        }
        for (group, value), count in occurrences.items()
    ]
    records.sort(key=lambda r: (str(r["group"]), -r["rows"], r["value"]))
    if top is not None:
        kept: list[dict[str, Any]] = []
        per_group: Counter[Any] = Counter()
        for record in records:
            if per_group[record["group"]] < top:
                kept.append(record)
                per_group[record["group"]] += 1
        records = kept
    columns = ["group", "value", "occurrences", "rows", "row_share"]
    table = pd.DataFrame(records, columns=columns)
    if by is None:
        table = table.drop(columns="group")
    else:
        table = table.rename(columns={"group": by})
    table = table.reset_index(drop=True)
    return MultiValueFrequencies(
        split=split,
        group_column=by,
        table=table,
        denominators=denominators,
        rows_missing_group=len(missing_group_rows),
    )
