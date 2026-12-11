"""Finding the group and time structure a validation strategy must respect (D-115).

Shuffled folds assume every row is an independent draw. Two common structures
break that assumption, and neither is visible in the target:

* **Groups.** Many rows per person, patient, device or customer. Shuffled
  folds put windows of the same person on both sides, so the score answers
  "new rows of known people", not "new people". A column is a *group
  candidate* when its name says it identifies an entity (``subject``,
  ``patient_id``, ``user``, any ``*_id``), it holds whole numbers or text, and
  its values repeat (between 10 and half the row count distinct values, at
  least two rows each on the median). A name that describes an attribute of
  the entity (``customer_type``, ``patient_status``) is not its identity.
* **Time.** A date column (a datetime dtype, ISO text such as ``2019-03-01`` or
  ``2002-12-31 01:00:00``, or a date split over ``*_year`` / ``*_month``
  columns). If the rows are a sequence, shuffled folds let the model learn from
  the future.

What this does: find those columns from names, dtypes and value counts, with
the facts behind each. What it does not do: decide. The advisor chooses group
folds for a group candidate and *names* a date column without choosing time
folds, because a date does not by itself say the rows are a sequence (a birth
date is not an order).
"""

from __future__ import annotations

import re
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "GroupCandidate",
    "date_like_columns",
    "group_candidates",
    "is_iso_text",
    "parse_iso_text",
]

#: Name tokens that identify an entity whose rows belong together.
_ENTITY_TOKENS = frozenset(
    {
        "subject",
        "patient",
        "user",
        "customer",
        "client",
        "participant",
        "person",
        "member",
        "student",
        "household",
        "session",
        "device",
        "respondent",
        "individual",
        "account",
        "employee",
        "driver",
        "player",
    }
)

#: Name tokens that make the column an attribute *of* an entity, not its
#: identity: ``customer_type``, ``patient_status``, ``user_count``.
_ATTRIBUTE_TOKENS = frozenset(
    {
        "type", "kind", "class", "category", "categories", "status", "state",
        "group", "segment", "level", "tier", "gender", "sex", "age", "count",
        "num", "number", "flag", "is", "has", "score", "rating", "name",
    }
)

#: Fewest distinct values a group key needs. A column with a handful of values
#: is a category, and grouping by it leaves folds that each hold out a whole
#: class of rows, not new entities.
_MIN_GROUPS = 10

#: ISO 8601 date or date-time, ``T`` or space separator, optional zone.
_ISO = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)

#: Values inspected per text column when looking for dates.
_SAMPLE = 1000

#: Share of inspected values that must be ISO dates.
_ISO_SHARE = 0.95


@dataclass(frozen=True, slots=True)
class GroupCandidate:
    """A column whose values look like the identity of a group of rows."""

    column: str
    distinct: int
    median_rows_per_value: float


def _tokens(name: Hashable) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^0-9a-zA-Z]+", text.lower()) if t]


def _names_entity(name: Hashable) -> bool:
    tokens = _tokens(name)
    if any(token in _ATTRIBUTE_TOKENS for token in tokens):
        return False
    for token in tokens:
        if token in _ENTITY_TOKENS or token == "id":
            return True
        if token.endswith("id") and token[:-2] in _ENTITY_TOKENS:
            return True
    return False


def group_candidates(
    frame: pd.DataFrame, exclude: Iterable[Hashable]
) -> tuple[GroupCandidate, ...]:
    """Columns that look like a group key, by name, dtype and repetition."""
    skip = {c for c in exclude if c is not None}
    rows = int(len(frame))
    found: list[GroupCandidate] = []
    for column in frame.columns:
        if column in skip or not _names_entity(column):
            continue
        series = frame[column]
        if bool(series.isna().any()):
            # Group folds refuse a key with gaps, so auto must not choose one
            # (Gate 8, W11); a user can still pass group_column= after filling.
            continue
        dtype = series.dtype
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_datetime64_any_dtype(dtype):
            continue
        if pd.api.types.is_float_dtype(dtype):
            present = series.dropna().to_numpy()
            if present.size == 0 or not bool(np.all(np.floor(present) == present)):
                continue
        counts = series.value_counts(dropna=True)
        distinct = int(len(counts))
        if distinct < _MIN_GROUPS or distinct > rows // 2:
            continue
        median = float(counts.median())
        if median < 2:
            continue
        found.append(GroupCandidate(str(column), distinct, median))
    return tuple(found)


def is_iso_text(series: pd.Series) -> bool:
    """Whether a text column's values are ISO dates (95% of the first 1000)."""
    dtype = series.dtype
    if not (pd.api.types.is_string_dtype(dtype) or dtype == object):
        return False
    present = series.dropna()
    if present.empty:
        return False
    sample = present.head(_SAMPLE)
    if not all(isinstance(v, str) for v in sample):
        return False
    matched = sample.str.strip().str.match(_ISO)
    return float(matched.mean()) >= _ISO_SHARE


def parse_iso_text(series: pd.Series) -> pd.Series:
    """ISO text to datetimes (UTC when any value carries a zone); others become missing."""
    text = series.astype("string").str.strip()
    zoned = bool(text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).fillna(False).any())
    return pd.to_datetime(text.astype(object), format="ISO8601", errors="coerce", utc=zoned)


def date_like_columns(frame: pd.DataFrame, exclude: Iterable[Hashable]) -> tuple[str, ...]:
    """Datetime columns, ISO-text date columns and ``*_year``/``*_month`` splits."""
    skip = {c for c in exclude if c is not None}
    found: list[str] = []
    prefixes: dict[str, set[str]] = {}
    for column in frame.columns:
        if column in skip:
            continue
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series.dtype) or is_iso_text(series):
            found.append(str(column))
            continue
        name = str(column).lower()
        for part in ("year", "month"):
            if name.endswith(part):
                prefixes.setdefault(name[: -len(part)], set()).add(part)
    for prefix, parts in prefixes.items():
        if parts == {"year", "month"}:
            label = prefix.rstrip("_ .-") or "date"
            found.append(f"{label} (split over year/month columns)")
    return tuple(found)
