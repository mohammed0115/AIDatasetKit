"""Argument checks shared by the trends modules (R4-C, ARCH-005).

``rolling``, ``forecast``, ``compare``, ``signals`` and ``aggregate`` each
carried a byte-identical private copy of these two helpers. They now import
this single implementation; the exception types and messages are unchanged.

Two look-alike helpers elsewhere are deliberately *not* merged here, because
their behaviour differs and callers or tests may rely on the difference:

* ``segmentation.api._require_frame`` raises the same ``ValidationError`` but
  with the message ``"A pandas DataFrame is required."`` (no type name).
* ``transform.types._unique_names`` reports the offending position
  (``field[index] must be a non-empty string``), checks emptiness before the
  entries, and words its duplicate refusal as ``must contain unique names``.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from aidatasetkit.core.exceptions import ValidationError

__all__ = ["require_frame", "unique_names"]


def require_frame(frame: pd.DataFrame) -> None:
    """Refuse anything that is not a :class:`pandas.DataFrame`."""
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )


def unique_names(
    names: Sequence[str],
    *,
    field: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    """Return ``names`` as a tuple of unique, non-empty strings, or refuse.

    A ``str`` or ``bytes`` is refused as a sequence (it would be read as its
    characters), as is anything that is not a :class:`~collections.abc.Sequence`.
    Entries are checked in order, so the first offending entry is reported, and
    emptiness is checked last.
    """
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{field} entries must be non-empty strings.")
        if name in seen:
            raise ValidationError(f"Duplicate {field} entry {name!r}.")
        seen.add(name)
        cleaned.append(name)
    if not cleaned and not allow_empty:
        raise ValidationError(f"{field} must not be empty.")
    return tuple(cleaned)
