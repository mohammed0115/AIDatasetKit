"""What a cell's text means on load: missing values, codes, column names (R6-fix).

One policy, shared by :func:`~aidatasetkit.ingestion.load_table` and the
chunked profiler, so the two read a delimited file into the same table:

* **Missing values (NEW-R6-001).** Only an *empty* cell is missing. Text such
  as ``NA``, ``None``, ``null``, ``N/A`` or ``NaN`` stays text -- ``NA`` is
  Namibia's ISO code, ``None`` a real answer -- exactly as the JSON, XML,
  ``.xlsx`` and ``.xls`` readers keep a string they are given. When a text
  column holds such a common marker, a load warning names the column, the
  markers and their count, and says how to read them as missing:
  ``LoadOptions(na_values=("NA",))``.
* **Codes (NEW-R6-007).** A column pandas would read as numbers is kept as text
  when its digit strings carry leading zeros (``01``, ``00123``) or, in a
  column that would be float64, when an integer has more significant digits
  (16+) than float64 holds exactly. Reading either as a number loses the text
  and can merge distinct codes (``00123``, ``0123`` and ``123`` -> 123). A
  warning names the column. Every other numeric column is read exactly as
  before. ``LoadOptions(text_columns=(...))`` forces text for named columns.
* **Column names (NEW-R6-002/003).** A blank header cell, in any reader, is
  named ``column_<position>`` (1-based) and a warning lists them; a header-less
  file (``header=False``) names every column that way. A positional name that
  collides with a real header is refused as a duplicate.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from aidatasetkit.core.digits import PHONE_LIKE
from aidatasetkit.core.exceptions import DuplicateHeadersError, InvalidIngestionOptionsError
from aidatasetkit.ingestion.types import LoadOptions

__all__ = [
    "COMMON_MISSING_MARKERS",
    "blank_header_note",
    "check_blank_collisions",
    "check_text_columns",
    "csv_value_kwargs",
    "is_code_token",
    "missing_marker_notes",
    "positional_name",
    "protect_codes",
    "resolve_header",
]

#: The strings pandas reads as missing by default. They are *not* missing here
#: (only empty cells are); they are the markers the load warning looks for.
COMMON_MISSING_MARKERS = frozenset(
    {
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)

#: A digit string with a leading zero: ``01``, ``00123``, ``-007``, ``01.5``.
_LEADING_ZERO = re.compile(r"\s*[+-]?0\d")
#: An integer with 16+ significant digits (float64 holds 15 exactly).
_LONG_INTEGER = re.compile(r"\s*[+-]?0*[1-9]\d{15,}\s*")
#: Byte gate for ``_LONG_INTEGER``: a whole run of 16+ digits, not the mantissa
#: of a decimal such as ``0.6369616873214543`` (NEW-R7-002: that matched every
#: full-precision float file and forced a text re-read of every numeric column).
_LONG_DIGITS_BYTES = re.compile(rb"(?<![0-9.])0*[1-9][0-9]{15,}(?![0-9.eE])")

_LIST_CAP = 10


def positional_name(position: int) -> str:
    """The name of the column at 1-based ``position`` when the file names none."""
    return f"column_{position}"


def _listed(items: Sequence[object]) -> str:
    shown = ", ".join(str(item) for item in items[:_LIST_CAP])
    return shown + (f" and {len(items) - _LIST_CAP} more" if len(items) > _LIST_CAP else "")


def resolve_header(cells: Sequence[Any]) -> tuple[list[str], list[int]]:
    """Header cells -> names, and the 1-based positions of the blank ones.

    A cell that is ``None`` or the empty string is blank and is named
    :func:`positional_name`. Anything else is its ``str``.
    """
    names: list[str] = []
    blanks: list[int] = []
    for position, cell in enumerate(cells, start=1):
        if cell is None or (isinstance(cell, str) and cell == ""):
            blanks.append(position)
            names.append(positional_name(position))
        else:
            names.append(str(cell))
    return names, blanks


def check_blank_collisions(file_name: str, names: Sequence[str], blanks: Sequence[int]) -> None:
    """Refuse a blank header whose positional name another header already uses."""
    blank_positions = set(blanks)
    for position in blanks:
        name = positional_name(position)
        others = [
            index
            for index, other in enumerate(names, start=1)
            if other == name and index not in blank_positions
        ]
        if others:
            raise DuplicateHeadersError(
                f"{file_name}: header cell {position} is blank, and the name it would "
                f"get, {name!r}, is already the header of column {others[0]}. Give the "
                "blank column a name first."
            )


def blank_header_note(blanks: Sequence[int]) -> tuple[str, ...]:
    if not blanks:
        return ()
    return (
        f"{len(blanks)} header cell(s) are blank (position(s) {_listed(list(blanks))}); "
        "each such column is named column_<position> (1-based), e.g. "
        f"{positional_name(blanks[0])!r}.",
    )


def csv_value_kwargs(options: LoadOptions) -> dict[str, Any]:
    """``pandas.read_csv`` arguments for the missing-value policy."""
    return {"keep_default_na": False, "na_values": ["", *options.na_values]}


def check_text_columns(file_name: str, options: LoadOptions, names: Sequence[str]) -> None:
    """Every ``text_columns`` name must be a column of the file."""
    unknown = [name for name in options.text_columns if name not in names]
    if unknown:
        raise InvalidIngestionOptionsError(
            f"text_columns names column(s) {_listed(unknown)} that {file_name} does "
            "not have. With header=False the columns are named column_1 .. column_n."
        )


def is_code_token(token: str, *, float_column: bool) -> bool:
    """Whether reading ``token`` as a number would lose text a code depends on."""
    if _LEADING_ZERO.match(token) is not None or PHONE_LIKE.fullmatch(token) is not None:
        return True
    return float_column and _LONG_INTEGER.fullmatch(token) is not None


def _count_code_tokens(tokens: list[Any], *, float_column: bool) -> int:
    """How many ``tokens`` :func:`is_code_token` flags (NEW-R7-002).

    Same test, token for token; the column is taken as one Python list (not
    iterated element by element through the Arrow array) and the two patterns
    are bound once, because this runs over every cell of a numeric column.
    """
    leading = _LEADING_ZERO.match
    long_integer = _LONG_INTEGER.fullmatch
    phone = PHONE_LIKE.fullmatch
    count = 0
    for token in tokens:
        text = token if type(token) is str else str(token)
        if (
            leading(text) is not None
            or phone(text) is not None
            or (float_column and long_integer(text) is not None)
        ):
            count += 1
    return count


def _may_hold_codes(data: bytes, delimiter: str) -> bool:
    """A cheap byte scan: can any field start with a leading zero or a ``+`` and
    8+ digits (a phone number, ADK-7), or hold 16+ digits?"""
    starts = re.escape(delimiter.encode("ascii"))
    leading = re.compile(
        rb'(?:^|[\r\n"' + starts + rb'])[ \t]*(?:[+-]?0[0-9]|\+[0-9]{8})', re.MULTILINE
    )
    return leading.search(data) is not None or _LONG_DIGITS_BYTES.search(data) is not None


def _is_number_column(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype)


def protect_codes(
    frame: pd.DataFrame,
    data: bytes,
    delimiter: str,
    read_text: Callable[[list[int]], pd.DataFrame],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Keep numeric-looking code columns as text; say which (NEW-R6-007).

    ``read_text(positions)`` re-reads those columns of the same bytes as text
    under the same missing-value policy. It is only called when a byte scan
    finds a field that could be a code, so an ordinary numeric file is parsed
    once, as before.
    """
    positions = [i for i, label in enumerate(frame.columns) if _is_number_column(frame[label])]
    if not positions or not _may_hold_codes(data, delimiter):
        return frame, ()
    text = read_text(positions)
    notes: list[str] = []
    replaced: dict[Any, pd.Series] = {}
    for label in text.columns:
        float_column = pd.api.types.is_float_dtype(frame[label].dtype)
        codes = _count_code_tokens(text[label].dropna().tolist(), float_column=float_column)
        if codes:
            replaced[label] = text[label]
            phones = sum(
                1 for token in text[label].dropna().tolist() if PHONE_LIKE.fullmatch(str(token))
            )
            notes.append(
                f"Column {label!r} was kept as text: {codes} of its values are digit "
                "strings with leading zeros or integers longer than a number holds "
                "exactly (codes such as account or region numbers), which reading it "
                "as numbers would change. Cast it after loading if it is a quantity."
                if not phones
                else f"Column {label!r} was kept as text: {phones} of its values look "
                "like phone numbers (a '+' and 8 to 15 digits), and "
                f"{codes} value(s) in all would change if read as numbers (the '+' "
                "or leading zeros would be lost). Cast it after loading if it is a "
                "quantity."
            )
    if not replaced:
        return frame, ()
    result = frame.copy()
    for label, series in replaced.items():
        result[label] = series
    return result, tuple(notes)


def missing_marker_notes(frame: pd.DataFrame, options: LoadOptions) -> tuple[str, ...]:
    """Name text columns holding common missing-value markers kept as text (NEW-R6-001)."""
    markers = COMMON_MISSING_MARKERS.difference(options.na_values)
    notes: list[str] = []
    for label in frame.columns:
        series = frame[label]
        if _is_number_column(series) or pd.api.types.is_bool_dtype(series.dtype):
            continue
        hits = series[series.isin(markers)]
        if hits.empty:
            continue
        found = sorted({str(value) for value in hits})
        notes.append(
            f"Column {label!r}: {len(hits)} cell(s) hold the text {_listed(found)}, which "
            "some tools read as a missing value. Only empty cells are missing here, so "
            "it was kept as text; pass LoadOptions(na_values=(...)) to read it as missing."
        )
    return tuple(notes)
