"""Reading delimited text: detect the delimiter, prove the structure, then parse.

A delimited file is read in three steps, and each one can only refuse, never
repair:

1. **Detect** (unless the caller named a delimiter or the format fixes it). The
   first :data:`SAMPLE_CHARS` characters are parsed with :mod:`csv` once per
   supported delimiter, in strict mode, so quoting is honoured -- a ``;`` inside
   ``"a;b"`` is a value, not a separator. A delimiter qualifies when every
   non-blank record of the sample splits into the same number of fields, and
   that number is at least two. Exactly one qualifier is used. More than one is
   :class:`AmbiguousDelimiterError`: a guess would have a real chance of the
   wrong columns. None, with every record a single field under every delimiter,
   is a single-column table and says so in the warnings. None otherwise is
   :class:`MalformedInputError`.
2. **Validate** the whole file in one streaming pass with :mod:`csv` under the
   chosen delimiter: constant memory, every record counted, every field count
   checked against the first record's. This is the only way to see a *short*
   row -- pandas fills its missing trailing fields with NaN without a word.
   Duplicate header names are caught here, before pandas renames them.
3. **Parse** once with :func:`pandas.read_csv` under the same delimiter and
   encoding, then check that pandas found exactly the number of data rows the
   validation pass counted. Two parsers disagreeing is refused, not resolved.

The cost is two full passes over the content (the :mod:`csv` validation and the
pandas parse) plus a bounded sample. :func:`~aidatasetkit.ingestion.load_table`
passes the file's bytes, read once and bounded by ``max_source_bytes``, as
``data``: every pass then reads that one snapshot, so the bytes validated are
the bytes parsed (RV-005), and the snapshot is the only copy held. Nothing here
streams the table itself -- the frame is loaded whole.

Blank lines -- lines with no characters at all -- are ignored, as pandas
ignores them. A line of spaces is a record, and in a table of two or more
columns it has the wrong number of fields and is refused.
"""

from __future__ import annotations

import csv
import io
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from aidatasetkit.core.exceptions import (
    AmbiguousDelimiterError,
    CellLimitError,
    ColumnLimitError,
    DuplicateHeadersError,
    EmptyInputError,
    EncodingError,
    FieldLengthLimitError,
    MalformedInputError,
    RowLimitError,
)
from aidatasetkit.ingestion.types import (
    DelimiterSource,
    IngestionLimits,
    LoadOptions,
    SUPPORTED_DELIMITERS,
    TableFormat,
    _SUPPORTED_ENCODINGS_TEXT,
    _cells_exceed,
)

from aidatasetkit.ingestion.text_values import (
    blank_header_note,
    check_blank_collisions,
    positional_name,
    resolve_header,
)

__all__ = ["SAMPLE_CHARS", "DelimitedPlan", "plan_delimited"]

#: Characters read for detection. Large enough for hundreds of ordinary records,
#: small enough to cost nothing next to the full parse.
SAMPLE_CHARS = 64 * 1024

#: Bytes inspected for the byte-order mark and for binary content.
_PROBE_BYTES = 64 * 1024

_UTF8_BOM = b"\xef\xbb\xbf"

_NAMES = {",": "','", ";": "';'", "\t": "tab", "|": "'|'"}


@dataclass(frozen=True, slots=True)
class DelimitedPlan:
    """Everything the parse needs, established before pandas is called."""

    encoding: str
    delimiter: str
    delimiter_source: DelimiterSource
    single_column: bool
    data_rows: int
    columns: int
    warnings: tuple[str, ...]
    #: The column names the table gets: the header (a blank cell named
    #: ``column_<position>``), or ``column_1`` .. ``column_n`` with ``header=False``.
    names: tuple[str, ...] = ()
    #: 1-based positions of blank header cells (R6-fix, NEW-R6-002).
    blank_headers: tuple[int, ...] = ()

    #: Whether the first record named the columns.
    header: bool = True

    @property
    def needs_names(self) -> bool:
        """Whether pandas must be given :attr:`names` instead of reading the header."""
        return bool(self.blank_headers) or not self.header


def plan_delimited(
    path: Path,
    fmt: TableFormat,
    options: LoadOptions,
    limits: IngestionLimits | None = None,
    *,
    data: bytes | None = None,
) -> DelimitedPlan:
    """Detect and validate; return the plan the parse will follow.

    ``data``, when given, is the file's content already read once by the caller
    (a bounded snapshot); every read then comes from it and ``path`` is used
    only to name the file in messages. The caller parses the same ``data``, so
    the bytes validated are provably the bytes parsed (RV-005).

    Raises:
        EmptyInputError, EncodingError, MalformedInputError,
        AmbiguousDelimiterError, DuplicateHeadersError.
    """
    limits = limits if limits is not None else IngestionLimits()
    if data is not None:
        probe = data[:_PROBE_BYTES]
    else:
        with open(path, "rb") as handle:
            probe = handle.read(_PROBE_BYTES)
    if not probe:
        raise EmptyInputError(f"{path.name} is empty (0 bytes); there is no table to read.")
    if b"\x00" in probe:
        raise MalformedInputError(
            f"{path.name} contains NUL bytes, so it is binary content or text in an "
            f"unsupported encoding such as UTF-16, not a {fmt.value.upper()} file. "
            f"Supported encodings are {_SUPPORTED_ENCODINGS_TEXT}."
        )

    encoding = options.encoding
    notes: list[str] = []
    if encoding == "utf-8" and probe.startswith(_UTF8_BOM):
        encoding = "utf-8-sig"
        notes.append("A UTF-8 byte-order mark was found, so the file was read as utf-8-sig.")

    # max_field_length is enforced by _validate itself, record by record, so the
    # process-global csv.field_size_limit never carries this call's limit. The
    # global only decides whether csv can hold a long field at all: the first
    # attempt leaves it untouched, and only a field longer than the global
    # (131072 characters by default) repeats the work with it raised.
    try:
        plan = _detect_and_validate(
            path, fmt, options, limits, encoding, raised=False, data=data
        )
    except _GlobalFieldLimitTooLow:
        with _unbounded_field_size_limit():
            plan = _detect_and_validate(
                path, fmt, options, limits, encoding, raised=True, data=data
            )
    delimiter, source, single, rows, columns, names, blanks = plan
    notes.extend(blank_header_note(blanks))
    if single:
        notes.append(
            "No supported delimiter (',', ';', tab, '|') separates the records, so "
            "the file was read as a single column."
        )
    return DelimitedPlan(
        encoding=encoding,
        delimiter=delimiter,
        delimiter_source=source,
        single_column=single,
        data_rows=rows,
        columns=columns,
        warnings=tuple(notes),
        names=names,
        blank_headers=blanks,
        header=options.header,
    )


def _detect_and_validate(
    path: Path,
    fmt: TableFormat,
    options: LoadOptions,
    limits: IngestionLimits,
    encoding: str,
    *,
    raised: bool,
    data: bytes | None = None,
) -> tuple[str, DelimiterSource, bool, int, int, tuple[str, ...], tuple[int, ...]]:
    """Detection on the sample, then the validating pass. Pure: safe to repeat."""
    sample, complete = _read_sample(path, encoding, data)
    if not sample.strip() and complete:
        raise EmptyInputError(f"{path.name} contains only whitespace; there is no table to read.")
    delimiter, source, single = _choose(path, sample, complete, fmt, options, raised=raised)
    rows, columns, names, blanks = _validate(
        path, encoding, delimiter, options.header, limits, raised=raised, data=data
    )
    return delimiter, source, single, rows, columns, names, blanks


#: The largest field cap :func:`csv.field_size_limit` accepts on every platform.
#: It takes a C ``long``, which is 32 bits on Windows, so ``sys.maxsize`` overflows there.
_UNBOUNDED_FIELD_CHARS = 2**31 - 1

#: Serializes every change this module makes to the process-global csv limit, so
#: two loads can never interleave a save and a restore and leak a value (SEC-006).
_GLOBAL_FIELD_LIMIT_LOCK = threading.Lock()


class _GlobalFieldLimitTooLow(Exception):
    """csv refused a field longer than the process-global limit; retry with it raised."""


@contextmanager
def _unbounded_field_size_limit():
    """Raise the process-global csv limit for one pass, then restore the value found.

    Residual, documented: while the lock is held, other code in this process
    that uses :mod:`csv` sees the raised limit, and a change another library
    makes to the global during that window is overwritten by the restore.
    """
    with _GLOBAL_FIELD_LIMIT_LOCK:
        previous = csv.field_size_limit()
        csv.field_size_limit(_UNBOUNDED_FIELD_CHARS)
        try:
            yield
        finally:
            csv.field_size_limit(previous)


def _is_field_limit(error: csv.Error) -> bool:
    return "field larger than field limit" in str(error)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def _open_text(path: Path, encoding: str, data: bytes | None) -> IO[str]:
    """A strict text reader over the snapshot ``data`` if given, else over ``path``.

    ``io.BytesIO`` over an existing ``bytes`` object shares its buffer, so reading
    the snapshot adds no second copy of the file.
    """
    if data is None:
        return open(path, encoding=encoding, newline="", errors="strict")
    return io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline="", errors="strict")


def _read_sample(path: Path, encoding: str, data: bytes | None = None) -> tuple[str, bool]:
    """The first :data:`SAMPLE_CHARS` characters, and whether that is the whole file."""
    try:
        with _open_text(path, encoding, data) as handle:
            sample = handle.read(SAMPLE_CHARS)
            complete = handle.read(1) == ""
    except UnicodeDecodeError as error:
        raise _encoding_error(path, encoding, error) from None
    return sample, complete


@dataclass(frozen=True, slots=True)
class _Shape:
    widths: tuple[int, ...]
    broken: bool
    #: Line on which csv refused the quoting, when ``broken``.
    broken_line: int | None = None

    @property
    def consistent(self) -> bool:
        return not self.broken and bool(self.widths) and len(set(self.widths)) == 1 and self.widths[0] >= 2

    @property
    def single(self) -> bool:
        return not self.broken and bool(self.widths) and set(self.widths) == {1}


def _shape(sample: str, complete: bool, delimiter: str, *, raised: bool = True) -> _Shape:
    """Field counts of the sample's records under one delimiter.

    When the sample is not the whole file its last record may be cut short, so
    it is dropped -- and a quoting error at the very end is the cut, not a fault.
    """
    widths: list[int] = []
    broken = False
    broken_line: int | None = None
    reader = csv.reader(io.StringIO(sample), delimiter=delimiter, strict=True)
    try:
        for record in reader:
            if record:
                widths.append(len(record))
    except csv.Error as error:
        if _is_field_limit(error):
            if not raised:
                raise _GlobalFieldLimitTooLow from None
            raise
        broken = complete
        broken_line = reader.line_num if complete else None
    if not complete and widths:
        widths.pop()
    return _Shape(tuple(widths), broken, broken_line)


def _choose(
    path: Path,
    sample: str,
    complete: bool,
    fmt: TableFormat,
    options: LoadOptions,
    *,
    raised: bool = True,
) -> tuple[str, DelimiterSource, bool]:
    """The delimiter to use, how it was chosen, and whether the table is one column."""
    shapes = {
        delimiter: _shape(sample, complete, delimiter, raised=raised)
        for delimiter in SUPPORTED_DELIMITERS
    }

    if options.delimiter is not None:
        # An explicit delimiter skips detection, not validation. Named ',' for a
        # file separated by ';' it would read one column of 'a;b;c' -- the very
        # misread this module exists to prevent -- so that is refused.
        chosen = shapes[options.delimiter]
        others = [d for d in SUPPORTED_DELIMITERS if d != options.delimiter and shapes[d].consistent]
        if chosen.single and others:
            raise MalformedInputError(
                f"{path.name} does not contain the requested delimiter "
                f"{_NAMES[options.delimiter]}, but it is consistently separated by "
                f"{_NAMES[others[0]]}. Reading it under {_NAMES[options.delimiter]} would "
                "produce one column; pass the right delimiter, or omit it to detect."
            )
        return options.delimiter, DelimiterSource.EXPLICIT, False

    if fmt is TableFormat.TSV:
        tab = shapes["\t"]
        if tab.consistent:
            return "\t", DelimiterSource.FORMAT, False
        others = [d for d in SUPPORTED_DELIMITERS if d != "\t" and shapes[d].consistent]
        if tab.single and others:
            raise MalformedInputError(
                f"{path.name} is named .tsv but its records are separated by "
                f"{_NAMES[others[0]]}, not tabs. Rename it .csv, or pass the delimiter explicitly."
            )
        if tab.single:
            return "\t", DelimiterSource.FORMAT, True
        return "\t", DelimiterSource.FORMAT, False  # validation reports the inconsistency

    qualifying = [d for d in SUPPORTED_DELIMITERS if shapes[d].consistent]
    if len(qualifying) == 1:
        return qualifying[0], DelimiterSource.DETECTED, False
    if len(qualifying) > 1:
        described = ", ".join(f"{_NAMES[d]} ({shapes[d].widths[0]} columns)" for d in qualifying)
        raise AmbiguousDelimiterError(
            f"{path.name} splits into a consistent table under more than one "
            f"delimiter: {described}. Choosing one would be a guess; name the "
            "delimiter explicitly."
        )
    if all(shape.single for shape in shapes.values()):
        return ",", DelimiterSource.DETECTED, True
    if all(shape.broken for shape in shapes.values()):
        raise MalformedInputError(
            f"{path.name} has malformed quoting under every supported delimiter: a "
            "quote character is left open or stray. Check the quotes."
        )
    # No delimiter gives every record the same width. Say what the most
    # plausible one found, so the message points at the broken rows.
    best = max(SUPPORTED_DELIMITERS, key=lambda d: sum(1 for w in shapes[d].widths if w > 1))
    widths = shapes[best].widths
    if shapes[best].broken and len(set(widths)) <= 1:
        # Every record before the break has the same width, so the widths are
        # not the problem: the quoting is (NEW-R3A-002, R4-C). Same wording as
        # the validating pass gives with the delimiter named explicitly.
        raise MalformedInputError(
            f"{path.name}: malformed quoting near line {shapes[best].broken_line} "
            f"under {_NAMES[best]}, the delimiter the records split on. Check for "
            "an unclosed or stray quote character."
        )
    raise MalformedInputError(
        f"{path.name} has records with different numbers of fields under every "
        f"supported delimiter (under {_NAMES[best]}: between {min(widths, default=0)} "
        f"and {max(widths, default=0)} fields). Fix the rows, or name the delimiter "
        "explicitly to see which record breaks."
    )


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def _validate(
    path: Path,
    encoding: str,
    delimiter: str,
    header: bool,
    limits: IngestionLimits,
    *,
    raised: bool = True,
    data: bytes | None = None,
) -> tuple[int, int, tuple[str, ...], tuple[int, ...]]:
    """One streaming pass: every record's width and longest field, the header, the row count.

    ``max_field_length`` is checked here on each record, never by setting the
    process-global :func:`csv.field_size_limit`.

    Returns:
        ``(data_rows, columns, names, blank_header_positions)``.
    """
    width: int | None = None
    records = 0
    names: list[str] = []
    anything = False
    field_limit = limits.max_field_length
    record_field_limit = _per_record_field_limit(field_limit, data)
    try:
        try:
            with _open_text(path, encoding, data) as handle:
                reader = csv.reader(handle, delimiter=delimiter, strict=True)
                for record in reader:
                    if not record:
                        continue
                    if record_field_limit is not None:
                        longest = len(max(record, key=len))
                        if longest > record_field_limit:
                            raise FieldLengthLimitError(
                                f"{path.name} exceeds the field-length limit ({longest} > {field_limit}).",
                                limit_name="max_field_length", configured_limit=record_field_limit,
                                observed_value=longest, input_kind="file",
                            )
                    records += 1
                    if width is None:
                        width = len(record)
                        names = record
                        if limits.max_columns is not None and width > limits.max_columns:
                            raise ColumnLimitError(
                                f"{path.name} exceeds the column limit ({width} > {limits.max_columns}).",
                                limit_name="max_columns", configured_limit=limits.max_columns,
                                observed_value=width, input_kind="file",
                            )
                    elif len(record) != width:
                        raise MalformedInputError(
                            f"{path.name}: record {records} (ending on line {reader.line_num}) "
                            f"has {len(record)} field(s) under {_NAMES[delimiter]}, but the "
                            f"first record has {width}. Every row must have the same "
                            "number of fields."
                        )
                    data_rows = records - (1 if header else 0)
                    if limits.max_rows is not None and data_rows > limits.max_rows:
                        raise RowLimitError(
                            f"{path.name} exceeds the row limit ({data_rows} > {limits.max_rows}).",
                            limit_name="max_rows", configured_limit=limits.max_rows,
                            observed_value=data_rows, input_kind="file",
                        )
                    if limits.max_cells is not None and _cells_exceed(data_rows, width, limits.max_cells):
                        cells = data_rows * width
                        raise CellLimitError(
                            f"{path.name} exceeds the cell limit ({cells} > {limits.max_cells}).",
                            limit_name="max_cells", configured_limit=limits.max_cells,
                            observed_value=cells, input_kind="file",
                        )
                    if not anything and any(value.strip() for value in record):
                        anything = True
        except csv.Error as error:
            if _is_field_limit(error) and not raised:
                raise _GlobalFieldLimitTooLow from None
            if _is_field_limit(error) and field_limit is not None:
                raise FieldLengthLimitError(
                    f"{path.name} exceeds the field-length limit.",
                    limit_name="max_field_length", configured_limit=field_limit,
                    observed_value=_UNBOUNDED_FIELD_CHARS, input_kind="file",
                ) from error  # csv's field-limit message quotes no file content
            raise MalformedInputError(
                f"{path.name}: malformed quoting near line {reader.line_num}. "
                "Check for an unclosed or stray quote character."
            ) from None
    except UnicodeDecodeError as error:
        raise _encoding_error(path, encoding, error) from None

    if records == 0 or not anything:
        raise EmptyInputError(f"{path.name} contains no values; there is no table to read.")
    if not header:
        positional = tuple(positional_name(i) for i in range(1, (width or 0) + 1))
        return records, width or 0, positional, ()
    resolved, blanks = _checked_header(path, names)
    if records == 1:
        raise EmptyInputError(
            f"{path.name} has a header row and no data rows; there is nothing to audit."
        )
    return records - 1, width or 0, resolved, blanks


def _per_record_field_limit(field_limit: int | None, data: bytes | None) -> int | None:
    """``field_limit``, or None when no field of ``data`` can exceed it (ADK-11).

    Without a quote character a field never spans a line break, and a field's
    characters are at most its bytes in every supported encoding, so when the
    longest line in bytes is within the limit the per-record check is skipped.
    A quoted or unread file keeps the check on every record.
    """
    if field_limit is None or data is None or b'"' in data:
        return field_limit
    import numpy as np

    raw = np.frombuffer(data, dtype=np.uint8)
    breaks = np.flatnonzero((raw == 0x0A) | (raw == 0x0D))
    edges = np.concatenate(([-1], breaks, [raw.size]))
    longest_line = int((np.diff(edges) - 1).max()) if edges.size > 1 else 0
    return None if longest_line <= field_limit else field_limit


def _checked_header(path: Path, cells: list[str]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Header names with blanks named by position; duplicates refused (NEW-R6-002)."""
    names, blanks = resolve_header(cells)
    check_blank_collisions(path.name, names, blanks)
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise DuplicateHeadersError(
            f"{path.name} has duplicate column headers ({', '.join(map(repr, duplicated))}). "
            "pandas would rename them to make them unique, and an audit of renamed "
            "columns would describe a dataset that does not exist. Give each column "
            "its own name first."
        )
    return tuple(names), tuple(blanks)


def _encoding_error(path: Path, encoding: str, error: UnicodeDecodeError) -> EncodingError:
    return EncodingError(
        f"{path.name} cannot be decoded as {encoding}: an invalid byte sequence at "
        f"byte offset {error.start}. Encodings are not guessed; pass the one the file "
        f"was written in (supported: {_SUPPORTED_ENCODINGS_TEXT})."
    )
