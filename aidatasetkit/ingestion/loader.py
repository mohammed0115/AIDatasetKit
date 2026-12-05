"""The one table-loading authority: :func:`load_table`."""

from __future__ import annotations

import dataclasses
import io
import os
import stat as stat_module
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from types import GeneratorType
from typing import Any, cast

import pandas as pd

from aidatasetkit.core.exceptions import (
    CellLimitError,
    ColumnLimitError,
    DuplicateHeadersError,
    EmptyInputError,
    EncodingError,
    FieldLengthLimitError,
    InputNotFoundError,
    InvalidIngestionOptionsError,
    FileSizeLimitError,
    KeyLimitError,
    MalformedInputError,
    RecordLimitError,
    RowLimitError,
    UnsupportedFormatError,
)
from aidatasetkit.core.limits import KitLimits, resolve_limits
from aidatasetkit.ingestion.columnar import read_columnar
from aidatasetkit.ingestion.decoded import memory_limit_error
from aidatasetkit.ingestion.delimited import DelimitedPlan, plan_delimited
from aidatasetkit.ingestion.encoding_detect import detect_text_encoding
from aidatasetkit.ingestion.excel import read_excel
from aidatasetkit.ingestion.xls import read_xls
from aidatasetkit.ingestion.formats import resolve_format
from aidatasetkit.ingestion.json_text import read_json_text
from aidatasetkit.ingestion.types import (
    LoadedTable,
    IngestionLimits,
    LoadMetadata,
    LoadOptions,
    SourceKind,
    TableFormat,
    _cells_exceed,
)
from aidatasetkit.ingestion.sqlite import read_sqlite
from aidatasetkit.ingestion.text_values import (
    check_text_columns,
    csv_value_kwargs,
    missing_marker_notes,
    protect_codes,
)
from aidatasetkit.ingestion.xml_table import read_xml_table
from aidatasetkit.ingestion.yaml_table import read_yaml_table

__all__ = ["load_table"]


def load_table(
    source: Any,
    *,
    options: LoadOptions | None = None,
    limits: IngestionLimits | KitLimits | None = None,
    sheet: str | None = None,
    table: str | None = None,
) -> LoadedTable:
    """Load a table, or refuse it with a structured error. Never a wrong table.

    Args:
        source: A path (:class:`pathlib.Path` or any :class:`os.PathLike`) to a
            ``.csv``, ``.tsv``, ``.json``, ``.jsonl``, ``.ndjson``, ``.parquet``,
            ``.feather``, ``.arrow``, ``.xlsx``, ``.xls``, ``.sqlite`` or ``.sqlite3`` file;
            a :class:`pandas.DataFrame`; a list or tuple of mappings, one per row;
            or another synchronous iterable of mappings, consumed once.
            A plain ``str`` is refused rather than guessed at -- pass
            ``Path("data.csv")``. A bare mapping, ``bytearray``, ``set``,
            ``frozenset``, ``range``, and any async iterable are refused.
            ``AIDataFacade.load`` still requires a DataFrame; pass
            ``load_table(source).frame`` into it.
        options: How a file is read. In-memory sources accept only the defaults.
        sheet: The worksheet to read from an ``.xlsx`` or ``.xls`` file. Required when the
            workbook has more than one sheet; meaningless for any other source.
        table: The ordinary table to read from a ``.sqlite`` or ``.sqlite3``
            file. Required when the database has more than one; meaningless for
            any other source.

    Returns:
        A :class:`LoadedTable`. Loading profiles nothing and trains nothing.

    Raises:
        IngestionError: One of its subclasses, for every refusal.
    """
    options = options if options is not None else LoadOptions()
    limits = resolve_limits(limits, IngestionLimits)
    if not isinstance(sheet, str) and sheet is not None:
        raise InvalidIngestionOptionsError(
            f"sheet must name a worksheet, got {type(sheet).__name__}."
        )
    if isinstance(source, pd.DataFrame):
        _require_default(options, "a DataFrame")
        if sheet is not None:
            raise InvalidIngestionOptionsError("sheet= applies to .xlsx and .xls files only.")
        if table is not None:
            raise InvalidIngestionOptionsError("table= applies to SQLite files only.")
        return _from_dataframe(source, limits)
    if isinstance(source, (str, bytes)):
        raise UnsupportedFormatError(
            f"A {type(source).__name__} is not accepted as a source, so it can never "
            "be mistaken for data or for a path. Pass pathlib.Path(...) for a file."
        )
    if isinstance(source, os.PathLike):
        return _from_file(Path(os.fspath(source)), options, limits, sheet, table)
    if isinstance(source, (list, tuple)):
        _require_default(options, "records")
        if sheet is not None:
            raise InvalidIngestionOptionsError("sheet= applies to .xlsx and .xls files only.")
        if table is not None:
            raise InvalidIngestionOptionsError("table= applies to SQLite files only.")
        return _from_records(source, limits)
    if isinstance(source, (Mapping, bytearray, range, set, frozenset)):
        raise UnsupportedFormatError(
            f"Cannot load a {type(source).__name__}. A mapping, bytearray, range, "
            "set, or frozenset is not a sequence of records."
        )
    if isinstance(source, (AsyncIterable, AsyncIterator)):
        raise UnsupportedFormatError(
            "An async iterable is not a synchronous source of records."
        )
    if isinstance(source, Iterable):
        _require_default(options, "records")
        if sheet is not None:
            raise InvalidIngestionOptionsError("sheet= applies to .xlsx and .xls files only.")
        if table is not None:
            raise InvalidIngestionOptionsError("table= applies to SQLite files only.")
        return _from_record_iterable(source, limits)
    raise UnsupportedFormatError(
        f"Cannot load a {type(source).__name__}. Supported: a path to a .csv, "
        ".tsv, .json, .jsonl, .parquet, .feather, .xlsx, .xls, .sqlite or .sqlite3 "
        "file, a pandas DataFrame, or a synchronous iterable of mappings."
    )


def _require_default(options: LoadOptions, what: str) -> None:
    if not options.is_default:
        raise InvalidIngestionOptionsError(
            f"LoadOptions (encoding, delimiter, header) apply to files; {what} has "
            "none of these to set."
        )


def _memory(frame: pd.DataFrame) -> int:
    return int(frame.memory_usage(deep=True, index=True).sum())


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def _from_file(
    path: Path,
    options: LoadOptions,
    limits: IngestionLimits,
    sheet: str | None = None,
    table: str | None = None,
) -> LoadedTable:
    fmt = resolve_format(path)
    if not path.exists():
        raise InputNotFoundError(f"No such file: {path.name}.")
    if not path.is_file():
        raise InputNotFoundError(f"{path.name} is not a regular file.")
    if limits.max_source_bytes is not None:
        size = path.stat().st_size
        if size > limits.max_source_bytes:
            raise FileSizeLimitError(
                f"{path.name} exceeds the source byte limit ({size} > {limits.max_source_bytes}).",
                limit_name="max_source_bytes", configured_limit=limits.max_source_bytes,
                observed_value=size, input_kind=SourceKind.FILE.value,
            )

    if fmt not in (TableFormat.XLSX, TableFormat.XLS) and sheet is not None:
        raise InvalidIngestionOptionsError(
            f"sheet= applies to .xlsx and .xls files only; {path.name} is {fmt.value}."
        )
    if fmt is not TableFormat.SQLITE and table is not None:
        raise InvalidIngestionOptionsError(
            f"table= applies to SQLite files only; {path.name} is {fmt.value}."
        )
    if options.reads_text_values and fmt not in (TableFormat.CSV, TableFormat.TSV):
        raise InvalidIngestionOptionsError(
            f"na_values and text_columns apply to CSV and TSV; {path.name} is {fmt.value}, "
            "whose reader keeps every text value as it is and reads only empty cells as missing."
        )

    # CSV/TSV: one bounded read of one handle; detection, validation and the
    # pandas parse all see these bytes and nothing else (RV-005).
    snapshot: bytes | None = None
    identity: tuple[int, ...] | None = None
    if fmt in (TableFormat.CSV, TableFormat.TSV):
        snapshot, identity = _read_snapshot(path, limits.max_source_bytes)

    detect_notes: tuple[str, ...] = ()
    if options.detect_encoding and fmt in (
        TableFormat.CSV,
        TableFormat.TSV,
        TableFormat.JSON,
        TableFormat.JSONL,
        TableFormat.YAML,
        TableFormat.XML,
    ):
        probe = (
            snapshot[:_DETECT_PROBE_BYTES]
            if snapshot is not None
            else _read_probe(path, _DETECT_PROBE_BYTES)
        )
        # detect_text_encoding reads ``path.read_bytes()`` and ``path.name`` only;
        # it is handed the bounded probe so it never reads the file a second
        # time, or whole.
        detected, detect_notes = detect_text_encoding(
            cast(Path, _BoundedProbe(path.name, probe))
        )
        options = dataclasses.replace(
            options, encoding=detected, detect_encoding=False
        )

    if fmt in (TableFormat.JSON, TableFormat.JSONL):
        records, names, encoding, notes = read_json_text(path, fmt, options, limits)
        _reject_long_values(path, records, limits)
        frame, frame_notes = _records_frame(records, names, limits, SourceKind.FILE.value)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=encoding,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=detect_notes + notes + frame_notes,
            ),
        )
    if fmt is TableFormat.XML:
        records, names, notes = read_xml_table(path, options, limits)
        _reject_long_values(path, records, limits)
        frame, frame_notes = _records_frame(records, names, limits, SourceKind.FILE.value)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=options.encoding,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=detect_notes + notes + frame_notes,
            ),
        )
    if fmt is TableFormat.YAML:
        records, names, encoding, notes = read_yaml_table(path, options, limits)
        _reject_long_values(path, records, limits)
        frame, frame_notes = _records_frame(records, names, limits, SourceKind.FILE.value)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=encoding,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=detect_notes + notes + frame_notes,
            ),
        )

    if fmt in (TableFormat.PARQUET, TableFormat.FEATHER):
        frame = read_columnar(path, fmt, options, limits)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=None,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=(),
            ),
        )
    if fmt is TableFormat.SQLITE:
        frame, selector = read_sqlite(path, fmt, options, limits, table=table)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=None,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=(),
            ),
            selector=selector,
        )
    if fmt is TableFormat.XLSX:
        frame, selector, excel_notes = read_excel(path, fmt, options, limits, sheet=sheet)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=None,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=excel_notes,
            ),
            selector=selector,
        )
    if fmt is TableFormat.XLS:
        frame, selector, xls_notes = read_xls(path, fmt, options, limits, sheet=sheet)
        return LoadedTable(
            frame=frame,
            metadata=LoadMetadata(
                source_kind=SourceKind.FILE,
                format=fmt,
                encoding=None,
                delimiter=None,
                delimiter_source=None,
                header=None,
                row_count=int(len(frame)),
                column_count=int(frame.shape[1]),
                memory_bytes=_memory(frame),
                warnings=xls_notes,
            ),
            selector=selector,
        )

    if snapshot is None or identity is None:  # every delimited format was read above
        snapshot, identity = _read_snapshot(path, limits.max_source_bytes)
    return _load_delimited(path, fmt, options, limits, snapshot, identity, detect_notes)


def _load_delimited(
    path: Path,
    fmt: TableFormat,
    options: LoadOptions,
    limits: IngestionLimits,
    snapshot: bytes,
    identity: tuple[int, ...],
    detect_notes: tuple[str, ...],
) -> LoadedTable:
    """Plan, parse and check a CSV/TSV snapshot; keep codes and marker text (R6-fix)."""
    plan = plan_delimited(path, fmt, options, limits, data=snapshot)
    check_text_columns(path.name, options, plan.names)
    frame = _parse_delimited(path, snapshot, plan, options)

    if _file_identity(path) != identity:
        raise MalformedInputError(
            f"{path.name} changed while it was being read: the file that was validated "
            "is not provably the file that was parsed. Load it again once it is stable."
        )
    if len(frame) != plan.data_rows or frame.shape[1] != plan.columns:
        raise MalformedInputError(
            f"{path.name}: the validating parser found {plan.data_rows} data row(s) and "
            f"{plan.columns} column(s), pandas found {len(frame)} and {frame.shape[1]}. "
            "Two parsers disagreeing about a file means it cannot be read reliably."
        )
    frame, code_notes = protect_codes(
        frame,
        snapshot,
        plan.delimiter,
        lambda positions: _parse_delimited(path, snapshot, plan, options, text_positions=positions),
    )
    metadata = LoadMetadata(
        source_kind=SourceKind.FILE,
        format=fmt,
        encoding=plan.encoding,
        delimiter=None if plan.single_column else plan.delimiter,
        delimiter_source=None if plan.single_column else plan.delimiter_source,
        header=options.header,
        row_count=int(len(frame)),
        column_count=int(frame.shape[1]),
        memory_bytes=_memory(frame),
        warnings=detect_notes + plan.warnings + code_notes + missing_marker_notes(frame, options),
    )
    return LoadedTable(frame=frame, metadata=metadata)


def _parse_delimited(
    path: Path,
    snapshot: bytes,
    plan: DelimitedPlan,
    options: LoadOptions,
    *,
    text_positions: list[int] | None = None,
) -> pd.DataFrame:
    """One ``pandas.read_csv`` of the snapshot under the plan and the value policy.

    With ``text_positions`` only those columns are read, all as text (the
    re-read :func:`~aidatasetkit.ingestion.text_values.protect_codes` asks for).
    """
    extra: dict[str, Any] = csv_value_kwargs(options)
    if plan.needs_names:
        extra["names"] = list(plan.names)
    if text_positions is not None:
        extra["usecols"] = text_positions
        extra["dtype"] = str
    elif options.text_columns:
        extra["dtype"] = dict.fromkeys(options.text_columns, str)
    try:
        return pd.read_csv(
            io.BytesIO(snapshot),
            sep=plan.delimiter,
            encoding=plan.encoding,
            header=0 if options.header else None,
            skip_blank_lines=True,
            **extra,
        )
    except UnicodeDecodeError as error:
        raise EncodingError(
            f"{path.name} cannot be decoded as {plan.encoding} (byte offset {error.start})."
        ) from None
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} passed validation but pandas could not parse it "
            f"({type(error).__name__}). Refused rather than read differently."
        ) from None


def _file_identity(path: Path) -> tuple[int, ...]:
    """What changes when a file is replaced or rewritten: device, inode, size, mtime, ctime.

    ``st_ctime_ns`` moves on every content or metadata change and cannot be set
    back by the file's owner, so a rewrite followed by ``os.utime`` is still seen.
    """
    return _identity(os.stat(path))


def _identity(result: os.stat_result) -> tuple[int, ...]:
    return (
        result.st_dev,
        result.st_ino,
        result.st_size,
        result.st_mtime_ns,
        result.st_ctime_ns,
    )


#: Bytes :func:`detect_text_encoding` inspects; it never looks further.
_DETECT_PROBE_BYTES = 64 * 1024


class _BoundedProbe:
    """The two members of ``Path`` that :func:`detect_text_encoding` uses."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def read_bytes(self) -> bytes:
        return self._data


def _open_regular(path: Path) -> int:
    """Open ``path`` for reading and prove it is a regular file, without blocking.

    ``O_NONBLOCK`` keeps a FIFO swapped in for the file from hanging the open;
    the ``fstat`` then refuses anything that is not a regular file (FIFO,
    device, socket) before a byte is read.
    """
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat_module.S_ISREG(os.fstat(descriptor).st_mode):
            raise InputNotFoundError(f"{path.name} is not a regular file.")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _read_probe(path: Path, size: int) -> bytes:
    with os.fdopen(_open_regular(path), "rb") as handle:
        return handle.read(size)


def _read_snapshot(path: Path, limit: int | None) -> tuple[bytes, tuple[int, ...]]:
    """Read a delimited file once, bounded, and return its bytes and identity (RV-005).

    At most ``limit + 1`` bytes are read from one handle, so a file that grew or
    was swapped for a larger one after the size check is refused without being
    held whole. They are read in chunks: ``read(limit + 1)`` would have CPython
    reserve the whole limit up front for every file, however small (NEW-R6-005).
    Running out of memory is the library's :class:`ResourceLimitError`. The identity is taken from the open handle before and after the
    read; a file rewritten, truncated or appended to during the read is refused.
    Validation and parsing then use only the returned bytes.

    With ``max_source_bytes=None`` the caller has lifted the byte limit, and the
    whole file is held in memory for the duration of the load.
    """
    with os.fdopen(_open_regular(path), "rb") as handle:
        before = os.fstat(handle.fileno())
        try:
            data = handle.read() if limit is None else _read_bounded(handle, limit + 1)
        except MemoryError as error:
            raise memory_limit_error(path, limit, 0) from error
        after = os.fstat(handle.fileno())
    if limit is not None and len(data) > limit:
        observed = max(len(data), int(after.st_size))
        raise FileSizeLimitError(
            f"{path.name} exceeds the source byte limit ({observed} > {limit}).",
            limit_name="max_source_bytes", configured_limit=limit,
            observed_value=observed, input_kind=SourceKind.FILE.value,
        )
    # Handle-to-handle (fstat vs fstat) and path-to-path (stat vs stat, later in
    # _from_file) comparisons are each made within one API. Windows reports
    # st_dev/st_ino differently for os.stat and os.fstat, so the path is tied
    # to the handle only on the fields both APIs agree on everywhere.
    on_path = os.stat(path)
    if (
        _identity(before) != _identity(after)
        or len(data) != after.st_size
        or _portable(on_path) != _portable(after)
    ):
        raise MalformedInputError(
            f"{path.name} changed while it was being read. Load it again once it is "
            "stable."
        )
    return data, _identity(on_path)


_SNAPSHOT_CHUNK = 1 << 20


def _read_bounded(handle: io.BufferedReader, most: int) -> bytes:
    """At most ``most`` bytes, read in chunks of at most :data:`_SNAPSHOT_CHUNK`."""
    chunks: list[bytes] = []
    total = 0
    while total < most:
        chunk = handle.read(min(_SNAPSHOT_CHUNK, most - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


#: ``os.stat`` and ``os.fstat`` disagree on st_dev/st_ino on Windows.
_ON_WINDOWS = os.name == "nt"


def _portable(result: os.stat_result) -> tuple[int, ...]:
    """Identity fields that ``os.stat`` and ``os.fstat`` report alike on every platform."""
    if _ON_WINDOWS:
        return (result.st_size, result.st_mtime_ns)
    return _identity(result)


def _reject_long_values(path: Path, records: Sequence[Mapping[str, Any]], limits: IngestionLimits) -> None:
    """``max_field_length`` for record-oriented text files, as for CSV and xlsx.

    Text and bytes values are measured in characters (bytes); numbers, booleans
    and nulls are not turned into text to be measured.
    """
    limit = limits.max_field_length
    if limit is None:
        return
    for record in records:
        for value in record.values():
            if isinstance(value, (str, bytes, bytearray)) and len(value) > limit:
                raise FieldLengthLimitError(
                    f"{path.name} exceeds the field length limit ({len(value)} > {limit}).",
                    limit_name="max_field_length", configured_limit=limit,
                    observed_value=len(value), input_kind=SourceKind.FILE.value,
                )


# --------------------------------------------------------------------------- #
# In-memory sources
# --------------------------------------------------------------------------- #


def _from_dataframe(frame: pd.DataFrame, limits: IngestionLimits) -> LoadedTable:
    """Checked and described, never copied or modified."""
    if frame.shape[0] == 0 or frame.shape[1] == 0:
        raise EmptyInputError(
            f"The DataFrame has {frame.shape[0]} row(s) and {frame.shape[1]} column(s); "
            "there is no table to load."
        )
    rows, columns = map(int, frame.shape)
    if limits.max_rows is not None and rows > limits.max_rows:
        raise RowLimitError(
            f"DataFrame exceeds the row limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows", configured_limit=limits.max_rows,
            observed_value=rows, input_kind=SourceKind.DATAFRAME.value,
        )
    if limits.max_columns is not None and columns > limits.max_columns:
        raise ColumnLimitError(
            f"DataFrame exceeds the column limit ({columns} > {limits.max_columns}).",
            limit_name="max_columns", configured_limit=limits.max_columns,
            observed_value=columns, input_kind=SourceKind.DATAFRAME.value,
        )
    if limits.max_cells is not None and _cells_exceed(rows, columns, limits.max_cells):
        cells = rows * columns
        raise CellLimitError(
            f"DataFrame exceeds the cell limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells", configured_limit=limits.max_cells,
            observed_value=cells, input_kind=SourceKind.DATAFRAME.value,
        )
    duplicated = frame.columns[frame.columns.duplicated()]
    if len(duplicated):
        names = sorted({str(name) for name in duplicated})
        raise DuplicateHeadersError(
            f"The DataFrame has duplicate column labels ({', '.join(names)}). Give "
            "each column its own name first."
        )
    return LoadedTable(frame=frame, metadata=_in_memory(SourceKind.DATAFRAME, frame, ()))


def _from_records(records: Sequence[Any], limits: IngestionLimits) -> LoadedTable:
    """Rows as mappings. Columns in order of first appearance; missing keys are missing cells.

    A record that lacks a key another record has gets a missing value there, and
    the warnings say how many records that affected. Keys must be strings. The
    caller's list and mappings are read, never modified.
    """
    if len(records) == 0:
        raise EmptyInputError("The list of records is empty; there is no table to load.")
    if limits.max_records is not None and len(records) > limits.max_records:
        raise RecordLimitError(
            f"Records exceed the record limit ({len(records)} > {limits.max_records}).",
            limit_name="max_records", configured_limit=limits.max_records,
            observed_value=len(records), input_kind=SourceKind.RECORDS.value,
        )
    columns: dict[str, None] = {}
    total_chars = 0
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise MalformedInputError(
                f"Record {position} is a {type(record).__name__}, not a mapping. Every "
                "record must map column names to values."
            )
        if limits.max_keys_per_record is not None and len(record) > limits.max_keys_per_record:
            raise KeyLimitError(
                f"Record exceeds the key limit ({len(record)} > {limits.max_keys_per_record}).",
                limit_name="max_keys_per_record", configured_limit=limits.max_keys_per_record,
                observed_value=len(record), input_kind=SourceKind.RECORDS.value,
            )
        for key in record:
            if not isinstance(key, str):
                raise MalformedInputError(
                    f"Record {position} has a {type(key).__name__} key; column names "
                    "given as records must be strings."
                )
            columns.setdefault(key, None)
        if limits.max_record_chars is not None:
            total_chars += sum(len(str(value)) for value in record.values())
            if total_chars > limits.max_record_chars:
                raise CellLimitError(
                    "Records exceed the accumulated value-character limit.",
                    limit_name="max_record_chars", configured_limit=limits.max_record_chars,
                    observed_value=total_chars, input_kind=SourceKind.RECORDS.value,
                )
    frame, notes = _records_frame(records, list(columns), limits, SourceKind.RECORDS.value)
    return LoadedTable(frame=frame, metadata=_in_memory(SourceKind.RECORDS, frame, notes))


def _from_record_iterable(source: Any, limits: IngestionLimits) -> LoadedTable:
    """One pass over a synchronous iterable of mappings.

    ``iter(source)`` is called once. The source object is not retained, measured
    with ``len``, or rendered with ``repr``. A real generator is closed on every
    exit. Other iterators have no close protocol and are left alone.
    """
    iterator: Iterator[Any] = iter(source)
    try:
        copied, names = _take_record_iterable(iterator, limits)
        frame, notes = _records_frame(copied, names, limits, SourceKind.RECORDS.value)
        return LoadedTable(frame=frame, metadata=_in_memory(SourceKind.RECORDS, frame, notes))  # iterable materialization
    finally:
        if isinstance(iterator, GeneratorType):
            iterator.close()


def _take_record_iterable(
    iterator: Iterator[Any], limits: IngestionLimits
) -> tuple[list[dict[str, Any]], list[str]]:
    """Copy at most ``max_records`` mappings. One extra pull detects overflow.

    The extra item is not validated, copied, or retained. Nothing past it is pulled.
    """
    copied: list[dict[str, Any]] = []
    names: dict[str, None] = {}
    total_chars = 0
    accepted = 0
    while True:
        if limits.max_records is not None and accepted >= limits.max_records:
            try:
                next(iterator)
            except StopIteration:
                break
            raise RecordLimitError(
                f"Records exceed the record limit ({limits.max_records + 1} > {limits.max_records}).",
                limit_name="max_records",
                configured_limit=limits.max_records,
                observed_value=limits.max_records + 1,
                input_kind=SourceKind.RECORDS.value,
            )
        try:
            record = next(iterator)
        except StopIteration:
            break
        if not isinstance(record, Mapping):
            raise MalformedInputError(
                f"Record {accepted} is a {type(record).__name__}, not a mapping. Every "
                "record must map column names to values."
            )
        if limits.max_keys_per_record is not None and len(record) > limits.max_keys_per_record:
            raise KeyLimitError(
                f"Record exceeds the key limit ({len(record)} > {limits.max_keys_per_record}).",
                limit_name="max_keys_per_record",
                configured_limit=limits.max_keys_per_record,
                observed_value=len(record),
                input_kind=SourceKind.RECORDS.value,
            )
        for key in record:
            if not isinstance(key, str):
                raise MalformedInputError(
                    f"Record {accepted} has a {type(key).__name__} key; column names "
                    "given as records must be strings."
                )
        shallow = dict(record)
        if limits.max_record_chars is not None:
            total_chars += sum(len(str(value)) for value in shallow.values())
            if total_chars > limits.max_record_chars:
                raise CellLimitError(
                    "Records exceed the accumulated value-character limit.",
                    limit_name="max_record_chars",
                    configured_limit=limits.max_record_chars,
                    observed_value=total_chars,
                    input_kind=SourceKind.RECORDS.value,
                )
        for key in shallow:
            names.setdefault(key, None)
        if limits.max_columns is not None and len(names) > limits.max_columns:  # running union of this iterable
            raise ColumnLimitError(
                f"Records exceed the column limit ({len(names)} > {limits.max_columns}).",
                limit_name="max_columns",
                configured_limit=limits.max_columns,
                observed_value=len(names),
                input_kind=SourceKind.RECORDS.value,
            )
        if names and limits.max_cells is not None and _cells_exceed(accepted + 1, len(names), limits.max_cells):
            cells = (accepted + 1) * len(names)
            raise CellLimitError(
                f"Records exceed the cell limit ({cells} > {limits.max_cells}).",
                limit_name="max_cells",
                configured_limit=limits.max_cells,
                observed_value=cells,
                input_kind=SourceKind.RECORDS.value,
            )
        copied.append(shallow)
        accepted += 1
    if accepted == 0:
        raise EmptyInputError(
            "The records iterable is empty; there is no table to load."
        )
    return copied, list(names)


def _records_frame(
    records: Sequence[Mapping[str, Any]],
    names: list[str],
    limits: IngestionLimits,
    input_kind: str,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """The frame for checked records: the column and cell budgets, then the build.

    Columns are the keys in order of first appearance. A record that lacks a
    key gets a missing value there, and the warnings say how many records that
    affected. Shared by the records source and by the JSON readers, so a table
    of records means the same thing wherever the records came from.
    """
    if not names:
        raise EmptyInputError("Every record is empty; there are no columns to load.")
    if limits.max_columns is not None and len(names) > limits.max_columns:
        raise ColumnLimitError(
            f"Records exceed the column limit ({len(names)} > {limits.max_columns}).",
            limit_name="max_columns", configured_limit=limits.max_columns,
            observed_value=len(names), input_kind=input_kind,
        )
    if limits.max_cells is not None and _cells_exceed(len(records), len(names), limits.max_cells):
        cells = len(records) * len(names)
        raise CellLimitError(
            f"Records exceed the cell limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells", configured_limit=limits.max_cells,
            observed_value=cells, input_kind=input_kind,
        )
    frame = pd.DataFrame([dict(record) for record in records], columns=names)
    incomplete = sum(1 for record in records if len(record) < len(names))
    notes: tuple[str, ...] = ()
    if incomplete:
        notes = (
            f"{incomplete} of {len(records)} records lack at least one of the "
            f"{len(names)} keys; those cells are missing values.",
        )
    return frame, notes


def _in_memory(kind: SourceKind, frame: pd.DataFrame, notes: tuple[str, ...]) -> LoadMetadata:
    return LoadMetadata(
        source_kind=kind,
        format=None,
        encoding=None,
        delimiter=None,
        delimiter_source=None,
        header=None,
        row_count=int(frame.shape[0]),
        column_count=int(frame.shape[1]),
        memory_bytes=_memory(frame),
        warnings=notes,
    )
