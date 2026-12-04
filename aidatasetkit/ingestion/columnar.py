"""Reading Parquet and Feather: columnar binary tables through pyarrow.

pyarrow is an optional dependency -- the ``parquet`` extra -- so importing this
module never imports it; the import happens when a columnar file is actually
read, and its absence is a :class:`MissingDependencyError` that names the
extra, not a traceback.

A columnar file can be a few hundred bytes on disk and hundreds of megabytes
decoded (zstd pages, dictionary pages referenced by every row). So the file is
read once into memory within ``max_source_bytes`` and every step below works on
that snapshot, in this order:

1. **Metadata.** Parquet: the footer's row and column counts against the row,
   column and cell budgets, the row groups' row counts against the footer, and
   the column chunks' declared uncompressed sizes against the decoded-byte
   budget (:func:`.decoded.decoded_budget`). Feather (Arrow IPC): the schema's
   column count, then every message's declared row count and decompressed
   buffer sizes (:mod:`.arrow_ipc`) -- before any buffer is decompressed.
2. **Bounded batches.** Parquet is read in batches of at most
   :data:`BATCH_ROWS` rows. A string column stored with a dictionary is read as
   dictionary indices first, so its decoded size and longest value are known
   exactly before it is expanded. Each batch's decoded bytes, rows and string
   lengths are checked before the next is read; dictionary-encoded string
   columns are first measured in a pass over their indices alone, so their
   expansion is refused before any of it happens. Feather batches are decoded
   from the very messages that were measured.
3. **Typed failures.** A file that is not readable as its format is
   :class:`MalformedInputError`. Memory exhaustion inside pyarrow
   (``ArrowMemoryError``) is a resource refusal, never "malformed".

These budgets bound what the file declares and what is measured between
batches; they are not a hard ceiling on process memory (see :mod:`.decoded`).
A Parquet footer that under-states its pages is caught by the per-batch
measurement, at the cost of decoding one batch.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from aidatasetkit.core.exceptions import (
    CellLimitError,
    ColumnLimitError,
    DuplicateHeadersError,
    EmptyInputError,
    FieldLengthLimitError,
    IngestionError,
    InvalidIngestionOptionsError,
    MalformedInputError,
    MissingDependencyError,
    RowLimitError,
)
from aidatasetkit.ingestion.arrow_ipc import IpcFormatError, scan_ipc_stream
from aidatasetkit.ingestion.decoded import (
    decoded_budget,
    decoded_limit_error,
    memory_limit_error,
    read_snapshot,
)
from aidatasetkit.ingestion.types import (
    IngestionLimits,
    LoadOptions,
    SourceKind,
    TableFormat,
    _cells_exceed,
)

__all__ = ["read_columnar"]


def read_columnar(
    path: Path,
    fmt: TableFormat,
    options: LoadOptions,
    limits: IngestionLimits,
) -> pd.DataFrame:
    """The frame held by a Parquet or Feather file, or a structured refusal.

    Raises:
        InvalidIngestionOptionsError, MissingDependencyError, EmptyInputError,
        MalformedInputError, DuplicateHeadersError, RowLimitError,
        ColumnLimitError, CellLimitError, FieldLengthLimitError,
        FileSizeLimitError, ResourceLimitError (decoded-byte budget, memory).
    """
    if not options.is_default:
        raise InvalidIngestionOptionsError(
            f"LoadOptions (encoding, delimiter, header) apply to text files; "
            f"{path.name} is a binary {fmt.value} file, which describes itself."
        )
    pa = _pyarrow(path, fmt)
    if fmt is TableFormat.PARQUET:
        return _parquet_frame(path, pa, limits)
    return _feather_frame(path, pa, limits)


def _pyarrow(path: Path, fmt: TableFormat):
    """The pyarrow module, or a refusal naming the extra that provides it."""
    try:
        spec = importlib.util.find_spec("pyarrow")
    except ImportError:
        spec = None
    if spec is None:
        raise MissingDependencyError(
            f"Reading {fmt.value} files needs pyarrow, which is not installed. "
            "It is an optional dependency: pip install 'aidatasetkit[parquet]'."
        )
    import pyarrow as pa

    return pa


#: Rows per Parquet batch. Small enough that one batch of ordinary data is a few
#: megabytes; dictionary-encoded strings are measured before they are expanded.
BATCH_ROWS = 16_384


# --------------------------------------------------------------------------- #
# Parquet: the footer knows the shape before any data is read
# --------------------------------------------------------------------------- #


def _parquet_frame(path: Path, pa, limits: IngestionLimits) -> pd.DataFrame:
    import pyarrow.parquet as pq

    data = pa.py_buffer(read_snapshot(path, limits))
    budget = decoded_budget(limits)
    try:
        footer = pq.read_metadata(pa.BufferReader(data))
        target = pq.ParquetFile(pa.BufferReader(data)).schema_arrow
    except MemoryError as error:
        raise memory_limit_error(path, budget, 0) from error
    except (pa.lib.ArrowException, OSError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable Parquet file ({type(error).__name__})."
        ) from None
    _check_names(path, footer.schema.names)
    _check_shape(path, footer.num_rows, footer.num_columns, limits)
    _check_footer(path, footer, budget)

    dictionary_strings = _dictionary_string_columns(footer, target, pa)
    meter = _Meter(path, limits, budget)
    batches = []
    try:
        reader = pq.ParquetFile(pa.BufferReader(data), read_dictionary=dictionary_strings or None)
        if dictionary_strings:
            _measure_dictionary_strings(path, reader, dictionary_strings, limits, budget, pa)
        for batch in reader.iter_batches(batch_size=BATCH_ROWS, use_threads=False):
            meter.rows(batch.num_rows, footer.num_rows)
            columns = [
                meter.column(batch.column(i), target.field(i).type, pa)
                for i in range(batch.num_columns)
            ]
            batches.append(pa.RecordBatch.from_arrays(columns, schema=target.remove_metadata()))
        table = pa.Table.from_batches(batches, schema=target.remove_metadata())
    except IngestionError:
        raise
    except MemoryError as error:
        raise memory_limit_error(path, budget, meter.decoded) from error
    except (pa.lib.ArrowException, OSError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable Parquet file ({type(error).__name__})."
        ) from None
    if table.num_rows != footer.num_rows or table.num_columns != footer.num_columns:
        raise MalformedInputError(
            f"{path.name}: the footer promised {footer.num_rows} row(s) and "
            f"{footer.num_columns} column(s), the data holds {table.num_rows} and "
            f"{table.num_columns}. A file that disagrees with its own footer "
            "cannot be read reliably."
        )
    return _to_pandas(path, table.replace_schema_metadata(target.metadata), budget, meter.decoded)


def _check_footer(path: Path, footer, budget: int | None) -> None:
    """Row groups must add up to the footer; declared page bytes must fit the budget."""
    groups = [footer.row_group(i) for i in range(footer.num_row_groups)]
    if sum(group.num_rows for group in groups) != footer.num_rows:
        raise MalformedInputError(
            f"{path.name}: the row groups hold a different number of rows than the "
            "footer declares. A file that disagrees with its own footer cannot be "
            "read reliably."
        )
    declared = 0
    for group in groups:
        for j in range(group.num_columns):
            size = group.column(j).total_uncompressed_size
            if size < 0:
                raise MalformedInputError(f"{path.name}: a column chunk declares a negative size.")
            declared += size
    if budget is not None and declared > budget:
        raise decoded_limit_error(path, budget, declared, "declares")


def _measure_dictionary_strings(
    path: Path, reader, columns: list[str], limits: IngestionLimits, budget: int | None, pa
) -> None:
    """First pass over the dictionary-encoded string columns only: indices, never values.

    The footer cannot say what dictionary references expand to, so their total
    decoded size and longest value are measured from the indices before any
    batch is expanded. A small file whose rows all reference one long value is
    refused here, having allocated little more than its indices.
    """
    meter = _Meter(path, limits, budget)
    for batch in reader.iter_batches(batch_size=BATCH_ROWS, columns=columns, use_threads=False):
        for i in range(batch.num_columns):
            lengths = _value_lengths(batch.column(i), pa)
            meter.add(lengths.payload + 8 * len(batch.column(i)))
            meter.field_length(lengths.longest)


def _is_text(pa, kind) -> bool:
    types = pa.types
    return bool(
        types.is_string(kind) or types.is_large_string(kind)
        or types.is_binary(kind) or types.is_large_binary(kind)
    )


def _is_unicode(pa, kind) -> bool:
    return bool(pa.types.is_string(kind) or pa.types.is_large_string(kind))


def _dictionary_string_columns(footer, target, pa) -> list[str]:
    """Top-level string/binary columns stored with a dictionary page in some row group.

    These are read as dictionary indices, so the decoded size of a batch is the
    sum of the referenced values' lengths -- known before anything is expanded.
    """
    encoded: set[str] = set()
    for i in range(footer.num_row_groups):
        group = footer.row_group(i)
        for j in range(group.num_columns):
            chunk = group.column(j)
            if chunk.has_dictionary_page:
                encoded.add(chunk.path_in_schema)
    return [
        field.name for field in target
        if field.name in encoded and _is_text(pa, field.type)
    ]


class _Meter:
    """Running rows and decoded bytes of one read, against the limits."""

    def __init__(self, path: Path, limits: IngestionLimits, budget: int | None) -> None:
        self.path = path
        self.limits = limits
        self.budget = budget
        self.decoded = 0
        self.read_rows = 0
        self._dictionaries: set[tuple[int, ...]] = set()

    def rows(self, count: int, declared: int) -> None:
        self.read_rows += count
        if self.read_rows > declared:
            raise MalformedInputError(
                f"{self.path.name}: the data holds more rows than the footer declares "
                f"({declared}). A file that disagrees with its own footer cannot be read reliably."
            )

    def add(self, size: int) -> None:
        self.decoded += size
        if self.budget is not None and self.decoded > self.budget:
            raise decoded_limit_error(self.path, self.budget, self.decoded, "decodes to at least")

    def column(self, array, target, pa):
        """One batch column, measured; a dictionary read of a string column is expanded last."""
        if pa.types.is_dictionary(array.type) and not pa.types.is_dictionary(target):
            lengths = _value_lengths(array, pa)
            self.add(lengths.payload + 8 * len(array))
            self.field_length(lengths.longest)
            array = _decode_dictionary(array, target)
        elif pa.types.is_dictionary(array.type):
            if _is_text(pa, array.type.value_type):
                self.field_length(_value_lengths(array, pa).longest)
            self.add(array.indices.nbytes)
            # Consecutive batches of one row group share their dictionary; count it once.
            identity = tuple(b.address for b in array.dictionary.buffers() if b is not None)
            if identity not in self._dictionaries:
                self._dictionaries.add(identity)
                self.add(array.dictionary.nbytes)
            return array
        elif _is_text(pa, array.type):
            self.field_length(_longest(array, pa))
        self.add(array.nbytes)
        return array

    def field_length(self, longest: int) -> None:
        limit = self.limits.max_field_length
        if limit is not None and longest > limit:
            raise FieldLengthLimitError(
                f"{self.path.name} exceeds the field length limit ({longest} > {limit}).",
                limit_name="max_field_length", configured_limit=limit,
                observed_value=longest, input_kind=SourceKind.FILE.value,
            )


class _Lengths:
    __slots__ = ("payload", "longest")

    def __init__(self, payload: int, longest: int) -> None:
        self.payload = payload
        self.longest = longest


def _value_lengths(array, pa) -> _Lengths:
    """Bytes and longest value of a dictionary array as referenced row by row, without expanding it."""
    import pyarrow.compute as pc

    dictionary = array.dictionary
    taken_bytes = pc.take(pc.binary_length(dictionary), array.indices)
    payload = pc.sum(taken_bytes).as_py() or 0
    if _is_unicode(pa, dictionary.type):
        longest = pc.max(pc.take(pc.utf8_length(dictionary), array.indices)).as_py() or 0
    else:
        longest = pc.max(taken_bytes).as_py() or 0
    return _Lengths(int(payload), int(longest))


def _longest(array, pa) -> int:
    import pyarrow.compute as pc

    measure = pc.utf8_length if _is_unicode(pa, array.type) else pc.binary_length
    return int(pc.max(measure(array)).as_py() or 0)


def _decode_dictionary(array, target):
    """Expand a measured dictionary column to the type the file declares."""
    decoded = array.dictionary_decode()
    return decoded if decoded.type == target else decoded.cast(target)


def _to_pandas(path: Path, table, budget: int | None, decoded: int) -> pd.DataFrame:
    try:
        return table.to_pandas()
    except MemoryError as error:
        raise memory_limit_error(path, budget, decoded) from error


# --------------------------------------------------------------------------- #
# Feather: the schema, then every message's declared rows and sizes
# --------------------------------------------------------------------------- #


def _feather_frame(path: Path, pa, limits: IngestionLimits) -> pd.DataFrame:
    data = pa.py_buffer(read_snapshot(path, limits))
    budget = decoded_budget(limits)
    try:
        reader = pa.ipc.open_file(pa.BufferReader(data))
    except MemoryError as error:
        raise memory_limit_error(path, budget, 0) from error
    except (pa.lib.ArrowException, OSError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable Feather file ({type(error).__name__})."
        ) from None
    names = reader.schema.names
    _check_names(path, names)
    if limits.max_columns is not None and len(names) > limits.max_columns:
        raise ColumnLimitError(
            f"Feather file exceeds the column limit ({len(names)} > {limits.max_columns}).",
            limit_name="max_columns", configured_limit=limits.max_columns,
            observed_value=len(names), input_kind=SourceKind.FILE.value,
        )

    # The IPC file format is the stream format behind an 8-byte magic: the
    # messages measured here are exactly the ones decoded below.
    stream = data.slice(8)
    try:
        scan = scan_ipc_stream(pa.ipc.MessageReader.open_stream(pa.BufferReader(stream)))
    except (IpcFormatError, pa.lib.ArrowException, OSError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable Feather file ({type(error).__name__})."
        ) from None
    if scan.record_batches != reader.num_record_batches:
        raise MalformedInputError(
            f"{path.name}: the footer lists {reader.num_record_batches} record batch(es), "
            f"the stream holds {scan.record_batches}. A file that disagrees with its own "
            "footer cannot be read reliably."
        )
    _check_shape(path, scan.rows, len(names), limits)
    if budget is not None and scan.decoded_bytes > budget:
        raise decoded_limit_error(path, budget, scan.decoded_bytes, "declares")

    meter = _Meter(path, limits, budget)
    batches = []
    try:
        for batch in pa.ipc.open_stream(pa.BufferReader(stream)):
            meter.rows(batch.num_rows, scan.rows)
            for i in range(batch.num_columns):
                meter.column(batch.column(i), batch.schema.field(i).type, pa)
            batches.append(batch)
        table = pa.Table.from_batches(batches, schema=reader.schema)
    except IngestionError:
        raise
    except MemoryError as error:
        raise memory_limit_error(path, budget, meter.decoded) from error
    except (pa.lib.ArrowException, OSError, ValueError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable Feather file ({type(error).__name__})."
        ) from None
    if table.num_rows != scan.rows:
        raise MalformedInputError(
            f"{path.name}: the messages declare {scan.rows} row(s), the data holds "
            f"{table.num_rows}. A file that disagrees with itself cannot be read reliably."
        )
    return _to_pandas(path, table, budget, meter.decoded)


# --------------------------------------------------------------------------- #
# The shape budgets
# --------------------------------------------------------------------------- #


def _check_names(path: Path, names: list[str]) -> None:
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise DuplicateHeadersError(
            f"{path.name} has duplicate column labels ({', '.join(duplicated)}). "
            "Give each column its own name first."
        )


def _check_shape(path: Path, rows: int, columns: int, limits: IngestionLimits) -> None:
    """Empty, row, column and cell checks against a known logical shape."""
    if rows == 0 or columns == 0:
        raise EmptyInputError(
            f"{path.name} has {rows} row(s) and {columns} column(s); there is no table to load."
        )
    if limits.max_rows is not None and rows > limits.max_rows:
        raise RowLimitError(
            f"{path.name} exceeds the row limit ({rows} > {limits.max_rows}).",
            limit_name="max_rows", configured_limit=limits.max_rows,
            observed_value=rows, input_kind=SourceKind.FILE.value,
        )
    if limits.max_columns is not None and columns > limits.max_columns:
        raise ColumnLimitError(
            f"{path.name} exceeds the column limit ({columns} > {limits.max_columns}).",
            limit_name="max_columns", configured_limit=limits.max_columns,
            observed_value=columns, input_kind=SourceKind.FILE.value,
        )
    if limits.max_cells is not None and _cells_exceed(rows, columns, limits.max_cells):
        cells = rows * columns
        raise CellLimitError(
            f"{path.name} exceeds the cell limit ({cells} > {limits.max_cells}).",
            limit_name="max_cells", configured_limit=limits.max_cells,
            observed_value=cells, input_kind=SourceKind.FILE.value,
        )
