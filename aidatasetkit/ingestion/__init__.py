"""Ingestion: the one authority that turns a source into a table.

:func:`load_table` accepts a ``.csv``, ``.tsv``, ``.json``, ``.jsonl``,
``.ndjson``, ``.parquet``, ``.feather``, ``.arrow``, ``.xlsx``, ``.xls``, ``.sqlite`` or
``.sqlite3`` path, a pandas DataFrame, a list or tuple of records, or another
synchronous iterable of mappings, and returns a
:class:`LoadedTable` -- the frame and typed :class:`LoadMetadata` about how it
was read -- or raises an :class:`~aidatasetkit.core.exceptions.IngestionError`.
Every input is either read correctly or refused; nothing is read into a wrong
table without a word.

Not here, on purpose: profiling, quality checks, training, network access,
scraping, and every format other than CSV, TSV, JSON, JSONL, Parquet, Feather,
Excel ``.xlsx`` and ``.xls`` and local SQLite. An Excel file contributes one eligible
worksheet, and that worksheet's exact name is the ``sheet`` selector. A SQLite
file is one ordinary table, opened
read-only; views, virtual tables, ``sqlite_*`` tables and caller SQL are
refused. Encodings are never guessed, and load does not convert date
text. Chunked profiling of a CSV or TSV file is a separate opt-in,
:func:`aidatasetkit.profiling.profile_delimited_chunks`, and is not what
:func:`load_table` does. Finite resource limits are enforced by
:func:`load_table` before analysis. A synchronous iterable of mappings is
consumed once, at most one pull past ``max_records``, and materialized as
records. Generators are closed afterwards. Async iterables, a bare mapping,
``bytearray``, ``set``, ``frozenset`` and ``range`` are refused. The facade
still accepts a DataFrame only.

``load_table`` is resolved lazily (PEP 562), so importing the contracts does not
import the parsing modules. It does not avoid pandas: ``aidatasetkit.core`` already
imports it.
"""

from __future__ import annotations

from typing import Any

from aidatasetkit.core.exceptions import (
    AmbiguousDelimiterError,
    DuplicateHeadersError,
    EmptyInputError,
    EncodingError,
    IngestionError,
    InputNotFoundError,
    InvalidIngestionOptionsError,
    MalformedInputError,
    ResourceLimitError,
    FileSizeLimitError,
    RowLimitError,
    ColumnLimitError,
    CellLimitError,
    FieldLengthLimitError,
    RecordLimitError,
    KeyLimitError,
    UnsupportedFormatError,
)
from aidatasetkit.ingestion.formats import SUPPORTED_SUFFIXES, resolve_format
from aidatasetkit.ingestion.structured import FlattenedRecords, FlattenLimits, flatten_records
from aidatasetkit.ingestion.types import (
    DEFAULT_ENCODING,
    SUPPORTED_DELIMITERS,
    SUPPORTED_ENCODINGS,
    DelimiterSource,
    IngestionLimits,
    LoadedTable,
    LoadMetadata,
    LoadOptions,
    SourceKind,
    TableFormat,
)

__all__ = [
    "AmbiguousDelimiterError",
    "DEFAULT_ENCODING",
    "DelimiterSource",
    "IngestionLimits",
    "DuplicateHeadersError",
    "EmptyInputError",
    "EncodingError",
    "IngestionError",
    "InputNotFoundError",
    "InvalidIngestionOptionsError",
    "LoadMetadata",
    "LoadOptions",
    "LoadedTable",
    "MalformedInputError",
    "ResourceLimitError",
    "FileSizeLimitError",
    "FlattenLimits",
    "FlattenedRecords",
    "flatten_records",
    "RowLimitError",
    "ColumnLimitError",
    "CellLimitError",
    "FieldLengthLimitError",
    "RecordLimitError",
    "KeyLimitError",
    "SUPPORTED_DELIMITERS",
    "SUPPORTED_ENCODINGS",
    "SUPPORTED_SUFFIXES",
    "SourceKind",
    "TableFormat",
    "UnsupportedFormatError",
    "load_table",
    "refuse_postgresql",
    "refuse_sqlalchemy",
    "resolve_format",
]


def __getattr__(name: str) -> Any:
    if name == "load_table":
        from aidatasetkit.ingestion.loader import load_table

        return load_table
    if name == "refuse_postgresql":
        from aidatasetkit.ingestion.remote_db import refuse_postgresql

        return refuse_postgresql
    if name == "refuse_sqlalchemy":
        from aidatasetkit.ingestion.remote_db import refuse_sqlalchemy

        return refuse_sqlalchemy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
