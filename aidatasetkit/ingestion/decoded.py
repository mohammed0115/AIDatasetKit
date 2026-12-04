"""Decoded-size budgets for compressed binary inputs (.xlsx, Parquet, Feather).

``max_source_bytes`` bounds what is on disk. A compressed container can declare
far more than that once inflated: an ``.xlsx`` is a ZIP archive of XML, and a
Parquet or Arrow IPC file can hold zstd pages and dictionary references that
expand a few hundred bytes into hundreds of megabytes. This module derives the
decoded budgets from the one limit the caller already sets, so raising
``max_source_bytes`` raises them in proportion and ``None`` disables them:

* **Archive budget** (``.xlsx``): the members' declared uncompressed sizes may
  total at most :data:`ARCHIVE_EXPANSION` x ``max_source_bytes``. XML markup is
  verbose, so this budget is larger than the payload budget below.
* **Compression ratio** (``.xlsx``): a member larger than
  :data:`RATIO_FLOOR_BYTES` may not declare more than
  :data:`MAX_COMPRESSION_RATIO` x its compressed size. Spreadsheet XML written
  by Excel or openpyxl compresses about 7-15x; a deflate bomb about 1000x.
* **Payload budget** (Parquet, Feather): the decoded Arrow payload may total at
  most :data:`DECODED_EXPANSION` x ``max_source_bytes``.

These are limits on what the file *declares* and on what is measured while it
is read in bounded steps. They are not a hard ceiling on the process's memory:
the native readers (zlib, expat, Arrow) allocate on their own, and the pandas
frame built afterwards has its own overhead. A run on untrusted input that
needs a hard ceiling belongs in a process with an OS memory limit.

The bytes are read once, through :func:`read_snapshot`, so the bytes measured
are the bytes parsed even if the path is rewritten in between.
"""

from __future__ import annotations

from pathlib import Path

from aidatasetkit.core.exceptions import (
    DecodedSizeLimitError,
    FileSizeLimitError,
    ResourceLimitError,
)
from aidatasetkit.ingestion.types import IngestionLimits, SourceKind

__all__ = [
    "ARCHIVE_EXPANSION",
    "DECODED_EXPANSION",
    "MAX_COMPRESSION_RATIO",
    "RATIO_FLOOR_BYTES",
    "archive_budget",
    "decoded_budget",
    "decoded_limit_error",
    "memory_limit_error",
    "read_snapshot",
]

#: ``.xlsx`` members may declare at most this many times ``max_source_bytes`` in total.
ARCHIVE_EXPANSION = 8

#: Parquet/Feather decoded payload may total at most this many times ``max_source_bytes``.
DECODED_EXPANSION = 4

#: The largest uncompressed/compressed ratio a large ``.xlsx`` member may declare.
MAX_COMPRESSION_RATIO = 100

#: Members up to this many uncompressed bytes are not ratio-checked: tiny parts
#: of ordinary workbooks compress far better than their content ever could.
RATIO_FLOOR_BYTES = 1024 * 1024


def archive_budget(limits: IngestionLimits) -> int | None:
    """Total declared uncompressed bytes an ``.xlsx`` archive may hold, or ``None``."""
    if limits.max_source_bytes is None:
        return None
    return ARCHIVE_EXPANSION * limits.max_source_bytes


def decoded_budget(limits: IngestionLimits) -> int | None:
    """Decoded Arrow payload bytes a Parquet or Feather file may produce, or ``None``."""
    if limits.max_source_bytes is None:
        return None
    return DECODED_EXPANSION * limits.max_source_bytes


def decoded_limit_error(
    path: Path, budget: int, observed: int, what: str
) -> DecodedSizeLimitError:
    """The refusal for a declared or measured decoded size over the budget."""
    return DecodedSizeLimitError(
        f"{path.name} {what} {observed} decoded bytes, over the budget of {budget} "
        "(a fixed multiple of max_source_bytes). It is refused before being "
        "inflated; raise max_source_bytes to accept larger decoded content.",
        limit_name="max_decoded_bytes",
        configured_limit=budget,
        observed_value=observed,
        input_kind=SourceKind.FILE.value,
    )


def memory_limit_error(path: Path, budget: int | None, observed: int) -> ResourceLimitError:
    """The refusal when a native reader runs out of memory while decoding.

    ``configured_limit`` is the decoded budget in force (0 when disabled) and
    ``observed_value`` the decoded bytes measured before the failure.
    """
    return ResourceLimitError(
        f"{path.name} could not be decoded within the available memory after "
        f"{observed} decoded bytes. The file is refused as too large to read, not "
        "as malformed.",
        limit_name="memory",
        configured_limit=0 if budget is None else budget,
        observed_value=observed,
        input_kind=SourceKind.FILE.value,
    )


_SNAPSHOT_CHUNK = 1 << 20  # bytes per read in read_snapshot


def read_snapshot(path: Path, limits: IngestionLimits) -> bytes:
    """The file's bytes, read once through one handle, within ``max_source_bytes``.

    The loader has already compared ``stat().st_size`` with the limit; a file
    that grew since then is refused here instead of being read past it.
    """
    cap = limits.max_source_bytes
    with open(path, "rb") as handle:
        if cap is None:
            data = handle.read()
        else:
            # Read in bounded chunks: ``read(cap + 1)`` would have CPython
            # allocate a cap-sized buffer up front (64 MiB by default) for
            # every file, however small.
            chunks: list[bytes] = []
            total = 0
            while total <= cap:
                chunk = handle.read(min(_SNAPSHOT_CHUNK, cap + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            data = b"".join(chunks)
    if cap is not None and len(data) > cap:
        raise FileSizeLimitError(
            f"{path.name} exceeds the source byte limit (more than {cap} bytes).",
            limit_name="max_source_bytes",
            configured_limit=cap,
            observed_value=len(data),
            input_kind=SourceKind.FILE.value,
        )
    return data
