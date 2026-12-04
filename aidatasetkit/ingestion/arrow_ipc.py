"""What an Arrow IPC (Feather v2) stream declares, measured before anything is decompressed.

pyarrow decompresses a record batch whole when it is read, and nothing in its
Python API reports a batch's row count or decoded size beforehand. The sizes
are in the message metadata, though: each record-batch message is a small
flatbuffer giving the batch's row count and the offset and length of every
body buffer, and each compressed buffer starts with an 8-byte little-endian
length -- the size Arrow allocates to decompress it (``-1`` when the buffer is
stored uncompressed). :func:`scan_ipc_stream` walks the stream's messages with
:class:`pyarrow.ipc.MessageReader` -- which reads metadata and the still
compressed body, nothing more -- and parses just those fields, with every
offset bounds-checked, so the row and decoded-byte budgets can be enforced
before a single buffer is inflated.

The flatbuffer layout read here is ``Message.fbs`` / ``Schema.fbs`` of the
Arrow columnar format (stable since format version 1.0):

* ``Message``: field 1 ``header_type`` (ubyte), field 2 ``header`` (table);
* ``RecordBatch``: field 0 ``length`` (long), field 2 ``buffers``
  (vector of 16-byte structs ``{offset: long, length: long}``),
  field 3 ``compression`` (table; present means compressed buffers);
* ``DictionaryBatch``: field 1 ``data`` (a ``RecordBatch``).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from aidatasetkit.core.exceptions import MalformedInputError

__all__ = ["IpcScan", "IpcFormatError", "scan_ipc_stream"]

_SCHEMA = 1
_DICTIONARY_BATCH = 2
_RECORD_BATCH = 3


class IpcFormatError(MalformedInputError, ValueError):
    """The stream's metadata cannot be read as the Arrow IPC format.

    A :class:`~aidatasetkit.core.exceptions.MalformedInputError` (R3-B), and
    still a ``ValueError`` for callers that caught it as one.
    """


@dataclass(frozen=True, slots=True)
class IpcScan:
    """What the stream declares.

    Attributes:
        record_batches: Record-batch messages in the stream.
        rows: Sum of the record batches' declared lengths.
        decoded_bytes: Bytes the body buffers occupy once decompressed, record
            and dictionary batches together.
    """

    record_batches: int
    rows: int
    decoded_bytes: int


class _Flat:
    """Bounds-checked reads from one flatbuffer."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def _unpack(self, fmt: str, at: int) -> int:
        if at < 0 or at + struct.calcsize(fmt) > len(self.data):
            raise IpcFormatError("an offset points outside the message metadata")
        return int(struct.unpack_from(fmt, self.data, at)[0])

    def root(self) -> int:
        return self._unpack("<I", 0)

    def _field(self, table: int, index: int) -> int | None:
        vtable = table - self._unpack("<i", table)
        size = self._unpack("<H", vtable)
        slot = 4 + 2 * index
        if slot + 2 > size:
            return None
        offset = self._unpack("<H", vtable + slot)
        return None if offset == 0 else table + offset

    def scalar(self, table: int, index: int, fmt: str, default: int) -> int:
        at = self._field(table, index)
        return default if at is None else self._unpack(fmt, at)

    def table(self, table: int, index: int) -> int | None:
        at = self._field(table, index)
        return None if at is None else at + self._unpack("<I", at)

    def structs(self, table: int, index: int, width: int) -> list[int]:
        at = self.table(table, index)
        if at is None:
            return []
        count = self._unpack("<I", at)
        if at + 4 + count * width > len(self.data):
            raise IpcFormatError("a vector runs past the message metadata")
        return [at + 4 + i * width for i in range(count)]


def _batch(flat: _Flat, batch: int, body: bytes) -> tuple[int, int]:
    """A RecordBatch table's declared rows and decoded buffer bytes."""
    rows = flat.scalar(batch, 0, "<q", 0)
    compressed = flat.table(batch, 3) is not None
    decoded = 0
    for entry in flat.structs(batch, 2, 16):
        offset = flat._unpack("<q", entry)
        length = flat._unpack("<q", entry + 8)
        if rows < 0 or offset < 0 or length < 0 or offset + length > len(body):
            raise IpcFormatError("a body buffer lies outside the message body")
        if not compressed or length == 0:
            decoded += length
            continue
        if length < 8:
            raise IpcFormatError("a compressed buffer is shorter than its length prefix")
        declared = struct.unpack_from("<q", body, offset)[0]
        if declared == -1:
            decoded += length - 8
        elif declared < 0:
            raise IpcFormatError("a compressed buffer declares a negative length")
        else:
            decoded += declared
    return rows, decoded


def scan_ipc_stream(messages) -> IpcScan:
    """Measure a stream from a :class:`pyarrow.ipc.MessageReader`. Decompresses nothing.

    Raises:
        IpcFormatError: The metadata is not readable as Arrow IPC.
    """
    batches = rows = decoded = 0
    while True:
        try:
            message = messages.read_next_message()
        except StopIteration:
            break
        flat = _Flat(message.metadata.to_pybytes())
        body = b"" if message.body is None else message.body.to_pybytes()
        root = flat.root()
        kind = flat.scalar(root, 1, "<B", 0)
        header = flat.table(root, 2)
        if kind == _SCHEMA:
            continue
        if header is None or kind not in (_DICTIONARY_BATCH, _RECORD_BATCH):
            raise IpcFormatError(f"unexpected message type {kind} in a table stream")
        if kind == _DICTIONARY_BATCH:
            data = flat.table(header, 1)
            if data is None:
                raise IpcFormatError("a dictionary batch carries no data")
            decoded += _batch(flat, data, body)[1]
            continue
        batch_rows, batch_bytes = _batch(flat, header, body)
        batches += 1
        rows += batch_rows
        decoded += batch_bytes
    return IpcScan(record_batches=batches, rows=rows, decoded_bytes=decoded)
