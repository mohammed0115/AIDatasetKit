"""Reading Excel workbooks (.xlsx): one worksheet, through openpyxl.

openpyxl is an optional dependency -- the ``excel`` extra -- so importing this
module never imports it; the import happens when an ``.xlsx`` file is actually
read, and its absence is a :class:`MissingDependencyError` naming the extra,
not a traceback.

An Excel workbook is not one table; it is a file of worksheets. So the rules
here are strict where the delimited and JSON readers are:

- The file must be a real ``.xlsx`` (a ZIP with an ``xl/workbook.xml`` member)
  that openpyxl can open. Anything else -- including an old-format ``.xls`` or
  a corrupt archive -- is :class:`MalformedInputError`, never a bare openpyxl
  or zip error.
- A workbook carrying VBA macros (an ``xl/vbaProject.bin`` member) is refused:
  a ``.xlsx`` is a data container, and macro-enabled content is out of the
  trust this library extends to an input file.
- Eligible relations are worksheets, including hidden and very-hidden ones.
  Chartsheets are not worksheets and never count as a second table.
- A workbook with more than one eligible worksheet is ambiguous: choosing a
  sheet would be a guess. Pass ``sheet=`` to name the one to read. The name is
  matched exactly. One eligible worksheet is selected automatically.
- Every successful read records that worksheet as ``source_selector`` with
  ``kind`` ``sheet`` and the exact title.
- The first row of the sheet is the header. Duplicate header cells are refused
  (``DuplicateHeadersError``), and an empty cell in the header is named
  ``column_<position>`` (1-based), with a load warning, as in every reader.
- Formulas are read as their cached values (``data_only=True``); a formula
  whose value was never computed reads as missing, which the profiling layer
  reports like any other missing cell. The formula text is never executed.
- The file is read once into memory (within ``max_source_bytes``) and every
  later step works on that snapshot. Before openpyxl inflates anything, the
  archive is measured: duplicate member names are refused, the members'
  declared uncompressed sizes must fit the archive budget, and a large member
  may not declare a bomb-like compression ratio (:mod:`.decoded`). Python's
  ``zipfile`` never inflates a member past its declared size and checks its
  CRC, so the declaration is an upper bound, not a hint.
- The shared string table is counted before openpyxl loads it (R5-A): openpyxl
  holds every entry as a Python string, several times the XML it came from, so
  a table with more entries than ``max_cells`` is refused with
  :class:`CellLimitError`. A table carrying a DTD is refused as malformed: OPC
  parts may not declare one, and an entity could hide entries from the count.
- The text the streamed cells hold is measured as it arrives (R5-A). One shared
  string referenced from many cells is one string in the archive but a copy per
  cell in the frame; the total may not pass the cell-text budget (the archive
  budget, :mod:`.decoded`), or the load is a :class:`DecodedSizeLimitError`.
- The worksheet's ``<dimension>`` element is never trusted for what is read: it
  is the file's own claim about itself, and a forged one would truncate rows or
  columns, invent a limit breach, or make a full sheet look empty. The cells
  are streamed from the sheet XML, and the row, column, cell and field-length
  budgets are enforced on what is actually streamed, row by row, before the
  next row is parsed and before a DataFrame is built. Rows out of order, a row
  repeated, or a cell repeated within a row are refused rather than resolved.
  When a declared dimension disagrees with the cells, the load says so in its
  warnings. An unselected worksheet is not measured against the logical limits.
"""

from __future__ import annotations

import importlib.util
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import (
    CellLimitError,
    ColumnLimitError,
    DecodedSizeLimitError,
    DuplicateHeadersError,
    EmptyInputError,
    FieldLengthLimitError,
    IngestionError,
    InvalidIngestionOptionsError,
    MalformedInputError,
    MissingDependencyError,
    RowLimitError,
)
from aidatasetkit.ingestion.decoded import (
    MAX_COMPRESSION_RATIO,
    RATIO_FLOOR_BYTES,
    archive_budget,
    cell_text_budget,
    cell_text_limit_error,
    decoded_limit_error,
    memory_limit_error,
    read_snapshot,
    text_length,
)
from aidatasetkit.ingestion.text_values import (
    blank_header_note,
    check_blank_collisions,
    resolve_header,
)
from aidatasetkit.ingestion.types import (
    IngestionLimits,
    LoadOptions,
    SourceKind,
    SourceSelector,
    TableFormat,
    _cells_exceed,
)

__all__ = ["read_excel"]


def read_excel(
    path: Path,
    fmt: TableFormat,
    options: LoadOptions,
    limits: IngestionLimits,
    sheet: "str | None" = None,
) -> tuple[pd.DataFrame, SourceSelector, tuple[str, ...]]:
    """The frame held by one worksheet of an .xlsx file, which worksheet, and notes.

    Raises:
        InvalidIngestionOptionsError, MissingDependencyError, EmptyInputError,
        MalformedInputError, DuplicateHeadersError, RowLimitError,
        ColumnLimitError, CellLimitError, FieldLengthLimitError,
        FileSizeLimitError, ResourceLimitError (decoded-size budget,
        compression ratio, memory).
    """
    if not isinstance(sheet, str) and sheet is not None:
        raise InvalidIngestionOptionsError(
            f"sheet must name a worksheet, got {type(sheet).__name__}."
        )
    if not options.is_default:
        raise InvalidIngestionOptionsError(
            "LoadOptions (encoding, delimiter, header) apply to text files; "
            f"{path.name} is an Excel file, which describes itself."
        )
    _openpyxl(path)
    wb = _open(path, read_snapshot(path, limits), limits)
    try:
        ws = _choose_sheet(path, wb, sheet)
        rows, notes = _rows(path, wb, ws, limits)
    finally:
        wb.close()
    frame, header_notes = _bounded_frame(path, rows, limits)
    return frame, _sheet_selector(sheet, ws), notes + header_notes


def _openpyxl(path: Path):
    """Import openpyxl, or refuse naming the extra that provides it."""
    try:
        spec = importlib.util.find_spec("openpyxl")
    except ImportError:
        spec = None
    if spec is None:
        raise MissingDependencyError(
            "Reading .xlsx files needs openpyxl, which is not installed. It is "
            "an optional dependency: pip install 'aidatasetkit[excel]'."
        )


def _open(path: Path, data: bytes, limits: IngestionLimits):
    """The workbook, after the archive is shown to be a macro-free xlsx within budget."""
    import openpyxl

    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise MalformedInputError(
            f"{path.name} is not a readable .xlsx file (not a ZIP archive)."
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, EOFError) as error:
        raise MalformedInputError(
            f"{path.name} is not a readable .xlsx file ({type(error).__name__})."
        ) from None
    names = [member.filename for member in members]
    if len(set(names)) != len(names):
        raise MalformedInputError(
            f"{path.name} names an archive member more than once. Which copy a reader "
            "uses is undefined, so the workbook cannot be read reliably."
        )
    if "xl/workbook.xml" not in names:
        raise MalformedInputError(
            f"{path.name} is not a readable .xlsx file (no workbook part)."
        )
    if "xl/vbaProject.bin" in names:
        raise MalformedInputError(
            f"{path.name} carries VBA macros. A .xlsx is a data container; "
            "macro-enabled content is refused. Save the data as a plain .xlsx."
        )
    _check_archive_budget(path, members, limits)
    _check_shared_strings(path, data, limits)
    try:
        return openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except MemoryError as error:
        raise memory_limit_error(path, archive_budget(limits), 0) from error
    except Exception as error:
        raise MalformedInputError(
            f"{path.name} is not a readable .xlsx file ({type(error).__name__})."
        ) from None


def _check_archive_budget(path: Path, members: list[zipfile.ZipInfo], limits: IngestionLimits) -> None:
    """Declared uncompressed sizes against the archive budget, then each large member's ratio.

    ``zipfile`` stops inflating a member at its declared ``file_size`` and then
    checks the CRC, so these declarations bound what openpyxl can be handed.
    """
    budget = archive_budget(limits)
    if budget is None:
        return
    declared = sum(member.file_size for member in members)
    if declared > budget:
        raise decoded_limit_error(path, budget, declared, "declares")
    for member in members:
        size = member.file_size
        if size > RATIO_FLOOR_BYTES and size > MAX_COMPRESSION_RATIO * max(member.compress_size, 1):
            ratio = size // max(member.compress_size, 1)
            raise DecodedSizeLimitError(
                f"{path.name}: an archive member declares {size} bytes from "
                f"{member.compress_size} compressed (ratio {ratio}, limit "
                f"{MAX_COMPRESSION_RATIO}). That is the shape of a decompression bomb, "
                "not of spreadsheet XML, so it is refused before being inflated.",
                limit_name="max_compression_ratio",
                configured_limit=MAX_COMPRESSION_RATIO,
                observed_value=ratio,
                input_kind=SourceKind.FILE.value,
            )


#: A start tag of a shared-string entry, any namespace prefix. Counting is a
#: superset of what openpyxl collects (it also matches inside comments or
#: CDATA), so an error in the count can only refuse earlier, never later.
_SI_TAG = re.compile(rb"<(?:[A-Za-z_][\w.\-]*:)?si[\s/>]")
_DTD = re.compile(rb"<!(?:DOCTYPE|ENTITY)", re.IGNORECASE)
_SCAN_CHUNK = 1 << 20
_SCAN_OVERLAP = 64  # longer than any tag prefix the patterns need to see whole


def _shared_strings_part(archive: zipfile.ZipFile) -> "str | None":
    """The member openpyxl will read as the shared string table, found as openpyxl finds it."""
    from openpyxl.packaging.manifest import Manifest
    from openpyxl.xml.constants import ARC_CONTENT_TYPES, SHARED_STRINGS
    from openpyxl.xml.functions import fromstring

    try:
        package = Manifest.from_tree(fromstring(archive.read(ARC_CONTENT_TYPES)))
        part = package.find(SHARED_STRINGS)
    except Exception:
        return None  # openpyxl fails on the same manifest; it reports malformed
    if part is None:
        return None
    return str(part.PartName)[1:]


def _check_shared_strings(path: Path, data: bytes, limits: IngestionLimits) -> None:
    """Count the shared string table before openpyxl holds all of it in memory.

    The member is inflated in bounded chunks (``zipfile`` stops at the declared
    size, which the archive budget has already accepted), so the scan itself
    needs constant memory.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name = _shared_strings_part(archive)
        if name is None or name not in archive.NameToInfo:
            return
        entries = 0
        tail = b""
        try:
            with archive.open(name) as member:
                while True:
                    chunk = member.read(_SCAN_CHUNK)
                    if not chunk:
                        break
                    window = tail + chunk
                    if _DTD.search(window):
                        raise MalformedInputError(
                            f"{path.name}: the shared string table declares a DTD. "
                            "Office Open XML parts may not, and an entity could "
                            "expand into entries the size checks never saw."
                        )
                    # A tag is counted in the window where it is first complete: one
                    # that ended inside the carried tail was counted the time before.
                    entries += sum(1 for match in _SI_TAG.finditer(window) if match.end() > len(tail))
                    tail = window[-_SCAN_OVERLAP:]
                    _check_shared_string_count(path, entries, limits)
        except IngestionError:
            raise
        except MemoryError as error:
            raise memory_limit_error(path, archive_budget(limits), 0) from error
        except Exception as error:
            raise MalformedInputError(
                f"{path.name} is not a readable .xlsx file ({type(error).__name__} "
                "in the shared string table)."
            ) from None


def _check_shared_string_count(path: Path, entries: int, limits: IngestionLimits) -> None:
    if limits.max_cells is not None and entries > limits.max_cells:
        raise CellLimitError(
            f"{path.name}: the shared string table holds more than {limits.max_cells} "
            f"entries ({entries} counted so far), more than the cell limit lets a sheet "
            "use. openpyxl would hold every entry in memory before any cell is read, so "
            "the workbook is refused first.",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=entries,
            input_kind=SourceKind.FILE.value,
        )


def _eligible_worksheets(wb) -> list:
    """Worksheets only. Hidden and veryHidden stay eligible. Chartsheets do not."""
    return [ws for ws in wb.worksheets if _worksheet_is_eligible(ws)]


def _worksheet_is_eligible(ws) -> bool:
    state = getattr(ws, "sheet_state", "visible")
    if state == "hidden":
        return True
    if state == "veryHidden":
        return True
    return True


def _choose_sheet(path: Path, wb, sheet: "str | None"):
    """The one worksheet to read: named, or the only one, else refused as ambiguous."""
    eligible = _eligible_worksheets(wb)
    names = [ws.title for ws in eligible]
    if sheet is not None:
        return _named_worksheet(path, wb, eligible, names, sheet)
    if len(names) == 0:
        raise EmptyInputError(
            f"{path.name} has no worksheet; there is no table to load."
        )
    if len(names) == 1:
        return eligible[0]
    raise MalformedInputError(
        f"{path.name} has {len(names)} sheets ({', '.join(names)}). Choosing one "
        "would be a guess; pass sheet= to name it."
    )


def _named_worksheet(path: Path, wb, eligible, names: list[str], sheet: str):
    """Exact title match. No case folding, trimming, or Unicode normalization."""
    for ws in eligible:
        if ws.title == sheet:
            return ws
    for chart in wb.chartsheets:
        if chart.title == sheet:
            raise MalformedInputError(
                f"{path.name} has no sheet named {sheet!r}. "
                f"{sheet!r} is a chartsheet, not a worksheet."
            )
    raise MalformedInputError(
        f"{path.name} has no sheet named {sheet!r}. Sheets: {', '.join(names)}."
    )


def _sheet_selector(requested: "str | None", chosen) -> SourceSelector:
    """The worksheet that was actually read, for evidence and config identity."""
    recorded = chosen.title
    if requested is None:
        recorded = chosen.title  # automatic selection is recorded too
    return SourceSelector(kind="sheet", name=recorded)


#: The format's own maxima (ECMA-376): a row or column index past these is not a
#: spreadsheet coordinate, whatever limits the caller has disabled.
_SPEC_MAX_ROWS = 1_048_576
_SPEC_MAX_COLUMNS = 16_384


def _rows(
    path: Path, wb, ws, limits: IngestionLimits
) -> tuple[list[tuple[Any, ...]], tuple[str, ...]]:
    """Every row of the worksheet, streamed from its XML and measured as it arrives.

    The ``<dimension>`` element is not consulted for what to read. openpyxl's
    read-only ``iter_rows`` stops at the declared extent and silently skips a
    row whose index goes backwards, so the sheet XML is streamed through
    openpyxl's own cell parser instead, keeping its handling of shared strings,
    inline strings, booleans, numbers and dates.
    """
    from openpyxl.worksheet._reader import WorkSheetParser

    rows: list[tuple[Any, ...]] = []
    width = 0
    expected = 1
    text = 0
    text_budget = cell_text_budget(limits)
    try:
        with ws._get_source() as source:
            parser = WorkSheetParser(
                source,
                ws._shared_strings,
                data_only=wb.data_only,
                epoch=wb.epoch,
                date_formats=wb._date_formats,
                timedelta_formats=getattr(wb, "_timedelta_formats", set()),
            )
            for index, cells in parser.parse():
                if index < expected or index > _SPEC_MAX_ROWS:
                    raise MalformedInputError(
                        f"{path.name}: sheet row {index} follows row {expected - 1}. Rows "
                        "out of order, repeated, or outside the sheet cannot be read reliably."
                    )
                _check_rows(path, index, limits)
                values = _row_values(path, index, cells, limits)
                text += text_length(values)
                if text_budget is not None and text > text_budget:
                    raise cell_text_limit_error(path, text_budget, text)
                width = max(width, len(values))
                _check_width(path, index, width, limits)
                rows.extend(() for _ in range(expected, index))
                rows.append(values)
                expected = index + 1
    except IngestionError:
        raise
    except MemoryError as error:
        raise memory_limit_error(path, archive_budget(limits), 0) from error
    except Exception as error:
        raise MalformedInputError(
            f"{path.name} is not a readable .xlsx file ({type(error).__name__} in the sheet data)."
        ) from None

    if not any(value is not None for row in rows for value in row):
        raise EmptyInputError(f"{path.name} has no data; there is no table to load.")
    padded = [row + (None,) * (width - len(row)) for row in rows]
    return padded, _dimension_note(path, ws, len(rows), width)


def _row_values(path: Path, index: int, cells: list[dict], limits: IngestionLimits) -> tuple[Any, ...]:
    """One row's values by column position; gaps are missing cells."""
    values: list[Any] = []
    last = 0
    for cell in cells:
        column = cell["column"]
        if cell["row"] != index or column <= last or column > _SPEC_MAX_COLUMNS:
            raise MalformedInputError(
                f"{path.name}: sheet row {index} holds a cell out of order, repeated, or "
                "belonging to another row. Which value is meant cannot be decided."
            )
        value = cell["value"]
        if limits.max_field_length is not None and _over_field_length(value, limits.max_field_length):
            raise _field_length_error(path, len(value), limits.max_field_length)
        values.extend([None] * (column - last - 1))
        values.append(value)
        last = column
    return tuple(values)


def _check_rows(path: Path, rows: int, limits: IngestionLimits) -> None:
    """``rows`` counts the header, so the data rows are one fewer."""
    if limits.max_rows is not None and rows - 1 > limits.max_rows:
        raise RowLimitError(
            f"{path.name} exceeds the row limit ({rows - 1} data rows > {limits.max_rows}).",
            limit_name="max_rows", configured_limit=limits.max_rows,
            observed_value=rows - 1, input_kind=SourceKind.FILE.value,
        )


def _check_width(path: Path, rows: int, columns: int, limits: IngestionLimits) -> None:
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


def _dimension_note(path: Path, ws, rows: int, columns: int) -> tuple[str, ...]:
    """Disclose a declared extent that the cells contradict. Absence is valid and silent."""
    declared_rows, declared_columns = ws.max_row, ws.max_column
    if declared_rows is None or declared_columns is None:
        return ()
    if (declared_rows, declared_columns) == (rows, columns):
        return ()
    return (
        f"The worksheet's declared dimension ({declared_rows} row(s) x {declared_columns} "
        f"column(s)) disagrees with its cells ({rows} row(s) x {columns} column(s)). "
        "Every cell was read; the declaration was ignored.",
    )


def _field_length_error(path: Path, length: int, limit: int) -> FieldLengthLimitError:
    return FieldLengthLimitError(
        f"{path.name} exceeds the field length limit ({length} > {limit}).",
        limit_name="max_field_length",
        configured_limit=limit,
        observed_value=length,
        input_kind=SourceKind.FILE.value,
    )


def _over_field_length(value: Any, limit: int) -> bool:
    """True when a textual or binary cell exceeds the limit.

    Numbers, booleans and datetimes are not measured by turning them into text.
    """
    if isinstance(value, str) or isinstance(value, (bytes, bytearray)):
        return len(value) > limit
    return False


def _reject_long_fields(path: Path, rows: list[tuple[Any, ...]], limits: IngestionLimits) -> None:
    """Refuse an oversized selected cell before a DataFrame is built."""
    if limits.max_field_length is None:
        return
    limit = limits.max_field_length
    for row in rows:
        for value in row:
            if _over_field_length(value, limit):
                raise _field_length_error(path, len(value), limit)


def _bounded_frame(
    path: Path, rows: list[tuple[Any, ...]], limits: IngestionLimits
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """:func:`_frame`, with running out of memory reported as a resource refusal.

    The cell-text budget bounds what the frame holds, not what pandas and Arrow
    allocate while building it (a string buffer grows by doubling). Under an OS
    memory cap that can still fail; it is a resource limit, not a raw
    ``MemoryError`` or ``ArrowMemoryError`` (R5-A).
    """
    try:
        return _frame(path, rows)
    except MemoryError as error:
        raise memory_limit_error(path, cell_text_budget(limits), 0) from error


def _frame(path: Path, rows: list[tuple[Any, ...]]) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Header + data rows -> a frame, and a note naming blank header cells.

    The first row is the header. A blank header cell names its column
    ``column_<position>`` (1-based), as every reader does (R6-fix, NEW-R6-002).
    """
    if not rows:
        raise EmptyInputError(f"{path.name} has no rows; there is no table to load.")
    header = list(rows[0])
    data = list(rows[1:])
    # A blank data row is a row of missing cells, not a row to drop: the
    # stream counted it, and omitting it would be a silent shorter table. A
    # header with no data rows is the same empty input every other reader refuses.
    if not data:
        raise EmptyInputError(
            f"{path.name} has a header row and no data rows; there is nothing to audit."
        )

    names, blanks = resolve_header(header)
    check_blank_collisions(path.name, names, blanks)
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise DuplicateHeadersError(
                f"{path.name} repeats the column label {name!r}. Give each column "
                "its own name first."
            )
        seen.add(name)
    return pd.DataFrame(data, columns=names), blank_header_note(blanks)
