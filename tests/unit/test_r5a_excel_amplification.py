"""R5-A: input amplification in .xlsx shared strings and .xls (xlrd), probed and closed.

The probes (``docs/evidence/remediation/R5_A/``) found three amplifications that
the R1-A archive checks do not see, because each stays inside the archive budget:

* **Shared-string fan-out** (.xlsx and .xls). One stored string referenced from
  many cells is one string in the file and one Python object in the rows, but
  pandas 3 copies every reference into its own Arrow string buffer. An 8 KB
  .xlsx (one 1,000,000-character string, 1,000 references) asked for 1 GB and
  ended in a raw ``ArrowMemoryError``. Now the streamed cell text is measured
  against the cell-text budget (the archive budget) and refused with
  ``DecodedSizeLimitError``.
* **Shared-string table size** (.xlsx). openpyxl holds every entry of the table
  as a Python string before a cell is read, about seven times the XML. The
  table is counted first and refused past ``max_cells`` with ``CellLimitError``;
  a table with a DTD is refused as malformed (OPC parts may not declare one,
  and an entity could hide entries from the count).
* **Row padding** (.xls). xlrd pads every row to the widest one, so a 5 KB
  file with one cell at the last row and column allocated 16.7 million padding
  cells before the cell limit refused it. xlrd now reads ragged rows; the reader
  pads after the shape is accepted.

Every fixture is generated here, in a few kilobytes; no binary fixture is
checked in. The oracles are what the test wrote.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from _bounded_child import run_bounded

from aidatasetkit.core.exceptions import (
    CellLimitError,
    DecodedSizeLimitError,
    MalformedInputError,
    ResourceLimitError,
)
from aidatasetkit.ingestion import IngestionLimits, load_table

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_PKG = "http://schemas.openxmlformats.org/package/2006"
_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_CT_SHEET = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
_CT_STRINGS = "application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"
_CT_BOOK = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"


# --------------------------------------------------------------------------- #
# Generators: a minimal hand-written .xlsx, so every byte of the hostile part is
# the test's own and nothing depends on how openpyxl would write it.
# --------------------------------------------------------------------------- #


def _xlsx(path: Path, sheet_xml: bytes, strings_xml: bytes, strings_part: str = "xl/sharedStrings.xml") -> Path:
    target = strings_part.split("/", 1)[1]
    content_types = (
        f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{_PKG}/content-types">'
        f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{_CT_BOOK}"/>'
        f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{_CT_SHEET}"/>'
        f'<Override PartName="/{strings_part}" ContentType="{_CT_STRINGS}"/></Types>'
    )
    package_rels = (
        f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{_PKG}/relationships">'
        f'<Relationship Id="rId1" Type="{_DOC}/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    )
    workbook = (
        f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{NS}" xmlns:r="{_DOC}">'
        '<sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    workbook_rels = (
        f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{_PKG}/relationships">'
        f'<Relationship Id="rId1" Type="{_DOC}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Type="{_DOC}/sharedStrings" Target="{target}"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", package_rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr(strings_part, strings_xml)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return path


def _table(strings, prefix: str = "") -> bytes:
    p = f"{prefix}:" if prefix else ""
    declaration = f'xmlns:{prefix}="{NS}"' if prefix else f'xmlns="{NS}"'
    body = "".join(f"<{p}si><{p}t>{text}</{p}t></{p}si>" for text in strings)
    return f'<?xml version="1.0" encoding="UTF-8"?><{p}sst {declaration}>{body}</{p}sst>'.encode()


def _sheet(indexes: list[int]) -> bytes:
    """One column; row ``r`` holds shared string ``indexes[r - 1]``."""
    rows = "".join(
        f'<row r="{r}"><c r="A{r}" t="s"><v>{index}</v></c></row>' for r, index in enumerate(indexes, 1)
    )
    return f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{NS}"><sheetData>{rows}</sheetData></worksheet>'.encode()


def fanout_xlsx(path: Path, length: int, references: int) -> Path:
    """Header ``h``, then ``references`` rows that all name one ``length``-character string."""
    return _xlsx(path, _sheet([0] + [1] * references), _table(["h", "A" * length]))


def table_xlsx(path: Path, entries: int, prefix: str = "", strings_part: str = "xl/sharedStrings.xml") -> Path:
    """A sheet of two cells over a shared string table of ``entries`` distinct strings."""
    return _xlsx(path, _sheet([0, 1]), _table([f"s{i}" for i in range(entries)], prefix), strings_part)


def _excel_extra() -> None:
    pytest.importorskip("openpyxl", reason="the excel extra is not installed")


_CHILD = """
import json
import tracemalloc
from pathlib import Path
from aidatasetkit.ingestion import load_table
before = peak_mb()
tracemalloc.start()
try:
    frame = load_table(Path(sys.argv[1])).frame
    outcome = "loaded"
    fields = {"shape": list(frame.shape)}
except Exception as error:
    outcome = type(error).__name__
    fields = {k: getattr(error, k, None) for k in ("limit_name", "configured_limit", "observed_value")}
allocated = tracemalloc.get_traced_memory()[1] // (1024 * 1024)
print(json.dumps({"outcome": outcome, "fields": fields, "before": before, "after": peak_mb(),
                  "allocated_peak": allocated}))
"""


# --------------------------------------------------------------------------- #
# .xlsx: shared-string fan-out
# --------------------------------------------------------------------------- #


class TestXlsxSharedStringFanOut:
    def test_the_audit_shape_is_refused_at_default_limits_in_bounded_memory(self, tmp_path):
        """8 KB on disk, 1,000 references to a 1,000,000-character string: 1 GB of text."""
        _excel_extra()
        path = fanout_xlsx(tmp_path / "fanout.xlsx", 1_000_000, 1_000)
        assert path.stat().st_size < 16_000
        result = run_bounded(_CHILD, str(path))
        assert result["outcome"] == "DecodedSizeLimitError", result
        assert result["fields"]["limit_name"] == "max_decoded_bytes"
        assert result["fields"]["configured_limit"] == 8 * 64 * 1024 * 1024
        assert result["fields"]["observed_value"] > result["fields"]["configured_limit"]
        assert result["after"] - result["before"] < 64, result  # MB; before R5-A: ArrowMemoryError
        assert result["allocated_peak"] < 32, result

    def test_text_past_the_budget_is_refused_with_the_budget_and_the_count(self, tmp_path):
        _excel_extra()
        limits = IngestionLimits(max_source_bytes=4096)  # cell-text budget 32,768 characters
        path = fanout_xlsx(tmp_path / "fanout.xlsx", 2_000, 20)
        with pytest.raises(DecodedSizeLimitError) as caught:
            load_table(path, limits=limits)
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.configured_limit == 32_768
        # Refused at the first row that crosses it: header 1 + 17 x 2,000 characters.
        assert caught.value.observed_value == 1 + 17 * 2_000
        assert isinstance(caught.value, ResourceLimitError)

    def test_text_within_the_budget_loads_every_reference(self, tmp_path):
        _excel_extra()
        limits = IngestionLimits(max_source_bytes=4096)
        path = fanout_xlsx(tmp_path / "fanout.xlsx", 2_000, 16)  # 32,001 characters
        frame = load_table(path, limits=limits).frame
        assert list(frame.columns) == ["h"]
        assert frame["h"].tolist() == ["A" * 2_000] * 16

    def test_without_a_source_limit_there_is_no_text_budget(self, tmp_path):
        _excel_extra()
        path = fanout_xlsx(tmp_path / "fanout.xlsx", 2_000, 20)
        frame = load_table(path, limits=IngestionLimits(max_source_bytes=None)).frame
        assert frame.shape == (20, 1)

    def test_running_out_of_memory_while_building_the_frame_is_a_resource_refusal(self, tmp_path, monkeypatch):
        _excel_extra()
        from aidatasetkit.ingestion import excel

        def exhausted(path, rows):
            raise MemoryError("simulated")

        monkeypatch.setattr(excel, "_frame", exhausted)
        path = fanout_xlsx(tmp_path / "fanout.xlsx", 10, 3)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path)
        assert caught.value.limit_name == "memory"


# --------------------------------------------------------------------------- #
# .xlsx: the shared string table itself
# --------------------------------------------------------------------------- #


class TestXlsxSharedStringTable:
    def test_a_table_past_the_cell_limit_is_refused_before_openpyxl_loads_it(self, tmp_path, monkeypatch):
        _excel_extra()
        import openpyxl.reader.excel as reader

        def never(*args, **kwargs):
            raise AssertionError("openpyxl read the shared string table")

        monkeypatch.setattr(reader.ExcelReader, "read_strings", never)
        path = table_xlsx(tmp_path / "table.xlsx", 101)
        with pytest.raises(CellLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_cells=100))
        assert caught.value.limit_name == "max_cells"
        assert caught.value.configured_limit == 100
        assert caught.value.observed_value == 101

    def test_a_table_at_the_cell_limit_loads(self, tmp_path):
        _excel_extra()
        path = table_xlsx(tmp_path / "table.xlsx", 100)
        frame = load_table(path, limits=IngestionLimits(max_cells=100)).frame
        assert frame.columns.tolist() == ["s0"]
        assert frame["s0"].tolist() == ["s1"]

    def test_a_namespace_prefix_does_not_hide_entries(self, tmp_path):
        _excel_extra()
        path = table_xlsx(tmp_path / "prefixed.xlsx", 101, prefix="x")
        with pytest.raises(CellLimitError):
            load_table(path, limits=IngestionLimits(max_cells=100))
        # The prefixed table is a real one: within the limit it loads.
        assert load_table(path, limits=IngestionLimits(max_cells=101)).frame["s0"].tolist() == ["s1"]

    def test_the_table_is_found_by_content_type_not_by_its_usual_name(self, tmp_path):
        _excel_extra()
        path = table_xlsx(tmp_path / "renamed.xlsx", 101, strings_part="xl/elsewhere.xml")
        with pytest.raises(CellLimitError):
            load_table(path, limits=IngestionLimits(max_cells=100))

    @pytest.mark.parametrize("chunk", [5, 7, 13, 64])
    def test_entries_split_across_scan_chunks_are_counted_once(self, tmp_path, monkeypatch, chunk):
        _excel_extra()
        from aidatasetkit.ingestion import excel

        monkeypatch.setattr(excel, "_SCAN_CHUNK", chunk)
        path = table_xlsx(tmp_path / "table.xlsx", 40)
        assert load_table(path, limits=IngestionLimits(max_cells=40)).frame.shape == (1, 1)
        with pytest.raises(CellLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_cells=39))
        assert caught.value.observed_value == 40

    def test_a_table_declaring_a_dtd_is_refused(self, tmp_path):
        """A billion-laughs table: expat refuses it too, but the DTD is refused first, by name."""
        _excel_extra()
        entities = '<!ENTITY a0 "AAAAAAAAAA">' + "".join(
            f'<!ENTITY a{i} "{("&a%d;" % (i - 1)) * 10}">' for i in range(1, 10)
        )
        table = (
            f'<?xml version="1.0"?><!DOCTYPE sst [{entities}]><sst xmlns="{NS}">'
            "<si><t>h</t></si><si><t>&a9;</t></si></sst>"
        ).encode()
        path = _xlsx(tmp_path / "laughs.xlsx", _sheet([0, 1]), table)
        assert path.stat().st_size < 4_000
        with pytest.raises(MalformedInputError, match="DTD"):
            load_table(path)

    def test_an_ordinary_openpyxl_workbook_is_unaffected(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl", reason="the excel extra is not installed")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["city", "n"])
        for i in range(30):
            ws.append([["Khartoum", "Omdurman", "Bahri"][i % 3], i])
        wb.save(tmp_path / "ordinary.xlsx")
        frame = load_table(tmp_path / "ordinary.xlsx").frame
        assert frame.shape == (30, 2)
        assert frame["city"].tolist()[:4] == ["Khartoum", "Omdurman", "Bahri", "Khartoum"]


# --------------------------------------------------------------------------- #
# .xls (xlrd)
# --------------------------------------------------------------------------- #


def _xls_extra():
    pytest.importorskip("xlrd", reason="the excel extra is not installed")
    return pytest.importorskip("xlwt", reason="xlwt (dev extra) writes the .xls fixtures")


def _write_xls(path: Path, cells: dict[tuple[int, int], object]) -> Path:
    xlwt = _xls_extra()
    book = xlwt.Workbook()
    sheet = book.add_sheet("S")
    for (row, column), value in cells.items():
        sheet.write(row, column, value)
    book.save(str(path))
    return path


class TestXlsAmplification:
    def test_one_far_cell_is_refused_without_padding_every_row(self, tmp_path):
        path = _write_xls(tmp_path / "far.xls", {(0, 0): "h", (65535, 255): 1})
        assert path.stat().st_size < 16_000
        result = run_bounded(_CHILD, str(path))
        assert result["outcome"] == "CellLimitError", result
        assert result["fields"]["observed_value"] == 65536 * 256
        # Before R5-A, xlrd padded 16.7 million cells first: about 190 MB.
        assert result["after"] - result["before"] < 64, result

    def test_ragged_rows_are_padded_with_missing_cells(self, tmp_path):
        path = _write_xls(
            tmp_path / "ragged.xls",
            {(0, 0): "a", (0, 1): "b", (0, 2): "c", (1, 0): 1.0, (2, 0): 2.0, (2, 2): "z", (3, 1): True},
        )
        frame = load_table(path).frame
        assert frame.columns.tolist() == ["a", "b", "c"]
        rows = [[None if value != value else value for value in row] for row in frame.astype(object).values.tolist()]
        assert rows == [[1.0, None, None], [2.0, None, "z"], [None, True, None]]

    def test_shared_string_fan_out_past_the_budget_is_refused(self, tmp_path):
        cells: dict[tuple[int, int], object] = {(0, 0): "h"}
        cells.update({(row, 0): "A" * 1_000 for row in range(1, 201)})  # 200,000 characters
        path = _write_xls(tmp_path / "fanout.xls", cells)
        limits = IngestionLimits(max_source_bytes=16_384)  # cell-text budget 131,072
        assert path.stat().st_size <= 16_384
        with pytest.raises(DecodedSizeLimitError) as caught:
            load_table(path, limits=limits)
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.configured_limit == 131_072
        assert caught.value.observed_value == 1 + 132 * 1_000

    def test_shared_string_fan_out_within_the_budget_loads(self, tmp_path):
        cells: dict[tuple[int, int], object] = {(0, 0): "h"}
        cells.update({(row, 0): "A" * 1_000 for row in range(1, 101)})
        path = _write_xls(tmp_path / "fanout.xls", cells)
        frame = load_table(path, limits=IngestionLimits(max_source_bytes=16_384)).frame
        assert frame["h"].tolist() == ["A" * 1_000] * 100

