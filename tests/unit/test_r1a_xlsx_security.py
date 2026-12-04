"""R1-A (CTO-037): SEC-001 and SEC-002 -- an .xlsx is read whole, or refused.

* SEC-001: the ``<dimension>`` element is metadata the file states about
  itself. A forged extent must never truncate rows or columns, never invent a
  row-limit breach, and its absence must never read as an empty sheet.
* SEC-002: the archive is measured before openpyxl inflates anything: the
  members' declared uncompressed sizes against a decoded-byte budget, and each
  large member's compression ratio. Python's ``zipfile`` stops at the declared
  size and checks the CRC, so a member cannot inflate past what it declares.

Oracles are independent of the library: rows and cells are counted in the raw
sheet XML with a regular expression, and values are what the test wrote.
Every fixture is small; the one inflating fixture is streamed into the archive
in chunks and loaded in a child process under an address-space limit.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pytest
from _bounded_child import run_bounded

openpyxl = pytest.importorskip("openpyxl", reason="the excel extra is not installed")

from aidatasetkit.core.exceptions import (
    EmptyInputError,
    FieldLengthLimitError,
    FileSizeLimitError,
    LibraryResourceLimitError,
    MalformedInputError,
    ResourceLimitError,
    RowLimitError,
)
from aidatasetkit.ingestion import IngestionLimits, load_table

SHEET = "xl/worksheets/sheet1.xml"
DATA_ROWS = 50


def _rows(count: int = DATA_ROWS) -> list[list[object]]:
    return [["a", "b"]] + [[i, f"v{i}"] for i in range(count)]


def _write(path: Path, rows: list[list[object]]) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    wb.save(path)
    return path


def _rewrite_member(path: Path, member: str, edit) -> Path:
    """Copy the archive with one member's XML text transformed by ``edit``."""
    with zipfile.ZipFile(path) as source:
        items = [(info, source.read(info.filename)) for info in source.infolist()]
    out = path.with_name("forged_" + path.name)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info, data in items:
            if info.filename == member:
                data = edit(data.decode("utf-8")).encode("utf-8")
            target.writestr(info.filename, data)
    return out


def _forge_dimension(path: Path, ref: str | None) -> Path:
    def edit(xml: str) -> str:
        if ref is None:
            return re.sub(r"<dimension [^>]*/>", "", xml)
        return re.sub(r'<dimension ref="[^"]*"', f'<dimension ref="{ref}"', xml)

    return _rewrite_member(path, SHEET, edit)


def _oracle_shape(path: Path) -> tuple[int, int]:
    """Data rows and columns counted in the raw sheet XML, without openpyxl."""
    with zipfile.ZipFile(path) as archive:
        xml = archive.read(SHEET).decode("utf-8")
    rows = len(re.findall(r"<row[ >]", xml))
    columns = {re.match(r"[A-Z]+", ref).group(0) for ref in re.findall(r'<c r="([A-Z]+\d+)"', xml)}
    return rows - 1, len(columns)


@pytest.fixture()
def honest(tmp_path: Path) -> Path:
    return _write(tmp_path / "data.xlsx", _rows())


class TestForgedDimension:
    """SEC-001: the declared extent is never trusted for what is read."""

    @pytest.mark.parametrize(
        "ref",
        ["A1:B2", "A1:A51", "A1:B51", "A1:XFD1048576", "A1", "C5:D9", None],
        ids=["rows-truncated", "column-dropped", "honest", "huge", "single-cell", "offset", "missing"],
    )
    def test_the_whole_sheet_is_read_whatever_the_dimension_says(self, honest, ref):
        forged = _forge_dimension(honest, ref)
        assert _oracle_shape(forged) == (DATA_ROWS, 2)
        frame = load_table(forged).frame
        assert frame.shape == (DATA_ROWS, 2)
        assert list(frame.columns) == ["a", "b"]
        assert frame["a"].tolist() == list(range(DATA_ROWS))
        assert frame["b"].tolist() == [f"v{i}" for i in range(DATA_ROWS)]

    def test_a_truncating_dimension_does_not_hide_a_row_limit_breach(self, honest):
        forged = _forge_dimension(honest, "A1:B2")
        with pytest.raises(RowLimitError) as caught:
            load_table(forged, limits=IngestionLimits(max_rows=10))
        assert caught.value.limit_name == "max_rows"
        assert caught.value.configured_limit == 10
        assert caught.value.observed_value == 11

    def test_a_huge_dimension_does_not_invent_a_row_limit_breach(self, honest):
        forged = _forge_dimension(honest, "A1:XFD1048576")
        assert load_table(forged, limits=IngestionLimits(max_rows=DATA_ROWS)).frame.shape == (DATA_ROWS, 2)

    def test_a_disagreeing_dimension_is_disclosed(self, honest):
        warnings = load_table(_forge_dimension(honest, "A1:B2")).metadata.warnings
        assert any("dimension" in note for note in warnings)
        assert not any("dimension" in note for note in load_table(honest).metadata.warnings)

    def test_a_sheet_with_a_dimension_and_no_cells_is_still_empty(self, tmp_path):
        path = tmp_path / "empty.xlsx"
        openpyxl.Workbook().save(path)
        forged = _forge_dimension(path, "A1:C10")
        with pytest.raises(EmptyInputError):
            load_table(forged)

    def test_rows_out_of_order_are_refused_not_dropped(self, honest):
        def swap(xml: str) -> str:
            return xml.replace('<row r="3">', '<row r="99">', 1)

        with pytest.raises(MalformedInputError, match="row"):
            load_table(_rewrite_member(honest, SHEET, swap))

    def test_a_repeated_cell_is_refused_not_overwritten(self, honest):
        def repeat(xml: str) -> str:
            return xml.replace('<c r="B2"', '<c r="A2"', 1)

        with pytest.raises(MalformedInputError):
            load_table(_rewrite_member(honest, SHEET, repeat))


def _bomb_xlsx(path: Path, cell_chars: int) -> Path:
    """One inline-string cell of ``cell_chars`` 'A's, streamed into the archive."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        source = _write(path.with_name("seed.xlsx"), [["a"], ["x"]])
        with zipfile.ZipFile(source) as seed:
            for info in seed.infolist():
                if info.filename != SHEET:
                    archive.writestr(info.filename, seed.read(info.filename))
        with archive.open(SHEET, "w", force_zip64=True) as member:
            member.write(
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                b'<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>a</t></is></c></row>'
                b'<row r="2"><c r="A2" t="inlineStr"><is><t>'
            )
            chunk = b"A" * (1 << 20)
            left = cell_chars
            while left > 0:
                member.write(chunk[: min(left, len(chunk))])
                left -= len(chunk)
            member.write(b"</t></is></c></row></sheetData></worksheet>")
    return path


def _no_openpyxl(monkeypatch):
    def reached(*args, **kwargs):
        raise AssertionError("openpyxl inflated an archive that the budget refuses")

    monkeypatch.setattr(openpyxl, "load_workbook", reached)


class TestArchiveBudget:
    """SEC-002: the archive is measured before openpyxl reads a member."""

    def test_a_high_ratio_member_is_refused_before_openpyxl(self, tmp_path, monkeypatch):
        path = _bomb_xlsx(tmp_path / "bomb.xlsx", 8 << 20)
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(SHEET)
        assert info.file_size / info.compress_size > 100  # independent ratio
        _no_openpyxl(monkeypatch)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(path)
        assert isinstance(caught.value, LibraryResourceLimitError)
        assert caught.value.limit_name == "max_compression_ratio"
        assert caught.value.configured_limit == 100
        assert caught.value.observed_value >= 100
        assert caught.value.input_kind == "file"

    def test_the_decoded_budget_is_eight_times_the_source_byte_limit(self, tmp_path, monkeypatch):
        honest = _write(tmp_path / "big.xlsx", [["a", "b"]] + [[0, 0]] * 5000)
        with zipfile.ZipFile(honest) as archive:
            declared = sum(info.file_size for info in archive.infolist())
        size = honest.stat().st_size
        tight = (declared - 1) // 8  # budget one byte short of the declared total
        assert tight >= size
        assert load_table(honest, limits=IngestionLimits(max_source_bytes=declared // 8 + 1)).frame.shape == (5000, 2)
        _no_openpyxl(monkeypatch)
        with pytest.raises(ResourceLimitError) as caught:
            load_table(honest, limits=IngestionLimits(max_source_bytes=tight))
        assert caught.value.limit_name == "max_decoded_bytes"
        assert caught.value.configured_limit == 8 * tight
        assert caught.value.observed_value == declared

    def test_an_under_declared_member_is_malformed_not_partial(self, honest):
        data = bytearray(honest.read_bytes())
        target = SHEET.encode()
        # Patch the sheet's declared uncompressed size, local header and central directory.
        for signature, size_at in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
            start = 0
            while True:
                at = data.find(signature, start)
                if at < 0:
                    break
                name_at = at + (30 if signature == b"PK\x03\x04" else 46)
                if data[name_at : name_at + len(target)] == target:
                    data[at + size_at : at + size_at + 4] = (200).to_bytes(4, "little")
                start = at + 4
        forged = honest.with_name("short.xlsx")
        forged.write_bytes(bytes(data))
        with pytest.raises(MalformedInputError):
            load_table(forged)

    def test_duplicate_member_names_are_refused(self, honest):
        with zipfile.ZipFile(honest) as source:
            items = [(info.filename, source.read(info.filename)) for info in source.infolist()]
        forged = honest.with_name("dup.xlsx")
        with pytest.warns(UserWarning):
            with zipfile.ZipFile(forged, "w") as target:
                for name, data in items:
                    target.writestr(name, data)
                target.writestr(SHEET, b"<worksheet/>")
        with pytest.raises(MalformedInputError, match="more than once"):
            load_table(forged)

    def test_a_long_cell_is_refused_while_the_sheet_is_streamed(self, tmp_path, monkeypatch):
        rows = [["a"], ["short"], ["x" * 5000]] + [["after"]] * 20
        path = _write(tmp_path / "long.xlsx", rows)
        with pytest.raises(FieldLengthLimitError) as caught:
            load_table(path, limits=IngestionLimits(max_field_length=1000))
        assert caught.value.observed_value == 5000
        assert caught.value.configured_limit == 1000


_CHILD = """
import json
import tracemalloc
from pathlib import Path
from aidatasetkit.ingestion import load_table
before = peak_mb()
tracemalloc.start()
try:
    load_table(Path(sys.argv[1]))
    outcome = "loaded"
    fields = {}
except Exception as error:
    outcome = type(error).__name__
    fields = {k: getattr(error, k, None) for k in ("limit_name", "configured_limit", "observed_value")}
allocated = tracemalloc.get_traced_memory()[1] // (1024 * 1024)
print(json.dumps({"outcome": outcome, "fields": fields, "before": before, "after": peak_mb(),
                  "allocated_peak": allocated}))
"""


def _child(path: Path) -> dict:
    return run_bounded(_CHILD, str(path))


def test_a_64_mib_cell_bomb_is_refused_in_bounded_memory(tmp_path):
    """The audit's SEC-002 class, scaled down: ~64 KB on disk inflating to 64 MiB."""
    path = _bomb_xlsx(tmp_path / "bomb64.xlsx", 64 << 20)
    assert path.stat().st_size < 200_000
    result = _child(path)
    # R3-B: the decoded-size refusal is now DecodedSizeLimitError, a subclass of
    # ResourceLimitError (so ``except ResourceLimitError`` still catches it).
    assert result["outcome"] == "DecodedSizeLimitError", result
    assert result["fields"]["limit_name"] == "max_compression_ratio"
    assert result["after"] - result["before"] < 32, result  # MB: nothing was inflated
    # Python-level allocation peak, platform independent: resident memory alone
    # misses a large buffer that is allocated but never touched.
    assert result["allocated_peak"] < 16, result


def test_the_snapshot_does_not_allocate_the_whole_source_budget(tmp_path):
    """A small file must not cost a buffer the size of ``max_source_bytes`` (64 MiB by default)."""
    import tracemalloc

    from aidatasetkit.ingestion.decoded import read_snapshot

    path = tmp_path / "small.bin"
    path.write_bytes(b"x" * 1000)
    tracemalloc.start()
    try:
        data = read_snapshot(path, IngestionLimits())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert data == b"x" * 1000
    assert peak < 4 * 1024 * 1024, peak


def test_the_snapshot_still_refuses_a_file_over_the_byte_limit(tmp_path):
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * 5000)
    from aidatasetkit.ingestion.decoded import read_snapshot

    with pytest.raises(FileSizeLimitError) as caught:
        read_snapshot(path, IngestionLimits(max_source_bytes=4096))
    assert caught.value.configured_limit == 4096
    assert caught.value.observed_value == 4097


def test_the_archive_is_read_from_one_snapshot(honest, monkeypatch):
    """The bytes measured are the bytes parsed: openpyxl receives the snapshot, not the path."""
    seen: list[object] = []
    real = openpyxl.load_workbook

    def spy(source, **kwargs):
        seen.append(source)
        return real(source, **kwargs)

    monkeypatch.setattr(openpyxl, "load_workbook", spy)
    load_table(honest)
    assert seen and isinstance(seen[0], io.BytesIO)
