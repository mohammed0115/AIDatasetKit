"""Excel archive-ratio guard. A tiny zip whose sheet declares a huge inflate.

Oracle: zipfile.ZipInfo file_size and compress_size, not the library's tests.
A member over 1 MiB uncompressed at more than 100x must be refused before inflate.
A two-cell workbook of ordinary size must still load.
"""

from __future__ import annotations

import io
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, "/home/mohammed/AIDatasetKit-r8b")

import aidatasetkit
from aidatasetkit.ingestion.loader import load_table

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>
"""
RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>
"""
WORKBOOK = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>
</workbook>
"""
WORKBOOK_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>
"""
SMALL_SHEET = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>01</t></is></c></row>
    <row r="2"><c r="A2"><v>2</v></c></row>
  </sheetData>
</worksheet>
"""


def _xlsx(path: Path, sheet: bytes) -> None:
    parts = {
        "[Content_Types].xml": CONTENT_TYPES.encode(),
        "_rels/.rels": RELS.encode(),
        "xl/workbook.xml": WORKBOOK.encode(),
        "xl/_rels/workbook.xml.rels": WORKBOOK_RELS.encode(),
        "xl/worksheets/sheet1.xml": sheet,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in parts.items():
            archive.writestr(name, payload)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("xl/worksheets/sheet1.xml")
        print(
            "SHEET",
            "declared", info.file_size,
            "compressed", info.compress_size,
            "ratio", info.file_size // max(info.compress_size, 1),
        )


def main() -> None:
    print("FILE", aidatasetkit.__file__)
    root = Path(tempfile.mkdtemp())
    small = root / "small.xlsx"
    _xlsx(small, SMALL_SHEET.encode())
    loaded = load_table(small)
    print("SMALL", loaded.frame.iloc[:, 0].tolist())
    bomb = root / "bomb.xlsx"
    # 1.5 MiB of one character: deflate ratio is far above 100, size above the 1 MiB floor.
    body = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1"><v>'
        + (b"0" * (1536 * 1024))
        + b"</v></c></row></sheetData></worksheet>"
    )
    _xlsx(bomb, body)
    try:
        load_table(bomb)
        print("BOMB", "LOADED")
    except Exception as exc:
        print("BOMB", type(exc).__name__, str(exc).split("\n")[0][:240])


if __name__ == "__main__":
    main()
