"""Minimal synthetic repros of the R6 Stage A findings (NEW-R6-001..005).

Each test states the behaviour the finding asks for and is a strict ``xfail``
until the integrator triages and fixes it: when a fix lands the test XPASSes,
strict mode fails it, and the marker is removed together with the fix. No
network and no real dataset is needed.

See docs/evidence/remediation/R6_STAGE_A_REPORT.md for severity and context.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from aidatasetkit.ingestion import LoadOptions, load_table


@pytest.mark.xfail(strict=True, reason="NEW-R6-001: CSV text 'NA'/'None' silently read as missing")
def test_new_r6_001_csv_keeps_literal_na_text_or_warns(tmp_path: Path) -> None:
    (tmp_path / "c.csv").write_text("iso2,name\nNA,Namibia\nZA,South Africa\nNone,Bucket\n", encoding="utf-8")
    (tmp_path / "c.json").write_text(
        json.dumps([{"iso2": "NA", "name": "Namibia"}, {"iso2": "ZA", "name": "South Africa"},
                    {"iso2": "None", "name": "Bucket"}]), encoding="utf-8")
    from_csv = load_table(tmp_path / "c.csv")
    from_json = load_table(tmp_path / "c.json")
    assert from_json.frame["iso2"].tolist() == ["NA", "ZA", "None"]
    # Either the same table as JSON, or the conversion is at least announced.
    assert from_csv.frame["iso2"].tolist() == ["NA", "ZA", "None"] or from_csv.metadata.warnings


@pytest.mark.xfail(strict=True, reason="NEW-R6-002: one blank CSV header becomes pandas' 'Unnamed: N'")
def test_new_r6_002_blank_csv_header_is_refused_or_announced(tmp_path: Path) -> None:
    path = tmp_path / "trailing.csv"
    path.write_text("a,b,\n1,2,\n3,4,\n", encoding="utf-8")  # World Bank WDI CSV shape
    try:
        loaded = load_table(path)
    except Exception:  # noqa: BLE001 - a refusal is an acceptable fix
        return
    assert not any(str(c).startswith("Unnamed:") for c in loaded.frame.columns) or loaded.metadata.warnings


@pytest.mark.xfail(strict=True, reason="NEW-R6-002: blank xlsx headers become '__column_N' silently")
def test_new_r6_002_blank_xlsx_header_is_refused_or_announced(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "blank.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["a", "b", None])  # a blank header cell over a column that holds values
    sheet.append([1, 2, 3])
    book.save(path)
    try:
        loaded = load_table(path)
    except Exception:  # noqa: BLE001 - a refusal (like the CSV twin) is an acceptable fix
        return
    assert loaded.metadata.warnings


@pytest.mark.xfail(strict=True, reason="NEW-R6-002: duplicate blank header message names nothing")
def test_new_r6_002_duplicate_blank_header_message_says_blank(tmp_path: Path) -> None:
    from aidatasetkit.ingestion import DuplicateHeadersError

    path = tmp_path / "two_blank.csv"
    path.write_text("a;b;;\n1;2;;\n", encoding="utf-8")
    with pytest.raises(DuplicateHeadersError) as info:
        load_table(path)
    assert "()" not in str(info.value)


@pytest.mark.xfail(strict=True, reason="NEW-R6-003: header=False labels cannot be addressed by transforms")
def test_new_r6_003_headerless_columns_can_be_named_in_library(tmp_path: Path) -> None:
    from aidatasetkit.transform import apply_transform, rename_columns_operation

    path = tmp_path / "h.csv"
    path.write_text("1,2\n3,4\n", encoding="utf-8")
    frame = load_table(path, options=LoadOptions(header=False)).frame
    renamed = apply_transform(frame, rename_columns_operation({0: "x", 1: "y"}))  # type: ignore[dict-item]
    assert list(renamed.frame.columns) == ["x", "y"]


@pytest.mark.xfail(strict=True, reason="NEW-R6-004: SQLite REAL/INTEGER columns profiled as categorical")
def test_new_r6_004_sqlite_real_column_profiles_numeric(tmp_path: Path) -> None:
    from aidatasetkit.profiling import DataProfiler

    path = tmp_path / "t.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE invoice (id INTEGER PRIMARY KEY, total NUMERIC(10,2))")
    con.executemany("INSERT INTO invoice VALUES (?, ?)", [(i, i * 1.25) for i in range(1, 51)])
    con.commit()
    con.close()
    frame = load_table(path).frame
    assert str(DataProfiler().profile(frame).column("total").detected_kind) == "numeric"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS semantics are Linux-specific")
@pytest.mark.xfail(strict=True, reason="NEW-R6-005: read(limit+1) pre-allocates max_source_bytes")
def test_new_r6_005_tiny_file_with_large_byte_limit_loads_under_as_cap(tmp_path: Path) -> None:
    code = textwrap.dedent(
        """
        import resource, sys
        from pathlib import Path
        from aidatasetkit.ingestion import IngestionLimits, load_table
        p = Path(sys.argv[1]); p.write_text("a,b\\n1,2\\n", encoding="utf-8")
        load_table(p)  # warm imports before the cap
        cap = 1536 * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        load_table(p, limits=IngestionLimits(max_source_bytes=2 * 2**30, max_rows=None, max_cells=None))
        """
    )
    env = {"ARROW_DEFAULT_MEMORY_POOL": "system", "PATH": "", "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    proc = subprocess.run([sys.executable, "-c", code, str(tmp_path / "tiny.csv")], capture_output=True,
                          text=True, timeout=300, env=env)
    assert proc.returncode == 0, proc.stderr[-500:]


@pytest.mark.xfail(strict=True, reason="NEW-R6-006: detect_encoding labels Windows-1252 text as cp1256")
def test_new_r6_006_detect_encoding_does_not_turn_latin_letters_into_arabic(tmp_path: Path) -> None:
    path = tmp_path / "west.csv"
    names = ["Muñoz Peña", "Zürich Café", "Søren Ærø"]
    path.write_bytes(("supplier,amount\n" + "".join(f"{n},1\n" for n in names)).encode("cp1252"))
    try:
        loaded = load_table(path, options=LoadOptions(detect_encoding=True))
    except Exception:  # noqa: BLE001 - refusing an unsupported encoding is an acceptable fix
        return
    assert loaded.frame["supplier"].tolist() == names


@pytest.mark.xfail(strict=True, reason="NEW-R6-007: CSV codes with leading zeros silently become numbers")
def test_new_r6_007_csv_codes_keep_leading_zeros(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    path.write_text("account,amount\n00123,10.00\n0123,5.00\n123,1.00\n", encoding="utf-8")
    loaded = load_table(path)
    # Three distinct accounts; read as int64 they collapse into one (123, 123, 123).
    assert [str(v) for v in loaded.frame["account"]] == ["00123", "0123", "123"] or loaded.metadata.warnings
