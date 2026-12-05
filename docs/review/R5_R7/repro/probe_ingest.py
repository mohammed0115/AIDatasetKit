"""Independent ingestion checks. Cell text is compared with the stdlib csv module."""

from __future__ import annotations

import csv
import io
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home/mohammed/AIDatasetKit-r8b")

import aidatasetkit
from aidatasetkit.core.fingerprint import dataset_fingerprint
from aidatasetkit.ingestion.encoding_detect import detect_text_encoding
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import LoadOptions
from aidatasetkit.profiling.chunked import profile_delimited_chunks


def show(key: str, value: object) -> None:
    print(f"{key} {value}", flush=True)


def cells(frame: pd.DataFrame, column: str) -> list[object]:
    return [None if pd.isna(v) else v for v in frame[column].tolist()]


def write(path: Path, text: str, *, encoding: str = "utf-8", newline: str = "") -> None:
    path.write_bytes(text.encode(encoding))


def main() -> None:
    show("FILE", aidatasetkit.__file__)
    show("PANDAS", pd.__version__)
    root = Path(tempfile.mkdtemp(prefix="aidk-r8-"))

    def load(name: str, text: str, **kw: object):
        path = root / name
        data = text.encode("utf-8")
        if name.endswith(".tsv") and "\r\n" in text:
            data = text.encode("utf-8")
        path.write_bytes(data if isinstance(text, str) else text)
        options = kw.get("options")
        loaded = load_table(path, options=options) if options is not None else load_table(path)
        return loaded

    cases = {
        "codes.csv": "code,amount\n01,1.50\n001,2.5\n1,10.00\n",
        "plus.csv": "code\n+01\n-007\n1\n",
        "space.csv": "code\n 01\n01\n",
        "hex.csv": "code\n0x1F\n1F\n",
        "sci.csv": "v\n1e5\n2.5\n",
        "arabic.csv": "code\n٠١\n01\n",
        "thousands.csv": 'v\n"1,000"\n1000\n',
        "quoted.csv": 'name,note\n"a,b","say ""hi"""\n',
        "markers.csv": "place,n\nNA,1\nNone,2\nnull,3\n,\n",
        "blank.csv": "id,,x\n1,2,3\n",
        "noheader.csv": "01,2\n03,4\n",
        "crlf.csv": "code,n\r\n01,1\r\n02,2\r\n",
        "amounts.csv": "v\n10.00\n1.50\n2.5\n3\n",
        "long.csv": "v\n1234567890123456\n1.5\n",
        "longint.csv": "v\n1234567890123456\n7\n",
    }
    for name, text in cases.items():
        (root / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8") if name == "crlf.csv" else text.encode("utf-8"))

    loaded = load_table(root / "codes.csv")
    show("CODES", f"dtype={loaded.frame['code'].dtype} values={cells(loaded.frame, 'code')} amount_dtype={loaded.frame['amount'].dtype}")
    show("PLUS", cells(load_table(root / "plus.csv").frame, "code"))
    show("SPACE", cells(load_table(root / "space.csv").frame, "code"))
    show("HEX", cells(load_table(root / "hex.csv").frame, "code"))
    sci = load_table(root / "sci.csv").frame["v"]
    show("SCI", f"dtype={sci.dtype} values={sci.tolist()}")
    show("ARABIC", cells(load_table(root / "arabic.csv").frame, "code"))
    thou = load_table(root / "thousands.csv").frame["v"]
    show("THOUSANDS", f"dtype={thou.dtype} values={thou.tolist()}")
    quoted = load_table(root / "quoted.csv").frame
    show("QUOTED", quoted.values.tolist())
    markers = load_table(root / "markers.csv")
    show("MARKERS", cells(markers.frame, "place"))
    show("MARKER_NOTES", [w for w in markers.metadata.warnings if "marker" in w.lower() or "NA" in w][:1])
    opted = load_table(root / "markers.csv", options=LoadOptions(na_values=("NA",)))
    show("NA_VALUES", cells(opted.frame, "place"))
    blank = load_table(root / "blank.csv")
    show("BLANK", list(blank.frame.columns))
    nohead = load_table(root / "noheader.csv", options=LoadOptions(header=False))
    show("NOHEADER", f"cols={list(nohead.frame.columns)} values={cells(nohead.frame, 'column_1')}")
    crlf = load_table(root / "crlf.csv")
    show("CRLF", cells(crlf.frame, "code"))
    amounts = load_table(root / "amounts.csv").frame["v"]
    show("AMOUNTS", f"dtype={amounts.dtype} values={amounts.tolist()}")
    longf = load_table(root / "long.csv").frame["v"]
    show("LONG_FLOATCOL", f"dtype={longf.dtype} values={longf.tolist()}")
    longi = load_table(root / "longint.csv").frame["v"]
    show("LONG_INTCOL", f"dtype={longi.dtype} values={longi.tolist()}")

    # BOM
    bom = root / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbfcode\n01\n")
    show("BOM", cells(load_table(bom).frame, "code"))

    # TSV
    tsv = root / "codes.tsv"
    tsv.write_text("code\tamount\n01\t1.5\n", encoding="utf-8")
    show("TSV", cells(load_table(tsv).frame, "code"))

    # stdlib csv identity for the codes file
    with (root / "codes.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    loaded_codes = [str(v) for v in load_table(root / "codes.csv").frame["code"].tolist()]
    show("CSV_ORACLE", loaded_codes == [row["code"] for row in rows])

    # chunk fingerprint vs load
    prof = profile_delimited_chunks(root / "codes.csv", chunk_rows=2)
    finger = dataset_fingerprint(load_table(root / "codes.csv").frame)
    show("CHUNK_FP", prof.population_fingerprint == finger)

    # encoding
    western = root / "west.csv"
    western.write_bytes("name\nMu\xf1oz\n".encode("latin-1").replace(b"\xf1", bytes([0xF1])))
    # cp1252 byte 0xF1 is ñ? cp1252 0xF1 is ñ yes. cp1256 0xF1 is a different letter.
    arabic = root / "arab.csv"
    arabic.write_bytes("name\n".encode("ascii") + "محمد".encode("cp1256") + b"\n")
    mixed = root / "mixed.csv"
    mixed.write_bytes(b"name\nMu" + "م".encode("cp1256") + b"oz\n")
    for label, path in (("WEST", western), ("ARAB", arabic), ("MIXED", mixed)):
        try:
            enc, notes = detect_text_encoding(path)
            show(label, f"{enc} {notes[:1]}")
        except Exception as exc:
            show(label, f"{type(exc).__name__}: {exc}")

    # sqlite storage class
    db = root / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table t (code text, n integer, x real)")
    con.execute("insert into t values ('01', 2, 1.5)")
    con.execute("insert into t values ('1', 3, null)")
    con.commit()
    con.close()
    sq = load_table(db, table="t").frame
    show("SQLITE", f"dtypes={ {c: str(sq[c].dtype) for c in sq.columns} } code={sq['code'].tolist()} n={sq['n'].tolist()}")

    # forced text column, and a real amount column that must stay numeric
    forced = load_table(root / "amounts.csv", options=LoadOptions(text_columns=("v",)))
    show("FORCED_TEXT", f"dtype={forced.frame['v'].dtype} values={forced.frame['v'].tolist()}")
    show("DONE", "ingest")


if __name__ == "__main__":
    main()
