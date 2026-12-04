"""R6-fix: the ingestion defects found on real data in R6 Stage A.

NEW-R6-007 (P0) codes keep their text; NEW-R6-001 (P1) only empty cells are
missing; NEW-R6-004 SQLite columns are typed by their storage classes;
NEW-R6-006 cp1252 vs cp1256 detection; NEW-R6-002/003 one naming rule for
blank headers and header-less files; NEW-R6-005 bounded snapshot reads.
Oracles are the stdlib (``csv``, ``sqlite3``, ``codecs``), never the library.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    DuplicateHeadersError,
    EncodingError,
    InvalidIngestionOptionsError,
    ResourceLimitError,
)
from aidatasetkit.ingestion import LoadOptions, load_table
from aidatasetkit.ingestion.encoding_detect import detect_text_encoding


def _write(tmp_path: Path, name: str, text: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def _stdlib_column(path: Path, column: str, delimiter: str = ",") -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row[column] for row in csv.DictReader(handle, delimiter=delimiter)]


def _texts(series: pd.Series) -> list[object]:
    return [None if pd.isna(value) else value for value in series]


# --------------------------------------------------------------------------- #
# NEW-R6-007: codes
# --------------------------------------------------------------------------- #


class TestCodes:
    def test_leading_zero_codes_stay_distinct_text(self, tmp_path):
        path = _write(tmp_path, "ledger.csv", "account,amount\n00123,10.00\n0123,5.00\n123,1.00\n")
        loaded = load_table(path)
        assert _texts(loaded.frame["account"]) == _stdlib_column(path, "account")
        assert loaded.frame["account"].nunique() == 3
        assert loaded.frame["amount"].dtype == "float64"  # genuine numbers stay numbers
        assert any("'account'" in note and "kept as text" in note for note in loaded.metadata.warnings)

    def test_quoted_codes_with_missing_cells(self, tmp_path):
        path = _write(tmp_path, "reg.csv", 'COM,REG\n"01001","84"\n"97101","01"\n"75056",""\n')
        frame = load_table(path).frame
        assert _texts(frame["REG"]) == ["84", "01", None]
        assert _texts(frame["COM"]) == ["01001", "97101", "75056"]

    def test_tsv_codes(self, tmp_path):
        path = _write(tmp_path, "c.tsv", "code\tn\n007\t1\n7\t2\n")
        assert _texts(load_table(path).frame["code"]) == ["007", "7"]

    def test_plain_numbers_are_unchanged(self, tmp_path):
        text = "a,b,c,d\n0,0.5,-3,1e3\n10,0.25,4,2.5\n"
        path = _write(tmp_path, "n.csv", text)
        loaded = load_table(path)
        expected = pd.read_csv(io.StringIO(text))
        pd.testing.assert_frame_equal(loaded.frame, expected)
        assert loaded.metadata.warnings == ()

    def test_long_integer_in_float_column_stays_text(self, tmp_path):
        path = _write(tmp_path, "ids.csv", "id,x\n9007199254740993,1\n,2\n")
        loaded = load_table(path)
        assert _texts(loaded.frame["id"]) == ["9007199254740993", None]

    def test_long_integer_without_missing_stays_exact_int64(self, tmp_path):
        path = _write(tmp_path, "ids.csv", "id\n9007199254740993\n1\n")
        frame = load_table(path).frame
        assert frame["id"].dtype == "int64"
        assert int(frame["id"].iloc[0]) == 9007199254740993

    def test_text_columns_forces_text(self, tmp_path):
        path = _write(tmp_path, "t.csv", "a,b\n1,2\n3,4\n")
        frame = load_table(path, options=LoadOptions(text_columns=("b",))).frame
        assert _texts(frame["b"]) == ["2", "4"]
        assert frame["a"].dtype == "int64"

    def test_text_columns_with_header_false(self, tmp_path):
        path = _write(tmp_path, "t.csv", "1,2\n3,4\n")
        options = LoadOptions(header=False, text_columns=["column_2"])
        frame = load_table(path, options=options).frame
        assert _texts(frame["column_2"]) == ["2", "4"]

    def test_unknown_text_column_is_refused(self, tmp_path):
        path = _write(tmp_path, "t.csv", "a,b\n1,2\n")
        with pytest.raises(InvalidIngestionOptionsError, match="text_columns"):
            load_table(path, options=LoadOptions(text_columns=("c",)))

    def test_value_options_are_refused_outside_delimited_text(self, tmp_path):
        path = tmp_path / "r.json"
        path.write_text(json.dumps([{"a": "01"}]), encoding="utf-8")
        for options in (LoadOptions(text_columns=("a",)), LoadOptions(na_values=("NA",))):
            with pytest.raises(InvalidIngestionOptionsError, match="CSV and TSV"):
                load_table(path, options=options)

    @pytest.mark.parametrize("bad", ["a", 1, (1,)])
    def test_option_types_are_checked(self, bad):
        with pytest.raises(InvalidIngestionOptionsError):
            LoadOptions(text_columns=cast(Any, bad))

    def test_yaml_leading_zero_scalar_stays_text(self, tmp_path):
        path = _write(tmp_path, "c.yaml", "- code: 00123\n  n: 5\n- code: 0123\n  n: 6\n- code: 123\n  n: 7\n")
        frame = load_table(path).frame
        assert list(frame["code"]) == ["00123", "0123", 123]
        assert list(frame["n"]) == [5, 6, 7]


# --------------------------------------------------------------------------- #
# NEW-R6-001: missing values
# --------------------------------------------------------------------------- #


class TestMissingValues:
    def test_marker_text_stays_text_as_in_json(self, tmp_path):
        rows = [{"iso2": "NA", "name": "Namibia"}, {"iso2": "None", "name": "null"},
                {"iso2": "N/A", "name": "NaN"}]
        csv_path = _write(tmp_path, "c.csv", "iso2,name\n" + "".join(f"{r['iso2']},{r['name']}\n" for r in rows))
        json_path = tmp_path / "c.json"
        json_path.write_text(json.dumps(rows), encoding="utf-8")
        from_csv = load_table(csv_path)
        from_json = load_table(json_path)
        for column in ("iso2", "name"):
            assert _texts(from_csv.frame[column]) == _texts(from_json.frame[column])
            assert _texts(from_csv.frame[column]) == _stdlib_column(csv_path, column)
        assert any("'iso2'" in note and "na_values" in note for note in from_csv.metadata.warnings)

    def test_empty_cells_are_missing(self, tmp_path):
        path = _write(tmp_path, "e.csv", 'a,b\n1,""\n,x\n')
        frame = load_table(path).frame
        assert frame["a"].isna().tolist() == [False, True]
        assert frame["b"].isna().tolist() == [True, False]

    def test_na_values_reads_named_markers_as_missing(self, tmp_path):
        path = _write(tmp_path, "p.csv", "species,mass\nAdelie,3750\nGentoo,NA\n")
        plain = load_table(path)
        assert _texts(plain.frame["mass"]) == ["3750", "NA"]
        assert any("'mass'" in note for note in plain.metadata.warnings)
        explicit = load_table(path, options=LoadOptions(na_values=("NA",)))
        assert explicit.frame["mass"].dtype == "float64"
        assert explicit.frame["mass"].isna().tolist() == [False, True]
        assert explicit.metadata.warnings == ()

    def test_profiler_counts_the_same_missing_cells(self, tmp_path):
        from aidatasetkit.profiling import DataProfiler

        path = _write(tmp_path, "m.csv", "k,v\nNA,1\n,2\nnull,\n")
        profile = DataProfiler().profile(load_table(path).frame)
        assert profile.column("k").missing_count == 1
        assert profile.column("v").missing_count == 1


# --------------------------------------------------------------------------- #
# Chunked profiling reads the same table as load_table.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "options"),
    [
        ("account,amount\n00123,10.00\n0123,5.00\n123,1.00\n", LoadOptions()),
        ("iso2,v\nNA,1\nZA,\nNone,3\n", LoadOptions()),
        ("iso2,v\nNA,1\nZA,NA\n", LoadOptions(na_values=("NA",))),
        ("a,b,\n1,2,\n3,4,\n", LoadOptions()),
        ("1,07\n3,4\n", LoadOptions(header=False)),
        ("a,b\n1,2\n3,4\n", LoadOptions(text_columns=("b",))),
        ("id,x\n9007199254740993,1\n,2\n", LoadOptions()),
    ],
)
def test_chunked_profile_matches_the_loaded_table(tmp_path, text, options):
    from aidatasetkit.evidence.fingerprint import dataset_fingerprint
    from aidatasetkit.profiling.chunked import profile_delimited_chunks

    path = _write(tmp_path, "c.csv", text)
    loaded = load_table(path, options=options)
    chunked = profile_delimited_chunks(path, options=options, chunk_rows=1)
    assert chunked.population_fingerprint == dataset_fingerprint(loaded.frame)


# --------------------------------------------------------------------------- #
# NEW-R6-004: SQLite storage classes
# --------------------------------------------------------------------------- #


def _sqlite(tmp_path: Path, rows: list[tuple]) -> Path:
    path = tmp_path / "t.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE t (i INTEGER, n INTEGER, r NUMERIC(10,2), s TEXT, big INTEGER, m)")
    connection.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?)", rows)
    connection.commit()
    connection.close()
    return path


def _issue_codes(frame: pd.DataFrame) -> set[str]:
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector

    profile = DataProfiler().profile(frame)
    return {issue.code for issue in DataQualityInspector().inspect(frame, profile=profile).issues}


def _issue_messages(frame: pd.DataFrame) -> str:
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector

    profile = DataProfiler().profile(frame)
    report = DataQualityInspector().inspect(frame, profile=profile)
    return " ".join(i.message for i in report.issues if i.code == "possible_numeric_stored_as_text")


class TestSqlite:
    def test_columns_get_numeric_dtypes(self, tmp_path):
        path = _sqlite(tmp_path, [(1, None, 1.25, "a", 2**60, "x"), (2, 5, 2, "b", 1, 3)])
        frame = load_table(path).frame
        assert frame["i"].dtype == "int64"
        assert str(frame["n"].dtype) == "Int64"
        assert frame["n"].isna().tolist() == [True, False]
        assert frame["r"].dtype == "float64"
        assert frame["r"].tolist() == [1.25, 2.0]
        assert frame["s"].dtype == object
        assert frame["big"].dtype == "int64" and int(frame["big"].iloc[0]) == 2**60
        assert frame["m"].dtype == object and frame["m"].tolist() == ["x", 3]

    def test_values_match_sqlite3(self, tmp_path):
        rows = [(i, i if i % 3 else None, i * 1.25, str(i), i, None) for i in range(1, 30)]
        path = _sqlite(tmp_path, rows)
        frame = load_table(path).frame
        connection = sqlite3.connect(path)
        oracle = connection.execute("SELECT i, n, r FROM t").fetchall()
        connection.close()
        got = [
            (int(i), None if pd.isna(n) else int(n), float(r))
            for i, n, r in zip(frame["i"], frame["n"], frame["r"])
        ]
        assert got == oracle
        assert frame["m"].isna().all() and frame["m"].dtype == object

    def test_integer_beyond_float_precision_mixed_with_real_stays_object(self, tmp_path):
        path = _sqlite(tmp_path, [(1, 1, 2**53 + 1, "a", 1, None), (2, 2, 0.5, "b", 2, None)])
        frame = load_table(path).frame
        assert frame["r"].dtype == object
        assert frame["r"].tolist() == [2**53 + 1, 0.5]

    def test_real_column_profiles_numeric_without_text_warning(self, tmp_path):
        from aidatasetkit.profiling import DataProfiler

        path = _sqlite(tmp_path, [(i, i, i * 1.25, "a", i, None) for i in range(1, 51)])
        frame = load_table(path).frame
        assert str(DataProfiler().profile(frame).column("r").detected_kind) == "numeric"
        assert "possible_numeric_stored_as_text" not in _issue_codes(frame)

    def test_numbers_held_as_object_are_not_called_text(self):
        objects = pd.DataFrame({"total": pd.Series([float(i) + 0.99 for i in range(40)], dtype=object)})
        texts = pd.DataFrame({"total": [f"{i}.99" for i in range(40)]})
        assert "stored as text" not in _issue_messages(objects)
        assert "stored as Python objects" in _issue_messages(objects)
        assert "stored as text" in _issue_messages(texts)


# --------------------------------------------------------------------------- #
# NEW-R6-006: encoding detection
# --------------------------------------------------------------------------- #

WESTERN = ["Muñoz Peña", "Zürich Café", "Søren Ærø", "Ångström – Œuvre"]
ARABIC = ["أحمد علي", "وزارة المالية", "الإيرادات العامة", "مصروفات – جارية"]


def _table(names: list[str]) -> str:
    return "name,amount\n" + "".join(f"{name},{i}\n" for i, name in enumerate(names))


class TestEncodingDetection:
    def test_windows_1252_is_detected_and_decoded(self, tmp_path):
        path = _write(tmp_path, "w.csv", _table(WESTERN), "cp1252")
        loaded = load_table(path, options=LoadOptions(detect_encoding=True))
        assert loaded.metadata.encoding == "cp1252"
        assert loaded.frame["name"].tolist() == WESTERN
        assert any("cp1252" in note for note in loaded.metadata.warnings)

    def test_arabic_cp1256_is_still_detected(self, tmp_path):
        path = _write(tmp_path, "a.csv", _table(ARABIC), "cp1256")
        loaded = load_table(path, options=LoadOptions(detect_encoding=True))
        assert loaded.metadata.encoding == "cp1256"
        assert loaded.frame["name"].tolist() == ARABIC

    def test_arabic_with_latin_codes_is_cp1256(self, tmp_path):
        names = ["أحمد QAR", "محمد USD", "سارة EUR"]
        path = _write(tmp_path, "a.csv", _table(names), "cp1256")
        assert load_table(path, options=LoadOptions(detect_encoding=True)).frame["name"].tolist() == names

    def test_ambiguous_bytes_are_refused_with_both_candidates(self, tmp_path):
        mixed = _table(["Muñoz", "Peña", "Ærø"]).encode("cp1252") + _table(["أحمد", "علي", "سارة"]).encode("cp1256")
        path = tmp_path / "x.csv"
        path.write_bytes(mixed)
        with pytest.raises(EncodingError, match="cp1256.*cp1252"):
            load_table(path, options=LoadOptions(detect_encoding=True))

    def test_utf8_cut_by_the_probe_is_still_utf8(self, tmp_path):
        head = "name\n" + "a" * (64 * 1024 - 6)
        path = _write(tmp_path, "u.csv", head + "é\n" + "ü\n" * 10)
        assert detect_text_encoding(path)[0] == "utf-8"

    def test_cp1252_can_be_named(self, tmp_path):
        path = _write(tmp_path, "w.csv", _table(WESTERN), "cp1252")
        loaded = load_table(path, options=LoadOptions(encoding="windows-1252"))
        assert loaded.metadata.encoding == "cp1252"
        assert loaded.frame["name"].tolist() == WESTERN


# --------------------------------------------------------------------------- #
# NEW-R6-002 / -003: column names
# --------------------------------------------------------------------------- #


class TestColumnNames:
    def test_blank_csv_header_is_named_by_position(self, tmp_path):
        loaded = load_table(_write(tmp_path, "b.csv", "a,,c\n1,2,3\n"))
        assert list(loaded.frame.columns) == ["a", "column_2", "c"]
        assert any("column_2" in note for note in loaded.metadata.warnings)

    def test_blank_header_colliding_with_a_real_name_is_refused(self, tmp_path):
        with pytest.raises(DuplicateHeadersError, match="blank"):
            load_table(_write(tmp_path, "b.csv", "column_2,\n1,2\n"))

    def test_duplicate_header_message_shows_the_names(self, tmp_path):
        with pytest.raises(DuplicateHeadersError, match="'a'"):
            load_table(_write(tmp_path, "d.csv", "a,a\n1,2\n"))

    def test_blank_xlsx_header_is_named_by_position(self, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        path = tmp_path / "b.xlsx"
        book = openpyxl.Workbook()
        book.active.append(["a", None, "c"])
        book.active.append([1, 2, 3])
        book.save(path)
        loaded = load_table(path)
        assert list(loaded.frame.columns) == ["a", "column_2", "c"]
        assert any("column_2" in note for note in loaded.metadata.warnings)

    def test_header_false_columns_are_addressable_strings(self, tmp_path):
        from aidatasetkit.transform import apply_transform, replace_values_operation

        frame = load_table(_write(tmp_path, "h.csv", "1,?\n3,4\n"), options=LoadOptions(header=False)).frame
        assert list(frame.columns) == ["column_1", "column_2"]
        cleaned = apply_transform(frame, replace_values_operation(["column_2"], sentinels=["?"])).frame
        assert cleaned["column_2"].isna().tolist() == [True, False]


# --------------------------------------------------------------------------- #
# NEW-R6-005: bounded snapshot
# --------------------------------------------------------------------------- #


class TestSnapshot:
    def test_reads_in_bounded_chunks(self, tmp_path, monkeypatch):
        from aidatasetkit.ingestion import loader

        path = _write(tmp_path, "s.csv", "a,b\n" + "1,2\n" * 1000)
        requested: list[int] = []
        original = loader._read_bounded

        def spy(handle, most):
            real = handle.read

            class Handle:
                def read(self, size: int) -> bytes:
                    requested.append(size)
                    return real(size)

            return original(cast(Any, Handle()), most)

        monkeypatch.setattr(loader, "_read_bounded", spy)
        data, _ = loader._read_snapshot(path, 2 * 2**30)
        assert data == path.read_bytes()
        assert requested and max(requested) <= loader._SNAPSHOT_CHUNK

    def test_memory_error_is_a_resource_error(self, tmp_path, monkeypatch):
        from aidatasetkit.ingestion import loader

        path = _write(tmp_path, "s.csv", "a,b\n1,2\n")

        def boom(handle, most):
            raise MemoryError

        monkeypatch.setattr(loader, "_read_bounded", boom)
        with pytest.raises(ResourceLimitError) as info:
            load_table(path)
        assert isinstance(info.value.__cause__, MemoryError)

    def test_limit_still_refuses_a_larger_file(self, tmp_path):
        from aidatasetkit.core.exceptions import FileSizeLimitError
        from aidatasetkit.ingestion import loader

        path = _write(tmp_path, "s.csv", "a,b\n" + "1,2\n" * 100)
        with pytest.raises(FileSizeLimitError):
            loader._read_snapshot(path, 50)
