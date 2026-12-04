"""Independent R4 behaviour probe. Synthetic data only. Prints FILE first."""
from __future__ import annotations

import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


def section(name: str) -> None:
    print(f"\n== {name}")


def show(error: BaseException) -> None:
    print(type(error).__name__, str(error).splitlines()[0][:300])


def main() -> None:
    import aidatasetkit

    print("FILE", aidatasetkit.__file__)
    print("PY", sys.version.split()[0], "PANDAS", pd.__version__, "NUMPY", np.__version__)

    section("multivariate 0 vs '0'")
    try:
        from aidatasetkit.statistics import multivariate_summary

        frame = pd.DataFrame({0: [1.0, 2.0, 3.0, 4.0], "0": [4.0, 3.0, 2.0, 1.0]})
        oracle = float(np.corrcoef(frame.iloc[:, 0], frame.iloc[:, 1])[0, 1])
        print("ORACLE", round(oracle, 10))
        print("COLS", [(type(c).__name__, c) for c in frame.columns])
        result = multivariate_summary(frame, columns=(0, "0"), include_vif=False)
        print("NAMES", result.columns)
        print("MATRIX", result.correlation_matrix)
        print("WARN", result.warnings)
        print("STATUS", result.status)
    except Exception as error:
        show(error)

    section("multivariate duplicate real label")
    try:
        from aidatasetkit.statistics import multivariate_summary

        dup = pd.DataFrame([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], columns=["a", "a"])
        print(multivariate_summary(dup, columns=("a",), include_vif=False).status)
    except Exception as error:
        show(error)

    section("multivariate 1 vs True columns")
    try:
        from aidatasetkit.statistics import multivariate_summary

        mixed = pd.DataFrame([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])
        mixed.columns = [1, True]
        print("COLS", [(type(c).__name__, c) for c in mixed.columns])
        if mixed.shape[1] == 2:
            result = multivariate_summary(mixed, columns=(1, True), include_vif=False)
            print("MATRIX", result.correlation_matrix)
            print("WARN", result.warnings)
        else:
            print("COLLAPSED", mixed.shape[1])
    except Exception as error:
        show(error)

    section("frequency to_dict")
    try:
        from aidatasetkit.statistics import FrequencyTable

        for sample in ([0, "0", 0, "0"], [1, "1", 1], [True, "True", True]):
            try:
                print(sample, FrequencyTable(sample).to_dict())
            except Exception as error:
                print(sample, type(error).__name__, str(error).splitlines()[0][:180])
    except Exception as error:
        show(error)

    section("assign_rule_segments")
    try:
        from aidatasetkit.segmentation import assign_rule_segments

        frame = pd.DataFrame({0: [1, 2, 3], "0": [10, 20, 30]})
        assigned = assign_rule_segments(
            frame, [{"name": "hi", "column": 0, "op": "gt", "value": 1}]
        )
        print("INT_COL", list(assigned.frame["segment"]))
        assigned_s = assign_rule_segments(
            frame, [{"name": "hi", "column": "0", "op": "gt", "value": 15}]
        )
        print("STR_COL", list(assigned_s.frame["segment"]))
    except Exception as error:
        show(error)
        traceback.print_exc()

    section("category counts 0 vs '0'")
    try:
        from aidatasetkit.visualization.preparation import ChartPreparer

        labels, counts, folded, total = ChartPreparer()._category_counts(
            pd.Series([0, "0", 0, "0", 1])
        )
        print("LABELS", labels, "COUNTS", counts, "FOLDED", folded, "TOTAL", total)
    except Exception as error:
        show(error)

    section("target to_dict collision")
    try:
        from aidatasetkit.core.types import TargetProfile, TaskType

        profile = TargetProfile(
            task_type=TaskType.CLASSIFICATION,
            n_classes=2,
            class_counts={1: 2, "1": 3},
            class_ratios={1: 0.4, "1": 0.6},
        )
        payload = profile.to_dict()
        print("COUNTS", payload["class_counts"], "RATIOS", payload["class_ratios"])
    except Exception as error:
        show(error)

    section("text lengths")
    try:
        from aidatasetkit.profiling.profiler import DataProfiler

        frame = pd.DataFrame(
            {
                "flags": pd.Series([True, False, True], dtype="category"),
                "words": pd.Series(["أب", "🙂", "e\u0301"], dtype="category"),
                "raw": pd.Series(["ab", b"", "abcd", 3.5]),
            }
        )
        profile = DataProfiler().profile(frame)
        for column in profile.column_profiles:
            print("COL", column.name, "KIND", column.detected_kind, "TEXT", column.text)
    except Exception as error:
        show(error)
        traceback.print_exc()

    section("serialization collision")
    try:
        try:
            from aidatasetkit.core.serialization import canonical_json
        except ImportError:
            from aidatasetkit.evidence.serialization import canonical_json
        print(canonical_json({1: "a", "1": "b"}))
    except Exception as error:
        show(error)

    section("html controls")
    try:
        from aidatasetkit.evidence.report import render_report

        name = "مجموعة\u200e\x1b<script>\u202e"
        html = render_report(
            {
                "verdict": "ok",
                "dataset": {"name": name},
                "findings": [
                    {
                        "severity": "high",
                        "code": "X",
                        "message": "click\x7f\" onclick=alert(1) \u202a",
                    }
                ],
            }
        )
        print("HAS_ESC", "\x1b" in html, "HAS_BIDI", "\u202e" in html, "HAS_C1DEL", "\x7f" in html)
        print("HAS_SCRIPT_TAG", "<script>" in html)
        print("HAS_ARABIC", "مجموعة" in html, "HAS_LRM", "\u200e" in html)
        print("VISIBLE_ESC", "\\x1b" in html, "VISIBLE_BIDI", "\\u202e" in html)
        print("VISIBLE_DEL", "\\x7f" in html, "ONCLICK_RAW", "onclick=alert" in html)
        title = html[html.find("<title>") : html.find("</title>")]
        print("TITLE", title)
    except Exception as error:
        show(error)
        traceback.print_exc()

    section("csv stray quote")
    try:
        from aidatasetkit.ingestion import load_table
        from aidatasetkit.ingestion.types import LoadOptions

        path = Path(tempfile.mkdtemp()) / "q.csv"
        path.write_text('a,b\n1,"2\n3,4\n', encoding="utf-8")
        try:
            print(load_table(path))
        except Exception as error:
            show(error)
        named = Path(tempfile.mkdtemp()) / "named.csv"
        named.write_text('a,b\n1,"2\n3,4\n', encoding="utf-8")
        try:
            print(load_table(named, options=LoadOptions(delimiter=",")))
        except Exception as error:
            show(error)
        ragged = Path(tempfile.mkdtemp()) / "r.csv"
        ragged.write_text("a,b,c\n1,2\n", encoding="utf-8")
        try:
            print(load_table(ragged))
        except Exception as error:
            show(error)
    except Exception as error:
        show(error)

    section("datetime")
    try:
        from aidatasetkit.profiling.datetime import summarize_datetime

        naive = pd.Series(pd.to_datetime(["2020-01-01", "NaT", "2020-01-03"]))
        aware = naive.dt.tz_localize("UTC")
        millis = naive.astype("datetime64[ms]")
        for label, series in (("naive", naive), ("utc", aware), ("ms", millis)):
            summary = summarize_datetime(series, expected_cadence=None)
            print(
                label,
                None
                if summary is None
                else (
                    str(summary.minimum),
                    str(summary.maximum),
                    summary.distinct_valid_count,
                    summary.duplicate_timestamp_count,
                    summary.missing_count,
                ),
            )
            print(label, "VIEW", series.array.view("i8").tolist())
    except Exception as error:
        show(error)
        traceback.print_exc()

    section("sqlite")
    try:
        from aidatasetkit.ingestion.sqlite import _connect

        path = Path(tempfile.mkdtemp()) / "t.sqlite"
        raw = sqlite3.connect(path)
        raw.execute("create table t (n integer)")
        raw.execute("insert into t values (1)")
        raw.commit()
        raw.close()
        con = _connect(path)
        print("QUERY_ONLY", con.execute("pragma query_only").fetchone()[0])
        if hasattr(con, "getconfig"):
            print("DEFENSIVE", con.getconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE))
            print("TRUSTED", con.getconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA))
            print("EXT", con.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION))
        else:
            print("NO_GETCONFIG")
        con.close()
    except Exception as error:
        show(error)
        traceback.print_exc()


if __name__ == "__main__":
    main()
