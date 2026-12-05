"""Re-check RV8-001 and RV8-002 on the fix tree, not the review branch.

The committed probe_equality.py inserts the review-tree path, which does not
contain the fix. This runs that probe's cases with the path pointed at the
detached fix checkout, then adds the variants the follow-up asks for.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

FIX = Path("/home/mohammed/.cache/r8-fix")
PROBE = Path("/home/mohammed/AIDatasetKit-r8b/docs/review/R5_R7/repro/probe_equality.py")

sys.path.insert(0, str(FIX))

import pandas as pd

import aidatasetkit
from aidatasetkit.transform.reshape import pivot
from aidatasetkit.transform.types import TransformLimits


def show(key: str, value: object) -> None:
    print(f"{key} {value}", flush=True)


def attempt(label: str, fn) -> None:
    try:
        show(label, fn())
    except Exception as exc:
        show(label, f"{type(exc).__name__}: {str(exc).split(chr(10))[0][:220]}")


def main() -> None:
    show("FILE", aidatasetkit.__file__)
    show("PANDAS", pd.__version__)
    source = PROBE.read_text(encoding="utf-8").replace(
        'sys.path.insert(0, "/home/mohammed/AIDatasetKit-r8b")',
        f'sys.path.insert(0, "{FIX}")',
    )
    show("PROBE_CASES", "probe_equality.py against the fix tree")
    exec(compile(source, str(PROBE), "exec"), {"__name__": "__main__"})

    limits = TransformLimits()

    def run(frame: pd.DataFrame, index: str) -> object:
        return pivot(
            frame,
            {"index": (index,), "columns": "c", "values": "v", "aggfunc": "sum"},
            limits=limits,
        ).frame.to_dict()

    attempt(
        "COL_1_TRUE",
        lambda: run(pd.DataFrame({"i": ["a", "a"], "c": [1, True], "v": [10, 3]}), "i"),
    )
    attempt(
        "COL_0_FALSE",
        lambda: run(pd.DataFrame({"i": ["a", "a"], "c": [0, False], "v": [10, 3]}), "i"),
    )
    attempt(
        "IDX_1_TRUE",
        lambda: run(pd.DataFrame({"i": [1, True], "c": ["x", "x"], "v": [10, 3]}), "i"),
    )
    attempt(
        "IDX_0_FALSE",
        lambda: run(pd.DataFrame({"i": [0, False], "c": ["x", "x"], "v": [10, 3]}), "i"),
    )
    attempt(
        "TRUE_AND_2",
        lambda: run(pd.DataFrame({"i": ["a", "a"], "c": [True, 2], "v": [10, 3]}), "i"),
    )
    attempt(
        "ONE_AND_1_0",
        lambda: run(pd.DataFrame({"i": ["a", "a"], "c": [1, 1.0], "v": [10, 3]}), "i"),
    )
    attempt(
        "NPBOOL_AND_1",
        lambda: run(
            pd.DataFrame({"i": ["a", "a"], "c": [1, __import__("numpy").bool_(True)], "v": [4, 5]}),
            "i",
        ),
    )

    triage = FIX / "docs/evidence/remediation/R7/PROBE_TRIAGE.csv"
    with triage.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    counts = Counter(row["classification"] for row in rows)
    row = next(item for item in rows if item["probe"] == "numeric_other/c2_new_candidates.py")
    show("TRIAGE_COUNTS", dict(counts))
    show("C2_CLASS", row["classification"])
    show("C2_NOTE_TAIL", row["note"][-180:])
    show("DONE", "r8fix")


if __name__ == "__main__":
    main()
