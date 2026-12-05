"""RV8-002: the triage row for the rolling defect still says STILL_DEFECT.

Oracle: a two-row window [1, inf]. The mean must not be 1.0, and the result
must name the non-finite value. The CSV row is read, not trusted.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home/mohammed/AIDatasetKit-r8b")

import aidatasetkit
from aidatasetkit.trends.rolling import rolling_metrics

TRIAGE = Path("/home/mohammed/AIDatasetKit-r8b/docs/evidence/remediation/R7/PROBE_TRIAGE.csv")
PROBE = "numeric_other/c2_new_candidates.py"


def main() -> None:
    print("FILE", aidatasetkit.__file__)
    print("PANDAS", pd.__version__)
    with TRIAGE.open(newline="") as handle:
        row = next(item for item in csv.DictReader(handle) if item["probe"] == PROBE)
    print("CLASSIFICATION", row["classification"])
    frame = pd.DataFrame({"t": [1, 2], "x": [1.0, float("inf")]})
    result = rolling_metrics(frame, value_column="x", window=2, metrics=("mean",), order_by="t")
    print("MEAN", result.frame.filter(like="mean").iloc[:, 0].tolist())
    print("WARN", [note for note in result.warnings if note.startswith("non_finite_values:")])


if __name__ == "__main__":
    main()
