"""Leakage checks before the scores are trusted (G2-VAL-09).

What this does:

* counts, per fold, evaluation rows that have an *exact* copy (every feature
  and the target equal) among that fold's training rows. Such a row is scored
  by a model that has already seen its answer. Rows are compared through
  :func:`pandas.util.hash_pandas_object`; only counts leave this module, never
  a value;
* collects the profiling layer's own target-leakage findings
  (``target_leakage_exact_duplicate`` and ``possible_target_leakage``) from the quality reports the trainer
  already computed on each training fold, as ``(code, column name)``.

* tells copies from coincidences (D-117): the same row count is expected by
  chance when every column has few values (13 yes/no answers and an age), and
  is not when the columns are rich. :func:`duplicates_expected_by_chance`
  shuffles each column independently (seeded, on a bounded sample) and counts
  the duplicate rows of the shuffled table: equal values that arise without
  any copying. Far more observed duplicates than that are probably copies.

What it does not do: remove rows, drop columns, or change a fold. Fixing
leakage is a decision about the data and stays with the caller.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.validation.types import FoldAssignment

__all__ = [
    "deterministic_leakage_columns",
    "duplicate_rows_across_boundary",
    "duplicates_expected_by_chance",
    "row_hashes",
    "target_leakage_signals",
]

#: Rows the chance-duplicate estimate works on; above it an evenly spaced sample.
_CHANCE_SAMPLE_ROWS = 200_000

_LEAKAGE_CODES = frozenset({"target_leakage_exact_duplicate", "possible_target_leakage"})


def row_hashes(frame: pd.DataFrame) -> np.ndarray:
    """One 64-bit hash per row over every column, index excluded."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def duplicate_rows_across_boundary(hashes: np.ndarray, fold: FoldAssignment) -> int:
    """Evaluation rows of ``fold`` whose exact copy is among its training rows."""
    return int(
        np.isin(hashes[fold.evaluation_positions], hashes[fold.train_positions]).sum()
    )


def target_leakage_signals(quality_reports: Iterable[Any]) -> tuple[tuple[str, str], ...]:
    """Distinct ``(code, column)`` target-leakage findings across fold reports.

    Informational findings are left out (D-114): a column flagged only by its
    name, with no statistic behind it, is an ``info`` note, not a reason to call
    the scores optimistic.
    """
    found: dict[tuple[str, str], None] = {}
    for report in quality_reports:
        for issue in getattr(report, "issues", ()):
            if str(issue.code) in _LEAKAGE_CODES and _severity(issue) != "info":
                found[(str(issue.code), str(issue.column))] = None
    return tuple(sorted(found))


def deterministic_leakage_columns(quality_reports: Iterable[Any]) -> tuple[str, ...]:
    """Columns with an *error*-level leakage finding in any fold (D-114).

    Those determine the target (an exact copy, a deterministic mapping, a
    product or ratio of inputs): a score with them measures the leak.
    """
    found: dict[str, None] = {}
    for report in quality_reports:
        for issue in getattr(report, "issues", ()):
            if str(issue.code) in _LEAKAGE_CODES and _severity(issue) == "error":
                found[str(issue.column)] = None
    return tuple(sorted(found))


def _severity(issue: Any) -> str:
    severity = getattr(issue, "severity", None)
    return str(getattr(severity, "value", severity))


def duplicates_expected_by_chance(frame: pd.DataFrame, seed: int) -> tuple[int, int, int]:
    """``(rows, observed duplicates, duplicates expected by chance)`` on a bounded sample.

    Observed: rows repeating an earlier row. Expected: the same count after
    shuffling every column independently, which keeps each column's values and
    frequencies and destroys any copying between rows. Columns that are
    correlated make equal rows more common than the shuffle predicts, so the
    expectation is a floor; it is used only to say "equal values are expected
    here", never to remove a row.
    """
    rows = int(len(frame))
    if rows == 0 or frame.shape[1] == 0:
        return rows, 0, 0
    sample = frame
    if rows > _CHANCE_SAMPLE_ROWS:
        positions = np.linspace(0, rows - 1, _CHANCE_SAMPLE_ROWS).astype("int64")
        sample = frame.iloc[positions]
    observed = int(pd.Series(row_hashes(sample)).duplicated().sum())
    rng = np.random.default_rng(seed)
    shuffled = pd.DataFrame({
        position: sample.iloc[:, position].to_numpy()[rng.permutation(len(sample))]
        for position in range(sample.shape[1])
    })
    expected = int(pd.Series(row_hashes(shuffled)).duplicated().sum())
    return int(len(sample)), observed, expected
