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

What it does not do: remove rows, drop columns, or change a fold. Fixing
leakage is a decision about the data and stays with the caller.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.validation.types import FoldAssignment

__all__ = ["duplicate_rows_across_boundary", "row_hashes", "target_leakage_signals"]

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
    """Distinct ``(code, column)`` target-leakage findings across fold reports."""
    found: dict[tuple[str, str], None] = {}
    for report in quality_reports:
        for issue in getattr(report, "issues", ()):
            if str(issue.code) in _LEAKAGE_CODES:
                found[(str(issue.code), str(issue.column))] = None
    return tuple(sorted(found))
