"""Which rows a fitted model has already seen (Gen II, W3 guard-rail).

An explanation, a calibration curve, a threshold or a per-group metric read on
training rows describes how well the model *remembers*, not how it behaves on
new data. :class:`~aidatasetkit.training.TrainingResult` therefore keeps a
64-bit hash of every training row's feature values
(``pandas.util.hash_pandas_object``, index ignored), and
:func:`require_held_out` compares a frame against them before any of those
diagnostics runs.

The check is exact-match only: a row counts as "seen" when every feature value
and dtype equals a training row. A near-duplicate is not caught, and a frame
whose dtypes changed (a CSV round trip turning integers into floats) is not
matched -- this is a guard against the common mistake of passing the training
frame, not a proof of independence.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import HeldOutRowsError

__all__ = [
    "feature_row_hashes",
    "overlap_caveat",
    "require_held_out",
    "rows_seen_in_training",
]


def feature_row_hashes(frame: pd.DataFrame, columns: Sequence[Hashable]) -> np.ndarray:
    """Sorted, read-only uint64 hashes of ``frame[columns]``, one per row."""
    hashed = pd.util.hash_pandas_object(frame.loc[:, list(columns)], index=False)
    values = np.sort(np.asarray(hashed, dtype="uint64"))
    values.setflags(write=False)
    return values


def rows_seen_in_training(result: Any, frame: pd.DataFrame) -> int | None:
    """How many rows of ``frame`` equal a training row of ``result``.

    ``None`` when the answer is unknown: the result carries no row hashes, or
    ``frame`` lacks one of the training feature columns.
    """
    known = getattr(result, "train_row_hashes", None)
    columns = tuple(getattr(result, "input_columns", ()))
    if known is None or not columns or any(c not in frame.columns for c in columns):
        return None
    if not len(frame):
        return 0
    hashed = np.asarray(
        pd.util.hash_pandas_object(frame.loc[:, list(columns)], index=False), dtype="uint64"
    )
    return int(np.isin(hashed, known).sum())


def require_held_out(result: Any, frame: pd.DataFrame, *, purpose: str) -> int | None:
    """Refuse ``frame`` when every row of it is a training row; return the overlap.

    Args:
        result: The fitted :class:`~aidatasetkit.training.TrainingResult`.
        frame: The rows offered as held out.
        purpose: What the rows are for, used in the message ("permutation
            importance", "a calibration curve", ...).

    Returns:
        The number of rows of ``frame`` that are also training rows (a partial
        overlap is allowed and should be reported as a caveat), or ``None`` if
        it cannot be told.

    Raises:
        HeldOutRowsError: If the frame has rows and all of them are training rows.
    """
    seen = rows_seen_in_training(result, frame)
    if seen is not None and len(frame) and seen == len(frame):
        raise HeldOutRowsError(
            f"Every one of the {len(frame)} rows passed for {purpose} is a row the "
            "model was trained on. Read on training rows it shows what the model "
            "remembers, not how it behaves on new data. Pass held-out rows: a "
            "validation or test frame the model never saw."
        )
    return seen


def overlap_caveat(seen: int | None, total: int, *, purpose: str) -> str | None:
    """One sentence when some (not all) rows were also training rows."""
    if not seen:
        return None
    return (
        f"{seen} of the {total} rows used for {purpose} are exact copies of training "
        "rows; on those the model is recalling, so the result is optimistic. "
        "Remove duplicates across the split if they are not genuine repeats."
    )
