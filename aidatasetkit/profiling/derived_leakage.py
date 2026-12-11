"""Statistics behind the target-leakage check that a single equality test misses (D-114).

Real leaks found on public data (experiments 01, 08, 11) were not copies of
the target. They were a ratio derived from the solution (|r| 0.95), a number of
days between a status date and the arrival (F1 0.756 -> 0.9995), and a price per
square metre that times the area *is* the price. This module measures, on a
bounded evenly spaced sample:

* **rank association** of one numeric feature with a numeric target (Spearman
  and Pearson): ``|rho| >= 0.9999`` means the target is a monotone function of
  the feature;
* **separation** of a binary target by one numeric feature: the ROC-AUC of the
  raw feature (Mann-Whitney), folded so 0.5 is none and 1.0 is a threshold that
  splits the classes perfectly;
* **products and ratios**: ``log|y|`` regressed on ``log a`` and ``log b`` for
  every pair of strictly positive features (one Gram matrix, then a 2x2 solve
  per pair). An R^2 near 1 with exponents near +-1 means ``y = c * a^+-1 * b^+-1``.

What it does not do: decide that a column is leakage. It returns numbers; the
check in :mod:`aidatasetkit.profiling.checks` words them and chooses the
severity.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "DerivedPair",
    "SAMPLE_ROWS",
    "evenly_spaced",
    "product_ratio_pairs",
    "rank_association",
    "separation_auc",
]

#: Rows the statistics are computed on; above it an evenly spaced sample.
SAMPLE_ROWS = 20_000

#: Most positive features entering the pairwise product/ratio test.
_MAX_PAIR_FEATURES = 60

#: Exponent distance from +-1 below which a pair reads as a product or ratio.
_EXPONENT_TOLERANCE = 0.05



def _constant(values: np.ndarray) -> bool:
    """True when every value is equal; never subtracts (max - min overflows)."""
    return values.size == 0 or bool(values.min() == values.max())

def evenly_spaced(rows: int, limit: int = SAMPLE_ROWS) -> np.ndarray:
    """Positions of an evenly spaced deterministic sample of ``rows`` rows."""
    if rows <= limit:
        return np.arange(rows)
    return np.unique(np.linspace(0, rows - 1, limit).astype("int64"))


def _numeric(values: pd.Series) -> np.ndarray | None:
    if pd.api.types.is_bool_dtype(values.dtype) or not pd.api.types.is_numeric_dtype(values.dtype):
        return None
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)


def rank_association(feature: pd.Series, target: pd.Series) -> tuple[float, float] | None:
    """``(pearson, spearman)`` of two numeric series on their complete rows."""
    x, y = _numeric(feature), _numeric(target)
    if x is None or y is None:
        return None
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) < 10:
        return None
    x, y = x[keep], y[keep]
    if _constant(x) or _constant(y):
        return None
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    if not (np.isfinite(pearson) and np.isfinite(spearman)):
        return None
    return pearson, spearman


def separation_auc(feature: pd.Series, target: pd.Series) -> float | None:
    """Folded ROC-AUC of a numeric feature for a two-class target (0.5 to 1).

    Computed from ranks (Mann-Whitney U), ties shared, on complete rows.
    """
    x = _numeric(feature)
    if x is None:
        return None
    labels = target.to_numpy()
    keep = np.isfinite(x) & pd.notna(labels)
    x, labels = x[keep], labels[keep]
    classes = pd.unique(labels)
    if len(classes) != 2 or _constant(x):
        return None
    positive = labels == classes[0]
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos < 5 or n_neg < 5:
        return None
    ranks = pd.Series(x).rank().to_numpy()
    u = float(ranks[positive].sum()) - n_pos * (n_pos + 1) / 2.0
    auc = u / (n_pos * n_neg)
    return float(max(auc, 1.0 - auc))


@dataclass(frozen=True, slots=True)
class DerivedPair:
    """Two features whose product or ratio reproduces the target."""

    first: str
    second: str
    r_squared: float
    first_exponent: float
    second_exponent: float

    @property
    def exact_form(self) -> bool:
        """Whether both exponents are within tolerance of +1 or -1."""
        return all(
            abs(abs(e) - 1.0) <= _EXPONENT_TOLERANCE
            for e in (self.first_exponent, self.second_exponent)
        )

    @property
    def form(self) -> str:
        op = "x" if np.sign(self.first_exponent) == np.sign(self.second_exponent) else "/"
        return f"{self.first} {op} {self.second}"


def product_ratio_pairs(
    frame: pd.DataFrame,
    columns: Sequence[Hashable],
    target: pd.Series,
    *,
    r2_threshold: float,
) -> tuple[DerivedPair, ...]:
    """Pairs of positive features whose log-linear fit explains ``log|y|``.

    Only pairs that explain clearly more than either feature alone (single R^2
    below the threshold) are returned, so a feature that is already a monotone
    copy of the target is not reported twice. ``frame`` and ``target`` are
    expected to be the bounded sample.
    """
    y = _numeric(target)
    if y is None:
        return ()
    usable: list[tuple[str, np.ndarray]] = []
    for column in columns:
        x = _numeric(frame[column])
        if x is None:
            continue
        if not (np.all(np.isfinite(x)) and np.all(x > 0)) or _constant(x):
            continue
        usable.append((str(column), np.log(x)))
        if len(usable) >= _MAX_PAIR_FEATURES:
            break
    keep = np.isfinite(y) & (y != 0)
    if len(usable) < 2 or int(keep.sum()) < 30:
        return ()
    logy = np.log(np.abs(y[keep]))
    if _constant(logy):
        return ()
    matrix = np.column_stack([values[keep] for _, values in usable])
    matrix = matrix - matrix.mean(axis=0)
    logy = logy - logy.mean()
    gram = matrix.T @ matrix
    cross = matrix.T @ logy
    total = float(logy @ logy)
    diag = np.diag(gram)
    single = np.where(diag > 0, cross**2 / np.where(diag > 0, diag, 1.0), 0.0) / total
    found: list[DerivedPair] = []
    names = [name for name, _ in usable]
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            sub = gram[np.ix_((i, j), (i, j))]
            det = float(np.linalg.det(sub))
            if det <= 1e-12 * float(diag[i] * diag[j]):
                continue
            beta = np.linalg.solve(sub, cross[[i, j]])
            r2 = float(cross[[i, j]] @ beta) / total
            if r2 < r2_threshold or max(single[i], single[j]) >= r2_threshold:
                continue
            found.append(DerivedPair(names[i], names[j], r2, float(beta[0]), float(beta[1])))
    found.sort(key=lambda pair: -pair.r_squared)
    return tuple(found)
