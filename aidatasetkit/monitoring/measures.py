"""Distribution comparisons for one column: SciPy tests plus the population stability index.

Every test and distance is SciPy's:

* numeric: ``scipy.stats.ks_2samp`` (two-sample Kolmogorov-Smirnov) and
  ``scipy.stats.wasserstein_distance``;
* categorical: ``scipy.stats.chi2_contingency`` on the 2 x k table of counts
  (SciPy's default Yates correction applies when the table is 2 x 2);
* both: ``scipy.spatial.distance.jensenshannon`` (base 2) of the binned
  proportions.

**Algorithm exception (D-092, recorded in D-102):** the population stability
index has no SciPy or scikit-learn function, so :func:`population_stability_index`
computes it here in one line, ``sum((c - r) * ln(c / r))`` over the bins, with
proportions of zero replaced by :data:`PSI_EPSILON` (stated, not hidden).
Numeric bins are the reference's quantiles (``numpy.quantile``), so each
reference bin holds about the same share of rows.

What this module does not do: decide anything. It returns numbers; the level
of a shift is decided in :mod:`aidatasetkit.monitoring.drift` against the
thresholds in :data:`THRESHOLDS`, each of which says where it comes from.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.monitoring.types import DriftThreshold

__all__ = [
    "DEFAULT_BINS",
    "PSI_EPSILON",
    "THRESHOLDS",
    "Comparison",
    "categorical_comparison",
    "numeric_comparison",
    "population_stability_index",
    "quantile_bin_counts",
    "threshold",
]

#: Quantile bins for a numeric column's PSI (ten bins of the reference is the
#: usual practice in credit-scoring stability reports).
DEFAULT_BINS = 10

#: A bin's proportion of zero is replaced by this before the PSI's logarithm,
#: so a category or range that is new (or gone) gives a large finite term
#: instead of infinity. Proportions are not renormalised after the replacement.
PSI_EPSILON = 1e-4

#: Every threshold the engine compares with, with its provenance.
THRESHOLDS: tuple[DriftThreshold, ...] = (
    DriftThreshold(
        "alpha", 0.05, "statistical",
        "Significance level for the Benjamini-Hochberg adjusted p-values "
        "(false discovery rate across all tests of one report).",
    ),
    DriftThreshold(
        "psi_moderate", 0.10, "rule of thumb",
        "Credit-scoring convention (Siddiqi 2006; Yurdakul 2018): PSI below 0.10 "
        "is read as no material shift, 0.10 to 0.25 as a moderate shift.",
    ),
    DriftThreshold(
        "psi_major", 0.25, "rule of thumb",
        "Same convention: PSI of 0.25 or more is read as a major shift.",
    ),
    DriftThreshold(
        "missing_rate_shift", 0.05, "rule of thumb",
        "This library's convention: a change of 5 percentage points or more in a "
        "column's missing share usually means an upstream change.",
    ),
    DriftThreshold(
        "profile_share_moderate", 0.10, "rule of thumb",
        "This library's convention for profile-only references: 10% or more of "
        "current values outside the training range or in unseen categories.",
    ),
    DriftThreshold(
        "profile_share_major", 0.25, "rule of thumb",
        "Same convention: 25% or more.",
    ),
    DriftThreshold(
        "min_rows", 30, "guard",
        "Fewer non-missing values than this on either side: no test is run "
        "(the usual rule of thumb for a sample to be roughly stable).",
    ),
    DriftThreshold(
        "chi2_min_expected", 5, "rule of thumb",
        "Cochran (1954): chi-square p-values are approximate when expected "
        "counts fall below 5; such cells are counted and reported.",
    ),
    DriftThreshold(
        "psi_epsilon", PSI_EPSILON, "guard",
        "Zero proportions are replaced by this before the PSI logarithm.",
    ),
)


def threshold(name: str, overrides: dict[str, float] | None = None) -> float:
    """The value of a named threshold, or the caller's override."""
    if overrides and name in overrides:
        return float(overrides[name])
    for entry in THRESHOLDS:
        if entry.name == name:
            return float(entry.value)
    raise KeyError(name)


@dataclass(frozen=True, slots=True)
class Comparison:
    """Raw numbers of one column's comparison (no decision)."""

    test: str | None
    statistic: float | None
    p_value: float | None
    psi: float
    jensen_shannon: float | None
    wasserstein: float | None = None
    wasserstein_scaled: float | None = None
    new_categories: int | None = None
    new_category_share: float | None = None
    low_expected_counts: int | None = None


def population_stability_index(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    *,
    epsilon: float = PSI_EPSILON,
) -> float:
    """PSI of two binned distributions given as counts or proportions over the same bins.

    ``PSI = sum_i (c_i - r_i) * ln(c_i / r_i)`` with ``r``, ``c`` the reference
    and current proportions; a proportion of zero is replaced by ``epsilon``.

    Raises:
        MonitoringError: For shapes that differ, negative counts or an empty side.
    """
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    if ref.shape != cur.shape or ref.ndim != 1 or not ref.size:
        raise MonitoringError("PSI needs two one-dimensional count vectors over the same bins.")
    if (ref < 0).any() or (cur < 0).any() or ref.sum() <= 0 or cur.sum() <= 0:
        raise MonitoringError("PSI needs non-negative counts with at least one on each side.")
    r = np.where(ref == 0, epsilon, ref / ref.sum())
    c = np.where(cur == 0, epsilon, cur / cur.sum())
    return float(np.sum((c - r) * np.log(c / r)))


def quantile_bin_counts(
    reference: np.ndarray, current: np.ndarray, bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Counts of both samples in bins cut at the reference's inner quantiles.

    The outer bins are open (``-inf`` and ``+inf``), so every current value
    lands in a bin. Tied quantiles collapse into one edge, so a column with
    few distinct values gets fewer bins.
    """
    inner = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    size = inner.size + 1
    ref_counts = np.bincount(np.searchsorted(inner, reference, side="right"), minlength=size)
    cur_counts = np.bincount(np.searchsorted(inner, current, side="right"), minlength=size)
    return ref_counts, cur_counts


def numeric_comparison(reference: np.ndarray, current: np.ndarray, *, bins: int) -> Comparison:
    """KS test, Wasserstein distance, PSI and Jensen-Shannon distance of two numeric samples."""
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import ks_2samp, wasserstein_distance

    ks = ks_2samp(reference, current)
    distance = float(wasserstein_distance(reference, current))
    spread = float(np.std(reference, ddof=1)) if reference.size > 1 else 0.0
    ref_counts, cur_counts = quantile_bin_counts(reference, current, bins)
    return Comparison(
        test="ks_2samp",
        statistic=_finite(ks.statistic),
        p_value=_finite(ks.pvalue),
        psi=population_stability_index(ref_counts, cur_counts),
        jensen_shannon=_js(jensenshannon, ref_counts, cur_counts),
        wasserstein=distance,
        wasserstein_scaled=distance / spread if spread > 0 else None,
    )


def categorical_comparison(reference: pd.Series, current: pd.Series) -> Comparison:
    """Chi-square test, PSI and Jensen-Shannon distance of two categorical samples.

    Values are compared as text, the way the library's preprocessing reads
    categories. Categories present on only one side are kept (a new category
    is a shift); their names are not returned, only their count and share.
    """
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import chi2_contingency

    ref_counts = reference.astype(str).value_counts()
    cur_counts = current.astype(str).value_counts()
    categories = list(ref_counts.index) + [c for c in cur_counts.index if c not in ref_counts]
    ref = ref_counts.reindex(categories, fill_value=0).to_numpy(dtype="float64")
    cur = cur_counts.reindex(categories, fill_value=0).to_numpy(dtype="float64")
    new = [c for c in cur_counts.index if c not in ref_counts.index]
    new_rows = float(cur_counts[new].sum()) if new else 0.0
    test = statistic = p_value = low = None
    if len(categories) >= 2:
        result = chi2_contingency(np.vstack([ref, cur]))
        test, low = "chi2_contingency", int(np.sum(np.asarray(result[3]) < 5))
        statistic, p_value = _finite(result[0]), _finite(result[1])
    return Comparison(
        test=test,
        statistic=statistic,
        p_value=p_value,
        psi=population_stability_index(ref, cur),
        jensen_shannon=_js(jensenshannon, ref, cur),
        new_categories=len(new),
        new_category_share=new_rows / float(cur.sum()),
        low_expected_counts=low,
    )


def _js(jensenshannon: Any, ref: np.ndarray, cur: np.ndarray) -> float | None:
    return _finite(jensenshannon(ref / ref.sum(), cur / cur.sum(), base=2))


def _finite(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None
