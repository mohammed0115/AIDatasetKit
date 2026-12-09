"""Bootstrap confidence interval for the mean of a small sample (G2-VAL-07).

What this does: call :func:`scipy.stats.bootstrap` with a fixed seed and the
percentile method, and return the interval as a small JSON-safe record that
says how it was computed.

What it does not do: resample anything itself. Every resample, every
percentile and every statistic comes from SciPy. The only code here checks the
input (finite numbers, at least two of them) and records the settings, so the
interval can be reproduced exactly from the record.

The percentile method is used rather than SciPy's default BCa because BCa
needs a jackknife over the sample and warns (and returns ``NaN``) when the
sample is degenerate -- every fold scoring the same, which happens with simple
models on easy data. The percentile interval is defined there and equals the
single value.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import ValidationError

__all__ = ["BootstrapInterval", "bootstrap_mean_interval"]

#: Resamples drawn by default; SciPy's own default.
DEFAULT_RESAMPLES = 9999


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """A percentile bootstrap interval for the mean.

    Attributes:
        low: Lower bound.
        high: Upper bound.
        confidence_level: For example ``0.95``.
        n_resamples: Resamples drawn by SciPy.
        method: Always ``"percentile"``.
        random_state: Seed of the generator handed to SciPy.
        sample_size: How many values the interval was computed from.
    """

    low: float
    high: float
    confidence_level: float
    n_resamples: int
    method: str
    random_state: int
    sample_size: int

    @property
    def width(self) -> float:
        """``high - low``."""
        return float(self.high - self.low)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe mapping."""
        return {
            "low": self.low,
            "high": self.high,
            "width": self.width,
            "confidence_level": self.confidence_level,
            "n_resamples": self.n_resamples,
            "method": self.method,
            "random_state": self.random_state,
            "sample_size": self.sample_size,
            "backend": "scipy.stats.bootstrap",
        }


def bootstrap_mean_interval(
    values: Any,
    *,
    confidence_level: float = 0.95,
    n_resamples: int = DEFAULT_RESAMPLES,
    random_state: int = 0,
) -> BootstrapInterval:
    """Percentile bootstrap interval of the mean, computed by SciPy.

    Args:
        values: One-dimensional finite numbers, at least two.
        confidence_level: Between 0 and 1, exclusive.
        n_resamples: Number of bootstrap resamples.
        random_state: Seed for ``numpy.random.default_rng``, handed to SciPy.

    Raises:
        ValidationError: If fewer than two values are given, a value is not
            finite, or the confidence level is outside (0, 1).
    """
    from scipy.stats import bootstrap

    sample = np.asarray(values, dtype="float64").ravel()
    if sample.size < 2:
        raise ValidationError(
            f"A bootstrap interval needs at least 2 values and got {sample.size}."
        )
    if not np.all(np.isfinite(sample)):
        raise ValidationError("A bootstrap interval needs finite values only.")
    if not 0.0 < confidence_level < 1.0:
        raise ValidationError(
            f"confidence_level must be between 0 and 1, got {confidence_level!r}."
        )
    generator = np.random.default_rng(random_state)
    # SciPy 1.15 renamed the seed argument to ``rng``; older versions (the
    # 1.11 floor) only know ``random_state``. Pass whichever this SciPy has.
    seed_keyword = "rng" if "rng" in inspect.signature(bootstrap).parameters else "random_state"
    result = bootstrap(
        (sample,),
        np.mean,
        confidence_level=confidence_level,
        n_resamples=n_resamples,
        method="percentile",
        **{seed_keyword: generator},
    )
    return BootstrapInterval(
        low=float(result.confidence_interval.low),
        high=float(result.confidence_interval.high),
        confidence_level=float(confidence_level),
        n_resamples=int(n_resamples),
        method="percentile",
        random_state=int(random_state),
        sample_size=int(sample.size),
    )
