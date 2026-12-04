"""R3-C: StatisticsEngine.sum is correctly rounded (NEW-R2C-001).

Oracles: ``math.fsum`` and the exact rational sum (``fractions.Fraction``)
rounded once to float64.
"""

from __future__ import annotations

import math
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import EmptyDataError, MissingValueError
from aidatasetkit.statistics import StatisticsEngine


def _exact(values) -> float:
    total = sum(map(Fraction, values), Fraction(0))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def test_the_registered_case() -> None:
    assert StatisticsEngine([1e16, 1, -1e16]).sum() == 1.0 == math.fsum([1e16, 1, -1e16])


@pytest.mark.parametrize(
    "values",
    [
        [0.1] * 10,
        [1e100, 1.0, -1e100, 1e-100],
        [2.0**53, 1.0, 1.0],
        [1e308, 1e308, -1e308],            # fsum overflows internally; total is finite
        [1e308, 1e308, -1e308, -1e308, 5e-324],
        [1e308, 1e308],                    # total beyond float64: +inf, as before
        [-1e308, -1e308],
        [5e-324, 5e-324, -1e-323],
    ],
)
def test_matches_the_exact_rational_sum(values) -> None:
    assert StatisticsEngine(values).sum() == _exact(values)


def test_random_wide_magnitude_samples_match_the_oracle() -> None:
    rng = np.random.default_rng(20261204)
    for _ in range(20):
        sample = rng.normal(size=500) * 10.0 ** rng.integers(-200, 200, 500)
        assert StatisticsEngine(sample).sum() == _exact(sample.tolist())
    big = rng.normal(size=200) * 1e306
    big = np.concatenate([big, -big[:150], [1e308, 1e308]])
    assert StatisticsEngine(big).sum() == _exact(big.tolist())


def test_inputs_of_other_types() -> None:
    decimals = [Decimal("0.1"), Decimal("0.2"), Decimal("0.3")]
    assert StatisticsEngine(decimals).sum() == _exact([float(d) for d in decimals])
    nullable = pd.Series([1e16, 1, None, -1e16], dtype="Float64")
    assert StatisticsEngine(nullable, nan_policy="omit").sum() == 1.0
    ints = pd.Series([2**53, 1, 1], dtype="Int64")
    assert StatisticsEngine(ints).sum() == _exact([float(2**53), 1.0, 1.0])


def test_non_finite_and_missing_semantics_are_unchanged() -> None:
    assert StatisticsEngine([math.inf, 1.0], allow_inf=True).sum() == math.inf
    assert StatisticsEngine([-math.inf, 1.0], allow_inf=True).sum() == -math.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert math.isnan(StatisticsEngine([math.inf, -math.inf], allow_inf=True).sum())
    with pytest.raises(MissingValueError):
        StatisticsEngine([1.0, math.nan])
    assert StatisticsEngine([1.0, math.nan, 2.0], nan_policy="omit").sum() == 3.0
    with pytest.raises(EmptyDataError):
        StatisticsEngine([])
    assert isinstance(StatisticsEngine([1, 2]).sum(), float)
