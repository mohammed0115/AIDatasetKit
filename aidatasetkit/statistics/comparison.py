"""Statistical comparison tests (G4-09).

t-test and Mann-Whitney with explicit assumptions and limitations. Never
fabricates significance claims beyond the classical test output.

A degenerate input (NUM-011) -- for example two constant samples, whose
standard error is zero, or two samples whose values are all tied -- has no
defined test statistic or p-value. SciPy answers with ``inf`` or ``nan``; this
module reports ``status="undefined"`` with the warning code
``non_finite_test_result`` and never labels such a result ``ok``. Non-finite
values are returned as ``None``.
"""

from __future__ import annotations

import math
import warnings as _warnings
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy import stats

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.arrays import NanPolicy, to_float_array
from aidatasetkit.statistics.guards import is_effectively_constant

__all__ = ["ComparisonTestResult", "ttest_independent", "mann_whitney_u"]

TestName = Literal["ttest_independent", "mann_whitney_u"]


@dataclass(frozen=True, slots=True)
class ComparisonTestResult:
    kind: str
    status: str
    test: str
    statistic: float | None
    p_value: float | None
    n_a: int
    n_b: int
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_NON_FINITE = "non_finite_test_result"


def _finished(
    test: str,
    statistic: float,
    p_value: float,
    n_a: int,
    n_b: int,
    assumptions: tuple[str, ...],
) -> ComparisonTestResult:
    """Build the result; a non-finite statistic or p-value is ``undefined``."""
    stat_ok = math.isfinite(statistic)
    p_ok = math.isfinite(p_value)
    if stat_ok and p_ok:
        return ComparisonTestResult(
            kind="statistical_comparison",
            status="ok",
            test=test,
            statistic=statistic,
            p_value=p_value,
            n_a=n_a,
            n_b=n_b,
            assumptions=assumptions,
            limitations=(),
        )
    return ComparisonTestResult(
        kind="statistical_comparison",
        status="undefined",
        test=test,
        statistic=statistic if stat_ok else None,
        p_value=p_value if p_ok else None,
        n_a=n_a,
        n_b=n_b,
        assumptions=assumptions,
        limitations=(
            "The test is undefined for this input (for example zero variance in "
            "both samples, or every value tied); no statistic or p-value is "
            "reported as a measurement.",
        ),
        warnings=(_NON_FINITE,),
    )


def ttest_independent(
    a: Any,
    b: Any,
    *,
    equal_var: bool = False,
    nan_policy: NanPolicy = "omit",
) -> ComparisonTestResult:
    assumptions = (
        "Independent samples.",
        "Approximate normality is assumed for classical Student/Welch t-tests.",
        "A small p-value is not proof of practical importance or causation.",
    )
    x = to_float_array(a, nan_policy=nan_policy, allow_inf=False)
    y = to_float_array(b, nan_policy=nan_policy, allow_inf=False)
    if x.size < 2 or y.size < 2:
        return ComparisonTestResult(
            kind="statistical_comparison",
            status="undefined",
            test="ttest_independent",
            statistic=None,
            p_value=None,
            n_a=int(x.size),
            n_b=int(y.size),
            assumptions=assumptions,
            limitations=("Each sample needs at least two finite observations.",),
        )
    if is_effectively_constant(x) and is_effectively_constant(y):
        # Both standard deviations are zero (or rounding noise): the standard
        # error is zero and t is undefined, whatever SciPy returns.
        return _finished(
            "ttest_independent", math.nan, math.nan, int(x.size), int(y.size), assumptions
        )
    with _warnings.catch_warnings():
        # Degeneracy is judged from the result below, not from SciPy's warnings.
        _warnings.simplefilter("ignore", RuntimeWarning)
        result = stats.ttest_ind(x, y, equal_var=equal_var, nan_policy="propagate")
    return _finished(
        "ttest_independent",
        float(result.statistic),
        float(result.pvalue),
        int(x.size),
        int(y.size),
        assumptions
        + (
            ("Welch unequal-variance t-test.",)
            if not equal_var
            else ("Equal-variance Student t-test.",)
        ),
    )


def mann_whitney_u(
    a: Any,
    b: Any,
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    nan_policy: NanPolicy = "omit",
) -> ComparisonTestResult:
    assumptions = (
        "Independent samples.",
        "Ordinal comparability of observations.",
        "A small p-value is not proof of practical importance or causation.",
    )
    if not is_option(alternative, ("two-sided", "less", "greater"), name="alternative"):
        raise ValidationError(
            f"alternative must be 'two-sided', 'less' or 'greater', got {alternative!r}."
        )
    x = to_float_array(a, nan_policy=nan_policy, allow_inf=False)
    y = to_float_array(b, nan_policy=nan_policy, allow_inf=False)
    if x.size < 1 or y.size < 1:
        return ComparisonTestResult(
            kind="statistical_comparison",
            status="undefined",
            test="mann_whitney_u",
            statistic=None,
            p_value=None,
            n_a=int(x.size),
            n_b=int(y.size),
            assumptions=assumptions,
            limitations=("Each sample needs at least one finite observation.",),
        )
    if np.unique(np.concatenate((x, y))).size == 1:
        # Every pooled value is tied: the tie-corrected variance of U is zero
        # and the test is undefined. Judged from the data, not from SciPy's
        # output: SciPy 1.11 returns p=1.0 here, later versions return NaN.
        return _finished(
            "mann_whitney_u", math.nan, math.nan, int(x.size), int(y.size), assumptions
        )
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            result = stats.mannwhitneyu(x, y, alternative=alternative)
    except ValueError as error:
        return ComparisonTestResult(
            kind="statistical_comparison",
            status="undefined",
            test="mann_whitney_u",
            statistic=None,
            p_value=None,
            n_a=int(x.size),
            n_b=int(y.size),
            assumptions=assumptions,
            limitations=(str(error),),
        )
    return _finished(
        "mann_whitney_u",
        float(result.statistic),
        float(result.pvalue),
        int(x.size),
        int(y.size),
        assumptions,
    )
