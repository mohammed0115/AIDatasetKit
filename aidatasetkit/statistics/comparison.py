"""Statistical comparison tests (G4-09).

t-test and Mann-Whitney with explicit assumptions and limitations. Never
fabricates significance claims beyond the classical test output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy import stats

from aidatasetkit.core.arrays import NanPolicy, to_float_array
from aidatasetkit.core.exceptions import ValidationError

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    result = stats.ttest_ind(x, y, equal_var=equal_var, nan_policy="propagate")
    return ComparisonTestResult(
        kind="statistical_comparison",
        status="ok",
        test="ttest_independent",
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_a=int(x.size),
        n_b=int(y.size),
        assumptions=assumptions + (("Welch unequal-variance t-test.",) if not equal_var else ("Equal-variance Student t-test.",)),
        limitations=(),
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
    try:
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
    return ComparisonTestResult(
        kind="statistical_comparison",
        status="ok",
        test="mann_whitney_u",
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_a=int(x.size),
        n_b=int(y.size),
        assumptions=assumptions,
        limitations=(),
    )
