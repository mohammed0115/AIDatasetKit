"""R2-C regression tests: statistics correctness (CTO-037 R2-C).

Every expected value comes from an external oracle: scipy, numpy, sklearn-style
hand formulas, ``math.fsum`` or ``fractions.Fraction``. None comes from the
library under test.

Findings: NUM-001, NUM-011, NUM-014, NUM-015, NUM-019, NUM-020.
"""

from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats.contingency import association, expected_freq

from aidatasetkit.core.exceptions import DomainError, ValidationError
from aidatasetkit.statistics.association import (
    categorical_association,
    chi_square_independence,
    cramers_v,
)
from aidatasetkit.statistics.comparison import mann_whitney_u, ttest_independent
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.statistics.multivariate import multivariate_summary


def _frame_from_table(table: list[list[int]]) -> pd.DataFrame:
    rows: list[tuple[str, str]] = []
    for i, line in enumerate(table):
        for j, count in enumerate(line):
            rows += [(f"r{i}", f"c{j}")] * count
    return pd.DataFrame(rows, columns=["r", "c"])


# --------------------------------------------------------------------------- #
# NUM-001: Cramer's V must use the uncorrected Pearson chi-square.
# --------------------------------------------------------------------------- #

_TABLES = [
    [[5, 0], [0, 5]],
    [[20, 10], [12, 18]],
    [[10, 20, 30], [30, 20, 10]],
    [[3, 7, 9, 2, 5], [8, 1, 4, 6, 2], [5, 5, 5, 5, 5], [9, 2, 1, 8, 3]],
]


def test_num001_perfect_2x2_cramers_v_is_one() -> None:
    value = cramers_v(np.array([[5.0, 0.0], [0.0, 5.0]]))
    assert value == 1.0


@pytest.mark.parametrize("table", _TABLES)
def test_num001_cramers_v_equals_scipy_association(table: list[list[int]]) -> None:
    oracle = association(np.array(table), method="cramer", correction=False)
    assert cramers_v(np.array(table, dtype=float)) == pytest.approx(oracle, abs=1e-12)


def test_num001_hand_value_2x2() -> None:
    # chi2 uncorrected = 4.2857..., n = 60 -> V = sqrt(chi2 / 60) = 0.267261
    chi2 = stats.chi2_contingency(np.array([[20, 10], [12, 18]]), correction=False)[0]
    expected = math.sqrt(chi2 / 60)
    assert cramers_v(np.array([[20.0, 10.0], [12.0, 18.0]])) == pytest.approx(expected, abs=1e-12)
    assert expected == pytest.approx(0.267261, abs=1e-6)


def test_num001_categorical_association_v_and_recorded_convention() -> None:
    result = categorical_association(_frame_from_table([[5, 0], [0, 5]]), "r", "c")
    assert result.status == "ok"
    assert result.cramers_v == pytest.approx(1.0, abs=1e-12)
    # Chi-square/p keep Yates on dof=1 by default, and say so explicitly.
    corrected = stats.chi2_contingency(np.array([[5, 0], [0, 5]]), correction=True)
    assert result.chi2 == pytest.approx(corrected[0], abs=1e-12)
    assert result.p_value == pytest.approx(corrected[1], abs=1e-12)
    assert any("yates_continuity_correction_applied" in a for a in result.assumptions)
    assert any("cramers_v_uncorrected_pearson_chi2" in a for a in result.assumptions)


def test_num001_correction_is_an_explicit_parameter() -> None:
    table = np.array([[5.0, 0.0], [0.0, 5.0]])
    oracle = stats.chi2_contingency(table, correction=False)
    chi2, dof, p_value = chi_square_independence(table, correction=False)
    assert (chi2, dof) == (pytest.approx(oracle[0], abs=1e-12), 1)
    assert p_value == pytest.approx(oracle[1], abs=1e-12)
    result = categorical_association(
        _frame_from_table([[5, 0], [0, 5]]), "r", "c", correction=False
    )
    assert result.chi2 == pytest.approx(oracle[0], abs=1e-12)
    assert any("no_continuity_correction" in a for a in result.assumptions)


def test_num001_larger_tables_never_corrected() -> None:
    table = [[10, 20, 30], [30, 20, 10]]
    result = categorical_association(_frame_from_table(table), "r", "c")
    oracle = stats.chi2_contingency(np.array(table), correction=False)
    assert result.chi2 == pytest.approx(oracle[0], abs=1e-12)
    assert not any("yates_continuity_correction_applied" in a for a in result.assumptions)


def test_num001_zero_marginal_table_is_validation_error() -> None:
    with pytest.raises(ValidationError):
        cramers_v(np.array([[5.0, 0.0], [0.0, 0.0]]))


# --------------------------------------------------------------------------- #
# NUM-019: small-sample warning tests expected counts; dropped rows reported.
# --------------------------------------------------------------------------- #


def test_num019_small_expected_count_warns_even_when_observed_counts_are_large() -> None:
    table = [[5, 5], [5, 100]]
    assert expected_freq(np.array(table)).min() < 5  # oracle: 0.87
    result = categorical_association(_frame_from_table(table), "r", "c")
    assert "small_expected_counts" in result.warnings
    assert result.limitations


def test_num019_no_warning_when_all_expected_counts_are_large() -> None:
    table = [[50, 50], [50, 50]]
    assert expected_freq(np.array(table)).min() >= 5
    result = categorical_association(_frame_from_table(table), "r", "c")
    assert "small_expected_counts" not in result.warnings


def test_num019_rows_with_missing_category_are_counted() -> None:
    frame = _frame_from_table([[5, 5], [5, 5]])
    frame.loc[0, "c"] = None
    frame.loc[1, "r"] = None
    result = categorical_association(frame, "r", "c")
    assert result.n_used == 18
    assert result.n_excluded_missing == 2
    assert any(w.startswith("rows_with_missing_category_excluded") for w in result.warnings)


# --------------------------------------------------------------------------- #
# NUM-011: degenerate t-test / Mann-Whitney must not be "ok".
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("func", "a", "b"),
    [
        (ttest_independent, [1, 1, 1], [2, 2, 2]),
        (ttest_independent, [1, 1, 1], [1, 1, 1]),
        (mann_whitney_u, [5, 5, 5], [5, 5, 5]),
    ],
)
def test_num011_degenerate_tests_are_undefined(func, a, b) -> None:  # type: ignore[no-untyped-def]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = func(a, b)
    assert result.status == "undefined"
    assert result.warnings
    for value in (result.statistic, result.p_value):
        assert value is None or math.isfinite(value)


def test_num011_equal_var_constant_samples_undefined() -> None:
    result = ttest_independent([1, 1, 1], [2, 2, 2], equal_var=True)
    assert result.status == "undefined"


def test_num011_non_degenerate_still_equal_scipy() -> None:
    a = [1.1, 2.3, 3.1, 4.8, 5.2, 6.9]
    b = [2.2, 3.9, 4.1, 7.7, 8.1, 9.3, 10.2]
    t_res = ttest_independent(a, b)
    oracle = stats.ttest_ind(a, b, equal_var=False)
    assert t_res.status == "ok"
    assert t_res.statistic == pytest.approx(oracle.statistic, abs=1e-12)
    assert t_res.p_value == pytest.approx(oracle.pvalue, abs=1e-12)
    m_res = mann_whitney_u(a, b)
    m_oracle = stats.mannwhitneyu(a, b)
    assert m_res.status == "ok"
    assert m_res.statistic == pytest.approx(m_oracle.statistic)
    assert m_res.p_value == pytest.approx(m_oracle.pvalue, abs=1e-12)


def test_num011_one_constant_sample_is_still_valid_welch() -> None:
    a = [3.0, 3.0, 3.0, 3.0]
    b = [1.0, 2.0, 4.0, 7.0]
    with warnings.catch_warnings():
        # SciPy's precision-loss warning for the constant sample; the oracle value
        # itself is exact (Welch with one zero variance).
        warnings.simplefilter("ignore", RuntimeWarning)
        oracle = stats.ttest_ind(a, b, equal_var=False)
    result = ttest_independent(a, b)
    assert result.status == "ok"
    assert result.statistic == pytest.approx(oracle.statistic, abs=1e-12)


# --------------------------------------------------------------------------- #
# NUM-014: a constant column has no VIF.
# --------------------------------------------------------------------------- #


def test_num014_constant_column_has_no_vif_and_is_named_in_limitations() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    frame = pd.DataFrame({"a": x, "b": x * 0.5 + rng.normal(size=50) * 0.3, "k": 5.0})
    result = multivariate_summary(frame)
    names = [name for name, _value in result.vif]
    assert "k" not in names
    assert any("k" in text and "constant" in text for text in result.limitations)
    assert any(w.startswith("vif_undefined_constant_column") for w in result.warnings)
    # Non-degenerate VIF still equals the closed form 1 / (1 - R^2) for two
    # predictors, R^2 = pearson(a, b)^2 (numpy oracle).
    r = float(np.corrcoef(frame["a"], frame["b"])[0, 1])
    expected = 1.0 / (1.0 - r * r)
    for name, value in result.vif:
        assert value == pytest.approx(expected, rel=1e-9)


def test_num014_near_constant_float_noise_column_has_no_vif() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=20)
    noise = np.array([0.3, 0.1 + 0.2] * 10)
    frame = pd.DataFrame({"a": x, "b": x + rng.normal(size=20), "k": noise})
    result = multivariate_summary(frame)
    assert "k" not in [name for name, _v in result.vif]


# --------------------------------------------------------------------------- #
# NUM-015: near-constant float noise is constant, not amplified.
# --------------------------------------------------------------------------- #

_NOISE = np.array([0.3, 0.1 + 0.2, 0.3, 0.1 + 0.2])


def test_num015_fixture_is_float_noise() -> None:
    assert np.ptp(_NOISE) > 0.0
    assert np.ptp(_NOISE) < 1e-16


def test_num015_z_scores_refuse_near_constant_noise() -> None:
    with pytest.raises(DomainError):
        StatisticsEngine(_NOISE).z_scores(ddof=1)


@pytest.mark.parametrize("method", ["standard", "minmax", "robust"])
def test_num015_scaler_refuses_near_constant_noise_by_default(method: str) -> None:
    from aidatasetkit.transform.scaling import fit_table_scaler

    with pytest.raises(ValidationError):
        fit_table_scaler(pd.DataFrame({"x": _NOISE}), ["x"], method=method)


def test_num015_scaler_zeros_policy_gives_zeros_for_noise() -> None:
    from aidatasetkit.transform.scaling import fit_table_scaler

    frame = pd.DataFrame({"x": _NOISE})
    scaler = fit_table_scaler(frame, ["x"], method="standard", constant="zeros")
    assert scaler.transform(frame)["x"].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_num015_tiny_but_genuine_variation_is_not_constant() -> None:
    from aidatasetkit.transform.scaling import fit_table_scaler

    values = np.array([1e-20, 2e-20, 3e-20, 4e-20])
    mean = values.mean()
    std = values.std(ddof=0)
    expected = (values - mean) / std  # StandardScaler formula
    frame = pd.DataFrame({"x": values})
    scaler = fit_table_scaler(frame, ["x"], method="standard")
    assert scaler.transform(frame)["x"].to_numpy() == pytest.approx(expected, rel=1e-12)
    z = StatisticsEngine(values).z_scores(ddof=0)
    assert np.asarray(z) == pytest.approx(expected, rel=1e-12)


def test_num015_large_offset_genuine_variation_is_not_constant() -> None:
    values = np.array([1e9, 1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
    expected = stats.zscore(values, ddof=1)
    z = StatisticsEngine(values).z_scores(ddof=1)
    assert np.asarray(z) == pytest.approx(expected, rel=1e-9)


# --------------------------------------------------------------------------- #
# NUM-020: chunked profiler sum/mean are correctly rounded (math.fsum).
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "values",
    [
        [0.1] * 10,
        [1e16, 1.0, -1e16],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] * 3,
    ],
)
def test_num020_chunked_sum_equals_fsum(tmp_path, values: list[float]) -> None:  # type: ignore[no-untyped-def]
    from aidatasetkit.profiling.chunked import profile_delimited_chunks

    path = tmp_path / "v.csv"
    pd.DataFrame({"v": values}).to_csv(path, index=False)
    profile = profile_delimited_chunks(path, chunk_rows=1)
    column = next(c for c in profile.columns if c.name == "v")
    exact = sum(Fraction(v) for v in values)
    assert column.sum == math.fsum(values)
    assert column.sum == float(exact)
    assert column.mean == math.fsum(values) / len(values)
