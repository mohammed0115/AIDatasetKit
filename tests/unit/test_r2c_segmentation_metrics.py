"""R2-C regression tests: segmentation metrics and segment comparison.

Oracles: ``numpy.average``, ``fractions.Fraction``, hand counts,
``scipy.stats.percentileofscore``, ``pandas.cut`` and plain pandas ``groupby``.

Findings: NUM-016, NUM-017, NUM-018, NUM-021, NUM-029, NEW-NUMOTHER-002,
DEF-G12-001, TD-MYPY-006, NEW-CAP-001, NEW-CAP-003 (segmentation/api.py).
"""

from __future__ import annotations

import json
import math
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.segmentation import api as S
from aidatasetkit.trends.segment_compare import compare_segments

nan = float("nan")
inf = float("inf")


def _strict_json(value: object) -> str:
    return json.dumps(value, allow_nan=False)


# --------------------------------------------------------------------------- #
# NUM-016: weighted_metric
# --------------------------------------------------------------------------- #


def test_num016_unknown_metric_is_refused() -> None:
    with pytest.raises(ValidationError):
        S.weighted_metric([1, 2, 100], [1, 1, 1], metric="median")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("values", "weights", "metric"),
    [([1, inf], [1, 1], "mean"), ([1, 2, inf], [1, 1, 1], "sum"), ([1, 2], [1, inf], "mean")],
)
def test_num016_non_finite_input_is_undefined(values, weights, metric) -> None:  # type: ignore[no-untyped-def]
    result = S.weighted_metric(values, weights, metric=metric)
    assert result.status == "undefined"
    assert result.value is None
    assert "non_finite_input" in result.warnings
    _strict_json(result.to_dict())


def test_num016_negative_weights_are_refused() -> None:
    with pytest.raises(ValidationError):
        S.weighted_metric([1, 2, 3], [1, -1, 1e-4])


def test_num016_text_is_refused_not_dropped() -> None:
    with pytest.raises(ValidationError):
        S.weighted_metric(["1,000", "2"], [1, 1])
    with pytest.raises(ValidationError):
        S.weighted_metric([1, 2], ["heavy", 1])


def test_num016_missing_pairs_are_counted() -> None:
    result = S.weighted_metric([1.0, nan, 3.0], [1.0, 1.0, 2.0])
    assert result.status == "ok"
    assert result.n == 2
    assert any(w.startswith("missing_pairs_excluded") for w in result.warnings)
    assert result.value == pytest.approx(np.average([1.0, 3.0], weights=[1.0, 2.0]))


def test_num016_finite_cases_equal_numpy_and_fraction() -> None:
    values = [0.1, 0.2, 0.7, 12.5]
    weights = [3.0, 1.0, 2.0, 0.5]
    result = S.weighted_metric(values, weights)
    assert result.status == "ok"
    assert result.warnings == ()
    exact = sum(Fraction(v) * Fraction(w) for v, w in zip(values, weights)) / sum(
        Fraction(w) for w in weights
    )
    assert result.value == pytest.approx(float(exact), rel=5e-16)
    assert result.value == pytest.approx(np.average(values, weights=weights), rel=1e-15)
    total = S.weighted_metric(values, weights, metric="sum")
    assert total.value == pytest.approx(
        float(sum(Fraction(v) * Fraction(w) for v, w in zip(values, weights))), rel=5e-16
    )


# --------------------------------------------------------------------------- #
# NUM-017: composite_metric
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("components", "weights"),
    [
        ({"a": nan, "b": 2.0}, {"a": 1, "b": 1}),
        ({"a": inf, "b": 2.0}, {"a": 1, "b": 1}),
        ({"a": 1.0, "b": 2.0}, {"a": nan, "b": 1}),
        ({"a": 1e308, "b": 1e308}, {"a": 10, "b": 10}),
    ],
)
def test_num017_non_finite_is_undefined(components, weights) -> None:  # type: ignore[no-untyped-def]
    result = S.composite_metric(components, weights)
    assert result.status == "undefined"
    assert result.value is None
    assert result.warnings
    _strict_json(result.to_dict())


def test_num017_unknown_reduce_is_refused() -> None:
    with pytest.raises(ValidationError):
        S.composite_metric({"a": 1.0, "b": 2.0}, {"a": 1, "b": 1}, reduce="bogus")  # type: ignore[arg-type]


def test_num017_text_component_is_validation_error() -> None:
    with pytest.raises(ValidationError):
        S.composite_metric({"a": "x"}, {"a": 1})  # type: ignore[dict-item]


def test_num017_finite_values_equal_fraction() -> None:
    comps = {"a": 0.1, "b": 0.2, "c": 0.3}
    weights = {"a": 1.0, "b": 2.0, "c": 3.0}
    exact = sum(Fraction(comps[k]) * Fraction(weights[k]) for k in weights)
    assert S.composite_metric(comps, weights).value == pytest.approx(float(exact), rel=5e-16)
    mean = S.composite_metric(comps, weights, reduce="weighted_mean")
    assert mean.value == pytest.approx(float(exact / 6), rel=5e-16)


# --------------------------------------------------------------------------- #
# NUM-018 / NEW-CAP-001: assign_numeric_bins
# --------------------------------------------------------------------------- #


def test_num018_out_of_range_missing_and_text_are_separate() -> None:
    frame = pd.DataFrame({"x": [1, 5, 15, "bad", nan]})
    result = S.assign_numeric_bins(frame, "x", bins=[0, 10])
    # Hand count: 1 and 5 in (0,10]; 15 out of range; 'bad' non-numeric; NaN missing.
    in_range = [k for k in result.segment_sizes if k.startswith("(") or k.startswith("[")]
    assert sum(result.segment_sizes[k] for k in in_range) == 2
    assert result.segment_sizes["<out_of_range>"] == 1
    assert result.segment_sizes["<non_numeric>"] == 1
    assert result.segment_sizes["<missing>"] == 1
    assert any("out_of_range" in w for w in result.warnings)


def test_num018_bins_equal_pandas_cut_for_in_range_values() -> None:
    values = [0.5, 1.5, 2.5, 3.5, 9.0, 10.0]
    result = S.assign_numeric_bins(pd.DataFrame({"x": values}), "x", bins=[0, 2, 5, 10])
    oracle = pd.cut(pd.Series(values), [0, 2, 5, 10], include_lowest=True).astype("string")
    assert result.frame["segment"].tolist() == oracle.tolist()
    assert result.warnings == ()


def test_num018_infinity_with_integer_bins_is_out_of_range_not_a_crash() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, inf]})
    result = S.assign_numeric_bins(frame, "x", bins=2)
    assert result.segment_sizes["<out_of_range>"] == 1


@pytest.mark.parametrize(
    ("values", "kwargs"),
    [
        ([1.0, 2.0], {"bins": [10, 0]}),
        ([1.0, 2.0], {"bins": [0, 5, 5, 10]}),
        ([1.0, 2.0], {"bins": [0, nan, 10]}),
        ([1.0, 2.0], {"bins": [0, 5, 10], "labels": ["only_one"]}),
        ([nan, nan], {"bins": 3}),
        (["a", "b"], {"bins": 3}),
        ([1.0, 2.0], {"bins": True}),
    ],
)
def test_new_cap001_bad_bins_raise_validation_error(values, kwargs) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        S.assign_numeric_bins(pd.DataFrame({"x": values}), "x", **kwargs)


# --------------------------------------------------------------------------- #
# NUM-029 / TD-MYPY-006: percentile_ranks
# --------------------------------------------------------------------------- #


def test_num029_docstring_states_half_open_interval() -> None:
    assert "(0, 100]" in (S.percentile_ranks.__doc__ or "")


def test_num029_values_equal_percentileofscore_rank() -> None:
    values = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]
    expected = [stats.percentileofscore(values, v, kind="rank") for v in values]
    assert S.percentile_ranks(values).tolist() == pytest.approx(expected)


def test_td_mypy006_every_advertised_method_works() -> None:
    values = [3.0, 1.0, 4.0, 1.0]
    for method in ("average", "min", "max", "dense", "ordinal"):
        ranks = S.percentile_ranks(values, method=method)  # type: ignore[arg-type]
        assert ranks.shape == (4,)
    # ordinal == first-occurrence order (scipy rankdata method='ordinal').
    expected = stats.rankdata(values, method="ordinal") / 4 * 100.0
    assert S.percentile_ranks(values, method="ordinal").tolist() == pytest.approx(expected.tolist())


def test_td_mypy006_unknown_method_is_validation_error() -> None:
    with pytest.raises(ValidationError):
        S.percentile_ranks([1.0, 2.0], method="bogus")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# DEF-G12-001: deterministic_score never zero-fills silently.
# --------------------------------------------------------------------------- #


def test_def_g12_001_missing_value_refused_by_default() -> None:
    with pytest.raises(ValidationError):
        S.deterministic_score(pd.DataFrame({"a": [1.0, nan]}), {"a": 1})


def test_def_g12_001_text_refused_even_with_zero_policy() -> None:
    frame = pd.DataFrame({"a": [1, "x", 3]})
    with pytest.raises(ValidationError):
        S.deterministic_score(frame, {"a": 1})
    with pytest.raises(ValidationError):
        S.deterministic_score(frame, {"a": 1}, missing="zero")


def test_def_g12_001_infinity_refused() -> None:
    with pytest.raises(ValidationError):
        S.deterministic_score(pd.DataFrame({"a": [1.0, inf]}), {"a": 1}, missing="zero")


def test_def_g12_001_explicit_zero_policy_records_count() -> None:
    out = S.deterministic_score(pd.DataFrame({"a": [1.0, nan]}), {"a": 1}, missing="zero")
    assert out["score"].tolist() == [1.0, 0.0]
    assert out.attrs["missing_values_treated_as_zero"] == {"a": 1}


def test_def_g12_001_nullable_integer_missing_is_counted() -> None:
    frame = pd.DataFrame({"a": pd.array([2, None, 5], dtype="Int64")})
    with pytest.raises(ValidationError):
        S.deterministic_score(frame, {"a": 1.0})
    out = S.deterministic_score(frame, {"a": 1.0}, missing="zero")
    assert out["score"].tolist() == [2.0, 0.0, 5.0]
    assert out.attrs["missing_values_treated_as_zero"] == {"a": 1}


def test_def_g12_001_complete_numeric_matches_numpy() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.5, 0.25, 4.0]})
    out = S.deterministic_score(frame, {"a": 2.0, "b": -1.0})
    expected = 2.0 * frame["a"].to_numpy() - frame["b"].to_numpy()
    assert out["score"].tolist() == pytest.approx(expected.tolist())
    assert out.attrs.get("missing_values_treated_as_zero", {}) == {}


def test_def_g12_001_non_finite_weight_refused() -> None:
    with pytest.raises(ValidationError):
        S.deterministic_score(pd.DataFrame({"a": [1.0]}), {"a": nan})


# --------------------------------------------------------------------------- #
# NEW-CAP-003: profile_segments with categorical keys is pandas-version stable.
# --------------------------------------------------------------------------- #


def test_new_cap003_profile_segments_observed_only_no_futurewarning() -> None:
    frame = pd.DataFrame(
        {
            "segment": pd.Categorical(["a", "a", "b"], categories=["a", "b", "zzz"]),
            "v": [1.0, 3.0, 5.0],
        }
    )
    assignment = S.SegmentAssignment(
        kind="segment_assignment",
        status="ok",
        segment_column="segment",
        frame=frame,
        segment_sizes={"a": 2, "b": 1},
        assumptions=(),
        limitations=(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        profiles = S.profile_segments(assignment, value_columns=["v"])
    oracle = frame.groupby("segment", observed=True)["v"].mean()
    assert [p.segment for p in profiles] == [str(k) for k in oracle.index]
    assert [p.metrics["v.mean"] for p in profiles] == pytest.approx(oracle.tolist())


# --------------------------------------------------------------------------- #
# NEW-NUMOTHER-002 / NUM-021: compare_segments
# --------------------------------------------------------------------------- #


def _value_row(result) -> dict:  # type: ignore[no-untyped-def]
    return next(r for r in result.frame.to_dict("records") if r["metric"] == "v")


@pytest.mark.parametrize("weighted", [False, True])
def test_new_numother002_infinite_value_is_undefined_with_warning(weighted: bool) -> None:
    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, inf, 2.0, 4.0], "w": [1.0] * 4})
    result = compare_segments(
        frame,
        segment_column="s",
        segment_a="a",
        segment_b="b",
        value_columns=["v"],
        weighted=weighted,
        weight_column="w" if weighted else None,
    )
    row = _value_row(result)
    assert row["a_value"] is None or (isinstance(row["a_value"], float) and math.isnan(row["a_value"]))
    assert row["absolute_status"] != "valid"
    assert row["percentage_status"] != "valid"
    assert any(w.startswith("non_finite_values:v:a=1") for w in result.warnings)


def test_new_numother002_text_is_refused() -> None:
    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": ["1,000", "2", "3", "5"]})
    with pytest.raises(ValidationError):
        compare_segments(frame, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"])


def test_num021_non_positive_weights_are_counted() -> None:
    frame = pd.DataFrame(
        {"s": ["a", "a", "b", "b"], "v": [10.0, 100.0, 10.0, 100.0], "w": [1, -1, 1, 0]}
    )
    result = compare_segments(
        frame, segment_column="s", segment_a="a", segment_b="b",
        value_columns=["v"], weighted=True, weight_column="w",
    )
    row = _value_row(result)
    # Oracle: np.average over the rows with positive weight.
    assert row["a_value"] == pytest.approx(np.average([10.0], weights=[1.0]))
    assert "non_positive_weights_excluded:v:a=1" in result.warnings
    assert "non_positive_weights_excluded:v:b=1" in result.warnings


def test_num021_clean_weighted_matches_numpy_without_warnings() -> None:
    frame = pd.DataFrame(
        {"s": ["a", "a", "b", "b"], "v": [10.0, 100.0, 1.0, 3.0], "w": [1.0, 3.0, 2.0, 2.0]}
    )
    result = compare_segments(
        frame, segment_column="s", segment_a="a", segment_b="b",
        value_columns=["v"], weighted=True, weight_column="w",
    )
    row = _value_row(result)
    assert row["a_value"] == pytest.approx(np.average([10.0, 100.0], weights=[1.0, 3.0]))
    assert row["b_value"] == pytest.approx(2.0)
    assert result.warnings == ()
