"""G2-GUI-01 (guidance helper) and G2-VAL-07 (bootstrap interval of the mean)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence.guidance import (
    Guidance,
    build_guidance,
    gap_within_interval_caveat,
    high_variation_caveat,
    imbalance_caveat,
    small_fold_caveat,
    temporal_caveat,
)
from aidatasetkit.statistics import bootstrap_mean_interval

# --------------------------------------------------------------------------- #
# Guidance
# --------------------------------------------------------------------------- #


def test_guidance_round_trips_through_json() -> None:
    block = Guidance("s", ("c1",), ("n1", "n2"))
    payload = json.loads(json.dumps(block.to_dict()))
    assert payload == {"summary": "s", "caveats": ["c1"], "next_steps": ["n1", "n2"]}


def test_guidance_is_frozen() -> None:
    block = Guidance("s")
    with pytest.raises(AttributeError):
        block.summary = "other"  # type: ignore[misc]


def test_build_guidance_drops_unfired_and_repeated_items() -> None:
    block = build_guidance("s", [None, "a", "", "a", "b"], [None, "x"])
    assert block.caveats == ("a", "b")
    assert block.next_steps == ("x",)


@pytest.mark.parametrize(("rows", "fires"), [(29, True), (12, True), (30, False), (500, False)])
def test_small_fold_caveat_fires_below_thirty_rows(rows: int, fires: bool) -> None:
    text = small_fold_caveat(rows)
    assert (text is not None) is fires
    if fires:
        assert str(rows) in text


@pytest.mark.parametrize(
    ("mean", "std", "fires"),
    [(0.8, 0.2, True), (0.8, 0.05, False), (0.0, 0.01, True), (0.0, 0.0, False),
     (None, 0.1, False), (0.8, None, False), (-10.0, 2.0, True)],
)
def test_high_variation_caveat(mean, std, fires) -> None:
    assert (high_variation_caveat("f1", mean, std) is not None) is fires


@pytest.mark.parametrize(
    ("improvement", "width", "fires"),
    [(0.01, 0.05, True), (0.05, 0.05, True), (0.2, 0.05, False), (-0.1, 0.05, True),
     (None, 0.05, False), (0.1, None, False)],
)
def test_gap_within_interval_caveat(improvement, width, fires) -> None:
    text = gap_within_interval_caveat("f1", improvement, width, baseline_name="dummy")
    assert (text is not None) is fires
    if fires:
        assert "dummy" in text


@pytest.mark.parametrize(("ratio", "fires"), [(0.05, True), (0.099, True), (0.10, False),
                                              (0.5, False), (None, False)])
def test_imbalance_caveat_fires_below_ten_percent(ratio, fires) -> None:
    assert (imbalance_caveat(ratio, 7) is not None) is fires


def test_temporal_caveat_fires_for_time_column_and_for_unused_datetimes() -> None:
    assert "'when'" in str(temporal_caveat("when"))
    assert "['d']" in str(temporal_caveat(None, ["d"]))
    assert temporal_caveat(None, []) is None


# --------------------------------------------------------------------------- #
# Bootstrap interval
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_interval_equals_scipy_bootstrap_on_a_fixed_seed(seed: int) -> None:
    from scipy.stats import bootstrap

    values = np.array([0.81, 0.77, 0.86, 0.79, 0.83, 0.74])
    expected = bootstrap(
        (values,), np.mean, method="percentile", confidence_level=0.95,
        n_resamples=9999, random_state=np.random.default_rng(seed),
    ).confidence_interval
    got = bootstrap_mean_interval(values, random_state=seed)
    assert got.low == pytest.approx(float(expected.low), abs=1e-12)
    assert got.high == pytest.approx(float(expected.high), abs=1e-12)
    assert got.low <= values.mean() <= got.high


def test_interval_is_reproducible_and_seed_sensitive() -> None:
    values = np.random.default_rng(3).normal(size=12)
    first = bootstrap_mean_interval(values, random_state=1)
    assert first == bootstrap_mean_interval(values, random_state=1)
    assert first != bootstrap_mean_interval(values, random_state=2)


def test_a_degenerate_sample_gives_the_value_without_warning() -> None:
    interval = bootstrap_mean_interval([0.8] * 5)
    assert interval.low == pytest.approx(0.8)
    assert interval.high == pytest.approx(0.8)
    assert interval.width == pytest.approx(0.0)


def test_interval_record_is_json_safe_and_complete() -> None:
    payload = json.loads(json.dumps(bootstrap_mean_interval([1.0, 2.0, 3.0]).to_dict()))
    assert payload["method"] == "percentile"
    assert payload["backend"] == "scipy.stats.bootstrap"
    assert payload["sample_size"] == 3
    assert payload["confidence_level"] == 0.95


@pytest.mark.parametrize(
    ("values", "kwargs"),
    [([1.0], {}), ([1.0, float("nan")], {}), ([1.0, 2.0], {"confidence_level": 1.0})],
)
def test_interval_refuses_unusable_input(values, kwargs) -> None:
    with pytest.raises(ValidationError):
        bootstrap_mean_interval(values, **kwargs)
