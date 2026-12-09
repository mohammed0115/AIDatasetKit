"""G2-MON-01 and G2-MON-03: data drift per column and the drift report.

Oracles: SciPy (ks_2samp, wasserstein_distance, chi2_contingency, jensenshannon,
false_discovery_control) on the same samples, and the PSI computed by hand on a
fixed table.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, false_discovery_control, ks_2samp, wasserstein_distance

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.lifecycle import signature_from_training
from aidatasetkit.monitoring import (
    DRIFT_REPORT_SCHEMA,
    PSI_EPSILON,
    RECOMMENDATIONS,
    SEVERITIES,
    THRESHOLDS,
    detect_drift,
    population_stability_index,
    quantile_bin_counts,
)
from aidatasetkit.monitoring.measures import categorical_comparison
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer, TrainingResult


def _frame(n: int = 800, seed: int = 0, shift: float = 0.0, plans=("basic", "plus", "family"),
           p=(0.5, 0.3, 0.2)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "tenure": rng.normal(30 + shift, 10, n),
        "spend": rng.normal(100, 20, n),
        "plan": rng.choice(list(plans), n, p=list(p)),
    })


def _fit(frame: pd.DataFrame) -> TrainingResult:
    data = frame.assign(churn=np.where(frame["tenure"] < 28, "yes", "no"))
    profile = TaskDetector().detect(data["churn"], target_name="churn", positive_label="yes")
    return ModelTrainer().train(data, target="churn", model="logistic_regression",
                                target_profile=profile)


# --------------------------------------------------------------------------- #
# PSI
# --------------------------------------------------------------------------- #


def test_psi_equals_the_hand_computed_value_on_a_fixed_table() -> None:
    expected = (0.4 - 0.5) * math.log(0.4 / 0.5) + 0.0 + (0.3 - 0.2) * math.log(0.3 / 0.2)
    assert population_stability_index([50, 30, 20], [40, 30, 30]) == pytest.approx(expected,
                                                                                    abs=1e-15)
    assert expected == pytest.approx(0.0628608659, abs=1e-9)
    # Proportions give the same value as counts.
    assert population_stability_index([0.5, 0.3, 0.2], [0.4, 0.3, 0.3]) == pytest.approx(expected)


def test_psi_replaces_a_zero_proportion_by_the_stated_epsilon() -> None:
    expected = (0.5 - 1.0) * math.log(0.5 / 1.0) + (0.5 - PSI_EPSILON) * math.log(0.5 / PSI_EPSILON)
    assert population_stability_index([10, 0], [5, 5]) == pytest.approx(expected, abs=1e-12)


def test_psi_of_identical_distributions_is_zero_and_refuses_bad_tables() -> None:
    assert population_stability_index([3, 4, 5], [6, 8, 10]) == 0.0
    for ref, cur in (([1, 2], [1, 2, 3]), ([0, 0], [1, 1]), ([1, -1], [1, 1]), ([], [])):
        with pytest.raises(MonitoringError):
            population_stability_index(ref, cur)


def test_categorical_psi_and_chi_square_equal_the_fixed_table() -> None:
    ref = pd.Series(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    cur = pd.Series(["a"] * 40 + ["b"] * 30 + ["c"] * 30)
    numbers = categorical_comparison(ref, cur)
    assert numbers.psi == pytest.approx(population_stability_index([50, 30, 20], [40, 30, 30]))
    chi2, p, _, _ = chi2_contingency(np.array([[50, 30, 20], [40, 30, 30]]))
    assert (numbers.statistic, numbers.p_value) == (pytest.approx(chi2), pytest.approx(p))
    assert numbers.new_categories == 0 and numbers.new_category_share == 0.0


def test_quantile_bins_hold_equal_reference_shares_and_catch_every_current_value() -> None:
    reference = np.arange(1000, dtype=float)
    ref_counts, cur_counts = quantile_bin_counts(reference, np.array([-1e9, 500.0, 1e9]), 10)
    assert list(ref_counts) == [100] * 10
    assert cur_counts.sum() == 3 and cur_counts[0] == 1 and cur_counts[-1] == 1


# --------------------------------------------------------------------------- #
# Frame reference: equal to SciPy, identical -> no drift, shifted -> drift
# --------------------------------------------------------------------------- #


def test_identical_samples_show_no_drift() -> None:
    reference = _frame()
    report = detect_drift(reference, reference.copy())
    assert [f.level for f in report.features] == ["none", "none", "none"]
    assert report.severity == "none" and report.recommendation == "none"
    assert report.top_features == () and report.drifted_features == ()
    assert all(f.psi == pytest.approx(0.0, abs=1e-12) for f in report.features)


def test_two_samples_of_one_distribution_show_no_material_drift() -> None:
    report = detect_drift(_frame(seed=1), _frame(seed=2))
    assert not report.drifted_features
    assert report.severity in ("none", "low")


def test_shifted_numeric_and_categorical_columns_drift() -> None:
    reference = _frame(seed=1)
    current = _frame(seed=2, shift=8.0, p=(0.2, 0.3, 0.5))
    report = detect_drift(reference, current)
    assert set(report.drifted_features) == {"tenure", "plan"}
    assert report.feature("spend").level in ("none", "minor")
    assert report.severity == "high"
    assert report.top_features[0] in ("tenure", "plan")
    assert report.recommendation == "collect labels"


def test_statistics_equal_scipy_on_the_same_samples() -> None:
    reference = _frame(seed=1)
    current = _frame(seed=2, shift=3.0, plans=("basic", "plus", "gold"))
    report = detect_drift(reference, current, bins=10)
    tenure = report.feature("tenure")
    ks = ks_2samp(reference["tenure"], current["tenure"])
    assert tenure.test == "ks_2samp"
    assert tenure.statistic == pytest.approx(ks.statistic, abs=0)
    assert tenure.p_value == pytest.approx(ks.pvalue, rel=1e-12)
    distance = wasserstein_distance(reference["tenure"], current["tenure"])
    assert tenure.wasserstein == pytest.approx(distance, rel=1e-12)
    assert tenure.wasserstein_scaled == pytest.approx(distance / reference["tenure"].std())
    ref_counts, cur_counts = quantile_bin_counts(reference["tenure"].to_numpy(),
                                                 current["tenure"].to_numpy(), 10)
    assert tenure.psi == pytest.approx(population_stability_index(ref_counts, cur_counts))
    assert tenure.jensen_shannon == pytest.approx(
        jensenshannon(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum(), base=2))

    plan = report.feature("plan")
    table = pd.crosstab(
        np.r_[np.zeros(len(reference)), np.ones(len(current))],
        np.r_[reference["plan"].to_numpy(), current["plan"].to_numpy()],
    ).to_numpy()
    chi2, p, _, _ = chi2_contingency(table)
    assert plan.test == "chi2_contingency"
    assert plan.statistic == pytest.approx(chi2) and plan.p_value == pytest.approx(p)
    assert plan.new_categories == 1
    assert plan.new_category_share == pytest.approx((current["plan"] == "gold").mean())

    raw = [f.p_value for f in report.features]
    assert [f.adjusted_p_value for f in report.features] == pytest.approx(
        list(false_discovery_control(raw, method="bh")))


def test_missing_rate_change_is_reported_and_raises_the_level() -> None:
    reference = _frame(seed=1)
    current = _frame(seed=1).copy()
    current.loc[current.index[:200], "spend"] = np.nan
    report = detect_drift(reference, current)
    spend = report.feature("spend")
    assert spend.reference_missing_rate == 0.0
    assert spend.current_missing_rate == pytest.approx(0.25)
    assert spend.missing_shift and spend.level == "moderate"
    assert not report.feature("tenure").missing_shift


def test_minimum_sample_guard_gives_unknown_not_a_decision() -> None:
    reference = _frame(n=400)
    current = _frame(n=20, seed=3, shift=20.0)
    report = detect_drift(reference, current)
    assert {f.status for f in report.features} == {"insufficient"}
    assert {f.level for f in report.features} == {"unknown"}
    assert all(f.p_value is None and f.psi is None for f in report.features)
    assert report.severity == "low"
    assert any("Too few rows" in c for c in report.guidance.caveats)
    lowered = detect_drift(reference, current, thresholds={"min_rows": 10})
    assert lowered.feature("tenure").level == "major"


def test_columns_types_and_identifiers_are_handled_explicitly() -> None:
    reference = _frame(n=300).assign(
        when=pd.date_range("2025-01-01", periods=300, freq="D"),
        customer=[f"C{i}" for i in range(300)],
        code=np.arange(300) % 3,
    )
    current = _frame(n=300, seed=4).assign(
        when=pd.date_range("2026-01-01", periods=300, freq="D"),
        customer=[f"D{i}" for i in range(300)],
        code=(np.arange(300) % 3).astype(str),
        extra=1.0,
    ).drop(columns=["spend"])
    report = detect_drift(reference, current, exclude=["plan"])
    assert report.missing_columns == ("spend",) and report.extra_columns == ("extra",)
    assert report.feature("when").status == "skipped"
    assert report.feature("customer").status == "skipped"
    assert "identifier" in report.feature("customer").reason
    assert report.feature("code").status == "type_changed"
    assert report.feature("code").drifted
    assert "plan" not in [f.name for f in report.features]
    assert report.recommendation == "investigate"
    assert report.severity == "medium"


def test_threshold_overrides_are_recorded_and_unknown_names_refused() -> None:
    reference, current = _frame(seed=1), _frame(seed=2, shift=1.0)
    report = detect_drift(reference, current, thresholds={"psi_moderate": 0.001})
    used = {t.name: t for t in report.thresholds}
    assert used["psi_moderate"].value == 0.001 and "caller override" in used["psi_moderate"].source
    assert used["psi_major"].kind == "rule of thumb"
    assert used["alpha"].kind == "statistical"
    assert {t.name for t in report.thresholds} == {t.name for t in THRESHOLDS}
    with pytest.raises(MonitoringError, match="Unknown threshold"):
        detect_drift(reference, current, thresholds={"psi": 0.1})


def test_refusals() -> None:
    reference = _frame(n=50)
    with pytest.raises(MonitoringError):
        detect_drift(reference, reference.iloc[:0])
    with pytest.raises(MonitoringError):
        detect_drift(reference.iloc[:0], reference)
    with pytest.raises(MonitoringError):
        detect_drift(reference, pd.DataFrame({"other": [1, 2]}))
    with pytest.raises(MonitoringError):
        detect_drift(reference, reference, columns=["nope"])
    with pytest.raises(MonitoringError):
        detect_drift(reference, reference, bins=1)
    with pytest.raises(MonitoringError, match="input profile"):
        detect_drift(object(), reference)


def test_frames_are_not_modified_and_the_report_is_json_with_schema() -> None:
    reference, current = _frame(seed=1), _frame(seed=2, shift=5.0)
    before_ref, before_cur = reference.copy(deep=True), current.copy(deep=True)
    report = detect_drift(reference, current)
    pd.testing.assert_frame_equal(reference, before_ref)
    pd.testing.assert_frame_equal(current, before_cur)
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["schema"] == DRIFT_REPORT_SCHEMA
    assert payload["severity"] in SEVERITIES and payload["recommendation"] in RECOMMENDATIONS
    assert payload["guidance"]["summary"] and payload["guidance"]["next_steps"]
    assert "basic" not in json.dumps(payload["features"])  # no category values copied
    with pytest.raises(AttributeError):
        report.severity = "none"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Profile-only reference (a model, no rows)
# --------------------------------------------------------------------------- #


def test_a_fitted_model_alone_gives_range_category_and_missing_checks() -> None:
    model = _fit(_frame(n=500, seed=1))
    current = _frame(n=400, seed=2, shift=60.0, plans=("basic", "plus", "gold"))
    current.loc[current.index[:100], "spend"] = np.nan
    report = detect_drift(model, current)
    assert report.reference_source == "training_profile" and report.reference_rows == 500
    assert {f.status for f in report.features} == {"profile_only"}
    tenure, spend, plan = (report.feature(n) for n in ("tenure", "spend", "plan"))
    assert tenure.out_of_range_share > 0.9 and tenure.level == "major"
    assert tenure.psi is None and tenure.p_value is None
    assert plan.new_categories == 1
    assert plan.new_category_share == pytest.approx((current["plan"] == "gold").mean())
    assert spend.reference_missing_rate == 0.0 and spend.missing_shift
    assert any("Profile-only" in c for c in report.guidance.caveats)


def test_a_signature_alone_knows_only_whether_training_had_missing_values() -> None:
    model = _fit(_frame(n=500, seed=1))
    signature = signature_from_training(model)
    current = _frame(n=300, seed=2)
    report = detect_drift(signature, current)
    assert report.reference_source == "model_signature" and report.reference_rows is None
    assert report.feature("tenure").reference_missing_rate == 0.0
    assert report.feature("tenure").out_of_range_share < 0.05
    report_missing = detect_drift(signature, current.drop(columns=["plan"]))
    assert report_missing.missing_columns == ("plan",)
    assert report_missing.recommendation == "investigate"


def test_a_loaded_model_is_a_profile_reference(tmp_path) -> None:
    pytest.importorskip("skops")
    from aidatasetkit.lifecycle import load_model, save_model

    model = _fit(_frame(n=500, seed=1))
    loaded = load_model(save_model(model, tmp_path / "m").path)
    report = detect_drift(loaded, _frame(n=300, seed=2, shift=60.0))
    assert report.reference_source == "model_signature" and report.reference_rows == 500
    assert report.feature("tenure").level == "major"
