"""Gen II W11: the findings still open after the W10 re-run (D-119..).

Every test rebuilds one finding's *mechanism* on synthetic data -- no public
dataset is read. The finding IDs (``08-B1``...) are those of the examples
repository's ``FINDINGS_INDEX.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from aidatasetkit.profiling import DataQualityInspector

SEED = 11


def _issues(frame: pd.DataFrame, **kwargs):
    return DataQualityInspector().inspect(frame, **kwargs)


def _leak(report, column):
    found = [i for i in report.by_code("possible_target_leakage") if i.column == column]
    return found[0] if found else None


# --------------------------------------------------------------------------- #
# 1. Leakage through a pair of dates (D-119): 08-B1
# --------------------------------------------------------------------------- #


def _bookings(n: int = 3000) -> pd.DataFrame:
    """Arrival split over year/month-name/day; the status date follows the outcome."""
    rng = np.random.default_rng(SEED)
    arrival = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    cancelled = rng.random(n) < 0.37
    lead = rng.integers(1, 200, n)
    stay = rng.integers(1, 10, n)
    before = pd.to_timedelta(rng.integers(1, lead + 1), unit="D")
    status = np.where(cancelled, arrival - before, arrival + pd.to_timedelta(stay, unit="D"))
    return pd.DataFrame(
        {
            "arrival_date_year": arrival.year,
            "arrival_date_month": arrival.month_name(),
            "arrival_date_day_of_month": arrival.day,
            "lead_time": lead,
            "reservation_status_date": pd.Series(status).dt.strftime("%Y-%m-%d"),
            "is_canceled": cancelled.astype(int),
        }
    )


def test_a_status_date_against_a_split_arrival_date_is_flagged() -> None:
    issue = _leak(_issues(_bookings(), target="is_canceled"), "reservation_status_date")
    assert issue is not None and issue.severity.value == "error"
    assert issue.details["signals"] == ["date_difference"]
    assert issue.details["date_difference_with"].startswith("arrival_date (")
    assert issue.details["date_difference_separation_auc"] >= 0.9999
    # The arrival parts are not leaks on their own and are not flagged.
    assert _leak(_issues(_bookings(), target="is_canceled"), "arrival_date_year") is None


def test_unrelated_dates_are_not_flagged() -> None:
    frame = _bookings()
    rng = np.random.default_rng(SEED + 1)
    frame["reservation_status_date"] = (
        pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 900, len(frame)), unit="D")
    ).strftime("%Y-%m-%d")
    report = _issues(frame, target="is_canceled")
    assert not [i for i in report.by_code("possible_target_leakage")
                if "date_difference" in i.details["signals"]]


# --------------------------------------------------------------------------- #
# 2. Opt-in metrics (D-120): 02-F2, 03-M2; and 09-Q4 confirmed
# --------------------------------------------------------------------------- #


def _rare_positive(n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    y = (rng.random(n) < 0.05).astype(int)
    return pd.DataFrame({"x": rng.normal(0, 1, n) + 1.5 * y, "z": rng.normal(0, 1, n), "y": y})


def test_average_precision_is_computed_when_named() -> None:
    from aidatasetkit.validation import cross_validate

    frame = _rare_positive()
    result = cross_validate(
        frame, target="y", model="logistic_regression", positive_label=1,
        metrics=["average_precision", "roc_auc", "f1"],
    )
    assert result.primary.name == "average_precision"
    ap = result.summary_for("average_precision")
    assert 0.05 < ap.mean < result.summary_for("roc_auc").mean
    # The baseline predicts the prevalence everywhere: AP equals the base rate.
    assert abs(ap.baseline_mean - frame["y"].mean()) < 0.02


def test_default_metrics_do_not_grow() -> None:
    from aidatasetkit.validation import cross_validate

    result = cross_validate(_rare_positive(), target="y", model="logistic_regression",
                            positive_label=1)
    assert [s.name for s in result.summaries] == ["accuracy", "precision", "recall", "f1", "roc_auc"]
    assert "average_precision" not in result.folds[0].metrics


def test_multiclass_one_vs_rest_auc_is_opt_in() -> None:
    from aidatasetkit.validation import cross_validate

    rng = np.random.default_rng(SEED)
    n = 900
    y = rng.integers(0, 3, n)
    frame = pd.DataFrame({"x": y + rng.normal(0, 0.7, n), "y": [f"c{v}" for v in y]})
    result = cross_validate(frame, target="y", model="logistic_regression",
                            metrics=["f1", "roc_auc_ovr", "roc_auc"])
    assert 0.8 < result.summary_for("roc_auc_ovr").mean <= 1.0
    # Plain roc_auc stays unavailable for three classes, and is warned about
    # because it was requested.
    assert any(w.startswith("roc_auc was unavailable") for w in result.warnings)


def test_unrequested_metrics_and_stratified_caveat_under_time_folds() -> None:
    from aidatasetkit.validation import cross_validate

    rng = np.random.default_rng(SEED)
    n = 600
    x = rng.normal(size=n)
    y = np.where(x < -1, "a", np.where(x < 0, "b", np.where(x < 1.5, "c", "d")))
    frame = pd.DataFrame({"day": pd.date_range("2020-01-01", periods=n),
                          "x": x + rng.normal(0, 0.3, n), "y": y})
    result = cross_validate(frame, target="y", model="logistic_regression",
                            strategy="time_series", time_column="day",
                            metrics=["f1", "accuracy"])
    assert not [w for w in result.warnings if "roc_auc" in w]
    assert not [c for c in result.guidance.caveats if "stratified" in c]


# --------------------------------------------------------------------------- #
# 3. Advice that can be wrong (D-124): 02-F3 for every imbalance, not only < 1%
# --------------------------------------------------------------------------- #


def test_class_weight_advice_names_the_trade_and_thresholds_first() -> None:
    from aidatasetkit.validation import cross_validate

    rng = np.random.default_rng(SEED)
    n = 1200
    y = (rng.random(n) < 0.08).astype(int)
    frame = pd.DataFrame({"x": rng.normal(0, 1, n) + y, "y": y})
    result = cross_validate(frame, target="y", model="logistic_regression", positive_label=1)
    step = next(s for s in result.guidance.next_steps if "class_weight" in s)
    assert step.index("select_threshold") < step.index("class_weight")
    assert "trades precision for recall" in step
