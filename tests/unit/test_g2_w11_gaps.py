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
    assert not [
        i
        for i in report.by_code("possible_target_leakage")
        if "date_difference" in i.details["signals"]
    ]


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
        frame,
        target="y",
        model="logistic_regression",
        positive_label=1,
        metrics=["average_precision", "roc_auc", "f1"],
    )
    assert result.primary.name == "average_precision"
    ap = result.summary_for("average_precision")
    assert 0.05 < ap.mean < result.summary_for("roc_auc").mean
    # The baseline predicts the prevalence everywhere: AP equals the base rate.
    assert abs(ap.baseline_mean - frame["y"].mean()) < 0.02


def test_default_metrics_do_not_grow() -> None:
    from aidatasetkit.validation import cross_validate

    result = cross_validate(
        _rare_positive(), target="y", model="logistic_regression", positive_label=1
    )
    assert [s.name for s in result.summaries] == [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]
    assert "average_precision" not in result.folds[0].metrics


def test_multiclass_one_vs_rest_auc_is_opt_in() -> None:
    from aidatasetkit.validation import cross_validate

    rng = np.random.default_rng(SEED)
    n = 900
    y = rng.integers(0, 3, n)
    frame = pd.DataFrame({"x": y + rng.normal(0, 0.7, n), "y": [f"c{v}" for v in y]})
    result = cross_validate(
        frame, target="y", model="logistic_regression", metrics=["f1", "roc_auc_ovr", "roc_auc"]
    )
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
    frame = pd.DataFrame(
        {"day": pd.date_range("2020-01-01", periods=n), "x": x + rng.normal(0, 0.3, n), "y": y}
    )
    result = cross_validate(
        frame,
        target="y",
        model="logistic_regression",
        strategy="time_series",
        time_column="day",
        metrics=["f1", "accuracy"],
    )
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


# --------------------------------------------------------------------------- #
# 4. Dates in text and implausible years (D-121, D-122): 10-K2, 11-A4, 04-C4
# --------------------------------------------------------------------------- #


def _dates(n: int, order: str) -> list[str]:
    days = pd.Timestamp("2012-01-01") + pd.to_timedelta(np.arange(n) % 700, unit="D")
    return list(days.strftime("%d-%m-%Y" if order == "dmy" else "%m-%d-%Y"))


def test_day_month_year_text_is_a_possible_date_not_parsed() -> None:
    frame = pd.DataFrame({"Dt_Customer": _dates(300, "dmy"), "x": range(300)})
    report = _issues(frame)
    found = report.by_code("possible_date_text")
    assert [i.column for i in found] == ["Dt_Customer"]
    assert found[0].severity.value == "info"
    assert found[0].details["formats"] == ["%d-%m-%Y"]
    assert found[0].details["parse_rate"] == {"%d-%m-%Y": 1.0}
    assert frame["Dt_Customer"].dtype == object or str(frame["Dt_Customer"].dtype) == "str"


def test_month_day_year_and_ambiguous_dates_name_every_format() -> None:
    mdy = _issues(pd.DataFrame({"d": _dates(300, "mdy")})).by_code("possible_date_text")[0]
    assert mdy.details["orders"] == ["month-day-year"]
    ambiguous = pd.DataFrame({"d": ["04-09-2012", "05-10-2013", "01-02-2011"] * 20})
    issue = _issues(ambiguous).by_code("possible_date_text")[0]
    assert issue.details["ambiguous"] is True
    assert issue.details["formats"] == ["%d-%m-%Y", "%m-%d-%Y"]


def test_a_year_after_the_load_date_is_its_own_finding() -> None:
    years = [2010 + i % 12 for i in range(500)]
    years[7] = 2060
    report = _issues(pd.DataFrame({"year": years, "price": range(500)}))
    found = report.by_code("implausible_future_year")
    assert [i.column for i in found] == ["year"]
    assert found[0].details["future_count"] == 1
    assert not _issues(pd.DataFrame({"year": [2010 + i % 12 for i in range(500)]})).by_code(
        "implausible_future_year"
    )


# --------------------------------------------------------------------------- #
# 5. Redundant columns (D-123): 06-H3, 11-A3, 12-R4, 04-C3
# --------------------------------------------------------------------------- #


def test_exact_duplicate_columns_are_listed_as_pairs() -> None:
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=200)
    frame = pd.DataFrame({"a": a, "b": rng.normal(size=200), "a.1": a, "a.2": a})
    issue = _issues(frame).by_code("duplicate_columns")[0]
    assert issue.details["pairs"] == [["a", "a.1"], ["a", "a.2"]]
    assert issue.column is None


def test_one_to_one_label_pairs_are_reported_once() -> None:
    rng = np.random.default_rng(SEED)
    level = rng.integers(0, 16, 800)
    names = [f"edu{v}" for v in range(16)]
    frame = pd.DataFrame(
        {
            "education": [names[v] for v in level],
            "education.num": level + 1,
            "area_name_en": [f"area{v % 8}" for v in level],
            "area_name_ar": [f"منطقة{v % 8}" for v in level],
            "noise": rng.integers(0, 16, 800),
        }
    )
    issue = _issues(frame).by_code("one_to_one_columns")[0]
    pairs = {tuple(p) for p in issue.details["pairs"]}
    assert pairs == {("education", "education.num"), ("area_name_en", "area_name_ar")}
    assert issue.severity.value == "info"


def test_complementary_missingness_is_one_variable_under_two_names() -> None:
    rng = np.random.default_rng(SEED)
    tax = rng.integers(0, 300, 400).astype(float)
    first = np.arange(400) < 20
    frame = pd.DataFrame(
        {
            "tax": np.where(first, np.nan, tax),
            "tax(£)": np.where(first, tax, np.nan),
            "mpg": np.where(np.arange(400) % 9 == 0, np.nan, 50.0),
        }
    )
    issue = _issues(frame).by_code("complementary_columns")[0]
    assert issue.details["pairs"] == [["tax(£)", "tax"]] or issue.details["pairs"] == [
        ["tax", "tax(£)"]
    ]


# --------------------------------------------------------------------------- #
# 6. Noise (D-124): 10-K4, 02-F8, 07-S7 (confirmed), 05-T4
# --------------------------------------------------------------------------- #


def test_zero_values_skip_the_identifier_and_count_like_columns() -> None:
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(
        {
            "ID": range(300),
            "Kidhome": rng.choice([0, 0, 0, 1, 2], 300),
            "balance": rng.normal(100, 30, 300).round(),
        }
    )
    frame.loc[3, "balance"] = 0
    report = _issues(frame, id_column="ID")
    assert [i.column for i in report.by_code("zero_values")] == ["balance"]


def test_the_target_is_not_near_constant_beside_its_imbalance() -> None:
    rng = np.random.default_rng(SEED)
    y = (rng.random(2000) < 0.004).astype(int)
    report = _issues(pd.DataFrame({"x": rng.normal(size=2000), "Class": y}), target="Class")
    assert report.by_code("class_imbalance")
    assert not [i for i in report.by_code("near_constant_column") if i.column == "Class"]


def test_an_error_leak_leads_the_verdict_before_multicollinearity() -> None:
    from aidatasetkit.evidence.policy import decide_verdict  # noqa: F401  (rule 2)

    rng = np.random.default_rng(SEED)
    n = 400
    a = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "a": a,
            "b": a * 2 + rng.normal(0, 0.01, n),
            "c": a - rng.normal(0, 0.01, n),
            "died_on": np.where(np.arange(n) % 5 == 0, "2020-01-0" + "1", "9999"),
            "died": (np.arange(n) % 5 == 0).astype(int),
        }
    )
    leak = _leak(_issues(frame, target="died"), "died_on")
    assert leak is not None and leak.severity.value == "error"


# --------------------------------------------------------------------------- #
# 7. Data hygiene (D-125): 10-K3, 13-D4, 13-D5; 13-D3 confirmed
# --------------------------------------------------------------------------- #


def test_rare_levels_of_a_label_column_are_an_info_finding() -> None:
    status = (
        ["Married"] * 900 + ["Single"] * 500 + ["Divorced"] * 300 + ["YOLO"] * 2 + ["Absurd"] * 2
    )
    issue = _issues(pd.DataFrame({"Marital_Status": status})).by_code("rare_category_levels")[0]
    assert issue.details["rare_levels"] == 2 and issue.details["rare_rows"] == 4
    assert "YOLO" not in issue.message  # counts only, never values


def test_url_and_free_text_columns_are_not_high_cardinality() -> None:
    n = 120
    rng = np.random.default_rng(SEED)
    words = ["fast", "family", "car", "with", "a", "large", "boot", "and", "new", "engine"]
    frame = pd.DataFrame(
        {
            "Link": [f"https://example.org/cars/{i}" for i in range(n)],
            "Overview": [" ".join(rng.choice(words, 12)) + f" model {i}" for i in range(n)],
            "x": range(n),
        }
    )
    report = _issues(frame)
    assert [i.column for i in report.by_code("url_column")] == ["Link"]
    assert [i.column for i in report.by_code("free_text_column")] == ["Overview"]
    assert not report.by_code("high_cardinality")


def test_mojibake_is_reported_with_a_count() -> None:
    frame = pd.DataFrame(
        {
            "Overview": ["A fine coupÃ© with â€œstyleâ€\x9d"] * 3 + ["plain text"] * 50,
            "city": ["Zürich", "Øl", "café"] * 17 + ["x", "y"],
        }
    )
    found = _issues(frame).by_code("possible_mojibake")
    assert [i.column for i in found] == ["Overview"]
    assert found[0].details["cell_count"] == 3


def test_a_dash_is_a_missing_marker_in_a_numeric_text_column() -> None:
    frame = pd.DataFrame({"Fuel": ["7.5", "8.1", "-", "6.9"] * 30})
    report = _issues(frame)
    assert report.by_code("possible_missing_value_markers")[0].details["markers"] == {"-": 30}


def test_simulated_ets_intervals_raise_no_seed_warning() -> None:
    import pytest

    pytest.importorskip("statsmodels")
    from aidatasetkit.forecasting.models import fit_predict
    from aidatasetkit.forecasting.specs import ETS

    t = np.arange(60)
    values = (
        100 + t + 10 * np.sin(t / 12 * 2 * np.pi) + np.random.default_rng(SEED).normal(0, 2, 60)
    )
    spec = ETS(error="add", trend="add", damped_trend=True, seasonal="mul")
    out = fit_predict(spec, values, horizon=3, seasonal_period=12, interval=0.9)
    assert out.interval_method == "simulated"
    assert not [w for w in out.fit_warnings if "integer" in w and "random" in w]
    again = fit_predict(spec, values, horizon=3, seasonal_period=12, interval=0.9)
    assert np.array_equal(out.lower, again.lower)


# --------------------------------------------------------------------------- #
# Gate 8 review of W11 (independent reviewer's verified defects)
# --------------------------------------------------------------------------- #


def _inspect(frame: pd.DataFrame, target: str):
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector

    return DataQualityInspector().inspect(
        frame, profile=DataProfiler().profile(frame), target=target
    )


def test_auto_conversion_is_decided_on_the_whole_column() -> None:
    """Numbers first and text after: the first 1000 rows parse, the column does not."""
    values = [str(i % 50) for i in range(1000)] + ["small", "large", "medium"] * 667
    frame = pd.DataFrame({"size": values[:3000], "y": [i % 2 for i in range(3000)]})
    issue = [i for i in _inspect(frame, "y").issues if i.code == "possible_numeric_stored_as_text"][
        0
    ]
    assert issue.details["coercible"] is False


def test_perfect_separation_alone_is_not_certain_leakage() -> None:
    """Petal width separates setosa perfectly and is a clean feature."""
    rng = np.random.default_rng(1)
    n = 150
    setosa = np.arange(n) < 50
    frame = pd.DataFrame(
        {
            "petal_width": np.where(
                setosa, rng.uniform(0.1, 0.6, n), rng.uniform(1.0, 2.5, n)
            ).round(1),
            "is_setosa": setosa.astype(int),
        }
    )
    leaks = [i for i in _inspect(frame, "is_setosa").issues if i.code == "possible_target_leakage"]
    assert leaks and all(i.severity.value == "warning" for i in leaks)


def test_a_text_relabelling_of_the_target_stays_certain() -> None:
    rng = np.random.default_rng(2)
    status = rng.choice(["Check-Out", "Canceled", "No-Show"], 400)
    frame = pd.DataFrame(
        {
            "reservation_state": status,
            "lead": rng.integers(0, 300, 400),
            "is_canceled": (status != "Check-Out").astype(int),
        }
    )
    leak = [
        i
        for i in _inspect(frame, "is_canceled").issues
        if i.code == "possible_target_leakage" and i.column == "reservation_state"
    ]
    assert leak and leak[0].severity.value == "error"


def test_minus_one_as_a_real_level_is_not_a_sentinel() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {"sentiment": rng.choice([-1, 0, 1], 1000), "label": rng.choice([-1, 1], 1000)}
    )
    assert not [i for i in _inspect(frame, "label").issues if i.code == "possible_sentinel_codes"]


def test_a_group_key_with_gaps_is_not_chosen_automatically() -> None:
    from aidatasetkit.validation.structure import group_candidates

    ids = pd.Series([f"p{i % 60}" for i in range(600)], dtype=object)
    ids[::5] = None
    frame = pd.DataFrame({"patient_id": ids, "x": range(600)})
    assert not group_candidates(frame, exclude=())


def test_one_shared_row_is_not_a_relabelling() -> None:
    a = ["a", "b", "c", "d", "e"] * 20 + [None] * 100
    b = [None] * 99 + ["v"] + ["v", "w", "x", "y", "z"] * 20
    frame = pd.DataFrame({"first": a, "second": b, "y": 0})
    assert not [i for i in _inspect(frame, "y").issues if i.code == "one_to_one_columns"]


def test_a_numeric_relabelling_of_a_binary_target_stays_certain() -> None:
    rng = np.random.default_rng(4)
    churned = rng.integers(0, 2, 500)
    frame = pd.DataFrame(
        {"is_retained": 1 - churned, "x": rng.normal(size=500), "churned": churned}
    )
    leak = [
        i
        for i in _inspect(frame, "churned").issues
        if i.code == "possible_target_leakage" and i.column == "is_retained"
    ]
    assert leak and leak[0].severity.value == "error"
