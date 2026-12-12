"""Gen II W10: the gaps that real-data experiments found (D-112..D-117).

Every test rebuilds one finding's *mechanism* on synthetic data -- no public
dataset is read. The finding IDs (``13-D1``...) are those of the examples
repository's ``FINDINGS_INDEX.md``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.config import KitConfig
from aidatasetkit.diagnostics.calibration import calibration_from_scores
from aidatasetkit.ingestion import LoadOptions, load_table
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.profiling import DataQualityInspector
from aidatasetkit.trends import aggregate_by_period
from aidatasetkit.validation import cross_validate, recommend_validation
from aidatasetkit.validation.leakage import duplicates_expected_by_chance

SEED = 7


def _issues(frame: pd.DataFrame, **kwargs):
    return DataQualityInspector().inspect(frame, **kwargs)


def _leak(report, column):
    found = [i for i in report.by_code("possible_target_leakage") if i.column == column]
    return found[0] if found else None


# --------------------------------------------------------------------------- #
# 1. Held-back columns are never silent (D-112): 13-D1, 04-C1, 11-A5, 08-B5
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def cars() -> pd.DataFrame:
    """A price driven by a 150-level model, a numeric column with 'NULL' text."""
    rng = np.random.default_rng(SEED)
    n = 1500
    level = rng.integers(0, 150, n)
    effect = rng.normal(0, 3, 150)
    km = rng.uniform(0, 100, n)
    km_text = [f"{v:.1f}" for v in km]
    for i in range(0, n, 60):
        km_text[i] = "NULL"
    return pd.DataFrame(
        {
            "model": [f"m{v}" for v in level],
            "km": km_text,
            "price": effect[level] + 0.05 * km + rng.normal(0, 0.3, n),
        }
    )


def test_held_back_columns_are_named_in_caveats_result_and_summary(cars) -> None:
    result = cross_validate(cars, target="price", model="ridge")
    assert result.held_back_features == {"model": "high_cardinality"}
    assert result.converted_features == ("km",)
    caveats = " ".join(c for c in result.guidance.caveats)
    assert "'model' (high_cardinality)" in caveats
    assert "converted to numbers" in caveats
    assert "Only 1 of 2 input columns were used" in result.guidance.summary
    assert any("top_levels" in step for step in result.guidance.next_steps)
    assert any("'model' was not used by the model" in w for w in result.warnings)
    assert result.to_dict()["held_back_features"] == {"model": "high_cardinality"}


def test_top_levels_policy_uses_the_many_level_column_fold_safely(cars) -> None:
    held = cross_validate(cars, target="price", model="ridge")
    used = cross_validate(
        cars,
        target="price",
        model="ridge",
        preprocessing_config=PreprocessingConfig(high_cardinality_policy="top_levels"),
    )
    assert used.held_back_features == {}
    assert used.primary.mean < 0.9 * held.primary.mean  # rmse, 50 of 150 levels
    names = used.folds[0].training.lineage["model"]
    assert len(names) == 51 and names[-1].endswith("infrequent_sklearn")


def test_training_result_records_reasons_and_conversions(cars) -> None:
    from aidatasetkit.profiling import TaskDetector
    from aidatasetkit.training import ModelTrainer

    profile = TaskDetector().detect(cars["price"], target_name="price")
    result = ModelTrainer().train(cars, target="price", model="ridge", target_profile=profile)
    assert result.held_back_reasons == {"model": "high_cardinality"}
    assert result.converted_features == ("km",)
    assert result.to_dict()["converted_features"] == ["km"]


def test_top_levels_must_be_positive_and_is_recorded_only_when_changed() -> None:
    from aidatasetkit.core.exceptions import ConfigurationError

    assert "top_levels" not in PreprocessingConfig().to_dict()
    assert PreprocessingConfig(top_levels=10).to_dict()["top_levels"] == 10
    with pytest.raises(ConfigurationError):
        PreprocessingConfig(top_levels=0)


# --------------------------------------------------------------------------- #
# 2. Missing-value markers and sentinel codes (D-113): 07-S1, 12-R3, 13-D3, 11-A2
# --------------------------------------------------------------------------- #


def test_text_markers_are_reported_with_counts() -> None:
    frame = pd.DataFrame(
        {
            "workclass": ["Private", "?", "Self", "?"] * 25,
            "weight": ["1200", "-", "1300", "1250"] * 25,
            "city_ar": ["الخرطوم", "غير معروف", "مدني", "لا يوجد"] * 25,
        }
    )
    report = _issues(frame)
    found = {i.column: i for i in report.by_code("possible_missing_value_markers")}
    assert set(found) == {"workclass", "weight", "city_ar"}
    assert found["workclass"].details["markers"] == {"?": 50}
    assert found["city_ar"].details["marker_count"] == 50
    # '-' is a missing marker, so the rest of 'weight' parses: numbers as text.
    text = report.by_code("possible_numeric_stored_as_text")
    assert [i.column for i in text] == ["weight"]
    assert text[0].details["missing_marker_count"] == 25


def test_a_column_of_markers_is_missing_not_constant() -> None:
    frame = pd.DataFrame({"rent_value": ["null"] * 50, "x": range(50)})
    report = _issues(frame)
    assert not report.by_code("constant_column")
    marker = report.by_code("possible_missing_value_markers")[0]
    assert marker.details["all_values_are_markers"] is True


def test_sentinel_codes_far_outside_the_range_are_reported() -> None:
    rng = np.random.default_rng(SEED)
    n = 2000
    pregnant = rng.choice([1, 2], n)
    pregnant[: n // 2] = 97  # "not applicable" for half the rows
    pregnant[n // 2 : n // 2 + 40] = 98
    age = rng.integers(0, 111, n)  # 97, 98, 99 are real ages here
    scaled = rng.uniform(-1, 1, n)  # -1 inside a continuous range
    frame = pd.DataFrame({"PREGNANT": pregnant, "AGE": age, "scaled": scaled})
    report = _issues(frame)
    codes = report.by_code("possible_sentinel_codes")
    assert [i.column for i in codes] == ["PREGNANT"]
    assert codes[0].details["codes"] == {"97": n // 2, "98": 40}


def test_minus_one_code_on_counts_is_reported() -> None:
    values = np.array([0, 1, 2, 3, -1] * 40)
    report = _issues(pd.DataFrame({"children": values}))
    assert report.by_code("possible_sentinel_codes")[0].details["codes"] == {"-1": 40}


def test_marker_and_code_settings_enter_the_config_only_when_changed() -> None:
    default = KitConfig().to_dict()
    for name in (
        "missing_value_markers",
        "sentinel_codes",
        "numeric_text_coerce_ratio",
        "leakage_association_warning_threshold",
        "leakage_derived_r2_threshold",
    ):
        assert name not in default
    changed = KitConfig(missing_value_markers=(" UNKNOWN ",), sentinel_codes=(-9,))
    record = changed.to_dict()
    assert record["missing_value_markers"] == ["unknown"]
    assert record["sentinel_codes"] == [-9.0]
    assert KitConfig(**record) == changed
    json.dumps(record)


def test_the_loader_names_question_mark_and_dash(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("a,b\n?,1\nx,-\ny,2\n", encoding="utf-8")
    warnings = " ".join(load_table(path).metadata.warnings)
    assert "'a'" in warnings and "?" in warnings
    assert "'b'" in warnings and "-" in warnings
    loaded = load_table(path, options=LoadOptions(na_values=("?", "-")))
    assert int(loaded.frame.isna().sum().sum()) == 2


def test_numeric_text_target_is_not_read_as_classes() -> None:
    prices = [str(1000 + 7 * i) for i in range(200)]
    prices[3] = "n.a."
    frame = pd.DataFrame({"price": prices, "x": range(200)})
    report = _issues(frame, target="price")
    assert not report.by_code("class_imbalance")


def test_cli_na_values_reads_null_as_missing(tmp_path: Path) -> None:
    noise = np.random.default_rng(SEED).normal(0, 60, 80).round(1)
    rows = ["rooms,worth"] + [f"{i % 7},{1000 + 3 * (i % 7) + noise[i]}" for i in range(80)]
    rows[5] = "4,null"
    source = tmp_path / "sales.csv"
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def run(*extra: str) -> dict:
        out = tmp_path / ("out" + "_".join(extra).replace(",", ""))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "aidatasetkit.cli.main",
                "audit",
                str(source),
                "--target",
                "worth",
                "--task",
                "regression",
                "--output",
                str(out),
                "--fail-on",
                "never",
                *extra,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        (audit,) = list(out.rglob("audit.json"))
        return json.loads(audit.read_text(encoding="utf-8"))

    assert run()["verdict"] == "blocked"
    assert run("--na-values", "null")["verdict"] != "blocked"


# --------------------------------------------------------------------------- #
# 3. Derived and deterministic leaks (D-114): 11-A1, 01-L1/L2/L3, 08-B1/B4, 09-Q1, 07-S7
# --------------------------------------------------------------------------- #


def test_a_product_of_two_inputs_is_an_error() -> None:
    rng = np.random.default_rng(SEED)
    n = 3000
    per_m2 = np.exp(rng.normal(8, 0.5, n))
    area = np.exp(rng.normal(4, 0.6, n))
    frame = pd.DataFrame(
        {
            "meter_sale_price": per_m2,
            "procedure_area": area,
            "rooms": rng.integers(1, 6, n),
            "worth": per_m2 * area,
        }
    )
    report = _issues(frame, target="worth")
    for column in ("meter_sale_price", "procedure_area"):
        issue = _leak(report, column)
        assert issue is not None and issue.severity.value == "error"
        assert "product_or_ratio_of_inputs" in issue.details["certain_signals"]
    assert _leak(report, "rooms") is None


def test_a_ratio_derived_from_the_target_source_is_an_error() -> None:
    rng = np.random.default_rng(SEED)
    n = 2000
    steps = rng.integers(50, 5000, n).astype(float)
    targets = rng.integers(1, 40, n).astype(float)
    frame = pd.DataFrame(
        {
            "steps_per_target": steps / targets,
            "new_targets": targets,
            "noise": rng.normal(size=n),
            "solution_length": steps,
        }
    )
    report = _issues(frame, target="solution_length")
    issue = _leak(report, "steps_per_target")
    assert issue is not None and issue.severity.value == "error"


def test_a_strong_monotone_association_is_flagged_below_the_extreme_threshold() -> None:
    rng = np.random.default_rng(SEED)
    n = 2000
    solution = rng.uniform(10, 100, n)
    overhead = solution / 50 + rng.normal(0, 0.15, n)  # |r| about 0.96
    frame = pd.DataFrame(
        {"overhead_ratio": overhead, "x": rng.normal(size=n), "solution": solution}
    )
    issue = _leak(_issues(frame, target="solution"), "overhead_ratio")
    assert issue is not None and issue.severity.value == "warning"
    assert "strong_association" in issue.details["signals"]
    assert 0.95 <= abs(issue.details["pearson"]) < 0.98


def test_a_column_that_separates_a_binary_target_is_flagged_whatever_its_name() -> None:
    rng = np.random.default_rng(SEED)
    n = 4000
    days = rng.integers(-300, 300, n)
    frame = pd.DataFrame(
        {"gap_days": days, "lead": rng.integers(0, 300, n), "is_canceled": (days < 0).astype(int)}
    )
    issue = _leak(_issues(frame, target="is_canceled"), "gap_days")
    # Flagged whatever its name; a perfect split alone is a warning, not a
    # certainty (D-126: petal width separates setosa just as perfectly).
    assert issue is not None and issue.severity.value == "warning"
    assert issue.details["separation_auc"] == pytest.approx(1.0)


def test_a_deterministic_relabelling_is_an_error() -> None:
    rng = np.random.default_rng(SEED)
    aqi = rng.integers(0, 500, 3000)
    bucket = pd.cut(
        aqi,
        [-1, 50, 100, 200, 300, 400, 500],
        labels=["Good", "Satisfactory", "Moderate", "Poor", "VeryPoor", "Severe"],
    )
    frame = pd.DataFrame(
        {"AQI": aqi, "pm": rng.normal(size=3000), "AQI_Bucket": bucket.astype(str)}
    )
    issue = _leak(_issues(frame, target="AQI_Bucket"), "AQI")
    assert issue is not None and issue.severity.value == "error"
    assert "deterministic_mapping" in issue.details["certain_signals"]


def test_a_name_alone_is_info_and_a_name_with_evidence_stays_a_warning() -> None:
    rng = np.random.default_rng(SEED)
    n = 2000
    y = rng.integers(0, 2, n)
    final = rng.integers(1, 4, n)
    final[:300] = 9
    y[:300] = 1  # level 9 (300 rows) is entirely the minority class
    y[300:] = (rng.random(n - 300) < 0.2).astype(int)
    frame = pd.DataFrame(
        {
            # D-127: the domain word "target" is no longer a name signal (01-L2),
            # so the name-only case uses an outcome word.
            "predicted_risk": rng.normal(size=n),
            "classification_final": final,
            "died": y,
        }
    )
    report = _issues(frame, target="died")
    named = _leak(report, "predicted_risk")
    assert named is not None and named.severity.value == "info"
    assert named.details["name_only"] is True
    final_issue = _leak(report, "classification_final")
    assert final_issue is not None and final_issue.severity.value == "warning"
    assert "pure_minority_level" in final_issue.details["signals"]


def test_cross_validation_puts_a_deterministic_leak_first() -> None:
    rng = np.random.default_rng(SEED)
    n = 600
    status = rng.choice(["Canceled", "Check-Out", "No-Show"], n)
    frame = pd.DataFrame(
        {
            "lead": rng.integers(0, 300, n),
            "status": status,
            "canceled": np.isin(status, ["Canceled", "No-Show"]).astype(int),
        }
    )
    result = cross_validate(frame, target="canceled", model="logistic_regression")
    assert result.leakage.deterministic_columns == ("status",)
    assert result.guidance.summary.startswith("Target leakage")
    assert result.guidance.caveats[0].startswith("Column(s) ['status'] determine")
    assert result.guidance.next_steps[0].startswith("Drop ['status']")


def test_info_leakage_does_not_make_scores_optimistic() -> None:
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(
        {
            "min_target": rng.normal(size=300),
            "x": rng.normal(size=300),
            "y": rng.integers(0, 2, 300),
        }
    )
    result = cross_validate(frame, target="y", model="logistic_regression")
    assert result.leakage.target_leakage_signals == ()


# --------------------------------------------------------------------------- #
# 4. Validation strategy names groups and dates (D-115): 06-H1, 09-Q3, 08-B2
# --------------------------------------------------------------------------- #


def _subjects(n_subjects: int = 30, per: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    subject = np.repeat(np.arange(1, n_subjects + 1), per)
    offset = rng.normal(0, 2, n_subjects)[subject - 1]
    x = rng.normal(size=len(subject)) + offset
    return pd.DataFrame(
        {"subject": subject, "x": x, "activity": (x + rng.normal(0, 0.5, len(x)) > 0).astype(int)}
    )


def test_auto_groups_by_a_detected_subject_column() -> None:
    frame = _subjects()
    advice = recommend_validation(frame, "activity")
    assert advice.strategy.value == "group"
    assert advice.facts["group_column"] == "subject"
    assert advice.facts["group_column_detected"] is True
    assert "chosen because its name identifies an entity" in advice.reasons[0]
    result = cross_validate(frame, target="activity", model="logistic_regression")
    assert result.plan.group_column == "subject"
    assert "subject" not in result.folds[0].training.input_columns
    assert any("detected as a group key" in note for note in result.validation_notes)


def test_an_explicit_strategy_is_not_overridden() -> None:
    result = cross_validate(
        _subjects(), target="activity", model="logistic_regression", strategy="stratified"
    )
    assert result.plan.strategy.value == "stratified"


def test_a_date_column_is_named_when_shuffled_folds_are_chosen() -> None:
    rng = np.random.default_rng(SEED)
    n = 500
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2019-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "pm": rng.normal(size=n),
            "bucket": rng.integers(0, 3, n),
        }
    )
    advice = recommend_validation(frame, "bucket")
    assert advice.strategy.value == "stratified"
    assert advice.facts["date_like_columns"] == ["Date"]
    assert any("time_column=" in c for c in advice.guidance.caveats)
    result = cross_validate(frame, target="bucket", model="logistic_regression")
    assert any("'Date'" in note for note in result.validation_notes)
    timed = cross_validate(
        frame,
        target="bucket",
        model="logistic_regression",
        strategy="time_series",
        time_column="Date",
    )
    assert timed.plan.strategy.value == "time_series"
    assert not any("stratified" in c for c in timed.guidance.caveats)


def test_a_date_split_over_year_and_month_columns_is_named() -> None:
    rng = np.random.default_rng(SEED)
    n = 400
    frame = pd.DataFrame(
        {
            "arrival_date_year": rng.choice([2015, 2016, 2017], n),
            "arrival_date_month": rng.choice(["July", "August"], n),
            "lead": rng.integers(0, 300, n),
            "y": rng.integers(0, 2, n),
        }
    )
    advice = recommend_validation(frame, "y")
    assert advice.facts["date_like_columns"] == ["arrival_date (split over year/month columns)"]


# --------------------------------------------------------------------------- #
# 5. Calibration and class-weight advice (D-116): 02-F1, 02-F3, 03-M1
# --------------------------------------------------------------------------- #


def test_calibration_worse_than_the_base_rate_is_never_well_calibrated() -> None:
    n = 28_000
    truth = np.zeros(n, dtype=int)
    truth[:30] = 1
    prob = np.full(n, 0.001)
    prob[30:120] = 0.4  # confident false alarms
    report = calibration_from_scores(truth, prob)
    assert report.brier_skill_score is not None and report.brier_skill_score < 0
    assert "well calibrated" not in report.guidance.summary
    assert "no better than the base rate" in report.guidance.summary
    assert "0.001 against 0.001" not in report.guidance.summary
    assert report.well_calibrated_ece < 0.001
    assert report.to_dict()["brier_skill_score"] == pytest.approx(report.brier_skill_score)


def test_balanced_classes_get_no_imbalance_advice() -> None:
    frame = pd.DataFrame({"x": range(2200), "y": [f"c{i % 22}" for i in range(2200)]})
    advice = recommend_validation(frame, "y")
    assert not any("accuracy will mislead" in r for r in advice.reasons)
    result = cross_validate(frame, target="y", model="knn")
    assert not any("class_weight" in s for s in result.guidance.next_steps)


def test_extreme_imbalance_recommends_thresholds_before_weights() -> None:
    rng = np.random.default_rng(SEED)
    n = 6000
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, 30, replace=False)] = 1
    frame = pd.DataFrame({"x": rng.normal(size=n) + 2 * y, "y": y})
    result = cross_validate(frame, target="y", model="logistic_regression")
    step = next(s for s in result.guidance.next_steps if "class_weight" in s)
    assert step.index("select_threshold") < step.index("class_weight")
    assert "precision" in step


# --------------------------------------------------------------------------- #
# 6. Partial periods and duplicates (D-117): 05-T1, 07-S2, 08-B3, 10-K1
# --------------------------------------------------------------------------- #


def test_a_partial_last_month_is_warned_about() -> None:
    hours = pd.date_range("2018-01-01", "2018-08-03 00:00", freq="h")
    frame = pd.DataFrame({"t": hours, "load": 1.0})
    result = aggregate_by_period(
        frame,
        time_column="t",
        frequency="month",
        aggregations=[{"column": "load", "fn": "sum", "name": "load"}],
        missing_periods="complete",
    )
    assert result.warnings == ("partial_last_period:2018-08:coverage=0.066",)
    assert result.metrics["partial_edge_periods"] == 1
    closed = aggregate_by_period(
        frame,
        time_column="t",
        frequency="month",
        aggregations=[{"column": "load", "fn": "sum", "name": "load"}],
        closed_periods_only=True,
    )
    assert not any(w.startswith("partial_") for w in closed.warnings)


def test_complete_periods_are_not_warned_about() -> None:
    days = pd.DataFrame({"t": pd.date_range("2018-01-01", "2018-12-31", freq="D"), "v": 1.0})
    result = aggregate_by_period(
        days,
        time_column="t",
        frequency="month",
        aggregations=[{"column": "v", "fn": "sum", "name": "v"}],
    )
    assert result.warnings == ()


def test_hour_ending_stamps_are_not_a_partial_first_month() -> None:
    hours = pd.date_range("2002-01-01 01:00", "2002-12-31 23:00", freq="h")
    frame = pd.DataFrame({"t": hours, "load": 1.0})
    result = aggregate_by_period(
        frame,
        time_column="t",
        frequency="month",
        aggregations=[{"column": "load", "fn": "sum", "name": "load"}],
    )
    assert result.warnings == ()


def test_equal_rows_of_few_yes_no_columns_are_expected_by_chance() -> None:
    rng = np.random.default_rng(SEED)
    n = 5000
    answers = pd.DataFrame({f"q{i}": rng.choice([1, 2], n, p=[0.1, 0.9]) for i in range(8)})
    answers["age_band"] = rng.integers(0, 5, n)
    answers["y"] = rng.integers(0, 2, n)
    _, observed, expected = duplicates_expected_by_chance(answers, SEED)
    assert observed > 0 and expected >= 0.5 * observed
    result = cross_validate(answers, target="y", model="logistic_regression")
    assert result.leakage.duplicates_expected
    assert any("Do not delete the equal rows" in s for s in result.guidance.next_steps)
    assert not any(s.startswith("Remove exact duplicate") for s in result.guidance.next_steps)


def test_copied_rich_rows_are_called_copies() -> None:
    rng = np.random.default_rng(SEED)
    n = 1500
    frame = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "y": rng.integers(0, 2, n)}
    )
    frame = pd.concat([frame, frame.iloc[:400]], ignore_index=True)
    result = cross_validate(frame, target="y", model="logistic_regression")
    assert not result.leakage.duplicates_expected
    assert any("drop_duplicates" in s for s in result.guidance.next_steps)


def test_duplicates_behind_an_identifier_are_reported() -> None:
    frame = pd.DataFrame({"ID": range(40), "x": [5, 6] * 20, "y": [1.0, 2.0] * 20})
    report = _issues(frame, id_column="ID")
    issue = report.by_code("possible_duplicates_behind_identifier")[0]
    assert issue.details["duplicate_row_count"] == 38


# --------------------------------------------------------------------------- #
# 7. A proxy for a dropped sensitive attribute (D-118): 12-R1
# --------------------------------------------------------------------------- #


def test_fairness_names_a_proxy_for_a_dropped_attribute() -> None:
    from aidatasetkit.governance import fairness_report
    from aidatasetkit.profiling import TaskDetector
    from aidatasetkit.training import ModelTrainer

    rng = np.random.default_rng(SEED)
    n = 3000
    sex = rng.choice(["M", "F"], n)
    relationship = np.where(
        sex == "M",
        rng.choice(["Husband", "Own-child"], n, p=[0.8, 0.2]),
        rng.choice(["Wife", "Own-child", "Unmarried"], n, p=[0.3, 0.3, 0.4]),
    )
    age = rng.normal(40, 10, n)
    frame = pd.DataFrame({
        "relationship": relationship, "age": age, "sex": sex,
        "income": ((relationship == "Husband") | (age > 55)).astype(int),
    })
    train, test = frame.iloc[:2000], frame.iloc[2000:]
    profile = TaskDetector().detect(train["income"], target_name="income")
    model = ModelTrainer().train(train.drop(columns="sex"), target="income",
                                 model="logistic_regression", target_profile=profile)
    report = fairness_report(model, test, target="income", sensitive="sex")
    assert [c for c, _ in report.proxy_columns] == ["relationship"]
    assert report.guidance.caveats[0].startswith("The model does not read 'sex'")
    with_attribute = ModelTrainer().train(train, target="income",
                                          model="logistic_regression", target_profile=profile)
    assert fairness_report(with_attribute, test, target="income",
                           sensitive="sex").proxy_columns == ()


def test_an_attribute_of_an_entity_is_not_a_group_key() -> None:
    """Real-data finding (hotel bookings, Mexico COVID): ``customer_type`` and
    ``PATIENT_TYPE`` were taken for identities, so group folds held out whole
    classes of rows. A typed attribute, or a column with a handful of values,
    is a category."""
    from aidatasetkit.validation.structure import group_candidates

    rows = 400
    frame = pd.DataFrame(
        {
            "customer_type": [f"t{i % 4}" for i in range(rows)],
            "PATIENT_TYPE": [1 + i % 2 for i in range(rows)],
            "patient": [i % 3 for i in range(rows)],
            "subject": [i % 40 for i in range(rows)],
        }
    )
    found = {c.column for c in group_candidates(frame, exclude=())}
    assert found == {"subject"}
