"""Gen II W12: the findings still open after the W11 re-run (D-127..).

Every test rebuilds one finding's *mechanism* on synthetic data -- no public
dataset is read. The finding IDs (``01-L2``...) are those of the examples
repository's ``FINDINGS_INDEX.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from aidatasetkit.profiling import DataQualityInspector

SEED = 12


def _issues(frame: pd.DataFrame, **kwargs):
    return DataQualityInspector().inspect(frame, **kwargs)


def _leak(report, column):
    found = [i for i in report.by_code("possible_target_leakage") if i.column == column]
    return found[0] if found else None


# --------------------------------------------------------------------------- #
# 1. A name signal must refer to this target (D-127): 01-L2
# --------------------------------------------------------------------------- #


def _puzzles(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    lo = rng.integers(1, 50, n)
    hi = lo + rng.integers(1, 500, n)
    return pd.DataFrame(
        {
            "min_target": lo,
            "max_target": hi,
            "target_span_log10": np.log10(hi - lo + 1),
            "noise": rng.normal(size=n),
            "steps_above_lb": rng.integers(0, 100, n),
        }
    )


def test_the_domain_word_target_is_not_a_leak_name() -> None:
    report = _issues(_puzzles(), target="steps_above_lb")
    for column in ("min_target", "max_target", "target_span_log10"):
        assert _leak(report, column) is None, column


def test_the_word_target_still_counts_when_the_target_is_named_target() -> None:
    frame = _puzzles().rename(columns={"steps_above_lb": "target"})
    issue = _leak(_issues(frame, target="target"), "min_target")
    assert issue is not None
    assert "name_contains_target" in issue.details["signals"]


def test_outcome_words_and_the_target_name_still_count() -> None:
    frame = _puzzles()
    frame["churned"] = np.random.default_rng(SEED).integers(0, 2, len(frame))
    frame["steps_above_lb_v2"] = frame["noise"]
    report = _issues(frame, target="steps_above_lb")
    assert _leak(report, "churned").details["signals"] == ["post_outcome_name"]
    assert "name_contains_target" in _leak(report, "steps_above_lb_v2").details["signals"]


# --------------------------------------------------------------------------- #
# 2. ISO 8601 with a space separator is a strict timestamp (D-128): 05-T5
# --------------------------------------------------------------------------- #


def test_space_separated_iso_timestamps_are_inferred() -> None:
    from aidatasetkit.profiling.date_inference import infer_strict_iso

    stamps = pd.date_range("2002-12-31 01:00", periods=50, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    facts = infer_strict_iso(pd.DataFrame({"Datetime": stamps}))
    assert [c.column for c in facts.columns] == ["Datetime"]
    assert facts.columns[0].inferred_semantic_type == "datetime"


def test_two_spaces_or_a_bad_hour_are_still_refused() -> None:
    from aidatasetkit.profiling.date_inference import infer_strict_iso

    for value in ("2024-01-31  13:45:00", "2024-01-31 25:00:00", "2024-01-31 13:45"):
        assert infer_strict_iso(pd.DataFrame({"t": [value] * 10})).columns == ()


# --------------------------------------------------------------------------- #
# 3. A recognised date column is not high_cardinality (D-129): 09-Q2
# --------------------------------------------------------------------------- #


def test_a_strict_iso_date_column_is_not_high_cardinality() -> None:
    rng = np.random.default_rng(SEED)
    n = 1200
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2015-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "Stamp": pd.date_range("2015-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S"),
            "code": [f"C{i:05d}" for i in rng.permutation(n)],
            "y": rng.integers(0, 2, n),
        }
    )
    flagged = {i.column for i in _issues(frame, target="y").by_code("high_cardinality")}
    assert "Date" not in flagged and "Stamp" not in flagged
    assert "code" in flagged


def test_one_bad_value_late_in_the_column_keeps_high_cardinality() -> None:
    dates = list(pd.date_range("2015-01-01", periods=1200, freq="D").strftime("%Y-%m-%d"))
    dates[1100] = "31/12/2017"
    frame = pd.DataFrame({"Date": dates, "y": [0, 1] * 600})
    flagged = {i.column for i in _issues(frame, target="y").by_code("high_cardinality")}
    assert "Date" in flagged


# --------------------------------------------------------------------------- #
# 4. An info flood is one summary line, the artifact keeps every finding
#    (D-130): 06-H4
# --------------------------------------------------------------------------- #


def test_a_code_on_many_columns_is_one_summary_line(tmp_path, capsys) -> None:
    import json

    from aidatasetkit.cli.main import main
    from aidatasetkit.evidence import read_current

    rng = np.random.default_rng(SEED)
    n = 300
    columns = {f"f{i:02d}": rng.uniform(-1, 1, n) for i in range(25)}
    columns["label"] = rng.integers(0, 2, n)
    path = tmp_path / "wide.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    out = tmp_path / "out"
    main(["audit", str(path), "--target", "label", "--output", str(out), "--fail-on", "never"])
    stdout = capsys.readouterr().out
    assert "negative_values on 25 columns" in stdout
    assert "f03" not in stdout.split("Info:", 1)[1].split("\n", 1)[0]
    artifact = json.loads(read_current(out).text("audit.json"))
    negatives = [f for f in artifact["findings"] if f["code"] == "negative_values"]
    assert len(negatives) == 25


def test_twenty_columns_are_still_listed_one_by_one() -> None:
    from types import SimpleNamespace

    from aidatasetkit.cli.main import _flooded_codes

    def finding(column: str):
        return SimpleNamespace(
            code="negative_values",
            column=SimpleNamespace(name=column),
            severity=SimpleNamespace(value="info"),
        )

    assert _flooded_codes([finding(f"c{i}") for i in range(20)]) == {}
    assert _flooded_codes([finding(f"c{i}") for i in range(21)]) == {
        "negative_values": ("info", 21)
    }


# --------------------------------------------------------------------------- #
# 5. Outliers of a mixture of class regimes (D-131): 03-M3
# --------------------------------------------------------------------------- #


def _rare_positive(n: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    y = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame({"x": rng.normal(0, 1, n) + 1.5 * y, "z": rng.normal(0, 1, n), "y": y})


def _crops(n_per: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    # Rice needs far more rain than the other crops: a small, distant regime.
    centres = {
        "rice": (250.0, 30),
        "maize": (85.0, n_per),
        "chickpea": (80.0, n_per),
        "lentil": (65.0, n_per),
        "mango": (95.0, n_per),
        "grapes": (70.0, n_per),
    }
    rows = [
        (crop, rng.normal(mu, 8.0), 0.0)
        for crop, (mu, count) in centres.items()
        for _ in range(count)
    ]
    frame = pd.DataFrame(rows, columns=["label", "rainfall", "noise"])
    # Heavy-tailed noise has genuine outliers inside every class.
    frame["noise"] = rng.standard_t(1.5, len(frame))
    return frame


def test_outliers_of_a_class_mixture_are_explained_by_the_target() -> None:
    report = _issues(_crops(), target="label")
    [rain] = [i for i in report.by_code("possible_outliers") if i.column == "rainfall"]
    assert rain.severity.value == "info"
    assert rain.details["explained_by_target"] is True
    assert rain.details["outside_own_class_fences"] * 3 <= rain.details["outlier_count"]
    assert "mixture of class regimes" in rain.message
    # Still a heuristic: it keeps asking for review (the outliers are real values).
    assert rain.requires_review is True


def test_outliers_inside_each_class_are_not_explained() -> None:
    report = _issues(_crops(), target="label")
    [noise] = [i for i in report.by_code("possible_outliers") if i.column == "noise"]
    assert "explained_by_target" not in noise.details
    assert noise.requires_review is True


def test_without_a_class_target_nothing_changes() -> None:
    frame = _crops().drop(columns="label")
    [rain] = [i for i in _issues(frame).by_code("possible_outliers") if i.column == "rainfall"]
    assert "explained_by_target" not in rain.details


# --------------------------------------------------------------------------- #
# 6. A rate over a dozen positives is unreliable (D-132): 12-R2
# --------------------------------------------------------------------------- #


def _census_predictions():
    """Two big groups and one with 90 rows but only 10 positives."""
    rng = np.random.default_rng(SEED)
    sizes = {"White": (2000, 0.25), "Black": (300, 0.12), "Other": (90, 10 / 90)}
    truth, groups = [], []
    for name, (n, rate) in sizes.items():
        positives = round(n * rate)
        truth += [1] * positives + [0] * (n - positives)
        groups += [name] * n
    truth = np.array(truth)
    predicted = np.where(rng.random(len(truth)) < 0.8, truth, 1 - truth)
    # "Other": half its few positives are missed, a TPR of 0.5 that is noise.
    other = np.flatnonzero((np.array(groups) == "Other") & (truth == 1))
    predicted[other[:5]] = 0
    predicted[other[5:]] = 1
    return truth, predicted, groups


def test_a_group_with_few_positives_is_left_out_of_the_tpr_gap() -> None:
    from aidatasetkit.governance import fairness_from_predictions

    truth, predicted, groups = _census_predictions()
    report = fairness_from_predictions(truth, predicted, groups, positive_label=1)
    other = report.group("Other")
    assert not other.small and other.few_positives and not other.few_negatives
    assert other.to_dict()["positives"] == 10
    usable = [report.group(g).true_positive_rate for g in ("White", "Black")]
    assert report.equal_opportunity_difference == max(usable) - min(usable)
    caveats = " ".join(report.guidance.caveats)
    assert "fewer than 30 actual positives ('Other' (10))" in caveats


def test_the_positive_floor_is_a_parameter_and_defaults_stay_out_of_the_dict() -> None:
    from aidatasetkit.governance import fairness_from_predictions

    truth, predicted, groups = _census_predictions()
    loose = fairness_from_predictions(
        truth, predicted, groups, positive_label=1, min_group_positives=5
    )
    assert not loose.group("Other").few_positives
    assert "few_positives" not in loose.group("White").to_dict()
    assert loose.to_dict()["min_group_positives"] == 5
    strict = fairness_from_predictions(truth, predicted, groups, positive_label=1)
    assert "min_group_positives" not in strict.to_dict()


# --------------------------------------------------------------------------- #
# 7. Drift severity reads the median PSI, not the largest (D-133): 09-Q5
# --------------------------------------------------------------------------- #


def _air(n: int, shifted: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {f"p{i}": rng.normal(shift if i < shifted else 0.0, 1.0, n) for i in range(10)}
    )


def test_a_few_seasonal_columns_are_a_moderate_shift_to_investigate() -> None:
    from aidatasetkit.monitoring import detect_drift

    report = detect_drift(_air(2000, 0, 1), _air(2000, 2, 2, shift=1.5))
    assert {"p0", "p1"} <= set(report.drifted_features)
    assert report.severity == "medium"
    assert report.recommendation == "investigate"
    assert report.median_psi < 0.1 and report.share_psi_major == 0.2
    assert report.to_dict()["median_psi"] == report.median_psi


def test_a_shift_of_most_columns_is_high_and_asks_for_labels() -> None:
    from aidatasetkit.monitoring import detect_drift

    report = detect_drift(_air(2000, 0, 1), _air(2000, 8, 2, shift=1.5))
    assert report.median_psi > 0.25
    assert report.severity == "high" and report.recommendation == "collect labels"


def test_no_psi_keeps_the_old_shape() -> None:
    from aidatasetkit.monitoring.report import psi_summary

    assert psi_summary(()) == (None, None)


# --------------------------------------------------------------------------- #
# 8. print(cross_validate(...)) is a short table (D-134): 01-F1
# --------------------------------------------------------------------------- #


def test_a_cross_validation_result_prints_a_short_table() -> None:
    from aidatasetkit.validation import cross_validate

    result = cross_validate(
        _rare_positive(), target="y", model="logistic_regression", positive_label=1
    )
    text = str(result)
    lines = text.splitlines()
    assert len(lines) <= 12
    assert "logistic_regression" in lines[0] and "5 folds" in lines[0]
    f1 = result.summary_for("f1")
    assert any(
        line.split()[0] == "f1" and f"{f1.mean:.4g} +/- {f1.std:.4g}" in line for line in lines
    )
    assert repr(result).startswith("CrossValidationResult(")


# --------------------------------------------------------------------------- #
# 9. permutation_importance(frame, model, target=...) (D-135): 01-F2
# --------------------------------------------------------------------------- #


def test_permutation_importance_takes_a_frame_and_a_model_name() -> None:
    from aidatasetkit.explain import permutation_importance
    from aidatasetkit.validation import plan_validation

    frame = _rare_positive()
    explanation = permutation_importance(frame, "logistic_regression", target="y", n_repeats=3)
    ranked = sorted(explanation.importances, key=lambda f: f.rank)
    assert ranked[0].feature == "x"
    # Measured on the evaluation side of the last fold cross_validate would plan.
    plan = plan_validation(frame, target="y")
    assert explanation.to_dict()["n_rows"] == len(plan.folds[-1].evaluation_positions)


def test_the_frame_form_refuses_an_estimator_object_and_task_with_a_result() -> None:
    import pytest
    from aidatasetkit.core.exceptions import ExplanationError
    from aidatasetkit.explain import permutation_importance

    with pytest.raises(ExplanationError, match="registered model name"):
        permutation_importance(_rare_positive(), object(), target="y")


# --------------------------------------------------------------------------- #
# 10. profile_segments(frame, cluster_labels) (D-136): 10-K5
# --------------------------------------------------------------------------- #


def test_profile_segments_takes_a_frame_and_cluster_labels() -> None:
    from aidatasetkit.segmentation import profile_segments

    frame = pd.DataFrame({"income": [10.0, 12.0, 50.0, 52.0, 54.0], "segment": list("abcde")})
    for labels in (np.array([0, 0, 1, 1, 1]), pd.Series([0, 0, 1, 1, 1], index=[9, 8, 7, 6, 5])):
        profiles = profile_segments(frame, labels, value_columns=["income"])
        assert [(p.segment, p.row_count) for p in profiles] == [("0", 2), ("1", 3)]
        assert profiles[1].metrics["income.mean"] == 52.0
    assert "_segment" not in frame.columns


def test_profile_segments_says_what_it_needs() -> None:
    import pytest
    from aidatasetkit.core.exceptions import ValidationError
    from aidatasetkit.segmentation import profile_segments

    frame = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValidationError, match="needs labels"):
        profile_segments(frame)
    with pytest.raises(ValidationError, match="one label per row"):
        profile_segments(frame, [0, 1, 1])


# --------------------------------------------------------------------------- #
# 11. An input-limit refusal says how to raise the limit (D-137):
#     02-F5, 06-H5, 07-S5
# --------------------------------------------------------------------------- #


def test_a_file_size_refusal_names_the_cli_option_and_the_parameter(tmp_path) -> None:
    import pytest
    from aidatasetkit.core.exceptions import FileSizeLimitError
    from aidatasetkit.ingestion import IngestionLimits, load_table

    path = tmp_path / "big.csv"
    pd.DataFrame({"a": range(2000), "b": range(2000)}).to_csv(path, index=False)
    size = path.stat().st_size
    with pytest.raises(FileSizeLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_source_bytes=1000))
    text = str(caught.value)
    assert f"Measured {size:,}, limit 1,000" in text
    assert "--max-input-bytes" in text and "IngestionLimits(max_source_bytes=" in text
    suggested = int(text.split("--max-input-bytes ")[1].split(";")[0])
    assert suggested > size
    load_table(path, limits=IngestionLimits(max_source_bytes=suggested))


def test_a_cell_refusal_names_max_cells(tmp_path) -> None:
    import pytest
    from aidatasetkit.core.exceptions import CellLimitError
    from aidatasetkit.ingestion import IngestionLimits, load_table

    path = tmp_path / "wide.csv"
    pd.DataFrame({f"c{i}": range(50) for i in range(10)}).to_csv(path, index=False)
    with pytest.raises(CellLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_cells=100))
    text = str(caught.value)
    assert "--max-cells N" in text and "IngestionLimits(max_cells=N)" in text
    assert "(at least), limit 100" in text


def test_the_cli_refusal_carries_the_hint(tmp_path, capsys) -> None:
    from aidatasetkit.cli.main import main

    path = tmp_path / "big.csv"
    pd.DataFrame({"a": range(2000), "y": [0, 1] * 1000}).to_csv(path, index=False)
    code = main(
        [
            "audit",
            str(path),
            "--target",
            "y",
            "--max-input-bytes",
            "1000",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "--max-input-bytes" in captured.err + captured.out


# --------------------------------------------------------------------------- #
# 12. Opt-in clear-text category labels in the findings (D-138): 09-Q6, 10-K6
# --------------------------------------------------------------------------- #


def _aqi(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    bucket = rng.choice(["Good", "Moderate", "Poor", "Severe"], n, p=[0.45, 0.4, 0.13, 0.02])
    return pd.DataFrame(
        {
            "pm": rng.normal(size=n),
            "Z_CostContact": 3,
            "email": [f"person{i}@example.org" for i in range(n)],
            "AQI_Bucket": bucket,
        }
    )


def _artifact(frame: pd.DataFrame, reveal: bool):
    from aidatasetkit.core import KitConfig
    from aidatasetkit.evidence import AuditBuilder
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector, TaskDetector

    config = KitConfig(reveal_category_labels=reveal)
    profile = DataProfiler(config).profile(frame)
    quality = DataQualityInspector(config).inspect(frame, profile=profile, target="AQI_Bucket")
    target = TaskDetector(config).detect(frame["AQI_Bucket"], target_name="AQI_Bucket")
    return AuditBuilder().build(
        frame, profile=profile, quality=quality, target=target, kit_config=config
    )


def _messages(artifact) -> str:
    return " ".join(f.message for f in artifact.findings)


def test_labels_stay_digests_by_default() -> None:
    artifact = _artifact(_aqi(), reveal=False)
    text = _messages(artifact)
    assert "Severe" not in text and "sha256:" in text
    assert "reveal_category_labels" not in artifact.config.settings["thresholds"]


def test_reveal_shows_short_low_cardinality_labels_only() -> None:
    artifact = _artifact(_aqi(), reveal=True)
    text = _messages(artifact)
    assert "Severe" in text  # the rarest class
    constant = [f for f in artifact.findings if f.code == "constant_column"]
    assert constant and "sha256:" not in constant[0].message
    assert "@example.org" not in text
    assert artifact.config.settings["thresholds"]["reveal_category_labels"] is True
    assert artifact.config.fingerprint != _artifact(_aqi(), reveal=False).config.fingerprint


def test_the_cli_flag_reaches_the_config(tmp_path, capsys) -> None:
    import json

    from aidatasetkit.cli.main import main
    from aidatasetkit.evidence import read_current

    path = tmp_path / "aqi.csv"
    _aqi().to_csv(path, index=False)
    out = tmp_path / "out"
    main(
        [
            "audit",
            str(path),
            "--target",
            "AQI_Bucket",
            "--reveal-labels",
            "--output",
            str(out),
            "--fail-on",
            "never",
        ]
    )
    capsys.readouterr()
    artifact = json.loads(read_current(out).text("audit.json"))
    assert artifact["config"]["settings"]["thresholds"]["reveal_category_labels"] is True
    assert "Severe" in json.dumps(artifact["findings"])


# --------------------------------------------------------------------------- #
# 13. Numbers written with markup (D-139): 13-D2
# --------------------------------------------------------------------------- #


def _cars(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    low = rng.integers(1000, 2000, n)
    weight = [
        f"{lo} - {lo + rng.integers(50, 300)}" if i % 3 == 0 else ("-" if i % 10 == 1 else str(lo))
        for i, lo in enumerate(low)
    ]
    speed = [f"{v}*" if i % 4 == 0 else f"{v}" for i, v in enumerate(rng.integers(150, 300, n))]
    power = [f"{v} hp" for v in rng.integers(80, 500, n)]
    names = [f"model {chr(65 + i % 26)}" for i in range(n)]
    return pd.DataFrame(
        {
            "Weight": weight,
            "Top speed": speed,
            "Power": power,
            "Name": names,
            "price": rng.normal(size=n),
        }
    )


def test_ranges_suffixes_and_placeholders_are_reported_with_shares() -> None:
    report = _issues(_cars(), target="price")
    found = {i.column: i for i in report.by_code("possible_numeric_with_markup")}
    assert set(found) == {"Weight", "Top speed", "Power"}
    weight = found["Weight"].details["pattern_shares"]
    assert weight["range"] > 0.3 and weight["placeholder"] > 0.05
    assert "midpoint" in found["Weight"].recommendation
    assert found["Power"].details["pattern_shares"]["number_with_suffix"] == 1.0
    assert found["Top speed"].severity.value == "info" and found["Top speed"].requires_review


def test_markup_is_never_converted() -> None:
    frame = _cars()
    before = frame.copy()
    _issues(frame, target="price")
    pd.testing.assert_frame_equal(frame, before)


def test_plain_text_and_plain_numbers_are_not_markup() -> None:
    frame = pd.DataFrame({"n": [str(v) for v in range(100)], "t": ["red", "blue"] * 50})
    assert not _issues(frame).by_code("possible_numeric_with_markup")


# --------------------------------------------------------------------------- #
# 14. A sum over uneven periods is warned about (D-140): 05-T3
# --------------------------------------------------------------------------- #


def _hourly() -> pd.DataFrame:
    stamps = pd.date_range("2002-01-01", "2002-04-30 23:00", freq="h")
    frame = pd.DataFrame({"Datetime": stamps, "MW": 1.0})
    # February loses a quarter of its hours; one March hour is repeated.
    feb = frame["Datetime"].dt.month == 2
    frame = frame.drop(frame[feb].index[: int(feb.sum() * 0.25)])
    repeated = frame[frame["Datetime"] == pd.Timestamp("2002-03-31 02:00")]
    return pd.concat([frame, repeated]).sort_values("Datetime").reset_index(drop=True)


def test_a_sum_over_uneven_periods_is_warned_with_the_counts() -> None:
    from aidatasetkit.trends import aggregate_by_period

    result = aggregate_by_period(
        _hourly(),
        time_column="Datetime",
        frequency="month",
        aggregations=[{"column": "MW", "fn": "sum", "name": "total"}],
    )
    assert "uneven_period_counts_for_sum:1" in result.warnings
    assert "duplicate_timestamps_for_sum:1" in result.warnings
    # The hourly cadence is detected; February misses 168 of its hours.
    assert result.details["cadence_seconds"] == 3600.0
    assert result.details["missing_slots_by_period"] == {"2002-02": 168}
    assert result.to_dict()["details"]["duplicate_timestamps"] == 1


def test_a_mean_or_even_periods_carry_no_details() -> None:
    from aidatasetkit.trends import aggregate_by_period

    mean = aggregate_by_period(
        _hourly(),
        time_column="Datetime",
        frequency="month",
        aggregations=[{"column": "MW", "fn": "mean", "name": "avg"}],
    )
    assert not mean.details and "details" not in mean.to_dict()
    days = pd.DataFrame({"t": pd.date_range("2002-01-01", periods=90, freq="D"), "v": 1.0})
    even = aggregate_by_period(
        days[days["t"] < "2002-03-01"],
        time_column="t",
        frequency="month",
        aggregations=[{"column": "v", "fn": "sum", "name": "s"}],
    )
    assert not even.details


# --------------------------------------------------------------------------- #
# 15. Declared post-outcome columns (D-141): 07-S3, 08-B6
# --------------------------------------------------------------------------- #


def _admissions(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    died = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 90, n),
            # Recorded at discharge: weakly tied to the outcome, not a statistic's leak.
            "days_in_icu": rng.poisson(2 + died),
            "noise": rng.normal(size=n),
            "died": died,
        }
    )


def test_the_audit_lists_a_declared_post_outcome_column_as_an_error() -> None:
    frame = _admissions()
    report = _issues(frame, target="died", available_after_outcome=["days_in_icu"])
    [issue] = report.by_code("declared_post_outcome_column")
    assert issue.column == "days_in_icu" and issue.severity.value == "error"
    assert issue.requires_review is False
    assert not _issues(frame, target="died").by_code("declared_post_outcome_column")


def test_cross_validate_leaves_declared_columns_out_with_a_caveat() -> None:
    from aidatasetkit.validation import cross_validate

    result = cross_validate(
        _admissions(),
        target="died",
        model="logistic_regression",
        positive_label=1,
        available_after_outcome=["days_in_icu"],
    )
    assert "days_in_icu" not in result.folds[0].training.input_columns
    assert any("available_after_outcome" in n for n in result.validation_notes)
    assert any("days_in_icu" in w for w in result.warnings)


def test_the_target_cannot_be_declared_post_outcome() -> None:
    import pytest
    from aidatasetkit.core.exceptions import ConfigurationError, CrossValidationError
    from aidatasetkit.validation import cross_validate

    with pytest.raises(CrossValidationError):
        cross_validate(
            _admissions(),
            target="died",
            model="logistic_regression",
            available_after_outcome=["died"],
        )
    with pytest.raises(ConfigurationError):
        _issues(_admissions(), target="died", available_after_outcome=["died"])


def test_the_facade_blocks_on_a_declared_column() -> None:
    from aidatasetkit import AIDataFacade

    ai = AIDataFacade(target="died", task="classification", available_after_outcome=["days_in_icu"])
    ai.load(_admissions())
    report = ai.check_quality()
    assert report.by_code("declared_post_outcome_column")


# --------------------------------------------------------------------------- #
# 16. Fold-safe frequency encoding (D-142): 04-C2
# --------------------------------------------------------------------------- #


def _cities(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    y = (rng.random(n) < 0.3).astype(int)
    city = np.array([f"c{i:03d}" for i in rng.integers(0, 120, n)])
    return pd.DataFrame({"city": city, "x": rng.normal(size=n) + y, "y": y})


def _frequency_step(training):
    transformer = training.preprocessor._transformer
    [pipeline] = [
        fitted for name, fitted, _ in transformer.transformers_ if name == "nominal_frequency"
    ]
    return pipeline.named_steps["encoder"]


def test_frequency_encoding_is_fitted_on_each_training_fold_only() -> None:
    import pytest
    from aidatasetkit.preprocessing import PreprocessingConfig
    from aidatasetkit.validation import cross_validate

    frame = _cities()
    result = cross_validate(
        frame,
        target="y",
        model="logistic_regression",
        positive_label=1,
        preprocessing_config=PreprocessingConfig(high_cardinality_policy="frequency"),
    )
    assert "city" not in result.held_back_features
    for fold in result.folds:
        train = frame.iloc[np.asarray(fold.assignment.train_positions)]
        expected = (train["city"].value_counts() / len(train)).to_dict()
        learned = _frequency_step(fold.training).frequencies_[0]
        assert learned == pytest.approx(expected)
        # A city that only occurs in the evaluation rows has no share learned.
        held = frame.iloc[np.asarray(fold.assignment.evaluation_positions)]
        unseen = set(held["city"]) - set(train["city"])
        assert not unseen & set(learned)
    assert result.folds[0].training.feature_names == ("x", "city_frequency")


def test_unseen_levels_encode_as_zero_and_no_target_is_read() -> None:
    from aidatasetkit.preprocessing.transformers import FrequencyEncoder

    train = pd.DataFrame({"c": ["a", "a", "b", "c"]})
    encoder = FrequencyEncoder().fit(train, y=np.array([1, 0, 1, 0]))
    out = encoder.transform(pd.DataFrame({"c": ["a", "b", "zzz"]}))
    assert out[:, 0].tolist() == [0.5, 0.25, 0.0]
    again = FrequencyEncoder().fit(train, y=np.array([0, 0, 0, 1]))
    assert again.frequencies_ == encoder.frequencies_


# --------------------------------------------------------------------------- #
# Gate 8 (W12): corrections to D-133, D-135, D-139, D-140, D-141
# --------------------------------------------------------------------------- #


def _refunds(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            # Recorded after the outcome and almost equal to it.
            "refund_amount": y * 10 + rng.normal(scale=0.01, size=n),
            "y": y,
        }
    )


def test_a_misspelt_declaration_is_refused_with_the_close_name() -> None:
    import pytest
    from aidatasetkit.core.exceptions import ConfigurationError, CrossValidationError
    from aidatasetkit.validation import cross_validate

    frame = _refunds()
    with pytest.raises(CrossValidationError, match="did you mean 'refund_amount'"):
        cross_validate(
            frame,
            target="y",
            model="logistic_regression",
            available_after_outcome=["refund_ammount"],
        )
    with pytest.raises(ConfigurationError, match="refund_ammount"):
        _issues(frame, target="y", available_after_outcome=["refund_ammount"])


def _call(entry: str, frame: pd.DataFrame, declared, facade: bool) -> None:
    """Run one fitting entry point, the column declared on the call or the session."""
    from aidatasetkit import AIDataFacade, explain, optimization, validation

    kwargs = {} if facade else {"available_after_outcome": declared}
    api = (
        AIDataFacade(target="y", task="classification", available_after_outcome=declared)
        if facade
        else None
    )
    module = {
        "cross_validate": validation,
        "tune": optimization,
        "nested_cross_validate": optimization,
        "select_then_evaluate": optimization,
        "permutation_importance": explain,
    }[entry]
    call = getattr(api if api else module, entry)
    small = {"space": {"C": [1.0]}}
    if entry == "cross_validate":
        call(frame, target="y", model="logistic_regression", **kwargs)
    elif entry == "tune":
        call(frame, target="y", model="logistic_regression", **small, **kwargs)
    elif entry == "nested_cross_validate":
        call(
            frame,
            target="y",
            model="logistic_regression",
            outer_splits=2,
            inner_splits=2,
            **small,
            **kwargs,
        )
    elif entry == "select_then_evaluate":
        call(
            frame.iloc[:300],
            frame.iloc[300:],
            target="y",
            model="logistic_regression",
            **small,
            **kwargs,
        )
    else:
        call(frame, "logistic_regression", target="y", n_repeats=1, **kwargs)


ENTRY_POINTS = [
    "cross_validate",
    "tune",
    "nested_cross_validate",
    "select_then_evaluate",
    "permutation_importance",
]


def _with_facade(entry: str) -> list:
    return [pytest.param(entry, False, id=entry), pytest.param(entry, True, id=f"facade-{entry}")]


@pytest.mark.parametrize(("entry", "facade"), [p for e in ENTRY_POINTS for p in _with_facade(e)])
def test_a_column_declared_once_is_left_out_of_every_fit(
    entry: str, facade: bool, monkeypatch
) -> None:
    from aidatasetkit.training import ModelTrainer

    seen: list[set[str]] = []
    original = ModelTrainer.train

    def spy(self, train_frame, *args, **kwargs):
        seen.append({str(c) for c in train_frame.columns})
        return original(self, train_frame, *args, **kwargs)

    monkeypatch.setattr(ModelTrainer, "train", spy)
    _call(entry, _refunds(), ["refund_amount"], facade)
    assert seen and all("refund_amount" not in columns for columns in seen)


def test_the_facade_fit_steps_leave_the_session_declaration_out() -> None:
    from aidatasetkit import AIDataFacade

    ai = AIDataFacade(target="y", task="classification", available_after_outcome=["refund_amount"])
    ai.load(_refunds())
    without = ai._without_declared(ai._train, "y")
    assert "refund_amount" not in without.columns and "refund_amount" in ai._train.columns


def _customers(groups: int = 60, per: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    gid = np.repeat(np.arange(groups), per)
    y = rng.integers(0, 2, groups)
    fingerprint = rng.normal(size=groups)
    return pd.DataFrame(
        {
            "customer_id": gid,
            # One value per customer, unrelated to y across customers: only
            # memorising the customer makes it look useful.
            "fingerprint": fingerprint[gid] + rng.normal(scale=0.01, size=groups * per),
            "noise": rng.normal(size=groups * per),
            "y": y[gid],
        }
    )


def test_the_frame_form_keeps_a_detected_group_on_one_side() -> None:
    from aidatasetkit.explain import permutation_importance

    frame = _customers()
    grouped = permutation_importance(frame, "random_forest", target="y", n_repeats=3)
    shuffled = permutation_importance(
        frame, "random_forest", target="y", n_repeats=3, strategy="kfold"
    )
    by_name = {i.feature: i.importance for i in grouped.importances}
    assert "customer_id" not in by_name
    assert any("detected as a group key" in c for c in grouped.guidance.caveats)
    assert any("look like a group key" in c for c in shuffled.guidance.caveats)
    shuffled_fp = next(i.importance for i in shuffled.importances if i.feature == "fingerprint")
    assert by_name["fingerprint"] < shuffled_fp


def test_the_frame_form_evaluates_on_the_latest_rows_with_a_time_column() -> None:
    from aidatasetkit.explain import permutation_importance

    frame = _rare_positive().assign(when=pd.date_range("2024-01-01", periods=1500, freq="D"))
    explanation = permutation_importance(
        frame, "logistic_regression", target="y", n_repeats=1, time_column="when"
    )
    assert "when" not in explanation.features
    assert any("time_series" in c for c in explanation.guidance.caveats)


def _sales(n: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    seconds = np.sort(rng.uniform(0, 52 * 7 * 24 * 3600, n)).astype(int)
    stamps = pd.Timestamp("2025-01-06") + pd.to_timedelta(seconds, unit="s")
    sales = pd.DataFrame({"ts": stamps, "amount": rng.gamma(2, 50, n)})
    # Two sales in the same second are ordinary for event data.
    return pd.concat([sales, sales.iloc[:3]], ignore_index=True)


@pytest.mark.parametrize("frequency", ["week", "day"])
def test_event_data_has_no_expected_count_and_no_sum_warning(frequency: str) -> None:
    from aidatasetkit.trends import aggregate_by_period

    result = aggregate_by_period(
        _sales(),
        time_column="ts",
        frequency=frequency,
        aggregations=[{"column": "amount", "fn": "sum", "name": "total"}],
    )
    assert not [w for w in result.warnings if "for_sum" in w]
    assert not result.details and "cadence" not in result.parameters


def test_a_declared_cadence_is_used_and_recorded() -> None:
    from aidatasetkit.core.exceptions import ValidationError
    from aidatasetkit.trends import aggregate_by_period

    hours = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=24 * 60, freq="h"), "v": 1.0})
    gappy = hours.drop(index=range(100, 110)).reset_index(drop=True)
    spec = [{"column": "v", "fn": "sum", "name": "s"}]
    result = aggregate_by_period(
        gappy, time_column="t", frequency="month", aggregations=spec, cadence="1h"
    )
    assert result.details["cadence_source"] == "declared"
    assert result.details["missing_slots_by_period"] == {"2025-01": 10}
    assert result.parameters["cadence"] == str(pd.Timedelta("1h"))
    with pytest.raises(ValidationError, match="cadence"):
        aggregate_by_period(
            hours, time_column="t", frequency="month", aggregations=spec, cadence="soon"
        )


def test_groups_are_checked_one_by_one() -> None:
    from aidatasetkit.trends import aggregate_by_period

    hours = pd.date_range("2025-01-01", periods=24 * 59, freq="h")
    meters = pd.concat(
        [pd.DataFrame({"t": hours, "meter": m, "v": 1.0}) for m in ("a", "b")],
        ignore_index=True,
    )
    # Meter b loses five hours in February; meter a is complete.
    meters = meters.drop(index=len(hours) + np.arange(800, 805)).reset_index(drop=True)
    result = aggregate_by_period(
        meters,
        time_column="t",
        frequency="month",
        group_by=["meter"],
        aggregations=[{"column": "v", "fn": "sum", "name": "s"}],
    )
    assert result.details["missing_slots_by_period"] == {"2025-02": 5}
    assert result.details["duplicate_timestamps"] == 0


def _codes(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    r = rng.integers
    return pd.DataFrame(
        {
            "phone_dash": [f"{r(200, 999)}-{r(1000, 9999)}" for _ in range(n)],
            "phone_mixed": [
                f"05{r(10000000, 99999999)}" if i % 10 else f"050-{r(1000000, 9999999)}"
                for i in range(n)
            ],
            "year_month": [f"20{r(10, 25)}-{r(1, 13):02d}" for _ in range(n)],
            "dmy_date": [f"{r(1, 29):02d}/{r(1, 13):02d}/20{r(10, 25)}" for _ in range(n)],
            "zip_plus_4": [
                str(r(10000, 99999)) if i % 20 else f"{r(10000, 99999)}-{r(1000, 9999)}"
                for i in range(n)
            ],
            "score": [f"{r(0, 5)}-{r(0, 5)}" for _ in range(n)],
            "house_no": [str(r(1, 300)) if i % 10 else f"{r(1, 300)}B" for i in range(n)],
        }
    )


@pytest.mark.parametrize(
    "column",
    ["phone_dash", "phone_mixed", "year_month", "dmy_date", "zip_plus_4", "score", "house_no"],
)
def test_codes_and_dates_written_with_a_dash_are_not_markup(column: str) -> None:
    frame = _codes()[[column]]
    assert not _issues(frame).by_code("possible_numeric_with_markup")


def test_footnotes_and_spaced_ranges_are_still_markup() -> None:
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(
        {
            "footnote": [
                str(v) if i % 10 else f"{v}*" for i, v in enumerate(rng.integers(100, 300, 300))
            ],
            "engine_cc": [
                str(v) if i % 10 else f"{v} - {v + 140}"
                for i, v in enumerate(rng.integers(1000, 3000, 300))
            ],
            "tight_range": [
                str(v) if i % 10 else f"{v}-{v + 2}"
                for i, v in enumerate(rng.integers(5, 200, 300))
            ],
        }
    )
    flagged = {str(i.column) for i in _issues(frame).by_code("possible_numeric_with_markup")}
    assert flagged == {"footnote", "engine_cc", "tight_range"}


def _columns(shifted: set[int], k: int = 20, n: int = 2000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {f"c{i}": rng.normal(size=n) + (5.0 if i in shifted else 0.0) for i in range(k)}
    )


def test_one_important_column_far_out_is_high_when_importance_is_given() -> None:
    from aidatasetkit.monitoring import detect_drift

    reference, current = _columns(set(), seed=1), _columns({0}, seed=2)
    equal = detect_drift(reference, current)
    assert equal.severity == "medium" and equal.top_features[0] == "c0"
    assert "psi_weighting" not in equal.to_dict()
    weights = {"c0": 0.6, **{f"c{i}": 0.4 / 19 for i in range(1, 20)}}
    weighted = detect_drift(reference, current, feature_importance=weights)
    assert weighted.severity == "high" and weighted.recommendation == "collect labels"
    assert weighted.to_dict()["psi_weighting"] == "importance"
    # The same shift in a column the model barely uses stays moderate.
    unused = {"c0": 0.0, **{f"c{i}": 1.0 for i in range(1, 20)}}
    assert detect_drift(reference, current, feature_importance=unused).severity == "medium"


def test_the_share_boundary_is_a_parameter() -> None:
    from aidatasetkit.core.exceptions import MonitoringError
    from aidatasetkit.monitoring import detect_drift

    reference, current = _columns(set(), seed=1), _columns(set(range(9)), seed=2)
    assert detect_drift(reference, current).severity == "medium"
    lower = detect_drift(reference, current, major_share=0.4)
    assert lower.severity == "high" and lower.to_dict()["major_share"] == 0.4
    with pytest.raises(MonitoringError, match="major_share"):
        detect_drift(reference, current, major_share=0.0)
