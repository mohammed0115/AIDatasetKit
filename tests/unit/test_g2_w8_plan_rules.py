"""G2-ORC-02: every plan rule refuses an invalid plan with its stable code.

Each case is a plan that breaks exactly one rule; the valid baseline passes.
Validation runs nothing and needs no data.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from aidatasetkit.capabilities import availability
from aidatasetkit.orchestration import RULES, Plan, build_plan, validate_plan

D, S = "$data", "$step"


def _leak(role: str = "development", target: str = "churned", sid: str = "leak") -> dict:
    return {"id": sid, "capability": "profiling.check_leakage",
            "params": {"frame": {D: role}, "target": target}}


def _base() -> dict[str, Any]:
    """A valid Scenario-B-like plan: check, estimate, tune, fit, threshold, holdout."""
    return {
        "schema": "aidatasetkit.orchestration.plan/1",
        "name": "churn",
        "description": "",
        "datasets": {
            "development": {"kind": "table"},
            "validation": {"kind": "table"},
            "holdout": {"kind": "final_holdout"},
        },
        "steps": [
            _leak(),
            {"id": "cv", "capability": "validation.cross_validate",
             "params": {"frame": {D: "development"}, "target": "churned",
                        "model": "logistic_regression"}},
            {"id": "tune", "capability": "optimization.tune",
             "params": {"frame": {D: "development"}, "target": "churned",
                        "model": "logistic_regression", "space": {"C": [0.1, 1.0]}}},
            {"id": "fit", "capability": "training.fit_model",
             "params": {"frame": {D: "development"}, "target": "churned",
                        "model": "logistic_regression"}},
            {"id": "thr", "capability": "diagnostics.select_threshold",
             "params": {"result": {S: "fit"}, "frame": {D: "validation"}, "target": "churned"}},
            {"id": "final", "capability": "diagnostics.apply_threshold",
             "params": {"selection": {S: "thr"}, "result": {S: "fit"},
                        "frame": {D: "holdout"}, "target": "churned"}},
        ],
    }


def _codes(document: dict[str, Any]) -> set[str]:
    return set(validate_plan(document).codes)


def test_the_baseline_plan_is_valid_and_lists_its_gates() -> None:
    report = validate_plan(_base())
    assert report.valid, report.to_dict()["issues"]
    assert set(report.gated) == {"tune", "final"}
    assert any("final holdout" in reason for reason in report.gated["final"])
    payload = report.to_dict()
    assert payload["schema"] == "aidatasetkit.orchestration.plan_validation/1"
    assert payload["guidance"]["summary"]


def _with(mutate) -> dict[str, Any]:  # noqa: ANN001 - a small editing callback
    document = copy.deepcopy(_base())
    mutate(document)
    return document


def _step(document: dict[str, Any], sid: str) -> dict[str, Any]:
    return next(step for step in document["steps"] if step["id"] == sid)


def _insert(document: dict[str, Any], index: int, step: dict[str, Any]) -> None:
    document["steps"].insert(index, step)


INVALID: dict[str, Any] = {
    "PLAN_SCHEMA": lambda d: d.pop("steps"),
    "DUPLICATE_STEP_ID": lambda d: _step(d, "cv").update(id="leak"),
    "UNKNOWN_CAPABILITY": lambda d: _step(d, "cv").update(capability="os.system"),
    "CAPABILITY_NOT_PLANNABLE": lambda d: _insert(
        d, 0, {"id": "torch", "capability": "deep.require_torch", "params": {}}),
    "PARAMS_INVALID": lambda d: _step(d, "cv")["params"].update(n_splits="five"),
    "UNKNOWN_DATA_ROLE": lambda d: _step(d, "thr")["params"].update(frame={D: "nowhere"}),
    "STEP_REFERENCE_INVALID": lambda d: _step(d, "thr")["params"].update(result={S: "final"}),
    "MODEL_UNKNOWN": lambda d: _step(d, "cv")["params"].update(model="os_system"),
    "PATH_UNSAFE": lambda d: _insert(
        d, 4, {"id": "save", "capability": "lifecycle.save_model",
               "params": {"model": {S: "fit"}, "path": "../outside"}}),
    "HOLDOUT_USED_FOR_TUNING": lambda d: _step(d, "tune")["params"].update(
        frame={D: "holdout"}),
    "HOLDOUT_USED_FOR_TRAINING": lambda d: _step(d, "fit")["params"].update(
        frame={D: "holdout"}),
    "HOLDOUT_BEFORE_SELECTION": lambda d: d["steps"].append(
        {"id": "late", "capability": "optimization.tune",
         "params": {"frame": {D: "development"}, "target": "churned",
                    "model": "logistic_regression", "space": {"C": [1.0]}}}),
    "HOLDOUT_USED_TWICE": lambda d: d["steps"].append(
        {"id": "again", "capability": "diagnostics.calibration_report",
         "params": {"result": {S: "fit"}, "frame": {D: "holdout"}, "target": "churned"}}),
    "TEMPORAL_RANDOM_SPLIT": lambda d: (
        d["datasets"]["development"].update(time_column="month"),
        _step(d, "cv")["params"].update(strategy="kfold"),
    ),
    "LEAKAGE_CHECK_MISSING": lambda d: d["steps"].pop(0),
    "FAIRNESS_SENSITIVE_MISSING": lambda d: d["steps"].insert(
        5, {"id": "fair", "capability": "governance.fairness_report",
            "params": {"model": {S: "fit"}, "frame": {D: "validation"}, "target": "churned",
                       "sensitive": " "}}),
    "MONITORING_REFERENCE_MISSING": lambda d: d["steps"].append(
        {"id": "drift", "capability": "monitoring.detect_drift",
         "params": {"reference": {D: "validation"}, "current": {D: "validation"}}}),
    "FORECAST_TIME_ORDER_MISSING": lambda d: d["steps"].append(
        {"id": "fc", "capability": "forecasting.prepare_series",
         "params": {"frame": {D: "development"}, "value_column": "units",
                    "time_column": "month"}}),
}


def test_every_rule_code_has_an_invalid_plan_here() -> None:
    assert set(INVALID) | {"CAPABILITY_UNAVAILABLE"} == set(RULES)


@pytest.mark.parametrize("code", sorted(INVALID))
def test_the_invalid_plan_is_refused_with_its_code(code: str) -> None:
    report = validate_plan(_with(INVALID[code]))
    assert not report.valid
    assert code in report.codes, report.to_dict()["issues"]
    for issue in report.issues:
        assert issue.code in RULES
        assert issue.message and issue.fix


def test_a_missing_extra_is_capability_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    real = availability._found
    monkeypatch.setattr(availability, "_found", lambda name: name != "skops" and real(name))
    document = _with(INVALID["PATH_UNSAFE"])
    _step(document, "save")["params"]["path"] = "models/churn"
    report = validate_plan(document)
    assert report.codes == ("CAPABILITY_UNAVAILABLE",)
    assert "persistence" in report.issues[0].message


def test_bayesian_search_needs_the_optimization_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(availability, "_found", lambda name: False)
    document = _with(lambda d: _step(d, "tune")["params"].update(method="bayesian"))
    assert _codes(document) == {"CAPABILITY_UNAVAILABLE"}
    assert _codes(_base()) == set()


def test_a_deep_model_needs_its_extra_and_is_always_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _with(lambda d: _step(d, "cv")["params"].update(model="mlp_torch_classifier"))
    monkeypatch.setattr(availability, "_found", lambda name: True)
    report = validate_plan(document)
    assert report.valid
    assert any("deep-learning" in reason for reason in report.gated["cv"])
    monkeypatch.setattr(availability, "_found", lambda name: name != "torch")
    assert _codes(document) == {"CAPABILITY_UNAVAILABLE"}


def test_time_series_folds_with_the_time_column_are_accepted() -> None:
    def temporal(d: dict[str, Any]) -> None:
        d["datasets"]["development"]["time_column"] = "month"
        _step(d, "cv")["params"].update(strategy="time_series", time_column="month")
        _step(d, "tune")["params"].update(time_column="month")

    assert _codes(_with(temporal)) == set()
    missing_column = _with(lambda d: (temporal(d), _step(d, "tune")["params"].pop("time_column")))
    assert _codes(missing_column) == {"TEMPORAL_RANDOM_SPLIT"}


def test_calibration_with_internal_folds_is_refused_on_temporal_rows() -> None:
    def calibrate(d: dict[str, Any]) -> None:
        d["datasets"]["development"]["time_column"] = "month"
        d["steps"] = [_leak(), {"id": "cal", "capability": "diagnostics.calibrate_probabilities",
                                "params": {"train_frame": {D: "development"},
                                           "target": "churned",
                                           "model": "logistic_regression"}}]

    assert _codes(_with(calibrate)) == {"TEMPORAL_RANDOM_SPLIT"}


def test_a_leakage_check_with_another_target_does_not_count() -> None:
    document = _with(lambda d: _step(d, "leak")["params"].update(target="other"))
    assert "LEAKAGE_CHECK_MISSING" in _codes(document)


def test_select_then_evaluate_reads_the_holdout_once_after_its_own_search() -> None:
    def holdout_step(d: dict[str, Any]) -> None:
        d["steps"] = [_leak(), {"id": "ste", "capability": "optimization.select_then_evaluate",
                                "params": {"dev_frame": {D: "development"},
                                           "holdout_frame": {D: "holdout"},
                                           "target": "churned",
                                           "model": "logistic_regression"}}]

    report = validate_plan(_with(holdout_step))
    assert report.valid, report.to_dict()["issues"]
    assert len(report.gated["ste"]) == 2


def test_check_performance_without_a_baseline_needs_a_loaded_model() -> None:
    step = {"id": "perf", "capability": "monitoring.check_performance",
            "params": {"model": {S: "fit"}, "frame": {D: "validation"}, "target": "churned"}}
    assert "MONITORING_REFERENCE_MISSING" in _codes(_with(lambda d: d["steps"].insert(5, step)))
    with_baseline = copy.deepcopy(step)
    with_baseline["params"]["baseline"] = 0.7
    assert _codes(_with(lambda d: d["steps"].insert(5, with_baseline))) == set()


def test_a_forecast_with_the_declared_time_column_passes() -> None:
    plan = build_plan(
        "sales", datasets={"sales": {"kind": "table", "time_column": "month"}},
        steps=[{"id": "series", "capability": "forecasting.prepare_series",
                "params": {"frame": {D: "sales"}, "value_column": "units",
                           "time_column": "month"}}])
    assert validate_plan(plan).valid
    other = Plan.from_dict({**plan.to_dict(), "steps": [
        {**plan.to_dict()["steps"][0],
         "params": {"frame": {D: "sales"}, "value_column": "units", "time_column": "day"}}]})
    assert validate_plan(other).codes == ("FORECAST_TIME_ORDER_MISSING",)


def test_validation_accepts_json_text_and_reports_bad_json_as_an_issue() -> None:
    plan = Plan.from_dict(_base())
    assert validate_plan(plan.to_json()).valid
    report = validate_plan("{not json")
    assert report.codes == ("PLAN_SCHEMA",) and report.plan_hash is None
