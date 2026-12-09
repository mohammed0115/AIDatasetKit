"""G2-ORC-01: approve and execute plans; refusals happen before anything runs.

* a gated step without an approval, an approval for another version of the
  plan, and an edited approval record are refused, and no step runs;
* a run reports every step (result with ``schema``, guidance, timing), is
  strict JSON, is identical between two runs apart from timings, and never
  modifies the caller's tables;
* a step that fails ends the run as ``failed``, later steps ``skipped``; a
  leakage pre-check that finds a copy of the target blocks training;
* only registered capabilities run, and paths stay inside the workspace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.capabilities import get_capability
from aidatasetkit.core.exceptions import ApprovalError, PlanError, PlanValidationError
from aidatasetkit.orchestration import Approval, Plan, approve, build_plan, execute

D, S = "$data", "$step"


def _customers(n: int = 600, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure": rng.integers(1, 72, n).astype(float),
        "spend": rng.normal(250, 60, n),
        "calls": rng.poisson(1.5, n).astype(float),
        "plan": rng.choice(["basic", "plus"], n),
    })
    score = -frame["tenure"] / 18 + frame["calls"] * 0.6 + rng.normal(scale=0.8, size=n)
    frame["churned"] = np.where(score > np.quantile(score, 0.7), "yes", "no")
    return frame


def _tables() -> dict[str, pd.DataFrame]:
    frame = _customers()
    return {"development": frame.iloc[:360].reset_index(drop=True),
            "validation": frame.iloc[360:480].reset_index(drop=True),
            "holdout": frame.iloc[480:].reset_index(drop=True)}


def _plan(**changes: Any) -> Plan:
    learn = {"target": "churned", "model": "logistic_regression", "positive_label": "yes"}
    steps = [
        {"id": "leak", "capability": "profiling.check_leakage",
         "params": {"frame": {D: "development"}, "target": "churned"}},
        {"id": "cv", "capability": "validation.cross_validate",
         "params": {"frame": {D: "development"}, **learn, "n_splits": 3}},
        {"id": "tune", "capability": "optimization.tune",
         "params": {"frame": {D: "development"}, **learn, "space": {"C": [0.1, 1.0]},
                    "n_splits": 3, "budget": {"max_trials": 2}}},
        {"id": "fit", "capability": "training.fit_model",
         "params": {"frame": {D: "development"}, **learn, **changes}},
        {"id": "explain", "capability": "explain.permutation_importance",
         "params": {"result": {S: "fit"}, "frame": {D: "validation"}, "target": "churned",
                    "n_repeats": 2}},
        {"id": "thr", "capability": "diagnostics.select_threshold",
         "params": {"result": {S: "fit"}, "frame": {D: "validation"}, "target": "churned",
                    "costs": {"false_positive": 1.0, "false_negative": 4.0}}},
        {"id": "final", "capability": "diagnostics.apply_threshold",
         "params": {"selection": {S: "thr"}, "result": {S: "fit"},
                    "frame": {D: "holdout"}, "target": "churned"}},
    ]
    return build_plan("churn", steps=steps, datasets={
        "development": {"kind": "table"}, "validation": {"kind": "table"},
        "holdout": {"kind": "final_holdout"}})


def _calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every capability call without changing it."""
    from aidatasetkit.capabilities import catalog

    calls: list[str] = []
    built = catalog.build_capabilities()
    wrapped = []
    for capability in built:
        original = capability.call

        def spy(*args: Any, __id: str = capability.id, __call: Any = original, **kw: Any) -> Any:
            calls.append(__id)
            return __call(*args, **kw)

        wrapped.append(type(capability)(**{**{f: getattr(capability, f) for f in
                                                capability.__dataclass_fields__},
                                             "call": spy}))
    monkeypatch.setattr(catalog, "build_capabilities", lambda: tuple(wrapped))
    import aidatasetkit.capabilities as caps

    monkeypatch.setattr(caps, "build_capabilities", lambda: tuple(wrapped))
    return calls


def test_gated_steps_without_approval_are_refused_and_nothing_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _calls(monkeypatch)
    with pytest.raises(ApprovalError, match=r"\['final', 'tune'\]") as caught:
        execute(_plan(), [], _tables())
    assert "final holdout" in str(caught.value)
    partial = approve(_plan(), "owner", steps=["tune"])
    with pytest.raises(ApprovalError, match=r"\['final'\]"):
        execute(_plan(), [partial], _tables())
    assert calls == []


def test_an_approval_is_void_after_any_change_to_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approval = approve(_plan(), "owner")
    changed = _plan(model_params={"C": 0.5})
    assert changed.plan_hash != _plan().plan_hash
    calls = _calls(monkeypatch)
    with pytest.raises(ApprovalError, match="another version"):
        execute(changed, [approval], _tables())
    assert calls == []


def test_an_edited_approval_record_is_refused() -> None:
    record = approve(_plan(), "owner", steps=["tune"]).to_dict()
    record["steps"] = ["tune", "final"]
    with pytest.raises(ApprovalError, match="changed after it was issued"):
        Approval.from_dict(record)
    with pytest.raises(ApprovalError, match="changed after it was issued"):
        execute(_plan(), [record], _tables())
    with pytest.raises(ApprovalError, match="Not an approval"):
        Approval.from_dict({"schema": "x"})


def test_an_invalid_plan_cannot_be_approved_or_executed() -> None:
    document = _plan().to_dict()
    document["steps"].pop(0)
    with pytest.raises(PlanValidationError) as caught:
        approve(document, "owner")
    assert {issue["code"] for issue in caught.value.issues} == {"LEAKAGE_CHECK_MISSING"}
    with pytest.raises(PlanValidationError):
        execute(document, [], _tables())
    with pytest.raises(PlanError, match="approver"):
        approve(_plan(), " ")
    with pytest.raises(PlanError, match="no step"):
        approve(_plan(), "owner", steps=["ghost"])


def test_an_approved_run_reports_every_step_and_is_reproducible() -> None:
    tables = _tables()
    before = {role: frame.copy(deep=True) for role, frame in tables.items()}
    approval = approve(_plan(), "owner")
    first = execute(_plan(), [approval.to_dict()], tables)
    second = execute(_plan(), [approval], tables)
    for role, frame in tables.items():
        pd.testing.assert_frame_equal(frame, before[role])
    assert first.status == "completed" and first.succeeded
    payload = json.loads(json.dumps(first.to_dict(), allow_nan=False))
    assert payload["schema"] == "aidatasetkit.orchestration.run_report/1"
    assert payload["plan"]["hash"] == _plan().plan_hash
    assert [s["id"] for s in payload["steps"]] == [s.id for s in _plan().steps]
    for step in payload["steps"]:
        assert step["status"] == "completed"
        assert step["result"]["schema"].startswith("aidatasetkit.")
        assert step["guidance"]["summary"]
        assert step["seconds"] >= 0
    assert payload["steps"][2]["approved_by"] == ["owner"]
    assert payload["steps"][1]["gated"] is False and payload["steps"][1]["approved_by"] == []
    assert "informational" in payload["timings_note"]
    assert payload["approvals"][0]["record_hash"] == approval.record_hash

    def without_timings(value: Any) -> Any:
        """Every ``*seconds`` key dropped: timings are informational (engines record
        fit and trial times in their own results too)."""
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        if isinstance(value, dict):
            return {k: without_timings(v) for k, v in value.items()
                    if not k.endswith("seconds")}
        if isinstance(value, list):
            return [without_timings(item) for item in value]
        return value

    one, two = without_timings(first), without_timings(second)
    # The search's trade-off set (score vs fit time vs size) and the guidance
    # built from it depend on measured fit times; every trial's score does not.
    tune_one, tune_two = one["steps"][2], two["steps"][2]
    assert tune_one["result"]["trials"] == tune_two["result"]["trials"]
    for report in (one, two):
        report["steps"][2] = None
    assert one == two
    assert first.result("fit").training is not None


def test_step_results_match_the_engines_called_directly() -> None:
    from aidatasetkit.validation import cross_validate

    tables = _tables()
    report = execute(_plan(), [approve(_plan(), "owner")], tables)
    direct = cross_validate(tables["development"], target="churned",
                            model="logistic_regression", positive_label="yes", n_splits=3)
    assert report.to_dict()["steps"][1]["result"] == json.loads(
        json.dumps(direct.to_dict()))


def test_a_failing_step_fails_the_run_and_later_steps_are_skipped() -> None:
    plan = build_plan("broken", datasets={"development": {"kind": "table"}}, steps=[
        {"id": "leak", "capability": "profiling.check_leakage",
         "params": {"frame": {D: "development"}, "target": "churned"}},
        {"id": "cv", "capability": "validation.cross_validate",
         "params": {"frame": {D: "development"}, "target": "churned",
                    "model": "logistic_regression", "group_column": "missing_column"}},
        {"id": "fit", "capability": "training.fit_model",
         "params": {"frame": {D: "development"}, "target": "churned",
                    "model": "logistic_regression"}},
    ])
    report = execute(plan, [], {"development": _customers()})
    assert report.status == "failed" and not report.succeeded
    statuses = [step.status for step in report.steps]
    assert statuses == ["completed", "failed", "skipped"]
    assert report.steps[1].error and report.steps[1].error["type"]
    assert "failed" in report.guidance.summary


def test_a_copy_of_the_target_blocks_training_on_that_table() -> None:
    frame = _customers()
    frame["churn_copy"] = frame["churned"]
    plan = build_plan("leaky", datasets={"development": {"kind": "table"}}, steps=[
        {"id": "leak", "capability": "profiling.check_leakage",
         "params": {"frame": {D: "development"}, "target": "churned"}},
        {"id": "fit", "capability": "training.fit_model",
         "params": {"frame": {D: "development"}, "target": "churned",
                    "model": "logistic_regression"}},
    ])
    report = execute(plan, [], {"development": frame})
    assert report.status == "blocked"
    leak = report.to_dict()["steps"][0]["result"]
    assert leak["blocking"] is True
    assert any(f["column"] == "churn_copy" and f["certain"] for f in leak["findings"])
    assert report.steps[1].status == "blocked"
    assert report.steps[1].error["type"] == "LeakageBlocked"


def test_a_missing_table_is_refused_before_anything_runs() -> None:
    tables = _tables()
    tables.pop("holdout")
    with pytest.raises(PlanError, match="holdout"):
        execute(_plan(), [approve(_plan(), "owner")], tables)
    with pytest.raises(PlanError, match="DataFrame"):
        execute(_plan(), [approve(_plan(), "owner")], {**_tables(), "holdout": [1, 2]})


def test_a_plan_cannot_name_code_that_is_not_a_registered_capability() -> None:
    document = _plan().to_dict()
    document["steps"][1]["capability"] = "os.system"
    with pytest.raises(PlanValidationError, match="UNKNOWN_CAPABILITY"):
        execute(document, [], _tables())
    document = _plan().to_dict()
    document["steps"][1]["params"]["model"] = "subprocess.run"
    with pytest.raises(PlanValidationError, match="PARAMS_INVALID|MODEL_UNKNOWN"):
        execute(document, [], _tables())
    document = _plan().to_dict()
    document["steps"][1]["params"]["model"] = {"__class__": "os.system"}
    with pytest.raises(PlanValidationError, match="PARAMS_INVALID"):
        execute(document, [], _tables())


def test_paths_stay_inside_the_workspace(tmp_path: Path) -> None:
    from aidatasetkit.capabilities.convert import resolve_workspace_path

    (tmp_path / "ws").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "ws" / "link").symlink_to(outside, target_is_directory=True)
    assert resolve_workspace_path("models/a", tmp_path / "ws") == (
        tmp_path / "ws" / "models" / "a").resolve()
    for bad in ("../x", "/etc/passwd", "a/../../x", "link/model", "a\\b"):
        with pytest.raises(PlanError):
            resolve_workspace_path(bad, tmp_path / "ws")
    with pytest.raises(PlanError, match="workspace"):
        resolve_workspace_path("models/a", None)


def test_save_and_load_through_a_plan(tmp_path: Path) -> None:
    pytest.importorskip("skops")
    tables = _tables()
    plan = build_plan("persist", datasets={"development": {"kind": "table"},
                                           "new_rows": {"kind": "table"}}, steps=[
        {"id": "leak", "capability": "profiling.check_leakage",
         "params": {"frame": {D: "development"}, "target": "churned"}},
        {"id": "fit", "capability": "training.fit_model",
         "params": {"frame": {D: "development"}, "target": "churned",
                    "model": "logistic_regression"}},
        {"id": "save", "capability": "lifecycle.save_model",
         "params": {"model": {S: "fit"}, "path": "models/churn"}},
        {"id": "load", "capability": "lifecycle.load_model",
         "params": {"path": "models/churn"}},
        {"id": "card", "capability": "lifecycle.model_card", "params": {"source": {S: "load"}}},
        {"id": "name", "capability": "lifecycle.manifest_value",
         "params": {"manifest": {S: "load"}, "key": "model/name"}},
        {"id": "predict", "capability": "lifecycle.predict_batch",
         "params": {"model": {S: "load"}, "rows": {D: "new_rows"}}},
    ])
    data = {"development": tables["development"],
            "new_rows": tables["validation"].drop(columns=["churned"])}
    (tmp_path / "models").mkdir()
    with pytest.raises(ApprovalError, match=r"\['load', 'save'\]"):
        execute(plan, [], data, workspace=tmp_path)
    report = execute(plan, [approve(plan, "owner")], data, workspace=tmp_path)
    assert report.status == "completed", report.to_dict()["steps"]
    assert (tmp_path / "models" / "churn" / "manifest.json").is_file()
    assert report.to_dict()["steps"][5]["result"] == "logistic_regression"
    direct = report.result("fit").training
    from aidatasetkit.prediction import predict_frame

    expected = predict_frame(direct, data["new_rows"]).predictions
    assert np.array_equal(report.result("predict").predictions, expected)


def test_a_path_step_without_a_workspace_fails_cleanly(tmp_path: Path) -> None:
    plan = build_plan("read", datasets={}, steps=[
        {"id": "manifest", "capability": "lifecycle.read_manifest",
         "params": {"path": "models/none"}}])
    report = execute(plan, [approve(plan, "owner")], {})
    assert report.status == "failed"
    assert report.steps[0].error["type"] == "PlanError"


def test_converters_build_only_library_types() -> None:
    from aidatasetkit.capabilities.convert import convert_argument
    from aidatasetkit.forecasting import ARIMA, ETS
    from aidatasetkit.optimization import Budget

    def spec(cid: str, name: str) -> Any:
        found = get_capability(cid).param(name)
        assert found is not None
        return found

    def nothing(_: str) -> None:
        raise AssertionError("no lookup expected")

    common = {"data": nothing, "step": nothing, "workspace": None}
    model = convert_argument(spec("forecasting.fit_forecast", "model"),
                             {"kind": "arima", "order": [0, 1, 1]}, **common)
    assert model == ARIMA(order=(0, 1, 1))
    assert convert_argument(spec("forecasting.fit_forecast", "model"), {"kind": "ets"},
                            **common) == ETS()
    assert convert_argument(spec("optimization.tune", "budget"), {"max_trials": 3},
                            **common) == Budget(max_trials=3)
    pd_spec = spec("explain.partial_dependence", "percentiles")
    assert convert_argument(pd_spec, [0.1, 0.9], **common) == (0.1, 0.9)
