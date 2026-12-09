"""G2-ORC-03: CLI commands for agents and the Gen II engines, JSON in -> JSON out.

Each command is run in-process through ``main`` (stdout captured) and its JSON
read back. A gated command exits 3 and runs nothing without an approval file;
the plan it prints is deterministic, so ``plan approve`` on it produces the
file that lets the same command run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.cli import main
from aidatasetkit.cli.agent import AGENT_COMMANDS


def _run(capsys: pytest.CaptureFixture[str], *argv: Any) -> tuple[int, Any]:
    code = main([str(item) for item in argv])
    out = capsys.readouterr().out
    return code, json.loads(out) if out.strip() else None


@pytest.fixture()
def files(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(3)
    n = 300
    frame = pd.DataFrame({
        "tenure": rng.integers(1, 72, n).astype(float),
        "spend": rng.normal(250, 60, n),
        "plan": rng.choice(["basic", "plus"], n),
    })
    frame["churned"] = np.where(-frame["tenure"] / 18 + rng.normal(size=n) > -1.4, "yes", "no")
    months = pd.date_range("2018-01-01", periods=48, freq="MS")
    sales = pd.DataFrame({"month": months.strftime("%Y-%m-%d"),
                          "units": 100 + np.arange(48) * 2.0
                          + 10 * np.sin(np.arange(48) * 2 * np.pi / 12)
                          + rng.normal(scale=2.0, size=48)})
    paths = {"train": tmp_path / "train.csv", "eval": tmp_path / "eval.csv",
             "rows": tmp_path / "rows.csv", "sales": tmp_path / "sales.csv"}
    frame.iloc[:220].to_csv(paths["train"], index=False)
    frame.iloc[220:].to_csv(paths["eval"], index=False)
    frame.iloc[220:].drop(columns=["churned"]).to_csv(paths["rows"], index=False)
    sales.to_csv(paths["sales"], index=False)
    return paths


def test_the_parser_lists_every_agent_command() -> None:
    from aidatasetkit.cli import build_parser

    parser = build_parser()
    choices = next(a for a in parser._actions if hasattr(a, "choices") and a.choices).choices
    assert set(AGENT_COMMANDS) | {"audit", "transform"} == set(choices)


@pytest.mark.parametrize("fmt", ["json", "json_schema", "function_parameters", "input_schema",
                                 "plan_schema"])
def test_capabilities_command(capsys: pytest.CaptureFixture[str], fmt: str,
                              tmp_path: Path) -> None:
    code, payload = _run(capsys, "capabilities", "--all", "--format", fmt,
                         "--output", tmp_path / "out.json")
    assert code == 0
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8")) == payload
    if fmt == "json":
        assert payload["schema"] == "aidatasetkit.capability_list/1"
        assert len(payload["capabilities"]) > 40
    elif fmt == "plan_schema":
        assert payload["title"] == "aidatasetkit.orchestration.plan/1"


def test_cross_validate_round_trip(capsys: pytest.CaptureFixture[str],
                                   files: dict[str, Path]) -> None:
    code, report = _run(capsys, "cross-validate", files["train"], "--target", "churned",
                        "--model", "logistic_regression", "--positive-label", "yes",
                        "--params", '{"n_splits": 3, "strategy": "stratified"}')
    assert code == 0, report
    assert report["status"] == "completed"
    assert [s["capability"] for s in report["steps"]] == [
        "profiling.check_leakage", "validation.cross_validate"]
    assert report["steps"][1]["result"]["schema"] == "aidatasetkit.validation.cross_validation/1"
    assert len(report["steps"][1]["result"]["folds"]) == 3


def test_tune_is_gated_until_an_approval_file_is_given(
    capsys: pytest.CaptureFixture[str], files: dict[str, Path], tmp_path: Path,
) -> None:
    args = ("tune", files["train"], "--target", "churned", "--model", "logistic_regression",
            "--params", '{"space": {"C": [0.1, 1.0]}, "n_splits": 3}')
    code, refused = _run(capsys, *args)
    assert code == 3 and refused["error"] == "ApprovalError"
    plan_file = tmp_path / "plan.json"
    code, plan = _run(capsys, *args, "--print-plan", "--output", plan_file)
    assert code == 0 and plan["schema"] == "aidatasetkit.orchestration.plan/1"
    _, again = _run(capsys, *args, "--print-plan")
    assert again == plan
    code, approval = _run(capsys, "plan", "approve", plan_file, "--approver", "owner",
                          "--output", tmp_path / "approval.json")
    assert code == 0 and approval["steps"] == ["main"]
    code, report = _run(capsys, *args, "--approval", tmp_path / "approval.json")
    assert code == 0 and report["status"] == "completed"
    assert report["steps"][1]["approved_by"] == ["owner"]
    code, refused = _run(capsys, "tune", files["train"], "--target", "churned", "--model",
                         "logistic_regression", "--params", '{"space": {"C": [0.5]}}',
                         "--approval", tmp_path / "approval.json")
    assert code == 3 and "another version" in refused["message"]


def test_plan_validate_and_execute_round_trip(
    capsys: pytest.CaptureFixture[str], files: dict[str, Path], tmp_path: Path,
) -> None:
    plan = {
        "schema": "aidatasetkit.orchestration.plan/1", "name": "explain", "description": "",
        "datasets": {"train": {"kind": "table"}, "evaluation": {"kind": "table"}},
        "steps": [
            {"id": "leak", "capability": "profiling.check_leakage",
             "params": {"frame": {"$data": "train"}, "target": "churned"}},
            {"id": "fit", "capability": "training.fit_model",
             "params": {"frame": {"$data": "train"}, "target": "churned",
                        "model": "logistic_regression"}},
            {"id": "pdp", "capability": "explain.partial_dependence",
             "params": {"result": {"$step": "fit"}, "frame": {"$data": "evaluation"},
                        "feature": "tenure", "grid_resolution": 5}},
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    code, report = _run(capsys, "plan", "validate", path)
    assert code == 0 and report["valid"] and report["gated_steps"] == {}
    code, run = _run(capsys, "plan", "execute", path, "--data", f"train={files['train']}",
                     "--data", f"evaluation={files['eval']}")
    assert code == 0 and run["status"] == "completed"
    assert run["steps"][2]["result"]["schema"] == "aidatasetkit.explain.partial_dependence/1"
    plan["steps"].pop(0)
    path.write_text(json.dumps(plan), encoding="utf-8")
    code, report = _run(capsys, "plan", "validate", path)
    assert code == 2 and [i["code"] for i in report["issues"]] == ["LEAKAGE_CHECK_MISSING"]
    code, refused = _run(capsys, "plan", "execute", path, "--data", f"train={files['train']}",
                         "--data", f"evaluation={files['eval']}")
    assert code == 2 and refused["issues"][0]["code"] == "LEAKAGE_CHECK_MISSING"
    code, _ = _run(capsys, "plan", "approve", path, "--approver", "owner")
    assert code == 2


@pytest.mark.parametrize("method", ["permutation", "native"])
def test_explain_command(capsys: pytest.CaptureFixture[str], files: dict[str, Path],
                         method: str) -> None:
    code, report = _run(capsys, "explain", files["train"], files["eval"], "--target",
                        "churned", "--model", "random_forest_classifier", "--method", method)
    assert code == 0, report
    assert report["steps"][-1]["result"]["schema"] == "aidatasetkit.explain.explanation/1"


def test_drift_command(capsys: pytest.CaptureFixture[str], files: dict[str, Path]) -> None:
    code, report = _run(capsys, "drift", files["train"], files["eval"])
    assert code == 0
    result = report["steps"][0]["result"]
    assert result["schema"] == "aidatasetkit.monitoring.drift_report/1"
    assert result["guidance"]["summary"]


@pytest.mark.parametrize("command", ["forecast", "backtest"])
def test_forecasting_commands(capsys: pytest.CaptureFixture[str], files: dict[str, Path],
                              command: str) -> None:
    pytest.importorskip("statsmodels")
    code, report = _run(capsys, command, files["sales"], "--value-column", "units",
                        "--time-column", "month", "--model", '{"kind": "ets", "trend": "add"}',
                        "--horizon", "3", "--frequency", "month",
                        "--params", '{"seasonal_period": 12}')
    assert code == 0, report
    schema = report["steps"][0]["result"]["schema"]
    assert schema.endswith("forecast/1" if command == "forecast" else "backtest/1")


def test_forecasting_without_the_extra_is_refused_as_unavailable(
    capsys: pytest.CaptureFixture[str], files: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aidatasetkit.capabilities import availability

    monkeypatch.setattr(availability, "_found", lambda name: False)
    code, report = _run(capsys, "forecast", files["sales"], "--value-column", "units",
                        "--time-column", "month")
    assert code == 2 and report["issues"][0]["code"] == "CAPABILITY_UNAVAILABLE"


def test_save_load_predict_need_approvals(
    capsys: pytest.CaptureFixture[str], files: dict[str, Path], tmp_path: Path,
) -> None:
    pytest.importorskip("skops")
    workspace = tmp_path / "ws"
    save = ("save", files["train"], "--target", "churned", "--model", "logistic_regression",
            "--name", "churn", "--workspace", workspace)
    assert _run(capsys, *save)[0] == 3
    assert not (workspace / "churn").exists()
    approvals = {}
    for name, args in {"save": save,
                       "load": ("load", "churn", "--workspace", workspace),
                       "predict": ("predict", "churn", files["rows"], "--workspace",
                                   workspace)}.items():
        plan_file = tmp_path / f"{name}.plan.json"
        _run(capsys, *args, "--print-plan", "--output", plan_file)
        approvals[name] = tmp_path / f"{name}.approval.json"
        _run(capsys, "plan", "approve", plan_file, "--approver", "owner", "--output",
             approvals[name])
    code, saved = _run(capsys, *save, "--approval", approvals["save"])
    assert code == 0 and (workspace / "churn" / "manifest.json").is_file()
    code, loaded = _run(capsys, "load", "churn", "--workspace", workspace, "--approval",
                        approvals["load"])
    assert code == 0
    assert loaded["steps"][0]["result"]["schema"] == "aidatasetkit.lifecycle.loaded_model/1"
    out = tmp_path / "predictions.csv"
    code, predicted = _run(capsys, "predict", "churn", files["rows"], "--workspace", workspace,
                           "--approval", approvals["predict"], "--predictions-out", out)
    assert code == 0
    assert predicted["steps"][1]["result"]["row_count"] == 80
    assert len(pd.read_csv(out)) == 80


def test_a_failing_step_exits_one_with_the_report(
    capsys: pytest.CaptureFixture[str], files: dict[str, Path],
) -> None:
    code, report = _run(capsys, "cross-validate", files["train"], "--target", "churned",
                        "--model", "logistic_regression", "--params",
                        '{"group_column": "no_such_column"}')
    assert code == 1 and report["status"] == "failed"


def test_bad_input_files_are_one_line_errors(
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert main(["plan", "validate", str(bad)]) == 1
    assert "not valid UTF-8 JSON" in capsys.readouterr().err
    assert main(["plan", "validate", str(tmp_path / "missing.json")]) == 1
    assert "File not found" in capsys.readouterr().err
