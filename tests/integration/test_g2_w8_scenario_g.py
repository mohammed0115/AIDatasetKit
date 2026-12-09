"""Scenario G (W8): an agent discovers capabilities, plans, validates, gets approval,
executes and reads the report.

The "agent" here is deterministic code acting through the same surface an LLM
agent would: it reads the tool definitions, emits tool calls (name +
arguments), turns them into plan steps, and never calls an engine directly.
Pass condition (GEN2_EXECUTION_PLAN §3): the gated step is refused without
approval, and the plan JSON is reproducible.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.capabilities import capability_id_for_tool, export_tools, validate_arguments
from aidatasetkit.core.exceptions import ApprovalError
from aidatasetkit.orchestration import Plan, approve, build_plan, execute, validate_plan

GUIDE = Path(aidatasetkit.__file__).parent.parent / "docs" / "USER_GUIDE.md"


def _tables() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(11)
    n = 700
    frame = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, n).astype(float),
        "monthly_spend": rng.normal(250, 60, n),
        "support_calls": rng.poisson(1.5, n).astype(float),
        "region": rng.choice(["north", "south"], n),
    })
    score = (-frame["tenure_months"] / 18 + frame["support_calls"] * 0.6
             + rng.normal(scale=0.8, size=n))
    frame["churned"] = np.where(score > np.quantile(score, 0.7), "yes", "no")
    return {"development": frame.iloc[:400], "validation": frame.iloc[400:550],
            "holdout": frame.iloc[550:]}


def _agent_tool_calls() -> list[tuple[str, dict[str, Any]]]:
    """What an agent would emit after reading the tool definitions."""
    learn = {"target": "churned", "model": "logistic_regression", "positive_label": "yes"}
    return [
        ("profiling__check_leakage", {"frame": {"$data": "development"}, "target": "churned"}),
        ("validation__recommend_validation",
         {"frame": {"$data": "development"}, "target": "churned", "positive_label": "yes"}),
        ("validation__cross_validate", {"frame": {"$data": "development"}, **learn}),
        ("optimization__tune", {"frame": {"$data": "development"}, **learn,
                                "space": {"C": [0.1, 1.0, 10.0]},
                                "budget": {"max_trials": 3}}),
        ("training__fit_model", {"frame": {"$data": "development"}, **learn}),
        ("explain__permutation_importance",
         {"result": {"$step": "s5"}, "frame": {"$data": "validation"}, "target": "churned"}),
        ("governance__fairness_report",
         {"model": {"$step": "s5"}, "frame": {"$data": "validation"}, "target": "churned",
          "sensitive": "region"}),
        ("diagnostics__select_threshold",
         {"result": {"$step": "s5"}, "frame": {"$data": "validation"}, "target": "churned",
          "costs": {"false_positive": 1.0, "false_negative": 5.0}}),
        ("diagnostics__apply_threshold",
         {"selection": {"$step": "s8"}, "result": {"$step": "s5"},
          "frame": {"$data": "holdout"}, "target": "churned"}),
    ]


def _agent_plan() -> Plan:
    tools = {tool["name"]: tool for tool in export_tools("input_schema")}
    steps = []
    for index, (name, arguments) in enumerate(_agent_tool_calls(), start=1):
        assert name in tools, name
        cid = capability_id_for_tool(name)
        assert validate_arguments(cid, arguments) == [], (name, arguments)
        steps.append({"id": f"s{index}", "capability": cid, "params": arguments})
    return build_plan("agent churn plan", steps=steps, datasets={
        "development": {"kind": "table", "description": "rows to learn and choose on"},
        "validation": {"kind": "table", "description": "rows to explain and set a threshold"},
        "holdout": {"kind": "final_holdout", "description": "scored once, at the end"},
    })


def test_scenario_g_discover_plan_validate_approve_execute_report() -> None:
    tables = _tables()
    plan = _agent_plan()

    report = validate_plan(plan)
    assert report.valid, report.to_dict()["issues"]
    assert set(report.gated) == {"s4", "s9"}

    with pytest.raises(ApprovalError, match=r"\['s4', 's9'\]"):
        execute(plan, [], tables)

    approval = approve(plan, "data owner", note="reviewed the gated steps")
    run = execute(plan, [approval], tables)
    payload = json.loads(json.dumps(run.to_dict(), allow_nan=False))
    assert payload["status"] == "completed"
    for step in payload["steps"]:
        assert step["status"] == "completed", step
        assert step["result"]["schema"].startswith("aidatasetkit.")
        assert step["guidance"]["summary"], step["capability"]
    assert [s["id"] for s in payload["steps"] if s["approved_by"]] == ["s4", "s9"]
    fairness = payload["steps"][6]["result"]
    assert fairness["schema"] == "aidatasetkit.governance.fairness/1"


def test_the_plan_json_is_reproducible() -> None:
    first, second = _agent_plan(), _agent_plan()
    assert first.to_json() == second.to_json()
    assert first.plan_hash == second.plan_hash
    again = Plan.from_json(first.to_json())
    assert again.plan_hash == first.plan_hash and again.to_json() == first.to_json()
    assert re.fullmatch(r"[0-9a-f]{64}", first.plan_hash)


def test_the_holdout_used_by_the_agent_for_tuning_is_refused() -> None:
    document = _agent_plan().to_dict()
    document["steps"][3]["params"]["frame"] = {"$data": "holdout"}
    report = validate_plan(document)
    assert {"HOLDOUT_USED_FOR_TUNING", "HOLDOUT_USED_TWICE", "LEAKAGE_CHECK_MISSING"} <= set(
        report.codes)


def test_importing_the_package_and_orchestration_loads_no_heavy_library() -> None:
    script = (
        "import sys, aidatasetkit;"
        "a = any(m.split('.')[0] in ('sklearn', 'scipy', 'torch', 'shap', 'optuna', 'skops',"
        " 'statsmodels') for m in sys.modules);"
        "import aidatasetkit.orchestration as o;"
        "o.validate_plan({'schema': 'aidatasetkit.orchestration.plan/1', 'name': 'x',"
        " 'datasets': {}, 'steps': [{'id': 'a', 'capability': 'forecasting.plan_origins',"
        " 'params': {'length': 10, 'horizon': 1, 'step': 1, 'min_train_size': 5,"
        " 'window': 'expanding'}}]});"
        "b = sorted(m for m in ('torch', 'shap', 'optuna', 'skops', 'statsmodels')"
        " if m in sys.modules);"
        "print(a, b, 'aidatasetkit.orchestration' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "False [] True"


def _guide_example() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    section = text.split("### 4.13 Agents and orchestration", 1)[1]
    match = re.search(r"```python\n(.*?)```", section, re.S)
    assert match, "the agents section has no python example"
    return match.group(1)


def test_the_user_guide_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    exec(compile(_guide_example(), "USER_GUIDE.md#4.13", "exec"), {"__name__": "__guide__"})
    out = capsys.readouterr().out
    assert "refused: ApprovalError" in out
    assert "status: completed" in out
