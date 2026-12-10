"""W9 integration: interop through the capability registry, plans, and the user guide.

* ``interop.load_records`` is a registered, ungated capability that reads a
  records CSV inside the run's workspace (W8 path convention: relative paths,
  resolved inside ``workspace``) and returns the records description;
* alignment, folds by sample id and the split-consistency check run as plan
  steps;
* ``import aidatasetkit`` and ``import aidatasetkit.interop`` load no optional
  backend (and no scikit-learn until folds are drawn);
* the user-guide example of the interop chapter runs as printed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import aidatasetkit
from aidatasetkit.capabilities import get_capability, list_capabilities, validate_arguments
from aidatasetkit.orchestration import build_plan, execute, validate_plan

ROOT = Path(aidatasetkit.__file__).parent.parent
GUIDE = ROOT / "docs" / "USER_GUIDE.md"
FIXTURES = ROOT / "examples" / "kit_records"


def test_the_interop_capabilities_are_registered_and_ungated() -> None:
    ids = {c.id for c in list_capabilities() if c.engine == "interop"}
    assert ids == {"interop.load_records", "interop.read_records_schema",
                   "interop.align_samples", "interop.split_by_sample",
                   "interop.check_split_consistency", "interop.check_sample_ids",
                   "interop.check_dataset_reference", "interop.check_tensor_batch"}
    load = get_capability("interop.load_records")
    assert not load.gated and load.plannable and "limits" in load.hidden
    assert {p.name: p.kind for p in load.params}["csv_path"] == "path"
    assert validate_arguments("interop.load_records", {"csv_path": "../x.csv"})
    assert not get_capability("deep.flatten_batch").plannable
    leakage = get_capability("profiling.check_leakage")
    assert "feature_groups" in {p.name for p in leakage.params}


def test_a_plan_loads_kit_records_inside_the_workspace(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "image", tmp_path / "image")
    plan = build_plan("records", datasets={}, steps=[
        {"id": "schema", "capability": "interop.read_records_schema",
         "params": {"path": "image/schema.json"}},
        {"id": "records", "capability": "interop.load_records",
         "params": {"csv_path": "image/records.csv"}},
    ])
    assert validate_plan(plan).valid
    report = execute(plan, workspace=tmp_path)
    assert report.status == "completed", report.to_dict()
    loaded = report.steps[1].result
    assert loaded["schema"] == "aidatasetkit.interop.records/1"
    assert loaded["cross_validate_arguments"] == {"target": "label", "group_column": "group_id"}
    assert loaded["feature_groups"] == {"color": 16, "texture": 4, "hog": 16}
    assert report.steps[1].guidance["summary"].startswith("Loaded 60 rows")
    records = report.outputs["records"]
    assert records.model_frame().shape == (60, 38)


def test_a_records_path_outside_the_workspace_is_refused(tmp_path: Path) -> None:
    plan = build_plan("records", datasets={}, steps=[
        {"id": "records", "capability": "interop.load_records",
         "params": {"csv_path": "missing/records.csv"}}])
    report = execute(plan, workspace=tmp_path)
    assert report.status == "failed"
    assert report.steps[0].error["type"] == "InputNotFoundError"
    issues = validate_plan({"schema": "aidatasetkit.orchestration.plan/1", "name": "x",
                            "datasets": {}, "steps": [{"id": "r",
                                                       "capability": "interop.load_records",
                                                       "params": {"csv_path": "/etc/x.csv"}}]})
    assert "PARAMS_INVALID" in issues.codes


def test_alignment_folds_and_consistency_run_as_plan_steps() -> None:
    plan = build_plan("multimodal", datasets={}, steps=[
        {"id": "align", "capability": "interop.align_samples",
         "params": {"sources": {"image": ["s1", "s2", "s3", "s4"],
                                "text": ["s4", "s3", "s2", "s1", "s9"]}}},
        {"id": "folds", "capability": "interop.split_by_sample",
         "params": {"alignment": {"$step": "align"},
                    "groups": {"s1": "a", "s2": "a", "s3": "b", "s4": "b"}, "n_splits": 2}},
        {"id": "check", "capability": "interop.check_split_consistency",
         "params": {"assignments": {"image": {"s1": "train", "s3": "test"},
                                    "text": {"s1": "test", "s3": "test"}}}},
    ])
    report = execute(plan)
    assert report.status == "completed"
    align, folds, check = (step.result for step in report.steps)
    assert align["aligned_samples"] == 4 and align["unmatched"] == {"image": 0, "text": 1}
    assert folds["evaluation_fold_sizes"] == [2, 2] and folds["group_aware"]
    assert check["consistent"] is False and check["conflicting_samples"] == 1


def test_importing_interop_loads_no_backend() -> None:
    script = (
        "import sys, aidatasetkit;"
        "a = sorted(m for m in ('sklearn', 'scipy', 'torch', 'shap', 'optuna', 'skops',"
        " 'statsmodels') if m in sys.modules);"
        "import aidatasetkit.interop as i;"
        "r = i.load_records(sys.argv[1]);"
        "b = sorted(m for m in ('sklearn', 'scipy', 'torch', 'shap', 'optuna', 'skops',"
        " 'statsmodels') if m in sys.modules);"
        "print(a, b, r.rows)"
    )
    out = subprocess.run([sys.executable, "-c", script, str(FIXTURES / "text" / "records.csv")],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[] [] 40"


def _guide_example() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    section = text.split("### 4.14 Records from other libraries", 1)[1]
    match = re.search(r"```python\n(.*?)```", section, re.S)
    assert match, "the interop section has no python example"
    return match.group(1)


def test_the_user_guide_example_runs(monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(ROOT)
    exec(compile(_guide_example(), "USER_GUIDE.md#4.14", "exec"), {"__name__": "__guide__"})
    out = capsys.readouterr().out
    assert "Loaded 60 rows of aiimagekit.records 1.1.0" in out
    assert "{'target': 'label', 'group_column': 'group_id'}" in out
    assert "grouped advisory" in out
    assert "over 3 group folds" in out
    assert "48 development rows, 12 holdout rows" in out
    assert "(160, 192) float32" in out
    assert "UnknownRoleError" in out
    assert "every modality evaluates the same samples" in out
