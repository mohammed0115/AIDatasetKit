"""PERF-007 (R5-B): benchmark reports record the machine profile they were measured on.

The committed G11 and G12 artifacts were measured on two machines (Windows
i7-13620H x16 and Linux i5-3210M x4) with the same pandas 3.0.5 / numpy 2.5.2.
The profile ``id`` must tell them apart, and must be equal for equal profiles.
Oracle: the environment blocks of the committed artifacts, read directly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "docs" / "evidence" / "artifacts"


@pytest.fixture(scope="module")
def suite() -> ModuleType:
    spec = importlib.util.spec_from_file_location("r5b_benchmark_suite", ROOT / "scripts" / "benchmark_suite.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _environment(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))["environment"]


def test_profiles_of_the_g11_and_g12_artifacts(suite: ModuleType) -> None:
    g11 = suite.machine_profile(_environment("g11_benchmark_smoke.json"))
    g12 = suite.machine_profile(_environment("g12_benchmark_sizes.json"))
    assert g11["id"] != g12["id"]  # different machines
    for profile in (g11, g12):
        fields = profile["fields"]
        assert (fields["pandas_version"], fields["numpy_version"]) == ("3.0.5", "2.5.2")
    assert g11["fields"]["cpu_model"] == "13th Gen Intel(R) Core(TM) i7-13620H"
    assert g12["fields"]["cpu_model"] == "Intel(R) Core(TM) i5-3210M CPU @ 2.50GHz"
    assert g12["fields"]["cpu_count"] == 4
    # Same machine and stack -> same id, whatever the run (G11 smoke vs memory runs).
    same = suite.machine_profile(_environment("g11_file_profile_memory.json"))
    assert same["id"] == g11["id"]


def test_old_reports_keep_unknown_fields_unknown(suite: ModuleType) -> None:
    profile = suite.machine_profile(_environment("g11_benchmark_baseline.json"), "baseline")
    assert profile["fields"]["cpu_model"] is None
    assert profile["fields"]["ram_total_bytes"] is None
    line = suite.describe_profile(profile)
    assert "(baseline)" in line and "CPU unknown x16" in line and "RAM unknown" in line
    assert "pandas 3.0.5, numpy 2.5.2" in line


def test_a_run_records_profile_and_load(suite: ModuleType, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    code = suite.main([
        "--case", "multi_value_frequencies", "--sizes", "1000", "--repeats", "1",
        "--no-trace", "--quiet", "--machine-profile", "ci-test", "--out", str(out),
    ])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    profile = report["run_parameters"]["machine_profile"]
    assert profile == suite.machine_profile(report["environment"], "ci-test")
    import numpy
    import pandas

    assert profile["fields"]["pandas_version"] == pandas.__version__
    assert profile["fields"]["numpy_version"] == numpy.__version__
    for key in ("load_average_at_start", "load_average_at_end"):
        value = report["run_parameters"][key]
        assert value is None or (len(value) == 3 and all(v >= 0 for v in value))
