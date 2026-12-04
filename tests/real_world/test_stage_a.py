"""R6 Stage A: real-world datasets checked against independent oracles.

The datasets are public but are **not** in the repository and CI has no network
for them, so every test here skips unless the cache exists. Populate it with::

    python scripts/real_world_stage_a.py download

(``AIDK_R6_DATA`` overrides the default ``~/.cache/aidk-r6-data``). Each case
runs in its own memory-capped subprocess through the harness, which compares the
public API with stdlib/pandas/numpy/scipy/sklearn/sqlite3 oracles or asserts a
documented refusal. Checks that fail because of an open R6 finding are listed in
``KNOWN_FINDINGS``; the test fails if a known failure disappears too, so the
list is kept honest when a fix lands.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "real_world_stage_a.py"
DATA = Path(os.environ.get("AIDK_R6_DATA", Path.home() / ".cache" / "aidk-r6-data"))

#: case -> check names that fail today because of an open finding.
KNOWN_FINDINGS: dict[str, set[str]] = {
    "A10_chinook_sqlite": {"SQLite REAL column Total profiled as numeric (NEW-R6-004)"},
    "B5_insee_geo_codes": {
        "departements REG: codes whose leading zeros are lost (NEW-R6-007)",
        "communes REG: codes whose leading zeros are lost (NEW-R6-007)",
        "communes COMPARENT: codes whose leading zeros are lost (NEW-R6-007)",
    },
}

pytestmark = [
    pytest.mark.skipif(not (DATA / "ext").is_dir(), reason=f"R6 data cache {DATA} absent (no network in CI)"),
    pytest.mark.skipif(sys.platform == "win32", reason="harness caps memory with POSIX RLIMIT_AS"),
]


def _harness():
    spec = importlib.util.spec_from_file_location("real_world_stage_a", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CASE_IDS = [
    "A1_breast_cancer",
    "A2_wine_quality",
    "A3_bike_sharing",
    "A4_student_performance",
    "A5_heart_cleveland",
    "A6_air_quality",
    "A7_online_shoppers",
    "A8_palmer_penguins",
    "A9_world_bank_gdp",
    "A9b_world_bank_gdp_arabic",
    "A9c_world_bank_json",
    "A10_chinook_sqlite",
    "A10b_chinook_json",
    "B1_uk_hmt_spend",
    "B2_uk_hmrc_spend",
    "B3_uci_online_retail",
    "B4_qatar_budget_arabic",
    "B5_insee_geo_codes",
    "C1_accounting_formats_control",
]


def test_case_list_matches_harness() -> None:
    assert list(_harness().CASES) == CASE_IDS


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_stage_a_case(case_id: str) -> None:
    harness = _harness()
    result = harness.run_isolated(case_id, sys.executable, harness.DEFAULT_MEM_MB, timeout=1800)
    if result["status"] == "unverified":
        pytest.skip(result["error"])
    assert result["status"] in ("pass", "fail"), result.get("error") or result.get("stderr")
    failed = {c["check"] for c in result["checks"] if c["match"] is False}
    assert failed == KNOWN_FINDINGS.get(case_id, set()), [
        c for c in result["checks"] if c["match"] is False
    ]
    assert result["n_checks"] >= 4
