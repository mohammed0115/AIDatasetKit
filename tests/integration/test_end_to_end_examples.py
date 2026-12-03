"""P13: every documented end-to-end example runs against the public API.

Each script asserts its own key results, so a passing run means the example is
both executable and still telling the truth.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "end_to_end"
SCRIPTS = sorted(path.name for path in EXAMPLES.glob("[0-9][0-9]_*.py"))


def test_the_ten_documented_areas_are_covered() -> None:
    assert SCRIPTS == [
        "01_ingestion.py",
        "02_profiling.py",
        "03_cleaning.py",
        "04_statistics.py",
        "05_trends_forecast.py",
        "06_multi_dataset.py",
        "07_reports_charts.py",
        "08_machine_learning.py",
        "09_ai_context.py",
        "10_cli.py",
    ]


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_runs(script: str) -> None:
    run = subprocess.run(
        [sys.executable, script],
        cwd=EXAMPLES,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, f"{script} failed:\n{run.stdout[-2000:]}\n{run.stderr[-4000:]}"


@pytest.mark.parametrize("script", SCRIPTS)
def test_examples_use_public_imports_only(script: str) -> None:
    text = (EXAMPLES / script).read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("from aidatasetkit", "import aidatasetkit")):
            module = stripped.split()[1]
            assert not any(part.startswith("_") for part in module.split(".")), line
