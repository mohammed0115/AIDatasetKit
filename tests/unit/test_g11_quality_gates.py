"""G11-18/19/20: the quality gates are in force and cannot be weakened quietly.

* Warnings: the suite configuration turns every warning into an error, with
  only module-qualified, documented exceptions.
* Lint: the repository-wide ruff rule set keeps syntax errors and Pyflakes.
* Types: mypy checks the whole package with imports followed; no first-party
  module is skipped or ignored, and modules changed by G11 carry no type debt.
"""

from __future__ import annotations

import tomllib
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

G11_MODULES = (
    "aidatasetkit/benchmark/",
    "aidatasetkit/core/",
    "aidatasetkit/transform/chunked.py",
    "aidatasetkit/profiling/chunked.py",
    "aidatasetkit/profiling/profiler.py",
    "aidatasetkit/profiling/quality.py",
    "aidatasetkit/trends/forecast.py",
    "aidatasetkit/contracts/discovery.py",
)


def test_a_warning_fails_the_test_that_raises_it() -> None:
    with pytest.raises(UserWarning):
        warnings.warn("probe", UserWarning, stacklevel=1)
    with pytest.raises(DeprecationWarning):
        warnings.warn("probe", DeprecationWarning, stacklevel=1)
    with pytest.raises(FutureWarning):
        warnings.warn("probe", FutureWarning, stacklevel=1)


def test_warning_exceptions_are_few_and_module_qualified() -> None:
    filters = PYPROJECT["tool"]["pytest"]["ini_options"]["filterwarnings"]
    assert filters[0] == "error"
    for entry in filters[1:]:
        action, _message, category, module = (entry.split(":") + ["", "", ""])[:4]
        assert action == "ignore", entry
        assert category and module, f"global suppression is not allowed: {entry}"
        assert not module.startswith("aidatasetkit"), f"first-party warnings must be fixed: {entry}"
    assert len(filters) <= 5


def test_repository_lint_keeps_pyflakes() -> None:
    lint = PYPROJECT["tool"]["ruff"]["lint"]
    assert {"E9", "F"} <= set(lint["select"])
    assert not lint.get("ignore")
    assert "exclude" not in PYPROJECT["tool"]["ruff"]


def test_mypy_checks_the_whole_package_with_imports_followed() -> None:
    config = PYPROJECT["tool"]["mypy"]
    assert config["files"] == ["aidatasetkit"]
    assert config.get("follow_imports", "normal") == "normal"
    assert not config.get("ignore_missing_imports", False)
    assert not config.get("ignore_errors", False)
    for override in config.get("overrides", []):
        modules = override["module"] if isinstance(override["module"], list) else [override["module"]]
        assert not any(name.startswith("aidatasetkit") for name in modules), override
        assert set(override) <= {"module", "ignore_missing_imports"}, override


def test_g11_modules_carry_no_type_debt() -> None:
    baseline = (ROOT / "scripts" / "mypy_baseline.txt").read_text(encoding="utf-8").splitlines()
    debt = [line for line in baseline if line and not line.startswith("#")]
    assert not [line for line in debt if line.startswith(G11_MODULES)]


def test_no_blanket_type_ignores_in_g11_modules() -> None:
    for prefix in G11_MODULES:
        target = ROOT / prefix
        files = [target] if target.suffix == ".py" else sorted(target.rglob("*.py"))
        for path in files:
            text = path.read_text(encoding="utf-8")
            assert "type: ignore" not in text, path
