"""ADK-10: the suite runs with the documented command, with stable test IDs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="python -P needs 3.11")
def test_plain_pytest_imports_the_test_helpers_without_pythonpath():
    """``-P`` keeps the working directory off sys.path, as the ``pytest`` script does."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-c",
            "import sys, pytest; sys.exit(pytest.main(['--collect-only', '-q', "
            "'-p', 'no:cacheprovider', 'tests/integration/test_audit_end_to_end.py']))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "ModuleNotFoundError" not in result.stdout + result.stderr


def test_pyproject_declares_the_repository_root_on_the_test_path():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'pythonpath = ["."]' in text


def test_collected_ids_hold_no_memory_addresses(request):
    ids = [item.nodeid for item in request.session.items]
    assert ids
    assert not [nodeid for nodeid in ids if " at 0x" in nodeid]
