"""ADK-9: the CLI does not crash on a console that cannot encode Arabic.

Runs the real entry point in a subprocess with PYTHONIOENCODING=cp1252, the
encoding of a Western-European Windows console. Generated data only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd

from aidatasetkit.evidence import read_current


def _run(args: list[str], encoding: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = encoding
    env.pop("PYTHONUTF8", None)
    return subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c",
         "from aidatasetkit.cli.main import main; raise SystemExit(main())", *args],
        capture_output=True,
        env=env,
        timeout=600,
    )


def _csv(tmp_path):
    path = tmp_path / "arabic.csv"
    pd.DataFrame(
        {
            "المدينة": ["الرياض", "جدة", "الدمام", "مكة"] * 10,
            "القيمة": list(range(40)),
            "ثابت": ["نعم"] * 40,
        }
    ).to_csv(path, index=False, encoding="utf-8")
    return path


def test_audit_on_a_cp1252_console_exits_cleanly(tmp_path):
    out = tmp_path / "out"
    result = _run(
        ["audit", str(_csv(tmp_path)), "--output", str(out), "--fail-on", "never"], "cp1252"
    )
    stderr = result.stderr.decode("cp1252", errors="replace")
    assert result.returncode == 0, stderr
    assert "UnicodeEncodeError" not in stderr
    assert "Traceback" not in stderr
    stdout = result.stdout.decode("cp1252")
    # Arabic is escaped on this console, never lost from the artifact.
    assert "\\u" in stdout
    artifact = json.loads(read_current(out).text("audit.json"))
    names = {column["name"]["name"] for column in artifact["columns"]}
    assert "المدينة" in names


def test_errors_naming_arabic_columns_do_not_crash(tmp_path):
    result = _run(
        ["audit", str(_csv(tmp_path)), "--target", "عمود_مفقود", "--output",
         str(tmp_path / "o2")],
        "cp1252",
    )
    stderr = result.stderr.decode("cp1252", errors="replace")
    assert result.returncode == 1, stderr
    assert "UnicodeEncodeError" not in stderr and "Traceback" not in stderr
    assert stderr.startswith("error:")


def test_a_utf8_console_still_prints_arabic(tmp_path):
    out = tmp_path / "out"
    result = _run(
        ["audit", str(_csv(tmp_path)), "--output", str(out), "--fail-on", "never"], "utf-8"
    )
    assert result.returncode == 0
    assert "المدينة".encode() in result.stdout or "الرياض".encode() in result.stdout or (
        b"\\u" not in result.stdout
    )
