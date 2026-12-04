"""R3-A: SEC-009 (terminal-safe CLI output) and P13-F03 (visualization API).

SEC-009 oracle: the raw bytes ESC (0x1b), BEL (0x07), CSI (0x9b) and the bidi
override U+202E are counted directly in what the real CLI process printed.
P13-F03 oracle: the documented names listed literally below, compared by
identity against their home modules.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

import aidatasetkit.cli  # noqa: F401  (binds the submodule in sys.modules)

cli_module = sys.modules["aidatasetkit.cli.main"]

EVIL_NAME = "\x1b]0;PWNED-TITLE\x07\x1b[31mred‮\x9bX\nforged"
RAW_CONTROLS = ("\x1b", "\x07", "\x9b", "‮")


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "aidatasetkit.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("plain", "plain"),
        ("\x1b[31mred", "\\x1b[31mred"),
        ("a\x07b", "a\\x07b"),
        ("a\nb\rc\td", "a\\x0ab\\x0dc\\x09d"),
        ("\x9b1m", "\\x9b1m"),
        ("x\x7fy", "x\\x7fy"),
        ("‮evil", "\\u202eevil"),
        ("⁦iso⁩", "\\u2066iso\\u2069"),
        ("الخرطوم ‏", "الخرطوم ‏"),  # RTL text and RLM are left alone
    ],
)
def test_sec009_terminal_safe(raw: str, safe: str) -> None:
    assert cli_module._terminal_safe(raw) == safe


def test_sec009_audit_summary_has_no_raw_controls(tmp_path: Path) -> None:
    source = tmp_path / "evil.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([EVIL_NAME, "b", "x", "y"])
        for i in range(50):
            writer.writerow(["c", f"v{i}", i, i % 2])
    proc = run_cli("audit", str(source), "--target", "y", "--output", str(tmp_path / "out"), "--fail-on", "never")
    assert proc.returncode == 0, proc.stderr
    for control in RAW_CONTROLS:
        assert control not in proc.stdout, repr(control)
        assert control not in proc.stderr, repr(control)
    # The column name is still shown, visibly escaped, on one line.
    assert "\\x1b]0;PWNED-TITLE\\x07\\x1b[31mred\\u202e\\x9bX\\x0aforged" in proc.stdout
    assert not any(line.startswith("forged") for line in proc.stdout.splitlines())


def test_sec009_error_line_is_terminal_safe(tmp_path: Path) -> None:
    source = tmp_path / "t.csv"
    source.write_text("a,y\n1,0\n2,1\n", encoding="utf-8")
    proc = run_cli("audit", str(source), "--target", "no\x1b[2Jpe", "--output", str(tmp_path / "out"))
    assert proc.returncode == 1
    assert "\x1b" not in proc.stderr
    assert "\\x1b[2J" in proc.stderr


def test_sec009_usage_error_is_terminal_safe() -> None:
    proc = run_cli("audit", "x.csv", "--fail-on", "bad\x1b[5m")
    assert proc.returncode == 1
    assert "\x1b" not in proc.stderr


DOCUMENTED = {
    "aidatasetkit.visualization.dashboard": [
        "DASHBOARD_SCHEMA_VERSION",
        "LABEL_POLICIES",
        "Dashboard",
        "DashboardLimits",
        "DashboardPanel",
        "build_dashboard",
        "export_dashboard_json",
        "panel_from_comparison",
        "panel_from_financial",
        "panel_from_frequencies",
        "panel_from_temporal",
    ],
    "aidatasetkit.visualization.exports": [
        "ExportResult",
        "export_csv",
        "export_excel",
        "export_pdf_report",
        "write_markdown_report",
    ],
}


def test_p13f03_documented_names_are_reexported() -> None:
    import importlib

    package = importlib.import_module("aidatasetkit.visualization")
    for module_name, names in DOCUMENTED.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert name in package.__all__, name
            assert getattr(package, name) is getattr(module, name), name


def test_p13f03_every_all_name_resolves_and_star_import_works() -> None:
    import aidatasetkit.visualization as package

    assert len(package.__all__) == len(set(package.__all__))
    for name in package.__all__:
        assert hasattr(package, name), name
    namespace: dict[str, object] = {}
    exec("from aidatasetkit.visualization import *", namespace)  # noqa: S102
    assert set(package.__all__) <= set(namespace)


def test_p13f03_import_still_loads_no_plotting_library() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, aidatasetkit.visualization; "
            "print(any(m == 'matplotlib' or m.startswith('matplotlib.') for m in sys.modules))",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"
