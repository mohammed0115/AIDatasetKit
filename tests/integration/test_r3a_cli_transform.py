"""R3-A: the ``aidatasetkit transform`` command works, and fails cleanly.

ARCH-001 -- every recipe used to exit 1 with "TransformPipeline.run requires a
DataFrame", because the command passed the ``LoadedTable`` instead of its frame.
ARCH-002 (CLI part) -- library errors become one ``error:`` line and exit 1,
never a traceback. SEC-010 (CLI part) -- the output CSV neutralises formula text.

Oracles are independent of the implementation: the expected rows are counted by
hand from the literal input below and read back with the standard-library
``csv`` module; the lineage is read with ``json``.
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from aidatasetkit.cli import EXIT_CODES, main

#: id, amount, note. Rows with amount > 0: ids 2 and 4 (hand count).
INPUT = (
    "id,amount,note\n"
    "1,-5,ok\n"
    '2,10,"=HYPERLINK(""http://x.invalid"",""c"")"\n'
    "3,-2,plain\n"
    "4,7,@SUM(1+1)\n"
    "5,-1,-3+4\n"
)


#: Cell values from INPUT that must never appear in an error line (privacy).
CELL_VALUES = ("HYPERLINK", "x.invalid", "SUM(1+1)", "plain", "-3+4")


def assert_no_cell_values(text: str) -> None:
    for value in CELL_VALUES:
        assert value not in text, f"cell value {value!r} leaked: {text!r}"


def assert_no_output(directory: Path) -> None:
    """Nothing but the inputs: no output, no lineage, no staged .partial file."""
    leftovers = sorted(
        p.name for p in directory.rglob("*") if p.is_file() and p.name not in {"in.csv", "r.json"}
    )
    assert leftovers == [], leftovers


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "aidatasetkit.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
    )


def write_recipe(path: Path, operations: list[dict]) -> Path:
    path.write_text(json.dumps({"operations": operations}), encoding="utf-8")
    return path


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


@pytest.fixture()
def table(tmp_path: Path) -> Path:
    path = tmp_path / "in.csv"
    path.write_text(INPUT, encoding="utf-8")
    return path


def test_arch001_transform_subprocess_rc0_with_lineage(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(
        tmp_path / "r.json",
        [
            {"operation_id": "drop_columns", "parameters": {"columns": ["note"]}},
            {"operation_id": "rename_columns", "parameters": {"mapping": {"amount": "value"}}},
        ],
    )
    out = tmp_path / "out" / "o.csv"
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(out))
    assert proc.returncode == EXIT_CODES["ok"] == 0, proc.stderr
    assert "Traceback" not in proc.stderr
    rows = read_csv(out)
    assert rows == [
        ["id", "value"],
        ["1", "-5"],
        ["2", "10"],
        ["3", "-2"],
        ["4", "7"],
        ["5", "-1"],
    ]
    lineage_path = out.with_suffix(".lineage.json")
    assert lineage_path.is_file()
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    assert lineage["step_count"] == 2
    assert [step["operation_id"] for step in lineage["steps"]] == [
        "drop_columns",
        "rename_columns",
    ]
    assert [step["status"] for step in lineage["steps"]] == ["ok", "ok"]
    assert lineage["steps"][0]["input_row_counts"] == {"primary": 5}
    assert lineage["output_row_count"] == 5
    assert lineage["output_column_count"] == 2
    assert lineage["final_fingerprint"]
    assert str(out) in proc.stdout and str(lineage_path) in proc.stdout


def test_arch001_transform_main_filter_and_lineage_out(tmp_path: Path, table: Path, capsys) -> None:
    recipe = write_recipe(
        tmp_path / "r.json",
        [
            {
                "operation_id": "filter_rows",
                "parameters": {"predicates": [{"column": "amount", "op": "gt", "value": 0}]},
            }
        ],
    )
    out = tmp_path / "o.csv"
    lineage_out = tmp_path / "lin" / "l.json"
    rc = main(
        [
            "transform",
            str(table),
            "--recipe",
            str(recipe),
            "--output",
            str(out),
            "--lineage-out",
            str(lineage_out),
        ]
    )
    assert rc == 0, capsys.readouterr().err
    rows = read_csv(out)
    assert [row[0] for row in rows[1:]] == ["2", "4"]  # hand count: amount > 0
    lineage = json.loads(lineage_out.read_text(encoding="utf-8"))
    step = lineage["steps"][0]
    assert step["operation_id"] == "filter_rows"
    assert step["input_row_counts"] == {"primary": 5}
    assert step["output_row_count"] == 2


def test_sec010_cli_output_neutralises_formula_text(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(
        tmp_path / "r.json",
        [{"operation_id": "rename_columns", "parameters": {"mapping": {"id": "=id"}}}],
    )
    out = tmp_path / "o.csv"
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(out))
    assert proc.returncode == 0, proc.stderr
    rows = read_csv(out)
    assert rows[0] == ["'=id", "amount", "note"]
    notes = [row[2] for row in rows[1:]]
    assert notes == [
        "ok",
        "'=HYPERLINK(\"http://x.invalid\",\"c\")",
        "plain",
        "'@SUM(1+1)",
        "'-3+4",
    ]
    # Numbers are untouched: the negative amounts are still plain numbers.
    assert [row[1] for row in rows[1:]] == ["-5", "10", "-2", "7", "-1"]
    lineage = json.loads(out.with_suffix(".lineage.json").read_text(encoding="utf-8"))
    assert len(lineage["output_text_policy"]) == 1
    assert "4 text cell(s)" in lineage["output_text_policy"][0]


def test_sec010_cli_opt_out_writes_verbatim(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(
        tmp_path / "r.json",
        [{"operation_id": "drop_columns", "parameters": {"columns": ["amount"]}}],
    )
    out = tmp_path / "o.csv"
    rc = main(
        [
            "transform",
            str(table),
            "--recipe",
            str(recipe),
            "--output",
            str(out),
            "--no-formula-neutralization",
        ]
    )
    assert rc == 0
    rows = read_csv(out)
    assert rows[2][1] == '=HYPERLINK("http://x.invalid","c")'
    lineage = json.loads(out.with_suffix(".lineage.json").read_text(encoding="utf-8"))
    assert "disabled" in lineage["output_text_policy"][0]


@pytest.mark.parametrize(
    ("recipe_text", "expected"),
    [
        ("{not json", "ConfigurationError: transform recipe r.json is not valid JSON"),
        ('{"ops": []}', "ConfigurationError: transform recipe must be an object"),
        ('{"operations": [{"operation_id": "nope", "parameters": {}}]}', "ConfigurationError: Unknown transform operation"),
        (
            '{"operations": [{"operation_id": "drop_columns", "parameters": {"columns": ["zz"]}}]}',
            "ValidationError: drop_columns references missing column",
        ),
        (
            '{"operations": [{"operation_id": "filter_rows", "parameters": {"predicates": [{"column": "amount", "op": "bogus", "value": 0}]}}]}',
            "ValidationError:",
        ),
        (
            '{"operations": [{"operation_id": "cast_columns", "parameters": {"casts": [{"column": "note", "to": "integer"}], "on_error": "raise"}}]}',
            "ValidationError: cast_columns could not convert",
        ),
        (
            '{"operations": [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}, {"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}]}',
            "ValidationError: drop_columns references missing column",
        ),
    ],
)
def test_arch002_cli_maps_library_errors_to_one_line(
    tmp_path: Path, table: Path, recipe_text: str, expected: str
) -> None:
    recipe = tmp_path / "r.json"
    recipe.write_text(recipe_text, encoding="utf-8")
    out = tmp_path / "o.csv"
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(out))
    assert proc.returncode == EXIT_CODES["usage"] == 1
    assert "Traceback" not in proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, proc.stderr
    assert lines[0].startswith("error: ")
    assert expected in lines[0]
    assert_no_cell_values(proc.stderr + proc.stdout)
    assert not out.exists()
    assert_no_output(tmp_path)


def test_cto039_resource_limit_refusal_rc1_no_output(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    out = tmp_path / "o.csv"
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(out), "--max-rows", "2")
    assert proc.returncode == EXIT_CODES["usage"] == 1
    assert "Traceback" not in proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith("error: RowLimitError:")
    assert_no_cell_values(proc.stderr)
    assert_no_output(tmp_path)


def test_cto039_previous_output_survives_a_failed_run(tmp_path: Path, table: Path) -> None:
    """A failed run leaves an earlier good pair exactly as it was."""
    good = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    out = tmp_path / "o.csv"
    assert run_cli("transform", str(table), "--recipe", str(good), "--output", str(out)).returncode == 0
    before = (out.read_bytes(), out.with_suffix(".lineage.json").read_bytes())
    write_recipe(good, [{"operation_id": "drop_columns", "parameters": {"columns": ["zz"]}}])
    proc = run_cli("transform", str(table), "--recipe", str(good), "--output", str(out))
    assert proc.returncode == 1
    assert (out.read_bytes(), out.with_suffix(".lineage.json").read_bytes()) == before
    assert not [p for p in tmp_path.iterdir() if ".partial" in p.name]


def test_arch002_cli_recipe_not_utf8(tmp_path: Path, table: Path) -> None:
    recipe = tmp_path / "r.json"
    recipe.write_bytes(b'{"operations": "\xff\xfe"}')
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(tmp_path / "o.csv"))
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "ConfigurationError: transform recipe r.json is not UTF-8" in proc.stderr


def test_arch002_cli_missing_input_names_the_path(tmp_path: Path) -> None:
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["a"]}}])
    missing = tmp_path / "absent.csv"
    proc = run_cli("transform", str(missing), "--recipe", str(recipe), "--output", str(tmp_path / "o.csv"))
    assert proc.returncode == 1
    assert proc.stderr.strip() == f"error: File not found: {missing}"


def test_cli_transform_refuses_to_overwrite_its_input(tmp_path: Path, table: Path) -> None:
    before = table.read_bytes()
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(table))
    assert proc.returncode == 1
    assert "refusing to overwrite" in proc.stderr
    assert table.read_bytes() == before


def test_arch002_cli_os_error_is_one_line(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    proc = run_cli("transform", str(table), "--recipe", str(recipe), "--output", str(blocker / "sub" / "o.csv"))
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith("error: ")
    assert "InternalError" not in lines[0]


def test_arch002_cli_unexpected_error_has_no_traceback(tmp_path: Path, table: Path) -> None:
    """An unexpected builtin error is reported as InternalError, without its text."""
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    code = (
        "import sys\n"
        "import aidatasetkit.cli\n"
        "m = sys.modules['aidatasetkit.cli.main']\n"
        "def boom(args):\n"
        "    raise RuntimeError('secret-internal-detail')\n"
        "m._transform = boom\n"
        "raise SystemExit(m.main(sys.argv[1:]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, "transform", str(table), "--recipe", str(recipe), "--output", str(tmp_path / "o.csv")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "secret-internal-detail" not in proc.stderr
    assert proc.stderr.strip().startswith("error: InternalError:")
    assert "(cause: RuntimeError)" in proc.stderr  # the type is kept, the text is not
    assert "--debug" in proc.stderr
    # With --debug the underlying cause is available in full.
    debug = subprocess.run(
        [sys.executable, "-c", code, "transform", str(table), "--recipe", str(recipe), "--output", str(tmp_path / "o.csv"), "--debug"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert debug.returncode != 0
    assert "RuntimeError: secret-internal-detail" in debug.stderr
    assert "InternalError" in debug.stderr


def test_cli_transform_stdout_is_terminal_safe(tmp_path: Path, table: Path) -> None:
    recipe = write_recipe(tmp_path / "r.json", [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}])
    out = tmp_path / "o\x1b[31m.csv"
    try:
        out.touch()
        out.unlink()
    except OSError:
        pytest.skip("file system does not accept an ESC in a file name")
    buffer = io.StringIO()
    old = sys.stdout
    sys.stdout = buffer
    try:
        rc = main(["transform", str(table), "--recipe", str(recipe), "--output", str(out)])
    finally:
        sys.stdout = old
    assert rc == 0
    assert "\x1b" not in buffer.getvalue()
    assert "\\x1b[31m" in buffer.getvalue()


def test_arch002_os_error_names_its_type_not_internal(tmp_path: Path) -> None:
    """An operating-system error is reported as itself, not as InternalError."""
    code = (
        "import sys\n"
        "import aidatasetkit.cli\n"
        "m = sys.modules['aidatasetkit.cli.main']\n"
        "def denied(args):\n"
        "    raise PermissionError(13, 'Permission denied', 'locked.csv')\n"
        "m._audit = denied\n"
        "raise SystemExit(m.main(sys.argv[1:]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, "audit", str(tmp_path / "t.csv")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert proc.stderr.strip() == "error: PermissionError: Permission denied: locked.csv"
