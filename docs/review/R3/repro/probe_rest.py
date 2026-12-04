"""Remaining R3 claims. Synthetic data only."""
from __future__ import annotations

import ast
import csv
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)


def show(error: BaseException) -> None:
    print(type(error).__name__, str(error).splitlines()[0][:220])


print("\n== formulas")
from aidatasetkit.visualization.exports import export_csv, neutralize_formula_text

samples = [
    "=1+1",
    "+1+1",
    "-1",
    "@SUM(A1)",
    "\t=1",
    "\uff1d1+1",
    " =1+1",
    "'=1+1",
    '=cmd|"/c calc"!A0',
    "safe",
    -2.5,
]
for sample in samples:
    print(repr(sample), "->", repr(neutralize_formula_text(sample)))

directory = Path(tempfile.mkdtemp())
frame = pd.DataFrame({"note": ["=1+1", "safe", " =1+1"], "n": [-2.5, 3, 4]})
exported = export_csv(frame, directory / "out.csv")
print("CSV", (directory / "out.csv").read_text(encoding="utf-8"))
print("LIMITS", exported.limitations)

print("\n== terminal")
from aidatasetkit.cli.main import _terminal_safe

text = "مجموعة\u200e\x1b[31m\u202eok"
safe = _terminal_safe(text)
print("RAW_ESC", "\x1b" in safe, "RAW_BIDI", "\u202e" in safe, "ARABIC", "مجموعة" in safe, "LRM", "\u200e" in safe)
print("SAFE", safe)

print("\n== visualization import")
sys.modules.pop("matplotlib", None)
import aidatasetkit.visualization as visualization

print("MPL", "matplotlib" in sys.modules)
missing = [name for name in visualization.__all__ if not hasattr(visualization, name)]
print("ALL", len(visualization.__all__), "MISSING", missing)

print("\n== errors")
from aidatasetkit.core.exceptions import ValidationError, ValidationTypeError

print("MRO_VAL", issubclass(ValidationError, ValueError))
print("MRO_TYPE", issubclass(ValidationTypeError, (ValidationError, TypeError)))
try:
    from aidatasetkit.trends import compare_segments

    compare_segments("not-a-frame")
except Exception as error:
    show(error)
try:
    from aidatasetkit.statistics import StatisticsEngine

    print("SUM", StatisticsEngine(pd.Series([1e16, 1.0, -1e16])).sum(), "ORACLE", math.fsum([1e16, 1.0, -1e16]))
    print("NAN", StatisticsEngine(pd.Series([1.0, float("nan")])).sum())
except Exception as error:
    show(error)

print("\n== pickle resource")
from aidatasetkit.core.exceptions import FileSizeLimitError

try:
    error = FileSizeLimitError("too big", limit_name="max_source_bytes", configured_limit=10, observed_value=11)
    restored = pickle.loads(pickle.dumps(error))
    print(
        "PICKLE",
        type(restored).__name__,
        restored.limit_name,
        restored.configured_limit,
        restored.observed_value,
        restored.__cause__,
    )
except Exception as error:
    show(error)

print("\n== facade record")
from aidatasetkit.facade import RECORDED_OPERATIONS

print("RECORDED", sorted(RECORDED_OPERATIONS))

print("\n== core star")
namespace: dict = {}
exec("from aidatasetkit.core import *", namespace)
print("STAR", "ValidationError" in namespace, "KitConfig" in namespace)

print("\n== publication")
from aidatasetkit.evidence.publication import publish_run, read_current

out = Path(tempfile.mkdtemp())
published = publish_run(out, {"audit.json": '{"ok": 1}'}, created_at="2020-01-01T00:00:00Z")
print("PUBLISHED", published.run_id)
print("READ", read_current(out).run_id == published.run_id)
try:
    publish_run(out, {"audit.json\n": "{}"})
except Exception as error:
    show(error)
link_root = Path(tempfile.mkdtemp())
outside = Path(tempfile.mkdtemp())
(link_root / "runs").symlink_to(outside, target_is_directory=True)
try:
    publish_run(link_root, {"audit.json": "{}"})
    print("SYMLINK_WROTE", list(outside.iterdir()))
except Exception as error:
    show(error)
    print("OUTSIDE", list(outside.iterdir()))
current = out / "CURRENT"
current.unlink()
current.symlink_to(published.run_id)
try:
    print("SYMLINK_READ", read_current(out))
except Exception as error:
    show(error)

print("\n== offline")
from aidatasetkit.security.offline import _scan_tree, scan_package_for_forbidden_patterns

snippet = ast.parse("from pickle import loads as L\nL(b'x')\n")
print("ALIAS", _scan_tree(snippet, "probe.py"))
print("PACKAGE", scan_package_for_forbidden_patterns(Path(aidatasetkit.__file__).parent)[:5])

print("\n== context budget")
from aidatasetkit.evidence.context_builder import build_analytical_context
from aidatasetkit.evidence.context_types import ContextLimits

try:
    build_analytical_context(limits=ContextLimits(max_serialized_bytes=100))
except Exception as error:
    show(error)
try:
    ctx = build_analytical_context(limits=ContextLimits(max_serialized_bytes=1200))
    print("BUDGET_1200", type(ctx).__name__)
except Exception as error:
    show(error)
ctx = build_analytical_context(warnings=("call 09123456789",))
blob = json.dumps(ctx.to_dict() if hasattr(ctx, "to_dict") else ctx.warnings, ensure_ascii=False)
print("DIGITS_IN_WARNING", "09123456789" in blob)

print("\n== empty join")
from aidatasetkit.contracts.relationship import RelationshipContract, validate_relationship

left = pd.DataFrame({"id": [1, 2]})
empty = pd.DataFrame({"id": pd.Series(dtype="int64")})
for how in ("inner", "left", "right", "outer"):
    contract = RelationshipContract(
        left_on=("id",), right_on=("id",), cardinality="one_to_one", how=how, null_keys="drop"
    )
    report = validate_relationship(left, empty, contract)
    merged = len(pd.merge(left, empty, left_on="id", right_on="id", how=how))
    print(how, report.status, "PROJECTED", report.projected_join_rows, "MERGE", merged)

nulls = pd.DataFrame({"id": [1, None]})
contract = RelationshipContract(
    left_on=("id",), right_on=("id",), cardinality="one_to_one", how="left", null_keys="error"
)
try:
    report = validate_relationship(nulls, empty, contract)
    print("NULL_EMPTY", report.status, report.violations)
except Exception as error:
    show(error)

print("\n== snapshot")
import aidatasetkit.ingestion.loader as loader
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits

path = Path(tempfile.mkdtemp()) / "s.csv"
path.write_text("h\nok\n", encoding="utf-8")
real = pd.read_csv
seen = {}


def swapped(source, *args, **kwargs):
    path.write_text("h\n" + "Z" * 80 + "\n", encoding="utf-8")
    frame = real(source, *args, **kwargs)
    seen["parsed"] = frame.to_dict("records")
    return frame


loader.pd.read_csv = swapped
try:
    try:
        loaded = load_table(path, limits=IngestionLimits(max_source_bytes=1000, max_field_length=10))
        print("SNAPSHOT", "RETURNED", loaded.frame.to_dict("records"))
    except Exception as error:
        show(error)
finally:
    loader.pd.read_csv = real
print("PARSED", seen.get("parsed"))

print("\n== cli")
cli_dir = Path(tempfile.mkdtemp())
source = cli_dir / "in.csv"
source.write_text("id,note\n1,=1+1\n2,ok\n", encoding="utf-8")
recipe = cli_dir / "r.json"
recipe.write_text(
    json.dumps({"operations": [{"operation_id": "drop_columns", "parameters": {"columns": ["note"]}}]}),
    encoding="utf-8",
)
output = cli_dir / "out.csv"
lineage = cli_dir / "out.lineage.json"
env = os.environ.copy()
env["PYTHONPATH"] = str(Path(aidatasetkit.__file__).resolve().parents[1])
command = [
    sys.executable,
    "-P",
    "-m",
    "aidatasetkit.cli",
    "transform",
    str(source),
    "--recipe",
    str(recipe),
    "--output",
    str(output),
]
completed = subprocess.run(command, cwd=Path.home(), env=env, capture_output=True, text=True)
print("CLI_RC", completed.returncode)
print("CLI_OUT", output.read_text(encoding="utf-8") if output.exists() else None)
print("CLI_LINEAGE", lineage.exists(), lineage.read_text(encoding="utf-8")[:180] if lineage.exists() else None)
print("CLI_ERR", completed.stderr[-300:])
bad = cli_dir / "bad.json"
bad.write_text("{", encoding="utf-8")
bad_out = cli_dir / "bad.csv"
completed = subprocess.run(
    [sys.executable, "-P", "-m", "aidatasetkit.cli", "transform", str(source), "--recipe", str(bad), "--output", str(bad_out)],
    cwd=Path.home(),
    env=env,
    capture_output=True,
    text=True,
)
print("BAD_RC", completed.returncode, "PARTIAL", bad_out.exists(), completed.stderr.splitlines()[-1][:180] if completed.stderr else "")

print("\n== governance")
register = Path("/home/mohammed/AIDatasetKit-r8review/docs/cto/OPEN_FINDINGS_REGISTER.csv")
rows = list(csv.DictReader(register.open()))
from collections import Counter

print("ROWS", len(rows))
print(Counter(row.get("status", "") for row in rows))
print(
    "NOT_CLOSED",
    [(row["finding_id"], row["severity"], row["status"]) for row in rows if row["status"] not in {"FIXED", "DUPLICATE"}],
)
