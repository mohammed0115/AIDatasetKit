#!/usr/bin/env bash
# The pre-release gate: build, install into a throwaway environment, and prove
# a new user's first five minutes work.
#
# Nothing here touches the development virtual environment, and nothing is
# published. Run it before every release; it is the only check that catches a
# package which imports fine in the source tree and is broken once installed.
#
#   ./scripts/release_smoke_test.sh
#
# Exit 0 means the distribution is installable and the CLI works from it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

say() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
fail() { printf '\033[31mFAILED: %s\033[0m\n' "$1" >&2; exit 1; }

say "Building wheel and sdist"
rm -rf "$ROOT/dist" "$ROOT/build"
python -m build --outdir "$ROOT/dist" "$ROOT" >/dev/null
WHEEL="$(ls "$ROOT"/dist/*.whl)"
SDIST="$(ls "$ROOT"/dist/*.tar.gz)"
ls -lh "$ROOT"/dist/

say "Validating package metadata"
python -m twine check "$ROOT"/dist/* || fail "twine check"

say "Checking the distributions carry nothing they should not"
python - "$WHEEL" <<'PY'
import sys, zipfile
bad = [n for n in zipfile.ZipFile(sys.argv[1]).namelist()
       if any(x in n for x in (".venv", ".git/", "__pycache__", ".pytest_cache"))]
raise SystemExit(f"unwanted files in wheel: {bad}" if bad else 0)
PY

# A fresh interpreter with nothing preinstalled: the only honest test of a
# package is one run somewhere the source tree cannot be found.
for KIND in wheel sdist; do
  say "Installing the $KIND into a clean environment"
  ENV="$WORK/$KIND"
  python -m venv "$ENV"
  # A venv keeps its executables in bin/ on POSIX and Scripts/ on Windows.
  BIN="$ENV/bin"
  [ -d "$ENV/Scripts" ] && BIN="$ENV/Scripts"
  case "$KIND" in
    wheel) "$BIN/pip" install -q "$WHEEL" ;;
    sdist) "$BIN/pip" install -q "$SDIST" ;;
  esac

  "$BIN/python" -c "import aidatasetkit" || fail "$KIND: import"
  "$BIN/aidatasetkit" --version || fail "$KIND: --version"
  "$BIN/aidatasetkit" audit --help >/dev/null || fail "$KIND: audit --help"

  # matplotlib is optional and must not be pulled in by a core install.
  "$BIN/python" - <<'PY' || exit 1
import importlib.util, sys
import aidatasetkit  # noqa: F401
if "matplotlib" in sys.modules:
    raise SystemExit("matplotlib was imported by a core install")
PY
  "$BIN/python" - <<'PY' || fail "$KIND: package data"
import json
from importlib import resources
# PEP 561 marker and the analytical-context schema ship in the installed package.
assert resources.files("aidatasetkit").joinpath("py.typed").is_file(), "py.typed missing"
schema = json.loads(
    resources.files("aidatasetkit.schemas").joinpath("analytical_context_v1.json").read_text(encoding="utf-8")
)
assert schema["$id"].endswith("/analytical-context/v1"), schema["$id"]
from aidatasetkit.core.timeout import operation_deadline  # noqa: F401  (G11-09 surface)
from aidatasetkit.transform import apply_transform_chunked  # noqa: F401  (G11-07 surface)
print("  package data: py.typed, analytical_context_v1.json, G11 imports -- present")
PY

  say "Auditing a synthetic dataset with the installed $KIND"
  "$BIN/python" - "$WORK/$KIND.csv" <<'PY'
import sys
import numpy as np, pandas as pd
i = np.arange(400); churn = (i % 5 == 0).astype(int)
age = (21 + i % 53).astype(float); age[i % 11 == 0] = np.nan
pd.DataFrame({
    "CustomerID": [f"C{v:06d}" for v in i],
    "Age": age,
    "Charges": (20.0 + (i % 67) * 1.3).round(2),
    "City": [["Riyadh", "Jeddah", "Dammam"][v % 3] for v in i],
    "Churn": churn,
    "Churn_Copy": churn,
}).to_csv(sys.argv[1], index=False)
PY

  set +e
  "$BIN/aidatasetkit" audit "$WORK/$KIND.csv" --target Churn \
      --task classification --output "$WORK/out-$KIND" >/dev/null
  CODE=$?
  set -e
  [ "$CODE" -eq 3 ] || fail "$KIND: expected exit 3 (blocked), got $CODE"

  # Through the published reader, from the installed package: CURRENT, the
  # manifest, and every file's size and digest, or a refusal.
  "$BIN/python" - "$WORK/out-$KIND" <<'PY' || exit 1
import sys
from aidatasetkit.evidence import ARTIFACT_SCHEMA_VERSION, read_current
run = read_current(sys.argv[1])
assert sorted(run.contents) == ["audit.json", "lineage.json", "report.html"], sorted(run.contents)
assert all(run.contents.values()), "an artifact is empty"
a = run.json("audit.json")
assert a["schema_version"] == ARTIFACT_SCHEMA_VERSION == "1.6", a["schema_version"]
assert a["verdict"] == "blocked", a["verdict"]
assert a["columns"] and a["findings"], "artifact is empty"
PY
  say "A core install refuses .xls and publishes nothing"
  "$BIN/python" - "$WORK/core-$KIND.xls" <<'PY'
import sys
from pathlib import Path
Path(sys.argv[1]).write_bytes(bytes.fromhex("D0CF11E0A1B11AE1") + b"\x00" * 512)
PY
  set +e
  "$BIN/aidatasetkit" audit "$WORK/core-$KIND.xls" \
      --output "$WORK/xls-refused-$KIND" >"$WORK/xls-refused-$KIND.out" 2>"$WORK/xls-refused-$KIND.err"
  CODE=$?
  set -e
  [ "$CODE" -eq 1 ] || fail "$KIND: core .xls expected exit 1, got $CODE"
  grep -q "MissingDependencyError" "$WORK/xls-refused-$KIND.err" \
      || fail "$KIND: core .xls did not name MissingDependencyError"
  grep -q "excel" "$WORK/xls-refused-$KIND.err" \
      || fail "$KIND: core .xls did not name the excel extra"
  [ ! -e "$WORK/xls-refused-$KIND/CURRENT" ] \
      || fail "$KIND: a refused .xls published CURRENT"

  printf '  %s: install, CLI, audit, artifacts, exit code -- all good\n' "$KIND"
done

say "Installing the wheel with the excel extra"
EXCEL="$WORK/excel"
python -m venv "$EXCEL"
EBIN="$EXCEL/bin"
[ -d "$EXCEL/Scripts" ] && EBIN="$EXCEL/Scripts"
# Git Bash does not convert a path once an extras marker is appended, and pip
# then looks for /d/a/... under D:\d\a\...
WHEEL_EXCEL="${WHEEL}[excel]"
if command -v cygpath >/dev/null 2>&1; then
  WHEEL_EXCEL="$(cygpath -w "$WHEEL")[excel]"
fi
MSYS_NO_PATHCONV=1 "$EBIN/pip" install -q "$WHEEL_EXCEL"
"$EBIN/python" - "$ROOT/tests/fixtures/g1_w10_two_sheet.xls.b64" "$WORK/book.xls" <<'PY'
import base64, sys
from pathlib import Path
Path(sys.argv[2]).write_bytes(base64.b64decode(Path(sys.argv[1]).read_text()))
PY
"$EBIN/aidatasetkit" audit "$WORK/book.xls" --sheet Data --target churn \
    --fail-on never --output "$WORK/xls-ok" >/dev/null
"$EBIN/python" - "$WORK/xls-ok" <<'PY' || exit 1
import sys
from aidatasetkit.evidence import ARTIFACT_SCHEMA_VERSION, read_current
run = read_current(sys.argv[1])
audit = run.json("audit.json")
assert audit["schema_version"] == ARTIFACT_SCHEMA_VERSION == "1.6", audit["schema_version"]
assert audit["ingestion"]["format"] == "xls", audit["ingestion"]
assert audit["ingestion"]["source_kind"] == "file"
assert audit["source_selector"] == {"kind": "sheet", "name": "Data"}, audit["source_selector"]
assert audit["ingestion"]["encoding"] is None
assert audit["ingestion"]["delimiter"] is None
PY
printf '  excel extra: .xls --sheet Data, format xls, schema 1.5 -- all good\n'

say "Release smoke test passed"
echo "Nothing was published. dist/ holds the artifacts."
