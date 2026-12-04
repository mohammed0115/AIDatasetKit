#!/usr/bin/env bash
# R7: re-run a frozen audit probe whose paths depend on its own location
# (parents[5] == repo root, sibling files). Builds a mirror tree in $MIRROR where
# docs/audit is a *copy* (the frozen folder is never written) and every other
# top-level entry is a symlink to this checkout. usage: run_in_mirror.sh PY group/probe.py
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../../../.." && pwd)"
MIRROR="${MIRROR:-${TMPDIR:-/tmp}/aidk-r7-mirror}"
PY="$1"; PROBE="$2"
if [ ! -d "$MIRROR/docs/audit" ]; then
  mkdir -p "$MIRROR/docs"
  for e in "$REPO"/* "$REPO"/.[!.]*; do b=$(basename "$e"); [ "$b" = docs ] || [ "$b" = .git ] || ln -sfn "$e" "$MIRROR/$b"; done
  for e in "$REPO"/docs/*; do b=$(basename "$e"); [ "$b" = audit ] || ln -sfn "$e" "$MIRROR/docs/$b"; done
  cp -r "$REPO/docs/audit" "$MIRROR/docs/audit"
fi
cd "$MIRROR/docs/audit/independent/evidence/$(dirname "$PROBE")"
PYTHONPATH="$REPO" MPLBACKEND=Agg exec "$PY" -B "$(basename "$PROBE")"
