#!/usr/bin/env bash
# CTO-037 §25: reproduce the G0-0 acceptance check ("WIP diff hash reproduced byte for byte")
# from git objects only, with no access to the owner's original Windows working tree.
#
# Recorded in docs/evidence/G0_PRE_EXECUTION_REPORT.md (2026-09-27):
#   PRE_HEAD           = 59bb28639b01982e3a1fa882317e1054acb14bea
#   GIT_DIFF_STAT      = 8 files changed, 216 insertions(+), 7 deletions(-)
#   sha256(git diff)   = e190292e71831a196fcd5bdba974a1766be2fde6b3250c4cd793c285bfe41461
#
# Method:
# 1. The WIP was committed verbatim as 0afd53f, on top of 3700cad.
# 2. One WIP file was touched between 59bb286 and 3700cad, so 0afd53f's tree is not the WIP tree.
# 3. Apply the 3700cad..0afd53f patch to the 59bb286 index in a throwaway index file.
# 4. Diff 59bb286 against that tree with the abbreviation git used at the time (core.abbrev=7).
set -euo pipefail
EXPECTED=e190292e71831a196fcd5bdba974a1766be2fde6b3250c4cd793c285bfe41461
TMP_INDEX=$(mktemp "${HOME}/.cache/g0-0-index.XXXXXX")
trap 'rm -f "$TMP_INDEX"' EXIT
export GIT_INDEX_FILE="$TMP_INDEX"
git read-tree 59bb28639b01982e3a1fa882317e1054acb14bea
git diff --binary 3700cad 0afd53f | git apply --cached
TREE=$(git write-tree)
unset GIT_INDEX_FILE
STAT=$(git diff --stat 59bb286 "$TREE" | tail -1)
ACTUAL=$(git -c core.abbrev=7 diff --no-color --no-ext-diff 59bb286 "$TREE" | sha256sum | cut -d' ' -f1)
echo "wip_tree      = $TREE"
echo "diff_stat     = $STAT"
echo "sha256_actual = $ACTUAL"
echo "sha256_record = $EXPECTED"
[ "$ACTUAL" = "$EXPECTED" ] && echo "RESULT = MATCH" || { echo "RESULT = MISMATCH"; exit 1; }
