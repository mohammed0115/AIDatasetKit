#!/bin/bash
# usage: run.sh <script.py> [args...]  -> runs under ulimit -v 2GB, 120s timeout, output to <script>.out
S="$1"; shift
PY=/tmp/claude-1000/-home-mohammed/2afbfb06-2bac-429a-9e35-75c1538be02d/scratchpad/review-venv/bin/python
D=/home/mohammed/AIDatasetKit-review/docs/audit/independent/evidence/security
( ulimit -v 2000000; cd $D; PYTHONPATH=/home/mohammed/AIDatasetKit-review timeout 120 $PY -I -c "import sys; sys.path.insert(0,'/home/mohammed/AIDatasetKit-review'); sys.argv=['$S']+sys.argv[1:]; exec(compile(open('$D/$S').read(),'$S','exec'))" "$@" ) > "$D/${S%.py}.out" 2>&1
echo "exit=$?" >> "$D/${S%.py}.out"
cat "$D/${S%.py}.out"
