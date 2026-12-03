"""Run a frozen audit probe against this worktree.

Some numeric_other probes do ``sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")``,
which would import the frozen review checkout instead of the code under test. This
runner keeps PYTHONPATH (the worktree) authoritative by ignoring inserts of other
AIDatasetKit checkouts, then executes the probe unchanged with runpy.

Usage: python run_probe.py <worktree> <probe.py>
"""
import runpy
import sys

WORKTREE, PROBE = sys.argv[1], sys.argv[2]


class _GuardedPath(list):
    def insert(self, index, value):  # noqa: D401
        if "AIDatasetKit" in str(value) and str(value).rstrip("/") != WORKTREE.rstrip("/"):
            return
        super().insert(index, value)


sys.path = _GuardedPath(sys.path)
sys.argv = [PROBE]
runpy.run_path(PROBE, run_name="__main__")
import aidatasetkit  # noqa: E402

print("# aidatasetkit imported from:", aidatasetkit.__file__, file=sys.stderr)
