"""Run a frozen CTO-036 probe against this worktree's aidatasetkit.

The frozen probes start with ``sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")``.
Importing ``aidatasetkit`` from the worktree first pins the package in
``sys.modules``, so every later import inside the probe resolves to the
worktree. The probe file itself is executed unchanged (runpy).

Usage: python run_probe.py <worktree> <probe.py>
"""
import runpy
import sys

worktree, probe = sys.argv[1], sys.argv[2]
sys.path.insert(0, worktree)
import aidatasetkit  # noqa: E402

print(f"# aidatasetkit loaded from: {aidatasetkit.__file__}")
sys.argv = [probe]
runpy.run_path(probe, run_name="__main__")
