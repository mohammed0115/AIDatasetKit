"""R4-C ARCH-010: check_multicollinearity before (a156ea4) vs after the split.

Usage: python arch010_vif_equivalence.py <path to a156ea4 profiling/checks.py>
Loads the old module from that file and compares every finding (column,
r_squared, vif, rows_used) on synthetic frames. Prints IDENTICAL or the diff.
"""
import importlib.util
import sys

import numpy as np
import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.profiling import DataProfiler, checks
from aidatasetkit.profiling.context import QualityContext

spec = importlib.util.spec_from_file_location("checks_old", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

rng = np.random.default_rng(20261204)
total = 0
for trial in range(40):
    n = 30 + 11 * trial
    a, b = rng.normal(size=n), rng.normal(size=n)
    frame = pd.DataFrame({
        "a": a, "b": b,
        "c": a + b + rng.normal(scale=10.0 ** -(trial % 7), size=n),
        "d": 3 * a - 2 * b if trial % 2 else rng.normal(size=n),
        "e": rng.integers(0, 5, size=n),
        "f": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
        "g": rng.random(n) < 0.5,
    })
    config = KitConfig(multicollinearity_vif_threshold=1.5 + (trial % 10))
    ctx = QualityContext(profile=DataProfiler(config).profile(frame), config=config)
    new_i = [(i.column, i.details, i.message, i.recommendation) for i in checks.check_multicollinearity(frame, ctx)]
    old_i = [(i.column, i.details, i.message, i.recommendation) for i in old.check_multicollinearity(frame, ctx)]
    assert new_i == old_i, (trial, new_i, old_i)
    total += len(new_i)
print(f"IDENTICAL over 40 frames, {total} findings; pandas {pd.__version__}, numpy {np.__version__}")
