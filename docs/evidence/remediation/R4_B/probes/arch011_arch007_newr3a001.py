"""R4-B finding probes: ARCH-011 collisions, ARCH-007 import footprint, NEW-R3A-001 report bytes."""
import subprocess
import sys

from aidatasetkit.evidence import build_analytical_context, canonical

for call in (lambda: canonical({1: "a", "1": "b"}),
             lambda: build_analytical_context(statistics={1: "a", "1": "b"}).sections["statistics"].payload):
    try:
        print("ARCH-011 ->", call())
    except Exception as error:  # noqa: BLE001
        print("ARCH-011 raises", type(error).__name__)

for module in ("aidatasetkit.core.fingerprint", "aidatasetkit.evidence.fingerprint", "aidatasetkit.transform", "aidatasetkit.trends"):
    out = subprocess.run([sys.executable, "-c", f"import sys, {module}; print(sorted({{m.split('.')[1] for m in sys.modules if m.startswith('aidatasetkit.')}}))"],
                         capture_output=True, text=True, check=False)
    out = out.stdout.strip() or ("not importable: " + out.stderr.strip().splitlines()[-1])
    print(f"ARCH-007 import {module}: packages {out}")

import pandas as pd  # noqa: E402

from aidatasetkit.evidence import AuditBuilder, render_report  # noqa: E402
from aidatasetkit.profiling import DataProfiler  # noqa: E402

frame = pd.DataFrame({"\x1b[31mred‮": [1, 2, 3], "b": ["x", "y", "z"]})
page = render_report(AuditBuilder(dataset_name="d").build(frame, profile=DataProfiler().profile(frame)).to_dict())
print("NEW-R3A-001 raw ESC bytes in report.html:", page.count("\x1b"), "| raw U+202E:", page.count("‮"),
      "| visible escapes:", page.count("\\x1b"))
