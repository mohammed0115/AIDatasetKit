"""The command-line audit, as CI would run it (`aidatasetkit audit ...`)."""

import subprocess
import sys
import tempfile
from pathlib import Path

from _data import customers

with tempfile.TemporaryDirectory() as folder:
    data = Path(folder) / "customers.csv"
    customers(200).to_csv(data, index=False)
    out = Path(folder) / "aidk-audit"
    run = subprocess.run(
        [sys.executable, "-m", "aidatasetkit.cli.main", "audit", str(data),
         "--target", "churn", "--output", str(out)],
        capture_output=True, text=True, check=False,
    )
    print(run.stdout.strip().splitlines()[0] if run.stdout else run.stderr[:200])
    print("exit code", run.returncode, "(0 ready, non-zero asks for review or blocks)")
    assert (out / "CURRENT").exists()
