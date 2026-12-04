"""RV3-003: the register in this tree does not match claim R3-027."""
import csv
from collections import Counter
from pathlib import Path

path = Path("/home/mohammed/AIDatasetKit-r8review/docs/cto/OPEN_FINDINGS_REGISTER.csv")
rows = list(csv.DictReader(path.open()))
print("EXPECTED_CLAIM", "FIXED 84, PARTIALLY_FIXED 1, OPEN 11, DUPLICATE 1, D-057, G0-0 certified")
print("OBSERVED_COUNTS", dict(Counter(row["status"] for row in rows)))
print(
    "NOT_CLOSED",
    [(row["finding_id"], row["severity"], row["status"]) for row in rows if row["status"] not in {"FIXED", "DUPLICATE"}],
)
log = Path("/home/mohammed/AIDatasetKit-r8review/docs/cto/DECISION_LOG.md").read_text(encoding="utf-8")
print("D057_PRESENT", "D-057" in log)
cert = Path("/home/mohammed/AIDatasetKit-r8review/docs/cto/CERTIFICATION_STATUS_REGISTER.csv").read_text(encoding="utf-8")
print("G0_0_LINE", next(line for line in cert.splitlines() if line.startswith("G0-0,")))
