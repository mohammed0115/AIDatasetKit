"""Correct 4 suspended rows whose finding links were left empty by build_cto037_registers.py
(it missed basis findings written before the first ':'). Links are taken from basis_findings."""
import csv, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
p = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
FIX = {"G1-10": ("TD-MYPY-002;SEC-004", ""), "G1-11": ("TD-MYPY-002;TD-MYPY-003", ""),
       "G9-01": ("AI-001;AI-006", ""), "G3-17": ("", "ARCH-001")}
for r in rows:
    if r["capability_id"] in FIX:
        assert not r["remediation_fixed_findings"] and not r["remediation_open_findings"], r["capability_id"]
        assert all(f in r["basis_findings"] for f in ";".join(FIX[r["capability_id"]]).split(";") if f)
        r["remediation_fixed_findings"], r["remediation_open_findings"] = FIX[r["capability_id"]]
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
bad = [r["capability_id"] for r in rows if r["current_certification"] == "SUSPENDED_PENDING_REMEDIATION"
       and not (r["remediation_fixed_findings"] or r["remediation_open_findings"])]
assert not bad, bad; print("all 38 suspended rows linked")
