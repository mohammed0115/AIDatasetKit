"""CTO-037 §3: build the certification-status and open-findings registers.

Sources (frozen, CTO-036 audit package @ 29a0f99):
  docs/audit/independent/CAPABILITY_IMPACT_MATRIX.csv   (232 rows; approved suspension proposal)
  docs/audit/independent/FINDING_RECONCILIATION.csv     (96 rows)
  docs/cto/CAPABILITY_MATRIX.csv                        (historical matrix statuses, unchanged)
Outputs:
  docs/cto/CERTIFICATION_STATUS_REGISTER.csv
  docs/cto/OPEN_FINDINGS_REGISTER.csv
Assertions encode the CTO-037 numbers; the script fails if the inputs disagree.
"""
import csv, collections, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
IND = ROOT / "docs/audit/independent"
impact = list(csv.DictReader((IND / "CAPABILITY_IMPACT_MATRIX.csv").open(encoding="utf-8")))
matrix = {r["ID"]: r for r in csv.DictReader((ROOT / "docs/cto/CAPABILITY_MATRIX.csv").open(encoding="utf-8"))}
assert len(impact) == 232
SUSPENDED = [r["capability_id"] for r in impact if r["certification_proposal"] == "SUSPEND"]
assert len(SUSPENDED) == 38, len(SUSPENDED)
CURRENT = {"VERIFIED": "CERTIFIED", "DOCUMENTED_LIMITATION": "CERTIFIED_WITH_DOCUMENTED_LIMITATION",
           "FAILED": "SUSPENDED_PENDING_REMEDIATION", "SUSPENSION_RECOMMENDED": "SUSPENDED_PENDING_REMEDIATION",
           "INSUFFICIENT_EVIDENCE": "INSUFFICIENT_EVIDENCE"}
rows = []
for r in impact:
    cid = r["capability_id"]
    prev = matrix[cid]["CurrentStatus"] if cid in matrix else "VERIFIED_COMPLETE (G0 seal)"
    rows.append({
        "capability_id": cid, "title": r["title"],
        "implementation_status": "IMPLEMENTED",
        "previous_certification": prev,
        "current_certification": CURRENT[r["status"]],
        "audit_status_cto036": r["status"], "impact_class": r["impact_class"],
        "basis_findings": r["direct_findings"] or r["integrator_note"],
        "decision": "D-047 (CTO-037 §1, §3)",
        "recertification_eligible": "NO" if r["status"] in ("FAILED", "SUSPENSION_RECOMMENDED", "INSUFFICIENT_EVIDENCE") else "n/a",
        "remediation_fixed_findings": "", "remediation_open_findings": r["direct_findings"],
    })
c = collections.Counter(x["current_certification"] for x in rows)
assert c["SUSPENDED_PENDING_REMEDIATION"] == 38 and c["INSUFFICIENT_EVIDENCE"] == 1
assert c["CERTIFIED"] == 190 and c["CERTIFIED_WITH_DOCUMENTED_LIMITATION"] == 3
with (ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fr = list(csv.DictReader((IND / "FINDING_RECONCILIATION.csv").open(encoding="utf-8")))
WAVE = {}
for ids, wave in (("SEC-001 SEC-002 SEC-018 TD-MYPY-002 TD-MYPY-003 SEC-004 SEC-006 SEC-005 SEC-007", "R1-A"),
                  ("AI-002 AI-001 AI-006 AI-003 TD-MYPY-004 NEW-PRIV-002 NEW-PRIV-001 NEW-NUMOTHER-003", "R1-B"),
                  ("NEW-TYPE-001 SEC-003 NUM-009 NEW-NUMOTHER-001", "R1-C")):
    for i in ids.split():
        WAVE[i] = wave
out = []
for r in fr:
    if r["category"] != "OPEN_DEFECT":
        continue
    sev = r["proposed_severity"]
    out.append({"finding_id": r["finding_id"], "severity": sev,
                "release_blocking": r["release_blocking"], "status": "OPEN",
                "planned_wave": WAVE.get(r["finding_id"], "R2-R5 (see REMEDIATION_MASTER_PLAN.md)"),
                "affected_capabilities": r["affected_capabilities"],
                "source_location": r["source_location"], "fixed_in_sha": "", "verification": "",
                "notes": r["notes"]})
s = collections.Counter(x["severity"] for x in out)
assert len(out) == 78 and s == {"P1": 14, "P2": 23, "P3": 41}, s
assert sum(x["release_blocking"] == "YES" for x in out) == 16
td2 = next(x for x in out if x["finding_id"] == "TD-MYPY-002")
assert td2["severity"] == "P2" and td2["release_blocking"] == "YES"
with (ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("certification:", dict(c)); print("findings:", dict(s), "blocking 16")
print("suspended:", " ".join(SUSPENDED))
