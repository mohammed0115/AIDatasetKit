"""CTO-037 §28: update the registers after the R1 integration (candidate r1-candidate).
Every number is asserted; the script fails if the registers drift."""
import csv, collections, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
SHA = sys.argv[1]
FIXED = {  # finding -> (sub-wave, verification)
 **{f: ("R1-A", "tests/unit/test_r1a_*; docs/evidence/remediation/R1_A/") for f in
    "SEC-001 SEC-002 SEC-018 TD-MYPY-002 TD-MYPY-003 SEC-004 SEC-006 SEC-005 SEC-007".split()},
 **{f: ("R1-B", "tests/unit/test_r1b_privacy_truth.py; docs/evidence/remediation/R1_B/") for f in
    "AI-002 AI-001 AI-006 AI-003 TD-MYPY-004 NEW-PRIV-002 NEW-PRIV-001 NEW-NUMOTHER-003".split()},
 **{f: ("R1-C", "tests/unit/test_r1c_*; docs/evidence/remediation/R1_C/") for f in
    "NEW-TYPE-001 SEC-003 NUM-009 NEW-NUMOTHER-001".split()},
}
SEVERITY_CHANGES = {"TD-MYPY-003": "P2", "NEW-PRIV-002": "P2", "NEW-CAP-002": "P1"}
BLOCKING_CHANGES = {"NEW-CAP-002": "YES"}
NEW = [
 dict(finding_id="NEW-PRIV-003", severity="P1", release_blocking="YES", status="FIXED", planned_wave="R1-B",
      affected_capabilities="G12-10;G9-08", source_location="aidatasetkit/evidence/context_builder.py (producer to_dict sections)",
      fixed_in_sha=SHA, verification="docs/evidence/remediation/R1_B/probes/r1b_new_priv_003_producer_to_dict.*",
      notes="Found in R1-B: group/segment labels reached the default AI context through producers' own to_dict() (3/3 and 2/2 leaked on baseline; 0 after)."),
 dict(finding_id="NEW-ING-001", severity="P2", release_blocking="NO", status="FIXED", planned_wave="R1-A",
      affected_capabilities="G1-04;G1-26", source_location="aidatasetkit/ingestion/excel.py (openpyxl read-only loop)",
      fixed_in_sha=SHA, verification="tests/unit/test_r1a_xlsx*",
      notes="Found in R1-A: openpyxl read-only iteration silently drops out-of-order or repeated rows and overwrites repeated cells; now refused."),
 dict(finding_id="NEW-R1C-001", severity="P2", release_blocking="NO", status="OPEN", planned_wave="R2-A",
      affected_capabilities="G7-01;G7-09", source_location="aidatasetkit/transform/validated_join.py:apply_validated_join (EMPTY_VALID)",
      fixed_in_sha="", verification="docs/evidence/remediation/R1_C/probes/r1c_new_empty_valid_join.*",
      notes="Found in R1-C: returns 0 rows when one side is empty even for right/outer joins (pandas keeps the other side). cross_dataset_aggregate now reports incomplete; direct callers are still affected."),
]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
assert len(rows) == 78 and not any(r["finding_id"] in {n["finding_id"] for n in NEW} for r in rows)
for r in rows:
    f = r["finding_id"]
    if f in SEVERITY_CHANGES:
        r["notes"] = f"CTO-037 §24 severity {r['severity']} -> {SEVERITY_CHANGES[f]} (proposed). " + r["notes"]
        r["severity"] = SEVERITY_CHANGES[f]
    if f in BLOCKING_CHANGES:
        r["release_blocking"] = BLOCKING_CHANGES[f]
    if f in FIXED:
        r["status"], r["fixed_in_sha"], r["verification"] = "FIXED", SHA, FIXED[f][1]
        r["planned_wave"] = FIXED[f][0]
assert sum(r["status"] == "FIXED" for r in rows) == 21
rows += NEW
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open_ = [r for r in rows if r["status"] == "OPEN"]
sev = collections.Counter(r["severity"] for r in open_)
blk = sorted(r["finding_id"] for r in open_ if r["release_blocking"] == "YES")
print("open", len(open_), dict(sorted(sev.items())), "blocking", len(blk), blk)
print("fixed", sum(r["status"] == "FIXED" for r in rows))
ELIGIBLE = "G1-04 G1-06 G1-07 G1-10 G1-11 G1-26 G10-14 G10-23 G3-11 G9-01 G9-02 G9-08 G12-10".split()
PARTIAL = {"G7-01": "NEW-TYPE-001 fixed; NEW-R1C-001 open", "G11-09": "NEW-TYPE-001, SEC-003 fixed; other open items",
           "G3-14": "SEC-003 fixed; DEF-G12-002, NUM-006 open (R2)", "G5-06": "NUM-009 fixed; DEF-G12-002, NUM-006, NEW-CAP-003 open (R2)",
           "G12-06": "NUM-009 fixed; NEW-CAP-003 open (R2)", "G7-09": "NEW-NUMOTHER-001 fixed; DEF-G12-002, NUM-006, NUM-007, NEW-R1C-001 open"}
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
for c in caps:
    cid = c["capability_id"]
    if cid in ELIGIBLE:
        assert c["current_certification"] == "SUSPENDED_PENDING_REMEDIATION", cid
        c["recertification_eligible"] = "ELIGIBLE_PENDING_R7 (all mandatory criteria met on " + SHA[:7] + ")"
        c["remediation_fixed_findings"] = c["remediation_open_findings"]; c["remediation_open_findings"] = ""
    elif cid in PARTIAL:
        c["recertification_eligible"] = "PARTIALLY_REPAIRED: " + PARTIAL[cid]
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["SUSPENDED_PENDING_REMEDIATION"] == 38  # no automatic restoration (§28)
print("certification unchanged:", dict(cc)); print("eligible", len(ELIGIBLE), "partial", len(PARTIAL),
      "remaining fully suspended", 38 - len(ELIGIBLE) - len(PARTIAL))
