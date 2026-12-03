"""CTO-038 §6: update the registers after the R2 integration (candidate r2-candidate).
Every number is asserted; the script fails if the registers drift."""
import csv, collections, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
SHA = sys.argv[1]
WAVES = {
 "R2-A": ("tests/unit/test_r2a_aggregation.py; docs/evidence/remediation/R2_A/",
          "NUM-006 DEF-G12-002 NUM-007 NUM-024 NUM-025 NUM-022 NEW-R1C-001"),
 "R2-B": ("tests/unit/test_r2b_*.py; docs/evidence/remediation/R2_B/",
          "NEW-CAP-002 NUM-003 NUM-005 NUM-008 NUM-002 NUM-004 NUM-010 NUM-012 NUM-013 NUM-023"),
 "R2-C": ("tests/unit/test_r2c_*.py; docs/evidence/remediation/R2_C/",
          "NUM-001 NUM-011 NUM-014 NUM-015 NUM-016 NUM-017 NEW-NUMOTHER-002 DEF-G12-001 TD-MYPY-006 NUM-018 NUM-019 NUM-020 NUM-021 NUM-029 NEW-CAP-001"),
 "R2-A/B/C": ("tests/unit/test_r2a_aggregation.py; tests/unit/test_r2b_categorical_groups.py; tests/unit/test_r2c_*.py; tests/unit/test_r2_integration_observed.py",
              "NEW-CAP-003"),
}
FIXED = {f: (w, v) for w, (v, ids) in WAVES.items() for f in ids.split()}
NEW = [
 dict(finding_id="NEW-R2A-001", severity="P3", release_blocking="NO", status="FIXED_PENDING", planned_wave="R2-integration",
      affected_capabilities="G7-03;G7-04", source_location="contracts/relationship.py:562-563; contracts/discovery.py:407-408; transform/cleaning.py:290 (groupby without observed=True)",
      fixed_in_sha="", verification="docs/evidence/remediation/R2_A/probes/r2a_new_cap_003_other_sites.py",
      notes="Found in R2-A: NEW-CAP-003 pattern at 3 sites the audit missed. On pandas 2.1.4 validate_relationship reports matched_key_count 4 instead of 2 for categorical keys (status still correct)."),
 dict(finding_id="NEW-R2A-002", severity="P3", release_blocking="NO", status="OPEN", planned_wave="R3",
      affected_capabilities="G7-01;G7-03", source_location="contracts/relationship.py:validate_relationship (EMPTY_VALID projected_join_rows)",
      fixed_in_sha="", verification="R2_A_AGGREGATION_REPORT.md §6",
      notes="Found in R2-A: an EMPTY_VALID relationship report shows projected_join_rows=0 whatever `how` is; apply_validated_join itself is now correct (NEW-R1C-001)."),
 dict(finding_id="NEW-R2C-001", severity="P3", release_blocking="NO", status="OPEN", planned_wave="R3",
      affected_capabilities="G4-01", source_location="aidatasetkit/statistics (StatisticsEngine.sum)",
      fixed_in_sha="", verification="R2_C_STATISTICS_REPORT.md (reproduction)",
      notes="Found in R2-C: StatisticsEngine.sum([1e16, 1, -1e16]) returns 0.0; the correctly rounded sum is 1.0."),
]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
ids = {r["finding_id"] for r in rows}
assert len(rows) == 82 and set(FIXED) <= ids and not ids & {n["finding_id"] for n in NEW}
for r in rows:
    f = r["finding_id"]
    if f in FIXED:
        assert r["status"] == "OPEN", f
        r["status"], r["fixed_in_sha"], r["planned_wave"], r["verification"] = "FIXED", SHA, FIXED[f][0], FIXED[f][1]
for n in NEW:
    if n["status"] == "FIXED_PENDING":
        n["status"], n["fixed_in_sha"] = "FIXED", SHA
rows += NEW
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open_ = [r for r in rows if r["status"] == "OPEN"]
sev = collections.Counter(r["severity"] for r in open_)
blk = sorted(r["finding_id"] for r in open_ if r["release_blocking"] == "YES")
print("fixed", sum(r["status"] == "FIXED" for r in rows), "| open", len(open_), dict(sorted(sev.items())), "| blocking", blk)
# Certification: eligibility only (no restoration, CTO-038 §5).
fixed_ids = {r["finding_id"] for r in rows if r["status"] == "FIXED"}
open_ids = {r["finding_id"] for r in open_}
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
elig, part, still = [], [], []
for c in caps:
    if c["current_certification"] != "SUSPENDED_PENDING_REMEDIATION":
        continue
    linked = [f for f in (c["remediation_fixed_findings"] + ";" + c["remediation_open_findings"]).split(";") if f]
    # Also pick up any open finding listing this capability.
    linked += [r["finding_id"] for r in open_ if c["capability_id"] in r["affected_capabilities"].split(";")]
    linked = sorted(set(linked))
    fx = [f for f in linked if f in fixed_ids]; op = [f for f in linked if f in open_ids]
    c["remediation_fixed_findings"], c["remediation_open_findings"] = ";".join(fx), ";".join(op)
    if not op:
        c["recertification_eligible"] = "ELIGIBLE_PENDING_R7 (all linked findings fixed on " + SHA[:7] + ")"; elig.append(c["capability_id"])
    elif fx:
        c["recertification_eligible"] = "PARTIALLY_REPAIRED: open " + ", ".join(op); part.append(c["capability_id"])
    else:
        c["recertification_eligible"] = "NO: open " + ", ".join(op); still.append(c["capability_id"])
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["SUSPENDED_PENDING_REMEDIATION"] == 38
print("certification unchanged:", dict(cc))
print("ELIGIBLE", len(elig), elig); print("PARTIAL", len(part), [(c["capability_id"], c["remediation_open_findings"]) for c in caps if c["capability_id"] in part]); print("NOT", len(still), still)
