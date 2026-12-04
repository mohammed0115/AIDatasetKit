"""CTO-039 §14/§15: update the registers after the R3 integration (candidate r3-candidate).
Every number is asserted; the script fails if the registers drift. usage: update_after_r3.py <sha>"""
import collections, csv, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
SHA = sys.argv[1]
EV = "docs/evidence/remediation/"
WAVES = {
 "R3-A": (f"tests/integration/test_r3a_cli_transform.py; tests/unit/test_r3a_*.py; {EV}R3_A/",
          "ARCH-001 SEC-009 SEC-010 P13-F03"),
 "R3-B": (f"tests/unit/test_r3b_*.py; {EV}R3_B/",
          "ARCH-002 ARCH-003 ARCH-006 NEW-CAP-004"),
 "R3-C": (f"tests/unit/test_r3c_*.py; {EV}R3_C/",
          "SEC-011 SEC-012 SEC-013 SEC-014 AI-004 DEF-G12-003 NEW-R2A-002 NEW-R2C-001 RV-005 RV-002"),
}
FIXED = {f: (w, v) for w, (v, ids) in WAVES.items() for f in ids.split()}
PARTIAL = {
 "ARCH-004": ("R3-B", f"tests/unit/test_r3b_facade.py; {EV}R3_B/",
              "R3-B: AIDataFacade.for_analytics() added (AIDataFacade() still SchemaError, pinned by a test, message points to for_analytics); 44 delegates now declare return types. Residual: **kwargs forwarding, train/cluster typed Any, 1784-line module -> R4 (mypy B2 / architecture)."),
 "AI-005": ("R3-C", f"tests/unit/test_r3c_*.py; {EV}R3_C/",
            "R3-C: sub-floor budgets raise ValidationError (was bare ValueError) and state the smallest feasible size. Residual: budgets of 1024-1500 bytes are still accepted and then always refused (floor not raised: tests and benchmark/cases.py rely on it) -> CTO decision / R4."),
}
NOTES = {
 "ARCH-003": " | R3-B: fixed as scoped: RECORDED_OPERATIONS declares the 7 recording methods (AST-checked); load refusals recorded with message withheld; a new load no longer wipes the operation log.",
 "RV-002": " | R3-C (CTO-039 §5): only a RelationshipValidationReport created by validate_relationship in-process, or the unmodified RelationshipEvidence from relationship_payload/build_multi_dataset_context, is verified; a complete to_dict(), copy, edit, JSON round trip or hand-built report is candidate_relationship with an unverified_relationship_claims note. In-process trust model; no cryptographic authenticity claimed.",
 "RV-005": " | R3-C: one bounded snapshot (max_source_bytes+1, regular-file descriptor). Severity reassessment: on baseline limits were bypassed for the parse (50 MB field under max_source_bytes=1000, +148 MB peak); now +5 MB. Proposed P3 kept (needs concurrent write access, never returned a wrong table); P2 if untrusted multi-tenant ingestion is in scope (CTO).",
}
NEW = [
 dict(finding_id="NEW-R3A-001", severity="P3", release_blocking="NO", status="OPEN", planned_wave="R4",
      affected_capabilities="G10-17", source_location="aidatasetkit/evidence (report.html rendering of column names)",
      fixed_in_sha="", verification=f"{EV}R3_A/probes/t10_cli_ctrl_noI.py",
      notes="Found in R3-A: report.html is HTML-escaped but keeps 4 raw ESC bytes from column names; harmless in a browser, visible if the file is printed to a terminal."),
 dict(finding_id="NEW-R3A-002", severity="P3", release_blocking="NO", status="OPEN", planned_wave="R4",
      affected_capabilities="G1-02", source_location="aidatasetkit/ingestion/delimited.py (auto-detected delimiter, stray quote)",
      fixed_in_sha="", verification=f"{EV}R3_A_CLI_EXPORTS_REPORT.md",
      notes="Found in R3-A: with delimiter auto-detection a stray quote in an unquoted field is refused with a misleading message ('between 3 and 3 fields'); the refusal itself is correct."),
 dict(finding_id="NEW-R3B-001", severity="P3", release_blocking="NO", status="FIXED", planned_wave="R3-B",
      affected_capabilities="", source_location="aidatasetkit/core/exceptions.py (resource-limit errors not unpicklable)",
      fixed_in_sha=SHA, verification="tests/unit/test_r3b_resource_limits.py",
      notes="Found in R3-B: resource-limit errors could not be unpickled (required keyword-only constructor args), so one raised in a worker failed on the way back. Fixed with AIDatasetKitError.__reduce__."),
 dict(finding_id="NEW-R3C-001", severity="P3", release_blocking="NO", status="FIXED", planned_wave="R3-C",
      affected_capabilities="G7-01;G7-03", source_location="aidatasetkit/contracts/relationship.py (empty side + null_keys='error')",
      fixed_in_sha=SHA, verification="tests/unit/test_r3c_*.py",
      notes="Found in R3-C: with one side empty and null_keys='error' the report said EMPTY_VALID while the join refused; now INVALID (null_keys_present)."),
 dict(finding_id="NEW-R3I-001", severity="P3", release_blocking="NO", status="FIXED", planned_wave="R3-integration",
      affected_capabilities="G5-11;G7-04", source_location="trends/segment_compare.py:compare_segments; contracts/relationship.py:check_dataset_schema_compatibility",
      fixed_in_sha=SHA, verification="tests/unit/test_r3b_public_fuzz.py (pending list emptied)",
      notes="Found at R3 integration: 49 raw TypeError/ValueError/AttributeError/NotImplementedError escaped compare_segments and check_dataset_schema_compatibility for wrong argument kinds (hidden by R3-B's temporary pending list). Now ValidationTypeError."),
 dict(finding_id="NEW-R3I-002", severity="P3", release_blocking="NO", status="FIXED", planned_wave="R3-integration",
      affected_capabilities="", source_location="aidatasetkit/evidence/fingerprint.py:dataset_fingerprint (pandas < 2.2 hashing)",
      fixed_in_sha=SHA, verification="docs/evidence/remediation/R3_INTEGRATION/pytest_full_minimum.out",
      notes="Found at R3 integration (pre-existing on 8741f0b): on pandas 2.1.4 hash_pandas_object can emit numpy 'invalid value encountered in cast' for mixed-type object columns; under strict warning filters test_r1c_join_guard failed intermittently (2-5 failures per run of tests/unit/test_r1*.py). Warning suppressed only around that call; hash unchanged."),
]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
ids = {r["finding_id"] for r in rows}
assert len(rows) == 90 and set(FIXED) | set(PARTIAL) <= ids and not ids & {n["finding_id"] for n in NEW}
for r in rows:
    f = r["finding_id"]
    if f in FIXED:
        assert r["status"] in ("OPEN", "PARTIALLY_FIXED"), f
        r["status"], r["fixed_in_sha"], r["planned_wave"], r["verification"] = "FIXED", SHA, FIXED[f][0], FIXED[f][1]
    elif f in PARTIAL:
        assert r["status"] == "OPEN", f
        r["status"], r["fixed_in_sha"], r["planned_wave"], r["verification"] = "PARTIALLY_FIXED", SHA, PARTIAL[f][0], PARTIAL[f][1]
        r["notes"] += " | " + PARTIAL[f][2]
    if f in NOTES:
        r["notes"] += NOTES[f]
    if f == "ARCH-002":
        r["notes"] += " | R3-B: ValidationError is also a ValueError; ValidationTypeError also a TypeError; 163 raise sites converted; core/arguments.py refuses wrong argument kinds; AST guard + facade fuzz (0 raw errors)."
rows += NEW
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
NOT_CLOSED = {"OPEN", "PARTIALLY_FIXED"}
st = collections.Counter(r["status"] for r in rows)
nc = [r for r in rows if r["status"] in NOT_CLOSED]
sev = collections.Counter(r["severity"] for r in nc)
blk = sorted(r["finding_id"] for r in nc if r["release_blocking"] == "YES")
print(dict(st), "| not closed", len(nc), dict(sorted(sev.items())), "| blocking", blk)
print("partially fixed:", sorted(r["finding_id"] for r in rows if r["status"] == "PARTIALLY_FIXED"))
assert st["FIXED"] == 60 + 18 + 4 and st["PARTIALLY_FIXED"] == 2 and st["OPEN"] == 28 - 19 + 2, st
assert sev.get("P0", 0) == 0 and sev.get("P1", 0) == 0 and blk == [], (sev, blk)
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
pending = {r["finding_id"] for r in nc}
fixed = {r["finding_id"] for r in rows if r["status"] == "FIXED"}
elig, part, no = [], [], []
for c in caps:
    if c["current_certification"] != "SUSPENDED_PENDING_REMEDIATION":
        continue
    linked = {f for f in (c["remediation_fixed_findings"] + ";" + c["remediation_open_findings"]).split(";") if f}
    linked |= {r["finding_id"] for r in rows if r["status"] in NOT_CLOSED | {"FIXED"}
               and c["capability_id"] in r["affected_capabilities"].split(";")}
    fx = sorted(linked & fixed); op = sorted(linked & pending)
    c["remediation_fixed_findings"], c["remediation_open_findings"] = ";".join(fx), ";".join(op)
    if op:
        c["recertification_eligible"] = ("PARTIALLY_REPAIRED: open " if fx else "NO: open ") + ", ".join(op)
        (part if fx else no).append(c["capability_id"])
    else:
        c["recertification_eligible"] = "ELIGIBLE_PENDING_R7 (all linked findings fixed; R3 on " + SHA[:7] + ")"
        elig.append(c["capability_id"])
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["SUSPENDED_PENDING_REMEDIATION"] == 38 and len(caps) == 232
print("certification unchanged:", dict(cc))
print("ELIGIBLE", len(elig), elig); print("PARTIAL", len(part), [(c["capability_id"], c["remediation_open_findings"]) for c in caps if c["capability_id"] in part]); print("NOT", len(no), no)
