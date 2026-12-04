"""Record the independent R1/R2 review (Grok 4.7, branch review/r1-r2-independent @ ab712a4)
in the registers, without filtering. Every reviewer finding gets a row; severities are the
reviewer's and stay pending CTO approval. Every number is asserted.

usage: python update_after_review.py <fix_sha>
"""
import collections, csv, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
SHA = sys.argv[1]
REVIEW = "docs/review/R1_R2 @ ab712a4 (review/r1-r2-independent)"
TEST = "tests/unit/test_r2_review_findings.py"
NEW = [
 dict(finding_id="RV-001", severity="P1", release_blocking="NO", status="FIXED", planned_wave="R2-review",
      affected_capabilities="G9-08;G12-10;G12-13",
      source_location="aidatasetkit/evidence/context_builder.py:ResultTablePolicy._decide/_numeric_code_like",
      fixed_in_sha=SHA, verification=f"{TEST}; {REVIEW}/repro/rv001_mixed_numeric_identifier.py",
      notes="Independent review (PARTIAL on AI-002 / C005): an inferred measure column holding 12.5 and 12345678901 exported the 11-digit value in clear. Fix: integral cells of >= 9 digits in an inferred measure are redacted (and scrubbed from evidence); declared measures unaffected. Reviewer severity, pending CTO approval."),
 dict(finding_id="RV-002", severity="P1", release_blocking="NO", status="FIXED", planned_wave="R2-review",
      affected_capabilities="G9-01;G7-08;G12-13",
      source_location="aidatasetkit/evidence/context_builder.py:derive_relationship_kind",
      fixed_in_sha=SHA, verification=f"{TEST}; {REVIEW}/repro/rv002_forged_verified_relationship.py",
      notes="Independent review (PARTIAL on AI-001 / C004): {kind: relationship_validation, status: verified} with no violations key was labelled verified_relationship. Fix: only a complete report shape (contract keys, cardinalities, non-negative integer counts, explicit empty violations) counts. A hand-forged complete mapping is still accepted: dict payloads cannot be authenticated (documented). Reviewer severity, pending CTO approval."),
 dict(finding_id="RV-003", severity="P2", release_blocking="NO", status="FIXED", planned_wave="R2-review",
      affected_capabilities="G9-08;G12-10",
      source_location="aidatasetkit/evidence/context_builder.py:_redact_mapping/is_personal_key",
      fixed_in_sha=SHA, verification=f"{TEST}; {REVIEW}/repro/rv003_generic_key_name.py",
      notes="Independent review: a synthetic Arabic name under key arabic_name survived in the statistics section (also on baseline 29a0f99). Fix: text under any *name* key is redacted unless the key names a structural thing (column, metric, test, ...); numbers survive. Reviewer severity, pending CTO approval."),
 dict(finding_id="RV-004", severity="P3", release_blocking="NO", status="DUPLICATE", planned_wave="R3",
      affected_capabilities="G7-01;G7-03",
      source_location="aidatasetkit/contracts/relationship.py:projected_join_rows",
      fixed_in_sha="", verification=f"{REVIEW}/repro/rv004_empty_join_projected_rows.py",
      notes="Independent confirmation of NEW-R2A-002 (same defect); tracked there."),
 dict(finding_id="RV-005", severity="P3", release_blocking="NO", status="OPEN", planned_wave="R3",
      affected_capabilities="G1-01;G1-26",
      source_location="aidatasetkit/ingestion/loader.py:_from_file (plan_delimited then pd.read_csv on the path)",
      fixed_in_sha="", verification=f"{REVIEW}/repro/rv005_csv_reread_window.py",
      notes="Independent review: a file swapped between validation and pandas.read_csv is parsed before the identity check refuses it; the swapped table is never returned, but pandas parses unvalidated bytes (resource limits not applied to them). Fix needs validation and parse from one handle/buffer (R3)."),
]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
ids = {r["finding_id"] for r in rows}
assert len(rows) == 85 and not ids & {n["finding_id"] for n in NEW}
for r in rows:
    if r["finding_id"] == "NEW-R2A-002":
        r["verification"] += f"; independently confirmed as RV-004 ({REVIEW})"
    if r["finding_id"] in ("AI-001", "AI-002"):
        rv = "RV-002" if r["finding_id"] == "AI-001" else "RV-001"
        r["notes"] += f" | Independent review: PARTIAL (original case fixed; variant {rv} fixed on {SHA[:7]})."
rows += NEW
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open_ = [r for r in rows if r["status"] == "OPEN"]
sev = collections.Counter(r["severity"] for r in open_)
blk = sorted(r["finding_id"] for r in open_ if r["release_blocking"] == "YES")
n_fixed = sum(r["status"] == "FIXED" for r in rows)
assert n_fixed == 61 and len(open_) == 28 and blk == ["ARCH-001"], (n_fixed, len(open_), blk)
print("fixed", n_fixed, "| open", len(open_), dict(sorted(sev.items())), "| blocking", blk)
fixed_ids = {r["finding_id"] for r in rows if r["status"] == "FIXED"}
open_ids = {r["finding_id"] for r in open_}
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
elig, part, still = [], [], []
for c in caps:
    if c["current_certification"] != "SUSPENDED_PENDING_REMEDIATION":
        continue
    linked = [f for f in (c["remediation_fixed_findings"] + ";" + c["remediation_open_findings"]).split(";") if f]
    linked += [r["finding_id"] for r in rows if r["status"] in ("OPEN", "FIXED") and r["finding_id"].startswith("RV-")
               and c["capability_id"] in r["affected_capabilities"].split(";")]
    linked += [r["finding_id"] for r in open_ if c["capability_id"] in r["affected_capabilities"].split(";")]
    linked = sorted(set(linked))
    fx = [f for f in linked if f in fixed_ids]; op = [f for f in linked if f in open_ids]
    c["remediation_fixed_findings"], c["remediation_open_findings"] = ";".join(fx), ";".join(op)
    if not op:
        if any(f.startswith("RV-") for f in fx):
            c["recertification_eligible"] = "ELIGIBLE_PENDING_R7 (all linked findings fixed; review findings on " + SHA[:7] + ")"
        elig.append(c["capability_id"])
    elif fx:
        c["recertification_eligible"] = "PARTIALLY_REPAIRED: open " + ", ".join(op); part.append(c["capability_id"])
    else:
        c["recertification_eligible"] = "NO: open " + ", ".join(op); still.append(c["capability_id"])
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["SUSPENDED_PENDING_REMEDIATION"] == 38
print("certification unchanged:", dict(cc))
print("ELIGIBLE", len(elig), elig); print("PARTIAL", len(part), part); print("NOT", len(still), still)
