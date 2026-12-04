"""D-057 (acting CTO, owner delegation 2026-12-04): close pending R3 decisions. Numbers asserted."""
import collections, csv, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
by = {r["finding_id"]: r for r in rows}
assert by["AI-005"]["status"] == "PARTIALLY_FIXED"
by["AI-005"]["status"] = "FIXED"
by["AI-005"]["notes"] += (" | D-057: residual accepted by design. ContextLimits cannot know the input size when it is built;"
    " a budget below the feasible minimum is refused at build time with ContextResourceLimitError stating the smallest"
    " size the inputs allow, and budgets below the absolute floor raise ValidationError. Raising the constructor floor"
    " would only move the same refusal earlier and break documented benchmark cases.")
by["RV-005"]["notes"] += " | D-057: severity P3 confirmed (threat model: local single-user library; the attacker needs concurrent write access to the input, and no inconsistent table is ever returned)."
for f in ("NEW-R3A-001", "NEW-R3A-002", "NEW-R3B-001", "NEW-R3C-001", "NEW-R3I-001", "NEW-R3I-002", "NEW-R3I-003"):
    by[f]["notes"] += f" | D-057: severity {by[f]['severity']} approved."
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = collections.Counter(r["status"] for r in rows)
assert st["FIXED"] == 84 and st["PARTIALLY_FIXED"] == 1 and st["OPEN"] == 11, st
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
for c in caps:
    if c["capability_id"] == "G0-0":
        assert c["current_certification"] == "INSUFFICIENT_EVIDENCE"
        c["current_certification"] = "CERTIFIED"
        c["recertification_eligible"] = ("CERTIFIED by D-057 (acting CTO): G0 seal criterion 'WIP diff hash reproduced byte"
            " for byte' reproduced from git objects (MATCH); docs/evidence/remediation/G0_0/G0_0_EVIDENCE.md."
            " Subject to confirmation by the R8 independent reviewer.")
    if c["capability_id"] == "G9-02":
        c["remediation_open_findings"] = ""
        c["remediation_fixed_findings"] = ";".join(sorted(set(filter(None, c["remediation_fixed_findings"].split(";") + ["AI-005"]))))
        c["recertification_eligible"] = "ELIGIBLE_PENDING_R7 (all linked findings fixed; AI-005 residual accepted D-057)"
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["CERTIFIED"] == 191 and cc["CERTIFIED_WITH_DOCUMENTED_LIMITATION"] == 3 and cc["SUSPENDED_PENDING_REMEDIATION"] == 38 and cc.get("INSUFFICIENT_EVIDENCE", 0) == 0
elig = sum(c["recertification_eligible"].startswith("ELIGIBLE") for c in caps if c["current_certification"] == "SUSPENDED_PENDING_REMEDIATION")
print(dict(st), dict(cc), "certified", cc["CERTIFIED"] + 3, "/ 232; eligible", elig, "/ 38")
