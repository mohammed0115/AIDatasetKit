"""CTO-039 §3: apply the CTO's decisions on RV-001..RV-005 to the registers. Numbers asserted."""
import collections, csv, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
by = {r["finding_id"]: r for r in rows}
assert by["RV-002"]["status"] == "FIXED" and by["RV-004"]["status"] == "DUPLICATE"
by["RV-001"]["notes"] += " | CTO-039: P1 confirmed; remediation implemented, pending independent verification."
by["RV-002"]["status"] = "PARTIALLY_FIXED"
by["RV-002"]["planned_wave"] = "R3 (R3-C trust boundary)"
by["RV-002"]["notes"] += (" | CTO-039: P1 PARTIALLY_FIXED: a plain mapping with the complete report shape is still"
                          " believed (truth-provenance residual); open until the trust boundary is fixed.")
by["RV-003"]["notes"] += " | CTO-039: P2 confirmed; remediation implemented."
by["RV-004"]["notes"] += " | CTO-039: P3 duplicate of NEW-R2A-002; counted once (there)."
by["RV-005"]["notes"] += " | CTO-039: P3 provisional, pending threat-model verification (can limits be bypassed before refusal?)."
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
NOT_CLOSED = {"OPEN", "PARTIALLY_FIXED"}
st = collections.Counter(r["status"] for r in rows)
open_ = [r for r in rows if r["status"] in NOT_CLOSED]
sev = collections.Counter(r["severity"] for r in open_)
blk = sorted(r["finding_id"] for r in open_ if r["release_blocking"] == "YES")
assert st["FIXED"] == 60 and st["PARTIALLY_FIXED"] == 1 and st["OPEN"] == 28 and st["DUPLICATE"] == 1, st
assert sev["P1"] == 1 and blk == ["ARCH-001"], (sev, blk)
print(dict(st), "| not closed", len(open_), dict(sorted(sev.items())), "| blocking", blk)
cp = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
caps = list(csv.DictReader(cp.open(encoding="utf-8")))
pending = {r["finding_id"] for r in open_}
fixed = {r["finding_id"] for r in rows if r["status"] == "FIXED"}
elig = []; part = []; no = []
for c in caps:
    if c["current_certification"] != "SUSPENDED_PENDING_REMEDIATION":
        continue
    linked = {f for f in (c["remediation_fixed_findings"] + ";" + c["remediation_open_findings"]).split(";") if f}
    linked |= {r["finding_id"] for r in open_ if c["capability_id"] in r["affected_capabilities"].split(";")}
    fx = sorted(linked & fixed); op = sorted(linked & pending)
    c["remediation_fixed_findings"], c["remediation_open_findings"] = ";".join(fx), ";".join(op)
    if op:
        c["recertification_eligible"] = ("PARTIALLY_REPAIRED: open " if fx else "NO: open ") + ", ".join(op)
        (part if fx else no).append(c["capability_id"])
    else:
        elig.append(c["capability_id"])
with cp.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(caps[0])); w.writeheader(); w.writerows(caps)
cc = collections.Counter(c["current_certification"] for c in caps)
assert cc["SUSPENDED_PENDING_REMEDIATION"] == 38 and len(caps) == 232
print("ELIGIBLE", len(elig)); print("PARTIAL", len(part), part); print("NOT", len(no), no)
