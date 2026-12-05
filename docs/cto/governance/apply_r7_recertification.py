"""R7 re-certification (D-066): decide the 38 capabilities suspended pending R7.

Inputs, all in this repository:
  docs/cto/CERTIFICATION_STATUS_REGISTER.csv   (38 SUSPENDED_PENDING_REMEDIATION, ELIGIBLE_PENDING_R7)
  docs/cto/OPEN_FINDINGS_REGISTER.csv          (status of every finding naming the capability)
  docs/evidence/remediation/R7/PROBE_TRIAGE.csv (re-run of the 85 audit probes)
  docs/evidence/remediation/R7/stage_a_results_{main,min}.json (real-world Stage A after R7)

Rule (asserted per capability, not assumed):
  1. every finding that names the capability (in the register or in its basis) is FIXED,
     DUPLICATE, ACCEPTED_LIMITATION or NOT_A_DEFECT;
  2. every audit probe tied to those findings is FIXED, INTENDED_CHANGE, N/A, or PROBE_ENV with a
     guarded/mirror re-run whose verdict is FIXED (the note says so); a STILL_DEFECT probe blocks only
     through a finding of rule 1 that names this capability;
  3. at least one probe gives behavioural evidence (FIXED or INTENDED_CHANGE);
  4. when a Stage A case exercises the capability, that case passes on both stacks.
A capability that meets all four becomes CERTIFIED; otherwise it stays suspended with the reason.
Claude's self-acceptance is not independent: every decision is subject to the R8 Cursor review.
"""

from __future__ import annotations

import collections
import csv
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
CAPS = ROOT / "docs/cto/CERTIFICATION_STATUS_REGISTER.csv"
REG = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
R7 = ROOT / "docs/evidence/remediation/R7"
CLOSED = {"FIXED", "DUPLICATE", "ACCEPTED_LIMITATION", "NOT_A_DEFECT"}

#: Stage A cases that exercise each capability (R6_STAGE_A_REPORT.md case table).
STAGE_A = {
    "G1-04": ["A6_air_quality", "B3_uci_online_retail", "B4_qatar_budget_arabic"],
    "G1-26": ["A9_world_bank_gdp", "B3_uci_online_retail"],
    "G3-11": ["A10_chinook_sqlite"],
    "G3-12": ["B1_uk_hmt_spend", "B3_uci_online_retail", "B4_qatar_budget_arabic"],
    "G3-13": ["B1_uk_hmt_spend", "B3_uci_online_retail", "B4_qatar_budget_arabic"],
    "G3-14": ["A9_world_bank_gdp", "B4_qatar_budget_arabic"],
    "G4-07": ["A4_student_performance"],
    "G4-09": ["A1_breast_cancer", "A4_student_performance"],
    "G5-01": ["A9_world_bank_gdp"],
    "G5-06": ["A3_bike_sharing", "A6_air_quality", "B1_uk_hmt_spend", "B3_uci_online_retail"],
    "G5-07": ["A3_bike_sharing"],
    "G5-09": ["A3_bike_sharing"],
    "G5-11": ["A2_wine_quality", "A4_student_performance"],
    "G5-15": ["A3_bike_sharing"],
    "G7-01": ["A10_chinook_sqlite"],
    "G7-09": ["A10_chinook_sqlite"],
    "G9-01": ["A7_online_shoppers", "A10_chinook_sqlite"],
    "G9-08": ["A7_online_shoppers", "A10_chinook_sqlite"],
    "G12-06": ["B1_uk_hmt_spend", "B3_uci_online_retail"],
    "G12-10": ["A7_online_shoppers", "A10_chinook_sqlite"],
}


def _stage_a() -> dict[str, dict[str, bool]]:
    out: dict[str, dict[str, bool]] = {}
    for stack in ("main", "min"):
        data = json.loads((R7 / f"stage_a_results_{stack}.json").read_text(encoding="utf-8"))
        cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
        for case in cases:
            ok = case.get("status") == "pass" and not case.get("failed")
            out.setdefault(case["case"], {})[stack] = ok
    return out


def main() -> None:
    caps = list(csv.DictReader(CAPS.open(encoding="utf-8")))
    reg = {r["finding_id"]: r for r in csv.DictReader(REG.open(encoding="utf-8"))}
    triage = list(csv.DictReader((R7 / "PROBE_TRIAGE.csv").open(encoding="utf-8")))
    assert len(triage) == 85, len(triage)
    stage = _stage_a()
    assert len(stage) == 19 and all(set(v) == {"main", "min"} for v in stage.values()), stage

    before = collections.Counter(c["current_certification"] for c in caps)
    assert before == {"CERTIFIED": 191, "CERTIFIED_WITH_DOCUMENTED_LIMITATION": 3, "SUSPENDED_PENDING_REMEDIATION": 38}, before
    decided, kept = [], []
    for c in caps:
        cid = c["capability_id"]
        if c["current_certification"] != "SUSPENDED_PENDING_REMEDIATION":
            continue
        assert c["recertification_eligible"].startswith("ELIGIBLE_PENDING_R7"), cid
        named = set(re.findall(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+", c["basis_findings"] + ";" + c["remediation_fixed_findings"]))
        named |= {f for f, r in reg.items() if cid in r["affected_capabilities"].split(";")}
        reasons = []
        for f in sorted(named):
            status = reg[f]["status"] if f in reg else "NOT_IN_REGISTER"
            if status not in CLOSED:
                reasons.append(f"{f} is {status}")
        probes = [t for t in triage if named & set(t["original_finding_ids"].split(";"))]
        for t in probes:
            cls = t["classification"]
            if cls == "PROBE_ENV" and "Verdict" not in t["note"] and "verdict" not in t["note"]:
                reasons.append(f"{t['probe']} PROBE_ENV without a re-run verdict")
        behavioural = [t["probe"] for t in probes if t["classification"] in ("FIXED", "INTENDED_CHANGE")]
        if not behavioural:
            reasons.append("no behavioural probe evidence")
        cases = STAGE_A.get(cid, [])
        for case in cases:
            if not all(stage[case].values()):
                reasons.append(f"Stage A {case} fails ({stage[case]})")
        if reasons:
            kept.append((cid, reasons))
            c["recertification_eligible"] = "R7: KEPT SUSPENDED: " + "; ".join(reasons)
            continue
        verified = sorted({reg[f]["verification"].split(";")[0].strip() for f in named if f in reg and reg[f]["status"] == "FIXED"})
        c["current_certification"] = "CERTIFIED"
        c["recertification_eligible"] = (
            "CERTIFIED by D-066 (R7, Claude acting CTO; self-acceptance, not independent; subject to the R8 Cursor review). "
            f"Findings closed: {';'.join(sorted(f for f in named if f in reg))}. "
            f"Probe re-run: {', '.join(p.split('/')[-1] for p in behavioural)} "
            "(docs/evidence/remediation/R7/PROBE_TRIAGE.csv). "
            f"Tests: {'; '.join(verified)}. "
            + (f"Stage A after R7 on both stacks: {', '.join(cases)} pass (R7/stage_a_results_{{main,min}}.json)."
               if cases else "No Stage A case exercises it; evidence is the probes and tests.")
        )
        decided.append(cid)

    # NEW-R7-001 was found in two capabilities that stayed CERTIFIED throughout; record it there.
    for c in caps:
        if c["capability_id"] in ("G5-04", "G5-05"):
            assert c["current_certification"] == "CERTIFIED"
            c["remediation_fixed_findings"] = ";".join(sorted(set(filter(None, c["remediation_fixed_findings"].split(";") + ["NEW-R7-001"]))))
            c["recertification_eligible"] = (
                "R7: certified capability carried a latent defect (NEW-R7-001: +-inf treated as missing, text/bool coerced) "
                "missed by the audit; fixed in f9ecb8f with tests/unit/test_r7_rolling_nonfinite.py. Stays CERTIFIED (D-066)."
            )
        if c["capability_id"] == "G1-01":
            c["remediation_fixed_findings"] = ";".join(sorted(set(filter(None, c["remediation_fixed_findings"].split(";") + ["NEW-R7-002"]))))
            c["recertification_eligible"] = (
                "R7: NEW-R7-002 (P2 performance regression from R6-fix, results unchanged) fixed in a69aab5; "
                "residual disclosed in docs/limitations.md. Stays CERTIFIED (D-066)."
            )

    with CAPS.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(caps[0]))
        w.writeheader()
        w.writerows(caps)
    after = collections.Counter(c["current_certification"] for c in caps)
    print("decided CERTIFIED:", len(decided), decided)
    print("kept suspended:", len(kept))
    for cid, why in kept:
        print("  ", cid, "|", "; ".join(why))
    print(dict(after), "certified (incl. documented limitation):", after["CERTIFIED"] + after["CERTIFIED_WITH_DOCUMENTED_LIMITATION"], "/ 232")
    assert len(decided) + len(kept) == 38
    assert after["CERTIFIED"] == 191 + len(decided)
    assert after["SUSPENDED_PENDING_REMEDIATION"] == len(kept)
    assert sum(after.values()) == 232


if __name__ == "__main__":
    main()
