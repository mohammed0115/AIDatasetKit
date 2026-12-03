"""CTO-036 integrator: merge the domain reconciliations into the deliverable CSVs.

Inputs (relative to docs/audit/independent/evidence/):
  */reconciliation.csv          domain verdicts, one row per finding ID
  capabilities/capability_status.csv   232-row capability review

Outputs (in docs/audit/independent/):
  FINDING_RECONCILIATION.csv    one row per finding ID, with integrator decisions applied
  CAPABILITY_IMPACT_MATRIX.csv  232 rows: impact class, status and certification proposal
  evidence/integration/summary.out   the counts quoted in the master audit

Run with:  $PY -I build_integration.py
"""

from __future__ import annotations

import collections
import csv
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
EVID = HERE.parent
OUT = EVID.parent

# --- Original internal register (P14 DEFECT_REGISTER.md) -------------------
ORIG_P1 = ["DEF-G12-001", "ARCH-001", "AI-001", "AI-002", "TD-MYPY-002",
           "NUM-001", "NUM-002", "NUM-003", "NUM-004", "NUM-005", "NUM-006",
           "NUM-007", "NUM-008", "NUM-009", "SEC-001", "SEC-002"]
ORIG_P2 = ["DEF-G12-002", "ARCH-002", "ARCH-003", "AI-003", "TD-MYPY-004",
           "NUM-010", "NUM-011", "NUM-012", "NUM-013", "NUM-014", "NUM-015",
           "NUM-016", "NUM-017", "SEC-003", "SEC-004", "SEC-006", "SEC-010"]
ORIG_P3 = ["DEF-G12-003", "ARCH-004", "ARCH-005", "ARCH-006", "ARCH-007",
           "ARCH-008", "ARCH-009", "ARCH-010", "ARCH-011", "AI-004", "AI-005",
           "AI-006", "LEG-001", "TD-MYPY-003", "TD-MYPY-006", "NUM-018",
           "NUM-019", "NUM-020", "NUM-021", "NUM-029", "SEC-005", "SEC-007",
           "SEC-009", "SEC-011", "SEC-012", "SEC-013", "SEC-014", "PERF-005",
           "P13-F03"]
ORIG_SUSPECTED = ["SEC-018", "NUM-022", "NUM-023", "NUM-024", "NUM-025", "PERF-007"]
# Duplicates recorded in the internal register (counted once there).
ORIG_ALIASES = {"TD-MYPY-005": "NUM-010", "SEC-008": "AI-002",
                "P13-F01": "ARCH-004", "P13-F02": "ARCH-006", "PERF-004": "SEC-015"}
# Accepted limitations / decision records: not counted as open defects.
LIMITATIONS = {"SEC-015", "SEC-016", "SEC-017", "ARCH-012", "AI-008", "LEG-002",
               "NUM-026", "NUM-027", "NUM-028", "PERF-001", "PERF-002"}
NOT_A_DEFECT = {"TD-MYPY-001"}  # classification inventory, not a defect
assert len(ORIG_P1) == 16 and len(ORIG_P2) == 17 and len(ORIG_P3) == 29

# --- Integrator decisions where domains disagree or a choice was needed ------
DECISIONS = {
    "TD-MYPY-002": dict(
        verdict="REGRADED", proposed_severity="P2", release_blocking="YES",
        affected_capabilities="G10-14;G1-10;G1-11;G1-26",
        notes=("INTEGRATOR: typecheck domain proposed P1, p1_privacy_cli P2. "
               "Adopted P2 + release-blocking: the limit still refuses (no "
               "over-limit data loaded), but the structured-error contract of "
               "G10-14 is broken for XML/YAML. Dissent recorded.")),
}
PREFERRED_DOMAIN = {"TD-MYPY-005": "numeric_other"}


def load_findings() -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(EVID.glob("*/reconciliation.csv")):
        domain = path.parent.name
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                fid = row["original_id"].strip()
                seen[fid].append(domain)
                if fid in merged and PREFERRED_DOMAIN.get(fid) not in (None, domain):
                    continue
                if fid in merged and fid not in PREFERRED_DOMAIN and fid not in DECISIONS:
                    raise SystemExit(f"unresolved cross-domain duplicate {fid}")
                merged[fid] = {**row, "domain": domain}
    for fid, decision in DECISIONS.items():
        merged[fid].update(decision)
        merged[fid]["domain"] = "+".join(seen[fid]) + " (integrator decision)"
    for fid, row in merged.items():
        row["reviewed_in"] = ";".join(seen[fid])
    return merged


def origin(fid: str) -> str:
    if fid in ORIG_P1:
        return "P1"
    if fid in ORIG_P2:
        return "P2"
    if fid in ORIG_P3:
        return "P3"
    if fid in ORIG_SUSPECTED:
        return "SUSPECTED"
    if fid in ORIG_ALIASES:
        return "DUPLICATE"
    if fid.startswith("NEW-"):
        return "NEW"
    return "LIMITATION_OR_RECORD"


def category(fid: str, row: dict[str, str]) -> str:
    if row.get("duplicate_of"):
        return "DUPLICATE"
    if fid in NOT_A_DEFECT:
        return "NOT_A_DEFECT"
    if fid in LIMITATIONS:
        return "ACCEPTED_LIMITATION"
    if row["verdict"] == "REFUTED":
        return "REFUTED"
    return "OPEN_DEFECT"


def write_findings(merged: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    cols = ["finding_id", "origin", "original_severity", "duplicate_of", "verdict",
            "proposed_severity", "release_blocking", "category",
            "affected_capabilities", "source_location", "evidence_script",
            "expected", "actual", "reviewed_in", "notes"]
    rows = []
    order = {k: i for i, k in enumerate(ORIG_P1 + ORIG_P2 + ORIG_P3 + ORIG_SUSPECTED)}
    for fid in sorted(merged, key=lambda k: (order.get(k, 999), k)):
        r = merged[fid]
        rows.append({
            "finding_id": fid, "origin": origin(fid),
            "original_severity": r["original_severity"],
            "duplicate_of": r["duplicate_of"], "verdict": r["verdict"],
            "proposed_severity": r["proposed_severity"],
            "release_blocking": r["release_blocking"],
            "category": category(fid, r),
            "affected_capabilities": r["affected_capabilities"],
            "source_location": r["source_location"],
            "evidence_script": f'{r["domain"].split("+")[0].split(" ")[0]}/{r["evidence_script"]}',
            "expected": r["expected"], "actual": r["actual"],
            "reviewed_in": r["reviewed_in"], "notes": r["notes"],
        })
    with (OUT / "FINDING_RECONCILIATION.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return rows


# --- Capability impact --------------------------------------------------------
# Direct failures of a mandatory acceptance criterion, as established by the
# domain reports (each domain read docs/cto/CAPABILITY_MATRIX.csv criteria).
DIRECT = {
    "G1-04": ["SEC-001", "SEC-002"], "G1-06": ["SEC-018"], "G1-07": ["SEC-018"],
    "G1-26": ["SEC-001", "SEC-002", "SEC-018"], "G10-23": ["SEC-002", "SEC-018"],
    "G10-14": ["TD-MYPY-002"], "G3-14": ["SEC-003", "DEF-G12-002"],
    "G3-11": ["NEW-TYPE-001"], "G7-01": ["NEW-TYPE-001"],
    "G11-09": ["NEW-TYPE-001", "SEC-003"],
    "G3-12": ["DEF-G12-002", "NEW-CAP-003"], "G3-13": ["NUM-006", "DEF-G12-002"],
    "G5-06": ["NUM-009", "NUM-006", "DEF-G12-002"],
    "G7-09": ["NEW-NUMOTHER-001", "NUM-006", "NUM-007", "DEF-G12-002"],
    "G4-07": ["NUM-001"], "G5-01": ["NUM-005", "NUM-008"],
    "G5-07": ["NUM-003", "NUM-002"], "G5-09": ["NUM-003"], "G5-12": ["NUM-008"],
    "G5-13": ["NUM-008"], "G12-06": ["NUM-009"], "G9-08": ["AI-002"],
    "G12-10": ["AI-002"], "G10-09": ["ARCH-002"], "G9-02": ["TD-MYPY-004"],
    "G5-02": ["NUM-010"], "G5-03": ["NUM-010"], "G4-09": ["NUM-011"],
    "G5-08": ["NUM-012"], "G4-08": ["NUM-014"], "G6-10": ["NUM-016"],
    "G6-11": ["NUM-017"], "G5-11": ["NEW-NUMOTHER-002"],
    "G5-15": ["NEW-CAP-002", "NUM-004"],
}
# Not directly failed, but certification evidence no longer stands because a
# release-blocking defect sits on a mandatory sub-path or in the capability's
# own component.
SUSPEND_INDIRECT = {
    "G9-01": ("AI-001;AI-006", "generic context builder labels candidates "
              "verified_relationship (truth-class sub-claim of the G9 seal)"),
    "G3-17": ("ARCH-001", "optional CLI path of the capability is fully broken "
              "(Python lineage API works)"),
    "G1-10": ("TD-MYPY-002;SEC-004", "limit enforced but refusal is a builtin "
              "TypeError; XML parsed whole before the record limit"),
    "G1-11": ("TD-MYPY-002;TD-MYPY-003", "limit enforced but refusal is a builtin "
              "TypeError; YAML off-by-one"),
}
DOWNSTREAM = {
    "G12-03": "NUM-001 (association engine); G12-03 scenario uses verified Mann-Whitney",
    "G12-02": "NUM-002 (detect_trend engine, P2)",
    "G12-08": "NUM-002 (detect_trend engine, P2)",
    "G12-13": "AI-002 via **sections; AI-001 entry point correct; NEW-PRIV-001 edge case",
    "G7-08": "AI-001 mislabel happens downstream of discovery; discovery itself candidate-only",
    "G1-24": "consumer of the xlsx reader affected by SEC-001",
    "G12-05": "DEF-G12-001 guarded on the G12-05 path",
    "G10-16": "ARCH-002 builtin errors classified as InternalError",
    "G12-09": "NEW-PRIV-002 claim gap (labels exported in clear)",
}
LIMITATION_CAPS = {"G6-12": "DEF-G12-001 disclosed in limitations.md + D-045",
                   "G11-07": "in-memory chunking, disclosed (R-028); PERF-002",
                   "G11-20": "type-check ratchet holds at 112; debt disclosed"}
INSUFFICIENT = {"G0-0": "historical owner-machine hash; documentary evidence only"}


def write_capabilities(findings: dict[str, dict[str, str]]) -> collections.Counter:
    with (EVID / "capabilities" / "capability_status.csv").open(encoding="utf-8") as fh:
        caps = list(csv.DictReader(fh))
    assert len(caps) == 232, len(caps)
    for cid, ids in DIRECT.items():
        for fid in ids:
            sev = findings[fid]["proposed_severity"]
            assert sev in {"P1", "P2"}, (cid, fid, sev)
    finding_caps: dict[str, list[str]] = collections.defaultdict(list)
    for fid, r in findings.items():
        if r.get("duplicate_of"):
            continue
        for c in filter(None, (r["affected_capabilities"] or "").split(";")):
            finding_caps[c.strip()].append(f'{fid}({r["proposed_severity"]})')
    cols = ["capability_id", "title", "impact_class", "status",
            "certification_proposal", "direct_findings", "all_linked_findings",
            "acceptance_criterion_summary", "test_evidence", "domain_note",
            "integrator_note"]
    counts: collections.Counter = collections.Counter()
    out = []
    for c in caps:
        cid = c["capability_id"]
        note = ""
        if cid in DIRECT:
            impact, status, prop = "DIRECT_FAILED_CRITERION", "FAILED", "SUSPEND"
            sev = sorted({findings[f]["proposed_severity"] for f in DIRECT[cid]})
            note = f"direct failure by {';'.join(DIRECT[cid])} (highest {sev[0]})"
        elif cid in SUSPEND_INDIRECT:
            impact = ("OPTIONAL_PATH_DEFECT" if cid == "G3-17"
                      else "AFFECTED_COMPONENT")
            status, prop = "SUSPENSION_RECOMMENDED", "SUSPEND"
            note = f"{SUSPEND_INDIRECT[cid][0]}: {SUSPEND_INDIRECT[cid][1]}"
        elif cid in LIMITATION_CAPS:
            impact, status, prop = ("ACCEPTED_DOCUMENTED_LIMITATION",
                                    "DOCUMENTED_LIMITATION", "RETAIN")
            note = LIMITATION_CAPS[cid]
        elif cid in INSUFFICIENT:
            impact, status, prop = "NONE", "INSUFFICIENT_EVIDENCE", "CTO_RULING"
            note = INSUFFICIENT[cid]
        elif cid in DOWNSTREAM:
            impact, status, prop = "DOWNSTREAM_CONSUMER", "VERIFIED", "RETAIN"
            note = DOWNSTREAM[cid]
        else:
            linked = finding_caps.get(cid, [])
            impact = "MINOR_FINDING" if linked else "NONE"
            status, prop = "VERIFIED", "RETAIN"
            note = ("only P3 / non-criterion findings linked" if linked else "")
        counts[status] += 1
        counts["prop:" + prop] += 1
        out.append({
            "capability_id": cid, "title": c["title"], "impact_class": impact,
            "status": status, "certification_proposal": prop,
            "direct_findings": ";".join(DIRECT.get(cid, [])),
            "all_linked_findings": ";".join(finding_caps.get(cid, [])),
            "acceptance_criterion_summary": c["acceptance_criterion_summary"],
            "test_evidence": c["test_evidence"],
            "domain_note": c["note"].replace("pending_domain_verdict", "").strip(),
            "integrator_note": note,
        })
    with (OUT / "CAPABILITY_IMPACT_MATRIX.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    return counts


def main() -> None:
    merged = load_findings()
    rows = write_findings(merged)
    caps = write_capabilities(merged)
    lines = []
    orig = ORIG_P1 + ORIG_P2 + ORIG_P3
    by_verdict = collections.Counter(merged[f]["verdict"] for f in orig)
    lines.append(f"original confirmed findings reviewed: {len(orig)} -> {dict(by_verdict)}")
    lines.append("original suspected: " + ", ".join(
        f'{f}={merged[f]["verdict"]}/{merged[f]["proposed_severity"]}' for f in ORIG_SUSPECTED))
    for label, group in (("P1", ORIG_P1), ("P2", ORIG_P2), ("P3", ORIG_P3)):
        moved = [f'{f}->{merged[f]["proposed_severity"]}' for f in group
                 if merged[f]["proposed_severity"] != label]
        lines.append(f"original {label}: moved {moved}")
    new = [r for r in rows if r["origin"] == "NEW" and r["category"] == "OPEN_DEFECT"]
    lines.append(f"new confirmed findings (excl. duplicates): {len(new)} -> "
                 + ", ".join(f'{r["finding_id"]}={r["proposed_severity"]}' for r in new))
    open_ = [r for r in rows if r["category"] == "OPEN_DEFECT"]
    sev = collections.Counter(r["proposed_severity"] for r in open_)
    lines.append(f"open unique defects: {len(open_)} -> {dict(sorted(sev.items()))}")
    blocking = [r["finding_id"] for r in open_ if r["release_blocking"] == "YES"]
    lines.append(f"release-blocking ({len(blocking)}): {', '.join(blocking)}")
    lines.append("by category: " + str(dict(collections.Counter(r["category"] for r in rows))))
    lines.append(f"capabilities: {dict(caps)}")
    text = "\n".join(lines) + "\n"
    (HERE / "summary.out").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
