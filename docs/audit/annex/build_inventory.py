"""Build docs/audit/CAPABILITY_VERIFICATION.csv from the frozen tree (read-only on runtime)."""
import csv, re, sys
from pathlib import Path

root = Path(sys.argv[1]); out = Path(sys.argv[2])
tests = {p.name: p for p in (root / "tests").rglob("test_*.py")}
src = {p.relative_to(root).as_posix() for p in (root / "aidatasetkit").rglob("*.py")}
G0 = [
 ("G0-0","Pre-state and baseline","docs/evidence/G0_PRE_EXECUTION_REPORT.md","WIP hash reproduced"),
 ("G0-1","Reference environment and locked dependencies","constraints/minimum.txt; constraints/reference.txt","test_dependency_contract.py"),
 ("G0-2","Real CI on Windows and Linux",".github/workflows/ci.yml","CI matrix"),
 ("G0-3","Windows subprocess isolation","isolated_env()","test_isolated_env"),
 ("G0-4","UTF-8 in fixtures and golden files","explicit encoding","golden tests"),
 ("G0-5","VIF WIP closure and fingerprint migration","fingerprint migration chain","test_capability_fingerprint_migration.py"),
 ("G0-6","Overflow-safe counting and scaling","core/counting.py","test_counting.py; test_extreme_values.py"),
 ("G0-7","Dependency contract floors","pyproject + constraints","test_dependency_contract.py"),
 ("G0-8","scikit-learn version robustness","guards","sklearn 1.6.1/1.8.0/1.9.0"),
 ("G0-9","Data-leakage prevention (final evaluation freeze)","evaluate_final()","test_final_evaluation.py"),
 ("G0-10","Atomic grouped output","publish_run/read_current/CURRENT","test_publication.py"),
 ("G0-11","Concurrent writers contract","last complete commit wins","test_publication.py"),
 ("G0-12","cv_folds resolution","removed + migration","TestCvFoldsIsGone"),
 ("G0-13","Release-claim correction","docs","test_packaging.py::TestReleaseClaimsMatchTheEvidence"),
 ("G0-14","Full certification matrix","CI","run 36328760194"),
 ("G0-15","G0 final seal","docs/evidence/G0_FINAL_CERTIFICATION_REPORT.md","report"),
]
DEFECTS = {
 "G6-12": "DEF-G12-001 (deterministic_score zero-fill)",
 "G12-05": "avoids DEF-G12-001 via prepare_scoring_inputs",
 "G12-06": "guards DEF-G12-002",
 "G12-10": "mitigates DEF-G12-003",
 "G11-20": "TD-MYPY-001 (112/31 ratchet)",
 "G11-09": "cooperative deadlines only (R-029)",
 "G11-07": "chunking is not out-of-core (R-028)",
}
def refs(text):
    return sorted(set(re.findall(r"test_[A-Za-z0-9_]+\.py", text or "")))
rows = []
for gid, req, impl, tst in G0:
    found = [r for r in refs(tst) if r in tests]; missing = [r for r in refs(tst) if r not in tests]
    rows.append({"ID": gid, "Gate": "G0", "Requirement": req, "RegisterStatus": "VERIFIED_COMPLETE (G0 seal)",
                 "Implementation": impl, "Tests": tst, "TestFilesResolved": ";".join(found), "TestFilesMissing": ";".join(missing),
                 "Evidence": "docs/evidence/G0_FINAL_CERTIFICATION_REPORT.md §7.1", "AcceptanceCriterion": "G0 report row PASS with named evidence",
                 "KnownLimitations": "", "ExistingDefects": "", "InternalReview": "EVIDENCE_PRESENT" if not missing else "TEST_REFERENCE_UNRESOLVED", "IndependentReview": "PENDING"})
for r in csv.DictReader(open(root / "docs/cto/CAPABILITY_MATRIX.csv", encoding="utf-8")):
    if r["CurrentStatus"] in ("OUT_OF_SCOPE", "DEFERRED"):
        continue
    t = r["Tests"] + " " + r["Implementation"] + " " + r["Evidence"]
    found = [x for x in refs(t) if x in tests]; missing = [x for x in refs(t) if x not in tests]
    if r["CurrentStatus"] != "VERIFIED_COMPLETE": verdict = "NOT_CERTIFIED"
    elif missing: verdict = "TEST_REFERENCE_UNRESOLVED"
    elif not found: verdict = "EVIDENCE_NOT_FILE_LINKED"
    else: verdict = "EVIDENCE_PRESENT"
    rows.append({"ID": r["ID"], "Gate": r["ID"].split("-")[0], "Requirement": r["Requirement"], "RegisterStatus": r["CurrentStatus"],
                 "Implementation": r["Implementation"], "Tests": r["Tests"], "TestFilesResolved": ";".join(found), "TestFilesMissing": ";".join(missing),
                 "Evidence": r["Evidence"], "AcceptanceCriterion": f"Requirement '{r['Requirement']}' demonstrated by the named tests on main CI ({r['Evidence']})",
                 "KnownLimitations": "" if r["Gap"] in ("—", "None") else r["Gap"], "ExistingDefects": DEFECTS.get(r["ID"], ""),
                 "InternalReview": verdict, "IndependentReview": "PENDING"})
assert len(rows) == 232, len(rows)
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(r["InternalReview"] for r in rows))
for r in rows:
    if r["InternalReview"] == "TEST_REFERENCE_UNRESOLVED": print("  unresolved", r["ID"], r["TestFilesMissing"])
