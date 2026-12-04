"""R4 integration: update the registers (r4-candidate). Numbers asserted. usage: update_after_r4.py <sha>"""
import collections, csv, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
SHA = sys.argv[1]
EV = "docs/evidence/remediation/"
FIXED = {
 "ARCH-004": (f"tests/unit/test_r4a_facade_signatures.py; {EV}R4_A/", "R4-A: the 39 **kwargs delegates declare the target's parameters (names, kinds, defaults, types; inspect.signature + get_type_hints oracle, 92 tests); train/cluster return TrainingResult/ClusteringResult; facade mypy 24->0. Module size (2526 lines) tracked separately as NEW-R4I-003."),
 "ARCH-007": (f"tests/unit/test_r4b_evidence_typing.py; tests/integration/test_architecture_boundaries.py; {EV}R4_B/", "R4-B: serialization/fingerprint moved to core (old paths re-export); transform/trends no longer import evidence; boundary graph forbids it (R4 integration). Residual: importing the old path aidatasetkit.evidence.fingerprint still loads evidence/__init__."),
 "ARCH-008": (f"tests/integration/test_architecture_boundaries.py; {EV}R4_C/", "R4-C: phantom datasets layer removed; every package in at least one forbidden pair; ALLOWED_DEPENDENCIES is the exact package graph checked both ways; deliberate bad import caught."),
 "ARCH-011": (f"tests/unit/test_r4b_evidence_typing.py; {EV}R4_B/", "R4-B: colliding key texts ({1:'a','1':'b'}) raise SerializationError in canonical JSON and both context-builder mapping walks; golden files byte-identical."),
 "LEG-001": (f"tests/unit/test_r4c_*.py; {EV}R4_C/", "R4-C: text-length statistics measure genuine strings only (plain-Python oracle; 9/14 cases fail on old code); golden fixtures unchanged; disclosed in limitations."),
 "NEW-R3A-001": (f"tests/unit/test_r4b_evidence_typing.py; {EV}R4_B/", "R4-B: report.html shows C0/C1, DEL and bidi overrides as visible escapes (same set as the CLI filter, pinned equal); artifact JSON unchanged."),
 "NEW-R3A-002": (f"tests/unit/test_r4c_*.py; {EV}R4_C/", "R4-C: stray quote under auto-detection refused with 'malformed quoting near line N'; ragged rows keep the field-count message."),
}
PARTIAL = {
 "ARCH-005": ("R4-C", f"tests/unit/test_r4c_arch005_helpers.py; {EV}R4_C/", "R4-C: identical trends copies of _require_frame/_unique_names consolidated in trends/_validation.py (old call sites checked against verbatim copies); divergent helpers kept with comments. Residual: inf handling still differs between dashboard, agent_context and serialization -> R5."),
 "ARCH-009": ("R4-C", f"tests/unit/test_r4c_groupby_policy.py; {EV}R4_C/", "R4-C: assessed, not consolidated (14 sites in 11 files with different null-key/ordering rules); policy test requires observed=True and pins each site's settings. Consolidation -> R6."),
 "ARCH-010": ("R4-C", f"tests/unit/test_r4c_function_length_ratchet.py; {EV}R4_C/", "R4-C: check_multicollinearity, measure_callable and multivariate_summary split by pure extraction (bit-identical results both stacks); ratchet: no new function >=120 lines, 19 listed may only shrink. Remaining 19 -> R6."),
}
NEW = [
 ("NEW-R4A-001","P3","OPEN","R5","","aidatasetkit/facade/facade.py:transform (timeout_seconds not exposed)","","inspect.signature(AIDataFacade.transform) vs apply_transform","Found in R4-A (proposed P4, scale has no P4): the facade transform does not expose apply_transform's timeout_seconds; adding it changes the API."),
 ("NEW-R4B-001","P2","FIXED","R4-C","G2-05","aidatasetkit/statistics/multivariate.py:multivariate_summary (columns 0 and '0')",SHA,"tests/unit/test_r4c_label_collisions.py","Found in R4-B: with columns 0 and '0' the summary reported correlation 1.0 between them and None against a third column (numpy: -0.116, 0.0); silently wrong numbers. R4-C: columns selected by position; duplicated real labels refused (SchemaError); warning column_labels_share_text_form. assign_rule_segments looked columns up by str(label): fixed in the same change."),
 ("NEW-R4B-002","P3","OPEN","R5","","aidatasetkit/evidence/builder.py:_lineage_evidence (keys lineage by str(feature))","","R4_B report residuals","Found in R4-B: features 0 and '0' would share lineage outputs (same class as NEW-R4B-001)."),
 ("NEW-R4C-001","P3","FIXED","R4-C","","aidatasetkit/statistics/frequency.py:FrequencyTable.to_dict (1 and '1' merged)",SHA,"tests/unit/test_r4c_label_collisions.py","Found in R4-C: to_dict merged values 1 and '1' and lost a count; now ValidationError."),
 ("NEW-R4I-001","P3","FIXED","R4-integration","","aidatasetkit/visualization/preparation.py (bare TypeError added by R4-B)",SHA,"tests/unit/test_r3b_error_contracts.py","Found at R4 merge by the R3-B AST guard: an internal invariant raised a bare TypeError; now InternalError."),
 ("NEW-R4I-002","P3","FIXED","R4-integration","","ingestion/sqlite.py:127; profiling/task_detector.py:293 (mypy, 3.12 target only)",SHA,"CI quality job: mypy --python-version 3.12","Found at R4 integration: the ratchet checks the 3.11 target only; two errors appeared under 3.12 (setconfig bool, Optional ndarray). Fixed; CI now checks both targets."),
 ("NEW-R4I-003","P3","OPEN","R6","","aidatasetkit/facade/facade.py (2526 lines)","","wc -l","ARCH-004 size residual: explicit signatures grew the module from 1929 to 2526 lines; split planned for R6."),
]
cols = "finding_id,severity,release_blocking,status,planned_wave,affected_capabilities,source_location,fixed_in_sha,verification,notes".split(",")
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
by = {r["finding_id"]: r for r in rows}
assert len(rows) == 97 and not set(by) & {n[0] for n in NEW}
for f, (v, n) in FIXED.items():
    assert by[f]["status"] in ("OPEN", "PARTIALLY_FIXED"), f
    by[f].update(status="FIXED", fixed_in_sha=SHA, planned_wave="R4", verification=v); by[f]["notes"] += " | " + n
for f, (w, v, n) in PARTIAL.items():
    assert by[f]["status"] == "OPEN", f
    by[f].update(status="PARTIALLY_FIXED", fixed_in_sha=SHA, planned_wave=w, verification=v); by[f]["notes"] += " | " + n
for n in NEW:
    d = dict(zip(cols, (n[0], n[1], "NO", n[2], n[3], n[4], n[5], n[6], n[7], n[8]))); rows.append(d)
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
st = collections.Counter(r["status"] for r in rows)
nc = [r for r in rows if r["status"] in ("OPEN", "PARTIALLY_FIXED")]
sev = collections.Counter(r["severity"] for r in nc)
print(dict(st), "| not closed", len(nc), dict(sorted(sev.items())), sorted(r["finding_id"] for r in nc))
assert st["FIXED"] == 84 + 7 + 4 and st["PARTIALLY_FIXED"] == 3 and st["OPEN"] == 11 - 6 - 3 + 3 and st["DUPLICATE"] == 1, st
assert set(sev) == {"P3"} and not any(r["release_blocking"] == "YES" for r in nc)
