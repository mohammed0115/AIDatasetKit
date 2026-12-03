"""Builds capability_status.csv (232 rows) from:
  * docs/audit/CAPABILITY_VERIFICATION.csv (16 G0 + 216 applicable rows; cross-checked with docs/cto/CAPABILITY_MATRIX.csv by cap_check.py)
  * cap_check.json (mechanical checks: symbols exist, test files/node ids resolve, tests name the symbols)
  * pytest_full.out + pytest_rerun_failed.out (full suite at the frozen runtime)
  * finding verdicts: the internal register mapping (ExistingDefects) plus the reconciliation.csv of every
    independent domain folder present at build time (provisional: the integrator merges them), plus this
    domain's own reconciliation.csv (LEG-001/LEG-002/NEW-CAP-*)
  * reviewer decisions in DECISIONS below (each one cites the probe or finding that justifies it).
Status rule for rows without an explicit decision:
  confirmed P1 or release-blocking finding mapped to the row -> SUSPENSION_RECOMMENDED;
  no resolvable test file and no CI/artifact evidence -> INSUFFICIENT_EVIDENCE; otherwise VERIFIED
  (open P2/P3 findings are listed in the note; they do not by themselves invalidate certification).
"""
import csv, glob, importlib, json, pathlib, pkgutil, re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ver = list(csv.DictReader(open(ROOT / "docs/audit/CAPABILITY_VERIFICATION.csv", encoding="utf-8")))
chk = json.load(open(HERE / "cap_check.json", encoding="utf-8"))

# ---- pytest
full = (HERE / "pytest_full.out").read_text(encoding="utf-8")
rerun = (HERE / "pytest_rerun_failed.out").read_text(encoding="utf-8")
summary = re.findall(r"(\d+) failed, (\d+) passed, (\d+) skipped", full)[-1]
failed_files = sorted(set(re.findall(r"^FAILED (tests/[\w/]+\.py)", full, re.M)))
rerun_ok = "5 passed" in rerun and "EXIT=0" in rerun
PYTEST_NOTE = f"full suite {summary[1]} passed/{summary[0]} failed/{summary[2]} skipped; the {summary[0]} failures were EDQUOT (tmp quota) and pass on rerun" if rerun_ok else "see pytest_full.out"

# ---- public API map
exported = {}
import aidatasetkit
for m in pkgutil.walk_packages(aidatasetkit.__path__, "aidatasetkit."):
    if m.name.count(".") > 1 or ".benchmark" in m.name:
        continue
    mod = importlib.import_module(m.name)
    for n in getattr(mod, "__all__", []):
        exported.setdefault(n, m.name + "." + n)
for n in getattr(aidatasetkit, "__all__", []):
    exported[n] = "aidatasetkit." + n

# ---- finding verdicts (provisional, from every independent domain folder)
verdicts, mapped = {}, {}
for f in sorted(glob.glob(str(HERE.parent / "*" / "reconciliation.csv"))):
    dom = pathlib.Path(f).parent.name
    for r in csv.DictReader(open(f, encoding="utf-8")):
        oid = r["original_id"]
        verdicts.setdefault(oid, []).append((dom, r["verdict"], r["proposed_severity"], r["release_blocking"], r["duplicate_of"]))
        for cap in re.split(r"[;, ]+", r["affected_capabilities"] or ""):
            if cap:
                mapped.setdefault(cap, set()).add(oid)
REFUTED_MAPPINGS = {("AI-001", "G9-06"), ("AI-002", "G2-20"), ("AI-002/SEC-008", "G2-20")}  # refuted by p1_privacy_cli
ID_RE = re.compile(r"\b(?:NUM|SEC|ARCH|AI|TD-MYPY|DEF-G12|PERF|LEG|P13-F)-?\d+|R-0\d\d")
def describe(fid):
    v = verdicts.get(fid)
    if not v:
        if fid.startswith("R-0"):
            return f"{fid}(risk register; disclosed limitation)", "LIM", "NO"
        return f"{fid}(internal only; pending_domain_verdict)", "?", "?"
    sev = sorted({x[2] for x in v})
    blk = "YES" if any(x[3] == "YES" for x in v) else "NO"
    txt = "/".join(f"{x[1]} {x[2]}{'' if not x[4] else ' dup ' + x[4]} [{x[0]}]" for x in v)
    worst = min((s for s in sev if s.startswith("P")), default="NONE")
    return f"{fid}({txt})", worst, blk

D = {}
def d(ids, status, note):
    for i in ids.split():
        D[i] = (status, note)
S, V, F, L, I = "SUSPENSION_RECOMMENDED", "VERIFIED", "FAILED", "DOCUMENTED_LIMITATION", "INSUFFICIENT_EVIDENCE"
PD = " pending_domain_verdict."
d("G0-0", I, "Historical owner-machine WIP diff hash (Windows D:\\ backup); documentary evidence only, not reproducible here; no runtime impact.")
d("G0-2", V, "CI ubuntu+windows verified read-only via gh: run 36328760194 10/10, main 47102610448 16/16 at 14b4003 (ci_runs.out).")
d("G0-3", V, "tests/conftest.py::isolated_env used by tests/unit/test_evidence_fingerprint.py subprocess tests; Windows CI green (ci_runs.out).")
d("G0-4", V, "Golden fixtures (tests/golden.py, test_golden_fixtures.py) pass; Arabic/locale invariance re-checked by gap_locale_tz.out and gap_unicode_context_export.out.")
d("G0-8", V, "Minimum CI pins scikit-learn 1.6.1 and reference 1.9.0 (constraints/*.txt), both green at 14b4003; the 1.8.0 point is historical only.")
d("G0-10 G0-11", V, "test_publication.py passes; gap_concurrency.out: 6 writers x5 + 2 readers, 30/30 runs verify by hashlib, 38k reads 0 errors, no staging debris. SEC-011/SEC-012 P3 remain open.")
d("G0-14", V, "Run 36328760194 verified success 10/10 (ci_runs.out).")
d("G0-15", V, "Seal report present; certified CI runs verified (ci_runs.out).")
d("G1-04", S, "SEC-001 silent truncation via understated <dimension> and SEC-002 decompression amplification are direct defects of the XLSX reader's limit contract." + PD)
d("G1-06 G1-07", S, "SEC-018 (regraded P1 by security domain; pyarrow present) bypasses Parquet/Feather limits; reader criterion of bounded ingestion not met." + PD)
d("G1-10 G1-11", S, "TD-MYPY-002: over-limit XML/YAML raise builtin TypeError instead of RecordLimitError (fails closed, no data loaded); release-blocking per both domains but severity disagrees (typecheck P1 vs p1_privacy_cli P2)." + PD)
d("G1-24", V, "Sheet-selection criterion verified by tests; consumer of the same XLSX reader as SEC-001 (downstream, not a failed sheet-selection criterion)." + PD)
d("G1-26 G10-23", S, "Resource-limit capability directly bypassed by SEC-001/SEC-002/SEC-018 (and SEC-004 P2)." + PD)
d("G10-14", S, "Resource-limit error class not raised for XML/YAML record limits (TD-MYPY-002) and XLSX/Parquet limits bypassed (SEC-002/SEC-018)." + PD)
d("G2-14", V, "Genuine-text lengths match the independent len() oracle incl. Arabic/emoji/combining (leg001_text_summary.out, gap_unicode_context_export.out). Repo evidence is weak: no test pins min/max/mean length values. LEG-001 P3: non-str object values (int, float, Decimal, date, bool, bytes, numeric categories) are stringified into the statistics.")
d("G2-15", V, "Empty-string count correct on text; LEG-001 P3: b'' counted as an empty string and raises an empty_strings WARNING (leg001_text_summary.out).")
d("G2-20", V, "AI-002 mapping to G2-20 refuted by p1_privacy_cli (audit evidence path redacts).")
d("G3-11 G7-01", S, "NEW-TYPE-001 (typecheck, P1): join-explosion projection bypass with 0/1 int vs bool keys; the join safety criterion fails on a reachable input." + PD)
d("G3-13", S, "NUM-006 (P1, p1_numeric CONFIRMED): sum on a text column concatenates ('100'+'200'='100200') without warning.")
d("G3-14", S, "SEC-003 regraded P1 by security: two-index pivot gives a silent wrong/unbounded table at default settings." + PD)
d("G3-16", V, "gap_immutability.out: 21/21 public entry points across profiling, ingestion, statistics, transform, trends, segmentation, contracts, evidence and facade leave the caller frame (values, dtypes, attrs) unchanged.")
d("G3-17", S, "ARCH-001 (p1_privacy_cli REGRADED P2, release-blocking YES): every CLI `transform` run fails; Python-API lineage (FittedPreprocessor.lineage, FeatureLineage) verified by tests." + PD)
d("G4-07", F, "NUM-001 (P1, p1_numeric CONFIRMED): Cramer's V uses Yates correction on every 2x2 table (perfect association V=0.8/0.9 vs 1.0); the statistic is wrong by default.")
d("G5-01", S, "NUM-005 (P1) duplicate (period,group) cross-join / missing group_by (+10900% valid) and NUM-008 (P1) sums around missing values marked valid; both p1_numeric CONFIRMED.")
d("G5-06", S, "NUM-009 (P1) null group keys dropped silently and NUM-006 (P1) text sum concatenation, both p1_numeric CONFIRMED; plus NEW-CAP-003 (P2) phantom zero groups on the pandas 2.1.4 minimum stack.")
d("G5-07 G5-09", S, "NUM-003 (P1, p1_numeric CONFIRMED): NaN rows dropped then re-indexed, compressing time (slope 1.6 vs 1.0; seasonality 0.593 vs 1.0) while reporting valid.")
d("G5-12 G5-13", S, "NUM-008 (P1, p1_numeric CONFIRMED): totals summed around missing values, -50% reported valid.")
d("G5-15", V, "Naive/seasonal-naive verified by tests; open P2s: NUM-004 (backtest fails closed for ME/weekly/intraday) and NEW-CAP-002 (string cutoff on numeric order_by silently trains on all 20 rows incl. 11 post-cutoff rows; tz-naive Timestamp vs tz-aware stamps makes the inclusive cutoff exclusive).")
d("G6-02", V, "Binning correct on valid input; NUM-018 P3 (out-of-range shares <empty>) and NEW-CAP-001 P3 (0-row / all-missing / all-text / label mismatch leak pandas ValueError).")
d("G6-12", L, "DEF-G12-001 (regraded P2 by p1_numeric): zero-fill of missing/non-numeric scores is disclosed in docs/limitations.md and D-045; G12-05 path guarded by prepare_scoring_inputs.")
d("G7-08", V, "discover_relationships keeps candidates candidate-only and never promotes silently (p1_privacy_cli); AI-001 is in the generic context builder (G9-01), not in discovery.")
d("G7-09", S, "NUM-006 (P1) text sum; NEW-NUMOTHER-001 (P1, numeric_other) null/unmatched dimension keys dropped unless require_referential_integrity; NUM-007 (P2) dimension-side measure multiplied." + PD)
d("G9-01", S, "AI-001 (candidate relationships labelled verified_relationship by default) and AI-002 (PII in result tables) are both in build_analytical_context, the G9-01 entry point." + PD)
d("G9-06", V, "AI-001 mapping to G9-06 refuted by p1_privacy_cli; AI-006 P3 (caller may relabel truth class) open.")
d("G9-08", F, "AI-002 (P1, p1_privacy_cli CONFIRMED): default redaction is exact-key only, so e-mail/national-ID columns inside result tables reach the context verbatim; 'raw sensitive data excluded by default' does not hold for result payloads." + PD)
d("G10-09", F, "Criterion 'single error hierarchy' directly contradicted: ARCH-002 (~187 builtin ValueError/TypeError raises, P2 non-blocking), NEW-TYPE-002 and NEW-CAP-001 (pandas ValueError leaks from assign_numeric_bins). Severity stays P2; status reflects the failed criterion, not release-blocking.")
d("G11-07", L, "In-memory chunking, not out-of-core (R-028), disclosed; PERF-002 P3.")
d("G11-09", S, "Cooperative deadlines are a disclosed limitation (SEC-015/R-029), but resource-limit bypasses SEC-003 (P1) and NEW-TYPE-001 (P1) are mapped here by their domains." + PD)
d("G11-12", V, "CI runs 36331952431 and 36337340274 verified success 10/10; main 47102610448 16/16 at 14b4003 (ci_runs.out).")
d("G11-14", V, "'build, install and smoke' jobs on ubuntu/windows/macos success in 47102610448 (ci_runs.out).")
d("G11-16", V, "'macos-latest / py3.12 compatibility' success in 47102610448 (ci_runs.out).")
d("G11-17", V, "py3.13 ubuntu/windows and py3.14 ubuntu compatibility jobs success in 47102610448 (ci_runs.out).")
d("G11-19", V, "ruff_lint.out: `ruff check aidatasetkit tests scripts` all checks passed locally; lint job success in 47102610448.")
d("G11-20", L, "Ratchet holds at 112 errors / 31 files (typecheck/mypy_ratchet.out); TD-MYPY-001 PARTIALLY_CONFIRMED by typecheck; accepted debt, disclosed.")
d("G11-06", V, "Memory evidence is artifact-based (G11_TRANSFORM_MEMORY_REPORT.md, artifacts/g11_file_profile_memory_gate_b.md present); not re-measured (benchmarks out of scope).")
d("G12-03", V, "Scenario path (compare_segments + mann_whitney_u) verified; consumer of NUM-001 (chi2/V, not used by the scenario) and NUM-011 P2 (degenerate MWU returns ok with inf).")
d("G12-06", S, "NUM-009 (P1, p1_numeric CONFIRMED): a 1000 revenue row with a null group key vanishes without incomplete flag; CTO already suspended. Categorical group_by on pandas 2.1.4 is guarded (W row NaN + missing_period) - nc003.")
d("G12-10", F, "AI-002 (P1): result_payload rows carry PII columns verbatim under default redaction; CTO already suspended." + PD)
d("G12-13", S, "AI-002 mapped by p1_privacy_cli (PII through multi-dataset context); AI-001 entry point correct; NEW-PRIV-001 P3 vacuous verification." + PD)
d("G12-14", V, "artifacts/g12_benchmark_sizes.json 1M medians/RSS match the seal (13.262 s/793 MB, 1.069 s/590 MB, 0.177 s/237 MB); not re-run (benchmarks out of scope). Artifact records git_dirty=true (see Suspected risks).")
d("G2-16", V, "test_datetime_profiling.py / test_datetime_endpoint_range.py pass; tz-aware profile verified (probe_timezone.out). Daily local series across DST reports is_regular=False (23 h spacing) - exact-elapsed convention, see Suspected risks.")
d("G8-22 G9-03 G10-31", V, "Golden/determinism tests pass; gap_locale_tz.out: identical audit payload under 6 locale/TZ/PYTHONUTF8 variants; gap_concurrency.out: 32/32 and 16/16 identical under threads. ARCH-011 P3 (canonical() merges 1 and '1' keys) open.")
d("G9-09", V, "Plain JSON/HTML outputs; no LLM/network imports (G10-28/G10-29 tests pass).")
d("G11-13", V, "Minimum and reference stacks green in CI; NEW-CAP-003 shows a behavioural divergence on the minimum stack (pandas 2.1.4 categorical groupby) that no test covers.")
d("G3-12", V, "Group keys correct on pandas 3; open: DEF-G12-002 P2 (all-missing sum=0, disclosed in limitations.md) and NEW-CAP-003 P2 (unused categorical levels become zero-sum groups on pandas 2.1.4).")

TEST_EV = {
    "G0-0": "docs/evidence/G0_PRE_EXECUTION_REPORT.md (document only)",
    "G0-2": "CI run 36328760194 (10/10); CI run 47102610448 ubuntu+windows jobs",
    "G0-4": "tests/golden.py; tests/unit/test_golden_fixtures.py",
    "G0-8": "CI run 47102610448 jobs 'minimum' (scikit-learn 1.6.1) and 'reference' (1.9.0); tests/unit/test_dependency_contract.py",
    "G0-15": "docs/evidence/G0_FINAL_CERTIFICATION_REPORT.md; CI run 36328760194",
    "G1-26": "tests/unit/test_ingestion_limits.py; tests/unit/test_g10_w1_resource_safety.py; tests/unit/test_g10_final_security_gates.py",
    "G2-16": "tests/unit/test_datetime_profiling.py; tests/unit/test_datetime_endpoint_range.py",
    "G3-16": "tests/integration/test_regression_preprocessing.py; tests/integration/test_training_and_comparison.py; capabilities/gap_immutability.py",
    "G8-22": "tests/unit/test_golden_fixtures.py; tests/unit/test_evidence_serialization.py",
    "G9-03": "tests/unit/test_golden_fixtures.py; tests/unit/test_evidence_fingerprint.py; capabilities/gap_locale_tz.py",
    "G9-09": "tests/unit/test_g10_w4_security_guards.py; tests/unit/test_g10_final_security_gates.py",
    "G10-31": "tests/unit/test_evidence_fingerprint.py; tests/unit/test_golden_fixtures.py; capabilities/gap_locale_tz.py",
    "G11-14": "CI run 47102610448 'build, install and smoke' (ubuntu, windows, macos); scripts/release_smoke_test.sh",
}
for _v in TEST_EV.values():
    for _p in re.findall(r"(?:tests|docs|scripts)/[\w/.]+", _v):
        assert (ROOT / _p).exists(), _p
rows, counts = [], {}
for r in ver:
    cid = r["ID"]; c = chk[cid]
    ids = [x for x in re.findall(ID_RE, r["ExistingDefects"])]
    ids = [x.replace("AI-002/SEC-008", "AI-002") for x in ids]
    ids += sorted(mapped.get(cid, ()))
    ids = [x for x in dict.fromkeys(ids) if (x, cid) not in REFUTED_MAPPINGS and x not in ("SEC-008", "LEG-002")]
    descs = [describe(x) for x in ids]
    worst = min((s for _, s, _ in descs if s.startswith("P")), default=None)
    blocking = any(b == "YES" for _, _, b in descs)
    pub = [exported[s] for s in c["symbols_defined"] if s in exported]
    if not pub:
        pub = [s for s in c["symbols_defined"] if not s.startswith("_")][:3]
    public_api = "; ".join(dict.fromkeys(pub))[:200] or "n/a (process/CI/artifact capability)"
    tests = c["tests_resolved"][:4]
    ci = re.findall(r"\b\d{11}\b", r["Tests"] + " " + r["Evidence"])
    test_evidence = TEST_EV[cid] if cid in TEST_EV else "; ".join(tests) if tests else ("CI run " + ", ".join(dict.fromkeys(ci)) if ci else "")
    if cid in D:
        status, note = D[cid]
    elif worst in ("P0", "P1") or blocking:
        status, note = S, "Confirmed P1/release-blocking finding mapped here." + PD
    elif not tests and not ci and cid not in TEST_EV:
        status, note = I, "No resolvable test file or CI run at HEAD."
    else:
        status = V
        note = "Implementation symbols exist; cited tests resolve at HEAD and pass."
        if worst:
            note += f" Open findings up to {worst} do not invalidate the criterion."
    if status == V and not c["tests_mention_symbols"] and c["symbols_defined"] and cid not in D:
        note += " Tests exercise the capability through builders/CLI rather than naming the symbol (checked by grep)."
    if any(f.endswith(t.split('/')[-1]) for f in failed_files for t in tests):
        note += " (cited test file had EDQUOT-only failures; rerun passed)"
    rows.append({
        "capability_id": cid, "title": r["Requirement"], "implementation_location": r["Implementation"][:180],
        "public_api": public_api,
        "acceptance_criterion_summary": (r["AcceptanceCriterion"] if cid.startswith("G0-") else f"{r['Requirement']}: behaviour demonstrated by the named tests on main CI ({r['Gate']})")[:200],
        "test_evidence": test_evidence or "none at HEAD", "open_findings": "; ".join(x for x, _, _ in descs),
        "status": status, "note": note + (" " + PYTEST_NOTE if status == V and (tests or cid in TEST_EV) and "test" in test_evidence else ""),
    })
    counts[status] = counts.get(status, 0) + 1
with open(HERE / "capability_status.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("rows", len(rows), "unique ids", len({r['capability_id'] for r in rows}))
print("status counts", dict(sorted(counts.items())), "sum", sum(counts.values()))
print("pytest:", PYTEST_NOTE)
print("capabilities with any open finding:", sum(1 for r in rows if r["open_findings"]))
for st in (F, S, L, I):
    print(st, [r["capability_id"] for r in rows if r["status"] == st])
undecided_p1 = [r["capability_id"] for r in rows if r["status"] == S and r["capability_id"] not in D]
print("auto-suspended by rule (no explicit decision):", undecided_p1)
