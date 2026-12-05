# R7 — audit probes re-run and re-certification

```text
BRANCH      = r5-candidate (integration; not pushed, not merged)
DECISION    = D-066 (AI agent as acting CTO, D-057). Self-acceptance, NOT independent:
              every verdict here is subject to the R8 review (Cursor, different-family model).
PROBES      = 85 frozen audit probes (docs/audit/independent/evidence, unmodified) re-run
TRIAGE      = 61 FIXED · 1 INTENDED_CHANGE · 17 N/A · 5 PROBE_ENV · 1 STILL_DEFECT (fixed in R7)
NEW         = NEW-R7-001 P2 (fixed f9ecb8f) · NEW-R7-002 P2 (fixed a69aab5) · no P0/P1
RECERTIFIED = 38 of 38 suspended capabilities -> CERTIFIED
REGISTER    = 229 CERTIFIED + 3 CERTIFIED_WITH_DOCUMENTED_LIMITATION = 232/232
STAGE A     = 19/19 cases, 154/154 checks, 0 failed, on both stacks after the R7 fixes
```

## 1. Probe re-run

`scripts/r7_rerun_audit_probes.py` runs every probe in its own subprocess (1.5 GB
address-space cap, 180 s timeout) and stores the output next to the audit's
(`R7/probes/**/*.r7.out`, `R7/probes/summary.json`, `R7/probes/run2.log`).

**The first run was invalid, and was redone.** It copied the probes out of the tree,
which broke the 12 probes that locate the repository with `parents[5]`, and it left
the audit's `sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")` in 15 probes, so
those 15 imported the *frozen audit-time code*, not the candidate. Their outputs
matched the audit byte for byte, which is how it was caught. The harness was fixed
(48179cf): probes now run in a mirror of the repository (only `docs/audit` copied,
the rest symlinked) and the review-tree path is rewritten in the copies. Every verdict
below comes from the second run (70 rc=0, 15 rc=1).

`rc` was not trusted. Each output was compared with the audit's and read against the
probe's own oracle. Where a probe stopped at its first case (most rc=1), the remaining
cases were run with `R7/followups/run_guarded.py`, which wraps each top-level statement
in try/except and leaves the probe text otherwise unchanged. Extra independent oracles
are in `R7/followups/fu_*.py` (numpy/pandas/plain Python/hand arithmetic, never the
library). Full table: **`R7/PROBE_TRIAGE.csv`** (probe, finding IDs, rc, class,
evidence, note).

| Class | Count | Meaning |
|---|---:|---|
| FIXED | 61 | The behaviour the probe expected is now observed. 9 of these exit rc=1 *because of* the fix: the probe expected a value and now gets a refusal (`v01`, `v06`, `v07`, `v08`, `nc002`, `a3`, `b2`, `p_arch_misc`, `t09`). |
| INTENDED_CHANGE | 1 | `gap_unicode_context_export`: "RLM preserved: False" is the AI-002 default-deny digest of group labels. With `label_policy="clear"`, U+200F is present (follow-up). |
| N/A | 17 | Positive controls with no finding, still passing (12), or probes with no library verdict: historical CI query, audit integrator and register renderer, the mypy classifier over the frozen `mypy_raw.out`, and a call-site inventory. |
| PROBE_ENV | 5 | `t01`, `t04`, `t04c`, `t13`: the harness memory cap hit the probe's own fixture builders (MemoryError) or blocked scipy's libgfortran mapping. `probe_facade_optional_guards`: maps frozen mypy line numbers onto today's file. Each was re-run guarded, with a 3 GB cap where needed. All library verdicts are FIXED, and each note says so. |
| STILL_DEFECT | 1 | `c2_new_candidates` X3: `rolling_metrics` with ±inf. The audit saw it and filed nothing ("consistent with pandas"). Filed as NEW-R7-001 and fixed in R7. Every finding the probe was filed for is FIXED. |

Residuals confirmed, and matching the register:
- ARCH-003: recording is scoped to 7 methods (R3-B).
- ARCH-009/ARCH-010: PARTIALLY_FIXED, P3. 19 long functions remain under the ratchet.
- AI-005: the refusal of 1024–1500-byte budgets is accepted (D-057).
- PERF-005: 5.2x slower than a vectorised count (audit: 9.7–11.5x). This is the disclosed R5-B residual. A note was added to the register; the status is unchanged.
- SEC-015/PERF-004 (cooperative timeouts), SEC-016, ARCH-012 and AI-008 remain accepted limitations.

Other R7 observations, none of them a defect:
- Readers that start before the first `publish_run` finishes get `NoPublishedRunError`.
  Timestamped follow-up: none started after a completed publish, so there is no pointer-swap gap.
- The context omission switches between `statistics` and `temporal` depending on the budget.
  This is the documented order plus put-back (AI-004).
- `relationship_payload` on two empty frames now files the relationship as `unverifiable`.
  It used to report `verified/empty_valid`.

## 2. New findings

| ID | Sev | Found by | Defect | Fix | Verification |
|---|---|---|---|---|---|
| NEW-R7-001 | P2 | probe `c2` X3, plus an R7 plain-Python oracle | `rolling_metrics`/`moving_average`: ±inf treated as missing with no warning (window `[1, inf]` gave mean 1.0, max 1.0, count 2). Text and booleans were coerced to numbers. `"1,000"` leaked a raw pandas `DataError`. Affects certified G5-04 and G5-05, which the audit did not suspend. | f9ecb8f: text, bytes and bool are refused with `ValidationError`. A window holding ±inf gives NaN for mean, sum, std, min and max, with a `non_finite_values:<col>:<n>` warning. `count` is unchanged. Window checks moved to a helper so the function stays under the R4-C length ratchet. | `tests/unit/test_r7_rolling_nonfinite.py`: 15 tests against a plain-Python window oracle. 12 of them fail on the pre-fix code. `R7/followups/fu_rolling.{before_fix,after_fix}.out` |
| NEW-R7-002 | P2 | probe `t12` (load overrun 0.83 → 6.1 s), confirmed against the audit tree | Performance regression introduced by R6-fix (185a46f). The code-protection byte gate `[1-9][0-9]{15}` matched the mantissa of every full-precision float, so every such CSV was parsed a second time as text and each numeric cell regex-tested through Arrow element iteration. A 600k-row float CSV took about 1 s on the audit tree and 8–10 s on R6-fix. Results were correct. | a69aab5: the gate requires a whole integer run, and tokens are counted from one list. 3.1–3.9 s on the same machine. The residual (the R1 validating parser plus the R6 byte scans, both deliberate) is disclosed in `docs/limitations.md`. | `tests/unit/test_r7_code_gate.py`: a differential test against the R6-fix implementation loaded from git object 0bcea0a, over 240 generated files on both stacks, plus hand cases. `R7/followups/fu_load_timing.out` |

No P0 or P1 was found, and nothing is release-blocking. Register after R7: 122 FIXED (of 126 rows),
2 PARTIALLY_FIXED (ARCH-009, ARCH-010, both P3), 1 OPEN (NEW-R4I-003, P3: facade module
size), 1 DUPLICATE.

## 3. Re-certification (D-066)

`docs/cto/governance/apply_r7_recertification.py` applies one asserted rule to each of the
38 capabilities that D-047 suspended:

1. Every finding that names the capability is closed.
2. Every audit probe tied to those findings is FIXED, INTENDED_CHANGE or N/A, or is PROBE_ENV with a re-run verdict.
3. At least one probe gives behavioural evidence.
4. Every Stage A case that exercises the capability passes on both stacks.

The script asserts the before and after counts.

**Result:** all 38 → CERTIFIED (G1-04, G1-06, G1-07, G1-10, G1-11, G1-26, G3-11, G3-12,
G3-13, G3-14, G3-17, G4-07, G4-08, G4-09, G5-01, G5-02, G5-03, G5-06, G5-07, G5-08, G5-09,
G5-11, G5-12, G5-13, G5-15, G6-10, G6-11, G7-01, G7-09, G9-01, G9-02, G9-08, G10-09, G10-14,
G10-23, G11-09, G12-06, G12-10). Each row in `docs/cto/CERTIFICATION_STATUS_REGISTER.csv`
names its closed findings, re-run probes, tests and Stage A cases.

Weaker evidence, stated plainly:
- G1-06 Parquet, G1-07 Feather, G1-10 XML and G1-11 YAML have no real-world Stage A case.
  They rest on synthetic probes and tests.
- G4-08, G5-08, G5-12, G5-13, G6-10, G6-11, G10-09, G10-14, G10-23 and G11-09 also have no
  Stage A case.

**Not certified among the 38:** none.

**Capabilities that are not plain CERTIFIED (unchanged by R7):**
- G6-12, CERTIFIED_WITH_DOCUMENTED_LIMITATION: DEF-G12-001 is disclosed (deterministic_score now refuses missing values).
- G11-07, CERTIFIED_WITH_DOCUMENTED_LIMITATION: in-memory chunking, R-028 and PERF-002 disclosed.
- G11-20, CERTIFIED_WITH_DOCUMENTED_LIMITATION: the type-check debt is disclosed. Its basis text still says
  "ratchet holds at 112"; restated by D-067 (ratchet 0; G11-20 CERTIFIED), agreed by the independent R8 review.

Previously certified capabilities touched by R7:
- G5-04 and G5-05 carried NEW-R7-001, now fixed.
- G1-01 carried NEW-R7-002, now fixed.
All three stay CERTIFIED, with a note in the register.

## 4. Gates run in R7 (one file at a time; the full suite is CI's job)

- mypy ratchet 0 (`scripts/mypy_ratchet.py`); `mypy --python-version 3.12` clean on changed files; ruff clean.
- R4-C function-length ratchet green on both stacks.
- New tests: `test_r7_rolling_nonfinite.py` (15) and `test_r7_code_gate.py` (12), both stacks.
- Regression files, all green:
  - rolling and trends: `test_trends_w3_signals`, `test_trends_w4_closure`, `test_r2b_categorical_groups`, `test_r3b_public_fuzz`, `test_r4a_facade_signatures`, `test_r4c_groupby_policy`, `test_r4c_arch005_helpers`, `test_trends_w3f_forecast`
  - facade: `tests/integration/test_facade.py`
  - ingestion: `test_r6fix_ingestion` (both stacks), `test_ingestion`, `test_ingestion_limits`, `test_r3c_ingestion_snapshot`, `test_r4c_delimited_messages`
  - golden and chunked: `test_golden_fixtures` and `test_chunked_profiling` (both stacks)
  - both stacks, all green (`R7/gate_tests.txt`): `test_g11_chunking_equivalence` (429), `test_r1a_text_limits`, `test_r1a_xlsx_security`, `test_r1a_columnar_security`, `tests/integration/test_audit_end_to_end` (107), `test_cli_ingestion`, `test_architecture_boundaries`, `tests/real_world/test_r6_findings`
- Real-world Stage A (no downloads; cache from D-059) after both fixes: main and min each 19/19, 154 checks, 0 failed
  (`R7/stage_a_results_{main,min}.json`, `R7/stage_a_{main,min}.log`).
- Not run here: the full suite and CI 16/16 on this tip. R8 must confirm both before any merge.

## 5. Independence

the CTO agent wrote the R1–R7 fixes, the R7 triage and this re-certification. Accepting its own
work is not independent review. The R8 reviewer (Cursor, different model family, D-049)
should re-run `scripts/r7_rerun_audit_probes.py` and check the triage CSV row by row. The
following get special attention: the 9 "rc=1 because of the fix" rows, the 5 PROBE_ENV
rows, the INTENDED_CHANGE row, NEW-R7-001/002, and the decision to certify capabilities
that have no Stage A case. Main merge, tags and PyPI remain NOT AUTHORIZED.

## CI after R7
Run 47485527465 on b739acb: success, all jobs green (16/16).
