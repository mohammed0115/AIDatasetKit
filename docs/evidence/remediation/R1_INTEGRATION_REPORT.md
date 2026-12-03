# R1 Integration Report (CTO-037 §27–§30)

| | |
|---|---|
| **Status** | AWAITING_R1_INTEGRATION_REVIEW |
| **Candidate branch** | `r1-candidate`. Not merged into main, not tagged, not published. |
| **Baseline** | `29a0f99` (main `350c9fe` plus the CTO-036 audit documents) |
| **Integrator** | Claude (Opus 5.5). This is a same-family self-review and is **not independent** (CTO-037 §1). |

## 1. Merged sub-waves

All three branches started from `29a0f99` and merged cleanly, with no conflicts.

| Sub-wave | Branch, tip | Merge commit | Runtime files touched | Report |
|---|---|---|---|---|
| R1-A ingestion security | `r1a-ingestion-security`, `e889d7d`, 8 commits | `99c286d` | `ingestion/{arrow_ipc (new), columnar, decoded, delimited, excel, loader, xml_table, yaml_table}.py` | `R1_A_INGESTION_SECURITY_REPORT.md` |
| R1-B privacy and truth | `r1b-privacy-truth`, `b52ee16`, 7 commits | `1db4a08` | `evidence/{agent_context, context_builder, context_types}.py`, `visualization/dashboard.py` | `R1_B_PRIVACY_TRUTH_REPORT.md` |
| R1-C data integrity | `r1c-data-integrity`, `95a71bc`, 6 commits | `a1530e7` | `transform/{join, reshape (pivot only), cross_dataset}.py`, `trends/{aggregate, financial}.py` | `R1_C_DATA_INTEGRITY_REPORT.md` |

Changes since the baseline:
- Runtime: 17 files, +2341 / −349.
- Tests: 12 files, +2613 / −2. That is 528 new tests (80 R1-A, 50 R1-B, 398 R1-C).

**Integrator commits after the merges:**
- `749cc10`: mypy baseline shrunk 112 → 102; integration evidence recorded.
- `fcb1052` (test fix): see §4.
- `477fcfc`: CHANGELOG, `limitations.md`, and the registers.
- This report, plus a register link fix (§6).

**Edits outside a sub-wave's ownership, both accepted by the integrator:**

| File | Change | Reason |
|---|---|---|
| `tests/integration/test_g12_w4_agent_context.py:158` | MIXED → `insufficient_evidence` | The old expectation encoded AI-001. |
| `tests/integration/test_g12_w3_dashboard.py` | `label_policy="clear"` | The test asserts clear labels, which are now opt-in. |

Both are defect-driven expectation changes. No test was weakened.

## 2. Findings fixed

Every finding below has:
- a regression test that **fails on `29a0f99`** and **passes on the candidate**;
- the original CTO-036 reproduction re-run (evidence in `R1_A/`, `R1_B/` and `R1_C/`, under `probes/*.after.out`).

| Wave | Finding | Severity | Root-cause location |
|---|---|---|---|
| R1-A | SEC-001 | P1 blocking | `ingestion/excel.py`: the declared dimension was trusted |
| R1-A | SEC-002 | P1 blocking | `ingestion/excel.py`: no archive or decoded budget |
| R1-A | SEC-018 | P2 blocking | `ingestion/columnar.py`, `arrow_ipc.py` (new) |
| R1-A | TD-MYPY-002 | P2 blocking | `xml_table.py`, `yaml_table.py`: `ResourceLimitError` was built wrongly |
| R1-A | TD-MYPY-003 | P3 → **P2** | `yaml_table.py`: off-by-one accepted max_records + 1 |
| R1-A | SEC-004 | P2 | `xml_table.py`: XML is now streamed |
| R1-A | SEC-005 | P3 | `decoded.py`: field length enforced across formats |
| R1-A | SEC-006 | P2 | `delimited.py`: the global CSV field limit is no longer clobbered |
| R1-A | SEC-007 | P3 | `delimited.py`: a check-to-read file swap is refused |
| R1-B | AI-002 / SEC-008 | P1 blocking | `evidence/context_builder.py`: default-deny result privacy |
| R1-B | AI-003 | P2 | numeric `values` and `*_value` keys were redacted |
| R1-B | AI-001 | P1 blocking | `context_builder.py`: the relationship kind is now evidence-derived |
| R1-B | AI-006 | P2 | `context_builder.py`: unsupported overrides are refused |
| R1-B | TD-MYPY-004 | P2 | `context_types.py`: a string `limitations` is refused |
| R1-B | NEW-PRIV-001 | P2 | empty or rejected-only results became `insufficient_evidence` |
| R1-B | NEW-PRIV-002 | P3 → **P2** | `visualization/dashboard.py`: labels digested by default |
| R1-B | NEW-NUMOTHER-003 | P3 | NaN is now counted in the summaries |
| R1-C | NEW-TYPE-001 | P1 blocking | `transform/join.py`: the equality family is checked before projection |
| R1-C | SEC-003 | P1 blocking | `transform/reshape.py`: pivot outputs observed combinations only, projected first |
| R1-C | NUM-009 | P1 blocking | `trends/aggregate.py`, `financial.py`: missing groups are kept or refused |
| R1-C | NEW-NUMOTHER-001 | P1 blocking | `transform/cross_dataset.py`: unmatched facts are reconciled |

That is 21 of the 78 open findings fixed, including 9 of the 16 release-blocking ones.

## 3. New findings (§24: never concealed)

| ID | Severity | Status | Summary | Evidence |
|---|---|---|---|---|
| **NEW-PRIV-003** | **P1, release-blocking class** | FIXED in R1-B | Producers' own `to_dict()` leaked group labels into the default AI context: 3/3 and 2/2 leaked on baseline, 0 after. | `R1_B/probes/r1b_new_priv_003_producer_to_dict.{py,before.out,after.out}` |
| NEW-ING-001 | P2 | FIXED in R1-A | openpyxl's read-only iteration silently dropped out-of-order or repeated rows and overwrote repeated cells. | `tests/unit/test_r1a_xlsx*` |
| NEW-ING-002 | P3 | FIXED by the integrator (`07d3e95`) | R1-A's `read_snapshot` called `read(max_source_bytes + 1)`, so CPython allocated a 64 MiB buffer for every file, whatever its size. Found through Windows CI: Linux RSS missed it, but the tracemalloc peak was 64 MB on a 65 KB file and is 5.5 MB after the fix. Never released. It was **not** decompression: the bomb was still refused before inflation. | `R1_INTEGRATION/snapshot_alloc_baseline_failures.out`; 2 new tests |
| NEW-R1C-001 | P2 | **OPEN** → R2-A | `apply_validated_join` returns 0 rows when one side is empty, even for right and outer joins. | `R1_C/probes/r1c_new_empty_valid_join.{py,after.out}` |

No new **open** P0 or P1 was confirmed. NEW-PRIV-003 was found and fixed inside the same wave.

## 4. Gates

| Gate | Result | Evidence |
|---|---|---|
| Targeted tests per sub-wave | R1-A 80 new tests plus 1069 ingestion tests; R1-B 612 targeted; R1-C 1259 targeted. All passed. | sub-wave reports |
| Baseline-fail proof | R1-A 43 fail + 1 error; R1-B 46 fail; R1-C 137 fail. All on `29a0f99`, all pass on the candidate. | `R1_*/baseline_failures.out` |
| **Full local regression** (`749cc10`, Linux, py3.12, reference stack) | **6845 passed, 0 failed, 43 skipped** in 815 s. The baseline collected 6356 tests. | `R1_INTEGRATION/pytest_full.out` |
| ruff check | clean | `R1_INTEGRATION/ruff.out` |
| mypy ratchet | before the update: 102 vs a baseline of 112 (10 fixed, **0 new**); after `--update`: 102/102, rc 0 | `mypy_ratchet_{before,after}_update.out` |
| Architecture boundaries, golden and schema tests | pass, inside the full run | `pytest_full.out` |
| Package smoke | wheel and sdist built; clean py3.12 venv: import OK, `load_table` OK, CLI `--version` OK; new modules present in the wheel; tests not shipped | `R1_INTEGRATION/package_smoke.out` |
| Schemas | audit 1.6, context 1.0 and run-record 1.0 unchanged; R1-B's additions sit in existing extensible slots | R1-B report |
| **Remote CI, first run** (`749cc10`, run 47137024486) | **FAILED**: 13 success, 2 failure (windows minimum+extras, windows reference+extras), 1 cancelled | see below |
| Remote CI, second run (`477fcfc`, run 47140970588) | **FAILED**: 14/16. The windows minimum+extras and reference+extras jobs failed 1 test each, the xlsx bomb's working-set delta (+64 MB). Root cause: NEW-ING-002. | see below |
| **Remote CI, final** (`87b382c`, run 47144469390) | **14/16 passed, 0 failed.** All 6 ubuntu jobs, all 6 windows jobs, ubuntu build/smoke and lint/typecheck/warnings/benchmark-smoke. The 2 macOS jobs (build/install/smoke, py3.12 compatibility) were **cancelled twice by GitHub runner capacity** ("not acquired by Runner … capacity constraints") before any step ran. A retry is pending. **The macOS gate stays OPEN**: R1's test suite has not yet run on macOS on any R1 SHA. | GitHub Actions |

**First-run failure: root cause and fix.**
- Three R1-A bounded-memory tests ran their child process through `bash -c "ulimit -v …"`.
- On `windows-latest`, `bash` resolves to the WSL launcher, which exits 1 because no distribution is installed. The failing tests:
  - `test_a_64_mb_amplification_is_refused_in_bounded_memory[parquet]`
  - `test_a_64_mb_amplification_is_refused_in_bounded_memory[feather]`
  - `test_a_64_mib_cell_bomb_is_refused_in_bounded_memory`
- Library code was not involved.
- Fix: `tests/unit/_bounded_child.py` launches `sys.executable` directly.
  - POSIX: the child sets `RLIMIT_AS` itself.
  - Windows: the peak working set is read through `GetProcessMemoryInfo` (ctypes, stdlib).
  - macOS: `ru_maxrss` bytes are normalised.
- The memory assertions are unchanged and now run on all three operating systems.
- **Second run:** with the platform-independent harness, Windows measured a +64 MB peak during the xlsx bomb refusal. The integrator traced it with tracemalloc and a profile hook across all threads to `decoded.read_snapshot`'s `read(cap + 1)` pre-allocation, and fixed the code (chunked reads) instead of loosening the test. The bomb child now also asserts the tracemalloc allocation peak (< 16 MB), which catches this class of bug on Linux too: without the fix, 2 tests fail.
- No other new R1 test uses POSIX-only constructs; checked by grep for `ulimit`, `bash`, `resource`, `fork`, `SIGALRM` and `preexec_fn`.

**The 43 skips** are all pre-existing and platform- or capability-conditional:

| Count | Test file | Reason |
|---|---|---|
| 22 | `test_model_contracts.py` | "model does not claim both" |
| 13 | `test_model_contracts.py` | "model accepts sparse" |
| 4 | `test_model_contracts.py` | "model declares no native NaN support" |
| 2 | `test_regression_targets.py` | "no signal to recover, or the documented backend cliff" |
| 1 | `test_publication.py` | "Windows file-sharing semantics" |
| 1 | `test_isolated_env.py` | "Windows-only requirement" |

## 5. §30 fields

| Field | Value |
|---|---|
| TYPECHECK_BASELINE_BEFORE | 112 |
| TYPECHECK_BASELINE_AFTER | 102 |
| NEW_TYPECHECK_ERRORS | 0 |
| TEMP_CLEANUP | Done. Removed only `/tmp/pytest-of-mohammed/pytest-{0,5,6,7}` and the `pytest-current` symlink itself: owned by the user, not symlink targets, not in use, aidatasetkit test dirs only. 475 MiB reclaimed. No broad deletion and no symlink traversal. |
| G0_0_EVIDENCE | Reproduced, **MATCH**: sha256 `e190292e…41461`. Script: `docs/evidence/remediation/G0_0/reproduce_g0_0_wip_hash.sh`. G0-0 stays INSUFFICIENT_EVIDENCE until the CTO decides. |
| FULL_REGRESSION | 6845 passed / 0 failed / 43 skipped |
| REMOTE_CI | `87b382c`: 14/16 green, 0 failures. The 2 macOS jobs were never executed (capacity), so that gate is OPEN. |
| NEW_P0 | none |
| NEW_RELEASE_BLOCKING_OPEN | none. NEW-PRIV-003 was fixed in-wave. NEW-CAP-002 is a reclassification, below. |

**Severity reassessments (§24), proposed for CTO confirmation:**

| Finding | Change | Basis |
|---|---|---|
| TD-MYPY-003 | P3 → **P2**, fixed | An actual limit bypass: max_records + 1 accepted. |
| NEW-PRIV-002 | P3 → **P2**, fixed | Dashboard labels exposed identifying values by default. |
| **NEW-CAP-002** | P2 → **P1, release-blocking**, open in R2-B | See below. |
| SEC-011 | stays **P3** | Local DoS only; it needs local write access to the publication directory. |
| SEC-012 | stays **P3** | The SECURITY.md sentence must be corrected; scheduled in R3. |

NEW-CAP-002 details: `forecast._training_slice`, given a string cutoff `'9'` on an integer order column, trains on 20 rows instead of 9. That leaks future data, yet the result reports `valid`. A tz-naive cutoff on tz-aware data trains on 5 rows instead of 6.

## 6. Registers and certification (§28: no automatic restoration)

**`docs/cto/OPEN_FINDINGS_REGISTER.csv`** (`docs/cto/governance/update_after_r1.py`):
- 24 FIXED: 21 original findings plus NEW-PRIV-003, NEW-ING-001 and NEW-ING-002, each with its SHA and verification path.
- New open finding: NEW-R1C-001.
- Severity changes applied as *proposed*.
- **Open: 58** (P1 6, P2 18, P3 34). **Release-blocking open: 7**: NEW-CAP-002, NUM-001, NUM-003, NUM-005, NUM-006, NUM-008, ARCH-001.

**`docs/cto/CERTIFICATION_STATUS_REGISTER.csv`:**
- Certification is **unchanged**: 190 CERTIFIED, 3 CERTIFIED_WITH_DOCUMENTED_LIMITATION, 38 SUSPENDED_PENDING_REMEDIATION, 1 INSUFFICIENT_EVIDENCE.
- Ceiling: 193/232.
- **ELIGIBLE_PENDING_R7 (13):** G1-04, G1-06, G1-07, G1-10, G1-11, G1-26, G10-14, G10-23, G3-11, G9-01, G9-02, G9-08, G12-10. Every linked finding is fixed and every mandatory criterion holds on the candidate. They are restored only by the R7 re-certification.
- **PARTIALLY_REPAIRED (6), still blocked by open R2 items:**
  - G7-01: NEW-R1C-001
  - G11-09: R-029 and PERF-004 (documented)
  - G3-14: DEF-G12-002, NUM-006
  - G5-06: DEF-G12-002, NUM-006, NEW-CAP-003
  - G12-06: NEW-CAP-003 on pandas 2.1.4
  - G7-09: DEF-G12-002, NUM-006, NUM-007, NEW-R1C-001
- **Still fully suspended (19):** G3-12, G3-13, G3-17 (ARCH-001), G4-07, G4-08, G4-09, G5-01, G5-02, G5-03, G5-07, G5-08, G5-09, G5-11, G5-12, G5-13, G5-15, G6-10, G6-11, G10-09.
- Correction: G1-10, G1-11, G9-01 and G3-17 had empty finding links because the CTO-037 register builder missed IDs written before the first `:`. Fixed by `fix_r1_finding_links.py`; certification states are unchanged.

## 7. Documentation

- `CHANGELOG.md` has an R1 section listing every intentional behaviour change (xlsx, Parquet/Feather, XML/YAML, CSV, AI-context default-deny, truth classes, dashboard labels, joins, pivot, missing groups, unmatched facts).
- `docs/limitations.md` has a new "Data integrity policies (R1)" section, plus R1-B's privacy section.
- `docs/privacy.md` and `docs/api-guide.md` were updated by R1-B.

## 8. Carried forward (not R1 scope)

| Item | Wave |
|---|---|
| C1: `IngestionLimits.max_decoded_bytes` as a public limit | R3 |
| C2: a dedicated `DecodedSizeLimitError` | R3 |
| Move the privacy digest and name classifier into a layer-0 module; split the privacy engine out of `context_builder.py` (1157 lines) | R3 |
| Refresh the G12-W3/W4 reports and the G9-08 row text | R7 |
| `panel_from_financial` does not propagate warnings | R2-A |
| `group_aggregate` still defaults to `missing_groups="drop"` | R2-A decision |
| NEW-R1C-001 | R2-A |
| NEW-CAP-002 | R2-B |
| SECURITY.md sentence (SEC-012) | R3 |

## 9. Stop

**AWAITING_R1_INTEGRATION_REVIEW.**
- Not merged into main. No tags. Nothing published to PyPI. RUYA and AIImageKit were not touched.
- Per the owner's decision D-049, R2 starts on stacked branches from this candidate. Nothing reaches main before the owner's review after R7.
