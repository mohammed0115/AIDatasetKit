# Certification Suspension Proposal (CTO-036 §7)

```text
STATUS            = PROPOSAL ONLY. The authoritative register (docs/cto/) was not changed.
DENOMINATOR       = 232 (16 G0 + 216 applicable matrix rows), preserved
IMPLEMENTATION    = 232/232 (unchanged: every capability has an implementation)
CTO PROVISIONAL   = 230/232 (G12-10 and G12-06 suspended)
PROPOSED CEILING  = 193/232 certified, or 194/232 if the CTO accepts G0-0 on documentary evidence
SOURCE            = CAPABILITY_IMPACT_MATRIX.csv (all 232 rows)
REVIEWER          = Claude Opus 5.5; same model family as the implementer (see INDEPENDENT_MASTER_AUDIT.md)
```

## 1. Rule applied

Each capability was given **exactly one** classification, taken from §7:

| Impact class | Meaning | Proposal |
|---|---|---|
| `DIRECT_FAILED_CRITERION` | A confirmed **P1 or P2** finding makes a mandatory acceptance criterion false on the capability's primary path. | **SUSPEND** (status FAILED) |
| `AFFECTED_COMPONENT` / `OPTIONAL_PATH_DEFECT` | The primary criterion still holds, but a **release-blocking** defect sits on a mandatory sub-path or a documented optional path of the capability. The certification evidence therefore no longer covers what was claimed. | **SUSPEND** (status SUSPENSION_RECOMMENDED) |
| `DOWNSTREAM_CONSUMER` | The capability reuses a defective engine, but its own scenario avoids the defective input, or guards it. | RETAIN (VERIFIED, with the finding linked) |
| `ACCEPTED_DOCUMENTED_LIMITATION` | The defect is disclosed in `docs/limitations.md` or the decision register, with a workaround. | RETAIN (DOCUMENTED_LIMITATION) |
| `MINOR_FINDING` / `NONE` | Only P3 or non-criterion findings are linked, or none. | RETAIN (VERIFIED) |

A P3 finding never suspends a capability on its own.

## 2. Counts

| Status | Count | Proposal |
|---|---:|---|
| VERIFIED | 190 | retain |
| DOCUMENTED_LIMITATION | 3 (G6-12, G11-07, G11-20) | retain |
| INSUFFICIENT_EVIDENCE | 1 (G0-0) | CTO ruling (historical owner-machine hash; documentary only) |
| FAILED | 34 | suspend |
| SUSPENSION_RECOMMENDED | 4 | suspend |
| **Total** | **232** | **38 suspensions recommended** |

The CTO's two suspensions are **upheld**:
- **G12-10:** AI-002 is a direct failure.
- **G12-06:** NUM-009 is a direct failure.

The other 36 suspensions are new.

## 3. Capabilities proposed for suspension (38)

### 3.1 Ingestion and resource limits: security findings
| Capability | Class | Finding(s) |
|---|---|---|
| G1-04 XLSX | direct | SEC-001 (a forged `<dimension>` silently truncates rows and columns), SEC-002 (decompression bomb → raw MemoryError) |
| G1-06 Parquet | direct | SEC-018 (an 854 B file loads 300 MB; no byte or field budget before materialisation) |
| G1-07 Feather / Arrow | direct | SEC-018 (rows are checked only after a full read; `max_rows=10` does not help) |
| G1-26 Resource limits | direct | SEC-001, SEC-002, SEC-018 |
| G10-23 Oversized inputs | direct | SEC-002, SEC-018 |
| G10-14 Resource-limit error | direct | TD-MYPY-002 (XML/YAML raise a builtin TypeError instead of RecordLimitError) |
| G1-10 XML | affected component | TD-MYPY-002; SEC-004 (P2: the whole XML file is parsed before the record limit applies) |
| G1-11 YAML | affected component | TD-MYPY-002; TD-MYPY-003 (off-by-one) |

### 3.2 Transform, join and aggregation
| Capability | Class | Finding(s) |
|---|---|---|
| G3-11 Joins and merges | direct | NEW-TYPE-001 (bool-vs-int keys bypass the projected-size guard) |
| G7-01 Joins | direct | NEW-TYPE-001 |
| G11-09 Timeouts / resource limits | direct | NEW-TYPE-001, SEC-003 |
| G3-12 Group-by | direct | DEF-G12-002 (an all-missing group sums to 0), NEW-CAP-003 (phantom categorical groups on minimum pandas 2.1.4) |
| G3-13 Aggregation | direct | NUM-006 (summing a text column concatenates it), DEF-G12-002 |
| G3-14 Pivot / reshape | direct | SEC-003 (silent Cartesian product, 900 → 810,000 rows), DEF-G12-002 |
| G7-09 Cross-dataset aggregation | direct | NEW-NUMOTHER-001 (orphan fact rows dropped: 1070 → 70, status `verified`), NUM-006, NUM-007, DEF-G12-002 |
| G3-17 Transformation lineage | optional path | ARCH-001 (every CLI `transform` run fails; the Python API works) |

### 3.3 Statistics, time series and metrics
| Capability | Class | Finding(s) |
|---|---|---|
| G4-07 Categorical association | direct | NUM-001 (Cramér's V with a Yates correction: perfect association reads 0.8) |
| G4-08 Multivariate summaries | direct | NUM-014 (constant column VIF = 1.0) |
| G4-09 Statistical comparison tests | direct | NUM-011 (degenerate t / Mann–Whitney report `ok` with ±inf / NaN) |
| G5-01 Period-over-period | direct | NUM-005 (cross-join of duplicates, +10900 % `valid`), NUM-008 |
| G5-02 Absolute change | direct | NUM-010 (inf inputs give `valid` NaN / ±inf) |
| G5-03 Percentage change | direct | NUM-010 |
| G5-06 Time aggregation | direct | NUM-009 (null group keys dropped), NUM-006, DEF-G12-002 |
| G5-07 Trend detection | direct | NUM-003 (NaN dropped then re-indexed: slope 1.6 vs 1.0), NUM-002 |
| G5-08 Anomaly candidates | direct | NUM-012 (cannot flag anything at n ≤ 10, yet reports `valid`) |
| G5-09 Seasonality | direct | NUM-003 |
| G5-11 Segment A vs B | direct | NEW-NUMOTHER-002 (an inf weighted mean is `valid`; "1,000" silently becomes missing) |
| G5-12 Before vs after | direct | NUM-008 (sums around missing values; −50 % `valid`) |
| G5-13 Actual vs target | direct | NUM-008 |
| G5-15 Forecasting | direct | NEW-CAP-002 (cutoff compared as text: trains on post-cutoff rows and reports `valid`), NUM-004 |
| G6-10 Weighted metrics | direct | NUM-016 (`median` returns a weighted mean; accepts negative weights and inf) |
| G6-11 Composite metrics | direct | NUM-017 (`ok` with NaN; an unknown `reduce` is accepted) |
| G12-06 Revenue / cost / margin | direct | NUM-009 (a revenue row of 1000 vanishes with no incomplete flag) |

### 3.4 AI context, privacy and errors
| Capability | Class | Finding(s) |
|---|---|---|
| G12-10 AI-ready context | direct | AI-002 (17 of 24 PII column variants leak under the default redaction) |
| G9-08 Raw sensitive data excluded by default | direct (analytical-context path) | AI-002. The audit-artifact half verifies. Alternative: narrow the row to audit artifacts. |
| G9-01 Structured artifact | affected component | AI-001 / AI-006 (the generic builder labels candidates `verified_relationship`) |
| G9-02 Bounded size | direct | TD-MYPY-004 (`limitations` str → 66 characters; over-omits within the budget) |
| G10-09 Single error hierarchy | direct | ARCH-002 (≈187 builtin `ValueError` / `TypeError` raises) |

## 4. Corrections to the internal mapping

| Internal claim | Independent result |
|---|---|
| AI-001 → G9-06 | **Wrong.** G9-06 covers FindingEvidence references in the audit artifact and is VERIFIED. AI-001 sits in G9-01 (the G9-R generic builder). |
| AI-002 → G2-20 | **Wrong.** G2-20 (the audit-artifact payload) leaks no text canary; it is VERIFIED. |
| NUM-001 → G12-03 | Downstream only. The G12-03 scenario uses Mann–Whitney, which is verified correct. |
| NUM-002 → G12-02 / G12-08 | Downstream, P2 after regrading. Retain. |
| AI-001 → G12-13 | The G12-13 entry point labels kinds correctly. Retain (edge case NEW-PRIV-001, P3). |
| "58 capabilities carry open findings" | Not reproducible from the CSV. After merging every domain's mapping (duplicates excluded), **81 of 232** rows link at least one finding (the capability domain counted 85 before duplicates were removed). 38 of those are proposed for suspension. |

## 5. What re-certification requires

For each suspended capability, all of the following:
1. The linked findings are fixed in the remediation waves R1–R3 (`REMEDIATION_MASTER_PLAN.md`).
2. The independent acceptance criteria in the domain report are turned into regression tests and pass.
3. The domain probe scripts in `evidence/` are re-run on the fixed SHA and show the corrected behaviour.
4. Main CI passes 16/16 on the exact SHA. The capability is then re-sealed in R7.

Retained capabilities with linked P2 or P3 findings stay certified, with the finding recorded.
