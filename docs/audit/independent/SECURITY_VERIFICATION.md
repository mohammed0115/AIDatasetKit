# Security, Privacy and Resource Verification (CTO-036 §8, §10, §13)

```text
RUNTIME        = 14b4003 (frozen)
EVIDENCE       = evidence/security/ (t01..t15, s01*), evidence/p1_privacy_cli/ (privacy matrix, AI-001, CLI),
                 evidence/dependency/ + DEPENDENCY_ADVISORY_REPORT.md
METHOD         = bounded local adversarial fixtures; every probe in a subprocess under ulimit -v 2 GB and
                 timeout <= 120 s, python -I; synthetic personal data only; no network
PYARROW        = 25.0.1, installed only in the isolated review venv (needed for SEC-018)
REVIEWER       = Claude Opus 5.5; same model family as the implementer
```

## 1. Gates

| Gate | Result | Basis |
|---|---|---|
| SECURITY_VERIFICATION_GATE | **FAIL** | Four open P1 findings (SEC-001, SEC-002, SEC-003, SEC-018), plus NEW-TYPE-001 for the join guard |
| PRIVACY_GATE | **FAIL** | AI-002 (P1): 17 of 24 PII column variants leak into the default AI context. AI-001 (P1): truth-class mislabelling. |
| PARQUET_FEATHER_GATE | **FAIL** | SEC-018 (P1): no byte or field budget before materialisation. An 854 B Parquet file loads 300 MB; Feather checks rows only after a full read. |
| DEPENDENCY_ADVISORY_GATE | **CONDITIONAL PASS** | See `DEPENDENCY_ADVISORY_REPORT.md`. No advisory affects a package imported at runtime on the reference stack. Two minimum floors carry advisories: lightgbm 4.0.0 (an extra that is never imported) and pyarrow 14.0.1 (CVE-2024-52338, NEEDS_MORE_EVIDENCE offline; raise the floor to ≥ 17). pytest is dev-only. The minimum stack was scanned at its exact pins only. |

## 2. Security findings (`evidence/security/REPORT.md`)

**Verdicts:**
- 16 CONFIRMED.
- 3 REGRADED: SEC-003 P2 → **P1**; SEC-015 P2 → P3, as a documented limitation; SEC-018 suspected → **P1**.
- 2 PARTIALLY_CONFIRMED: PERF-002, PERF-007.
- 0 refuted.
- PERF-004 = SEC-015, and SEC-008 = AI-002. Each is counted once.

| ID | Severity | Reproduced behaviour |
|---|---|---|
| SEC-001 | **P1** | A forged `<dimension>` silently truncates. `A1:B2` loads 1 row of 5000 with no warning. `A1:A51` on a 2-column sheet loads (50, 1), dropping a column. With no dimension at all, a false `EmptyInputError` is raised. |
| SEC-002 | **P1** | xlsx decompression bomb: 106 KB → 295 MB RSS; 412 KB → 901 MB; a 1.2 MB file ends in a raw `MemoryError`, not a library limit error. The byte limit counts the compressed size. |
| SEC-003 | **P1** | A pivot with a two-column index builds the full Cartesian product. n=3 gives 9 rows, 6 of them fabricated NaN rows. n=900 gives 810,000 rows silently. n=3000 raises a raw `MemoryError`. `timeout_seconds` is ignored. |
| SEC-018 | **P1** | Parquet / Feather byte amplification, with no byte or field budget. Larger inputs end in `ArrowMemoryError`, mislabelled as `MalformedInputError`. |
| SEC-004 | P2 | XML is parsed whole before `max_records` applies (60 MB → 1.4 GB in the internal probe). Peak RSS was re-measured in `t04b_xml_rss`. |
| SEC-006 | P2 | `csv.field_size_limit` is mutated process-wide. After concurrent loads it was left at 10. |
| SEC-010 | P2 | Formula injection: `=`, `+`, `-`, `@` cells are written verbatim to CSV and Excel exports. |
| SEC-005, 007, 009, 011–014, 016, 017 | P3 | Field-length limits missing for some formats; a CSV time-of-check/time-of-use gap (simulated); terminal control characters printed by the CLI; `read_current` follows symlinks (a `/dev/zero` manifest → `MemoryError`); `publish_run` follows a planted symlink; a trailing newline accepted in names; a literal-only deserialisation tripwire; dataset text reaches the context (accepted); the manifest proves integrity, not authorship (accepted). |
| SEC-015 (= PERF-004) | P3, limitation | Deadlines are cooperative only. This is documented. |

**Related findings owned by other domains:**
- **NEW-TYPE-001, P1:** the join's projected-size guard is bypassed for bool-vs-int keys. 2,250,000 rows (180 MB) are materialised before the post-merge refusal.
- **TD-MYPY-002, P2 and blocking:** XML/YAML over the record limit raise a builtin `TypeError`.
- **TD-MYPY-003, P3:** YAML off-by-one.
- **Suspected, not reproduced:** on CPython 3.11, a supported version, `sqlite3.setconfig` is absent. The DEFENSIVE, TRUSTED_SCHEMA and load-extension hardening is then skipped silently. There was no 3.11 interpreter to reproduce it.

**Suspected risks still open:**
- xlsx bombs via `sharedStrings.xml`, and xls (xlrd) amplification, were not probed.
- The internal SECURITY_REVIEW cites line ranges in `yaml_table.py` and `offline.py` that go past the end of the file. This is an evidence-quality issue, not a runtime defect.

## 3. Privacy and AI context (§8; `evidence/p1_privacy_cli/REPORT.md`)

**Where `result_payload` sits:**
- No runtime module calls it.
- It is public, it is recommended by `limitations.md:209` and `api-guide.md:38`, and example 09 uses it.
- Its rows reach the AI context through three paths: the direct builder, the facade, and `build_multi_dataset_context(**sections)`.
- The only scrub is the exact-key `_redact_mapping`.

**Results by test:**

| Test (synthetic canaries) | Result |
|---|---|
| 24 column-name variants, including mixed case and three Arabic names | 7 redacted: exact `email`/`phone`/`ssn`, any case. **17 leak**: `mail`, `e_mail`, `E-Mail`, `Email Address`, `user_email`, `البريد الإلكتروني`, `mobile`, `msisdn`, `phone_number`, `الجوال`, `nid`, `national_id`, `NationalID`, `رقم الهوية`, `customer_name`, `notes`, `zz_field`. |
| Numeric phone / SSN / national-ID values | Leak even under the exact keys `phone` and `ssn`. Numbers are never redacted. |
| Nested dict / list / tuple cells | Leak, after being stringified. |
| Grouped producers (`group_aggregate`, `aggregate_by_period`, `compare_segments`) keyed on PII | Leak 4 of 4. |
| Dashboard export | Group-key PII is exported as series labels, 4 of 4 (NEW-PRIV-002, a claim gap). |
| CLI audit artifacts (default) | **No** text canary. Numeric min/max are present, and that is disclosed. |
| Run records | **No** values. Column names appear in error messages (by design). |
| Multi-dataset discovery | **No** key values. |
| Candidate → verified promotion | The generic builder mislabels candidates on 7 of 7 paths (AI-001). Discovery, the multi-dataset path and `promote_candidate_to_verified` are correct and explicit. Edge cases are in NEW-PRIV-001. |

**Recommended policy (§8.3):** exact-key redaction is **not enough**, and no PII detector is infallible.

1. **Primary control: a default-deny export allowlist.**
   - `result_payload(allow_columns=…)` exports numeric measures and declared period/metric columns only.
   - Every other cell is redacted.
   - The payload records `redaction_policy` and the redacted columns.
2. **Optional schema-aware column roles,** declared by the data owner: `identifier`, `personal`, `label`, `measure`.
3. **Controlled aggregation for labels:** digest labels, and suppression of groups with n < k.
4. **Defence in depth:** normalised, multilingual key and pattern redaction, labelled "best-effort" in the provenance.

## 4. Positive evidence (§13): what works

| Area | Result |
|---|---|
| SQLite injection | A hostile table name is refused or quoted safely. Views and `sqlite_master` are refused. The database is opened read-only (`mode=ro`, `query_only`); the file is unchanged and no journal is written. |
| Unsafe deserialisation / dynamic code | None in the package: no pickle, joblib or dill, no eval/exec, no `yaml.load`, no `shell=True`, no network code, no hard-coded credentials. |
| XML | expat (≥ 2.4.1) blocks billion-laughs and XXE; external DTDs are not fetched. This protection comes from the environment, not from library code. |
| YAML | The restricted parser refuses anchors and tags. PyYAML is not used. |
| Join explosion | Refused before the merge for same-type, mixed-object and float-vs-int keys. **Exception:** bool-vs-int (NEW-TYPE-001). |
| Multi-value limits | All four limits fire. The internal review had only assumed this. |
| Publication paths | Traversal, absolute, hidden, NUL and reserved names are refused. |
| Temporary storage | Mode 0700, removed after both completion and timeout. |
| Input paths | FIFO, `/dev/zero` and directory inputs are refused. |
| Optional dependencies | A missing optional dependency raises `MissingDependencyError` naming the extra. |
| JSON/JSONL record limits, CSV field length (single thread), Parquet footer row limit, honest-dimension xlsx with `max_rows` | All enforced. |
