# Privacy, AI context, CLI and architecture: verification (CTO-036 §6, §8, §12)

> **Integrator note.** The domain agent could not write this .md file because the harness refused it. The integrator saved the agent's returned report text here unchanged. The reproduction scripts, their `.out` outputs and `reconciliation.csv` in this folder are the agent's own files.

**Independence disclosure:**
- This review was done by Claude (Anthropic), the same model family as the implementer and the internal P14 auditor. It is a second reading with fresh reproduction scripts and fixtures.
- It is **not** independent of the implementer's model family. A reviewer from a different model family should re-check at least AI-001 and AI-002.

**Setup:**
- Runtime: frozen `14b4003`. The review worktree is `p14-independent-review` at `3460fa0`; the integrator verifies runtime equivalence.
- Python: the isolated review venv, CPython 3.12. Every script was run as `$PY -I <name>.py > <name>.out` under `ulimit -v 2000000` and `timeout`.
- Fixtures: synthetic only.
  - E-mail canaries use `*.canary@example.test`.
  - Phone numbers are `+000-555-*`.
  - IDs are `NID-CANARY-*` and `SSN-CANARY-*`.
- Oracles:
  - privacy: a plain substring search for each canary in the JSON the library emits;
  - truth classes: the payload's own per-entry `kind` and its `verified` / `candidates` lists;
  - architecture: Python `ast` walks over `aidatasetkit/` and the boundary test.
- No runtime file was modified.

## Scripts in this folder

| Script | Purpose |
|---|---|
| `p_priv_result_payload.py` | First probe: `result_payload` → context. Re-run; output unchanged. |
| `p_priv_matrix.py` | **The full §8 matrix:** 24 column-name variants; numeric, nested, list and tuple cells; four real producers; multi-dataset; the audit section; run records; the dashboard. |
| `p_result_payload_callers.py` | Every reference to `result_payload` / `_redact_mapping`, plus the runtime call sites. |
| `p_priv_audit.py` | CLI `audit` artifacts (audit.json, lineage.json, manifest.json, report.html) on data containing PII. Re-run. |
| `p_priv_dashboard_runrecord.py` | Dashboard export and facade run records on data containing PII. Re-run; output unchanged. |
| `p_ai001_relationships.py` | First AI-001 probe. Re-run; output unchanged. |
| `p_ai001_entrypoints.py` | AI-001 across **every** builder and entry point, `relationship_payload` edge cases, and `promote_candidate_to_verified`. |
| `p_cli_transform.py` | ARCH-001. Re-run; output unchanged. |
| `p_td_mypy002_records.py`, `p_td_mypy002_facade.py` | TD-MYPY-002 and its facade / run-record consequence. |
| `p_arch_misc.py` | ARCH-002 to 012, AI-003 to 006, AI-008, P13-F01 to 03. |
| `p_sec001_xlsx_dimension.py` | Its output was empty (0 bytes) and was re-run only so that it is no longer empty. **SEC-001 is graded by the security agent, not here.** Hand-off: forging `<dimension>` to `A1:B2` loads **1 of 5000 rows** with no warning, even under the default limits. |

---

## 1. `result_payload`: every caller and every place its rows can reach (§8.1)

**Where `result_payload` is referenced** (from `p_result_payload_callers.out`):
- It is defined at `aidatasetkit/evidence/agent_context.py:result_payload:77-114` and re-exported at `evidence/__init__.py:41,149`.
- **No runtime module calls it.** It is used in:
  - `examples/end_to_end/09_ai_context.py:25-26`;
  - `tests/unit/test_g12_w4_agent_context.py`, lines 69-136;
  - `tests/unit/test_api_guide.py:42`.
- `docs/limitations.md:209` and `docs/api-guide.md:38` **recommend** it as the way to give an AI context its numbers.

**How its output reaches a sink:** only when a caller passes it to `build_analytical_context`. That happens:
- directly;
- through `AIDataFacade.build_analytical_context` (`facade.py:826`);
- through `build_multi_dataset_context(**sections)` (`agent_context.py:262`).

On every one of these paths, the only scrubbing is `_redact_mapping` (`context_builder.py:130, 423-464`).

**What `result_payload` does with the cells:**
- It copies every column of `frame.head(200)` under the key `results`, keyed by the original column names, and also emits `result_columns`.
- `_json_cell` (`agent_context.py:52-66`) passes `int` and `str` through unchanged and turns NaN and inf into null. Anything else becomes `str(value)`, so a dict, list or tuple cell becomes its Python repr string.
- No cell is classified as sensitive, and `result_payload` itself redacts nothing.

| Sink | Does PII in a result table reach it? | Evidence |
|---|---|---|
| AI context: `build_analytical_context(<any section>=result_payload(r))` | **Yes.** 17 of the 24 column variants leak, in each of the 6 analytical sections. | matrix A1 |
| AI context through the facade | **Yes**, the same 17/24. | A2 |
| AI context through `build_multi_dataset_context(statistics=...)` | **Yes**, the same 17/24. | A3 |
| Real producers grouped by a PII column | **Yes, 4 of 4:** `group_aggregate` by `mail`, `aggregate_by_period` grouped by `الجوال`, and both segments of `compare_segments` on `mail`. | C1-C3 |
| The same producers without `result_payload` (`to_dict` only) | No, 0 of 4. `to_dict` carries evidence only (DEF-G12-003). | C2' |
| Facade run record | **No.** It records only `{"redact_values": ...}` and `serialized_bytes` (`facade.py:830-840`). The transform error messages tested (`parse_dates`, `map_categories`, `cast`) do not echo cell values. Column names in error messages are echoed: `nope.canary...` appears in the run record. | F; `p_priv_dashboard_runrecord.out` |
| Audit artifact, CLI `audit` with defaults | **No text canaries.** The numeric min and max of a salary column are present, which `docs/privacy.md` discloses ("a minimum and a maximum are real observations"). Passing `audit.json` into the context also leaks nothing. | `p_priv_audit.out`; E |
| Audit artifact with `--include-values` | Yes, by design. The flag is opt-in and documented. | `p_priv_audit.out` |
| Dashboard export (G12-09) | `result_payload` is not used. The dashboard copies result tables itself, and group-key values (e-mails, phones) are exported verbatim as `series` labels, 4 of 4. See NEW-PRIV-002. | C5; `p_priv_dashboard_runrecord.out` |
| Multi-dataset discovery over an e-mail join key | **No.** Only shapes and rates are emitted; key values do not appear. | D |

---

## 2. Findings

### AI-002: redaction is key-only, so `result_payload` tables reach the AI context in clear (P1). SEC-008 is a duplicate of it.

**Original claim:** redaction is exact-key only, numbers and tuples are never redacted, and `result_payload` rows sit under `results`, so PII passes through.

**Scripts:** `p_priv_matrix.py` (A1-A5, B, C1-C3) and `p_priv_result_payload.py`.

**Source:**
- `aidatasetkit/evidence/context_builder.py:_redact_mapping:423-464`:
  - it matches a fixed set of 14 keys (`str(key).lower() in sensitive_keys`) or a key ending in `_value`;
  - it replaces only `str` and `list` values, so numbers pass through `walk` unchanged;
  - it does not descend into tuples, or into lists inside lists.
- `evidence/agent_context.py:result_payload:77-114` and `_json_cell:52-66`.

**Expected:** with `redact_values=True` (the default, and recorded in the provenance), no raw personal value appears in `context.to_json()`.

**Actual**, column-name matrix A1 (the same in all 6 sections and through the facade and multi-dataset paths):
- **Redacted, 7:** `email`, `EMAIL`, `Email`, `phone`, `Phone`, `ssn`, `SSN`. Mixed case works for an *exact* key.
- **Leaked, 17:**
  - e-mail variants: `mail`, `e_mail`, `E-Mail`, `Email Address`, `user_email`, `البريد الإلكتروني`;
  - phone variants: `mobile`, `msisdn`, `phone_number`, `الجوال`;
  - ID variants: `nid`, `national_id`, `NationalID`, `رقم الهوية`;
  - others: `customer_name`, `notes` (an e-mail inside free text), and `zz_field` (an ID in an unrecognised field).

**Actual**, other cell shapes:
- **Numeric values (A4):** numeric `phone`, `ssn` and `nid` values leak, 3 of 3, even under the exact keys `phone` and `ssn`.
- **Nested cells (A5):** dict, list and tuple cells are stringified by `_json_cell` and then leak, 3 of 3.
- **Direct mappings (B):**
  - leaked: `Mail` inside a list of dicts, a tuple under `values`, a number under `phone`, and `الجوال`;
  - redacted: `EMAIL`, and `email` deep in a nested structure.
- **Column names** are always exported, in `result_columns` and as keys.

**Justification:**
- `redact_values=True` is presented as the privacy default: G9-08, the G9-R closure report (§Privacy), the G12-W4 report ("Privacy PASS"), and the provenance flag.
- The library's own recommended way to build an AI payload, `result_payload` (`limitations.md:209`), defeats that default whenever a key column is not literally one of the 14 names.
- The certification test `test_g12_w4_agent_context.py:96-127` passes only because no PII column ever enters a result table. The e-mails sit in the raw frames, and from those the multi-dataset path emits shapes only.
- "Best effort" is stated in `api-guide.md:89` and `G12_W4_REPORT.md:65`, but not in the provenance, not in `docs/privacy.md`, and not in G9-08.

**Capabilities:**
- **Direct failure:** **G12-10**, and **G9-08** on the analytical-context path.
- **Not failed:** G2-20 and G10-30; the audit-artifact path is verified (§4).
- **Downstream:** G12-13 (sections passed through `**sections`) and G9-01.

**Downstream impact:** a host that forwards the default context to an external LLM sends it e-mails, phone numbers, national IDs and names. That includes grouped results (C1-C3), the most common analytical shape.

**Verdict:** CONFIRMED. **P1, release-blocking YES.** SEC-008, graded P2 by the security review, has the same root cause and the same location. It is recorded as `duplicate_of=AI-002` and not counted twice.

**Smallest fix**, in two parts. The second part is the one that closes the leak.
1. `_redact_mapping`:
   - normalise keys (NFKC, casefold, strip non-alphanumerics) and match on tokens, Arabic tokens included;
   - descend into tuples and nested lists;
   - redact a value of any scalar type under a sensitive key;
   - record `redacted_paths` in the section's limitations.
2. `result_payload` gets `allow_columns`, an explicit allowlist.
   - By default it keeps only numeric, non-bool measure columns, plus the period and metric columns that the producer declares.
   - Every other cell becomes `"[redacted]"`, and the payload records `redacted_columns` and `redacted_cell_count`.
   - Rename the provenance field, or add `redaction_policy: "allowlist_v1"`, so that consumers know what is guaranteed.

**Independent acceptance criteria:**
- Re-run `p_priv_matrix.py` A1-A5, B and C1-C3. Every canary must be absent from `to_json()` on all 3 entry points.
- Numeric measures under non-sensitive names stay unchanged and keep their type.
- `allow_columns=["mail"]` deliberately admits that column again, and the payload records that it did.

### §8.3 Is exact-key redaction enough? No. The recommended policy

Key matching fails in both directions:
- **False negatives:** 17 of 24 realistic names leak, including all three Arabic names.
- **False positives:** AI-003 shows `values` and `*_value` keys destroying numeric aggregates.

No list of names can be complete, because column naming is open-ended and multilingual.

Value-pattern detection (regexes for e-mails, phone numbers and IDs) would catch more, but it is still fallible:
- national-ID formats differ by country;
- phone numbers look like amounts;
- names follow no pattern.

**PII detection must not be presented as infallible**, and none of the options below claims it.

Recommended controls, strongest first:

1. **An explicit export allowlist, default-deny. This is the primary control.**
   - The AI context carries result-table cells only for columns that are numeric measures, or that the caller or the producer declares safe (`allow_columns`, or the producer's declared metric and period columns).
   - Text and label cells are redacted unless they are allowed.
   - This fails closed against column names nobody anticipated.
2. **A schema-aware policy, as an optional input.** A `SchemaContract` / column-role declaration (`identifier`, `personal`, `label`, `measure`) drives the allowlist. The roles are declared by the data owner, not guessed.
3. **Controlled aggregation for labels.** When group keys must be shown:
   - emit them as `LabelRef` digests with counts;
   - suppress groups with `n < k`, for example k=5. A group of one *is* a record;
   - repeat the `privacy.md` warning that digests can be guessed.
4. **Key and pattern redaction kept only as defence in depth.** Normalised keys plus Arabic tokens, values of any type, recursion into tuples. Report it as "best-effort" in the provenance.

### AI-001: the generic builder labels candidate relationships `verified_relationship` (P1)

**Original claim:** `_DEFAULT_KIND["relationships"] = VERIFIED_RELATIONSHIP` is applied without looking at the payload.

**Scripts:** `p_ai001_entrypoints.py` and `p_ai001_relationships.py`.

**Source:** `evidence/context_builder.py:59` (the default table) and `_initial_section:301`, where `kind = kind_overrides.get(key, _DEFAULT_KIND[key])`.

**Expected:** a section whose payload holds only `candidate_relationship` entries must not be labelled verified.

**Actual:** every one of the 7 generic-builder paths gives **`verified_relationship`**:

| Payload passed to `relationships=` | Entry point |
|---|---|
| `DiscoveryReport` | generic builder |
| `DiscoveryReport.to_dict()` | generic builder |
| `{"candidates": [...]}` | generic builder |
| the library's own candidates-only `relationship_payload(...)[0]` | generic builder |
| `{}`, an empty payload | generic builder |
| `DiscoveryReport` | `facade.build_analytical_context` |
| `facade.discover_relationships(...)` | `facade.build_analytical_context` |

These paths behave correctly:
- `build_multi_dataset_context` and `facade.build_multi_dataset_context` give `candidate_relationship`.
- The multi-dataset path owns the kind: a caller override of `verified_relationship` is ignored there, and the section stays `candidate_relationship`.

**Not silently promoted anywhere else (verified):**
- `discover_relationships` emits only `candidate_relationship`, and the candidate dataclass is frozen (`FrozenInstanceError`).
- `promote_candidate_to_verified` (`contracts/discovery.py:351-373`) is explicit, not silent:
  - it returns an enum;
  - it runs `validate_relationship`;
  - it never changes the candidate.
- One caveat: a caller-supplied `MANY_TO_MANY`, or an inferred many-to-many on M:N data, also yields `verified_relationship`, because the declared contract is satisfied. That means "verified as M:N", not "safe to join". G7-09 still refuses M:N aggregation.
- `relationship_payload` suppresses candidates for declared pairs. Two edge cases are mislabelled; see NEW-PRIV-001.

**Justification:**
- The truth class is the machine-readable contract that an agent acts on.
- The library's own truth note, "Candidate relationships are not verified joins", is contradicted on 7 of the 9 entry-point variants tested.

**Capabilities:**
- The defect sits in the G9-R generic builder. It breaks the G9-01 truth-class sub-claim in the G9 seal, "truth kinds retained".
- G7-08 (discovery) is verified as candidate-only; it is affected only as a downstream consumer.
- G12-13 is verified.
- **G9-06 is not affected:** it covers `FindingEvidence` references in the audit artifact. The internal audit's mapping of AI-001 to G9-06 is wrong.

**Verdict:** CONFIRMED. **P1, release-blocking YES.** The root cause is one line, but the consequence is serious: joins on unvalidated keys.

**Smallest fix:**
- Infer the kind from the payload:
  - any entry with `kind == candidate_relationship`, or a non-empty `candidates` list, gives `candidate_relationship`; it gives `mixed` if verified entries are present too;
  - only a `relationship_payload`-shaped `verified` list, with no candidates and no rejections, gives verified;
  - anything else gives `insufficient_evidence`.
- Refuse `section_kind={"relationships": "verified_relationship"}` unless the payload proves it. This overlaps AI-006.

**Acceptance:** each of the 7 failing rows in `p_ai001_entrypoints.out` yields `candidate_relationship`, or `insufficient_evidence` for `{}`. The multi-dataset rows stay unchanged.

### ARCH-001: CLI `transform` always fails (P1 → P2, release-blocking)

**Scripts:** `p_cli_transform.py`.

**Source:** `aidatasetkit/cli/main.py:_transform:817-818`. `load_table()` returns a `LoadedTable`, but `TransformPipeline.run` requires a DataFrame.

**Expected:** rc 0, an output CSV, and the lineage JSON.

**Actual:** rc 1, `ValidationError: TransformPipeline.run requires a DataFrame.`, for both recipes tried (`drop_columns` and `rename_columns`). Passing `.frame` directly works (`DataFrame OK ['a']`).

**Justification:**
- The command is documented (`api-guide.md:39`, `G3_W5_INTEGRATION_CLOSURE_REPORT.md:59`) and approved (`G3_FINAL_CERTIFICATION_SEAL.md:38`), yet it is 100% non-functional and untested.
- It fails closed with a domain error: no wrong data is written and no secret is exposed. That is why it is P2 rather than P1.
- It stays release-blocking because a certified, documented command does not work at all.

**Capabilities:** G3-17 (transform lineage via the CLI) is an optional path with a defect. The Python lineage API works. The G3 seal's CLI claim is false.

**Verdict:** REGRADED to **P2, release-blocking YES.**

**Fix:** `load_table(path).frame`.

**Acceptance:**
- A CLI integration test runs `transform` on a CSV with a valid recipe. It returns rc 0, and the output contents and the lineage JSON are asserted.
- An invalid recipe gives rc 1 with a domain error.

### TD-MYPY-002: a record-limit refusal in XML/YAML crashes with `TypeError` (P1 → P2, release-blocking)

**Scripts:** `p_td_mypy002_records.py` and `p_td_mypy002_facade.py`.

**Source:** `ingestion/xml_table.py:60-62` and `ingestion/yaml_table.py:77-79` call `RecordLimitError(msg)` without the four required keyword-only arguments (`ResourceLimitError.__init__` in `core/exceptions.py`).

**Expected:** a `RecordLimitError`, which is an `AIDatasetKitError` and a `LibraryResourceLimitError`, exactly as the JSON reader raises.

**Actual:**
- XML and YAML raise a builtin `TypeError`, which cannot be caught as `AIDatasetKitError`.
- Through the CLI it maps to `InternalError` (`cli/main.py:362-369`).
- `facade.load` records no failure at all. The run record stays empty even for the JSON refusal.
- At exactly the limit (5 of 5) the load works.
- The CLI has no `--max-records` flag, so the CLI path is reached only at the default of 1,000,000 records. That path was not run, to stay within the resource bound.

**Justification:** the gate still blocks, so no over-limit data is loaded. What breaks is G10-14's *error contract*, for 2 formats.

**Capabilities:**
- **G10-14 is directly failed** for XML and YAML.
- G1-10, G1-11 and G1-26 still enforce the limit, but lose the structured refusal.

**Verdict:** REGRADED to **P2, release-blocking YES.** It directly fails a certified criterion, and the fix is trivial.

**Fix:** pass `limit_name="max_records"`, `configured_limit`, `observed_value` and `input_kind`, as the JSON reader does.

**Acceptance:** a 3-record XML file and a 3-record YAML file with `max_records=2` each raise `RecordLimitError` with `limit_name=="max_records"`, `configured_limit==2` and `code=="INGESTION_RESOURCE_LIMIT"`.

### P2 and P3 findings (all scripted in `p_arch_misc.py` unless noted)

| ID | Reproduced fact (actual) | Source | Verdict / severity |
|---|---|---|---|
| ARCH-002 | The package has 187 `raise ValueError` and 2 `raise TypeError` (39 of them in `transform/types.py`). `facade.aggregate_by_period(frequency="M")` raises a `ValueError` that is not an `AIDatasetKitError`. `ValidationError` does not subclass `ValueError`. The CLI maps builtin errors to `InternalError` (`cli/main.py:362-369`). | as listed | CONFIRMED, P2, not blocking |
| ARCH-003 | After 1 successful `aggregate_by_period`, 1 failed one and 1 `discover_relationships`, the run record holds 0 operations. Only 7 of the 72 public facade methods call a `_record_*` helper, and `facade.load` records only successes, so refusals are missing. However, the G10-05 matrix row scopes the record to "load/profile/quality/transform/join/context", so the certified criterion holds as scoped. | `facade.py:846-893` | REGRADED to P3, not blocking. Fix: a coverage declaration in RunRecord, plus failure recording for `load`. |
| ARCH-004 | `AIDataFacade()` raises `SchemaError`. There are 41 public `(**kwargs) -> Any` delegates; the internal count of 35 covered only lines 519-816. The facade is 1784 lines long. | `facade.py` | CONFIRMED, P3 |
| ARCH-005 | `_require_frame` is defined 6 times, `_unique_names` 5 times and `_jsonable` 3 times. Infinity is handled three different ways: `dashboard._cell` raises `ValidationError`, `_json_cell` returns `None`, and `canonical` raises `SerializationError`. | as listed | CONFIRMED, P3 |
| ARCH-006 | `ContextResourceLimitError(message, limit_name, limit_value, actual_value)` has no `code` and no `configured_limit`, while the other 12 subclasses use `configured_limit` / `observed_value`. The base class `LibraryResourceLimitError` has no constructor. | `core/exceptions.py:320-340` | CONFIRMED, P3 |
| ARCH-007 | There are 13 imports from `aidatasetkit.evidence` in `transform/` and `trends/`, and importing `evidence.fingerprint` loads 6 packages. The layer numbers allow this (both are layer 4), but the prose at `test_architecture_boundaries.py:59` contradicts it. | as listed | CONFIRMED, P3 |
| ARCH-008 | The boundary test declares `"datasets": 1`, but `aidatasetkit/datasets` does not exist. None of the 102 `FORBIDDEN_PAIRS` names `segmentation`, `contracts`, `security`, `schemas` or `benchmark`, and `("ingestion","evidence")` is missing. | `test_architecture_boundaries.py:48,81` | CONFIRMED, P3 |
| ARCH-009 | `.groupby` reductions are spread across 11 runtime files. Whether their results diverge belongs to the numeric domain and is not claimed here. | AST count | CONFIRMED, P3 |
| ARCH-010 | 18 functions are 120 lines or longer. The largest are `validate_relationship` (317), `backtest_forecast` (254), `_audit` (235) and `aggregate_by_period` (223). | AST | CONFIRMED, P3 |
| ARCH-011 | `build_analytical_context(statistics={1:'a','1':'b'})` and `canonical(...)` both produce `{'1':'b'}` with no error. | `evidence/serialization.py:118-122` | CONFIRMED, P3 |
| ARCH-012 | `evidence/types.py` is 1138 lines and `benchmark/cases.py` 1321 lines. Both are cohesive. | — | CONFIRMED as an accepted limitation, tracked only. P3, not blocking. |
| AI-003 | `{"histogram":{"values":[1.0,2.0,3.0]},"min_value":"2024-01-01"}` becomes `["[redacted]"×3]` and `"[redacted]"`, with the section limitations left as `()`. `max_value` 9.5, a number, survives. | `context_builder.py:448-457` | CONFIRMED, P2, not blocking. Fix together with AI-002. |
| AI-004 | The full context is 3963 bytes and is 2758 bytes without `temporal`. With a budget of 3058, **both** `statistics` and `temporal` are omitted (result: 2432 bytes), although dropping `temporal` alone would fit. | `context_builder.py:202-229` | CONFIRMED, P3 |
| AI-005 | An empty context is 1853 bytes. `ContextLimits(1024)` and `ContextLimits(1500)` are accepted but then always raise `ContextResourceLimitError`. `ContextLimits(1023)` raises a bare `ValueError`. | `context_types.py:104` | CONFIRMED, P3 |
| AI-006 | A `forecasts` section with `section_kind={"forecasts":"observed_fact"}` is emitted as `observed_fact`. The generic builder likewise accepts `verified_relationship` for candidates. | `context_builder.py:111-113,301` | CONFIRMED, P3. It must be fixed together with AI-001, or the AI-001 fix can be bypassed. |
| AI-008 | An injection string used as a key is emitted verbatim. Both truth notes are present, and the library makes no external calls. | whole context | CONFIRMED as an accepted, documented limitation. P3, not blocking. Doc action: add a "wrap as data" note to `docs/privacy.md`. |
| P13-F01 | The same as ARCH-004: the constructor requires `target`. | — | duplicate_of ARCH-004 |
| P13-F02 | The same as ARCH-006. | — | duplicate_of ARCH-006 |
| P13-F03 | `build_dashboard`, `export_dashboard_json`, `panel_from_temporal`, `export_csv`, `export_excel` and `write_markdown_report` are all absent from `aidatasetkit.visualization`, by both `hasattr` and `__all__`. | `visualization/__init__.py` | CONFIRMED, P3 |

### NEW-PRIV-001: `relationship_payload` mislabels vacuous and rejected-only outcomes (P3)

**Script:** `p_ai001_entrypoints.py`.

**Source:** `evidence/agent_context.py:relationship_payload:187-234`.

**Actual vs expected:**

| Case | Actual kind | Expected kind | Why |
|---|---|---|---|
| A declared 1:1 contract on two **empty** frames | **`verified_relationship`**: it validates as `EMPTY_VALID`, which counts as verified | `insufficient_evidence` | Zero rows cannot verify a relationship. |
| A single declared contract that fails validation | **`mixed`** | `insufficient_evidence`, or some non-verified kind | "mixed" implies that some verified content is present, and there is none. |

The G12-W4 claim "never verified when any candidate or rejection is present" still holds.

**Capabilities:** G12-13, an edge case on an optional path.

**Severity / blocking:** P3, not release-blocking.

**Fix:** map `EMPTY_VALID` to `insufficient_evidence`, and map rejected-only to `insufficient_evidence`.

**Acceptance:** both cases above give `insufficient_evidence`.

### NEW-PRIV-002: the dashboard's "privacy-safe default" claim is overstated for group keys (P3)

**Scripts:** `p_priv_matrix.py` (C5) and `p_priv_dashboard_runrecord.py`.

**Source:** `visualization/dashboard.py:_panel:146-185`. `panel_from_temporal:188-202` and `panel_from_financial` export `series=groups[0]` automatically.

**Claim:** `G12_W3_REPORT.md:26` says "Privacy-safe default: only declared columns exported (an e-mail column never appears)".

**Actual:**
- A temporal result grouped by `الجوال` exports all 4 phone numbers verbatim as series labels, through the **public** builder.
- There is no allowlist, no digest and no minimum-group-size control.
- Showing group labels is *by design*. The defect is that the privacy claim does not say so.

**Capabilities:** G12-09. This is a documentation and claim gap; its "copies computed results" criterion holds.

**Severity / blocking:** P3, not release-blocking.

**Fix:** either an optional `label_policy="digest"|"clear"` together with `min_group_size`, or a corrected claim in the G12-W3 report and the docs.

**Acceptance:** C5 shows no phone number under `label_policy="digest"`, or the docs state that group labels are exported in clear.

---

## 3. Capability impact (§7, §8.5)

These are proposals only. The authoritative register is not changed.

| Capability | Classification | Basis |
|---|---|---|
| **G12-10** AI-ready context (`result_payload`) | **Direct failed acceptance criterion. SUSPENSION_RECOMMENDED**, upholding the CTO suspension. | AI-002: 17 of 24 PII variants, numeric IDs and grouped results leak under the default. |
| **G9-08** Raw sensitive data excluded by default | **Direct failure on the analytical-context path. SUSPENSION_RECOMMENDED**, or narrow the row to the audit artifact. | AI-002. The audit-artifact half verifies: the CLI audit and the `audit=` section leak no text canaries. |
| **G10-14** Common base for resource-limit errors | **Direct failure for XML and YAML** (a `TypeError` instead of `RecordLimitError`). FAILED until the one-line fix. | TD-MYPY-002 |
| G9-01 (G9-R generic builder, truth classes) | Affected component. The G9 seal's truth-class sub-claim is false for `relationships`. CTO ruling needed on whether that sub-claim is mandatory for G9-01. | AI-001, AI-006 |
| G9-06 Evidence references (FindingEvidence) | **Not affected.** VERIFIED for this domain. The internal mapping of AI-001 to G9-06 is wrong. | — |
| G7-08 Relationship discovery | **VERIFIED.** Candidate-only, frozen, never joins automatically. Affected only as a downstream consumer of the AI-001 mislabel. | `p_ai001_entrypoints.out` |
| G12-13 Several datasets safely | **VERIFIED**, with an edge case on an optional path (NEW-PRIV-001). Sections passed through `**sections` inherit AI-002. | — |
| G2-20 Evidence payload with redaction | **VERIFIED.** Not affected by AI-002; the internal mapping was wrong. With this review's fixtures, default audit artifacts leak no text canaries. | `p_priv_audit.out`, E |
| G10-30 AuditBuilder value redaction | VERIFIED, on the audit-artifact path. | the same |
| G3-17 Transformation lineage | Optional path with a defect: the CLI `transform` surface is dead (ARCH-001). The Python API works. | ARCH-001 |
| G10-16 Internal-error classification | Affected: user parameter errors raised as builtin exceptions are reported as `InternalError`. | ARCH-002 |
| G10-05 Run records | VERIFIED as scoped. Its coverage is narrower than users would expect (ARCH-003). | — |
| G12-09 Dashboard | A gap in the documented claim (NEW-PRIV-002). The criterion holds. | — |

## 4. Verified correct

- **CLI audit artifacts.** With the defaults, no text canary (e-mail, national ID, category, free text) appears in audit.json, lineage.json, manifest.json or report.html.
  - Only numeric min, max and mean appear, and `docs/privacy.md` discloses that.
  - `--include-values` exposes values, as documented.
- **Multi-dataset context.** It emits only dataset shapes and discovery rates. The values of an e-mail join key do not appear.
- **Facade run records.** They do not store context payloads.
  - The error messages of `parse_dates`, `map_categories` and `cast` do not echo cell values.
  - Transform predicate literals are recorded as `{"redacted": true}`.
- **Case-insensitive redaction of exact keys works.**
  - `EMAIL`, `Email`, `Phone` and `SSN` are redacted.
  - A deeply nested `email` key is redacted.
  - A column literally named `value` (multi-value frequencies) is redacted.
- **Truth-class ownership in `build_multi_dataset_context`.**
  - The payload decides the kind, and a caller override cannot force verified.
  - Declared pairs suppress the matching candidates.
- **Discovery and promotion.**
  - `discover_relationships` never emits a verified kind.
  - `promote_candidate_to_verified` is explicit, validates, and does not change the candidate.
- **Byte accounting.**
  - The empty-context size is stable, at 1853 bytes.
  - `canonical` refuses inf.

## 5. Suspected risks (not reproduced as defects)

- **Column names are always emitted**, in `result_columns` and as keys.
  - A column name can itself be disclosive, or an injection vector.
  - `docs/privacy.md` discloses this for audit artifacts, but not for the AI context.
- **Small-group disclosure.**
  - An aggregated result with n=1 groups, for example a sum per customer, is a record in disguise.
  - No minimum-group-size control exists anywhere.
  - Not tested as a defect, because no capability claims k-anonymity.
- **Error messages echo column names into run records** (`nope.canary...`). Column names are disclosed by design, so this is not graded.
- **PII found only by value pattern** (e-mails in free text, IDs in unrecognised fields) cannot be guaranteed caught by any detector. Only the allowlist recommended in §8.3 fails closed.
- **SEC-001 hand-off:** `p_sec001_xlsx_dimension.out` shows rows silently truncated from 5000 to 1 when the dimension is forged to `A1:B2`. It is left to the security agent.
