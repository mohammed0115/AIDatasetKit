# R1-B: Privacy and truth classification (CTO-037 §12-§17)

**Branch:** `r1b-privacy-truth` (worktree `AIDatasetKit-r1b`), baseline `29a0f99`.
**Author:** Claude (Anthropic), the same model family as the implementer and both audits. CTO-037 §1 still requires a review by a different model family or a qualified human before release.
**Evidence folder:** `docs/evidence/remediation/R1_B/` (`baseline_failures.out`, `tests_after.out`, `ruff.out`, `mypy_ratchet.out`, `probes/*.after.out`).

## Top-line

- **New release-blocking-class finding, fixed in this branch: NEW-PRIV-003.** Group and segment labels reached the default AI context through a producer's own `to_dict()`, with no `result_payload` involved. On baseline, `build_analytical_context(temporal=financial_trend(..., group_by=[...]))` leaked 3 of 3 client labels and `comparisons=compare_segments(...)` leaked 2 of 2 segment labels (`probes/r1b_new_priv_003_producer_to_dict.before.out`). After the fix: 0 of 3 and 0 of 2. The audit's C2' check covered only `TemporalResult`, whose `to_dict()` carries no rows.
- **Every original canary of `p_priv_matrix.py` (A1-A5, B, C1-C5, D, E, F) is absent** on all three entry points. The fresh adversarial fixtures pass as well.
- **AI-001: all 9 entry-point variants now give `candidate_relationship`**, or `insufficient_evidence` for `{}`. A caller override can no longer reach `verified_relationship` without validated evidence.
- **No schema version changed.** Context 1.0, audit 1.6 and run-record 1.0 are unchanged, and the existing schema tests pass. All additions sit in existing extensible slots: payload fields, section `limitations` and `provenance`.
- **Two existing test assertions were changed** because they encoded the defects being fixed. Those files are outside my ownership: see §8, coordination requests.

## 1. Findings, root causes and fixes

| ID | Root cause | Fix (file:function) | Status |
|---|---|---|---|
| **AI-002 / SEC-008** (P1) | Exact-key redaction was the only control. `result_payload` copied every cell. | **Primary control:** a default-deny column policy, `context_builder.py:ResultTablePolicy` / `export_result_table`, used by `agent_context.py:result_payload` and by `build_analytical_context` for producer objects (`_producer_payload`). **Secondary control:** `_redact_mapping` rewritten as defence in depth. | Fixed; residuals in §6 |
| **AI-003** (P2) | `values` and `*_value` keys replaced every list item, numbers included, and nothing was recorded. | Value keys now redact text only, and numbers survive. Each redaction is listed in the section `limitations`. | Fixed |
| **AI-001** (P1) | `_DEFAULT_KIND["relationships"] = VERIFIED_RELATIONSHIP` was applied without looking at the payload. | `context_builder.py:derive_relationship_kind`: the kind comes from evidence on every entry point. `relationship_payload` and `build_multi_dataset_context` use the same function (DRY). The default kind for an absent section is `insufficient_evidence`. | Fixed |
| **AI-006** (P3) | `section_kind` overrides were applied unconditionally. | `context_builder.py:_resolve_kind` with a per-section allowlist `_ALLOWED_OVERRIDES`. A refused override keeps the evidence-derived kind and records `truth_class_override_refused: ...` in the section `limitations`. | Fixed |
| **NEW-PRIV-001** (P3) | `EMPTY_VALID` counted as verified, and rejected-only gave `mixed`. | `relationship_payload` files `EMPTY_VALID` under a new `unverifiable` list. Kind derivation: rejected-only or vacuous-only gives `insufficient_evidence`. | Fixed |
| **NEW-NUMOTHER-003** (P3) | `non_finite_cells` counted infinities but not NaN. | `export_result_table` counts NaN and ±inf, as the docstring says. | Fixed |
| **TD-MYPY-004** (P2) | A bare parenthesised f-string was passed as `limitations`. | Late omission now passes a 1-tuple. `context_types.py:_require_string_tuple` validates `ContextSection.limitations` and `AnalyticalContext.limitations/warnings/truth_notes`. `build_analytical_context` refuses a `str` for `limitations` or `warnings` with `ValidationError`. | Fixed (mypy row gone) |
| **NEW-PRIV-002** (P3 → reassessed **P2**) | Dashboard group and category labels were exported verbatim, while the docs claimed "privacy-safe default". | `dashboard.py:_panel` and the builders take `label_policy="digest"` (default) or `"clear"`. Series values, frequency categories and groups, and any non-numeric column that is not declared structural are exported as `sha256:` digests. Grouped financial notes (`label\|period`) are digested too. Each panel records `privacy`. Docs corrected. | Fixed |
| **NEW-PRIV-003** (new, P1-class) | Producer `to_dict()` embeds group labels: financial `periods` rows, `label\|period` notes, `compare_segments` `parameters.segment_a/b`, multi-value `denominators` keys. | `_producer_payload` and `scrub_evidence`: values hidden by the table policy are replaced wherever the evidence repeats them, matched by column key and by value, including `\|`-joined notes. | Fixed |

### Design of the default-deny table policy (`RESULT_TABLE_POLICY = "default_deny_v1"`)

The precedence is: caller > producer declaration > inference.

**1. Caller decisions:**
- `allow_columns` gives `clear:caller_allowed`.
- `column_roles` maps a column to `measure`, `period`, `label`, `identifier` or `personal`. `measure` and `period` export in clear, `label` follows `label_policy`, and `identifier` and `personal` are redacted.
- Unknown columns or roles raise `ValidationError`.

**2. Producer declarations.** These come from attributes the producer exposes, not guesses:
- `period_column` and `aggregation.period_column` are periods;
- `group_columns`, `group_column` and pipeline `group_by` are labels;
- for `compare_segments`, `metric`, `statistic`, the `*_status` columns, `kind` and `weighted` are structural, and `segment_a` and `segment_b` are labels;
- for multi-value frequencies, `value` is a label.

**3. Inference, which fails closed:**
- a personal-like name gives `redacted:personal_name`;
- a non-numeric column gives `redacted:non_numeric`, so text is never exported by inference;
- an identifier-like name gives `redacted:identifier_name`;
- code-like numbers give `redacted:numeric_code`: all values integral with 8 or more digits, or an integer column of 10 or more rows whose values are all distinct and share one width of 4 or more digits;
- anything else gives `clear:measure`. Booleans count as measures.

**Labels.** `label_policy` is `"digest"` (default), `"redact"` or `"clear"`. A digest is `sha256:` followed by 32 hex characters of `"{type}:{value}"`, the same form as the audit artifact's value digests.

**Disclosure.** Every payload carries `result_privacy`:
- `policy`;
- `column_treatment` for each column;
- `allowed_columns` and `label_policy`;
- `redacted_columns` and `digested_columns`;
- the redacted and digested cell counts;
- `evidence_values_replaced`;
- a best-effort note.

`provenance.redaction_policy` is `"default_deny_v1+best_effort_keys_patterns_v2"`, or `"none"` when `redact_values=False`.

**Defence in depth (`best_effort_keys_patterns_v2`):**
- **Key normalisation:** NFKC; removal of Cf, Mn, Me and Cc characters (zero-width, bidi, diacritics); camelCase and kebab-case split; casefold; Arabic letter folding and tatweel removal; the article ال stripped.
- **Token rules:** English and Arabic personal tokens, glued forms (`phonenumber`, `customerid`, ...), name and id combinations with person words, and credential keys.
- **Under personal or raw keys:** every leaf of any type is redacted.
- **Under value keys:** text is redacted and numbers are kept.
- **Anywhere:** e-mail and phone/ID-like value patterns are redacted, and so are mapping keys that match them.
- **Shapes:** tuples and nested lists are walked.
- **Caller trust:** columns the caller explicitly cleared in `result_privacy` are trusted.
- **Disclosure:** each section's `limitations` gets one line listing the redacted paths with counts, capped at 20 paths.

## 2. Tests

**New file:** `tests/unit/test_r1b_privacy_truth.py`, 50 tests.

**Coverage:**
- p_priv_matrix A1 (6 sections), A2, A3 (generic and facade multi), A4, A5, B, C1, C2 (with and without `result_payload`), C3, and financial grouped evidence.
- **Fresh variants:** 28 names (camelCase, kebab-case, zero-width, ZWNJ, word-joiner, RLM, full-width, tatweel, Arabic synonyms, passport, IBAN, iqama, names, address, DOB) through the generic, facade and multi entry points, and as direct mappings. Also numeric IDs in object and neutral columns, high-cardinality codes, 12-level nested structures, lists of lists, PII mapping keys, pattern-free labels, and numeric group labels.
- **Positive:** safe numeric aggregates (float, int, bool, NaN, `a_value`, `values`) are equal in value and type to the pandas frame; AI-003; `compare_segments` values; `allow_columns` and `column_roles`; label policies; redaction disclosure; the mapping passthrough is unchanged; the byte budget holds.
- **Truth classes:**
  - all 9 entry-point variants;
  - overrides `verified_relationship`, `mixed` and `observed_fact` on each entry point;
  - forecasts → `observed_fact` refused;
  - downgrades honoured;
  - validated verified via a report object, `to_dict` and `relationship_payload`;
  - a forged "verified" is not evidence;
  - mixed and rejected-only;
  - NEW-PRIV-001 empty frames;
  - an absent section is not verified.
- **TD-MYPY-004:** str refused; a budget sweep checks 1-tuple omission notes and schema validity.
- **NEW-NUMOTHER-003.**
- **Dashboard:** temporal, financial, frequency, the private table panel, and comparison metric names kept.

**Canaries:** asserted only through `_assert_absent` / `_assert_present`, which report labels and never values (`__tracebackhide__`). Evidence runs use `--tb=line`. `baseline_failures.out` and `tests_after.out` contain no canary value.

**Baseline (`29a0f99`):**
- 43 failed, 4 passed on the first 47 tests.
- 3 tests added later failed against a `git archive` copy of the baseline runtime (addendum in `baseline_failures.out`).
- The 4 that passed on baseline are positive or compatibility guards: `compare_segments` values survive, the mapping passthrough is unchanged, the budget holds, and downgrades are honoured.

**After:** 50 of 50 pass.

**Targeted run (`tests_after.out`):**
- **Scope:** the new file; G9-R; G12-W3 and G12-W4; the API guide; the facade; three G10 security files; architecture boundaries; the evidence artifact; packaging; examples 07 and 09 plus public-import checks.
- **Result:** 612 passed, 1 failed.
- **The one failure is environmental:** `test_packaging.py::test_it_is_the_alpha_we_are_releasing` reports `__version__ == "0.0.0+unknown"` because the dependency-only venv has no installed `aidatasetkit` metadata. It is unrelated to R1-B.

## 3. Probes (before → after)

Before: frozen `docs/audit/.../*.out`. After: `R1_B/probes/*.after.out`. No file under `docs/audit/` was modified.

| Probe | Before | After |
|---|---|---|
| p_priv_matrix A1 (×6 sections), A2, A3 | 17/24 leaked | **0/24** |
| A4 numeric / A5 nested / B direct | 3/3, 3/3, 4/6 | **0/3, 0/3, 0/6** |
| C1 / C2 / C3 / C5 | 4/4, 4/4, both, 4/4 | **0, 0, none, 0** |
| p_ai001_entrypoints: 7 generic paths | `verified_relationship` | `candidate_relationship`, or `insufficient_evidence` for `{}` |
| rejected-only / empty frames | `mixed` / `verified_relationship` | `insufficient_evidence` / `insufficient_evidence` (*) |
| p_arch_misc AI-003 | values → `[redacted]`×3, limitations `()` | values kept; 1 redaction listed |
| p_arch_misc AI-006 | `observed_fact` | `forecast_estimate` |
| p_priv_dashboard_runrecord (table / frequency / series) | True / True / True | **False / False / False** |
| probe_td004 | 66 one-character items | 1 item; omission sets unchanged |
| p_priv_audit, E, F, D | no text canaries | unchanged (no text canaries) |
| r1b_new_priv_003 (new) | 3/3, 2/2 | 0/3, 0/2 |

(*) The frozen probe's empty-frame print line indexes `verified[0]` or `rejected[0]`. A vacuous result now sits in `unverifiable`, so that line raises `IndexError` after the kind has been computed. `probes/r1b_new_priv_001_empty_frames.py` reproduces the case: `insufficient_evidence` on `relationship_payload`, the generic builder and the multi entry point, and an override is refused.

The `p_priv_dashboard_runrecord` and `p_priv_audit` after-outputs reprint synthetic canary strings exactly as the frozen audit outputs do. That is the audit probes' own design; they were not edited.

## 4. Compatibility changes

All are additive, or deliberate tightenings of a defect.

**`result_payload`:**
- New keyword arguments `allow_columns`, `column_roles` and `label_policy`, and a new key `result_privacy`.
- Non-measure cells are now `[redacted]` or digests by default.
- `evidence` is scrubbed of hidden values.
- `non_finite_cells` now also counts NaN.
- The mapping passthrough is unchanged.

**`build_analytical_context`:**
- `limitations` and `warnings` must be sequences of strings.
- The `relationships` kind is derived from evidence, and an absent section is `insufficient_evidence` (it was `verified_relationship`).
- Unsupported overrides are refused (not raised) and recorded.
- New `provenance.redaction_policy`.
- Producer objects that carry a table get their evidence scrubbed.
- More keys and values are redacted, and redactions are listed in the section `limitations`.

**`build_multi_dataset_context`:** a caller `section_kind["relationships"]` is no longer silently overwritten. It goes through the same refusal rule, so a downgrade is honoured and an upgrade is refused and recorded.

**`relationship_payload`:** new `unverifiable` list and a new note. Rejected-only gives `insufficient_evidence`.

**Dashboard:**
- `label_policy` on `_panel`, `panel_from_temporal`, `panel_from_financial` and `panel_from_frequencies`.
- New `DashboardPanel.privacy` field, exported in the panel JSON.
- Label values are digests by default.
- `LABEL_POLICIES` is exported.
- Dashboard schema stays 1.0 (additive key).

**Context size:** the empty context grew from 1853 to 1919 bytes because of `redaction_policy`. Every test budget still holds, and late omission still works.

**`agent_context`:** keeps `_json_cell` and `_result_frame` as aliases, for callers and the audit probe `p_arch_misc.py`.

## 5. mypy

`scripts/mypy_ratchet.py`: 111 errors, against a baseline of 112. It reports 0 new errors and 1 fixed: the TD-MYPY-004 `[arg-type]` in `context_builder.py`. `--update` was not run.

## 6. Remaining limitations (honest)

- **Mappings the caller builds** are protected only by best-effort key and pattern redaction. Free text under a neutral key leaks: for example `p_priv_result_payload` key `x` under `results`. So does a numeric ID under a neutral name. Only `result_payload` and producer objects are default-deny.
- **Column names** are always exported (`result_columns`, row keys, redaction notes).
- **Digests are guessable** for small domains.
- **No minimum group size** (k-anonymity) anywhere.
- **Name-based false positives fail closed.** Measures such as `phone_calls`, `automobile_sales`, `login_count` or `address_count` are redacted until declared. Integral measures whose values all have 8 or more digits are also redacted.
- **Evidence value matching:**
  - Short hidden label values (for example a segment named `n`) are matched exactly against evidence strings, so an unrelated evidence string equal to that label is also replaced. This is over-redaction, never a leak.
  - Numbers below 10^7 are matched only by column key, never by value.
- **Raw `_panel(kind="table")`** now digests undeclared text columns. Dashboard titles and notes supplied by the caller are exported verbatim.
- **An injection string that contains an e-mail** is now redacted as a key: the AI-008 probe shows "label emitted verbatim: False". Injection in general remains an accepted, documented limitation.
- **AI-004 and AI-005** (P3, not in R1-B scope) are unchanged. The empty context is 1919 bytes, so `ContextLimits(1024..1918)` can never succeed.

## 7. Severity reassessments

- **NEW-PRIV-002: P3 → P2** (fixed). Group labels were exported verbatim by public builders under their default arguments: e-mails and phone numbers as series, and e-mails as frequency categories (`p_priv_dashboard_runrecord.out`). The documentation claimed "privacy-safe default". This was a confirmed default exposure of sensitive data, not only a gap in the claim.
- **NEW-PRIV-003 (new): P1-class**, the same class as AI-002. It is a default AI-context leak of identifying labels through a public path, fixed here.
- **AI-006:** stays P3, fixed together with AI-001 as required.

## 8. Coordination requests (integrator)

1. **Two existing test assertions changed outside my ownership, each by one line.** Both encoded the defect being fixed:
   - `tests/unit/test_g12_w4_agent_context.py:158`: `MIXED` → `INSUFFICIENT_EVIDENCE` for rejected-only (NEW-PRIV-001).
   - `tests/unit/test_g12_w3_dashboard.py:59`: the products frequency panel now passes `label_policy="clear"` explicitly, with the same value assertions (NEW-PRIV-002).

   Please accept or re-own these edits.
2. **Shared module.** `dashboard.py` duplicates a 3-line `sha256:` label digest, because `visualization` may not import `evidence` (architecture boundary). Recommend moving `label_digest`, `key_tokens` and `is_personal_key` to a layer-0 module (`core/privacy.py` or `security/`) in R3, so the dashboard can share the same name classifier. Today the dashboard uses structural declarations only.
3. **Module split.** `context_builder.py` now holds the privacy engine (about 690 lines; the file is now 1157 lines). Recommend splitting it into `evidence/context_privacy.py` in R3. I was not authorised to create new runtime modules.
4. **Capability evidence documents** (G12-W3 and G12-W4 reports, the G9-08 row) still contain the old claims, for example "privacy-safe default" and "Privacy PASS". They are outside my files.

## 9. Capabilities touched

| Capability | All mandatory criteria satisfied? | Why |
|---|---|---|
| G12-10 AI-ready context | **Yes, as scoped** | Every original and fresh canary is absent on all entry points. Numbers are retained with their type. Redaction is disclosed, and `allow_columns` is recorded. Residual: caller-built mappings are best effort only, and this is documented. |
| G9-08 Raw sensitive data excluded by default (context path) | **Yes for result tables and producer results; best effort for caller-built mappings** | The row should name that boundary explicitly. |
| G9-01 Truth classes | **Yes** | Evidence-derived kinds on 9 of 9 entry points; no override reaches verified without evidence. |
| G9-02 Context budget / limitations | **Yes** | `limitations` is a tuple of strings; budgets hold; schema 1.0 validates. |
| G12-13 Several datasets | **Yes** | The empty-input and rejected-only edge cases are fixed. |
| G12-09 Dashboard | **Yes** | An explicit label privacy contract with a digest default, recorded per panel, and corrected docs. Residual: no minimum group size. |

Independent review by a different model family remains mandatory (CTO-037 §1).
