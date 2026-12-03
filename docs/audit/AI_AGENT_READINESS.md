# AI-Agent Readiness (AUD-14) — internal, pre-independent

## What holds (verified by probe)

| Property | Evidence |
|---|---|
| No network or LLM calls in the core | G12-12 test; context provenance `external_ai_calls=false`; security scan of imports |
| Deterministic output | identical context bytes across runs (architecture review probe) |
| Bounded size | `ContextLimits.max_serialized_bytes`; recorded size equals actual size |
| Truth classes per section | `AnalyticalKind` on every section; truth notes always present |
| Schema validation | `validate_analytical_context` (JSON Schema, context 1.0) |
| Multi-dataset entry point labels kinds truthfully | `build_multi_dataset_context` → verified / candidate / mixed / insufficient (G12-13 tests) |
| Dataset text is data | truth note; no instruction interpretation anywhere in the library |

## What does not hold

| ID | Severity | Problem | Agent-facing consequence |
|---|---|---|---|
| AI-002 (= SEC-008) | P1 | Redaction matches exact key names only; `result_payload` rows are under `results`; numbers and tuples never redacted. | PII in a result table reaches the agent verbatim (verified: e-mail, national ID). |
| AI-001 | P1 | Generic builder labels the relationships section `verified_relationship` by default, even for a discovery report of candidates. | An agent may treat candidate joins as verified. |
| AI-003 | P2 | Redaction replaces numeric lists and `*_value` keys with strings, unannounced. | Analytical numbers silently disappear. |
| TD-MYPY-004 | P2 | A string passed as `limitations` is serialised as characters and inflates size. | Over-omission of sections. |
| AI-004 / AI-005 | P3 | Fixed omission order over-drops; budget floor below empty-context size. | Less context than the budget allows; impossible budgets accepted. |
| AI-006 | P3 | Caller can relabel any section's truth class. | A forecast can be presented as an observed fact. |
| SEC-016 | limitation | Dataset text is not filtered for injection strings beyond key-based redaction. | Downstream prompt-injection defence remains the agent platform's job. |

## Readiness verdict

**Not ready for untrusted or personal data** until AI-002 and AI-001 are fixed. Usable today for aggregated, non-personal analytical results built through `build_multi_dataset_context`, with the stated limitations. No claim of prompt-injection prevention is made.

## Acceptance criteria for readiness (proposed)

1. A canary test passes PII (e-mail, phone, national ID, IBAN) through every payload path (`result_payload`, audit, statistics, segments) and finds none in the default context.
2. Relationship kind is derived from the payload content (candidate entries ⇒ never `verified_relationship`) in every builder.
3. Redaction never converts numeric values; when it removes anything, the section records what and how many.
4. Truth-class overrides that upgrade certainty (e.g. forecast → observed fact) are refused.
