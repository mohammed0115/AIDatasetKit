# G9 Execution Plan — AI Context Engine residuals

```text
DOCUMENT              = G9_EXECUTION_PLAN
STATUS                = PREPARATION ONLY (CTO-024)
AUTHORITY             = CTO-024 §12–14
IMPLEMENTATION        = NOT AUTHORIZED
BASELINE_AFTER_D028   = 190/232 = 81.90%
NEXT_TARGET           = 194/232 = 83.62%
AUDIT_SCHEMA          = 1.6 (bump only if artifact shape requires it)
DENOMINATOR           = 232 (unchanged)
```

## Strategic boundary (mandatory)

AIDatasetKit remains the **deterministic analytical engine**.
The future AI Agent is a **separate application layer**.

G9 prepares trustworthy analytical context for downstream AI consumers.
G9 must **not** embed an autonomous agent or provider stack inside the library.

Forbidden in G9 implementation (when later authorized):

- OpenAI / Claude / Gemini provider integration
- Multi-model routing, autonomous planning, external research, web scraping
- Long-term agent memory infrastructure / SaaS features
- Word/PDF narrative report generation beyond existing G8 analytical exports

## Exact residual IDs (4)

| ID | Original approved requirement (matrix) | CurrentStatus |
|---|---|---|
| **G9-01** | One structured artifact for a dataset — currently `AuditArtifact.to_dict` covers dataset/columns/findings/decisions/lineage/verdict/limitations; gap: no statistics, trends, segments, comparisons or visualization sections | PARTIAL |
| **G9-02** | Bounded size — size grows with columns (16–29 KB measured); no declared bound / insufficient size test | PARTIAL |
| **G9-11** | Machine-checkable schema (JSON Schema) for the context — prose in `docs/audit-artifact.md` only | MISSING |
| **G9-12** | Visualization plan in the context — `VisualizationPlan.to_dict` exists separately; not part of the artifact | PARTIAL |

## Already certified (8/12) — do not re-promote

G9-03 Determinism · G9-04 Schema version · G9-05 Provenance · G9-06 Evidence references · G9-07 Limitations · G9-08 Raw sensitive data excluded by default · G9-09 Usable without an LLM · G9-10 No automatic external transmission.

## Existing reusable components

| Domain | Existing support |
|---|---|
| Dataset metadata / schema / semantic context | `AuditArtifact`, column profiles, schema fingerprints, SchemaContract record |
| Analytical / quality / relationship facts | Findings, decisions, G7 `schema_contract`, operation lineage |
| Statistical / temporal / forecast / segment results | G2/G4/G5/G6 public APIs produce structured results **outside** the default artifact today |
| Visualization specifications | G8 `VisualizationPlan` / prepared charts — serialisable, not attached to artifact |
| Evidence provenance / limitations | Provenance block, `KNOWN_LIMITATIONS`, redaction defaults |
| Machine-readable serialization | Canonical JSON + HTML report; fingerprint/golden suite |

## Actual implementation gaps (not a replacement system)

1. **G9-01** — Extend the single artifact (or a tightly versioned companion section under the same schema family) so certified analytical results can be optionally attached: statistics summaries, trend/forecast references, segment definitions, comparison outcomes, and visualization specifications — without dumping raw frames.
2. **G9-02** — Declare and enforce an explicit context size / nesting bound with refusal or truncation policy that preserves determinism and records limitations when clipped; add acceptance tests.
3. **G9-11** — Publish a machine-checkable JSON Schema aligned to the live artifact contract (schema 1.6 or justified bump) and validate golden/fixtures against it.
4. **G9-12** — Include visualization plan (and/or chart references from G8-18) inside the structured context payload under privacy/size rules.

## Dependencies

| Dependency | Notes |
|---|---|
| D-028 complete (G1/G2/G4/G6/G8 residuals) | **Satisfied** — producers now exist for stats/segments/viz |
| G5/G7 certified | **Satisfied** — trends/relationships available as structured inputs |
| Audit schema 1.6 migration / goldens | Must remain stable unless a justified schema bump is approved |
| Privacy redaction defaults (G9-08) | Must apply to any newly attached sections |
| No new third-party LLM/network deps | Hard constraint |

## Shared contract implications

- Prefer additive optional sections on `AuditArtifact` (null when absent) over a parallel competing evidence architecture.
- Preserve facade delegation and public API compatibility.
- Any schema bump requires golden/fingerprint migration discipline already used for 1.5→1.6.
- DUPLICATE_ENGINES_ADDED must remain 0; reuse G4/G5/G6/G8 serializers.

## Acceptance criteria (when implementation is authorized)

- All four residual IDs reach VERIFIED_COMPLETE with executed tests (not skipped mandatory acceptance).
- Artifact remains deterministic, redacted-by-default, offline, and usable without an LLM.
- Declared size bound enforced with explicit limitation records.
- JSON Schema validates produced artifacts and rejects known invalid fixtures.
- Visualization plan appears in the context when a plan exists; absent plan remains explicit null/omission per schema.
- Scenario checks: privacy (no raw PII by default), resource/size refusal, facts-vs-assumptions labeling for analytical attachments, regression of G0–G8 goldens/CI.

## Privacy & resource limits

- Default: redact raw values; opt-in only via existing include-values path.
- Distinguish observed facts vs analytical assumptions in attached sections.
- Enforce context-size bound (G9-02) before serialization completes.
- No automatic external transmission (retain G9-10).

## Scenario-based verification

- Attach G4 association + G6 segment profile + G8 visualization plan into one artifact and assert schema/privacy/size.
- Confirm large-column / many-finding cases hit the bound cleanly.
- Confirm JSON Schema gate in unit tests and CI reference jobs.

## Recommended wave count

**One coherent wave (G9-R)** — residual surface is a single artifact contract; splitting would increase schema churn risk.

Estimated complexity: **M** (1–3 engineering days) given reusable producers from D-028/G5/G7.

## Future integration opportunities (do not implement now)

- External Agent apps may consume the JSON context as a read-only tool result.
- Optional adapter packages outside this library may map context → LLM prompts.
- Downstream research/memory/SaaS belongs in the Agent application, not AIDatasetKit.

## Stop condition

This document authorizes **preparation only**. Do not begin G9 implementation until an explicit CTO GO. Do not begin G10/G11/G12 closure from this plan.
