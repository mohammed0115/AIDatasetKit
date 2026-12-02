# G10 Execution Plan — Security & Evidence Closure

```text
DOCUMENT              = G10_EXECUTION_PLAN
STATUS                = PREPARATION ONLY (CTO-026)
AUTHORITY             = CTO-026 §13–15
IMPLEMENTATION        = NOT AUTHORIZED
BASELINE_AFTER_G9     = 194/232 = 83.62% (pending G9 seal)
NEXT_TARGET           = 204/232 = 87.93%
DENOMINATOR           = 232 (unchanged)
AUDIT_SCHEMA          = 1.6
```

## Strategic boundary

AIDatasetKit provides **library-level** safeguards (typed errors, limits, redaction,
offline defaults). Application-level multi-tenant SaaS controls, IAM, and network
policy remain outside this library. Prefer reuse of existing limit/error/redaction
surfaces over a new security framework.

## Already certified (18/28) — do not re-promote

G10-01,02,03,06,07,08,09,11,12,13,15,17,20,22,24,27,30,31.

Out of scope / deferred (unchanged): G10-19, G10-21, G10-26.

## Exact residual IDs (10)

| ID | Original requirement (matrix) | Current | Actual gap |
|---|---|---|---|
| **G10-04** | Transformation history | PARTIAL | Preprocessing lineage exists; general transform/G3/G9 operation history not uniform |
| **G10-05** | Operation/parameters/result record | PARTIAL | Training/comparison/audit stage records exist; no uniform run record across Facade/G9 APIs |
| **G10-10** | Unsupported-format error | PARTIAL | CLI exit path exists; library callers need a stable exception type (`UnsupportedFormatError` already exists for ingestion — reconcile public disposition) |
| **G10-14** | Resource-limit error | MISSING | Many domain `*ResourceLimitError` types exist (ingestion/trends/discovery/transform/context); missing unified G10 story / catalog |
| **G10-16** | Internal-error classification | PARTIAL | CLI catch-all; no dedicated internal-error category for library |
| **G10-18** | No unsafe deserialisation | PARTIAL | Practice avoids pickle/eval/unsafe YAML; needs regression guard tests |
| **G10-23** | Oversized inputs | MISSING | Ingestion/trends/discovery/context limits exist; needs explicit G10 acceptance mapping + tests |
| **G10-25** | Sensitive data in logs | PARTIAL | NullHandler default; needs verification tests (incl. G9 context paths) |
| **G10-28** | No network calls | PARTIAL | No urllib/requests in product path; needs guard test |
| **G10-29** | No LLM/telemetry | PARTIAL | No provider integration; needs guard test (G9 provenance already records `external_ai_calls=false`) |

## Threat model & trust boundaries

| Asset | Threat | Library control (target) |
|---|---|---|
| Caller frames / paths | Resource exhaustion | Existing + unified limit errors (W1) |
| Artifact / G9 context | Sensitive leakage | Redaction defaults + log tests (W4) |
| Deserialisation surfaces | Code execution | Ban pickle/eval/unsafe load + guards (W4) |
| Error messages | Internal detail / path leak | Structured errors; no secrets (W2/W4) |
| Run evidence | Incomplete provenance | Uniform operation records without competing audit schema (W3) |
| Offline contract | Network / LLM egress | Static/runtime guards (W4) |

Caller raising limits expands the **caller trust boundary**; library limits alone do not guarantee multi-tenant SaaS isolation.

## Recommended waves (confirmed)

| Wave | IDs | Gate | Notes |
|---|---|---|---|
| **G10-W1** | G10-14, G10-23 | Resource / oversized | Unify documentation + acceptance around existing limit errors; include G9 `ContextResourceLimitError` |
| **G10-W2** | G10-10, G10-16 | Format / internal errors | Public exception disposition; internal-error category without swallowing bugs |
| **G10-W3** | G10-04, G10-05 | Run records | Additive evidence fields; no second audit architecture; SchemaContract freeze owner |
| **G10-W4** | G10-18,25,28,29 | Regression guards | Executable scanners/tests; G9 context attachments in privacy/log cases |

**Closure shape:** one controlled phase with four internal acceptance gates (W1→W4). W1 and W4 may start in parallel after shared-contract freeze; W3 depends on evidence/facade ownership; W2 is low-coupling and may parallel W1.

## Parallel execution feasibility

**YES with freezes.**

| Shared surface | Single owner |
|---|---|
| `core/exceptions.py` | Integration owner |
| `evidence/*` / audit schema 1.6 | Integration owner (additive only) |
| Facade public method list | Integration owner |
| `CAPABILITY_MATRIX.csv` | Seal-time only |
| CI / dependency files | Integration owner |

Independent concurrent tasks after freeze: W1 leaf tests for domain limits; W2 exception mapping tests; W4 static guards. W3 lands last or via integrator.

## Blocking dependencies

- G9 certified on main (context limits/errors available for W1/W4) — **expected after CTO-026 seal**.
- No audit schema bump unless justified.
- Do not weaken security gates for schedule.

## Acceptance orientation (when GO issued)

- Exactly 10 IDs → VERIFIED_COMPLETE with executed tests (not skips counted as pass).
- Existing 18 G10 certifications unchanged.
- No new network/LLM dependencies.
- G9 context redaction/size errors covered by W1/W4 scenarios.
- Target **204/232**.

## Stop condition

Preparation only. Do not implement G10/G11/G12 until explicit CTO GO.
