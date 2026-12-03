# MASTER IMPLEMENTATION PLAN — AIDatasetKit (CTO-002)

```text
DOCUMENT                 = MASTER_IMPLEMENTATION_PLAN
CREATED                  = 2026-11-30
PROGRAM                  = CTO-002
AUTHORITY                = Product Owner (scope) / CTO ChatGPT (architecture) / Engineering Agent (execution)
MODE                     = LIVING PLAN — G0–G12 certified 232/232 (CTO-035); P13 → P14 → validation → remediation → P15
IMPLEMENTATION_CHANGED   = YES (G12 merged)
MAIN_MERGED              = YES
REMOTE_PUSHED            = YES
RELEASE_PUBLISHED        = NO
```

---


---

## CTO-035 SEAL NOTE (2026-12-03)

G12 certified on main `14b4003eca068b72db9e91ca233bbf86af6449ec` (main CI 47102610448 16/16). Functional certification **232/232 (100%)**. G11 21/21 (CTO-032/033/034, seal `df0d437`), G12 14/14. Not a production-readiness claim. Remaining roadmap: P13 public API/DX closure → P14 independent master audit (internal package + independent reviewer) → real-world validation → risk-based remediation → P15 release certification. Publication not authorized.

## CTO-013 SEAL NOTE (2026-12-01)

G7 complete on main `b82526c9a7b5e4a1ff8fdff076f3195a981d0a92`. Certified progress **158/232 (68.10%)**. G7 13/13. G5 15/15 and G3 17/17 retained. Next: residual G1/G2/G4/G6/G8 tracks after explicit CTO GO.

## 1. Executive summary

AIDatasetKit is an existing alpha library (`0.1.0a1`) with a certified baseline of **115/232** capabilities on `main` @ `cc748fa`. Candidate branch `g7-w1-schema-contract` @ `ec6c559` adds SchemaContract (6 capabilities IMPLEMENTED_UNCERTIFIED) → candidate progress **121/232 (52.16%)**, gate **CONDITIONAL** pending push/CI.

This plan recovers P0 reporting accuracy, seals G7-W1 as the first wave, then completes the approved register through phased waves (G3→G12 + release) without greenfield rebuild, without expanding the 232 denominator, and without publishing without PO approval.

**First action complete:** repository verified, CTO-001 inconsistencies corrected, remaining inventory mapped, master docs created. **STOP for GO.**

---

## 2. Verified baseline

| Item | Value | Evidence class |
|---|---|---|
| Repo | `mohammed0115/AIDatasetKit` | VERIFIED |
| Branch | `g7-w1-schema-contract` | VERIFIED |
| HEAD | `ec6c55912952f39e84848a9711fe6a6932a4a5ee` | VERIFIED |
| Main (local+origin) | `cc748fa13639c4397029661ddcbd9ad7a1413e2b` | VERIFIED |
| Ahead | 7 commits | VERIFIED |
| Version | `0.1.0a1` | VERIFIED |
| Push | HTTP 403 | VERIFIED — certification blocker |
| Tests (JUnit) | 5034 = 4982 passed + 52 skipped + 0 failed | VERIFIED |
| Collect-only | 5032 (≠ full-run; do not conflate) | VERIFIED |
| Certified | **115/232 = 49.57%** | VERIFIED |
| Candidate | **121/232 = 52.16%** | VERIFIED |
| Matrix | `docs/cto/CAPABILITY_MATRIX.csv` | AUTHORITATIVE |
| Prior audit | `docs/cto/audit-001/` | PRESERVED |

Working tree: library clean; untracked planning docs under `docs/cto/` (+ local audit scratch — do not commit secrets/logs).

---

## 3. Approved product scope

Independent Python library for the tabular lifecycle (ingestion → schema → profile → quality → leakage → clean/transform → multi-dataset → stats/trends/compare → segment/score → ML → viz/report → AI context → audit/provenance → security → public API/facade/CLI → external integration).

**Rules:** no Masari/RUYA/OpenAI coupling in core; privacy by default; immutable datasets; facade architecture; evidence-driven certification; approved register precedence over illustrative lists in CTO-002.

**Denominator:** 232 applicable capabilities — fixed unless formal PO+CTO correction.

---

## 4. Architecture overview (reuse — do not rebuild)

Existing layering (certified):

```text
core → stats / ingestion / contracts → profiling
    → preprocessing / models / visualization
    → evidence / training / evaluation / prediction
    → facade → cli
```

Reuse: fingerprints, OperationRecord/evidence schemas, SchemaContract (candidate), StatisticsEngine, profiling, training pipeline, viz specs, migration chain (artifact 1.6 on candidate).

Hard stops: no Golden churn, no silent training/preprocess behavior change, no new deps without justification, no `eval`/unsafe loaders, no silent coercion/discard.

---

## 5. Complete remaining-capability inventory

### Status totals (candidate tip)

| Status | Count | Notes |
|---|---:|---|
| VERIFIED_COMPLETE | 115 | G0(16)+matrix VC(99) |
| IMPLEMENTED_UNCERTIFIED | 6 | G7-02,05,06,07,11,13 |
| PARTIAL | 41 | Evidence incomplete |
| MISSING | 70 | Not implemented on candidate |
| OUT_OF_SCOPE / DEFERRED | tracked in matrix; not progress credit | |
| **Applicable** | **232** | Fixed |

### By gate (matrix rows G1–G12 = 222; G0 = 16 certified)

| Gate | VC | IU | PARTIAL | MISSING | Residual focus |
|---|---:|---:|---:|---:|---|
| G0 | 16 | 0 | 0 | 0 | Maintain CI/architecture gates |
| G1 | 26 | 0 | 0 | 0 | **Certified CTO-024** (G1-16 OUT_OF_SCOPE) |
| G2 | 22 | 0 | 0 | 0 | **Certified CTO-024** |
| G3 | 17 | 0 | 0 | 0 | Certified CTO-013 |
| G4 | 13 | 0 | 0 | 0 | **Certified CTO-024** |
| G5 | 15 | 0 | 0 | 0 | Certified CTO-019 |
| G6 | 12 | 0 | 0 | 0 | **Certified CTO-024** |
| G7 | 13 | 0 | 0 | 0 | Certified CTO-022 |
| G8 | 23 | 0 | 0 | 0 | **Certified CTO-024** |
| G9 | 12 | 0 | 0 | 0 | **Certified CTO-026** |
| G10 | 18 | 0 | 8 | 2 | Evidence unification / residual security |
| G11 | 5 | 0 | 6 | 10 | Perf/compat/engineering quality |
| G12 | 2 | 0 | 7 | 5 | Real-world scenarios A–H |

No approved capability omitted from wave mapping (§8).

---

## 6. Dependency graph

See `MASTER_DEPENDENCY_GRAPH.md`.

**Critical path:** P0/G7-W1 seal → G3-W1…W5 → (G5 ∥ G6 ∥ G7-W2/W3 after freezes) → G12 → P14 → P15.

---

## 7. Critical path

1. **P0-D** Close G7-W1 (push/CI/seal/merge auth) → **121/232**
2. **G3-W1…W5** Transform engine → unlock analytics/joins consumers
3. **G7-W2/W3** Relationships + safe joins
4. **G5 + G6** Trends + segmentation (can parallel after G3-W4)
5. **G1/G2/G4/G8/G9/G10** residual completion (parallel streams)
6. **G11** performance/compat evidence
7. **G12** scenarios A–H
8. **P13–P15** DX, full certification, release package (no publish without PO)

---

## 8. Detailed execution waves

Complexity: **S** <1d · **M** 1–3d · **L** 3–7d · **XL** >7d (engineering estimate, not %).

### Wave P0-D — G7-W1 closure (FIRST WAVE)

| Field | Value |
|---|---|
| Wave ID | **P0-D / G7-W1-CLOSE** |
| Capability IDs | G7-02, G7-05, G7-06, G7-07, G7-11, G7-13 |
| Objective | Seal SchemaContract: push → CI → residual decision → evidence seal → merge auth |
| Dependencies | Owner write credentials; clean tip `ec6c559` |
| Deliverables | Remote CI green; updated evidence report; matrix → VERIFIED_COMPLETE (6); status docs |
| Complexity | S (process) + optional S for DEF-001…003 |
| Agent | Engineering + PO (credentials) |
| Acceptance | Push succeeds; Windows+Linux CI on tip SHA; no P0 defects; privacy/immutability intact; residual gaps closed or explicitly accepted; CTO+PO merge auth recorded |
| Gate | PASS required before treating 121 as certified |
| Expected progress | **121/232 = 52.16% certified** |

### Wave G3-W1 — Transformation foundation

| Field | Value |
|---|---|
| IDs | G3 foundation contracts (PARTIAL/MISSING foundation rows in G3 register) |
| Deps | G7-W1 sealed preferred; evidence OperationRecord patterns |
| Deliverables | TransformConfig/Result contracts; immutability; fingerprints; typed errors; resource limits |
| Complexity | M |
| Progress | partial G3 lift (no full G3 certify until W5) |

### Wave G3-W2 — Fundamental table ops

Select/drop/rename/reorder/filter/sort/cast/dedupe/derived **declared** ops only. Complexity **L**.

### Wave G3-W3 — Cleaning

Missing/invalid/empty/text/category/numeric/date policies; never silent discard. Complexity **L**.

### Wave G3-W4 — Aggregation & reshape

Group-by aggs, pivot/unpivot per approved register. Complexity **L**.

### Wave G3-W5 — G3 integration & certification

API/facade/CLI/docs/tests/benchmarks; certify all applicable G3. Complexity **M**. Expected: G3 residual → VERIFIED_COMPLETE (≈+15–16 from PARTIAL+MISSING minus OOS).

### Wave G1-R — Ingestion completion

Remaining G1 PARTIAL/MISSING (PostgreSQL, XML, YAML, encoding, chunk, fingerprints, security). Complexity **L**. Parallel-safe after contract freeze.

### Wave G2-R — Profiling/quality completion

Text length, empty vs null, skew/kurtosis, domain rules, privacy-safe summaries; reuse SchemaContract. Complexity **M**.

### Wave G4-R — Advanced statistics residual

Correlation/association/tests/effect sizes per register; established libs; structured results. Complexity **M**.

### Wave G5-W1…W4 — Trends & comparisons

Time foundation → trend calcs → comparative → evidence/viz. **No forecasting** unless approved. Complexity **XL** total. Deps: G3-W4.

### Wave G6-W1 — Segmentation & scoring

Rule/bin/quantile/weighted scores; explicit weights; evidence. Complexity **L**. Deps: G3-W2+.

### Wave G7-W2 — Dataset relationships

Identity, PK/FK, cardinality, unmatched keys. Deps: G7-W1 certified. Complexity **M**.

### Wave G7-W3 — Safe joins

Inner/left/right/outer with explosion guards, coverage stats, lineage. Complexity **L**.

### Wave G7-W4 — G7 certification

Realistic multi-table fixtures; certify remaining G7. Complexity **M**. Expected G7 complete → +7 beyond W1 (PARTIAL+MISSING).

### Wave G8-R — Visualization & reporting residual

Remaining charts/exports; consume structured results. Complexity **M**.

### Wave G9-R — AI-ready context residual

Structured context, schema validation, size limits, privacy filter. Complexity **M**.

### Wave G10-R — Security/privacy/evidence formal close

Unified records, migrations, verdict hierarchy, adversarial inputs. Complexity **L**. Continuous constraints apply earlier.

### Wave G11-R — Performance, compatibility, engineering quality

Benchmarks 1k–1M; py versions; OS; packaging; type/lint gates. Complexity **L**.

### Wave G12-R — Real-world scenarios A–H

Analyst/DS/business/multi-dataset/AI/audit/hostile/Masari-external. Complexity **L**.

### Wave P13 — Public API & DX

Exports, docs, examples, limitations, security docs. Complexity **M**.

### Wave P14 — Full capability re-audit

All 232 rows with SHA/evidence; no promotion without evidence. Complexity **M**.

### Wave P15 — Release certification

Gates + RC report; **no PyPI/tag/1.0 without PO**. Complexity **M**.

**Total proposed waves:** **22** (P0-D + G3×5 + G1-R + G2-R + G4-R + G5×4 + G6 + G7×3 + G8-R + G9-R + G10-R + G11-R + G12-R + P13 + P14 + P15).

---

## 9. Parallel workstreams (after CTO GO)

| Stream | Waves | Start after |
|---|---|---|
| A Transform | G3-W1…W5 | G7-W1 sealed |
| B Ingest/Quality | G1-R, G2-R | Contract freeze |
| C Stats/Trends | G4-R, G5-* | G3-W4 for G5 |
| D Multi-dataset | G7-W2…W4 | G7-W1 certified |
| E Viz/Report | G8-R | Structured result APIs stable |
| F Security/Evidence | G10-R (ongoing) | Always |
| G CI/Perf | G11-R | Late; after major APIs |
| H Docs/Integration | G9-R, G12-R, P13 | Staged |

Do **not** start parallel streams until CTO authorizes and shared-file ownership is assigned.

---

## 10. Agent responsibilities

| Role | Responsibility |
|---|---|
| Product Owner | Scope, budget, credentials, merge/release auth |
| CTO (ChatGPT) | Architecture, gates, residual acceptance, parallel GO |
| Engineering Agent | Implementation per authorized wave only |
| Independent Reviewer | Wave verification when available |
| Security/QA hats (this agent) | Adversarial tests, evidence honesty, no weakened tests |

---

## 11. Acceptance criteria (global)

- No source mutation; no silent coercion/discard; evidence per operation
- Privacy-safe defaults; no raw sensitive values in default reports
- Backward compatible public APIs unless approved migration
- Training/Golden behavior unchanged unless explicitly authorized
- Capability promotion only with implementation + tests + evidence + SHA
- CI green on candidate SHA before certification
- No denominator inflation; missing features ≠ software defects

---

## 12. Security requirements

Continuous: path traversal, injection, XXE, unsafe YAML, resource limits, no unsafe expression, no unsafe deserialization, credential non-leakage, bounded reports, dependency review at G10/P15.

Model persistence only with trusted-loading policy if approved.

---

## 13. Testing requirements

Unit / integration / e2e / golden / regression / architecture / security / compat / packaging / performance as applicable per wave. Edge cases: empty, single-row, NaN/Inf, dupes, Unicode/Arabic names, mixed types, invalid schemas, hostile inputs. Targeted tests during impl; full gates at certification.

---

## 14. Capability progress milestones

| Milestone | Certified | % |
|---|---:|---:|
| Current certified (main) | 115/232 | 49.57% |
| After G7-W1 seal | **121/232** | **52.16%** |
| After G3 complete (est.) | ~137/232 | ~59% |
| After G1+G2+G4 residual | ~148/232 | ~64% |
| After G5+G6 | ~175/232 | ~75% |
| After G7 complete | ~182/232 | ~78% |
| After G8+G9+G10 residual | ~200/232 | ~86% |
| After G11+G12+P13 | ~220+/232 | ~95%+ |
| Target | **232/232** | 100% |

Estimates after G7-W1 are planning guides; **only evidence updates the official %**.

---

## 15. Release requirements

Package metadata, README, changelog, wheels/sdist, clean install, CLI, security/perf/docs/integration/capability gates. Determine Alpha/Beta/RC/1.0 from evidence. **Do not publish, tag, or declare 1.0 without PO+CTO.**

---

## 16. Scope exclusions / extensions requiring approval

| Item | Disposition |
|---|---|
| Forecasting | Out unless approved |
| Deep learning | Extension proposal |
| XGBoost/LightGBM/CatBoost registration | Extension (assess value/deps/security) |
| Hyperparameter tuning / CV | Extension unless already in register as required |
| Model persistence | Extension + trusted-load policy |
| Arbitrary Python expressions in transforms | **Forbidden** |
| Masari business logic in core | **Forbidden** |
| Expanding beyond 232 | Formal correction only |
| Auto DB connect without config | **Forbidden** |

---

## 17. Risks and blockers

See `RISK_REGISTER.md`, `DEFECT_REGISTER.md`.

**Exact blockers now:**

1. **CB-001** Push HTTP 403  
2. **CB-002** No remote CI on `ec6c559`  
3. **CB-003** Residual G7-W1 gaps / unconditional seal pending decision  

---

## 18. First execution authorization request

### Request

**CTO / Product Owner: authorize Wave P0-D (G7-W1 closure).**

### Closure checklist (prepare — execute only after GO + credentials)

1. Confirm tip still `ec6c559` (or re-seal if new commits).  
2. Owner push `g7-w1-schema-contract` with authorized credentials (no ACL bypass).  
3. Confirm Windows + Linux CI green on pushed SHA.  
4. Decide residuals DEF-001…003: fix-now vs accepted residual.  
5. Seal `docs/evidence/G7_W1_*` with CI refs; promote 6 IUs → VERIFIED_COMPLETE in matrix.  
6. Update `MASTER_EXECUTION_STATUS.md` → certified **121/232**.  
7. Request separate auth to merge → `main`.  
8. Only then request GO for **G3-W1**.

### Explicit non-actions until GO

- No transform/join/ML implementation  
- No main merge  
- No tag / PyPI  
- No parallel streams  

---

## Document index

| Path | Role |
|---|---|
| `docs/cto/MASTER_IMPLEMENTATION_PLAN.md` | This plan |
| `docs/cto/MASTER_EXECUTION_STATUS.md` | Live status |
| `docs/cto/MASTER_DEPENDENCY_GRAPH.md` | Dependencies |
| `docs/cto/CAPABILITY_MATRIX.csv` | Authoritative matrix |
| `docs/cto/DEFECT_REGISTER.md` | Exact defect IDs |
| `docs/cto/RISK_REGISTER.md` | Risks |
| `docs/cto/DECISION_LOG.md` | Decisions |
| `docs/cto/audit-001/` | CTO-001 preserved evidence |
