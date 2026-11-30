# 02 — Product Vision and Architecture

## 1. What AIDatasetKit is

A **Python library** that audits tabular datasets before/around ML use: profiles columns, runs quality and leakage checks, plans capability-driven preprocessing, records lineage, and publishes a deterministic **audit artifact** (`audit.json` + HTML + manifest). Tagline (README): *Prove what happened between your data and your model.*

**Evidence class:** VERIFIED (README, architecture overview status block).

## 2. Problems it solves

- Silent training on leaked targets, IDs, constants, or high-cardinality junk.
- Non-reproducible “we cleaned the data somehow” workflows.
- Need for machine-checkable CI gates (`--fail-on`) over human-readable HTML alone.
- Offline, privacy-default evidence for downstream AI consumers.

## 3. Intended users

- Data scientists / ML engineers gating training data.
- Analysts using `AIDataFacade` or public components.
- CI pipelines consuming exit codes and published runs.
- External apps (e.g. Masari) consuming structured artifacts — **as consumers**, not embedding domain logic in the library (`docs/MASARI_INTEGRATION.md`).

## 4. Public interfaces

| Interface | Status |
|---|---|
| Root exports (`KitConfig`, types, lazy `AIDataFacade`) | Implemented |
| Package APIs (`ingestion`, `profiling`, `statistics`, `preprocessing`, `models`, `training`, `evaluation`, `prediction`, `visualization`, `evidence`, `contracts`) | Implemented |
| CLI `aidatasetkit audit` | Implemented |
| Publication layout `aidk-audit/runs/<id>/` + `CURRENT` | Implemented |

## 5. Original architectural vision

Layered engines under one facade; evidence as a sink; models declare capabilities and never inspect data to invent them; no AutoML; no network/LLM inside the library.

Documented design still lists planned S6–S10 items (regression was later delivered; clustering delivered; facade “planned” in older prose but **now exists**).

## 6. Current implemented architecture (from code)

```text
core(0)
  → statistics / ingestion / contracts(1)
  → profiling(2)
  → preprocessing / models / visualization(3)
  → evidence / training / evaluation / prediction(4)
  → facade(5) → cli(6)
```

Enforced by `tests/integration/test_architecture_boundaries.py` (`LAYERS`, `FORBIDDEN_PAIRS`, acyclic graph).

**Note:** `datasets` appears in `LAYERS` but **no package on disk**.

## 7. Production use cases (approved)

- Pre-train data audit in CI.
- Interactive inspection via facade or components.
- Offline AI-ready context export (bounded; G9 still incomplete).

## 8. Relationship with Masari

Masari/MWIE/OpenAI agents are **out of library**. Masari may consume tables + artifacts. Fifteen Masari questions mapped in `docs/MASARI_INTEGRATION.md` — mostly PARTIAL/MISSING pending G3/G5/G7.

## 9. Boundaries as an independent library

- No scraping, document extraction, LLM calls, or domain scoring weights.
- Tabular inputs only (after upstream normalization).
- Alpha: not on PyPI; no release tags.

## 10. Deviation from original vision?

| Area | Assessment |
|---|---|
| Core audit mission | Aligned |
| Facade / training / clustering | Delivered earlier than original overview implied | 
| General ETL (filter/groupby/join) | Still planned (G3/G7) — **not** silently claimed as done |
| Schema contracts (G7-W1) | New approved wave; fits multi-dataset gate, single-table first |

**No new product vision introduced by this audit.**

### Requirement classes

| Class | Examples |
|---|---|
| Approved requirements | G0–G12 register; wave roadmap |
| Implemented | Ingestion W1–W10, profiling, quality, stats, viz (most), evidence, training sklearn path, contracts on branch |
| Planned | G3 transforms, G5 trends, G7 joins, G8 line/timeseries, G9 JSON Schema |
| Experimental | None formally marked |
| Deferred / OOS | Document extraction (G1-16), archives, secrets handling N/A |
| Unapproved suggestions | Any new algorithms beyond roadmap — not recommended here |
