# 03 — Source Code Inventory

**Scope:** 108 first-party modules under `aidatasetkit/`.  
**Markers:** 0× `TODO`/`FIXME`/`NotImplementedError` in library tree (grep).  
**Class:** VERIFIED (static inventory 2026-11-30).

## Package rollup

| Package | Modules (approx) | Status | Role |
|---|---:|---|---|
| `core` | 8 | COMPLETE | Types, config, exceptions, schema, counting, arrays, provenance |
| `ingestion` | 10 | COMPLETE | Formats → `LoadedTable` with limits |
| `contracts` | 4 | COMPLETE (branch) | SchemaContract G7-W1 |
| `statistics` | 6 | COMPLETE | Moments, frequency, bivariate, engine |
| `profiling` | 9 | COMPLETE | Profiler, quality, checks, datetime, date_inference, chunked |
| `preprocessing` | 8 | COMPLETE | Plan/build/transformers for ML matrices |
| `models` | 20+ | COMPLETE | 24 sklearn strategies + registry/factory |
| `visualization` | 14 | COMPLETE | Advisor/service; matplotlib optional |
| `evidence` | 8 | COMPLETE | Artifact build/publish/fingerprint/report |
| `training` | 5 | COMPLETE | Split, train, compare, clustering |
| `evaluation` | 3 | COMPLETE | Metrics |
| `prediction` | 3 | COMPLETE | `predict_frame` |
| `facade` | 3 | COMPLETE | Session orchestration |
| `cli` | 2 | COMPLETE | `aidatasetkit audit` |
| `datasets` | 0 | NOT IMPLEMENTED | Declared in LAYERS only |

## Notable module notes

| Path | Finding | Status |
|---|---|---|
| `aidatasetkit/__init__.py` | Phase-1 messaging; narrow root exports; lazy facade | PARTIAL (surface) |
| `contracts/*` | New on candidate branch only | COMPLETE |
| `profiling/date_inference.py` | Used by evidence; not in profiling `__all__` | COMPLETE / low visibility |
| `visualization/renderers/matplotlib_renderer.py` | Dynamically imported | COMPLETE |
| `facade/facade.py` | Large orchestrator (~1.2k LOC); delegates only | COMPLETE |
| `cli/main.py` | Broad `except Exception` last-line defence (`~324`) | COMPLETE w/ risk note |

## Public classes / functions

Full per-file table produced during audit inventory is summarized above. Authoritative package exports live in each package `__init__.py` `__all__`.

## Risks

1. **UNUSED layer slot** `datasets` — accidental new top-level package could mis-layer until test updated.
2. **Broad exception catches** in CLI, quality runner, facade plan paths — may hide bugs as soft failures (see security report).
3. **Candidate-only `contracts`** — diverges from `main` until merge.

## Dead code / duplicates

- No stub packages.
- Duplicate authorities historically avoided (column kinds centralized in `core.schema`).
- Preprocessing “cleaning” is **not** a substitute for G3 table transforms — different output (model matrix vs cleaned frame).

## Diagram — package dependency (actual)

```text
          ┌──────────── core ────────────┐
          │                              │
   statistics   ingestion   contracts────┘
          │          │
          └── profiling
                 │
     ┌───────────┼───────────┐
preprocessing  models   visualization
     │             │
     └──────┬──────┘
            │
   training / evaluation / prediction / evidence
            │
         facade → cli
```
