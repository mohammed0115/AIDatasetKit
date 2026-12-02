# G11 Relationship / Ingestion / Report Performance Report (W4)

```text
DOCUMENT            = G11_RELATIONSHIP_PERFORMANCE_REPORT
WAVE                = G11-W4
IDS                 = G11-03 ingestion time, G11-05 report time (and multi-dataset timings for G11-02)
RESIDUAL            = PERF-G7-001 (large multi-dataset discovery / join profiling under raised limits)
AUTHORITY           = CTO-029, CTO-030, CTO-030-A
CODE_CHANGED        = aidatasetkit/contracts/discovery.py: deadline safe points only
                      (between candidate pairs), one renamed variable, one unused local removed.
                      No change to scoring, ranking, budgets or limits.
JOIN_ENGINE         = unchanged (G3 apply_join; apply_validated_join delegates to it)
```

<!-- RESULTS_HEADER -->

## What was measured

| Area | Cases (W1 harness, isolated, 1k–1M rows) |
|---|---|
| Ingestion (G11-03) | `ingest_csv` (default limits, up to 100k), `ingest_csv_raised_limits` (1M with explicitly raised byte/cell budgets), `ingest_csv_default_limits_refusal` (1M refused by `max_source_bytes`), `read_csv_reference` (bare `pandas.read_csv`, the floor) |
| Report / context (G11-05) | `audit_build` (G10 audit artifact, redacted), `context_build` (G9 analytical context), `context_size_refusal` (`max_serialized_bytes`) |
| Relationships / joins | `discover_relationships` (orders/customers, default `DiscoveryLimits`), `discover_relationships_wide` (PERF-G7-001 shape: six tables × eight columns sharing four key names, single and two-column candidates; candidate/composite/relationship budgets raised explicitly, row and cell limits default), `validate_relationship`, `validate_composite_key`, `validated_join`, `cross_dataset_aggregate`, `compare_datasets`, `discovery_pairwise_refusal` (`max_pairwise_work`) |
| Scenario M | `business_journey` — two CSV files through profile, quality, a transform pipeline, statistics, relationship discovery, a validated join, period aggregation, a walk-forward backtest, audit, context and run record (see W1) |

<!-- RESULTS -->

## An optimisation that was tried and not kept

PERF-G7-001's shape scores each dataset against every other one, so the same
per-(dataset, key) facts — rows left after dropping missing keys, whether the
key is unique — were recomputed once per pair. A version that computed them
once per call and projected each table to its candidate columns was built and
measured on the wide case: after/before ratios of 0.85 and 0.92 on a loaded
machine, inside the spread of repeated runs, and Python allocation peak
unchanged (17 MiB). That is not a measurable benefit, so it was reverted and
the simpler implementation kept (CTO-030-A: "Keep the simpler discovery
implementation if the proposed optimization provides no measurable benefit").
The only change that remains in `discovery.py` is the deadline safe points.

## PERF-G7-001 disposition

<!-- DISPOSITION -->
