# Real-World Validation Plan (preparation only)

```text
STATUS                   = PROPOSED — awaiting CTO checkpoint authorization
DATASETS_ACTUALLY_TESTED = 0
DOWNLOADS_PERFORMED      = 0
PAID_ACCESS              = none requested
MANIFEST                 = REAL_WORLD_DATASET_MANIFEST_PROPOSAL.csv (100 cases)
```

## Distribution (CTO-033 §21)

| Category | Cases | Of which synthetic / local-generated |
|---|---|---|
| Business and finance | 20 | 1 |
| Scientific and medical tabular | 15 | 0 (MIMIC-IV **demo** only; no credentialed or patient-identifiable data) |
| Education and HR | 10 | 0 |
| Time series | 15 | 2 |
| Multi-table | 15 | 3 |
| Large structured | 10 | 3 |
| Complex text columns | 10 | 1 |
| Expected refusal / out of scope | 5 | 3 (locally generated files) |
| **Total** | **100** | **13** |

Synthetic cases are labelled `synthetic=yes` and are never counted as real-world validation.

## Manifest fields

Each case records: name, source URL, version or retrieval date, licence claim and whether it was verified, format, size, rows, columns, dtypes, missing values, relationships, expected operations, expected limitations, access requirements, SHA-256 checksum, synthetic flag, authorization needed, tested flag. Values marked `TBD` are filled at retrieval; licence claims are from the proposer's knowledge and are **unverified** until checked at the source.

## Authorization needed before execution

- Kaggle-hosted data: account and acceptance of each dataset's or competition's terms (no payment).
- Large downloads (marked `authorization_needed=yes`): explicit approval per CTO-033 §22; subsets preferred.
- PhysioNet demo data: acceptance of terms; no credentialed datasets.
- Portals with unverified terms (GASTAT, data.gov.sa, Saudi Exchange, Stooq): terms checked first.

## Execution stages

| Stage | Content | Guardrails |
|---|---|---|
| A | ~15 small public cases + all synthetic and refusal cases | sequential; RSS and runtime recorded |
| B | medium heterogeneous corpus | one workload at a time; hardware recorded |
| C | large and multi-table | explicit raised limits per case; refusals recorded separately |
| D | remainder | — |

Per operation: success / failure / expected refusal / unsupported, correctness against an independent reference where one exists, runtime, peak RSS, output validity, limitations. Expected refusals are never counted as successful processing; non-tabular datasets are out of scope, not failures.

## Storage and privacy

Raw data stays outside Git (manifest + checksums only); nothing is uploaded to external services; any personal-data column triggers a privacy review before profiling output is retained.

## Deliverables at execution time

`REAL_WORLD_DATASET_MANIFEST.csv` (filled), `REAL_WORLD_VALIDATION_REPORT.md`, `DATASET_FAILURE_REGISTER.csv`, `SCALABILITY_LIMITS.md`.
