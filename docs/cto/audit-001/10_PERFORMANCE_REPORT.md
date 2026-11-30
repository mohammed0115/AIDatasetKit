# 10 — Performance Report

## Conditions

```text
Host: Windows 10.0.26200, Lenovo laptop
Python: 3.12.16
pandas: 3.0.5  numpy: 2.5.2
Method: synthetic RNG frame; DataProfiler + check_schema_contract
Class: VERIFIED (this session probe)
```

## Measured timings

| Rows | Profile (s) | Profile peak (MB, tracemalloc) | SchemaContract (s) | Contract verdict |
|---:|---:|---:|---:|---|
| 1,000 | 0.055 | 0.1 | 0.014 | ready |
| 10,000 | 0.198 | 0.9 | 0.043 | ready |
| 100,000 | 2.198 | 7.2 | 0.252 | ready |
| 1,000,000 | 16.417 | 82.6 | 3.529 | ready |

## Observations

- Schema validation scales roughly linearly on this workload and stays well under profiling cost.
- Profiling at 1M×3 columns ~16s locally — acceptable for alpha offline use; not a CI bound.
- Ingestion limits default `max_rows=1_000_000` — aligns with probe ceiling.
- Historical G0.1 counting hotfix remains the certified profiling hot-path guard (see `docs/evidence/G0_1_*`).
- No full transformation benchmarks: G3 transforms absent.
- Report size / quadratic scans: not exhaustively profiled this session (**NOT_VERIFIED** beyond above).

## Risks

- Wide frames + multicollinearity/VIF still expensive (existing quality safeguards).
- Chunked profiling is opt-in CSV/TSV only — default path materializes full tables.
