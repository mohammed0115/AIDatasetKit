# Gate B — File-profiling memory comparison (CTO-032)

```text
CANDIDATE_RUNTIME_SHA = 0afd36d1605fed8aea75f51271f96fdcbfffcbda
CLEAN_TREE_ARTIFACT   = docs/evidence/artifacts/g11_file_profile_memory.json
1M_CHUNKED_ARTIFACT   = docs/evidence/artifacts/g11_file_profile_chunked_1m.json
METHOD                = scripts/benchmark_suite.py --isolate
```

## Results

### 100k (clean tree, `git_dirty=false`, 3 warm reps)

| Case | median_s | rss_peak | rss_incremental | high_water | tracemalloc |
|---|---:|---:|---:|---:|---:|
| profile_file_loaded | 3.276 | 163,278,848 | 28,987,392 | 166,567,936 | 22,298,928 |
| profile_file_chunked | 8.849 | 186,937,344 | 27,590,656 | 247,541,760 | 41,571,592 |

At 100k, chunked peak RSS is **higher** than load+profile (overhead dominates).

### 1M (isolated)

| Case | Status | median_s | rss_peak | rss_incremental | notes |
|---|---|---:|---:|---:|---|
| profile_file_loaded | success | 13.133 | 388,939,776 | 215,330,816 | clean-tree artifact |
| profile_file_chunked (3-rep / 1800s) | **WorkerTimeout** | — | — | — | recorded; not invented |
| profile_file_chunked (1-rep / 3600s) | success | 260.098 | 272,912,384 | 83,591,168 | `git_dirty=true` from uncommitted docs/registers only; runtime blobs = candidate |

### 1M comparison (loaded vs completed chunked)

| Metric | Loaded | Chunked | Observation |
|---|---:|---:|---|
| rss_peak_bytes | 388,939,776 | 272,912,384 | Chunked peak ≈ **70%** of loaded peak |
| rss_incremental_peak_bytes | 215,330,816 | 83,591,168 | Chunked incremental ≈ **39%** of loaded |
| median_seconds | 13.1 | 260.1 | Chunked much slower (two-pass file scan) |

## Interpretation

- **Equivalence / contract**: chunked file profiling is a supported opt-in path (`profile_delimited_chunks`), not the default full-table audit.
- **Memory**: at **1M rows** with raised ingestion limits, isolated measurement shows a **material process-RSS reduction** for chunked vs load+profile. At **100k**, no peak-RSS benefit.
- **Not out-of-core for DataFrames**: in-memory transform chunking (`g11_cto030_chunking_memory.json`, ~0.21% RSS delta) remains a temporary-bound on an already-materialized frame.
- **No SLA / no universal 1M claim**: figures are machine measurements; chunked 1M is slow; first 3-rep attempt timed out at 1800 s.
- Scratch input size recorded as `source_bytes` in case parameters; no separate spill-store claim.

## Gate B disposition

**PASS with disclosed limitations** — representative large-size file comparison completed; memory benefit established at 1M and absent at 100k; no over-claim.
