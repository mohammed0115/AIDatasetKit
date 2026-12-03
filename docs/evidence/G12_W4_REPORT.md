# G12-W4 Report — AI-Ready and Multi-Dataset Integration

```text
DIRECTIVE              = CTO-033 §12 / CTO-034 §6
WAVE                   = G12-W4
STARTING_SHA           = df0d43731989054fcbd3baa23d12fdb1caa1590d
CANDIDATE_BRANCH       = g12-functional-closure
MEASURED_EXECUTABLE    = ce3172fe3f96051dd9dc1a7a2b80ba5d8ff3ddbe (aidatasetkit/ identical to the candidate; later commits are docs only)
CAPABILITY_IDS         = G12-10, G12-13, G12-14
STATUS                 = IMPLEMENTED_UNCERTIFIED
GATE                   = PASS (internal acceptance)
```

## G12-10 — AI-ready structured context

Gap: G9 sections exist (statistics, temporal, forecasts, segments, comparisons, relationships, visualization plan, audit, limitations, provenance, truth notes), but many producer results serialise **evidence only** (`compare_segments.to_dict()` has no `a_value`/`b_value`; `TemporalResult.to_dict()` has no period rows). An agent got fingerprints, not numbers.

Resolution: `evidence/agent_context.py::result_payload(result, max_rows=200)` returns `{"evidence": to_dict(), "results": [...], "result_columns", "result_row_count", "results_truncated", "non_finite_cells"}`. Values are copied, not recomputed; truncation is declared; non-finite → `null` and counted. The context schema (1.0) is unchanged — payloads remain free-form objects validated by `validate_analytical_context`.

Verified in `test_context_contains_every_approved_section`: statistics (Mann–Whitney p = 1/3 for 2 vs 2 complete separation), temporal (financial margins 450 / 580), comparisons (1250 vs 350), segments (score summary + skill frequencies), relationships; truth notes; provenance `external_ai_calls=false`; schema validation passes; default redaction hides text values (skill names, a hostile instruction string) and keeps counts; an e-mail column never appears; the byte budget still refuses oversize payloads.

## G12-13 — Several datasets safely

`build_multi_dataset_context(datasets, relationships=[DeclaredRelationship(...)], discover=True, limits=MultiDatasetLimits(...), **sections)`:

| Safeguard | Behaviour |
|---|---|
| Candidate vs verified | Declared contracts → G7 `validate_relationship` → `verified` or `rejected`; G7 discovery → `candidates` (pairs already declared are not re-listed). Section kind: `verified_relationship`, `candidate_relationship`, `mixed` or `insufficient_evidence` — never "verified" when any candidate or rejection is present. |
| Silent join expansion | No join is executed (`join_executed: false`); aggregation across datasets stays with G7 `cross_dataset_aggregate`, which refuses many-to-many and wrong fact side. |
| Double counting | Tested: sector totals 1700 + 1500 equal the fact-table total 3200. |
| Invalid grain | G7 `analytical_grain` refusal preserved; `flatten_records` refuses lists of mappings. |
| Privacy | Dataset shapes only (`rows`, `columns`); key values omitted by G7 evidence; redaction unchanged. |
| Unbounded growth | `max_datasets`, `max_rows_per_dataset`, `max_candidates` (+ dropped count), G7 `DiscoveryLimits`, G9 byte budget. |
| Untrusted text | Stays data; G9 truth note retained; hostile string redacted by default (tested). |

## G12-14 — Realistic data sizes

Three cases added to the G11 benchmark suite (domain `g12`), run isolated per size, 3 repeats, seed 20261202, one workload at a time (nothing else running). Machine: Intel i5-3210M, 4 CPUs, 7.3 GiB RAM (2.9 GiB available at start), Linux, CPython 3.12.14, pandas 3.0.5. Artifact: `docs/evidence/artifacts/g12_benchmark_sizes.json`.

| Case | 1k | 10k | 100k | 1M | Peak RSS at 1M (incremental) |
|---|---|---|---|---|---|
| `multi_value_frequencies` (grouped) | 0.015 s | 0.130 s | 1.31 s | 13.3 s | 793 MB (+376 MB) |
| `financial_trend` (monthly) | 0.024 s | 0.033 s | 0.131 s | 1.07 s | 590 MB (+136 MB) |
| `multi_dataset_context` (1 declared contract) | 0.014 s | 0.015 s | 0.025 s | 0.177 s | 237 MB (+0.2 MB) |

Medians of 3. All 12 points `success`; no refusal at default limits. `multi_value_frequencies` is pure-Python per value (linear; ~13 µs per row at 1M) — acceptable for the stated workloads, the slowest G12 path. In `multi_dataset_context` discovery yields no extra candidates because the only pair is declared; the 1M figure measures contract validation plus context assembly. Single-machine, 3-repetition numbers; no SLA.

Unit test `test_realistic_size_runs_and_limits_refuse_before_work`: 50 000 rows grouped frequencies with an invariant check (Σ rows = values), and refusal when the row limit is one below the input size.

## Gates

| Gate | Result |
|---|---|
| Scientific correctness | PASS — hand-computed expectations; exact p-value; no recomputation in payloads. |
| Security | PASS — no join executed; no instruction interpretation; bounded inputs. |
| Privacy | PASS — redaction by default; shapes only for datasets. |
| Performance | PASS (disclosed) — measured to 1M on the stated machine. |
| Compatibility | PASS — no schema change; additions only. |
| Architecture | PASS — evidence → contracts is a permitted downward import; boundaries test green. |
| Typing | PASS — ratchet 112/31. |

## Limitations

- `result_payload` copies at most `max_rows` rows; consumers must honour `results_truncated`.
- Redaction is best-effort key-based (G9); it is not comprehensive prompt-injection prevention.
- Benchmarks are single-machine, 3 repetitions; not statistically robust; no production SLA.
