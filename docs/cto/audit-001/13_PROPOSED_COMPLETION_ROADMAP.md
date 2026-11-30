# 13 — Proposed Completion Roadmap

Goal: shortest **safe** path to finish **approved** G0–G12 scope without rebuilds.

## Critical path (serial)

```text
0. Seal G7-W1 (push → CI → review → merge)     [S, process]
1. G3-W1 transform primitives                    [L]
2. G3-W2 groupby/aggregate                       [M]
3. G5-W1 time aggregation / change metrics       [M]  (uses G2 datetime)
4. G7-W2 joins + cardinality validation          [M]  (uses contracts)
5. G6-W1 segmentation                            [M]
6. G8-W1 line/timeseries charts                  [M]
7. G9-W1/W2 artifact sections + JSON Schema      [M]
8. G10-W2 security guard tests                   [S]
9. G11-W1 deterministic benchmarks in CI         [M]
10. G12 consumer scenarios                       [L]
```

**Why G3 before more G7:** analyst cleaning journeys unblock immediately; joins need clean single-table ops first. G7-W1 already supplies contract primitives for join keys later.

**Why G5 after G3:** period metrics often need derived columns/filters.

## Parallel workstreams (low file overlap)

| Stream | Owner type | Waves | Avoid overlapping |
|---|---|---|---|
| A Transform | Eng | G3-W1/W2 | `aidatasetkit/transform` (new) |
| B Time/Viz | Eng | G5-W1, G8-W1 | profiling datetime + visualization |
| C Multi-dataset | Eng | G7-W2/W3 | contracts + new join module |
| D Evidence/G10 | Eng | G9, G10-W2 | evidence/*, tests AST guards |
| E Perf/CI | Eng | G11 | scripts + CI only |
| R Review | Independent | every seal | read-only |

## Wave acceptance template

Each wave must include: focused tests, golden non-regression, architecture boundary update if new package, evidence report, audit table recompute, Windows+Linux CI, **no main merge without PO**.

## Regression gates

- Golden churn verdict remains `blocked` unless intentional documented change.
- `pytest -W error` where already enforced locally.
- Fingerprint migration chain contiguity.
- Publication atomicity tests.

## Agent allocation recommendation

- Implementation agents: one stream each (A–E), never two writers on `evidence/types.py` same wave.
- CTO/review agent: certification only after CI green.
- Security review agent: before any export writers (CSV/Excel).

## Do not start

This document is a proposal only. **No implementation authorized by this audit.**
