# 12 — Remaining Work and Dependency Map

IDs are audit-oriented. Priorities: P0 blocker, P1 high, P2 medium, P3 low.

## A. Blocking defects

| ID | Description | Evidence | Pri | Deps | Complexity | Parallel? | Gate |
|---|---|---|---|---|---|---|---|
| A1 | G7-W1 cannot reach remote CI (push 403) | git push 403 | P0 | Credentials | S | No | G7 |
| A2 | Audit docs mark G7 rows SAT before CI seal | POST_G0 update 20 vs CTO mapping | P1 | A1 | S | Yes | G7 |

## B. Incomplete approved functionality (selected)

| ID | Description | Pri | Deps | Size | Gate |
|---|---|---|---|---|---|
| B1 | G3 transforms (filter/select/rename/cast/dedupe) | P1 | — | L | G3-W1 |
| B2 | G3 groupby/aggregate | P1 | B1 | M | G3-W2 |
| B3 | G5 time aggregation / PoP change | P1 | G2 datetime | M | G5-W1 |
| B4 | G7 joins + 1:1/1:N | P1 | G7-W1 seal | M | G7-W2 |
| B5 | G8 line + time series charts | P1 | G2 | M | G8-W1 |
| B6 | G9 artifact sections stats/viz + JSON Schema | P2 | G5/G6/G8 | M | G9 |
| B7 | G1 PostgreSQL | P2 | — | L | G1 |
| B8 | G6 segmentation primitives | P2 | — | M | G6 |
| B9 | G10 guard tests (no net/pickle/eval) | P2 | — | S | G10-W2 |
| B10 | G11 benchmarks in CI | P2 | — | M | G11-W1 |

## C. Architectural debt

| ID | Item | Pri | Size |
|---|---|---|---|
| C1 | `datasets` LAYER without package | P3 | S |
| C2 | Facade monolith size | P3 | L |
| C3 | Broad exception catches softening failures | P2 | M |

## D. Security / privacy gaps

See `09_SECURITY_AND_PRIVACY.md` (S-01..S-10). Highest actionable: S-01 guard tests, S-10 contract resource policy clarity.

## E. Testing / certification gaps

| ID | Item | Pri |
|---|---|---|
| E1 | Branch CI seal for G7-W1 | P0 |
| E2 | Unicode/Arabic SchemaContract tests | P2 |
| E3 | `merge_verdicts` unit tests | P2 |
| E4 | Duplicate DataFrame column labels under contracts | P2 |
| E5 | Full suite JUnit on tip for audit record | P1 |

## F. Documentation gaps

| ID | Item | Pri |
|---|---|---|
| F1 | MASARI_INTEGRATION still mentions pre-G1 CSV-only caveats in places | P3 |
| F2 | Formal changelog for external consumers | P3 |
| F3 | Keep POST_G0 SAT language honest until CI | P1 |

## G. Packaging / release gaps

No tags; not published; no macOS/3.13 matrix; no enforced `-W error`/lint/typecheck.

## H. Optional future extensions

XGBoost/LightGBM/CatBoost registration, CV, HPO, model persistence, deep learning — **not** required for current approved tabular-audit MVP unless PO expands scope.
