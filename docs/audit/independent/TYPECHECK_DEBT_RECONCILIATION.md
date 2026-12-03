# Type-check Debt Reconciliation (CTO-036 §11)

```text
TOOLCHAIN   = mypy 2.4.1, pandas-stubs 3.1.0.261029, CPython 3.12.14; config = pyproject [tool.mypy]
              (python_version 3.11; ignore_missing_imports for sklearn, scipy, openpyxl, xlrd, pyarrow)
              mypy-g11.ini is not used by scripts/mypy_ratchet.py
EVIDENCE    = evidence/typecheck/ (mypy_raw.out, mypy_reconciliation.csv with 112 rows, classify_mypy.py, probes)
REVIEWER    = Claude Opus 5.5; same model family as the implementer
GATE        = TYPECHECK_DEBT_GATE: FAIL
```

## 1. Baseline

- **Reproduced exactly:** 112 errors in 31 files, and the ratchet exits 0.
- **Row alignment:** every row matches `TECHNICAL_DEBT_REGISTER.md` §3 by file, line and code, with 0 mismatches.
- **The ratchet is honest:** it compares multisets, so a new error and a vanished error both fail it. There are no blanket ignores.

## 2. Classification

| Class | Internal | Independent | Change |
|---|---:|---:|---|
| Functional | 11 | **12** | n=13 (`transform/join.py:223`): contract → functional. This is NEW-TYPE-001; the register's "estimator exact, guard not reached" is refuted by a 648-trial fuzz. |
| Suspected functional | 0 | **1** | n=11 (`ingestion/sqlite.py:115`, `setconfig`): maintainability → suspected functional. On CPython 3.11, which is supported, the SQLite hardening is skipped and this is undisclosed. Not reproduced: no 3.11 interpreter. |
| Annotation | 34 | 34 | — |
| Third-party stub | 9 | 9 | — |
| Contract ambiguity | 2 | 1 | n=13, see above |
| Maintainability | 56 | 55 | n=11, see above |
| **Total** | 112 | 112 | |

**The 112 errors are NOT 112 functional defects.**
- The 12 functional rows reduce to **5 root-cause defects:**
  - TD-MYPY-002 (8 rows);
  - TD-MYPY-004;
  - TD-MYPY-005 (= NUM-010);
  - TD-MYPY-006;
  - NEW-TYPE-001.
- The remaining 100 rows have no runtime-correctness effect, checked as follows:
  - `probe_facade_optional_guards`: 56 public calls across 4 session states, 0 raw errors.
  - `probe_nondefect_sanity`: 11 targeted non-defect claims, R1–R11.

Every row's runtime, public-API, security and maintenance impact, its required remediation and its acceptable-residual status are in `evidence/typecheck/mypy_reconciliation.csv`.

## 3. Findings, and overlaps with the defect register

| ID | Verdict | Severity | Overlap |
|---|---|---|---|
| TD-MYPY-001 (the classification itself) | PARTIALLY_CONFIRMED | — | — |
| TD-MYPY-002 | CONFIRMED (typecheck proposed P1). **Integrator: P2, release-blocking**; see the defect register. | P2 | G10-14 contract; mypy rows n=2–5 and 7–10 |
| TD-MYPY-003 | CONFIRMED | P3 | YAML off-by-one; fix together with TD-002 |
| TD-MYPY-004 | CONFIRMED | P2 | AI context `limitations` str → 66 characters (G9-02) |
| TD-MYPY-005 | CONFIRMED, duplicate_of NUM-010 | P2 | mypy rows n=71–82 |
| TD-MYPY-006 | CONFIRMED | P3 | `percentile_ranks(method="ordinal")` → `KeyError` (G6-09) |
| NEW-TYPE-001 | CONFIRMED | **P1** | Join guard bypass for bool-vs-int keys (G3-11, G7-01, G11-09) |
| NEW-TYPE-002 | CONFIRMED, duplicate_of ARCH-002 | P3 | datetime vs str/category/tz-aware join keys raise a builtin `ValueError` |

## 4. Path to zero first-party errors, with no blanket suppression

**Rules:**
- No new `# type: ignore`, no `Any` widening, and no relaxing of the config.
- `cast` is allowed only at a documented stub gap.
- After each batch, run `mypy_ratchet.py --update` so the baseline only ever shrinks.
- At zero, enable `warn_unused_ignores` and gate CI on an **empty** baseline for Python 3.11 and 3.12.

| Batch | Content | Rows | Remaining | Risk | Wave |
|---|---|---:|---:|---|---|
| B0 | Defects with tests: yaml/xml limits, context_builder, compare n=71–82, segmentation, join | 23 | 89 | low; the join part is medium and needs golden tests over the fuzz matrix | R1–R3 |
| B1 | sqlite version gate and disclosure, factory overload, trainer, clustering ×2 | 5 | 84 | low–medium | R1/R4 |
| B2 | Facade generic `_require[T]` and status Literal | 24 | 60 | low | R4 |
| B3 | Annotation-only rows | 31 | 29 | very low | R4 |
| B4 | Stub gaps (pin pandas-stubs) | 9 | 20 | low | R4 |
| B5 | Structural: preparation monkey-patch, builder `**to_dict`, evidence/types narrowing, candidates, lineage | 20 | 0 | medium; the evidence golden files must stay byte-identical | R4 |

## 5. Gate

**TYPECHECK_DEBT_GATE = FAIL.** Two type errors correspond to release-blocking defects: TD-MYPY-002 and NEW-TYPE-001. The 105 typing-debt rows are acceptable as tracked residual debt until R4, provided the ratchet stays enforced.
