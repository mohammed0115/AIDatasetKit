# 08 — Testing and Quality Assurance

## Environment

```text
Python 3.12.16 + constraints/reference.txt
pandas 3.0.5, numpy 2.5.2, scikit-learn 1.9.0
OS: Windows 10.0.26200
Branch: g7-w1-schema-contract @ ec6c559
```

## Collection (this session) — VERIFIED

```text
pytest --collect-only -q  →  5032 tests collected in 6.07s
Skipped at collect: parquet/viz extras absent (expected without extras)
```

## Executions

### A. Focused certification-relevant (this session) — VERIFIED

```text
tests/unit/test_schema_contract.py
tests/integration/test_cli_schema_contract.py
tests/integration/test_architecture_boundaries.py
tests/unit/test_capability_fingerprint_migration.py
→ 182 passed in 18.23s
```

### B. Full suite (this session) — VERIFIED

```text
4982 passed, 52 skipped in 1102.20s (0:18:22)
JUnit: docs/cto/audit-001/_junit_session.xml
Log:   docs/cto/audit-001/_pytest_session.txt
Failures: 0
Errors: 0
XFailed/XPassed: 0
```

Skipped mostly optional extras (parquet/viz/matplotlib/pyarrow) and model-capability matrix skips.

### C. Prior full suite on same branch tip family — REPORTED_ONLY

From development session immediately preceding this audit (reference env, `-k "not million_rows"` then million-row separately):

```text
4981 passed, 52 skipped, 1 deselected in ~18m
million-row SchemaContract test: 1 passed
```

Difference vs 5032 collection: optional extras / deselection / skip set — **do not treat counts as identical environments without JUnit reconcile**.

### D. Previously cited “4997 passed”

Likely a **minimum-constraints or different extras** historical figure from evidence docs — **NOT_VERIFIED** as identical to this tip. Treat as REPORTED_ONLY.

## Suite composition (from tree)

| Kind | Presence |
|---|---|
| Unit | Extensive under `tests/unit/` |
| Integration | CLI, facade, architecture, E2E audit |
| Golden | `examples/audit_churn/expected_audit_semantic*.json` |
| Mutation | scripts `g*_mutations.py` (historical waves) |
| Architecture boundaries | `test_architecture_boundaries.py` |
| Security guards | Incomplete (see G10 PARTIAL rows) |
| Packaging | `test_packaging.py`, release smoke script |
| Coverage tool | **Not installed / not run** (no unauthorized install) |

## Quality conclusions

1. Test volume is high and architecture boundaries are enforced — **not** proof of G3/G5/G7 completeness.
2. G7-W1 adds meaningful new tests; golden verdict isolation preserved.
3. Full tip certification still requires remote CI matrix (Windows/Linux × constraints × extras).

## Footer — session full suite

```text
FULL_SUITE_SESSION = 4982 passed, 52 skipped, 0 failed (reference env, no parquet/viz extras)
```
