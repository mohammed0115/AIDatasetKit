# Dependency Advisory Report (CTO-036 §10)

```text
SCANNER              = pip-audit 2.10.1, default vulnerability service (PyPI / OSV-backed advisories, PYSEC/GHSA ids)
SCAN_TIME (UTC)      = 2026-12-03T13:19Z (advisory data as served at that moment; the service does not expose a database snapshot date)
ENVIRONMENT          = isolated review venv, CPython 3.12.14, Linux
RAW_RESULTS          = evidence/dependency/pip_audit_{reference,minimum,quality,installed}.json, review_env_freeze.txt
REVIEWER             = Claude (Opus 5.5) — same model family as the implementer; see INDEPENDENT_MASTER_AUDIT.md
```

## Scope and method

| Scan | Input | Resolution |
|---|---|---|
| reference | `constraints/reference.txt` (32 resolved packages) | pip resolution |
| minimum | `constraints/minimum.txt` (13 exact pins) | `--no-deps --disable-pip` — exact pins only; transitive dependencies of the minimum stack were **not** resolved (catboost 1.2 cannot build on Python 3.12, which blocks resolution) |
| quality | `constraints/quality.txt` (ruff, mypy) | pip resolution |
| installed | the review venv (80 packages, includes pip-audit's own dependencies) | installed metadata; editable `aidatasetkit` skipped |

## Findings

| Package / version | Constraint set | Advisory | Fixed in | Applicability to AIDatasetKit | Proposed severity |
|---|---|---|---|---|---|
| pytest 8.0.0 / 8.3.3 | minimum, reference, installed | PYSEC-2026-1845 / GHSA-6w46-j5rx-g56g / CVE-2025-71176 — predictable `/tmp/pytest-of-{user}` directories allow local DoS or worse | 9.0.3 | **Development/CI only** (`dev` extra). Not a runtime dependency. Shared multi-user CI hosts are the exposure. | P3 (DEP-001) |
| lightgbm 4.0.0 | minimum floor of the `boosting` extra | PYSEC-2024-231 / GHSA-2586-f3p4-hq84 — remote code execution | 4.6.0 | The `boosting` extra is declared "reserved; no model uses it yet", so the library never imports LightGBM today. The floor nonetheless **permits installing a vulnerable version**. Reference stack resolves 4.7.0 (not affected). | P2 (DEP-002) — raise floor to ≥ 4.6.0 |
| pyarrow 14.0.1 | minimum floor of the `parquet` extra | PYSEC-2024-161 / CVE-2024-52338 — deserialization of untrusted data in IPC and Parquet readers | 17.0.0 | The advisory text names the **Apache Arrow R package**; the Python wheel is listed by the advisory feed but the described flaw is R-specific. Applicability to the Python reader is **not established**; the security re-verification agent assesses it in `SECURITY_VERIFICATION.md`. The floor 14.0.1 does exclude CVE-2023-47248 (the Python deserialization RCE). | NEEDS_MORE_EVIDENCE (DEP-003); conservative remediation: raise floor to ≥ 17.0.0 |
| all core runtime packages (numpy 2.5.2, pandas 3.0.5, scipy 1.18.0, scikit-learn 1.9.0, openpyxl 3.1.5, xlrd 2.0.2, matplotlib 3.11.2, pillow 13.0.0, pyarrow 25.0.1) | reference | none reported | — | — | — |
| ruff, mypy | quality | none reported | — | — | — |

## Gaps (not covered by this scan)

- Transitive dependencies of the **minimum** stack were not resolved (blocked by catboost 1.2 build on Python 3.12). Exact pins were scanned; their dependencies were not.
- No hash pinning in constraints; supply-chain integrity relies on the index.
- Pillow (via matplotlib) is unpinned in both constraint files; reference resolution gave 13.0.0 (no advisory).
- The scan reflects advisories known at scan time only.

## Gate

**DEPENDENCY_ADVISORY_GATE = CONDITIONAL PASS** — scan completed for reference, quality and installed sets; minimum stack scanned at exact pins only. No advisory affects a package the library imports at runtime with the reference stack; two dependency floors (lightgbm, possibly pyarrow) permit vulnerable versions and should be raised in remediation wave R5.
