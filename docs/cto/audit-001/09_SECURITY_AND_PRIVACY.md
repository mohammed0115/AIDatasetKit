# 09 — Security and Privacy

## Method

Static grep of `aidatasetkit/**/*.py` for pickle/eval/exec/yaml.load/urllib/requests/socket; review exception handling; review publication path rules; note missing guard tests from capability audit.

**External CVE DB / dependency audit:** BLOCKED (no authorized new tooling; `gh`/OSV not run).

## Findings

| ID | Sev | Finding | Evidence | Class |
|---|---|---|---|---|
| S-01 | P2 | No regression guard tests for “no network / no pickle / no eval” | G10-18/28/29 PARTIAL in register | VERIFIED |
| S-02 | P2 | Broad `except Exception` in CLI last-resort, quality check runner, facade | `cli/main.py:324`, `profiling/quality.py`, `facade/facade.py` | VERIFIED |
| S-03 | P3 | Logging value leakage not proven by tests | G10-25 PARTIAL | VERIFIED |
| S-04 | P1 (mitigated) | Parquet/Feather require pyarrow≥14.0.1 (CVE-2023-47248 note in pyproject) | `pyproject.toml` extras | VERIFIED |
| S-05 | P3 | Spreadsheet formula export N/A today; deferred risk if CSV export added | G10-21 DEFERRED | VERIFIED |
| S-06 | Info | Path traversal protections on published names | `evidence/publication.py` + tests | VERIFIED |
| S-07 | Info | HTML escaped; standalone page (no external refs) | report renderer + tests | VERIFIED |
| S-08 | Info | Value redaction default; `--include-values` opt-in | AuditBuilder | VERIFIED |
| S-09 | P2 | Contracts report must not embed cell values — unit-tested on branch | `test_schema_contract.py` | VERIFIED |
| S-10 | P1 | Resource exhaustion partially controlled via IngestionLimits; contracts package itself has no row cap | ingestion types; contracts validator | VERIFIED |

## P0

**None identified** in this static pass for shipped paths.

## Privacy posture

Offline-by-design; no LLM; redact-by-default; fingerprints over raw values. **Class:** VERIFIED for architecture intent; PARTIAL for unguarded regressions.

## Credentials

No secret handling in library (N/A). Push credentials for GitHub are environment-local; **403** confirms lack of write scope for current identity — no secrets printed.
