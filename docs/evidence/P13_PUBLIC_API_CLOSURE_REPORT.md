# P13 Public API and Developer Experience Closure Report

```text
DOCUMENT              = P13_PUBLIC_API_CLOSURE_REPORT
AUTHORITY             = CTO-035 §8 (scope from CTO-033 §14)
STARTING_MAIN_SHA     = d50fee3ace21261b7bd8de53bff70ecf047eeb02 (G12 seal, 232/232)
BRANCH                = p13-public-api
RUNTIME_CHANGED       = NO — aidatasetkit/ untouched; docs, examples and tests only
API_CHANGED           = NO
NEW_CAPABILITIES      = 0 (denominator stays 232)
GATE                  = PASS (see CI in the CTO-035 checkpoint report)
```

## Review results

| Area | Finding | Action |
|---|---|---|
| Public imports / exports | 481 names exported through 18 packages' `__all__`; `AIDataFacade` lazily importable from `aidatasetkit`. Dashboard and table exports live in submodules (`aidatasetkit.visualization.dashboard`, `.exports`) and are not re-exported by `aidatasetkit.visualization`. | Documented exact import paths in `docs/api-guide.md`; no re-export added (no unnecessary API change). |
| Facade consistency | 72 public members; 42 pure delegates. Every new G12 delegate is in the facade inventory test. The constructor requires `target` (or `task="clustering"`) even for analytics-only use. | Delegates documented in `docs/facade.md`. **P13-F01 (P3, ergonomics)** recorded for P14; not changed. |
| CLI | `aidatasetkit audit` and `aidatasetkit transform`. The approved register requires no G12 CLI command. | Runnable CLI example `10_cli.py`. |
| Signatures / return types | Keyword-only options on new APIs; typed frozen dataclass results with `to_dict()`/`summary()`; mypy ratchet 112/31 unchanged. | Return types listed per task in the guide. |
| Exceptions | Single root `AIDatasetKitError`; resource refusals share `LibraryResourceLimitError` with `limit_name`. One inconsistency: `ContextResourceLimitError` uses `limit_value`/`actual_value`, the others `configured_limit`/`observed_value`. | Hierarchy documented. **P13-F02 (P3, API consistency)** recorded for P14; not changed. |
| Configuration | Explicit immutable limit/policy objects per call; no global config. | Listed in the guide. |
| Optional dependencies | `excel`, `parquet`, `viz`, `dev`, `quality`, `boosting`; missing extra → `MissingDependencyError` naming it; CI covers runs without openpyxl, pyarrow, xlrd, matplotlib. | README install now lists `excel` and `parquet` (previously missing). |
| README | Stale: "not supported yet: time series, text"; artifact schema "1.5"; no mention of G3–G12; extras incomplete. | Corrected; points to the API guide and examples; PyPI-safe (no relative links), as enforced by `test_packaging.py`. |
| API documentation | No task → import map existed. | New `docs/api-guide.md` (tasks, returns, errors, configuration, formats, compatibility, security, performance). `tests/unit/test_api_guide.py` fails if a promised name disappears or a schema version drifts. |
| Examples | Existing examples covered the audit only. | Ten scripts in `examples/end_to_end/` (ingestion, profiling/quality, cleaning, statistics, trends/forecast, multi-dataset, reports/charts/dashboard, ML workflow, AI context, CLI); public imports only; each asserts its own results; executed by `tests/integration/test_end_to_end_examples.py` (21 tests). |
| CHANGELOG | Stopped at G1-W10. | G2–G12 + P13 summary added, with open findings. |
| Compatibility guidance | Python 3.11–3.14, Linux/Windows/macOS per CI; alpha, additive changes only. | In the guide. |
| Security documentation | `SECURITY.md`, `docs/safety-model.md`, `docs/privacy.md` exist. | Summarised and linked in the guide; no overclaim (no prompt-injection or sandbox claim). |
| Performance limitations | Measured G11/G12 evidence only. | Guide and `docs/limitations.md` state the scope; no SLA. |
| Known defects visible to users | DEF-G12-001/002/003 were only in CTO registers. | Disclosed in `docs/limitations.md` as open findings with safe alternatives. |

## Files

`README.md`, `CHANGELOG.md`, `docs/api-guide.md` (new), `docs/facade.md`,
`docs/limitations.md`, `examples/end_to_end/` (new: `_data.py` + 10 scripts),
`tests/integration/test_end_to_end_examples.py` (new),
`tests/unit/test_api_guide.py` (new).

## Verification

- Example tests: 21 passed (each script exits 0 and asserts its results).
- API guide tests: 16 passed; packaging tests: 73 passed.
- ruff clean (including `examples/end_to_end`).
- Full suite and remote CI: recorded in the CTO-035 checkpoint report.

## Findings carried to P14

| ID | Severity (proposed) | Description |
|---|---|---|
| P13-F01 | P3 | Facade constructor requires `target` even for analytics-only delegates. |
| P13-F02 | P3 | `ContextResourceLimitError` attribute names differ from other resource-limit errors. |
| P13-F03 | P3 | Dashboard/table exports not re-exported from `aidatasetkit.visualization`. |
