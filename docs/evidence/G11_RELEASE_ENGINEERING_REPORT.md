# G11 Release Engineering Report (W6)

```text
DOCUMENT = G11_RELEASE_ENGINEERING_REPORT
WAVE     = G11-W6
IDS      = G11-09, G11-15, G11-19, G11-20, G11-21
```

## Timeout (G11-09)

`aidatasetkit.core.timeout`: cooperative deadline via contextvars.
- Unit: seconds (monotonic).
- Default: no deadline.
- Invalid values: `ValueError`.
- Expiry: `OperationTimeoutError` (`OPERATION_TIMEOUT`).
- Semantics: cooperative check — does **not** hard-kill threads or prove Future
  cancellation stopped underlying work.
- Wired into `apply_transform` / `apply_transform_chunked`.
- No successful partial analytical result after timeout.

## Lint / typecheck

- Ruff scoped to new G11 surfaces (CI quality job).
- Mypy scoped packages in `pyproject.toml`.
- Dev-only deps: ruff, mypy, pandas-stubs.

## Performance regression guards

- Existing `test_counting_performance.py` preserved.
- Added relative normalize_text guard + intentional growth detector
  (`test_g11_performance_guards.py`).

## Release readiness

- Wheel/sdist smoke via existing `scripts/release_smoke_test.sh`.
- Package job extended to macOS.
- **No PyPI publish. No release tags.**
