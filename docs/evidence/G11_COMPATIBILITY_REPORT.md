# G11 Compatibility Report (W5)

```text
DOCUMENT = G11_COMPATIBILITY_REPORT
WAVE     = G11-W5
IDS      = G11-16, G11-17, G11-18
```

## CI extensions

`.github/workflows/ci.yml` adds:

- `macos-latest` compatibility job (Python 3.12 focused suite + package smoke).
- Python 3.13 / 3.14 compatibility jobs (ubuntu; windows 3.13).
- Existing Windows/Linux dependency matrices preserved (not weakened).

## Warnings (G11-18)

- Documented matplotlib DeprecationWarning filters only.
- Quality job runs G11 unit tests under `-W error`.
- No global warning suppression.

## Claim rule

Platform/Python rows are claimed only after green CI on this candidate. A matrix
entry alone is not acceptance evidence.
