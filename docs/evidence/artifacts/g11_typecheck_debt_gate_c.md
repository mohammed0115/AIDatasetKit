# Gate C — Typecheck debt acceptance (CTO-032)

```text
POLICY = whole-package mypy + scripts/mypy_ratchet.py + scripts/mypy_baseline.txt
BASELINE = 112 errors in 31 files
CANDIDATE = 0afd36d1605fed8aea75f51271f96fdcbfffcbda
```

## Verification

| Check | Result |
|---|---|
| Baseline files exist on certified main `922cb648` | **31/31 present** |
| G11-touched modules in baseline | **0 rows** |
| `mypy_ratchet.py` on candidate | **PASS** (112 vs 112) |
| Whole-package `files=["aidatasetkit"]`, follow imports | **YES** (`follow_imports` default/normal) |
| Blanket first-party ignores | **NONE**; overrides only third-party `sklearn/scipy/openpyxl/xlrd/pyarrow` missing stubs |
| Ratchet detects new errors | **YES** (new−baseline fails) |
| Ratchet detects silently fixed baseline rows | **YES** (baseline−new fails; requires `--update`) |
| Unicode micro-sign mojibake in stub messages | Normalized for stable matching only; distinct messages remain distinct |
| Zero-error whole-package claim | **FORBIDDEN** |

## Register

- Risk: `R-027` in `docs/cto/RISK_REGISTER.md`
- Debt: `TD-MYPY-001` in `docs/cto/DEFECT_REGISTER.md`
- Classification of the 112 legacy errors: **scheduled for post-G12 independent audit** (not mass-refactored under G11)

## Gate C disposition

**PASS** under CTO-032 conditional ratchet acceptance.
