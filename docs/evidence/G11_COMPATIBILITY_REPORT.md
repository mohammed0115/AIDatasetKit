# G11 Compatibility Report (W5)

```text
DOCUMENT            = G11_COMPATIBILITY_REPORT
WAVE                = G11-W5
IDS                 = G11-16 macOS, G11-17 Python 3.13 / 3.14, G11-18 warnings clean
                      (G11-12 Windows/Linux and G11-13 dependency matrix are certified;
                      regression-verified here, not reopened)
AUTHORITY           = CTO-029, CTO-030, CTO-030-A
CLAIM_RULE          = a platform or Python version is claimed only for a green CI job on the
                      exact candidate SHA. A matrix entry, a skipped test or a cancelled job
                      is not evidence.
```

## The matrix (`.github/workflows/ci.yml`, every push)

| Job | OS | Python | Install | What runs |
|---|---|---|---|---|
| `minimum` | ubuntu-latest, windows-latest | 3.11 | `constraints/minimum.txt`: numpy 1.26.4, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.6.1, pytest 8.0.0 | full suite |
| `minimum + extras` | ubuntu-latest, windows-latest | 3.11 | + matplotlib 3.9.0, xgboost 2.0.0, lightgbm 4.0.0, catboost 1.2, pyarrow 14.0.1, openpyxl 3.1.0, xlrd/xlwt | full suite |
| `reference` | ubuntu-latest, windows-latest | 3.12 | `constraints/reference.txt`: numpy 2.5.2, pandas 3.0.5, scipy 1.18.0, scikit-learn 1.9.0, pytest 8.3.3 | full suite |
| `reference + extras` | ubuntu-latest, windows-latest | 3.12 | + matplotlib 3.11.2, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, pyarrow 25.0.1, openpyxl 3.1.5 | full suite |
| **macOS** (G11-16) | macos-latest (arm64) | 3.12 | reference | **full suite** |
| **Python 3.13** (G11-17) | ubuntu-latest, windows-latest | 3.13 | reference | **full suite** |
| **Python 3.14** (G11-17) | ubuntu-latest | 3.14 | reference | **full suite** |
| package smoke | ubuntu, windows, **macOS** | 3.12 | wheel and sdist, clean venvs | `scripts/release_smoke_test.sh` (see W6) |
| quality | ubuntu-latest | 3.12 | reference + `constraints/quality.txt` | ruff, mypy ratchet, warnings gate test, benchmark smoke |

16 jobs. The compatibility jobs run the **whole** suite, not a focused subset.

## Warnings (G11-18)

`"error"` is the first `filterwarnings` entry in `pyproject.toml`, so every
warning fails the test that raised it **in every job above**. The only
exceptions are two module-qualified ignores for matplotlib's own deprecation
warnings (upstream optional viz stack); no first-party module is exempt and
there is no global ignore. `test_g11_quality_gates.py` fails if that is
weakened. Details and the two real defects the gate found: W6 report.

## Defects the matrix found in this wave

| Found by | Defect | Fix |
|---|---|---|
| `minimum` cells (Python 3.11, pandas 2.1.4), CI run 46906636954 | chunked transforms returned `nan` where the whole-frame result has `pd.NA` when a chunk was entirely missing (W2) | cb3db1a; reproduced and verified locally on Python 3.11.18 / pandas 2.1.4 / numpy 1.26.4: unit suite 4,896 passed, 55 skipped, 0 failed |
| warnings gate, all cells | unclosed subprocess pipes in two test modules; CSV reader left open by the chunked file profiler on a mid-file error | f33f6bd, 8bdd687 |

<!-- CI_RESULTS -->
