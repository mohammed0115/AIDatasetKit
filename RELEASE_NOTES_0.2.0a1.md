# AIDatasetKit 0.2.0a1 — Alpha, Generation II

**The safety and audit layer for tabular machine learning, now with the rest of
the modelling workflow around it.**

```bash
pip install "aidatasetkit @ git+https://github.com/mohammed0115/AIDatasetKit.git@v0.2.0a1"
```

## Release status

**Nothing has been published.** Checked on 2026-12-11: PyPI and TestPyPI answer
404 for `aidatasetkit`, and the GitHub repository has no releases. The git tag
`v0.2.0a1` is created by the project owner once these notes are approved.
Other channels, such as a private index or a wheel shared directly, were not
checked and are not claimed either way.

## What is new since 0.1.0a1

| Wave | Area | What you can do |
|---|---|---|
| W1 | Validation | Stratified, grouped and time-series splits chosen from the data; leakage-safe cross-validation; validation advice |
| W2 | Optimisation | Budgeted hyper-parameter search, Pareto fronts, nested CV; the holdout is never touched |
| W3 | Explanation and diagnostics | Permutation importance, calibration, threshold choice, imbalance handling, subgroup metrics |
| W4 | Lifecycle | Save and load models with a manifest, version policy and tamper refusal |
| W5 | Monitoring and governance | Drift and performance monitoring, fairness reports, data cards |
| W6 | Forecasting | Baselines, ETS and ARIMA through statsmodels, leakage-safe backtests |
| W7 | Deep learning (CPU) | Tabular MLP inside the same cross-validation, checkpoint and resume |
| W8 | Orchestration | Capability registry, tool schemas and a CLI for agents |
| W9 | Interoperability | Protocols and records shared with sibling kits |
| W10 | Real-data gaps | Fixes found by re-running 13 public experiments |
| W11 | Data hygiene | Date-difference leakage, extra metrics, 8 hygiene checks, independent-review corrections |

## Behaviour changes to know about

- **Leakage severity (D-126).** A perfect statistical split on its own is now
  a *warning*, not an error. A finding is an error with an exact copy,
  structural evidence (product/ratio, date difference), a level-for-level
  relabelling of the target, or a name pointing at the outcome. Re-check
  pipelines that relied on 0.1.0a1 blocking a perfectly separating column.
- Numeric text is converted automatically only when the whole column parses
  (D-112, D-126).
- The default quality checks grew from 19 to 27 (W11).

## How it was verified

- **CI:** the full suite passes on Linux, Windows and macOS (16 cells), on both
  the minimum and reference dependency stacks, with Python 3.11 to 3.13.
- **Independent review:** Gate 8 by a reviewer from a different model family.
  The W11 review found five defects; they were fixed and the re-gate passed.
- **Real data:** 13 public experiments were re-run on the release candidate
  (see the companion examples repository, `RERUN_W10.md`). The real leaks are
  still errors: a death date, a booking status, an AQI bucket and a price per
  metre. Clean measurements are no longer blocked.

## Verified environments

These are the two sets the full suite runs on, pinned in `constraints/`:

| Component | Minimum (`constraints/minimum.txt`) | Reference (`constraints/reference.txt`) |
|---|---|---|
| Python | 3.11 | 3.12 |
| NumPy | 1.26.4 | 2.5.2 |
| pandas | 2.1.4 | 3.0.5 |
| SciPy | 1.11.4 | 1.18.0 |
| scikit-learn | 1.6.1 | 1.9.0 |

The compatibility cells also run Python 3.13 and 3.14.

## Known limitations

See `docs/limitations.md`, the limitations sections per area in `docs/USER_GUIDE.md`, and
`docs/cto/DECISION_LOG.md` (D-095..D-126). Interfaces may still change before
`1.0`.
