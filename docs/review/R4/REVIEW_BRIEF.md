# Independent Review of AIDatasetKit Remediation R4 (type safety and maintainability)

**Reviewer requirement:** a model family **other than Claude** (GPT, Gemini, Grok or similar), or a qualified human. Record your exact model name. Claude wrote, integrated and accepted R4 (acting CTO, D-058); that acceptance is not independent.

## 1. Role
Adversarial reviewer. R4 was mostly a typing and refactoring wave: the main risk is **a behaviour change hidden inside a "typing-only" change**. Treat every "no behaviour change", "byte-identical" and "fixed" as a claim to test. Do not fix code; report findings with minimal repros.

## 2. Under review
| | |
|---|---|
| Repository | `/home/mohammed/AIDatasetKit-r4review`, branch `review/r4-independent` |
| Baseline (before R4) | `a156ea4` (R3 tip). Make a read-only tree: `git worktree add --detach ~/AIDatasetKit-r4base a156ea4` |
| Candidate | **`2be382c`** code+docs (code gates at `4a54a02`; CI 16/16, run 47375891145) |
| Runtime diff | `git diff a156ea4 4a54a02 -- aidatasetkit` |

Read: `docs/evidence/remediation/R4_INTEGRATION_REPORT.md`; `R4_A_FACADE_TYPING_REPORT.md`, `R4_B_EVIDENCE_TYPING_REPORT.md`, `R4_C_TYPING_HYGIENE_REPORT.md`; `docs/review/R4/CLAIMS_TO_VERIFY.csv` (**16 claims**); CHANGELOG R4-A/B/C; `docs/limitations.md`; DECISION_LOG D-056..D-059.

## 3. Tasks
### A. Verify each claim (P2 first: R4-012; then R4-015, R4-006, R4-001, R4-002)
1. Reproduce the original behaviour on the baseline tree (`PYTHONPATH=<baseline>`).
2. Check the candidate with **your own** oracle (numpy, plain pandas, stdlib, hashing, `inspect`, a real subprocess), not the agents' tests.
3. Try at least one untested variant.
4. Fill `reviewer_verdict` (VERIFIED / PARTIAL / REFUTED / REGRESSION / UNVERIFIABLE), `reviewer_evidence`, `reviewer_notes`.

### B. Hunt
1. **Silent behaviour changes in the typing diff**: compare public outputs baseline vs candidate for models/training (forest regressors/classifiers, clustering, trainer), profiling/datetime, preprocessing, statistics, trends, segmentation on varied synthetic frames (ints, floats with NaN, nullable dtypes, datetimes with tz, categoricals, empty, single row) on **both** stacks. Any difference not listed in the CHANGELOG is a finding.
2. **Label collisions** (`0` vs `"0"`, `1` vs `True`, `1.0` vs `1`): every place that still keys by `str(label)` and silently merges or mislabels.
3. **Facade signatures**: defaults that differ from targets, parameters the facade now forwards that it previously validated, positional-call breakage for existing callers.
4. **Type-check integrity**: ignores or `cast`s added; `Any` introduced; checks made unreachable to silence mypy; `assert` used for narrowing in runtime paths (removed under `python -O`).
5. **report.html escaping**: bypasses (attributes, titles, chart labels, JSON embedded in the page).
6. **Governance**: register numbers vs reality; whether PARTIALLY_FIXED items are honestly scoped.

### C. Do not
Modify `aidatasetkit/`, `tests/`, `docs/audit/`, `docs/cto/`. Write only under `docs/review/R4/`; commit only to `review/r4-independent`; no push, merge, tag or publish. Synthetic data only. The machine is short of RAM (7 GB, several agents running): probes in memory-capped subprocesses, one at a time; never the full test suite; no large files.

## 4. Environment
```bash
cd /home/mohammed/AIDatasetKit-r4review
PY=~/.venvs/aidk-r1/bin/python                 # py3.12, pandas 3.0.5
PYMIN=~/.cache/aidk-r1c-min/bin/python         # py3.11, pandas 2.1.4 (no pip; editable install points elsewhere: always set PYTHONPATH)
PYTHONPATH=$PWD $PY -m pytest -q -p no:cacheprovider --basetemp=$HOME/.cache/aidk-pytest/r4rev-1 tests/unit/<file>.py
PYTHONPATH=$PWD $PY -m mypy --python-version 3.12
```
Always print `aidatasetkit.__file__`. Run baseline checks with `python -P` or from `~`.

## 5. Deliverables (under `docs/review/R4/`)
1. `CLAIMS_TO_VERIFY.csv` filled.
2. `REVIEWER_FINDINGS.csv` (ids `RV4-001`…; P0 data corruption/security/privacy breach on defaults; P1 wrong result labelled valid or silent data loss; P2 wrong result non-default path or misleading status; P3 minor/doc).
3. `repro/` one script per finding (expected vs observed, < 60 s).
4. `INDEPENDENT_REVIEW_REPORT.md`: model and date, scope covered/not covered, verdict counts, findings by severity, test-quality notes, governance notes, final line `REVIEW_VERDICT: ACCEPT | ACCEPT_WITH_FINDINGS | REJECT`.

Commit messages start with `review(r4):`; then say you are done.
